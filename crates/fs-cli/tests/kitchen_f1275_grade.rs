//! ASTM F1275 griddle grade, computed from the kitchen griddle model.
//!
//! The Food Service Technology Center preheats a griddle from room temperature until its cooking
//! surface reaches 350 F with the thermostats calibrated to 375 F, idles it, and cooks loads of
//! frozen quarter-pound 80/20 beef patties back to back over the whole surface (the heavy load),
//! each load turned once and cooked to 35 % weight loss, the next going on once every linear
//! foot's surface centre is back at 350 F and no sooner than 30 s after the last came off. The
//! brand-free reference under `data/kitchens/references/astm-f1275/` carries one such report for
//! a three-zone electric griddle with a 3/4 in steel plate (report 501311437-R0).
//!
//! The report and the maker's sheet give the plate, its surface emissivity, the zones and the
//! input; nothing gives what the plate loses other than through its cooking surface, nor the
//! heat capacity of the elements and covers clamped beneath it. Those two are calibrated on the
//! report's own idle and preheat, and the heavy-load cooking test, frozen patties the calibration
//! never saw, is the locked holdout (the holdout manifest marks it so):
//!
//! - the chassis conductance per unit plate area is what the idle rate leaves after the model's
//!   cooking-surface loss (natural convection and radiation) at the idle surface temperature;
//! - the attached heat capacity per unit plate area is what makes the model's preheat, driven at
//!   the preheat's mean power, reach 350 F at the measured time (bisection).
//!
//! The heavy load then runs as the test does, from cold: the preheat, an idle, two warm-up loads
//! and six measured loads of 24 patties, each zone carrying one F1 food body (the
//! `beef-ground-80-20-patty` card) for its eight patties on the zone's surface through the
//! pan-to-patty contact conductance of the `cookware-carbon-steel` surface card (single-sided
//! frying of ground beef patties, Ngadi & Hwang 2007), the steam boiling at that face venting
//! along the plate. A load comes off when it has lost the share of its water the report's
//! moisture and weights say it lost (the model drips no fat, so the 35 % weight loss is matched
//! through the water). The graded
//! observables are the production capacity (the measured loads' raw weight over the test time)
//! and the cooking-energy efficiency (the lab's ASTM energy to food per pound, over the model's
//! electricity).
//!
//! As in the other grade tests, a committed request (`requests/<id>.request.json`) must match what
//! the model computes now, number for number (relative 1e-9), and the committed receipts in
//! `data/kitchens/grades/<family>/receipt.jsonl` are `kitchengrade grade` runs over those files.
//! A request missing or stale is printed between `--- BEGIN` and `--- END` lines, and a stale one
//! fails the test once all have been rendered
//! (`cargo test -p fs-cli --test kitchen_f1275_grade -- --nocapture`).

use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

use fs_cli::kitchen_appliance::{
    BTU_J, Griddle, GriddleCookRun, GriddleCookTest, GriddleSpec, INCH_M, LB_KG, f_to_k,
    griddle_preheat_s, k_to_f, run_griddle_cook, with_cx,
};
use fs_cli::kitchen_food::{ClosureFamily, FoodCard, FoodGeometry, FoodSpec, find_food_card};
use fs_scenario::kitchen::{
    JsonValue, assert_wire_oem_clean, barometric_pressure_pa, parse_canonical_json,
};

/// KQ0 conservation ceiling used by every kitchen grade.
const KQ0_LIMIT: f64 = 1.0e-9;
/// Kitchen family of the reference.
const FAMILY: &str = "griddles-charbroilers-and-salamanders";
/// The reference.
const REFERENCE_ID: &str = "f1275-electric-griddle-11kw-36in";
/// Model step [s].
const STEP_S: f64 = 1.0;
/// Loose ruler: the 10% ceiling the other kitchen grades use.
const LOOSE_FRACTION: f64 = 0.10;
/// Room relative humidity. The report gives none; the patties' top faces evaporate into the room
/// at it.
const ROOM_RH: f64 = 0.5;
/// Patty diameter [in]: a quarter-pound 20 % fat patty pressed to 4 3/4 in (US patent 4,521,435's
/// worked example). Neither the report nor the standard's public pages give it; the thickness
/// follows from the patty's weight and the card's density.
const PATTY_DIAMETER_IN: f64 = 4.75;
/// Measured loads (the report's weights are theirs; its patty count includes the warm-up loads).
const MEASURED_LOADS: usize = 6;
/// Idle between the preheat and the first warm-up load [s]. The report gives none; the warm-up
/// loads settle the griddle under load as the test has them do.
const SETTLE_S: f64 = 900.0;
/// Seed of the deterministic execution context.
const SEED: u64 = 1_275;
/// Food card of the patties.
const PATTY_CARD: &str = "beef-ground-80-20-patty";
/// Plate steel card (AISI 1018: the maker's high-carbon plate has no card of its own).
const STEEL_PACK: &str = "data/matdb/seed-v1/steel-1018-onlinemetals-reference/properties.tsv";
/// Plate-to-food contact card.
const CONTACT_PACK: &str = "data/matdb/kitchen-v1/surfaces/cookware-carbon-steel/constitutive.tsv";

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

// ---------------------------------------------------------------------------------------------
// Reading the reference and the cards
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

fn pair(v: &JsonValue, path: &str) -> [f64; 2] {
    match at(v, path) {
        JsonValue::Array(xs) if xs.len() == 2 => {
            let mut out = [0.0; 2];
            for (slot, x) in out.iter_mut().zip(xs) {
                let JsonValue::Number(x) = x else {
                    panic!("reference {path} holds a non-number")
                };
                *slot = *x;
            }
            out
        }
        other => panic!("reference {path} is not two numbers: {other:?}"),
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
    initial_f: f64,
    initial_lb: f64,
    final_lb: f64,
    initial_moisture: f64,
    final_moisture: f64,
    test_min: f64,
    energy_to_food_btu: f64,
    efficiency_pct: f64,
    capacity_lb_h: f64,
}

struct Reference {
    file: String,
    raw: JsonValue,
    plate_m: [f64; 2],
    thickness_m: f64,
    emissivity: f64,
    zones: usize,
    measured_w: f64,
    elevation_m: f64,
    preheat_room_k: f64,
    ready_k: f64,
    preheat_s: f64,
    preheat_j: f64,
    idle_room_k: f64,
    idle_k: f64,
    idle_w: f64,
    setpoint_k: f64,
    per_load: usize,
    warmup_loads: usize,
    turnaround_s: f64,
    reps: Vec<Replicate>,
}

fn load_reference() -> (PathBuf, Reference) {
    let dir = repo_root().join("data/kitchens/references/astm-f1275");
    let file = format!("{REFERENCE_ID}.json");
    let raw_text = fs::read_to_string(dir.join(&file)).expect("read reference");
    assert_wire_oem_clean(&raw_text).expect("references stay brand-free");
    let raw = parse_canonical_json(&raw_text).expect("reference is JSON");
    assert_eq!(text(&raw, "schema"), "frankensim-kitchen-reference-v1");
    assert_eq!(text(&raw, "family"), FAMILY);
    assert_eq!(text(&raw, "id"), REFERENCE_ID);
    let JsonValue::Array(rows) = at(&raw, "heavy_load.replicates") else {
        panic!("heavy_load.replicates")
    };
    let reps: Vec<Replicate> = rows
        .iter()
        .map(|row| Replicate {
            date: text(row, "date").to_string(),
            ambient_f: num(row, "ambient_f"),
            initial_f: num(row, "initial_f"),
            initial_lb: num(row, "initial_lb"),
            final_lb: num(row, "final_lb"),
            initial_moisture: num(row, "initial_moisture_pct") / 100.0,
            final_moisture: num(row, "final_moisture_pct") / 100.0,
            test_min: num(row, "test_min"),
            energy_to_food_btu: num(row, "energy_to_food_btu"),
            efficiency_pct: num(row, "efficiency_pct"),
            capacity_lb_h: num(row, "production_capacity_lb_h"),
        })
        .collect();
    // Transcription checks against the report's own arithmetic, each to the precision printed:
    // capacity is the raw weight over the test time, efficiency the energy to food over the
    // electricity, the energy to food the sum of its three parts.
    for (row, rep) in rows.iter().zip(&reps) {
        let capacity = rep.initial_lb / (rep.test_min / 60.0);
        assert!(
            (capacity - rep.capacity_lb_h).abs() <= 0.051,
            "{rep:?}: {capacity}"
        );
        let electric_btu = num(row, "energy_wh") * 3.6e3 / BTU_J;
        let eff = 100.0 * rep.energy_to_food_btu / electric_btu;
        assert!((eff - rep.efficiency_pct).abs() <= 0.06, "{rep:?}: {eff}");
        let parts =
            num(row, "sensible_btu") + num(row, "fusion_btu") + num(row, "vaporization_btu");
        assert!(
            (parts - rep.energy_to_food_btu).abs() <= 1.5,
            "{rep:?}: {parts}"
        );
    }
    let per_load = num(&raw, "heavy_load.patties_per_load") as usize;
    let counted = num(&raw, "heavy_load.patties_counted") as usize;
    assert_eq!(counted % per_load, 0);
    let all_loads = counted / per_load;
    assert!(all_loads > MEASURED_LOADS);
    let surface_in = pair(&raw, "appliance.cooking_surface_in");
    let r = Reference {
        file,
        plate_m: [surface_in[0] * INCH_M, surface_in[1] * INCH_M],
        thickness_m: num(&raw, "appliance.plate_thickness_in") * INCH_M,
        emissivity: num(&raw, "appliance.surface_emissivity"),
        zones: num(&raw, "appliance.zones") as usize,
        measured_w: num(&raw, "appliance.measured_input_kw") * 1e3,
        elevation_m: num(&raw, "site.elevation_m"),
        preheat_room_k: f_to_k(num(&raw, "preheat.ambient_f")),
        ready_k: f_to_k(num(&raw, "preheat.final_f")),
        preheat_s: num(&raw, "preheat.duration_min") * 60.0,
        preheat_j: num(&raw, "preheat.energy_kwh") * 3.6e6,
        idle_room_k: f_to_k(num(&raw, "idle.ambient_f")),
        idle_k: f_to_k(num(&raw, "idle.surface_f")),
        idle_w: num(&raw, "idle.energy_rate_kw") * 1e3,
        setpoint_k: f_to_k(num(&raw, "heavy_load.setpoint_f")),
        per_load,
        warmup_loads: all_loads - MEASURED_LOADS,
        turnaround_s: num(&raw, "heavy_load.turnaround_s"),
        reps,
        raw,
    };
    // The normalized idle rate is the rate over the cooking surface, to the precision printed.
    let ft2 = r.plate_m[0] * r.plate_m[1] / (12.0 * INCH_M).powi(2);
    assert!((ft2 - num(&r.raw, "idle.surface_ft2")).abs() < 0.005);
    assert!((r.idle_w / ft2 - num(&r.raw, "idle.normalized_w_ft2")).abs() <= 1.0);
    (dir, r)
}

/// A scalar from a typed TSV card (`scalar` rows of a matdb seed card, `parameter` rows of a
/// kitchen card): `(name column, value column)`.
fn card_value(pack: &str, kind: &str, name_col: usize, name: &str, unit: &str) -> f64 {
    let raw = fs::read_to_string(repo_root().join(pack)).expect("card");
    raw.lines()
        .map(|l| l.split('\t').collect::<Vec<_>>())
        .find(|c| c.len() > name_col + 2 && c[0] == kind && c[name_col] == name)
        .map(|c| {
            assert_eq!(c[name_col + 2], unit, "{pack} {name} unit");
            c[name_col + 1].parse::<f64>().expect("card number")
        })
        .unwrap_or_else(|| panic!("{pack} lacks {name}"))
}

/// The steel card's conductivity, density and specific heat.
fn steel() -> (f64, f64, f64) {
    (
        card_value(STEEL_PACK, "scalar", 3, "thermal_conductivity", "W/m/K"),
        card_value(STEEL_PACK, "scalar", 3, "density", "kg/m3"),
        card_value(STEEL_PACK, "scalar", 3, "specific_heat_capacity", "J/kg/K"),
    )
}

fn contact_w_m2_k() -> f64 {
    card_value(
        CONTACT_PACK,
        "parameter",
        2,
        "contact_conductance_meat_patty",
        "W/m^2/K",
    )
}

// ---------------------------------------------------------------------------------------------
// The griddle, its calibration, the heavy load
// ---------------------------------------------------------------------------------------------

/// What the report's own preheat and idle fix.
#[derive(Debug, Clone, Copy)]
struct Class {
    chassis_w_m2_k: f64,
    attached_j_k_m2: f64,
}

fn spec(r: &Reference, class: Class, input_w: f64) -> GriddleSpec {
    let (k, rho, cp) = steel();
    GriddleSpec {
        plate_m: r.plate_m,
        thickness_m: r.thickness_m,
        plate_k_w_m_k: k,
        plate_rho_kg_m3: rho,
        plate_cp_j_kg_k: cp,
        emissivity: r.emissivity,
        zones: r.zones,
        zone_w: input_w / r.zones as f64,
        differential_k: num(&r.raw, "appliance.thermostat_accuracy_f") / 1.8,
        attached_j_k_m2: class.attached_j_k_m2,
        chassis_w_m2_k: class.chassis_w_m2_k,
    }
}

fn site_pa(r: &Reference) -> f64 {
    barometric_pressure_pa(r.elevation_m).expect("ISA pressure")
}

/// The preheat at the report's mean power: the time every zone's surface centre reaches 350 F
/// (`INFINITY`: not within four measured durations) and the run's energy residual.
fn preheat(r: &Reference, class: Class) -> (f64, f64) {
    let (time, residual) = griddle_preheat_s(
        &spec(r, class, r.preheat_j / r.preheat_s),
        r.preheat_room_k,
        site_pa(r),
        r.ready_k,
        4.0 * r.preheat_s,
        STEP_S,
    )
    .expect("griddle preheat");
    (time.unwrap_or(f64::INFINITY), residual)
}

/// The class from the report's idle (chassis) and preheat (attached capacity).
fn calibrate(r: &Reference) -> Class {
    let bare = Class {
        chassis_w_m2_k: 0.0,
        attached_j_k_m2: 0.0,
    };
    let probe =
        Griddle::new(&spec(r, bare, r.measured_w), r.idle_room_k, site_pa(r)).expect("griddle");
    let (surface_w, _) = probe
        .steady_loss_w(r.idle_k, r.idle_room_k)
        .expect("surface loss");
    let area = r.plate_m[0] * r.plate_m[1];
    let chassis_w_m2_k = (r.idle_w - surface_w) / (area * (r.idle_k - r.idle_room_k));
    assert!(
        chassis_w_m2_k > 0.0,
        "the cooking surface alone loses {surface_w:.1} W at idle, more than the measured {} W",
        r.idle_w
    );
    let time = |attached: f64| {
        preheat(
            r,
            Class {
                chassis_w_m2_k,
                attached_j_k_m2: attached,
            },
        )
        .0
    };
    let (mut lo, mut hi) = (0.0_f64, 1.0e6_f64);
    assert!(
        time(lo) < r.preheat_s,
        "the bare plate already takes {:.1} s to preheat, past the measured {} s",
        time(lo),
        r.preheat_s
    );
    assert!(time(hi) > r.preheat_s, "bracket the attached capacity");
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if time(mid) < r.preheat_s {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Class {
        chassis_w_m2_k,
        attached_j_k_m2: 0.5 * (lo + hi),
    }
}

fn mean(xs: impl Iterator<Item = f64>) -> f64 {
    let v: Vec<f64> = xs.collect();
    v.iter().sum::<f64>() / v.len() as f64
}

/// The heavy-load test as the report ran it, the patties on the patty card.
fn cook_test(r: &Reference) -> GriddleCookTest {
    let (_, card_text) = find_food_card(&repo_root(), PATTY_CARD).expect("patty card");
    let card = FoodCard::parse(PATTY_CARD, &card_text).expect("patty card parses");
    let rho = card.get("proximate", "rho_ref_20c").expect("card density");
    let piece_kg =
        mean(r.reps.iter().map(|x| x.initial_lb)) * LB_KG / (MEASURED_LOADS * r.per_load) as f64;
    let area = PI * (0.5 * PATTY_DIAMETER_IN * INCH_M).powi(2);
    GriddleCookTest {
        room_k: f_to_k(mean(r.reps.iter().map(|x| x.ambient_f))),
        room_rh: ROOM_RH,
        p_pa: site_pa(r),
        setpoint_k: r.setpoint_k,
        ready_k: f_to_k(num(&r.raw, "heavy_load.ready_f")),
        settle_s: SETTLE_S,
        food: FoodSpec {
            card,
            family: ClosureFamily::Muscle,
            geometry: FoodGeometry::Slab {
                thickness_m: piece_kg / (rho * area),
                area_m2: area,
                both_faces: false,
            },
            n_cells: 10,
        },
        piece_kg,
        pieces: r.per_load,
        food_t0_k: f_to_k(mean(r.reps.iter().map(|x| x.initial_f))),
        contact_w_m2_k: contact_w_m2_k(),
        water_loss_end: water_loss_end(r),
        turnaround_s: r.turnaround_s,
        warmup_loads: r.warmup_loads,
        loads: MEASURED_LOADS,
        step_s: STEP_S,
        max_cook_s: 3_600.0,
    }
}

/// The share of their water the measured patties lost, from the weights and moistures, averaged
/// over the replicates.
fn water_loss_end(r: &Reference) -> f64 {
    mean(
        r.reps
            .iter()
            .map(|x| 1.0 - (x.final_lb * x.final_moisture) / (x.initial_lb * x.initial_moisture)),
    )
}

struct Heavy {
    run: GriddleCookRun,
    capacity_kg_s: f64,
    efficiency_pct: f64,
    energy_to_food_j_kg: f64,
}

fn heavy(r: &Reference, class: Class) -> Heavy {
    let test = cook_test(r);
    let run = with_cx(SEED, |cx| {
        run_griddle_cook(&spec(r, class, r.measured_w), &test, cx)
    })
    .expect("heavy load");
    let [start, end] = run.test_s;
    let energy_to_food_j_kg = r.reps.iter().map(|x| x.energy_to_food_btu).sum::<f64>() * BTU_J
        / (r.reps.iter().map(|x| x.initial_lb).sum::<f64>() * LB_KG);
    Heavy {
        capacity_kg_s: run.test_food_kg / (end - start),
        efficiency_pct: 100.0 * energy_to_food_j_kg * run.test_food_kg / run.test_electric_j,
        energy_to_food_j_kg,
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

/// Two-sided 95 % half-width of the mean of `n` replicates with standard deviation `sd`
/// (Student t, n - 1 degrees of freedom), as F1275's uncertainty sheet reports it.
fn u95(xs: &[f64]) -> f64 {
    const T95: [f64; 6] = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447];
    let n = xs.len();
    assert!((2..=7).contains(&n), "replicates");
    let m = xs.iter().sum::<f64>() / n as f64;
    let sd = (xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt();
    T95[n - 2] * sd / (n as f64).sqrt()
}

#[allow(clippy::too_many_lines)]
fn heavy_request(r: &Reference, class: Class, h: &Heavy) -> (String, J) {
    let id = format!("{REFERENCE_ID}-heavy-load");
    let test = cook_test(r);
    let caps: Vec<f64> = r.reps.iter().map(|x| x.capacity_lb_h).collect();
    let effs: Vec<f64> = r.reps.iter().map(|x| x.efficiency_pct).collect();
    // The strict rulers are the report's printed absolute uncertainties (its U95 of three
    // replicates), checked against the replicates; the loose rulers 10 % of the means.
    let (cap_u95, eff_u95) = (
        num(&r.raw, "heavy_load.production_capacity_u95_lb_h"),
        num(&r.raw, "heavy_load.efficiency_u95_pct"),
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
                        LOOSE_FRACTION * num(&r.raw, "heavy_load.production_capacity_lb_h") * LB_KG,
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
                    J::N(LOOSE_FRACTION * num(&r.raw, "heavy_load.efficiency_pct")),
                ),
            ]),
        ),
    ]);
    // Nulls: a cooking-test spreadsheet. One load at a time, the full input at efficiency 1, the
    // load at the report's patty specific heat from frozen to the setpoint, through the contact
    // conductance over the load's contact area; the FLDT stub's linear duration is the load's
    // sensible heat over the input.
    let cp = num(&r.raw, "heavy_load.specific_heat_btu_lb_f") * BTU_J / LB_KG * 1.8;
    let load_kg = test.piece_kg * r.per_load as f64;
    let FoodGeometry::Slab { area_m2, .. } = test.food.geometry else {
        unreachable!("the patty is a slab")
    };
    let full_w = r.measured_w;
    let physical_inputs = o(vec![
        ("is_heating", J::B(true)),
        ("initial_temp_k", J::N(test.food_t0_k)),
        ("ambient_or_setpoint_k", J::N(test.setpoint_k)),
        ("rated_power_w", J::N(full_w)),
        ("static_efficiency", J::N(1.0)),
        ("mass_kg", J::N(load_kg)),
        ("specific_heat_j_per_kg_k", J::N(cp)),
        ("const_h_w_per_m2_k", J::N(test.contact_w_m2_k)),
        ("surface_area_m2", J::N(area_m2 * r.per_load as f64)),
        ("fldt_carrier_phi", J::N(1.0)),
        ("fldt_decay_k_per_s", J::N(0.0)),
        ("fldt_base_duration_s", J::N(0.0)),
        (
            "fldt_slope_s_per_kg",
            J::N(cp * (test.setpoint_k - test.food_t0_k) / full_w),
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
    let sp = spec(r, class, r.measured_w);
    let run = &h.run;
    let [start, end] = run.test_s;
    let measured = &run.loads[r.warmup_loads..];
    let mut computed = vec![
        ("chassis_w_m2_k", class.chassis_w_m2_k),
        ("attached_j_k_m2", class.attached_j_k_m2),
        ("plate_kg", sp.plate_kg()),
        ("heat_capacity_j_k", sp.heat_capacity_j_k()),
        ("patty_kg", test.piece_kg),
        (
            "patty_thickness_m",
            match test.food.geometry {
                FoodGeometry::Slab { thickness_m, .. } => thickness_m,
                _ => unreachable!("slab"),
            },
        ),
        ("contact_w_m2_k", test.contact_w_m2_k),
        ("water_loss_end", test.water_loss_end),
        ("preheat_s", run.preheat_s),
        ("test_s", end - start),
        ("test_electric_j", run.test_electric_j),
        ("test_food_kg", run.test_food_kg),
        ("model_heat_to_food_j", run.test_food_j),
        ("astm_energy_to_food_j_kg", h.energy_to_food_j_kg),
        (
            "mean_cook_s",
            mean(measured.iter().map(|l| l.removed_s - l.placed_s)),
        ),
        (
            "mean_recovery_s",
            mean(measured.iter().map(|l| l.recovery_s)),
        ),
        ("max_step_defect_rel", run.max_step_defect_rel),
        ("max_food_enthalpy_defect", run.max_food_enthalpy_defect),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), J::N(v)))
    .collect::<Vec<_>>();
    computed.push(("site_pressure_pa".into(), J::N(site_pa(r))));
    let (k, rho, cp_steel) = steel();
    let assumptions = vec![
        format!(
            "Calibrated on this griddle's own idle and preheat: the conductance from the plate to \
             the room other than through its cooking surface, {:.6} W/(m^2 K) of plate, is what \
             the idle rate leaves after the cooking surface's natural convection and radiation at \
             the idle temperature; the heat capacity attached to the plate, {:.1} J/(K m^2), makes \
             the preheat at its mean power reach 350 F at the measured time.",
            class.chassis_w_m2_k, class.attached_j_k_m2
        ),
        format!(
            "Plate: {} x {} in, {} in thick, on the AISI 1018 card ({STEEL_PACK}: k = {k} W/(m \
             K), density {rho} kg/m^3, cp = {cp_steel} J/(kg K)); the maker's high-carbon plate \
             has no card of its own. Surface emissivity {} (the maker's rating, specification \
             sheet p.11).",
            r.plate_m[0] / INCH_M,
            r.plate_m[1] / INCH_M,
            r.thickness_m / INCH_M,
            r.emissivity
        ),
        format!(
            "Thermostats: one per zone, the bulb under the zone's centre, switching over {} F \
             (the maker's stated accuracy); the report gives no differential.",
            num(&r.raw, "appliance.thermostat_accuracy_f")
        ),
        format!(
            "Patties: the {PATTY_CARD} card, {PATTY_DIAMETER_IN} in across (US patent \
             4,521,435's quarter-pound patty; the report does not give it), {:.4} kg each (the \
             measured weight over {} patties), its thickness from that weight and the card's \
             density; frozen at 0 F; the contact conductance is the pan-to-patty value of the \
             cookware-carbon-steel surface card ({CONTACT_PACK}: single-sided frying of ground \
             beef patties, Ngadi & Hwang 2007), steam boiling at that face venting along the \
             plate.",
            test.piece_kg,
            MEASURED_LOADS * r.per_load
        ),
        format!(
            "Each zone carries one food body for its {} patties on the zone's mean surface \
             temperature; their top faces lose heat and water to the room air ({ROOM_RH} \
             relative humidity, which the report does not give) by natural convection and \
             radiation.",
            r.per_load / r.zones
        ),
        format!(
            "A load is turned after half the previous load's cook time (the first load, at half \
             its water loss) and comes off at {:.4} of its water lost, the replicates' mean from \
             their weights and moistures: the model drips no fat, so the 35 % weight loss is \
             matched through the water.",
            test.water_loss_end
        ),
        format!(
            "The run: switch-on from cold, the preheat, {SETTLE_S} s idle, {} warm-up loads and \
             {MEASURED_LOADS} measured ones; a load goes on {} s after the last came off at the \
             earliest and once every zone's surface centre reads 350 F.",
            r.warmup_loads, r.turnaround_s
        ),
    ];
    let notes = vec![
        format!(
            "Reference: report {}'s heavy-load test, three replicates: production capacity {} lb/h \
             +/- {cap_u95}, cooking-energy efficiency {} % +/- {eff_u95}. The candidate's capacity \
             is the measured loads' raw weight over the model's test time; its efficiency the \
             lab's ASTM energy to food per pound ({:.1} J/kg) times that weight over the model's \
             electricity.",
            text(&r.raw, "source.report"),
            num(&r.raw, "heavy_load.production_capacity_lb_h"),
            num(&r.raw, "heavy_load.efficiency_pct"),
            h.energy_to_food_j_kg
        ),
        "Nulls: one load at a time at the full input and efficiency 1, the patties at the report's \
         specific heat from frozen to the 375 F setpoint through the contact conductance over \
         the load's contact area."
            .to_owned(),
        "The report and the maker's sheet were read before the model was written; the \
         calibration (chassis conductance from the idle, attached capacity from the preheat) was \
         fixed before the heavy load was run through it."
            .to_owned(),
    ];
    let request = o(vec![
        ("schema", s("frankensim-kitchen-grade-request-v1")),
        ("family", s(FAMILY)),
        ("scenario_id", s(&id)),
        (
            "scenario_timestamp_utc_s",
            J::I(utc_midnight_s(&r.reps[0].date)),
        ),
        ("qualification_tier", s("KQ1")),
        (
            "holdout_manifest",
            J::S(format!("../manifests/{FAMILY}.json")),
        ),
        ("reference_path", J::S(format!("../{}", r.file))),
        (
            "calibration_used_ids",
            J::A(vec![s(REFERENCE_ID), J::S(format!("{REFERENCE_ID}-idle"))]),
        ),
        ("physical_inputs", physical_inputs),
        ("reference", scalars(measured_kg_s, measured_eff)),
        ("candidate", scalars(h.capacity_kg_s, h.efficiency_pct)),
        (
            "conservation",
            o(vec![
                ("energy_residual_rel", J::N(run.energy_residual_rel)),
                ("mass_residual_rel", J::N(0.0)),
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
                        "fs-cli kitchen_appliance Griddle: the steel plate in cells across its \
                         width and depth and two layers through its thickness, one element and \
                         thermostat per zone, natural convection and radiation from the cooking \
                         surface, a chassis conductance, and F1 food bodies on the plate through \
                         a contact boundary, 1 s steps",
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
fn the_griddle_calibration_reproduces_its_own_idle_and_preheat() {
    let (_, r) = load_reference();
    let class = calibrate(&r);
    let (time, residual) = preheat(&r, class);
    let g =
        Griddle::new(&spec(&r, class, r.measured_w), r.idle_room_k, site_pa(&r)).expect("griddle");
    let (surface, chassis) = g.steady_loss_w(r.idle_k, r.idle_room_k).expect("idle loss");
    println!(
        "case=f1275-calibration chassis_w_m2_k={:.4} attached_j_k_m2={:.1} preheat_s={time:.2} \
         (measured {}) idle_w={:.2} (surface {surface:.2}, chassis {chassis:.2}; measured {}) \
         residual={residual:.2e}",
        class.chassis_w_m2_k,
        class.attached_j_k_m2,
        r.preheat_s,
        surface + chassis,
        r.idle_w
    );
    assert!((time - r.preheat_s).abs() < 0.5, "{time}");
    assert!(((surface + chassis) - r.idle_w).abs() < 1.0e-6 * r.idle_w);
    assert!(residual < KQ0_LIMIT);
    // Physical: the attached capacity is less than the rest of the unit's steel could hold
    // (its weight less the plate's, at the plate's specific heat, over the plate area).
    let sp = spec(&r, class, r.measured_w);
    let rest_kg = num(&r.raw, "appliance.unit_weight_lb") * LB_KG - sp.plate_kg();
    assert!(class.attached_j_k_m2 * sp.area_m2() < rest_kg * sp.plate_cp_j_kg_k);
    assert!(class.chassis_w_m2_k > 0.0 && class.chassis_w_m2_k < 50.0);
}

#[test]
fn f1275_heavy_load_request_matches_the_griddle_model() {
    let (dir, r) = load_reference();
    let class = calibrate(&r);
    let h = heavy(&r, class);
    for (k, l) in h.run.loads.iter().enumerate() {
        println!(
            "case=f1275-load load={k} measured={} cook_s={:.0} turned_after_s={:.0} \
             recovery_s={:.0} low_f={:.1} water_loss={:.4} heat_to_food_kj={:.1}",
            k >= r.warmup_loads,
            l.removed_s - l.placed_s,
            l.turned_s - l.placed_s,
            l.recovery_s,
            k_to_f(l.low_k),
            l.water_loss,
            l.food_j / 1e3
        );
    }
    let [start, end] = h.run.test_s;
    println!(
        "case=f1275-heavy capacity_lb_h={:.2} (measured {}) efficiency_pct={:.2} (measured {}) \
         test_min={:.2} (measured {:.2}) kwh={:.3} preheat_s={:.0} defect={:.2e} residual={:.2e} \
         food_defect={:.2e}",
        h.capacity_kg_s * 3_600.0 / LB_KG,
        num(&r.raw, "heavy_load.production_capacity_lb_h"),
        h.efficiency_pct,
        num(&r.raw, "heavy_load.efficiency_pct"),
        (end - start) / 60.0,
        mean(r.reps.iter().map(|x| x.test_min)),
        h.run.test_electric_j / 3.6e6,
        h.run.preheat_s,
        h.run.max_step_defect_rel,
        h.run.energy_residual_rel,
        h.run.max_food_enthalpy_defect
    );
    assert!(h.run.max_step_defect_rel < KQ0_LIMIT && h.run.energy_residual_rel < KQ0_LIMIT);
    let (id, request) = heavy_request(&r, class, &h);
    let rendered = json_text(&request);
    assert_wire_oem_clean(&rendered).expect("grade request must stay brand-free");
    let committed_path = dir.join("requests").join(format!("{id}.request.json"));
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
    assert!(
        stale.is_empty(),
        "{} no longer matches the model (its request is printed above):\n{}",
        committed_path.display(),
        stale.join("\n")
    );
}
