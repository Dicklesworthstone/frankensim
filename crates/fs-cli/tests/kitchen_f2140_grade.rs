//! ASTM F2140 hot-food holding cabinet grades, computed from the kitchen cabinet model.
//!
//! The Food Service Technology Center preheats a holding cabinet from room temperature until its
//! center reaches 150 F with the control calibrated to 150 F, then idles it dry at 150 F (no food,
//! humidity off) and reports the mean electric power. The brand-free references under
//! `data/kitchens/references/astm-f2140/` carry those numbers for three cabinets of one maker's
//! welded, fiberglass-insulated stainless construction, issued 2021-12, 2023-01 and 2023-03.
//!
//! None of the reports gives the insulation's thickness or what the fittings inside weigh, and
//! the door seals' leakage is nobody's datum, so the cabinet class is calibrated once, on the
//! earliest report, and the two later ones are locked holdouts (the holdout manifest is
//! chronological):
//!
//! - the door-edge conductance per metre of door perimeter is what the calibration cabinet's dry
//!   idle rate leaves after the model's steady conduction through its insulated walls;
//! - the fittings' heat capacity per unit interior volume is what makes the model's preheat at
//!   the calibration report's mean power reach 150 F at its measured time (bisection).
//!
//! Everything else comes from each report and committed cards: interior and exterior dimensions
//! (the insulation is half the width difference less the two sheets), the sheet gauges, the
//! glass-fiber insulation card (`data/matdb/seed-v1/glass-fiber-insulation-cfast`), AISI 304
//! steel, a polished stainless skin's emissivity, the door as the interior's width and height.
//! Each holdout gives two requests: `<id>` grades the cabinet's temperature at the measured
//! preheat time (driven, like the fryer grade, at the preheat's mean power, the element on
//! throughout) and `<id>-idle` grades the dry idle rate as energy over `kitchengrade`'s 600 s grid
//! (the model's steady loss at the report's idle temperature).
//!
//! As in the other grade tests, a committed request (`requests/<id>.request.json`) must match what
//! the model computes now, number for number (relative 1e-9), and the committed receipts in
//! `data/kitchens/grades/<family>/receipt.jsonl` are `kitchengrade grade` runs over those files.
//! For every holdout request missing or stale the test prints the request it would write, between
//! `--- BEGIN` and `--- END` lines, and a stale one fails the test once all have been rendered
//! (`cargo test -p fs-cli --test kitchen_f2140_grade -- --nocapture`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use fs_airflow::opening::MoistAirState;
use fs_cli::kitchen_appliance::{
    CabinetDay, CabinetSpec, EMISSIVITY_STAINLESS_POLISHED, HoldingCabinet, INCH_M, SHEET_20GA_M,
    SHEET_22GA_M, f_to_k, k_to_f, run_cabinet,
};
use fs_scenario::kitchen::{
    JsonValue, assert_wire_oem_clean, barometric_pressure_pa, parse_canonical_json,
};

/// KQ0 conservation ceiling used by every kitchen grade.
const KQ0_LIMIT: f64 = 1.0e-9;
/// Kitchen family of every reference here.
const FAMILY: &str = "hot-holding-cabinets-and-cambros";
/// The reference the cabinet class is calibrated on: the earliest report.
const CALIBRATION_ID: &str = "f2140-electric-cabinet-1250w-20ft3";
/// Model step [s].
const STEP_S: f64 = 1.0;
/// Loose ruler: the 10% ceiling the other kitchen grades use.
const LOOSE_FRACTION: f64 = 0.10;
/// The grid `kitchengrade` runs the nulls on when a reference has no trace [s].
const GRADER_WINDOW_S: f64 = 600.0;
/// Room relative humidity. The reports give none; a dry cabinet exchanges no vapour with the room,
/// so it moves nothing graded here.
const ROOM_RH: f64 = 0.5;
/// Thermostat differential [K]. The reports give none; the graded preheat runs with the element
/// on throughout and the idle is the steady loss, so it moves nothing graded here.
const DIFFERENTIAL_K: f64 = 1.0;
/// The glass-fiber insulation card.
const INSULATION_PACK: &str = "data/matdb/seed-v1/glass-fiber-insulation-cfast/properties.tsv";

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

// ---------------------------------------------------------------------------------------------
// Reading the brand-free reference files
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

fn inches(v: &JsonValue, path: &str) -> [f64; 3] {
    match at(v, path) {
        JsonValue::Array(xs) if xs.len() == 3 => {
            let mut out = [0.0; 3];
            for (slot, x) in out.iter_mut().zip(xs) {
                let JsonValue::Number(x) = x else {
                    panic!("reference {path} holds a non-number")
                };
                *slot = x * INCH_M;
            }
            out
        }
        other => panic!("reference {path} is not three numbers: {other:?}"),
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

/// Sheet thickness of a manufacturers' standard stainless gauge [m].
fn gauge_m(gauge: f64) -> f64 {
    match gauge as i64 {
        20 => SHEET_20GA_M,
        22 => SHEET_22GA_M,
        g => panic!("no sheet thickness for gauge {g}"),
    }
}

struct Reference {
    id: String,
    file: String,
    raw: JsonValue,
    issued: String,
    measured_w: f64,
    interior_m: [f64; 3],
    exterior_m: [f64; 3],
    liner_m: f64,
    skin_m: f64,
    doors: usize,
    elevation_m: f64,
    room_k: f64,
    final_k: f64,
    duration_s: f64,
    energy_j: f64,
    idle_room_k: f64,
    idle_k: f64,
    idle_w: f64,
}

fn load_reference(path: &Path) -> Reference {
    let raw_text = fs::read_to_string(path).expect("read reference");
    assert_wire_oem_clean(&raw_text).expect("references stay brand-free");
    let raw = parse_canonical_json(&raw_text).expect("reference is JSON");
    assert_eq!(text(&raw, "schema"), "frankensim-kitchen-reference-v1");
    assert_eq!(text(&raw, "family"), FAMILY);
    let file = path
        .file_name()
        .and_then(|f| f.to_str())
        .expect("file name")
        .to_string();
    let id = text(&raw, "id").to_string();
    assert_eq!(format!("{id}.json"), file, "the id names the file");
    let r = Reference {
        id,
        file,
        issued: text(&raw, "source.issued").to_string(),
        measured_w: num(&raw, "appliance.measured_input_w"),
        interior_m: inches(&raw, "appliance.interior_in"),
        exterior_m: inches(&raw, "appliance.exterior_in"),
        liner_m: gauge_m(num(&raw, "appliance.liner_gauge")),
        skin_m: gauge_m(num(&raw, "appliance.skin_gauge")),
        doors: num(&raw, "appliance.doors") as usize,
        elevation_m: num(&raw, "site.elevation_m"),
        room_k: f_to_k(num(&raw, "preheat.ambient_f")),
        final_k: f_to_k(num(&raw, "preheat.final_f")),
        duration_s: num(&raw, "preheat.duration_min") * 60.0,
        energy_j: num(&raw, "preheat.energy_wh") * 3_600.0,
        idle_room_k: f_to_k(num(&raw, "idle.ambient_f")),
        idle_k: f_to_k(num(&raw, "idle.cabinet_f")),
        idle_w: num(&raw, "idle.energy_rate_w"),
        raw,
    };
    // Transcription checks: the normalized idle rate is the rate over the interior volume (from
    // the interior dimensions, which every report's normalized rate follows), the printed volume
    // agrees with those dimensions to half a percent, and the idle temperature is the mean of the
    // three positions, each to the precision printed.
    let volume = r.interior_m.iter().product::<f64>() / (12.0 * INCH_M).powi(3);
    let printed = num(&r.raw, "appliance.interior_volume_ft3");
    assert!(
        (volume / printed - 1.0).abs() < 5.0e-3,
        "{}: interior {volume} ft3 against the printed {printed} ft3",
        r.id
    );
    let normalized = num(&r.raw, "idle.normalized_w_ft3");
    assert!(
        (r.idle_w / volume - normalized).abs()
            <= 0.051 + 0.5 * num(&r.raw, "idle.printed_resolution_w") / volume,
        "{}: idle {} W over {volume} ft3 against {normalized} W/ft3",
        r.id,
        r.idle_w
    );
    let JsonValue::Array(positions) = at(&r.raw, "idle.positions_f") else {
        panic!("{}: idle.positions_f", r.id)
    };
    let mean_f = positions
        .iter()
        .map(|p| match p {
            JsonValue::Number(x) => *x,
            other => panic!("{}: position {other:?}", r.id),
        })
        .sum::<f64>()
        / positions.len() as f64;
    assert!(
        (mean_f - num(&r.raw, "idle.cabinet_f")).abs() <= 0.15,
        "{}: positions average {mean_f} F, the report's cabinet temperature {} F",
        r.id,
        num(&r.raw, "idle.cabinet_f")
    );
    assert!(r.interior_m.iter().zip(&r.exterior_m).all(|(i, e)| e > i));
    r
}

/// The glass-fiber insulation card's conductivity [W/(m K)], specific heat [J/(kg K)] and
/// density [kg/m^3].
fn insulation_card() -> (f64, f64, f64) {
    let raw = fs::read_to_string(repo_root().join(INSULATION_PACK)).expect("insulation card");
    let scalar = |name: &str, unit: &str| {
        raw.lines()
            .map(|l| l.split('\t').collect::<Vec<_>>())
            .find(|c| c.len() >= 6 && c[0] == "scalar" && c[3] == name)
            .map(|c| {
                assert_eq!(c[5], unit, "{name} unit");
                c[4].parse::<f64>().expect("card number")
            })
            .unwrap_or_else(|| panic!("insulation card lacks {name}"))
    };
    (
        scalar("thermal_conductivity", "W/m/K"),
        scalar("specific_heat_capacity", "J/kg/K"),
        scalar("density", "kg/m3"),
    )
}

// ---------------------------------------------------------------------------------------------
// The cabinet class, the model, the calibration
// ---------------------------------------------------------------------------------------------

/// What the calibration report fixes and the holdouts are predicted with.
#[derive(Debug, Clone, Copy)]
struct Class {
    door_edge_w_m_k: f64,
    fittings_j_k_m3: f64,
}

fn spec(r: &Reference, class: Class, element_w: f64) -> CabinetSpec {
    let (k, cp, rho) = insulation_card();
    CabinetSpec {
        interior_m: r.interior_m,
        wall_m: 0.5 * (r.exterior_m[0] - r.interior_m[0]) - r.liner_m - r.skin_m,
        liner_m: r.liner_m,
        skin_m: r.skin_m,
        insulation_k_w_m_k: k,
        insulation_rho_kg_m3: rho,
        insulation_cp_j_kg_k: cp,
        fittings_j_k_m3: class.fittings_j_k_m3,
        doors: r.doors,
        door_m: [r.interior_m[0], r.interior_m[2]],
        door_edge_w_m_k: class.door_edge_w_m_k,
        element_w,
        differential_k: DIFFERENTIAL_K,
        skin_emissivity: EMISSIVITY_STAINLESS_POLISHED,
        pan_water_kg: 0.0,
        humidity_w: 0.0,
        seal_air_kg_s: 0.0,
        hold_k: r.final_k,
    }
}

fn site_pa(r: &Reference) -> f64 {
    barometric_pressure_pa(r.elevation_m).expect("ISA pressure")
}

fn room(t_k: f64) -> MoistAirState {
    MoistAirState::new(t_k, ROOM_RH)
}

/// The preheat at the report's mean power from a cold cabinet in the report's room air.
struct Preheat {
    /// When the inside first reaches the final temperature [s] (`INFINITY`: not within four
    /// measured durations).
    time_s: f64,
    /// Inside temperature at the measured duration, the element on throughout [K].
    end_k: f64,
    max_step_defect_rel: f64,
    energy_residual_rel: f64,
}

fn preheat(r: &Reference, class: Class) -> Preheat {
    let input_w = r.energy_j / r.duration_s;
    let s = spec(r, class, input_w);
    let mut day = CabinetDay {
        room: room(r.room_k),
        p_pa: site_pa(r),
        horizon_s: 4.0 * r.duration_s,
        step_s: STEP_S,
        setpoint_k: r.final_k,
        openings: Vec::new(),
        rh_set: None,
    };
    let crossing = run_cabinet(&s, &day).expect("preheat to the final temperature");
    // Held above anything reached, so the thermostat never cuts the element.
    day.setpoint_k = 399.0;
    day.horizon_s = r.duration_s;
    let on = run_cabinet(&s, &day).expect("preheat to the measured time");
    Preheat {
        time_s: crossing.ready_s.unwrap_or(f64::INFINITY),
        end_k: *on.inside_k.last().expect("steps"),
        max_step_defect_rel: crossing.max_step_defect_rel.max(on.max_step_defect_rel),
        energy_residual_rel: crossing.energy_residual_rel.max(on.energy_residual_rel),
    }
}

fn cabinet(r: &Reference, class: Class) -> HoldingCabinet {
    HoldingCabinet::new(
        &spec(r, class, r.measured_w),
        room(r.idle_room_k),
        site_pa(r),
    )
    .expect("cabinet")
}

/// The cabinet class from the calibration report: the door-edge conductance its dry idle rate
/// leaves after steady conduction through its walls, then the fittings' heat capacity that makes
/// its preheat reach the final temperature at the measured time.
fn calibrate(r: &Reference) -> Class {
    let bare = Class {
        door_edge_w_m_k: 0.0,
        fittings_j_k_m3: 0.0,
    };
    let probe = cabinet(r, bare);
    let (wall_w, _) = probe
        .steady_loss_w(r.idle_k, r.idle_room_k)
        .expect("steady wall loss");
    let perimeter = probe.spec().door_perimeter_m();
    let door_edge_w_m_k = (r.idle_w - wall_w) / ((r.idle_k - r.idle_room_k) * perimeter);
    assert!(
        door_edge_w_m_k > 0.0,
        "{}: the walls alone lose {wall_w:.1} W at idle, more than the measured {} W",
        r.id,
        r.idle_w
    );
    let time = |fittings: f64| {
        preheat(
            r,
            Class {
                door_edge_w_m_k,
                fittings_j_k_m3: fittings,
            },
        )
        .time_s
    };
    let (mut lo, mut hi) = (0.0_f64, 2.0e5_f64);
    assert!(
        time(lo) < r.duration_s,
        "{}: with no fittings the cabinet already takes {:.1} s, past the measured {} s",
        r.id,
        time(lo),
        r.duration_s
    );
    assert!(time(hi) > r.duration_s, "{}: bracket the fittings", r.id);
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if time(mid) < r.duration_s {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Class {
        door_edge_w_m_k,
        fittings_j_k_m3: 0.5 * (lo + hi),
    }
}

// ---------------------------------------------------------------------------------------------
// The grade requests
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

/// What every request of a holdout shares: the model and its assumptions, the cabinet's computed
/// numbers, and the null-baseline inputs but for the start temperature, the target and the power.
struct Shared {
    assumptions: Vec<String>,
    computed: Vec<(String, f64)>,
    /// The whole cabinet's heat capacity as AISI 304 [kg], and that steel's specific heat.
    lumped_kg: f64,
    steel_cp: f64,
    /// Exterior surface [m^2].
    exterior_m2: f64,
}

fn shared(r: &Reference, cal: &Reference, class: Class) -> Shared {
    let cab = cabinet(r, class);
    let sp = cab.spec().clone();
    let (k, cp, rho) = insulation_card();
    let steel_cp = sp.steel_cp_j_kg_k();
    let assumptions = vec![
        format!(
            "Cabinet class calibrated on {} (report {}): the door-edge conductance, {:.6} W/(m K) \
             per metre of door perimeter, is what its dry idle rate leaves after the model's \
             steady conduction through its walls; the fittings inside, {:.1} J/(K m^3) of \
             interior volume, make its preheat at its mean power reach 150 F at its measured \
             time. Both carry over to this cabinet unchanged.",
            cal.id,
            text(&cal.raw, "source.report"),
            class.door_edge_w_m_k,
            class.fittings_j_k_m3
        ),
        format!(
            "Insulation: the glass-fiber card ({INSULATION_PACK}: k = {k} W/(m K), cp = {cp} J/(kg \
             K), density {rho} kg/m^3), {:.2} mm thick all round: half the exterior width less \
             the interior width, less the {:.3} mm liner and {:.3} mm skin. The reports give no \
             thickness.",
            sp.wall_m * 1e3,
            sp.liner_m * 1e3,
            sp.skin_m * 1e3
        ),
        "The blower keeps the air, liner and fittings inside at one temperature; the reports give \
         no circulation speed."
            .to_owned(),
        format!(
            "Each door opens the interior's width and height; {} door(s).",
            sp.doors
        ),
        "The skin is polished stainless (emissivity 0.17) and loses heat by natural convection \
         (Churchill-Chu sides, horizontal-plate top and underside) and radiation to room air \
         at the report's ambient temperature."
            .to_owned(),
        "The dry tests run with the humidity system off and no door opening: no vapour moves."
            .to_owned(),
    ];
    let computed = vec![
        ("interior_volume_m3".to_owned(), sp.interior_volume_m3()),
        ("insulation_m".to_owned(), sp.wall_m),
        ("liner_kg".to_owned(), sp.liner_kg()),
        ("skin_kg".to_owned(), sp.skin_kg()),
        ("insulation_kg".to_owned(), sp.insulation_kg()),
        ("inside_capacity_j_k".to_owned(), cab.inside_capacity_j_k()),
        ("cabinet_capacity_j_k".to_owned(), cab.heat_capacity_j_k()),
        ("door_perimeter_m".to_owned(), sp.door_perimeter_m()),
        ("door_edge_w_m_k".to_owned(), class.door_edge_w_m_k),
        ("fittings_j_k_m3".to_owned(), class.fittings_j_k_m3),
    ];
    Shared {
        assumptions,
        computed,
        lumped_kg: cab.heat_capacity_j_k() / steel_cp,
        steel_cp,
        exterior_m2: sp.area_at_m2(sp.wall_m),
    }
}

/// Null-baseline inputs: the whole cabinet as one lump of AISI 304 heated at `power_w` (efficiency
/// 1) from `t0_k` toward `target_k`. Constant h carries the full power at the target from the
/// room; the FLDT linear ramp reaches the target at the same rate as the nameplate spreadsheet
/// (no time at all when the lump starts at the target, as for idle).
fn physical_inputs(sh: &Shared, t0_k: f64, target_k: f64, room_k: f64, power_w: f64) -> J {
    o(vec![
        ("is_heating", J::B(true)),
        ("initial_temp_k", J::N(t0_k)),
        ("ambient_or_setpoint_k", J::N(target_k)),
        ("rated_power_w", J::N(power_w)),
        ("static_efficiency", J::N(1.0)),
        ("mass_kg", J::N(sh.lumped_kg)),
        ("specific_heat_j_per_kg_k", J::N(sh.steel_cp)),
        (
            "const_h_w_per_m2_k",
            J::N(power_w / (target_k - room_k) / sh.exterior_m2),
        ),
        ("surface_area_m2", J::N(sh.exterior_m2)),
        ("fldt_carrier_phi", J::N(1.0)),
        ("fldt_decay_k_per_s", J::N(0.0)),
        ("fldt_base_duration_s", J::N(0.0)),
        (
            "fldt_slope_s_per_kg",
            J::N(sh.steel_cp * (target_k - t0_k) / power_w),
        ),
        ("fldt_static_yield_loss_pct", J::N(0.0)),
        ("crew_count", J::I(0)),
        ("turns", J::I(0)),
        ("base_dock_out_min", J::N(0.0)),
    ])
}

#[allow(clippy::too_many_arguments)]
fn request(
    r: &Reference,
    id: &str,
    calibration_ids: &[String],
    physical: J,
    reference: J,
    candidate: J,
    conservation: (f64, f64),
    rulers: J,
    sh: &Shared,
    extra: Vec<(String, f64)>,
    notes: Vec<String>,
) -> J {
    let mut computed: Vec<(String, J)> = sh
        .computed
        .iter()
        .chain(&extra)
        .map(|(k, v)| (k.clone(), J::N(*v)))
        .collect();
    computed.push(("site_pressure_pa".into(), J::N(site_pa(r))));
    o(vec![
        ("schema", s("frankensim-kitchen-grade-request-v1")),
        ("family", s(FAMILY)),
        ("scenario_id", s(id)),
        ("scenario_timestamp_utc_s", J::I(utc_midnight_s(&r.issued))),
        ("qualification_tier", s("KQ1")),
        (
            "holdout_manifest",
            J::S(format!("../manifests/{FAMILY}.json")),
        ),
        ("reference_path", J::S(format!("../{}", r.file))),
        (
            "calibration_used_ids",
            J::A(calibration_ids.iter().map(|c| s(c)).collect()),
        ),
        ("physical_inputs", physical),
        ("reference", reference),
        ("candidate", candidate),
        (
            "conservation",
            o(vec![
                ("energy_residual_rel", J::N(conservation.0)),
                ("mass_residual_rel", J::N(conservation.1)),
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
                        "fs-cli kitchen_appliance HoldingCabinet: the inside (air, liner, \
                         fittings) as one blower-mixed node, eight insulation cells from liner \
                         to skin, the skin's natural-convection and radiation film, and the \
                         door-edge conductance, backward Euler at 1 s",
                    ),
                ),
                (
                    "assumptions",
                    J::A(sh.assumptions.iter().map(|a| s(a)).collect()),
                ),
                ("computed", J::O(computed)),
            ]),
        ),
        ("notes", J::A(notes.into_iter().map(J::S).collect())),
    ])
}

/// The preheat request: the cabinet's temperature at the measured preheat time.
fn preheat_request(r: &Reference, cal: &Reference, class: Class) -> (String, J) {
    let sh = shared(r, cal, class);
    let pre = preheat(r, class);
    let input_w = r.energy_j / r.duration_s;
    let (t0, t1, t_pre) = (r.room_k, r.final_k, r.duration_s);
    // Strict ruler: the precision the report prints to (ambient 0.1 F, final temperature 1 F,
    // duration to its printed step, each +/- half a unit, the time turned into a temperature by
    // the mean heating rate), in quadrature. Loose ruler: 10% of the preheat time as a
    // temperature. Both over sqrt(2) for the two-point RMSE.
    let rate_k_s = (t1 - t0) / t_pre;
    let half_step_s = 30.0 * num(&r.raw, "preheat.duration_resolution_min");
    let strict =
        ((0.05_f64 / 1.8).powi(2) + (0.5_f64 / 1.8).powi(2) + (rate_k_s * half_step_s).powi(2))
            .sqrt();
    let rulers = o(vec![(
        "core_rmse_c",
        o(vec![
            ("strict_bound", J::N(strict / 2f64.sqrt())),
            (
                "loose_bound",
                J::N(rate_k_s * LOOSE_FRACTION * t_pre / 2f64.sqrt()),
            ),
        ]),
    )]);
    let trace = |label: &str, end_k: f64| {
        o(vec![
            (
                "core_temp_k",
                o(vec![
                    ("label", s(label)),
                    ("timestamps_s", J::A(vec![J::N(0.0), J::N(t_pre)])),
                    ("values", J::A(vec![J::N(t0), J::N(end_k)])),
                    ("unit", s("K")),
                ]),
            ),
            ("scalars", o(vec![])),
        ])
    };
    let extra = vec![
        ("preheat_mean_input_w".to_owned(), input_w),
        ("measured_time_s".to_owned(), t_pre),
        ("predicted_time_s".to_owned(), pre.time_s),
        ("measured_energy_j".to_owned(), r.energy_j),
        ("predicted_energy_j".to_owned(), input_w * pre.time_s),
        ("max_step_defect_rel".to_owned(), pre.max_step_defect_rel),
    ];
    let calibration_ids = vec![CALIBRATION_ID.to_owned(), format!("{CALIBRATION_ID}-idle")];
    let notes = vec![
        format!(
            "Reference: report {}'s preheat, {} F to {} F in {} min using {} Wh. The graded \
             observable is the cabinet's temperature at the measured time; both the model and \
             the nulls are driven at the preheat's mean power ({input_w:.1} W, energy over \
             duration), the model's element on throughout.",
            text(&r.raw, "source.report"),
            num(&r.raw, "preheat.ambient_f"),
            num(&r.raw, "preheat.final_f"),
            num(&r.raw, "preheat.duration_min"),
            num(&r.raw, "preheat.energy_wh"),
        ),
        "Nulls: the whole cabinet (inside, insulation and skin) as one lump of AISI 304 at the \
         model's heat capacity, heated at the mean power toward the final temperature."
            .to_owned(),
        "All three reports were read before the model was written; the calibration choice (one \
         cabinet, the earliest; door-edge conductance per metre and fittings per unit volume) was \
         fixed before the holdouts were run through it."
            .to_owned(),
    ];
    let req = request(
        r,
        &r.id,
        &calibration_ids,
        physical_inputs(&sh, t0, t1, r.room_k, input_w),
        trace("measured cabinet temperature", t1),
        trace("model cabinet inside temperature", pre.end_k),
        (pre.energy_residual_rel, 0.0),
        rulers,
        &sh,
        extra,
        notes,
    );
    (r.id.clone(), req)
}

/// The idle request: the dry idle rate as energy over the grader's window.
fn idle_request(r: &Reference, cal: &Reference, class: Class) -> (String, J) {
    let sh = shared(r, cal, class);
    let (wall_w, edge_w) = cabinet(r, class)
        .steady_loss_w(r.idle_k, r.idle_room_k)
        .expect("steady loss");
    let rate_w = wall_w + edge_w;
    let id = format!("{}-idle", r.id);
    let to_kwh = GRADER_WINDOW_S / 3.6e6;
    let half_print_w = 0.5 * num(&r.raw, "idle.printed_resolution_w");
    let rulers = o(vec![(
        "energy_kwh",
        o(vec![
            ("strict_bound", J::N(half_print_w * to_kwh)),
            ("loose_bound", J::N(LOOSE_FRACTION * r.idle_w * to_kwh)),
        ]),
    )]);
    let energy = |w: f64| {
        o(vec![(
            "scalars",
            o(vec![("energy_j", J::N(w * GRADER_WINDOW_S))]),
        )])
    };
    let extra = vec![
        ("predicted_idle_rate_w".to_owned(), rate_w),
        ("predicted_wall_loss_w".to_owned(), wall_w),
        ("predicted_door_edge_loss_w".to_owned(), edge_w),
        ("measured_idle_rate_w".to_owned(), r.idle_w),
        ("grader_window_s".to_owned(), GRADER_WINDOW_S),
    ];
    let calibration_ids = vec![CALIBRATION_ID.to_owned(), format!("{CALIBRATION_ID}-idle")];
    let notes = vec![
        format!(
            "Reference: report {}'s dry idle, the cabinet holding an average {} F (positions \
             {}) in {} F room air at {} W. The graded observable is that rate as energy over \
             {GRADER_WINDOW_S} s, the grid kitchengrade runs the nulls on when the reference has \
             no trace. The candidate is the model's steady loss holding the report's idle \
             temperature: the electric power a thermostat's whole cycles average to.",
            text(&r.raw, "source.report"),
            num(&r.raw, "idle.cabinet_f"),
            json_list(at(&r.raw, "idle.positions_f")),
            num(&r.raw, "idle.ambient_f"),
            r.idle_w,
        ),
        "Nulls: the whole cabinet as one lump of AISI 304 starting at and held at the idle \
         temperature at the measured input rate."
            .to_owned(),
    ];
    let req = request(
        r,
        &id,
        &calibration_ids,
        physical_inputs(&sh, r.idle_k, r.idle_k, r.idle_room_k, r.measured_w),
        energy(r.idle_w),
        energy(rate_w),
        (0.0, 0.0),
        rulers,
        &sh,
        extra,
        notes,
    );
    (id, req)
}

fn json_list(v: &JsonValue) -> String {
    match v {
        JsonValue::Array(xs) => xs
            .iter()
            .map(|x| match x {
                JsonValue::Number(n) => format!("{n}"),
                other => format!("{other:?}"),
            })
            .collect::<Vec<_>>()
            .join(", "),
        other => format!("{other:?}"),
    }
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

fn references() -> (PathBuf, Vec<Reference>) {
    let dir = repo_root().join("data/kitchens/references/astm-f2140");
    let mut paths: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("references directory")
        .map(|e| e.expect("dir entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    paths.sort();
    let refs: Vec<Reference> = paths.iter().map(|p| load_reference(p)).collect();
    assert!(refs.len() >= 2, "a calibration and at least one holdout");
    (dir, refs)
}

#[test]
fn the_calibration_reproduces_its_own_cabinet_and_the_class_is_physical() {
    let (_, refs) = references();
    let cal = refs
        .iter()
        .find(|r| r.id == CALIBRATION_ID)
        .expect("calibration reference");
    let class = calibrate(cal);
    let pre = preheat(cal, class);
    let (wall, edge) = cabinet(cal, class)
        .steady_loss_w(cal.idle_k, cal.idle_room_k)
        .expect("steady loss");
    println!(
        "case=f2140-calibration id={} door_edge_w_m_k={:.4} fittings_j_k_m3={:.1} preheat_s={:.2} \
         (measured {}) idle_w={:.2} (walls {wall:.2}, edges {edge:.2}; measured {}) \
         end_f={:.2} defect={:.2e} residual={:.2e}",
        cal.id,
        class.door_edge_w_m_k,
        class.fittings_j_k_m3,
        pre.time_s,
        cal.duration_s,
        wall + edge,
        cal.idle_w,
        k_to_f(pre.end_k),
        pre.max_step_defect_rel,
        pre.energy_residual_rel
    );
    assert!((pre.time_s - cal.duration_s).abs() < 0.5, "{}", pre.time_s);
    assert!(((wall + edge) - cal.idle_w).abs() < 1.0e-6 * cal.idle_w);
    // The temperature at the measured time is the final temperature, to the bisection's
    // tolerance turned into kelvin by the heating rate there.
    assert!((pre.end_k - cal.final_k).abs() < 0.1, "{}", pre.end_k);
    assert!(pre.max_step_defect_rel < KQ0_LIMIT && pre.energy_residual_rel < KQ0_LIMIT);
    // The class is physical: positive, and no more than a few kilograms of steel per litre.
    assert!(class.door_edge_w_m_k > 0.0 && class.door_edge_w_m_k < 10.0);
    assert!(class.fittings_j_k_m3 >= 0.0 && class.fittings_j_k_m3 < 1.0e5);
}

#[test]
fn f2140_grade_requests_match_the_cabinet_model() {
    let (dir, refs) = references();
    let cal = refs
        .iter()
        .find(|r| r.id == CALIBRATION_ID)
        .expect("calibration reference");
    let class = calibrate(cal);
    let mut graded: BTreeMap<String, bool> = BTreeMap::new();
    let mut stale = Vec::new();
    for r in refs.iter().filter(|r| r.id != CALIBRATION_ID) {
        let pre = preheat(r, class);
        let (wall, edge) = cabinet(r, class)
            .steady_loss_w(r.idle_k, r.idle_room_k)
            .expect("steady loss");
        println!(
            "case=f2140-holdout id={} preheat_s={:.1} (measured {:.1}, {:+.1}%) end_f={:.2} \
             (measured {}) idle_w={:.1} (measured {}, {:+.1}%) defect={:.2e}",
            r.id,
            pre.time_s,
            r.duration_s,
            100.0 * (pre.time_s / r.duration_s - 1.0),
            k_to_f(pre.end_k),
            k_to_f(r.final_k),
            wall + edge,
            r.idle_w,
            100.0 * ((wall + edge) / r.idle_w - 1.0),
            pre.max_step_defect_rel
        );
        for (id, request) in [preheat_request(r, cal, class), idle_request(r, cal, class)] {
            let rendered = json_text(&request);
            assert_wire_oem_clean(&rendered).expect("grade request must stay brand-free");
            let committed_path = dir.join("requests").join(format!("{id}.request.json"));
            let fresh = match fs::read_to_string(&committed_path) {
                Ok(raw) => {
                    let committed = parse_canonical_json(&raw).expect("committed request is JSON");
                    let mut diffs = Vec::new();
                    same(&request, &committed, "", &mut diffs);
                    if !diffs.is_empty() {
                        stale.push(format!(
                            "{} no longer matches the model:\n{}",
                            committed_path.display(),
                            diffs.join("\n")
                        ));
                    }
                    diffs.is_empty()
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
                Err(e) => panic!("read {}: {e}", committed_path.display()),
            };
            if !fresh {
                println!(
                    "--- BEGIN {id}.request.json ---\n{rendered}--- END {id}.request.json ---"
                );
            }
            graded.insert(id, fresh);
        }
    }
    println!("F2140 requests: {graded:?}");
    assert!(
        stale.is_empty(),
        "make these requests and their receipts again (the model's requests are printed above):\n{}",
        stale.join("\n\n")
    );
}
