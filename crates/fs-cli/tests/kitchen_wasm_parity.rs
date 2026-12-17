//! Native side of the browser build's parity (bead `frankensim-hzfis.17`).
//!
//! `frankensim kitchen-run` and `frankensim kitchen-whatif` run on the five exemplar kitchens'
//! fixtures in `tests/kitchen_wasm_parity/` (each a request with a production month, a tariff,
//! emission factors and a service, and a change set of two tariff and calendar options). The
//! SHA-256 of every file they write must equal `parity.json`, which
//! `apps/kitchen-lab/tests/run_parity.test.mjs` checks the WASM build's output against: equal
//! digests on both sides mean byte-identical reports. One log line per exemplar (digests, bytes,
//! wall ms); on a mismatch the test prints the digests it computed as `parity.json`.
//!
//! Equal digests alone could certify the same fallback on both sides, so the physics has to be
//! seen running first (frankensim-jm0o9.2.1). The five exemplars run every appliance on a duty
//! fraction; `commissary_models_3200` is the commissary with its twin fryer made electric and an
//! appliance-day model for it and for a six-burner range, so the fryer's thermostat, sensor lag
//! and vat audit and the range's burners and pot run on both sides. Before its digests are
//! compared, every model its request declares must have run: on every day type a row with the
//! model's step count (every step of the day on the schedule's grid) and its energy books
//! (preheat, idle, cooking and standby kWh) closing on the metered electricity and gas, and on
//! some day a preheat and a thermostat or burner cycle. A declared model that never ran fails that
//! check, and more oil in the fryer moves both the digest and the fryer's preheat energy.
//! `commissary_fried_3200` adds baskets of frozen fries to that fryer: the food cards compiled into
//! the build (frankensim-jm0o9.2.2) let the browser run them, and a model with loads on a day type
//! must show cooking energy that day (the food was in the oil). `commissary_lpg_3200` puts the
//! range on infrared heads burning propane (frankensim-jm0o9.2.11), its stock pot filled to 30 lb
//! (the infrared heads boil a 20 lb fill dry before the range's day ends, which kitchen-run
//! refuses): a gas hob's row must carry its burner's exhaust, ungraded, with carbon dioxide on any
//! day it fired, and a burner or fuel no reference measured must not carry its family's grade.
//! `commissary_induction_3200` replaces that range with a six-zone induction range under cast-iron
//! pans (frankensim-jm0o9.2.10): the induction family's own fixture, and a pan no reference
//! measured is ungraded too. `commissary_oven_3200` runs one of the commissary's roll-in
//! combination ovens on the convection oven's appliance-day model (frankensim-hzfis.4.5), with a
//! load of whole russets on its racks: the oven family's own fixture. Its idle and preheat are
//! illustrative request inputs, not a measured unit's, and a 37 kW, 20-pan roll-in lies outside
//! both graded oven envelopes, so its row is ungraded. `commissary_griddle_3200` makes the
//! commissary's 48 in gas griddle electric, on its own branch circuit, and runs it on the electric
//! griddle's appliance-day model (frankensim-hzfis.4.6) with six lunch loads of frozen patties:
//! the griddle family's own fixture. Its plate, idle and preheat are the F1275 unit's widened to
//! 48 in at the same input per square foot (illustrative, not a measured 48 in unit's); its input,
//! surface and set point lie inside the F1275 envelope, so its production-day row, cooking the
//! quarter-pound patties that envelope names, carries that grade. `commissary_cabinet_3200` runs
//! the commissary's three holding cabinets on the holding cabinet's appliance-day model
//! (frankensim-hzfis.4.7) as the F2140 calibration cabinet, its construction, idle and preheat as
//! its report and sheet print them, with a door opening every 10 minutes through the two busy
//! periods (illustrative): the cabinet family's own fixtures, graded inside the F2140 envelopes.
//! `commissary_combi_3200` gives the oven exemplar's roll-in its steam generator (frankensim-
//! hzfis.4.8), the F2861 combi's generator and steam idle scaled to it (illustrative), and runs it
//! on steam from its 05:30 switch-on to 07:30: a combination oven's steam mode on both sides.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use fs_cli::frustum_parity::sha256_hex;
use fs_cli::kitchen_run::KITCHEN_RUN_REPORT_FILE;
use fs_cli::kitchen_whatif::{KITCHEN_WHATIF_FILE, KITCHEN_WHATIF_HTML};
use fs_scenario::kitchen::{JsonValue, parse_canonical_json, write_canonical_json};

const FROST_EXEMPLAR: &str = "commissary_frost_3200";
const EXEMPLARS: [&str; 15] = [
    "mall_qsr_400",
    "mall_fan_400",
    "freestanding_qsr_1450",
    "fast_casual_1100",
    "fine_dining_950",
    "commissary_catering_3200",
    "commissary_models_3200",
    "commissary_fried_3200",
    "commissary_lpg_3200",
    "commissary_induction_3200",
    "commissary_oven_3200",
    "commissary_griddle_3200",
    "commissary_cabinet_3200",
    "commissary_combi_3200",
    FROST_EXEMPLAR,
];

/// The exemplar whose appliances run their physics models.
const PHYSICS_EXEMPLAR: &str = "commissary_models_3200";

/// The exemplar whose range burns propane on infrared heads.
const LPG_EXEMPLAR: &str = "commissary_lpg_3200";

/// The exemplar whose range is an induction range under cast-iron pans.
const INDUCTION_EXEMPLAR: &str = "commissary_induction_3200";

/// The exemplar whose roll-in combination oven runs the convection oven's model.
const OVEN_EXEMPLAR: &str = "commissary_oven_3200";

/// The exemplar whose griddle, made electric, runs the electric griddle's model.
const GRIDDLE_EXEMPLAR: &str = "commissary_griddle_3200";

/// The exemplar whose three holding cabinets run the holding cabinet's model.
const CABINET_EXEMPLAR: &str = "commissary_cabinet_3200";

/// The exemplar whose roll-in combination oven runs on its steam generator for a morning.
const COMBI_EXEMPLAR: &str = "commissary_combi_3200";

/// The exemplars that run a fryer and a range model (the second with fried loads, the third with
/// an infrared propane range, the fourth with an induction range, the fifth with an oven model
/// too, the sixth with a griddle model too, the seventh with three cabinet models too, the
/// eighth with a combination oven's model too).
const PHYSICS_EXEMPLARS: [&str; 9] = [
    PHYSICS_EXEMPLAR,
    "commissary_fried_3200",
    LPG_EXEMPLAR,
    INDUCTION_EXEMPLAR,
    OVEN_EXEMPLAR,
    GRIDDLE_EXEMPLAR,
    CABINET_EXEMPLAR,
    COMBI_EXEMPLAR,
    FROST_EXEMPLAR,
];

/// One therm [kWh] (105.505585 MJ, the HHV therm the bill uses).
const THERM_KWH: f64 = 105_505_585.257_6 / 3.6e6;

/// The report rounds kWh and therms to three decimals: a book of four phases and the electric
/// meter carries five half-Wh roundings and the gas meter one half-millitherm.
const BOOK_SLACK_KWH: f64 = 5.0 * 0.000_5 + 0.000_5 * THERM_KWH;

/// A day [s].
const DAY_S: f64 = 86_400.0;

fn key<'a>(v: &'a JsonValue, k: &str) -> Option<&'a JsonValue> {
    match v {
        JsonValue::Object(m) => m.get(k),
        _ => None,
    }
}

fn object_mut<'a>(v: &'a mut JsonValue, path: &[&str]) -> &'a mut BTreeMap<String, JsonValue> {
    let mut v = v;
    for k in path {
        let JsonValue::Object(m) = v else {
            panic!("{k}: not inside an object");
        };
        v = m.get_mut(*k).unwrap_or_else(|| panic!("no {k}"));
    }
    match v {
        JsonValue::Object(m) => m,
        _ => panic!("{path:?} is not an object"),
    }
}

/// What each appliance model the request schedules did, read from the report's bill, or why it
/// did not run. Every fixture `operation.schedule.models` names needs, on every day type, a row
/// with its model's step count (one step per schedule step over the whole day) and its energy
/// books (preheat, idle, cooking and standby kWh, adding up to the metered electricity and gas),
/// and on some day type a preheat and at least one thermostat or burner cycle. A day type that
/// gives a model food loads must show that model cooking that day. A gas hob's row carries its
/// burner's exhaust, labelled `ungraded`, with carbon dioxide on any day it preheated; a burner
/// head or fuel other than the graded open top on natural gas, or an induction pan other than the
/// graded tri-ply at the pot's diameter, labels its whole row `ungraded`.
#[allow(clippy::too_many_lines)]
fn physics_coverage(request: &JsonValue, report: &JsonValue) -> Result<Vec<String>, String> {
    let schedule = key(request, "operation").and_then(|o| key(o, "schedule"));
    let loads_on = |day_type: &str, id: &str| match schedule
        .and_then(|s| key(s, "day_types"))
        .and_then(|d| key(d, day_type))
        .and_then(|d| key(d, "appliances"))
        .and_then(|a| key(a, id))
        .and_then(|a| key(a, "loads"))
    {
        Some(JsonValue::Array(loads)) => loads.len(),
        _ => 0,
    };
    let Some(JsonValue::Object(models)) = schedule.and_then(|s| key(s, "models")) else {
        return Ok(Vec::new());
    };
    let Some(JsonValue::Number(step_s)) = schedule.and_then(|s| key(s, "step_s")) else {
        return Err("the request's schedule has no step_s".to_owned());
    };
    let day_steps = (DAY_S / step_s).ceil();
    let Some(JsonValue::Array(days)) = key(report, "bill").and_then(|b| key(b, "day_types")) else {
        return Err("the report has no bill.day_types".to_owned());
    };
    let mut ran = Vec::new();
    for (id, model) in models {
        let word = |k: &str| match key(model, k) {
            Some(JsonValue::String(s)) => Some(s.as_str()),
            _ => None,
        };
        let gas_hob = word("kind") == Some("gas_hob");
        let fryer = word("kind") == Some("fryer");
        let unmeasured = !matches!(word("burner"), None | Some("open_top"))
            || !matches!(word("fuel"), None | Some("natural_gas"))
            || !matches!(word("pan"), None | Some("tri_ply_stainless"))
            || key(model, "pan_base_diameter_m").is_some();
        let (mut operated, mut cycles, mut preheat_kwh, mut metered_kwh) = (false, 0.0, 0.0, 0.0);
        let (mut steps, mut loads, mut cooking_kwh, mut co2_kg) = (0.0, 0, 0.0, 0.0);
        let (mut steam_kg, mut oil_taken_kg) = (0.0, 0.0);
        for day in days {
            let Some(JsonValue::String(day_type)) = key(day, "day_type") else {
                return Err("a bill day type has no name".to_owned());
            };
            let Some(JsonValue::Array(rows)) = key(day, "appliances") else {
                return Err("a bill day type has no appliances".to_owned());
            };
            let row = rows
                .iter()
                .find(|r| matches!(key(r, "fixture_id"), Some(JsonValue::String(f)) if f == id))
                .ok_or_else(|| format!("{id}: no appliance row on a day type"))?;
            let book = |k: &str| match key(row, k) {
                Some(JsonValue::Number(x)) => Ok(*x),
                _ => Err(format!("{id}: its row has no {k}, so no model ran it")),
            };
            let day_type_steps = book("steps")?;
            if (day_type_steps - day_steps).abs() > 0.5 {
                return Err(format!(
                    "{id}: its model ran {day_type_steps} steps of a {day_steps}-step day"
                ));
            }
            let (p, i, c, s, n) = (
                book("preheat_kwh")?,
                book("idle_kwh")?,
                book("cooking_kwh")?,
                book("standby_kwh")?,
                book("cycles")?,
            );
            let metered = book("electric_kwh")? + book("gas_therm")? * THERM_KWH;
            let phases = p + i + c + s;
            if (phases - metered).abs() > BOOK_SLACK_KWH {
                return Err(format!(
                    "{id}: its phases add to {phases:.3} kWh against {metered:.3} kWh metered"
                ));
            }
            let day_loads = loads_on(day_type, id);
            if day_loads > 0 && c <= 0.0 {
                return Err(format!(
                    "{id}: {day_loads} loads on {day_type} but no cooking energy, so no food ran"
                ));
            }
            let ungraded = |v: &JsonValue| matches!(key(v, "basis"), Some(JsonValue::String(b)) if b == "ungraded");
            if unmeasured && !ungraded(row) {
                return Err(format!(
                    "{id}: no reference measured its burner or pan, but its row is labelled {:?}",
                    key(row, "basis")
                ));
            }
            if gas_hob {
                let x = key(row, "burner_exhaust")
                    .ok_or_else(|| format!("{id}: a gas hob's row has no burner_exhaust"))?;
                if !ungraded(x) {
                    return Err(format!(
                        "{id}: its burner exhaust is labelled {:?}, not ungraded",
                        key(x, "basis")
                    ));
                }
                let Some(JsonValue::Number(co2)) = key(x, "co2_kg") else {
                    return Err(format!("{id}: its burner exhaust has no co2_kg"));
                };
                if p > 0.0 && *co2 <= 0.0 {
                    return Err(format!(
                        "{id}: its burner fired on {day_type} but its exhaust carries no CO2"
                    ));
                }
                co2_kg += co2;
            }
            // frankensim-jm0o9.2.8: a fried load's steam goes into the vat's oil and the oil it
            // takes comes out, so a day with loads shows both, and a day without shows neither.
            if fryer {
                let x = key(row, "fry_streams")
                    .ok_or_else(|| format!("{id}: a fryer's row has no fry_streams"))?;
                if !ungraded(x) {
                    return Err(format!(
                        "{id}: its food streams are labelled {:?}, not ungraded",
                        key(x, "basis")
                    ));
                }
                let (Some(JsonValue::Number(steam)), Some(JsonValue::Number(oil))) =
                    (key(x, "steam_kg"), key(x, "oil_taken_kg"))
                else {
                    return Err(format!(
                        "{id}: its food streams have no steam_kg or oil_taken_kg"
                    ));
                };
                // Each stream on its own: steam with no food, or oil taken with no food, is
                // as wrong as food with neither.
                if (day_loads > 0) != (*steam > 0.0) || (day_loads > 0) != (*oil > 0.0) {
                    return Err(format!(
                        "{id}: {day_loads} loads on {day_type}, but {steam} kg of steam into its \
                         oil and {oil} kg of oil taken out"
                    ));
                }
                steam_kg += steam;
                oil_taken_kg += oil;
            }
            operated |= p > 0.0 && n > 0.0;
            steps += day_type_steps;
            loads += day_loads;
            cycles += n;
            preheat_kwh += p;
            cooking_kwh += c;
            metered_kwh += metered;
        }
        if !operated {
            return Err(format!(
                "{id}: its model is declared but never ran (no preheat and no cycle on any day type)"
            ));
        }
        let exhaust = if gas_hob {
            format!(":co2_kg={co2_kg:.3}")
        } else if fryer {
            format!(":steam_kg={steam_kg:.3}:oil_taken_kg={oil_taken_kg:.3}")
        } else {
            String::new()
        };
        ran.push(format!(
            "{id}:steps={steps}:cycles={cycles}:loads={loads}:preheat_kwh={preheat_kwh:.3}:\
             cooking_kwh={cooking_kwh:.3}:metered_kwh={metered_kwh:.3}{exhaust}"
        ));
    }
    Ok(ran)
}

fn json_file(path: &Path) -> JsonValue {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    parse_canonical_json(&text).unwrap_or_else(|e| panic!("{}: {e:?}", path.display()))
}

/// `kitchen-run` on `request`, written to a scratch directory under `case`: the report's bytes.
fn run_report(case: &str, request: &JsonValue) -> Vec<u8> {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("kitchen_wasm_parity_physics");
    fs::create_dir_all(&dir).expect("scratch directory");
    let path = dir.join(format!("{case}.request.json"));
    fs::write(
        &path,
        write_canonical_json(request).expect("encode request"),
    )
    .expect("write request");
    let out = dir.join(case);
    frankensim(&[Path::new("kitchen-run"), &path, &out]);
    file(&out, KITCHEN_RUN_REPORT_FILE)
}

fn report_of(bytes: &[u8]) -> JsonValue {
    parse_canonical_json(std::str::from_utf8(bytes).expect("utf-8 report")).expect("report JSON")
}

/// The bill rows of fixture `id`, one per day type.
fn rows_of(report: &JsonValue, id: &str) -> Vec<JsonValue> {
    let Some(JsonValue::Array(days)) = key(report, "bill").and_then(|b| key(b, "day_types")) else {
        panic!("bill.day_types");
    };
    days.iter()
        .filter_map(|d| match key(d, "appliances") {
            Some(JsonValue::Array(rows)) => rows
                .iter()
                .find(|r| matches!(key(r, "fixture_id"), Some(JsonValue::String(f)) if f == id))
                .cloned(),
            _ => None,
        })
        .collect()
}

// G0/G3: the humid day must actually deposit, melt, drain and regain capacity.
// The same room with the door shut is the zero-ingress control.
#[test]
fn walk_in_door_moisture_costs_capacity_and_defrost_recovers_it() {
    let request = json_file(&fixtures().join(format!("{FROST_EXEMPLAR}.request.json")));
    let report = report_of(&run_report("freezer-frost", &request));
    let array = |v: &JsonValue, k: &str| match key(v, k) {
        Some(JsonValue::Array(a)) => a.clone(),
        _ => panic!("missing {k}"),
    };
    let rooms = array(key(&report, "cold_rooms").expect("cold rooms"), "rooms");
    let days = array(
        key(&rooms[0], "door_discipline").expect("door days"),
        "days",
    );
    assert_eq!(days.len(), 5);
    for day in &days {
        let frost = key(day, "frost").expect("evaporator ran");
        assert_eq!(
            key(frost, "basis"),
            Some(&JsonValue::String("ungraded".into()))
        );
        let value = |k| match key(frost, k) {
            Some(JsonValue::Number(n)) => *n,
            _ => panic!("missing {k}"),
        };
        assert_eq!(value("steps"), 1440.0);
        assert!(value("energy_defect_j") < 1e-4);
        assert!(value("water_defect_kg") < 1e-10);
        assert_eq!(value("coil_defrost_kwh"), 2.4);
        if matches!(key(day, "variant"), Some(JsonValue::String(v)) if v == "doors_shut") {
            assert_eq!(value("drained_kg"), 0.0);
            assert_eq!(value("min_air_capacity_w"), value("clean_air_capacity_w"));
        } else {
            assert!(value("peak_frost_kg") > 0.0 && value("drained_kg") > 0.0);
            assert!(value("min_air_capacity_w") <= value("before_defrost_air_capacity_w"));
            assert!(value("before_defrost_air_capacity_w") < value("after_defrost_air_capacity_w"));
            assert!(value("after_defrost_air_capacity_w") <= value("clean_air_capacity_w"));
        }
    }
}

/// Schema of `parity.json`.
const PARITY_SCHEMA: &str = "frankensim.kitchen_wasm_parity.v1";

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/kitchen_wasm_parity")
}

fn frankensim(args: &[&Path]) {
    let out = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(args)
        .output()
        .expect("run frankensim");
    assert!(
        out.status.success(),
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn file(dir: &Path, name: &str) -> Vec<u8> {
    fs::read(dir.join(name)).unwrap_or_else(|e| panic!("read {name}: {e}"))
}

fn digest(bytes: &[u8]) -> JsonValue {
    JsonValue::String(sha256_hex(bytes))
}

fn size(bytes: &[u8]) -> JsonValue {
    JsonValue::Number(bytes.len() as f64)
}

#[test]
fn native_reports_match_the_digests_the_wasm_build_is_checked_against() {
    let dir = fixtures();
    let out_root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("kitchen_wasm_parity");
    let mut cases = BTreeMap::new();
    for name in EXEMPLARS {
        let request = dir.join(format!("{name}.request.json"));
        let changes = dir.join(format!("{name}.changes.json"));
        let (run_dir, whatif_dir) = (
            out_root.join(name).join("run"),
            out_root.join(name).join("whatif"),
        );
        let started = Instant::now();
        frankensim(&[Path::new("kitchen-run"), &request, &run_dir]);
        let run_ms = started.elapsed().as_millis();
        let started = Instant::now();
        frankensim(&[Path::new("kitchen-whatif"), &request, &changes, &whatif_dir]);
        let whatif_ms = started.elapsed().as_millis();
        let run_json = file(&run_dir, KITCHEN_RUN_REPORT_FILE);
        let whatif_json = file(&whatif_dir, KITCHEN_WHATIF_FILE);
        let html = file(&whatif_dir, KITCHEN_WHATIF_HTML);
        let (req_bytes, changes_bytes) = (
            fs::read(&request).expect("request"),
            fs::read(&changes).expect("changes"),
        );
        let report = report_of(&run_json);
        if name == "mall_fan_400" {
            let vent = key(&report, "ventilation").expect("ventilation ran");
            let Some(JsonValue::Array(hoods)) = key(vent, "hoods") else { panic!("no hoods") };
            let fan = key(&hoods[0], "exhaust_fan").expect("fan ran");
            assert!(matches!(key(fan, "volume_flow_m3_s"), Some(JsonValue::Number(q)) if (q - 2.0).abs() < 1e-9));
            assert!(matches!(key(fan, "electrical_power_w"), Some(JsonValue::Number(w)) if *w > 0.0));
        }
        let physics = physics_coverage(&json_file(&request), &report)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        if PHYSICS_EXEMPLARS.contains(&name) {
            let models = match name {
                OVEN_EXEMPLAR | GRIDDLE_EXEMPLAR | COMBI_EXEMPLAR => 3,
                CABINET_EXEMPLAR => 5,
                _ => 2,
            };
            assert_eq!(
                physics.len(),
                models,
                "{name} runs a fryer and a range model (and the oven, griddle and combi exemplars \
                 their oven's, griddle's and combi's, the cabinet exemplar its three cabinets'): \
                 {physics:?}"
            );
        }
        println!(
            "case=kitchen-wasm-parity side=native exemplar={name} request_sha256={} \
             kitchen_run_sha256={} whatif_sha256={} report_html_sha256={} kitchen_run_bytes={} \
             whatif_bytes={} report_html_bytes={} run_ms={run_ms} whatif_ms={whatif_ms} \
             physics={}",
            sha256_hex(&req_bytes),
            sha256_hex(&run_json),
            sha256_hex(&whatif_json),
            sha256_hex(&html),
            run_json.len(),
            whatif_json.len(),
            html.len(),
            if physics.is_empty() {
                "duty-fractions-only".to_owned()
            } else {
                physics.join(",")
            },
        );
        let case: BTreeMap<String, JsonValue> = [
            ("request_sha256", digest(&req_bytes)),
            ("changes_sha256", digest(&changes_bytes)),
            ("kitchen_run_sha256", digest(&run_json)),
            ("kitchen_run_bytes", size(&run_json)),
            ("kitchen_whatif_sha256", digest(&whatif_json)),
            ("kitchen_whatif_bytes", size(&whatif_json)),
            ("report_html_sha256", digest(&html)),
            ("report_html_bytes", size(&html)),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
        cases.insert(name.to_owned(), JsonValue::Object(case));
    }
    let parity = JsonValue::Object(
        [
            (
                "schema".to_owned(),
                JsonValue::String(PARITY_SCHEMA.to_owned()),
            ),
            ("cases".to_owned(), JsonValue::Object(cases)),
        ]
        .into_iter()
        .collect(),
    );
    let computed = write_canonical_json(&parity).expect("encode parity");
    let committed = fs::read_to_string(dir.join("parity.json")).unwrap_or_default();
    if committed.trim_end() != computed {
        println!("BEGIN parity.json\n{computed}\nEND parity.json");
    }
    assert_eq!(
        committed.trim_end(),
        computed,
        "the native reports' digests differ from tests/kitchen_wasm_parity/parity.json"
    );
}

/// The planted negative: a gas-hob model declared for the second range, which no day type
/// switches on, fails the physics check by name, although kitchen-run reports it.
#[test]
fn a_declared_model_that_never_runs_fails_the_physics_check() {
    let mut request = json_file(&fixtures().join(format!("{PHYSICS_EXEMPLAR}.request.json")));
    let range =
        object_mut(&mut request, &["operation", "schedule", "models"])["range-6b-1"].clone();
    object_mut(&mut request, &["operation", "schedule", "models"])
        .insert("range-6b-2".to_owned(), range);
    object_mut(
        &mut request,
        &[
            "operation",
            "schedule",
            "day_types",
            "production",
            "typed_duty",
            "fixtures",
        ],
    )
    .remove("range-6b-2")
    .expect("the second range runs a duty fraction in the fixture");
    let report = report_of(&run_report("declared-never-run", &request));
    let err = physics_coverage(&request, &report).expect_err("a model that never ran is caught");
    println!("case=kitchen-wasm-parity-negative error={err}");
    // The model's own reason, not another of the rule's (a missing row or a step-count
    // mismatch would also start with the model's id).
    assert!(
        err.starts_with("range-6b-2: ") && err.contains("declared but never ran"),
        "{err}"
    );
}

/// The planted negative of the food rule: the fried exemplar's loads read against the report of
/// the same kitchen without them (no basket went in, so the fryer never cooked) fail by name.
#[test]
fn loads_without_cooking_energy_fail_the_physics_check() {
    let fried = json_file(&fixtures().join("commissary_fried_3200.request.json"));
    let plain = json_file(&fixtures().join(format!("{PHYSICS_EXEMPLAR}.request.json")));
    let report = report_of(&run_report("no-food", &plain));
    let err = physics_coverage(&fried, &report).expect_err("loads that never cooked are caught");
    println!("case=kitchen-wasm-parity-negative-food error={err}");
    assert!(
        err.starts_with("fryer-twin-1: 32 loads on production but no cooking energy"),
        "{err}"
    );
    // The food-stream rule's (frankensim-jm0o9.2.8): steam booked into a fryer's oil on a day
    // it fried nothing.
    physics_coverage(&plain, &report).expect("the kitchen without food passes");
    let mut planted = report.clone();
    plant_fry_steam(&mut planted, "production", "fryer-twin-1", 0.5);
    let err = physics_coverage(&plain, &planted).expect_err("steam without food is caught");
    println!("case=kitchen-wasm-parity-negative-steam error={err}");
    assert!(
        err.starts_with("fryer-twin-1: 0 loads on production, but 0.5 kg of steam"),
        "{err}"
    );
}

/// Set `fixture`'s `fry_streams.steam_kg` on `day_type`'s row of `report` to `kg`.
fn plant_fry_steam(report: &mut JsonValue, day_type: &str, fixture: &str, kg: f64) {
    let JsonValue::Object(top) = report else {
        panic!("the report is not an object")
    };
    let Some(JsonValue::Object(bill)) = top.get_mut("bill") else {
        panic!("the report has no bill")
    };
    let Some(JsonValue::Array(days)) = bill.get_mut("day_types") else {
        panic!("the bill has no day types")
    };
    for day in days {
        let JsonValue::Object(d) = day else { continue };
        if !matches!(d.get("day_type"), Some(JsonValue::String(n)) if n == day_type) {
            continue;
        }
        let Some(JsonValue::Array(rows)) = d.get_mut("appliances") else {
            panic!("{day_type} has no appliances")
        };
        for row in rows {
            let JsonValue::Object(r) = row else { continue };
            if !matches!(r.get("fixture_id"), Some(JsonValue::String(f)) if f == fixture) {
                continue;
            }
            let Some(JsonValue::Object(x)) = r.get_mut("fry_streams") else {
                panic!("{fixture} has no fry_streams")
            };
            x.insert("steam_kg".to_owned(), JsonValue::Number(kg));
            return;
        }
    }
    panic!("no {fixture} row on {day_type}");
}

/// The magnitude check: a quarter more oil in each vat moves the report's digest and the fryer's
/// preheat energy (more oil to heat to the set point).
#[test]
fn more_fryer_oil_moves_the_digest_and_the_fryer_preheat() {
    let base = json_file(&fixtures().join(format!("{PHYSICS_EXEMPLAR}.request.json")));
    let mut more = base.clone();
    let fryer = object_mut(
        &mut more,
        &["operation", "schedule", "models", "fryer-twin-1"],
    );
    let JsonValue::Number(kg) = fryer["active_oil_kg"] else {
        panic!("active_oil_kg is a number");
    };
    fryer.insert("active_oil_kg".to_owned(), JsonValue::Number(kg * 1.25));
    let preheat = |report: &JsonValue| -> f64 {
        let Some(JsonValue::Array(days)) = key(report, "bill").and_then(|b| key(b, "day_types"))
        else {
            panic!("bill.day_types");
        };
        days.iter()
            .filter_map(|d| match key(d, "appliances") {
                Some(JsonValue::Array(rows)) => rows.iter().find(|r| {
                    matches!(key(r, "fixture_id"), Some(JsonValue::String(f)) if f == "fryer-twin-1")
                }),
                _ => None,
            })
            .filter_map(|r| match key(r, "preheat_kwh") {
                Some(JsonValue::Number(x)) => Some(*x),
                _ => None,
            })
            .sum()
    };
    let (a, b) = (run_report("base", &base), run_report("more-oil", &more));
    let (pa, pb) = (preheat(&report_of(&a)), preheat(&report_of(&b)));
    println!(
        "case=kitchen-wasm-parity-magnitude oil_kg={kg}->{} sha256={}->{} fryer_preheat_kwh={pa}->{pb}",
        kg * 1.25,
        sha256_hex(&a),
        sha256_hex(&b)
    );
    assert_ne!(sha256_hex(&a), sha256_hex(&b));
    assert!(
        pb > pa * 1.05,
        "preheat {pa} kWh -> {pb} kWh with a quarter more oil"
    );
}

/// The fuel's chemistry in the books. Over the day types, the range's exhaust carbon dioxide per
/// kWh its main burners fired (the metered gas less the pilots, which burn all day) is its fuel's:
/// 44.009 g of CO2 per mole of carbon over the fuel's standard gross heat of combustion at 25 C
/// (methane 890.6 kJ/mol, propane 2219.2 kJ/mol), so propane puts out about a fifth more CO2 per
/// kWh. The open top on natural gas keeps its family's grade and the infrared propane range is
/// ungraded; read against the open-top report, the propane request fails the grade-label rule by
/// name. The fryer's rows do not move.
#[test]
fn the_range_exhaust_carries_its_fuels_carbon_and_an_unmeasured_burner_is_ungraded() {
    let number = |v: Option<&JsonValue>| match v {
        Some(JsonValue::Number(x)) => *x,
        other => panic!("not a number: {other:?}"),
    };
    let mut reports = Vec::new();
    for (case, carbons, gross_j_mol) in [
        (PHYSICS_EXEMPLAR, 1.0, 890.6e3),
        (LPG_EXEMPLAR, 3.0, 2_219.2e3),
    ] {
        let request = json_file(&fixtures().join(format!("{case}.request.json")));
        let report = report_of(&run_report(case, &request));
        let range = key(&request, "operation")
            .and_then(|o| key(o, "schedule"))
            .and_then(|s| key(s, "models"))
            .and_then(|m| key(m, "range-6b-1"))
            .expect("the range model");
        let pilots_kwh_per_day =
            number(key(range, "units")) * number(key(range, "pilot_hhv_w")) * DAY_S / 3.6e6;
        let (mut burned_kwh, mut fired_kwh, mut co2_kg) = (0.0, 0.0, 0.0);
        let rows = rows_of(&report, "range-6b-1");
        for row in &rows {
            let gas_kwh = number(key(row, "gas_therm")) * THERM_KWH;
            burned_kwh += gas_kwh;
            fired_kwh += gas_kwh - pilots_kwh_per_day;
            co2_kg += number(key(row, "burner_exhaust").and_then(|x| key(x, "co2_kg")));
        }
        // Every kWh of gas the range burns, its standing pilots' included, carries its carbon
        // out as carbon dioxide.
        let per_kwh = co2_kg / burned_kwh;
        let expected = carbons * 44.009e-3 / gross_j_mol * 3.6e6;
        let basis = match key(&rows[0], "basis") {
            Some(JsonValue::String(b)) => b.clone(),
            other => panic!("basis {other:?}"),
        };
        println!(
            "case=kitchen-wasm-burner-carbon exemplar={case} fired_kwh={fired_kwh:.3} \
             burned_kwh={burned_kwh:.3} \
             co2_kg={co2_kg:.3} co2_kg_per_kwh={per_kwh:.5} stoichiometric={expected:.5} \
             range_basis={basis:?}"
        );
        assert!(fired_kwh > 1.0, "{case}: the range fired {fired_kwh} kWh");
        assert!(
            (per_kwh / expected - 1.0).abs() < 0.01,
            "{case}: {per_kwh} kg CO2/kWh against the fuel's {expected}"
        );
        reports.push((request, report, basis));
    }
    let (models_report, lpg) = (&reports[0].1, &reports[1]);
    assert!(reports[0].2.starts_with("graded ("), "{}", reports[0].2);
    assert_eq!(lpg.2, "ungraded");
    assert_eq!(
        rows_of(models_report, "fryer-twin-1"),
        rows_of(&lpg.1, "fryer-twin-1")
    );
    let err = physics_coverage(&lpg.0, models_report)
        .expect_err("an unmeasured burner under a graded label is caught");
    println!("case=kitchen-wasm-parity-negative-burner error={err}");
    assert!(
        err.starts_with("range-6b-1: no reference measured its burner"),
        "{err}"
    );
}

/// The coil and the pan in the books (frankensim-jm0o9.2.10). The induction range draws only
/// electricity and carries no burner exhaust. Bringing its six pots of 20 lb of water to the boil
/// takes at least the heat the water and pots absorb over 60 K of the rise (the first law's
/// floor; they start at the room's 24 C) and under 0.7 of what the open-top gas range of the
/// physics exemplar burns bringing the same water to the boil: the coil puts 84-90 % of its input
/// into the pan, an open top about 40 % (ASTM F1521). Under cast iron (no reference measured it)
/// the range's row is ungraded; with the pan left out (the graded tri-ply) it carries its
/// family's grade, and read against that report the cast-iron request fails the grade-label rule
/// by name. The fryer's energy books match the gas-range exemplar's.
#[test]
fn the_induction_range_heats_on_electricity_alone_and_an_unmeasured_pan_is_ungraded() {
    let number = |v: Option<&JsonValue>| match v {
        Some(JsonValue::Number(x)) => *x,
        other => panic!("not a number: {other:?}"),
    };
    let basis = |rows: &[JsonValue]| match key(&rows[0], "basis") {
        Some(JsonValue::String(b)) => b.clone(),
        other => panic!("basis {other:?}"),
    };
    let sum = |rows: &[JsonValue], k: &str| rows.iter().map(|r| number(key(r, k))).sum::<f64>();
    let cast_request = json_file(&fixtures().join(format!("{INDUCTION_EXEMPLAR}.request.json")));
    let mut tri_request = cast_request.clone();
    object_mut(
        &mut tri_request,
        &["operation", "schedule", "models", "range-6b-1"],
    )
    .remove("pan")
    .expect("the fixture names its pan");
    let gas_request = json_file(&fixtures().join(format!("{PHYSICS_EXEMPLAR}.request.json")));
    let cast = report_of(&run_report("induction-cast-iron", &cast_request));
    let tri = report_of(&run_report("induction-tri-ply", &tri_request));
    let gas = report_of(&run_report("induction-against-gas", &gas_request));
    let (cast_rows, tri_rows, gas_rows) = (
        rows_of(&cast, "range-6b-1"),
        rows_of(&tri, "range-6b-1"),
        rows_of(&gas, "range-6b-1"),
    );

    let range = key(&cast_request, "operation")
        .and_then(|o| key(o, "schedule"))
        .and_then(|s| key(s, "models"))
        .and_then(|m| key(m, "range-6b-1"))
        .expect("the range model");
    let pot = key(range, "pot").expect("the range's pot");
    let heat_per_k = number(key(pot, "water_kg")) * 4_186.0
        + number(key(pot, "vessel_kg")) * number(key(pot, "vessel_cp_j_kg_k"));
    let floor_kwh = number(key(range, "units")) * heat_per_k * 60.0 / 3.6e6;
    for (name, rows) in [("cast-iron", &cast_rows), ("tri-ply", &tri_rows)] {
        let (preheat, gas_preheat) = (sum(rows, "preheat_kwh"), sum(&gas_rows, "preheat_kwh"));
        println!(
            "case=kitchen-wasm-induction-range pan={name} basis={:?} electric_kwh={:.3} \
             gas_therm={:.3} preheat_kwh={preheat:.3} first_law_floor_kwh={floor_kwh:.3} \
             gas_range_preheat_kwh={gas_preheat:.3} ratio={:.3}",
            basis(rows),
            sum(rows, "electric_kwh"),
            sum(rows, "gas_therm"),
            preheat / gas_preheat
        );
        assert!(sum(rows, "electric_kwh") > 0.0, "{name}: no electricity");
        assert!(
            sum(rows, "gas_therm").abs() <= 0.0,
            "{name}: an induction range burned gas"
        );
        assert!(
            rows.iter().all(|r| key(r, "burner_exhaust").is_none()),
            "{name}: an induction range has burner exhaust"
        );
        assert!(
            preheat >= floor_kwh,
            "{name}: {preheat} kWh brought the pots to the boil, under the {floor_kwh} kWh they absorb"
        );
        assert!(
            preheat < 0.7 * gas_preheat,
            "{name}: induction preheat {preheat} kWh against the gas range's {gas_preheat} kWh"
        );
    }
    assert_eq!(basis(&cast_rows), "ungraded");
    assert!(
        basis(&tri_rows).starts_with("graded ("),
        "{}",
        basis(&tri_rows)
    );
    // The fryer's own books; its share of the kitchen's demand peak moves with the range's load.
    let books = |report: &JsonValue| -> Vec<Vec<f64>> {
        rows_of(report, "fryer-twin-1")
            .iter()
            .map(|r| {
                [
                    "electric_kwh",
                    "preheat_kwh",
                    "idle_kwh",
                    "cooking_kwh",
                    "standby_kwh",
                    "cycles",
                ]
                .iter()
                .map(|k| number(key(r, k)))
                .collect()
            })
            .collect()
    };
    assert_eq!(books(&cast), books(&gas));
    let err = physics_coverage(&cast_request, &tri)
        .expect_err("an unmeasured pan under a graded label is caught");
    println!("case=kitchen-wasm-parity-negative-pan error={err}");
    assert!(
        err.starts_with("range-6b-1: no reference measured its burner or pan"),
        "{err}"
    );
}
