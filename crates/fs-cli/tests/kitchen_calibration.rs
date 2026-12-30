//! From a kitchen's run to its readings and back: `kitchen-run` predicts a walk-in's day, `assimilate`
//! holds four weeks of thermometer readings against it, and the fast surrogate compiled for that walk-in
//! says it is out of date until the command `assimilate` prints has compiled it again.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use fs_cli::exit;
use fs_scenario::kitchen::{JsonValue, parse_canonical_json, write_canonical_json};

const ROOM: &str = "wi-cooler-comm-14x16";
const PEAK: &str = "cold_rooms.rooms[wi-cooler-comm-14x16].door_discipline[as_planned].box_peak_k";
/// 2026-11-23, 06:00 UTC.
const FIRST_READING_S: u64 = 1_795_413_600;
const DAY_S: u64 = 86_400;
const DAYS: u64 = 28;
/// What the example walk-in's panels let in from the kitchen [W/K].
const PANELS_W_K: f64 = 13.265;

fn folder(name: &str) -> PathBuf {
    // A ledger needs a local disk; the target folder of a build machine may be a network drive.
    let dir = std::env::temp_dir()
        .join(format!("kitchen_calibration_{name}_{}", std::process::id()));
    fs::create_dir_all(&dir).expect("folder");
    dir
}

fn frankensim(args: &[&str]) -> (u8, String, String) {
    let out = fs_cli::run(args.iter().map(|a| (*a).to_owned()));
    (out.exit_code, out.stdout, out.stderr)
}

fn at<'a>(v: &'a mut JsonValue, keys: &[&str]) -> &'a mut JsonValue {
    keys.iter().fold(v, |v, key| match v {
        JsonValue::Object(m) => m.entry((*key).to_owned()).or_insert(JsonValue::Null),
        _ => panic!("{key}: not an object"),
    })
}

fn text(v: &JsonValue, key: &str) -> Option<String> {
    match v {
        JsonValue::Object(m) => match m.get(key) {
            Some(JsonValue::String(s)) => Some(s.clone()),
            _ => None,
        },
        _ => None,
    }
}

/// The shipped walk-in example as a kitchen to run: that room alone, on a rated condensing unit (its
/// day takes no refrigerant cycle to solve), with what its readings say of it, if any.
fn kitchen(measured: &str) -> String {
    let here = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/kitchen_coldwatch");
    let source = fs::read_to_string(here.join("walk_in_cooler.request.json")).expect("example");
    let mut v = parse_canonical_json(&source).expect("json");
    let JsonValue::Object(top) = &mut v else {
        panic!("not an object")
    };
    top.remove("coldwatch");
    let string = |s: &str| JsonValue::String(s.to_owned());
    *at(&mut v, &["schema"]) = string(fs_cli::kitchen_run::KITCHEN_RUN_REQUEST_SCHEMA);
    let cold = ["operation", "cold_rooms"];
    if let JsonValue::Object(m) = at(&mut v, &cold) {
        m.remove("climate");
    }
    if let JsonValue::Object(rooms) = at(&mut v, &[cold[0], cold[1], "rooms"]) {
        rooms.retain(|id, _| id == ROOM);
    }
    let room = at(&mut v, &[cold[0], cold[1], "rooms", ROOM]);
    if let JsonValue::Object(unit) = at(room, &["refrigeration"]) {
        unit.remove("cycle");
        unit.insert("rated_cop".to_owned(), JsonValue::Number(2.6));
    }
    if !measured.is_empty() {
        *at(room, &["measured"]) = parse_canonical_json(measured).expect("measured");
    }
    write_canonical_json(&v).expect("request")
}

/// Run a kitchen. Returns its report's path and the warmest air of the walk-in's planned day [K].
fn run_kitchen(dir: &Path, name: &str, request: &str) -> (PathBuf, PathBuf, f64) {
    let path = dir.join(format!("{name}.json"));
    fs::write(&path, request).expect("write");
    let out = dir.join(format!("{name}-results"));
    let (code, _, err) = frankensim(&[
        "kitchen-run",
        &path.to_string_lossy(),
        &out.to_string_lossy(),
    ]);
    assert_eq!(code, exit::SUCCESS, "{err}");
    let report = out.join("kitchen_run.json");
    let peak = metric(&report, PEAK);
    (path, report, peak)
}

fn metric(report: &Path, path: &str) -> f64 {
    let v = parse_canonical_json(&fs::read_to_string(report).expect("report")).expect("json");
    let mut all = fs_cli::kitchen_run::report_metrics(&v).into_iter();
    all.find(|m| m.path == path).expect("metric").value
}

fn number(v: &JsonValue, key: &str) -> f64 {
    match v {
        JsonValue::Object(m) => match m.get(key) {
            Some(JsonValue::Number(n)) => *n,
            other => panic!("{key}: {other:?}"),
        },
        _ => panic!("{key}: not in an object"),
    }
}

/// What an assimilation's receipt says of a parameter.
fn posterior(receipt: &JsonValue, parameter: &str) -> f64 {
    let JsonValue::Object(top) = receipt else {
        panic!("not an object")
    };
    let JsonValue::Array(rows) = &top["parameters"] else {
        panic!("no parameters")
    };
    let row = rows
        .iter()
        .find(|p| text(p, "parameter").as_deref() == Some(parameter));
    number(row.expect("parameter"), "posterior_mean")
}

/// Four weeks of max-min thermometer readings around `peak_k`, against the stored run.
fn readings(run: &(PathBuf, PathBuf, f64), peak_k: f64) -> String {
    let mut rows = String::new();
    let errors_k = [0.06, -0.11, 0.04, 0.09, -0.08, -0.02, 0.02];
    for (day, error_k) in (0..DAYS).zip(errors_k.into_iter().cycle()) {
        let sep = if day == 0 { "" } else { "," };
        let _ = write!(
            rows,
            r#"{sep}{{"observation_id":"max-min-{day}","timestamp_epoch_s":{},"trust_tier":"authoritative","sensor_kind":"walkin_temp_probe","parameter_target":"walkin_ua_w_per_k","metric":"{PEAK}","measured_value":{:.3},"measurement_noise_std":0.1}}"#,
            FIRST_READING_S + day * DAY_S,
            peak_k + error_k
        );
    }
    format!(
        r#"{{"site_id":"SITE-1","archetype_id":"ARCH-WALKIN-COOLER-STAGE1-V1","calibration_end_epoch_s":{},"as_of_utc":"2026-12-21T06:00:00Z","kitchen_run":{{"request":"{}","report":"{}"}},"observations":[{rows}]}}"#,
        FIRST_READING_S + DAYS * DAY_S,
        run.0.display(),
        run.1.display()
    )
}

const PACK_REQUEST: &str = r#"{"archetype_id":"ARCH-WALKIN-COOLER-STAGE1-V1","seed":42,"calibration_window_utc":"2026-12-01T00:00:00Z","calibration_expiry_utc":"2027-03-01T00:00:00Z","as_of_utc":"2026-12-02T00:00:00Z","naive_4in_pans":25,"evap_capacity_btu_hr":12000,"measured":{"walkin_ua_w_per_k":{"value":13.265}}}"#;

/// The walk-in's gaskets and panels let in twice the heat they did: four weeks of thermometer readings
/// find it, and the surrogate compiled for the tight room is out of date until it is compiled again.
#[test]
fn readings_of_a_leaking_walk_in_mark_its_surrogate_until_the_printed_command_has_run() {
    let dir = folder("loop");
    let ledger = dir.join("kitchen.db").to_string_lossy().into_owned();
    let file = |name: &str, text: &str| {
        let path = dir.join(name);
        fs::write(&path, text).expect("write");
        path.to_string_lossy().into_owned()
    };
    let run = run_kitchen(&dir, "kitchen", &kitchen(""));
    let planted = format!("{{\"leak_from_kitchen_w_k\":{}}}", 2.0 * PANELS_W_K);
    let (_, _, leaking_k) = run_kitchen(&dir, "leaking", &kitchen(&planted));
    println!(
        "warmest air of the day: {:.3} K as built, {leaking_k:.3} K leaking",
        run.2
    );
    assert!(leaking_k > run.2 + 0.5);

    let pack = dir.join("arch-walkin-cooler-stage1-v1.fssurpk");
    let pack = pack.to_string_lossy().into_owned();
    let ask = |as_of: &str| {
        frankensim(&[
            "surrogate",
            "query",
            &pack,
            "--as-of",
            as_of,
            "hot_pans_count=10",
            "pan_depth_tenths_in=40",
            "prechill_temp_decidegf=900",
            "door_open_min_per_hr=8",
            "evap_capacity_btu_hr=12000",
        ])
    };
    let old_request = file("pack.json", PACK_REQUEST);
    let compile = ["surrogate", "compile", &old_request, &ledger];
    let (code, compiled, err) = frankensim(&compile);
    println!("{compiled}");
    assert_eq!(code, exit::SUCCESS, "{err}");
    assert!(compiled.contains("error_bars=peak_box_air +-"));
    assert!(compiled.contains("calibrated 1 day ago, valid until 2027-03-01T00:00:00Z"));
    let (code, answer, _) = ask("2026-12-21T06:00:00Z");
    println!("{answer}");
    assert_eq!(code, exit::SUCCESS);
    assert!(answer.contains("peak_box_air = ") && answer.contains(" F +- "));
    assert!(!answer.contains("out of date"));

    // Four weeks as the model says: nothing to renew.
    let assimilate = |name: &str, text: &str| {
        let path = file(name, text);
        let (code, out, err) = frankensim(&["--json", "assimilate", &path, &ledger]);
        assert_eq!(code, exit::SUCCESS, "{err}");
        parse_canonical_json(&out).expect("receipt")
    };
    let healthy = assimilate("healthy.json", &readings(&run, run.2));
    assert_eq!(text(&healthy, "recompile_command"), None);
    assert!(!ask("2026-12-21T06:00:00Z").1.contains("out of date"));

    // Four weeks with twice the leak.
    let leaking = assimilate("leaking.json", &readings(&run, leaking_k));
    let found = posterior(&leaking, "walkin_ua_w_per_k");
    println!(
        "leak found: {found:.2} W/K, planted {:.2}, as built {PANELS_W_K}",
        2.0 * PANELS_W_K
    );
    assert!(
        (found - 2.0 * PANELS_W_K).abs() < 0.15 * PANELS_W_K,
        "{found}"
    );
    let command = text(&leaking, "recompile_command").expect("a command");
    println!("{command}");
    let (_, marked, _) = ask("2026-12-21T06:00:00Z");
    println!("{marked}");
    assert!(marked.starts_with("This surrogate is out of date"));
    assert!(marked.contains(&command));

    // Compiling from the old values leaves the mark, the printed command clears it.
    let (_, again, _) = frankensim(&compile);
    assert!(again.contains("surrogate=out of date"), "{again}");
    assert!(ask("2026-12-21T06:00:00Z").1.contains("out of date"));
    let words: Vec<&str> = command.split(' ').skip(1).collect();
    let (code, renewed, err) = frankensim(&words);
    println!("{renewed}");
    assert_eq!(code, exit::SUCCESS, "{err}");
    let (_, clear, _) = ask("2026-12-21T06:00:00Z");
    println!("{clear}");
    assert!(!clear.contains("out of date"));
    // The renewed answer is the leaking room's: warmer.
    let peak = |answer: &str| -> f64 {
        let line = answer.lines().find(|l| l.starts_with("peak_box_air"));
        let value = line.expect("peak").split(' ').nth(2).expect("value");
        value.parse().expect("number")
    };
    assert!(peak(&clear) > peak(&answer));

    // After the pack's expiry there is no answer.
    let (code, out, err) = ask("2027-03-02T00:00:00Z");
    assert_eq!((code, out.as_str()), (exit::REFUSED, ""));
    assert!(err.contains("expired on 2027-03-01"), "{err}");
}

/// A prediction is taken only from a report its request really gives, and only where the reading says
/// something of the parameter.
#[test]
fn a_prediction_comes_from_the_run_it_names() {
    let dir = folder("run");
    let ledger = dir.join("kitchen.db").to_string_lossy().into_owned();
    let run = run_kitchen(&dir, "kitchen", &kitchen(""));
    let other = run_kitchen(&dir, "weak", &kitchen(r#"{"capacity_fraction":0.8}"#));
    let refusal = |name: &str, text: String| {
        let path = dir.join(name);
        fs::write(&path, text).expect("write");
        let (code, _, err) = frankensim(&["assimilate", &path.to_string_lossy(), &ledger]);
        println!("{err}");
        assert_eq!(code, exit::REFUSED);
        err
    };
    let week = readings(&run, run.2);
    let mixed = readings(&(run.0.clone(), other.1.clone(), run.2), run.2);
    assert!(refusal("mixed.json", mixed).contains("the stored report is not this request's"));
    let burner = week.replace("walkin_ua_w_per_k", "burner_derating_factor");
    assert!(refusal("burner.json", burner).contains("says nothing of `burner_derating_factor`"));
    let unknown = week.replace("box_peak_k", "box_mean_k");
    assert!(refusal("unknown.json", unknown).contains("the stored report has no"));
    let misspelt = week.replace("\"kitchen_run\"", "\"kitchen\"");
    assert!(refusal("misspelt.json", misspelt).contains("`kitchen` is not read in the request"));
    let (before, clause) = week.split_once("\"kitchen_run\":{").expect("the clause");
    let (_, after) = clause.split_once("},").expect("its end");
    let no_run = format!("{before}{after}");
    assert!(refusal("no-run.json", no_run).contains("a `metric` needs `kitchen_run`"));
    let dirt = week.replace("walkin_ua_w_per_k", "condenser_fouling_factor");
    assert!(refusal("dirt.json", dirt).contains("has a rated capacity, not a cycle"));

    // The compressor's meter speaks of the capacity: less of it is more kWh.
    let clamp = week
        .replace("walkin_ua_w_per_k", "evaporator_capacity_fraction")
        .replace("box_peak_k", "kwh")
        .replace("walkin_temp_probe", "compressor_ct_clamp");
    let path = dir.join("clamp.json");
    fs::write(&path, clamp).expect("write");
    let (code, out, err) = frankensim(&["--json", "assimilate", &path.to_string_lossy(), &ledger]);
    assert_eq!(code, exit::SUCCESS, "{err}");
    let receipt = parse_canonical_json(&out).expect("receipt");
    let JsonValue::Object(top) = &receipt else {
        panic!("not an object")
    };
    let JsonValue::Array(predictions) = &top["predictions"] else {
        panic!("no predictions")
    };
    let slope = number(&predictions[0], "slope");
    let kwh = |report: &Path| metric(report, &PEAK.replace("box_peak_k", "kwh"));
    let fifth_less = kwh(&other.1) - kwh(&run.1);
    println!("a fifth less capacity: {fifth_less:.3} kWh a day more; slope {slope:.3}");
    assert!((number(&predictions[0], "predicted") - kwh(&run.1)).abs() < 1e-9);
    assert!((-0.2 * slope / fifth_less - 1.0).abs() < 0.2, "{slope}");
}
