//! `frankensim kitchen-run` on kitchens whose small appliances are modelled from their
//! dimensions: a kettle, a dish booster and a heat lamp (`frankensim-rc-1109-root-3gc12.29.40`,
//! `kitchen_warm/fast_casual_warm_side.json`), and a sous vide bath, a toaster, an air fryer
//! (`3gc12.29.76`) and a microwave oven (`3gc12.29.41`, `kitchen_warm/sandwich_counter.json`). What
//! they do is held against the least energy the water and food need and against the same kitchen
//! with one thing changed.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use fs_cli::kitchen_run::{report_flags, report_metrics, screen_request};
use fs_scenario::kitchen::{JsonValue, parse_canonical_json, write_canonical_json};

/// Heat to warm a kilogram of water by a kelvin between 15 C and 90 C, to half a percent.
const WATER_J_KG_K: f64 = 4_190.0;
const KETTLE: &str = "kettle-40gal-1";
const BOOSTER: &str = "booster-36kw-fc";
const LAMP: &str = "heatlamp-expo-1";
const BATH: &str = "bath-1";
const TOASTER: &str = "toaster-1";
const AIR_FRYER: &str = "airfryer-1";
const MICROWAVE: &str = "microwave-1";
const WARM_SIDE: &str = "fast_casual_warm_side.json";
const COUNTER: &str = "sandwich_counter.json";

fn example(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/kitchen_warm")
        .join(name)
}

/// The warm side, with the JSON `value` put at each `path` below its schedule.
fn kitchen(changes: &[(&[&str], &str)]) -> Result<JsonValue, String> {
    changed(WARM_SIDE, changes)
}

/// The example kitchen `name`, with the JSON `value` put at each `path` below its schedule.
fn changed(name: &str, changes: &[(&[&str], &str)]) -> Result<JsonValue, String> {
    let text = fs::read_to_string(example(name)).expect("the example kitchen");
    let mut root = parse_canonical_json(&text).expect("the example is JSON");
    for (path, value) in changes {
        let (last, parents) = path.split_last().expect("a path");
        let mut at = &mut root;
        for key in ["operation", "schedule"].iter().chain(parents) {
            at = child(at, key);
        }
        let JsonValue::Object(m) = at else {
            panic!("{path:?} is not in an object");
        };
        m.insert(
            (*last).to_owned(),
            parse_canonical_json(value).expect("a JSON value"),
        );
    }
    screen_request(&write_canonical_json(&root).expect("finite numbers"))
}

fn child<'a>(v: &'a mut JsonValue, key: &str) -> &'a mut JsonValue {
    match v {
        JsonValue::Object(m) => m.get_mut(key).unwrap_or_else(|| panic!("no {key}")),
        JsonValue::Array(a) => &mut a[key.parse::<usize>().expect("an index")],
        other => panic!("{key} below {other:?}"),
    }
}

fn get<'a>(v: &'a JsonValue, key: &str) -> &'a JsonValue {
    match v {
        JsonValue::Object(m) => m.get(key).unwrap_or_else(|| panic!("no {key}")),
        other => panic!("{key} below {other:?}"),
    }
}

fn items(v: &JsonValue) -> &[JsonValue] {
    match v {
        JsonValue::Array(a) => a,
        other => panic!("not an array: {other:?}"),
    }
}

fn num(v: &JsonValue, key: &str) -> f64 {
    match get(v, key) {
        JsonValue::Number(n) => *n,
        other => panic!("{key} is {other:?}"),
    }
}

/// Fixture `id`'s row of the operating day.
fn row<'a>(report: &'a JsonValue, id: &str) -> &'a JsonValue {
    let day = &items(get(get(report, "bill"), "day_types"))[0];
    items(get(day, "appliances"))
        .iter()
        .find(|r| get(r, "fixture_id") == &JsonValue::String(id.to_owned()))
        .unwrap_or_else(|| panic!("no row for {id}"))
}

/// The least electricity that warms `kg` of water by `rise_k` [kWh].
fn water_kwh(kg: f64, rise_k: f64) -> f64 {
    kg * WATER_J_KG_K * rise_k / 3.6e6
}

/// Run `frankensim kitchen-run` on the example `name`: each of `ids` is on its bill and has a line in the printed
/// result.
fn through_the_program(name: &str, ids: &[&str]) {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "kitchen-warm-{}-{}",
        name.trim_end_matches(".json"),
        std::process::id()
    ));
    let out = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .arg("kitchen-run")
        .arg(example(name))
        .arg(&dir)
        .output()
        .expect("run frankensim");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = fs::read_to_string(dir.join("kitchen_run.json")).expect("the report");
    let report = parse_canonical_json(&text).expect("the report is JSON");
    let said = String::from_utf8(out.stdout).expect("UTF-8");
    for &id in ids {
        assert!(said.contains(&format!("\n  `{id}`: ")), "{id} in {said}");
        let r = row(&report, id);
        assert_eq!(get(r, "basis"), &JsonValue::String("ungraded".to_owned()));
        assert!(num(r, "energy_cost") > 0.0, "{id} is on the bill");
    }
}

#[test]
fn one_kitchen_file_runs_a_kettle_a_dish_booster_and_a_heat_lamp() {
    through_the_program(WARM_SIDE, &[KETTLE, BOOSTER, LAMP]);
}

#[test]
fn one_kitchen_file_runs_a_water_bath_a_toaster_an_air_fryer_and_a_microwave_oven() {
    through_the_program(COUNTER, &[BATH, TOASTER, AIR_FRYER, MICROWAVE]);
}

/// The counter's day: chicken 25 mm thick reaches a 65 C bath's temperature well inside its four
/// hours and never passes it, toast and fries dry, and each machine's parts add up to its
/// meter.
#[test]
fn the_counter_cooks_its_day_and_pays_for_it() {
    let report = changed(COUNTER, &[]).expect("the example runs");
    for id in [BATH, TOASTER, AIR_FRYER, MICROWAVE] {
        let r = row(&report, id);
        let parts = ["preheat_kwh", "cooking_kwh", "idle_kwh", "standby_kwh"];
        let sum: f64 = parts.iter().map(|k| num(r, k)).sum();
        assert!((sum - num(r, "electric_kwh")).abs() < 0.005, "{id}: {sum}");
        let foods = if id == MICROWAVE {
            "reheated"
        } else {
            "cooked"
        };
        for c in items(get(r, foods)) {
            println!("case=counter {id} {c:?}");
        }
    }
    let bags = items(get(row(&report, BATH), "cooked"));
    assert_eq!(bags.len(), 2);
    for b in bags {
        assert!((336.0..=338.151).contains(&num(b, "centre_k")), "{b:?}");
        let hours = num(b, "centre_at_bath_after_s") / 3_600.0;
        assert!((0.5..2.5).contains(&hours), "{hours} h");
    }
    // The water and the food alone: 20 kg from the room and 2.4 kg of chicken from the fridge.
    let bath_kwh = num(row(&report, BATH), "electric_kwh");
    let least = water_kwh(20.0, 338.15 - 297.15) + water_kwh(2.4, 338.15 - 277.15) * 0.8;
    println!("case=counter bath_kwh={bath_kwh} least={least:.3}");
    assert!(bath_kwh > least);
    let gap = |id: &str| get(&items(get(row(&report, id), "cooked"))[0], "known_gap").clone();
    assert_eq!(gap(TOASTER), JsonValue::Null);
    for (id, food) in [(BATH, "mahi-mahi"), (AIR_FRYER, "potato strips")] {
        assert!(
            matches!(gap(id), JsonValue::String(s) if s.contains(food)),
            "{id}"
        );
    }
    for c in items(get(row(&report, TOASTER), "cooked")) {
        assert!((0.02..0.4).contains(&num(c, "water_lost")), "{c:?}");
    }
    // Fries were measured to lose 79 % of their water in 21 min at 180 C. These lose more in 20:
    // the model dries them too far (frankensim-bzueu).
    for c in items(get(row(&report, AIR_FRYER), "cooked")) {
        assert!((0.79..0.97).contains(&num(c, "water_lost")), "{c:?}");
    }
}

/// Rice in a tray, in for two minutes and for four: the food takes less than the oven's rated
/// output, twice the time gives it twice the heat until it steams, its cold spot is colder than its
/// mean, and a bowl, whose spots are not computed, says so.
#[test]
fn a_tray_reheats_with_a_cold_spot_and_a_bowl_does_not_claim_one() {
    let report = changed(COUNTER, &[]).expect("the example runs");
    let r = row(&report, MICROWAVE);
    let reheated = items(get(r, "reheated"));
    let [short, long, bowl] = reheated else {
        panic!("three loads, not {}", reheated.len());
    };
    let metrics = report_metrics(&report);
    let spot = metrics
        .iter()
        .find(|m| m.path.ends_with("[microwave-1].reheated[1].coldest_k"))
        .expect("first tray's cold spot");
    assert_eq!(spot.value, num(short, "coldest_k"));
    assert_eq!(spot.unit, "K");
    assert_eq!(spot.color, "Estimated");
    let JsonValue::String(gap) = get(short, "known_gap") else {
        panic!("the tray's model limit");
    };
    assert!(spot.basis.contains(gap.as_str()));
    assert!(
        !metrics
            .iter()
            .any(|m| m.path.ends_with("[microwave-1].reheated[3].coldest_k"))
    );
    let rated_kwh = |c: &JsonValue| (num(c, "out_s") - num(c, "in_s")) * 1_000.0 / 3.6e6;
    for c in [short, long, bowl] {
        println!("case=reheat {c:?}");
        let took = num(c, "absorbed_kwh") / rated_kwh(c);
        assert!((0.6..1.0).contains(&took), "{took} of the rated output");
    }
    for c in [short, long] {
        let (cold, mean) = (num(c, "coldest_k"), num(c, "mean_k"));
        assert!(277.15 < cold && cold < mean && mean < 373.2, "{c:?}");
        // A corner that boils dry is reported by when it did, not by a temperature.
        match get(c, "hottest_k") {
            JsonValue::Null => {
                let after_s = num(c, "part_boiled_dry_after_s");
                assert!(0.0 < after_s && after_s <= num(c, "out_s") - num(c, "in_s"));
            }
            _ => {
                assert!(
                    mean < num(c, "hottest_k") && num(c, "hottest_k") < 378.3,
                    "{c:?}"
                );
                assert_eq!(get(c, "part_boiled_dry_after_s"), &JsonValue::Null);
            }
        }
    }
    let twice = num(long, "absorbed_kwh") / num(short, "absorbed_kwh");
    assert!((1.9..2.1).contains(&twice), "{twice} times the heat");
    assert!(num(long, "coldest_k") > num(short, "coldest_k") + 20.0);
    assert!(num(long, "water_lost") > num(short, "water_lost"));
    assert_eq!(get(short, "coldest_at_165f_after_s"), &JsonValue::Null);
    for key in [
        "coldest_k",
        "hottest_k",
        "coldest_at_165f_after_s",
        "part_boiled_dry_after_s",
    ] {
        assert_eq!(get(bowl, key), &JsonValue::Null);
    }
    assert!(
        matches!(get(bowl, "known_gap"), JsonValue::String(s) if s.contains("probe the coldest")),
        "{bowl:?}"
    );
    // The meter reads the input, not the output, and only while food is in.
    let runs_s: f64 = [short, long, bowl]
        .iter()
        .map(|c| num(c, "out_s") - num(c, "in_s"))
        .sum();
    assert!((num(r, "electric_kwh") - runs_s * 1_500.0 / 3.6e6).abs() < 0.002);
}

/// Thicker chicken takes longer to come through, by about the square of its thickness.
#[test]
fn thicker_chicken_takes_longer_in_the_bath() {
    let through_s = |thickness_m: f64| {
        let load = format!(
            r#"[{{"at_s": 25200, "duration_s": 18000, "mass_kg": 1.2, "t0_k": 277.15, "food": {{"card": "chicken-breast-skinless", "family": "muscle", "n_cells": 16, "geometry": {{"shape": "slab", "thickness_m": {thickness_m}, "area_m2": 0.012, "both_faces": true}}}}}}]"#
        );
        let r = changed(
            COUNTER,
            &[(&["day_types", "open", "appliances", BATH, "loads"], &load)],
        )
        .expect("runs");
        num(
            &items(get(row(&r, BATH), "cooked"))[0],
            "centre_at_bath_after_s",
        )
    };
    let (thin, thick) = (through_s(0.02), through_s(0.04));
    println!("case=counter-thickness thin_s={thin} thick_s={thick}");
    assert!((2.5..4.5).contains(&(thick / thin)), "{thin} s, {thick} s");
}

#[test]
fn what_the_counter_cannot_do_is_refused_by_name() {
    let day =
        |id: &'static str, key: &'static str| vec!["day_types", "open", "appliances", id, key];
    let slab = |basket: &str, both_faces: bool| {
        format!(
            r#"[{{"at_s": 41400, "duration_s": 90, "mass_kg": 0.1, "t0_k": 294, {basket} "food": {{"card": "bread-white-crumb", "family": "dough", "n_cells": 8, "geometry": {{"shape": "slab", "thickness_m": 0.01107, "area_m2": 0.01, "both_faces": {both_faces}}}}}}}]"#
        )
    };
    let cases: Vec<(Vec<&str>, String, &str)> = vec![
        (
            day(TOASTER, "loads"),
            slab("", false),
            "a toaster's load is slices",
        ),
        (
            day(AIR_FRYER, "loads"),
            slab("\"basket\": 0,", true),
            "an air fryer has one basket; leave it out",
        ),
        (
            day(TOASTER, "setpoints"),
            "[[41400, 450]]".to_owned(),
            "a toaster has no thermostat",
        ),
        (
            vec!["models", BATH, "water_kg"],
            "40".to_owned(),
            "run over a tub of 30.0 L",
        ),
        (
            vec!["models", TOASTER, "element_length_m"],
            "100".to_owned(),
            "more surface than their",
        ),
        (
            day(MICROWAVE, "setpoints"),
            "[[41400, 350]]".to_owned(),
            "a microwave oven has no thermostat",
        ),
        (
            day(MICROWAVE, "loads"),
            slab("\"basket\": 0,", false),
            "goes on its shelf, not in a basket",
        ),
        (
            vec!["models", MICROWAVE, "input_w"],
            "1100".to_owned(),
            "more than its input of 1100 W",
        ),
        (
            vec!["models", MICROWAVE, "cavity_height_m"],
            "0.1".to_owned(),
            "shorter than one wavelength",
        ),
        (
            vec!["models", BATH, "setpoint_k"],
            "372".to_owned(),
            "setpoint_k must be a number in [293, 371]",
        ),
    ];
    for (path, value, why) in cases {
        let err = changed(COUNTER, &[(&path, &value)]).expect_err(why);
        println!("case=counter-refusal {err}");
        assert!(err.contains(why), "{path:?}: {err}");
    }
}

#[test]
fn the_warm_side_pays_for_the_water_it_heats_and_little_more() {
    let report = kitchen(&[]).expect("the example runs");
    for id in [KETTLE, BOOSTER, LAMP] {
        let r = row(&report, id);
        let parts = ["preheat_kwh", "cooking_kwh", "idle_kwh", "standby_kwh"];
        let sum: f64 = parts.iter().map(|k| num(r, k)).sum();
        assert!((sum - num(r, "electric_kwh")).abs() < 0.005, "{id}: {sum}");
    }

    // The kettle: 18 kW into 130 kg and then 65 kg of water, from 15 C to within its band.
    let kettle = row(&report, KETTLE);
    let batches = items(get(kettle, "batches"));
    assert_eq!(batches.len(), 2);
    let mut kept = 0.0;
    for b in batches {
        let (kg, out_k) = (num(b, "kg"), num(b, "out_k"));
        let least_s = water_kwh(kg, 363.706 - 1.5 - 288.15) * 3.6e6 / 18_000.0;
        let ratio = num(b, "heat_up_s") / least_s;
        println!("case=warm-kettle kg={kg} ratio={ratio:.3} out_k={out_k}");
        assert!((1.0..1.3).contains(&ratio), "{kg} kg: {ratio}");
        kept += water_kwh(kg, out_k - 288.15);
    }
    assert!(num(&batches[0], "heat_up_s") > 1.8 * num(&batches[1], "heat_up_s"));
    let share = kept / num(kettle, "electric_kwh");
    assert!((0.6..1.0).contains(&share), "in the water: {share}");

    // The booster: 160 racks at 110 F in, every rinse at 180 F or hotter.
    let booster = row(&report, BOOSTER);
    let draws = get(booster, "draws");
    assert!((num(draws, "count") - 160.0).abs() < 0.5);
    assert!(num(draws, "below_180f").abs() < 0.5, "{draws:?}");
    let least = water_kwh(
        num(draws, "water_kg"),
        num(draws, "coldest_out_k") - 316.483,
    );
    let share = least / num(booster, "electric_kwh");
    println!(
        "case=warm-booster coldest_k={} share={share:.3}",
        num(draws, "coldest_out_k")
    );
    assert!((0.7..1.0).contains(&share), "in the rinse water: {share}");
}

#[test]
fn rank_the_heater_limits_by_rinses_below_180f() {
    let comparison = fs_cli::kitchen_whatif::whatif(
        include_str!("kitchen_warm/fast_casual_warm_side.json"),
        include_str!("kitchen_warm/rinse_capacity.changes.json"),
    )
    .expect("compare the same 160 racks");
    let [six, twelve] = comparison.options.as_slice() else {
        panic!("two heater limits");
    };
    assert_eq!(comparison.ranking(), [1, 0]);
    assert_eq!(twelve.objective, Some((Some(0.0), Some(0.0))));
    let draws = get(row(&six.report, BOOSTER), "draws");
    let short = num(draws, "below_180f");
    assert!(short > 100.0);
    assert_eq!(six.objective, Some((Some(0.0), Some(short))));
    let coldest = six
        .diff
        .metrics
        .iter()
        .find(|m| m.path.ends_with(".draws.coldest_out_k"))
        .expect("the comparison shows how cold the water got");
    assert_eq!(coldest.after, Some(num(draws, "coldest_out_k")));
    assert!(coldest.basis.contains("ungraded"));
    let base = &comparison.base_report;
    let metrics = report_metrics(base);
    for (id, key, field) in [(KETTLE, "batches", "heat_up_s"), (LAMP, "held", "centre_k")] {
        for (i, load) in items(get(row(base, id), key)).iter().enumerate() {
            let suffix = format!("[{id}].{key}[{}].{field}", i + 1);
            let metric = metrics
                .iter()
                .find(|m| m.path.ends_with(&suffix))
                .expect("load result");
            assert_eq!(metric.value, num(load, field));
        }
    }
}

/// 4.96 kg every 90 s from 110 F to 180 F takes 9.0 kW: 12 kW keeps up, 6 kW does not, and warms
/// the steady stream by its input over the stream's heat capacity.
#[test]
fn a_booster_too_small_for_its_racks_rinses_too_cold() {
    let rinse = |element_w: f64| {
        let r = kitchen(&[(&["models", BOOSTER, "element_w"], &element_w.to_string())]);
        let r = r.expect("runs");
        let draws = get(row(&r, BOOSTER), "draws");
        println!("case=warm-booster element_w={element_w} {draws:?}");
        let found = report_flags(&r)
            .iter()
            .any(|f| f.code == "HOT_RINSE_BELOW_180F" && f.subject == BOOSTER);
        (num(draws, "below_180f"), num(draws, "coldest_out_k"), found)
    };
    let (cold, _, found) = rinse(12_000.0);
    assert!(cold < 0.5 && !found, "{cold} of 160 racks");
    let (cold, coldest_k, found) = rinse(6_000.0);
    assert!(cold > 100.0 && found, "{cold} of 160 racks");
    let steady_k = 316.483 + 6_000.0 / (4.96 / 90.0 * WATER_J_KG_K);
    assert!(
        (coldest_k - steady_k).abs() < 2.0,
        "{coldest_k} K against {steady_k} K"
    );
}

#[test]
fn a_plate_waits_warmer_under_the_lamp_than_under_a_dark_one() {
    let lit = kitchen(&[]).expect("runs");
    let dark = kitchen(&[(&["day_types", "open", "appliances", LAMP, "on"], "[]")]).expect("runs");
    let centres = |r: &JsonValue| -> Vec<f64> {
        items(get(row(r, LAMP), "held"))
            .iter()
            .map(|h| num(h, "centre_k"))
            .collect()
    };
    let (lit, dark) = (centres(&lit), centres(&dark));
    println!("case=warm-lamp lit={lit:?} dark={dark:?}");
    assert_eq!(lit.len(), 4);
    for (l, d) in lit.iter().zip(&dark) {
        assert!(l - d > 1.0 && *l < 347.039, "lit {l} K, dark {d} K");
    }
}

#[test]
fn a_kettle_uses_the_limit_of_its_lining_and_not_the_metal_behind_it() {
    let run = |surface, limit| {
        kitchen(&[
            (&["models", KETTLE, "surface"], surface),
            (&["models", KETTLE, "jacket_max_k"], limit),
        ])
    };
    let tin = r#""cookware-tin-lined-copper""#;
    let err = run(tin, "505.09").expect_err("too hot for the tin");
    assert!(
        err.contains("tin-lined-copper") && err.contains("231.93 C"),
        "{err}"
    );
    for (surface, limit) in [
        (tin, "430"),
        (r#""cookware-copper""#, "505.09"),
        (r#""cookware-ss316-etched""#, "430"),
    ] {
        let report = run(surface, limit).expect("kettle runs");
        let batches = items(get(row(&report, KETTLE), "batches"));
        assert_eq!(batches.len(), 2);
        assert!(num(&batches[0], "heat_up_s") > num(&batches[1], "heat_up_s"));
    }
}

#[test]
fn what_the_warm_side_cannot_do_is_refused_by_name() {
    let open = ["day_types", "open", "appliances"];
    let at = |id: &'static str, key: &'static str| [open[0], open[1], open[2], id, key];
    let use_at = |at_s: f64, kg: f64| {
        format!(r#"{{"at_s": {at_s}, "for_s": 3600, "kg": {kg}, "in_k": 288.15}}"#)
    };
    let gas_kettle = {
        let text = fs::read_to_string(example(WARM_SIDE)).expect("the example kitchen");
        let mut root = parse_canonical_json(&text).expect("JSON");
        let mut v = &mut root;
        for key in ["operation", "schedule", "models", KETTLE] {
            v = child(v, key);
        }
        write_canonical_json(v).expect("finite numbers")
    };
    let cases: Vec<(Vec<&str>, String, &str)> = vec![
        (
            vec!["models", "range-6b-1"],
            gas_kettle,
            "a kettle model cannot run fixture range-6b-1, which is heated by GasBurner",
        ),
        (
            at(KETTLE, "water").to_vec(),
            format!("[{}, {}]", use_at(30_000.0, 50.0), use_at(32_000.0, 50.0)),
            "the use at 32000 s starts before the one at 30000 s has ended",
        ),
        (
            at(KETTLE, "water").to_vec(),
            format!("[{}]", use_at(30_000.0, 200.0)),
            "200",
        ),
        (
            at(BOOSTER, "water").to_vec(),
            r#"[{"at_s": 46800, "for_s": 12, "kg": 4.96, "in_k": 316.483, "repeat_every_s": 90}]"#
                .to_owned(),
            "a repeated use gives both repeat_every_s and until_s",
        ),
        (
            at(LAMP, "water").to_vec(),
            format!("[{}]", use_at(43_200.0, 1.0)),
            "only a kettle or a dish booster takes water",
        ),
        (
            at(KETTLE, "loads").to_vec(),
            r#"[{"at_s": 30000}]"#.to_owned(),
            "only a fryer, an oven, a griddle, a heat lamp, a water bath, a toaster, an air fryer \
             or a microwave oven takes food loads",
        ),
    ];
    for (path, value, why) in cases {
        let err = kitchen(&[(&path, &value)]).expect_err(why);
        println!("case=warm-refusal {err}");
        assert!(err.contains(why), "{path:?}: {err}");
    }
    // PTFE is refused above 260 C in the one appliance here that heats a cookware surface.
    let err = kitchen(&[
        (&["models", KETTLE, "surface"], "\"cookware-ptfe-nonstick\""),
        (&["models", KETTLE, "jacket_max_k"], "540"),
    ])
    .expect_err("PTFE over a 540 K jacket");
    println!("case=warm-refusal {err}");
    assert!(err.contains("ptfe") && err.contains("260 C"), "{err}");
}
