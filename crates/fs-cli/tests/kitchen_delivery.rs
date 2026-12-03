//! End to end: `kitchen-delivery` on the committed fixture of shoestring fries and fried
//! drumsticks in three containers, each in the same insulated delivery bag. Prints one line per
//! item and container: case, input digest, headline numbers, flags and wall time.

use std::ffi::OsStr;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use fs_blake3::hash_bytes;
use fs_cli::kitchen_delivery::{
    KITCHEN_DELIVERY_FILE, KITCHEN_DELIVERY_REQUEST_SCHEMA, KITCHEN_DELIVERY_SCHEMA,
};
use fs_scenario::kitchen::{JsonValue, parse_canonical_json};

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/kitchen_delivery/fries_and_drumsticks.json")
}

fn frankensim(args: &[&OsStr]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(args)
        .output()
        .expect("run frankensim")
}

fn at<'a>(v: &'a JsonValue, path: &[&str]) -> &'a JsonValue {
    path.iter().fold(v, |cur, key| match cur {
        JsonValue::Object(m) => m.get(*key).unwrap_or_else(|| panic!("no {path:?}")),
        _ => panic!("{path:?}: {key} is not inside an object"),
    })
}

fn arr(v: &JsonValue) -> &[JsonValue] {
    match v {
        JsonValue::Array(a) => a,
        other => panic!("not an array: {other:?}"),
    }
}

fn num(v: &JsonValue) -> f64 {
    match v {
        JsonValue::Number(x) => *x,
        other => panic!("not a number: {other:?}"),
    }
}

fn opt_num(v: &JsonValue) -> String {
    match v {
        JsonValue::Number(x) => format!("{x:.1}"),
        JsonValue::Null => "none".to_owned(),
        other => panic!("not a number or null: {other:?}"),
    }
}

fn st(v: &JsonValue) -> &str {
    match v {
        JsonValue::String(s) => s,
        other => panic!("not a string: {other:?}"),
    }
}

fn flag(v: &JsonValue) -> bool {
    matches!(v, JsonValue::Bool(true))
}

#[test]
fn fries_and_drumsticks_in_three_containers() {
    let req = fixture();
    let input = fs::read_to_string(&req).expect("fixture");
    let input_b3 = hash_bytes(input.as_bytes()).to_string()[..12].to_owned();
    let out = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("kitchen_delivery_e2e");
    let started = Instant::now();
    let run = frankensim(&[
        OsStr::new("kitchen-delivery"),
        req.as_os_str(),
        out.as_os_str(),
    ]);
    let wall_ms = started.elapsed().as_millis();
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert_eq!(
        run.status.code(),
        Some(0),
        "{stdout}{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        stdout
            .lines()
            .filter(|l| l.starts_with("delivery "))
            .count(),
        6,
        "one line per item and container: {stdout}"
    );
    let text = fs::read_to_string(out.join(KITCHEN_DELIVERY_FILE)).expect("report");
    let report = parse_canonical_json(&text).expect("json");
    assert_eq!(st(at(&report, &["schema"])), KITCHEN_DELIVERY_SCHEMA);
    assert_eq!(st(at(&report, &["basis"])), "ungraded");
    for key in [
        "max_food_enthalpy_defect",
        "max_food_mass_defect",
        "max_container_energy_defect",
    ] {
        let d = num(at(&report, &[key]));
        println!("{key}={d:e}");
        assert!(d < 1e-6, "{key} {d}");
    }
    let items = arr(at(&report, &["items"]));
    assert_eq!(items.len(), 2);
    for item in items {
        let id = st(at(item, &["id"]));
        let fried = at(item, &["out_of_the_oil"]);
        println!(
            "case={id}/out-of-the-oil input_b3={input_b3} centre_c={:.1} surface_c={:.1} crust_water_pct={:.1} oil_g={:.2} water_g={:.2} wall_ms={wall_ms}",
            num(at(fried, &["centre_c"])),
            num(at(fried, &["surface_c"])),
            num(at(fried, &["crust_water_pct"])),
            num(at(fried, &["oil_taken_up_g"])),
            num(at(fried, &["water_lost_g"])),
        );
        let cases = arr(at(item, &["containers"]));
        assert_eq!(cases.len(), 3, "{id}");
        let best = st(at(item, &["recommended_container"]));
        let mut best_minutes = None;
        for c in cases {
            let name = st(at(c, &["container"]));
            let mut flags = Vec::new();
            for (key, label) in [
                ("still_hot_at_end", "still-hot"),
                ("still_crisp_at_end", "still-crisp"),
                ("wall_card_held_at_range_end", "wall-card-held"),
            ] {
                if flag(at(c, &[key])) {
                    flags.push(label);
                }
            }
            if matches!(at(c, &["crisp_from_min"]), JsonValue::Null) {
                flags.push("never-crisp");
            }
            let last = |k: &str| num(arr(at(c, &["trace", k])).last().expect("samples"));
            println!(
                "case={id}/{name} input_b3={input_b3} servable_until_min={:.1} hot_until_min={} crisp_until_min={} radius_km={:.2} condensate_g={:.2} bag_condensate_g={:.2} centre_c_end={:.1} crust_water_pct_end={:.1} flags={} wall_ms={wall_ms}",
                num(at(c, &["servable_until_min"])),
                opt_num(at(c, &["hot_until_min"])),
                opt_num(at(c, &["crisp_until_min"])),
                num(at(c, &["radius_km"])),
                num(at(c, &["condensate_g"])),
                num(at(c, &["bag_condensate_g"])),
                last("centre_c"),
                last("crust_water_pct"),
                if flags.is_empty() {
                    "none".to_owned()
                } else {
                    flags.join(",")
                },
            );
            let series = |k: &str| {
                arr(at(c, &["trace", k]))
                    .iter()
                    .map(|v| format!("{:.1}", num(v)))
                    .collect::<Vec<_>>()
                    .join(",")
            };
            println!(
                "case={id}/{name}/trace crust_water_pct={} centre_c={}",
                series("crust_water_pct"),
                series("centre_c"),
            );
            assert_eq!(
                arr(at(c, &["trace", "minute"])).len(),
                41,
                "{id}: a sample a minute from 0 to 40"
            );
            assert!(num(at(c, &["radius_km"])) >= 0.0);
            if name == best {
                best_minutes = Some(num(at(c, &["servable_until_min"])));
            }
        }
        println!("case={id}/recommended input_b3={input_b3} container={best} wall_ms={wall_ms}");
        let best_minutes = best_minutes.unwrap_or_else(|| panic!("{id} recommends {best}"));
        assert!(
            cases
                .iter()
                .all(|c| num(at(c, &["servable_until_min"])) <= best_minutes),
            "{id}: the recommended container keeps it servable longest"
        );
        // The crust re-wets from the food's own core whatever the lid: fries go from 3.9 % to
        // ~23 % crust water by minute 5 in all three containers, vented and sealed within 0.3
        // points of each other at every minute, so the lid is no lever on crust water.
        let crust_at =
            |c: &JsonValue, minute: usize| num(&arr(at(c, &["trace", "crust_water_pct"]))[minute]);
        for c in cases {
            assert!(
                crust_at(c, 5) > crust_at(c, 0),
                "{id}/{}: the crust re-wets from inside ({} % at the lift, {} % at minute 5)",
                st(at(c, &["container"])),
                crust_at(c, 0),
                crust_at(c, 5)
            );
        }
        let (vented, sealed) = (&cases[0], &cases[1]);
        assert!(
            num(at(vented, &["condensate_g"])) < num(at(sealed, &["condensate_g"])),
            "{id}: less condensate under a vented lid"
        );
    }
}

#[test]
fn bad_requests_are_refused_and_usage_is_a_usage_error() {
    let fixture = fs::read_to_string(fixture()).expect("fixture");
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("kitchen_delivery_refusals");
    fs::create_dir_all(&dir).expect("mkdir");
    let cases = [
        (
            "unknown-wall-card",
            fixture.replace("fsri-xps-board-unconditioned-2022", "no-such-foam"),
            "no data/matdb/seed-v1/no-such-foam/properties.tsv",
        ),
        (
            "wrong-schema",
            fixture.replace(KITCHEN_DELIVERY_REQUEST_SCHEMA, "frankensim-kitchen-run-v1"),
            "request.schema",
        ),
        (
            "sphere",
            fixture.replacen("\"cylinder\"", "\"sphere\"", 1),
            "is not cylinder or slab",
        ),
    ];
    for (name, text, want) in cases {
        let req = dir.join(format!("{name}.json"));
        fs::write(&req, &text).expect("write");
        let started = Instant::now();
        let o = frankensim(&[
            OsStr::new("kitchen-delivery"),
            req.as_os_str(),
            dir.join(name).as_os_str(),
        ]);
        let stderr = String::from_utf8_lossy(&o.stderr);
        println!(
            "case=refusal/{name} input_b3={} exit={:?} wall_ms={}",
            &hash_bytes(text.as_bytes()).to_string()[..12],
            o.status.code(),
            started.elapsed().as_millis()
        );
        assert_eq!(o.status.code(), Some(4), "{name}: refused");
        assert!(stderr.contains(want), "{name}: {stderr}");
    }
    let o = frankensim(&[OsStr::new("kitchen-delivery"), OsStr::new("only-one")]);
    assert_eq!(
        o.status.code(),
        Some(2),
        "a wrong argument count is a usage error"
    );
}
