//! `frankensim kitchen-uq`: the bands against two things known without them (an element's power
//! goes as the square of its voltage, and a door left open cannot change the preheat before it),
//! then the limits, the refusals and the command end to end.
//!
//! Each case logs its bands (`cargo test -p fs-cli --test kitchen_uq_cli -- --nocapture`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use fs_cli::kitchen_uq_command::{KITCHEN_UQ_FILE, kitchen_uq_report};
use fs_scenario::kitchen::{JsonValue, parse_canonical_json, write_canonical_json};

type Object = BTreeMap<String, JsonValue>;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/kitchen_uq")
}

/// The committed spec `name` with `edit` applied, as JSON text.
fn spec(name: &str, edit: impl FnOnce(&mut Object)) -> String {
    let text = fs::read_to_string(fixtures().join(name)).expect("read spec");
    let JsonValue::Object(mut top) = parse_canonical_json(&text).expect("parse spec") else {
        panic!("{name} is not an object");
    };
    edit(&mut top);
    write_canonical_json(&JsonValue::Object(top)).expect("write spec")
}

fn numbers(pairs: &[(&str, f64)]) -> JsonValue {
    JsonValue::Object(
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), JsonValue::Number(*v)))
            .collect(),
    )
}

/// The report's two results (preheat, then recovery) for `spec`.
fn results(case: &str, spec: &str) -> [Object; 2] {
    let report = kitchen_uq_report(spec, &fixtures()).unwrap_or_else(|e| panic!("{case}: {e}"));
    let JsonValue::Object(mut top) = report else {
        panic!("{case}: not an object");
    };
    let Some(JsonValue::Array(items)) = top.remove("results") else {
        panic!("{case}: no results");
    };
    let both: Vec<Object> = items
        .into_iter()
        .map(|item| match item {
            JsonValue::Object(m) => m,
            _ => panic!("{case}: a result is not an object"),
        })
        .collect();
    for r in &both {
        let line = write_canonical_json(&JsonValue::Object(r.clone())).expect("encode");
        eprintln!("case={case} {line}");
    }
    both.try_into().expect("two results")
}

fn get(r: &Object, key: &str) -> f64 {
    match r.get(key) {
        Some(JsonValue::Number(v)) => *v,
        other => panic!("{key}: {other:?}"),
    }
}

fn decision(r: &Object) -> &str {
    match r.get("decision") {
        Some(JsonValue::String(s)) => s,
        other => panic!("decision: {other:?}"),
    }
}

/// With no tolerance every sample is the run at the stated inputs.
#[test]
fn no_tolerance_gives_no_band() {
    let fryer = spec("fryer.spec.json", |m| {
        let none = [
            ("thermostat_k", 0.0),
            ("supply_v", 0.0),
            ("load_mass_kg", 0.0),
            ("load_t0_k", 0.0),
        ];
        m.insert("tolerance_sd".to_owned(), numbers(&none));
    });
    for r in results("fryer-no-tolerance", &fryer) {
        let point = get(&r, "at_stated_inputs");
        assert!(point > 0.0);
        for key in ["min", "p05", "p50", "p95", "max"] {
            assert!((get(&r, key) - point).abs() < 1.0e-9, "{key}: {r:?}");
        }
    }
}

/// Resistance elements draw (V / Vr)^2 of their rating, so a supply of 208 V with a standard
/// deviation of 3 V moves the input by 2 x 3 / 208 = 2.9 %, and the preheat time by that share or
/// a little more: the vat's losses come out of the same input. A normal band from the 5th to the
/// 95th percentile is 2 x 1.645 standard deviations wide.
#[test]
fn a_supply_tolerance_moves_the_preheat_as_the_square_of_the_voltage() {
    let fryer = spec("fryer.spec.json", |m| {
        let supply_only = [
            ("thermostat_k", 0.0),
            ("supply_v", 3.0),
            ("load_mass_kg", 0.0),
            ("load_t0_k", 0.0),
        ];
        m.insert("tolerance_sd".to_owned(), numbers(&supply_only));
    });
    let [preheat, _] = results("fryer-supply-only", &fryer);
    let relative_sd =
        (get(&preheat, "p95") - get(&preheat, "p05")) / (2.0 * 1.645) / get(&preheat, "p50");
    let ratio = relative_sd / (2.0 * 3.0 / 208.0);
    eprintln!("case=fryer-supply-only relative_sd={relative_sd:.5} over_square_law={ratio:.4}");
    assert!((0.90..1.20).contains(&ratio), "{ratio}");
}

/// The door opens after the cabinet is hot: its tolerance widens the recovery and leaves the
/// preheat alone.
#[test]
fn a_door_tolerance_widens_the_recovery_and_not_the_preheat() {
    let cabinet = |door_open_s: f64| {
        spec("cabinet.spec.json", |m| {
            let door_only = [
                ("thermostat_k", 0.0),
                ("supply_v", 0.0),
                ("door_open_s", door_open_s),
            ];
            m.insert("tolerance_sd".to_owned(), numbers(&door_only));
        })
    };
    let width = |r: &Object| get(r, "p95") - get(r, "p05");
    let [preheat_2, recovery_2] = results("cabinet-door-2s", &cabinet(2.0));
    let [preheat_4, recovery_4] = results("cabinet-door-4s", &cabinet(4.0));
    assert!(width(&preheat_2) < 1.0e-9 && width(&preheat_4) < 1.0e-9);
    assert!(width(&recovery_2) > 0.0);
    assert!(width(&recovery_4) > 1.5 * width(&recovery_2));
}

/// A limit gives the share of samples inside it. Pass or fail needs a stated bound on the model's
/// own error as well.
#[test]
fn a_limit_is_decided_only_with_a_bound_on_the_model_error() {
    let text = fs::read_to_string(fixtures().join("cabinet.spec.json")).expect("read spec");
    let [preheat, _] = results("cabinet", &text);
    let (p05, p95) = (get(&preheat, "p05"), get(&preheat, "p95"));
    assert!(
        p05 < p95 && !preheat.contains_key("decision"),
        "{preheat:?}"
    );

    let with = |limit: f64, half_width_s: Option<f64>| {
        let s = spec("cabinet.spec.json", |m| {
            m.insert("limits".to_owned(), numbers(&[("preheat_s", limit)]));
            if let Some(w) = half_width_s {
                let JsonValue::Object(mut a) = numbers(&[("half_width_s", w)]) else {
                    unreachable!()
                };
                let source = "stopwatch comparison on another cabinet".to_owned();
                a.insert("source".to_owned(), JsonValue::String(source));
                m.insert("model_allowance".to_owned(), JsonValue::Object(a));
            }
        });
        let [preheat, recovery] = results(&format!("cabinet-limit-{limit:.0}"), &s);
        assert!(
            !recovery.contains_key("decision"),
            "only the preheat has a limit"
        );
        preheat
    };
    let unknown = with(2.0 * p95, None);
    assert_eq!(decision(&unknown), "undecided");
    assert!((get(&unknown, "share_within_limit") - 1.0).abs() < 1.0e-12);
    assert_eq!(decision(&with(2.0 * p95, Some(10.0))), "pass");
    let late = with(0.5 * p05, Some(10.0));
    assert_eq!(decision(&late), "fail");
    assert!(get(&late, "share_within_limit").abs() < 1.0e-12);
    assert_eq!(
        decision(&with(get(&preheat, "p50"), Some(10.0))),
        "undecided"
    );
}

/// A tolerance that does not belong to the appliance, or is missing, is named and refused.
#[test]
fn a_tolerance_that_would_be_ignored_is_refused() {
    let tolerance = |name: &str, pairs: &[(&str, f64)]| {
        let s = spec(name, |m| {
            m.insert("tolerance_sd".to_owned(), numbers(pairs));
        });
        kitchen_uq_report(&s, &fixtures()).expect_err("refused")
    };
    let door_on_fryer = tolerance(
        "fryer.spec.json",
        &[
            ("thermostat_k", 1.0),
            ("supply_v", 1.0),
            ("load_mass_kg", 0.0),
            ("load_t0_k", 0.0),
            ("door_open_s", 3.0),
        ],
    );
    assert!(
        door_on_fryer.contains("spec.tolerance_sd.door_open_s"),
        "{door_on_fryer}"
    );
    let missing = tolerance(
        "cabinet.spec.json",
        &[("thermostat_k", 1.0), ("supply_v", 1.0)],
    );
    assert!(missing.contains("door_open_s is required"), "{missing}");
}

fn frankensim(args: &[&Path]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .arg("kitchen-uq")
        .args(args)
        .output()
        .expect("run frankensim")
}

#[test]
fn the_command_writes_the_same_report_twice_and_refuses_by_name() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("kitchen_uq_cli");
    let cabinet = fixtures().join("cabinet.spec.json");
    let run = |name: &str| {
        let out = dir.join(name);
        let o = frankensim(&[&cabinet, &out]);
        let stdout = String::from_utf8_lossy(&o.stdout).into_owned();
        eprintln!("case=cli-{name} exit={:?}\n{stdout}", o.status.code());
        assert_eq!(
            o.status.code(),
            Some(0),
            "{}",
            String::from_utf8_lossy(&o.stderr)
        );
        assert!(
            stdout.contains("cabinet-door-recovery-s: at_stated_inputs="),
            "{stdout}"
        );
        fs::read_to_string(out.join(KITCHEN_UQ_FILE)).expect("report")
    };
    let first = run("first");
    assert_eq!(first, run("second"));
    let text = fs::read_to_string(&cabinet).expect("read spec");
    let report = kitchen_uq_report(&text, &fixtures()).expect("report");
    assert_eq!(first, write_canonical_json(&report).expect("encode"));

    let bad = dir.join("wrong-schema.spec.json");
    let wrong = spec("cabinet.spec.json", |m| {
        m.insert(
            "schema".to_owned(),
            JsonValue::String("something-else".to_owned()),
        );
    });
    fs::write(&bad, wrong).expect("write spec");
    let refused = frankensim(&[&bad, &dir.join("refused")]);
    assert_eq!(refused.status.code(), Some(4));
    assert!(String::from_utf8_lossy(&refused.stderr).contains("spec.schema must be"));
    assert_eq!(frankensim(&[&cabinet]).status.code(), Some(2));
}
