//! `frankensim kitchen-capex` (`frankensim-rc-1109-root-3gc12.29.38`):
//! 1. `demand-shave` compares with the operator's own switch-on times: every input that bears on it changes the
//!    answer, applying the advice changes the bill by what it promised, and the month's peak never rises.
//! 2. `capex-audit` judges a purchase by the operator's own bill before and after, at the price they type.
//! 3. The layout search of a built-in room, and every other answer with built-in numbers, says so on each output.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use fs_cli::kitchen_capex_demand::{
    BUILT_IN_NUMBERS, CandidateLayout, DESIGN_SCREEN_DISCLAIMER, FixtureRole,
    ImmovableKitchenEnvelope, LayoutCodeViolationKind, LayoutFixture, NOT_IN_THE_BILL, Rect2dM,
    check_layout_code_feasibility, demand_shave, find_oem_brand_leak,
    illuminate_immovable_hood_atlas, layout_atlas_to_canonical_json, purchase_audit,
};
use fs_cli::kitchen_run::screen_request_in;
use fs_scenario::kitchen::{JsonValue, parse_canonical_json, write_canonical_json};

fn temp_test_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir =
        std::env::temp_dir().join(format!("fs_cli_capex_{tag}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn kitchens() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/kitchen_wasm_parity")
}

/// A file the help and the contract show.
fn example(name: &str) -> String {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/kitchen_capex");
    fs::read_to_string(folder.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn json(text: &str) -> JsonValue {
    parse_canonical_json(text).unwrap_or_else(|e| panic!("{e}: {text}"))
}

fn encode(v: &JsonValue) -> String {
    write_canonical_json(v).expect("encode")
}

/// The value at a dotted path; a number steps into an array.
fn at_mut<'a>(v: &'a mut JsonValue, path: &str) -> &'a mut JsonValue {
    path.split('.').fold(v, |v, key| match v {
        JsonValue::Object(m) => m.entry(key.to_owned()).or_insert(JsonValue::Null),
        JsonValue::Array(a) => &mut a[key.parse::<usize>().expect("index")],
        other => panic!("no {key} of {path} in {other:?}"),
    })
}

fn at(v: &JsonValue, path: &str) -> JsonValue {
    at_mut(&mut v.clone(), path).clone()
}

fn num(v: &JsonValue, path: &str) -> f64 {
    match at(v, path) {
        JsonValue::Number(n) => n,
        other => panic!("{path} is {other:?}"),
    }
}

fn says(report: &JsonValue) -> String {
    let JsonValue::Array(lines) = at(report, "says") else {
        panic!("says")
    };
    lines
        .iter()
        .map(|l| match l {
            JsonValue::String(s) => s.as_str(),
            other => panic!("{other:?}"),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn set(v: &mut JsonValue, path: &str, text: &str) {
    *at_mut(v, path) = json(text);
}

/// The shipped quick-service kitchen, its small oven computed instead of typed and switched on with the staff.
fn quick_service() -> JsonValue {
    json(&example("quick_service_day.json"))
}

/// The shipped commissary on a quiet day, with its fryer and oven both switched on at 05:30 for 06:30. With a tenth
/// of the typed work the start sets the month's peak; with a third of it the morning's cooking does, at 10:46.
fn quiet_commissary(share: f64) -> JsonValue {
    let text = fs::read_to_string(kitchens().join("commissary_combi_3200.request.json"));
    let mut v = json(&text.expect("kitchen"));
    set(&mut v, "operation.schedule.step_s", "60");
    let typed = "operation.schedule.day_types.production.typed_duty.fixtures";
    let JsonValue::Object(typed) = at_mut(&mut v, typed) else {
        panic!("typed fixtures")
    };
    for duty in typed.values_mut() {
        let JsonValue::Array(duty) = duty else {
            panic!("duty")
        };
        for x in duty {
            let JsonValue::Number(x) = x else {
                panic!("fraction")
            };
            *x *= share;
        }
    }
    set(
        &mut v,
        "operation.startup",
        r#"{"day_type":"production","staff_arrive_s":18000,"ready_by":{"combi-rollin-1":23400,"fryer-twin-1":23400}}"#,
    );
    v
}

fn shave(v: &JsonValue) -> Result<JsonValue, String> {
    demand_shave(&encode(v), &kitchens())
}

/// `v` with the switch-on times a report advises.
fn advised(v: &JsonValue, report: &JsonValue) -> JsonValue {
    let mut v = v.clone();
    let JsonValue::String(day) = at(report, "day_type") else {
        panic!("day type")
    };
    let JsonValue::Array(rows) = at(report, "appliances") else {
        panic!("appliances")
    };
    for row in rows {
        let JsonValue::String(id) = at(&row, "fixture_id") else {
            panic!("fixture")
        };
        *at_mut(
            &mut v,
            &format!("operation.schedule.day_types.{day}.appliances.{id}.on.0.0"),
        ) = at(&row, "switch_on_s");
    }
    v
}

#[test]
fn switch_on_advice_is_measured_against_the_operators_own_day() {
    for (kitchen, v) in [
        ("quick-service", quick_service()),
        ("quiet commissary", quiet_commissary(0.1)),
    ] {
        for (demand, energy) in [(18.5, 0.11), (42.0, 0.31)] {
            let mut v = v.clone();
            set(
                &mut v,
                "operation.tariff.demand_per_kw_month",
                &demand.to_string(),
            );
            set(
                &mut v,
                "operation.tariff.energy_per_kwh",
                &energy.to_string(),
            );
            let report = shave(&v).expect("advice");
            println!(
                "kitchen={kitchen} demand_per_kw={demand} energy_per_kwh={energy} advice={} own_kw={} kw={} saved={}\n{}",
                encode(&at(&report, "advice")),
                num(&report, "your_month_peak_15min_kw"),
                num(&report, "month_peak_15min_kw"),
                num(&report, "saved_per_month"),
                says(&report)
            );
            assert_eq!(at(&report, "advice"), json("\"change\""));
            // The month's peak never rises, and the bill falls.
            assert!(
                num(&report, "month_peak_15min_kw") <= num(&report, "your_month_peak_15min_kw")
            );
            assert!(num(&report, "saved_per_month") > 0.0);
            // Typing the advice into the kitchen file changes `kitchen-run`'s bill by what was promised.
            let bill = |v: &JsonValue| {
                let run = screen_request_in(&encode(v), &kitchens()).expect("kitchen-run");
                num(&run, "bill.month.total_cost")
            };
            let fell = bill(&v) - bill(&advised(&v, &report));
            assert!(
                (fell - num(&report, "saved_per_month")).abs() < 0.002,
                "{kitchen}: the bill falls by {fell}"
            );
            // Asked again with those times, there is nothing left to change.
            let again = shave(&advised(&v, &report)).expect("again");
            assert_eq!(at(&again, "advice"), json("\"keep\""), "{}", says(&again));
            assert_eq!(num(&again, "saved_per_month"), 0.0);
            assert_eq!(at(&again, "peak_cut_percent"), JsonValue::Null);
        }
    }
}

#[test]
fn staggering_the_start_cuts_the_peak_it_sets() {
    let report = shave(&quiet_commissary(0.1)).expect("advice");
    println!("{}", encode(&report));
    assert!(num(&report, "peak_cut_percent") > 5.0);
    assert!(num(&report, "demand_saved_per_month") > 0.0);
    // Both stay hot in time, and neither starts before the staff.
    for i in 0..2 {
        assert!(num(&report, &format!("appliances.{i}.ready_s")) <= 23_400.0);
        assert!(num(&report, &format!("appliances.{i}.switch_on_s")) >= 18_000.0);
    }
    // Where the start does not set the peak, moving it saves no demand and none is claimed.
    let report = shave(&quiet_commissary(1.0 / 3.0)).expect("advice");
    println!("{}", encode(&report));
    let own = num(&report, "your_month_peak_15min_kw");
    assert_eq!(num(&report, "month_peak_15min_kw"), own);
    assert_eq!(num(&report, "demand_saved_per_month"), 0.0);
}

#[test]
fn a_day_that_leaves_an_appliance_cold_is_called_late_and_not_a_saving() {
    let mut v = quick_service();
    set(
        &mut v,
        "operation.schedule.day_types.open.appliances.combi-6pan-1.on.0.0",
        "35700",
    );
    let report = shave(&v).expect("advice");
    let said = says(&report);
    println!("{said}");
    assert_eq!(at(&report, "advice"), json("\"too-late\""));
    assert!(said.contains("combi-6pan-1 is switched on at 09:55 and hot at 10:13, after 10:00"));
    assert!(!said.contains("saves"), "{said}");
    assert_eq!(at(&report, "peak_cut_percent"), JsonValue::Null);
}

#[test]
fn without_the_operators_own_schedule_no_saving_is_given() {
    for (missing, reason) in [
        ("schedule", "a saving is measured against your own day"),
        ("startup", "the time each appliance must be hot"),
    ] {
        let mut v = quick_service();
        let JsonValue::Object(op) = at_mut(&mut v, "operation") else {
            panic!("operation")
        };
        op.remove(missing);
        let err = shave(&v).unwrap_err();
        assert!(err.contains(reason) && !err.contains('%'), "{err}");
    }
    // Without a tariff there is no money, only the peak.
    let mut v = quiet_commissary(0.1);
    let JsonValue::Object(op) = at_mut(&mut v, "operation") else {
        panic!("operation")
    };
    op.remove("tariff");
    let report = shave(&v).expect("advice");
    assert_eq!(at(&report, "saved_per_month"), JsonValue::Null);
    assert!(num(&report, "month_peak_15min_kw") < num(&report, "your_month_peak_15min_kw"));
    // The old built-in kitchen's request is not a kitchen file.
    let err = demand_shave(
        r#"{"phases":3,"demand_tariff_usd_per_kw_mo":22.5}"#,
        &kitchens(),
    );
    assert!(err.unwrap_err().contains("kitchen-run"));
}

/// Change every value under `operation.{tariff,startup,schedule}` in turn: the report changes, or the value is
/// refused, or it is one of the listed few that cannot bear on an empty oven's morning.
#[test]
fn every_operating_input_changes_the_switch_on_report_or_is_refused() {
    // The oven roasts nothing and makes no steam on this day, so what describes food and steam is idle, and so is
    // the site's air pressure.
    const IDLE: [&str; 13] = [
        "operation.tariff.tou.0.name",
        "operation.schedule.models.combi-6pan-1.cavity_depth_m",
        "operation.schedule.models.combi-6pan-1.cavity_height_m",
        "operation.schedule.models.combi-6pan-1.cavity_width_m",
        "operation.schedule.models.combi-6pan-1.food_h_w_m2_k",
        "operation.schedule.models.combi-6pan-1.pan_capacity",
        "operation.schedule.models.combi-6pan-1.room_rh",
        "operation.schedule.models.combi-6pan-1.steam_generator_w",
        "operation.schedule.models.combi-6pan-1.steam_idle_room_k",
        "operation.schedule.models.combi-6pan-1.steam_idle_w",
        "operation.schedule.models.combi-6pan-1.steam_water_in_k",
        "operation.schedule.models.combi-6pan-1.test_p_pa",
        "operation.schedule.site_elevation_m",
    ];
    // Values on the step grid, inside the day or whole, where a tenth more would not be.
    const TO: [(&str, &str); 9] = [
        ("operation.tariff.currency", "\"EUR\""),
        ("operation.tariff.tou.0.to_h", "19"),
        ("operation.startup.staff_arrive_s", "28800"),
        ("operation.schedule.step_s", "30"),
        ("operation.schedule.site_elevation_m", "1500"),
        ("operation.schedule.models.combi-6pan-1.units", "2"),
        (
            "operation.schedule.models.combi-6pan-1.differential_k",
            "12",
        ),
        ("operation.schedule.day_types.open.days_per_month", "26"),
        (
            "operation.schedule.day_types.open.appliances.combi-6pan-1.on.0.0",
            "28800",
        ),
    ];
    fn leaves(v: &JsonValue, path: &str, out: &mut Vec<String>) {
        match v {
            JsonValue::Object(m) => {
                for (k, v) in m {
                    leaves(v, &format!("{path}.{k}"), out);
                }
            }
            JsonValue::Array(a) => {
                // Of a day's duty, the first quarter hour that is not idle.
                let one = a.len() > 20;
                let busy = |v: &&JsonValue| **v != JsonValue::Number(0.0);
                let first = a.iter().find(busy).unwrap_or(&a[0]);
                for (i, v) in a.iter().enumerate() {
                    if !one || std::ptr::eq(v, first) {
                        leaves(v, &format!("{path}.{i}"), out);
                    }
                }
            }
            _ => out.push(path.to_owned()),
        }
    }
    let base = quick_service();
    let before = encode(&shave(&base).expect("base"));
    let mut paths = Vec::new();
    for part in ["tariff", "startup", "schedule"] {
        let path = format!("operation.{part}");
        leaves(&at(&base, &path), &path, &mut paths);
    }
    let mut unchanged = Vec::new();
    for path in &paths {
        let old = at(&base, path);
        let new = match (TO.iter().find(|(p, _)| p == path), &old) {
            (Some((_, new)), _) => json(new),
            (None, JsonValue::Number(x)) => {
                JsonValue::Number(x * 1.1 + f64::from(u8::from(*x == 0.0)))
            }
            (None, JsonValue::String(s)) => JsonValue::String(format!("{s}x")),
            (None, other) => panic!("{path} is {other:?}"),
        };
        let mut v = base.clone();
        *at_mut(&mut v, path) = new.clone();
        let outcome = match shave(&v) {
            Err(e) => format!("refused: {e}"),
            Ok(report) if encode(&report) == before => {
                unchanged.push(path.as_str());
                "same".to_owned()
            }
            Ok(_) => "changed".to_owned(),
        };
        println!(
            "field={path} old={} new={} {outcome}",
            encode(&old),
            encode(&new)
        );
    }
    assert!(paths.len() > 40, "{} fields", paths.len());
    assert_eq!(unchanged, IDLE);
    // A field nobody reads is refused, wherever a misspelt optional one could be left out of the answer.
    for object in [
        "schedule",
        "schedule.day_types.open",
        "schedule.day_types.open.appliances.combi-6pan-1",
        "tariff",
        "tariff.tou.0",
    ] {
        let mut v = base.clone();
        set(&mut v, &format!("operation.{object}.oven_colour"), "3");
        let refused = shave(&v).expect_err(object);
        assert!(refused.contains("oven_colour"), "{object}: {refused}");
    }
}

/// Writes `kitchen`, `changes` and a purchase request into a folder and returns the request.
fn purchase(tag: &str, kitchen: &JsonValue, changes: &str, rest: &str) -> (PathBuf, String) {
    let dir = temp_test_dir(tag);
    fs::write(dir.join("kitchen.json"), encode(kitchen)).expect("kitchen");
    fs::write(dir.join("changes.json"), changes).expect("changes");
    let request = format!(
        r#"{{"schema":"frankensim.kitchen_purchase.v1","kitchen":"kitchen.json","changes":"changes.json",{rest}}}"#
    );
    fs::write(dir.join("purchase.json"), &request).expect("purchase");
    (dir, request)
}

fn option(report: &JsonValue, name: &str) -> JsonValue {
    let JsonValue::Array(rows) = at(report, "options") else {
        panic!("options")
    };
    rows.into_iter()
        .find(|r| at(r, "name") == JsonValue::String(name.to_owned()))
        .unwrap_or_else(|| panic!("no {name}"))
}

fn shipped(name: &str) -> JsonValue {
    json(&fs::read_to_string(kitchens().join(name)).expect("kitchen"))
}

#[test]
fn a_purchase_is_judged_by_the_operators_bill_before_and_after() {
    let prices = r#""horizon_months":36,"prices":{"smaller oven":{"price":1500},"bigger toaster":{"price":400}}"#;
    let mut saved = Vec::new();
    for (demand, energy) in [(18.5, 0.11), (42.0, 0.31)] {
        let mut kitchen = shipped("mall_qsr_400.request.json");
        set(
            &mut kitchen,
            "operation.tariff.demand_per_kw_month",
            &demand.to_string(),
        );
        set(
            &mut kitchen,
            "operation.tariff.energy_per_kwh",
            &energy.to_string(),
        );
        let (dir, request) = purchase("tariffs", &kitchen, &example("changes.json"), prices);
        let report = purchase_audit(&request, &dir).expect("audit");
        println!(
            "demand_per_kw={demand} energy_per_kwh={energy}\n{}",
            says(&report)
        );
        // The same kitchen with the smaller oven typed in by hand.
        let bill = |v: &JsonValue| {
            let run = screen_request_in(&encode(v), &dir).expect("kitchen-run");
            num(&run, "bill.month.total_cost")
        };
        let mut swapped = kitchen.clone();
        let JsonValue::Array(fixtures) = at_mut(&mut swapped, "assembly.fixtures") else {
            panic!("fixtures")
        };
        let oven = fixtures
            .iter_mut()
            .find(|f| at(f, "fixture_id") == json("\"combi-6pan-1\""))
            .expect("oven");
        set(oven, "rated_power_w", "7000");
        let fell = bill(&kitchen) - bill(&swapped);
        let oven = option(&report, "smaller oven");
        assert!(fell > 1.0, "the smaller oven saves {fell}");
        assert!((num(&oven, "saved_per_month") - fell).abs() < 0.002);
        assert!((num(&oven, "payback_months") - 1_500.0 / fell).abs() < 0.01);
        assert!((num(&oven, "ahead_after_those_months") - (36.0 * fell - 1_500.0)).abs() < 0.1);
        assert!((num(&oven, "worth_at_most") - 36.0 * fell).abs() < 0.1);
        // More power costs more to run, whatever its price.
        let toaster = option(&report, "bigger toaster");
        assert!(num(&toaster, "saved_per_month") < 0.0);
        assert_eq!(at(&toaster, "payback_months"), JsonValue::Null);
        assert!(says(&report).contains("bigger toaster: saves nothing"));
        assert!(says(&report).contains(NOT_IN_THE_BILL));
        saved.push(fell);
    }
    assert!(
        saved[1] > 1.5 * saved[0],
        "dearer electricity saves more: {saved:?}"
    );
}

#[test]
fn every_purchase_input_changes_the_audit_or_is_refused() {
    let request = json(
        r#"{"schema":"frankensim.kitchen_purchase.v1","kitchen":"kitchen.json","changes":"changes.json",
            "horizon_months":36,"prices":{"smaller oven":{"price":1500,"extra_cost_per_month":5,"life_months":30},
            "bigger toaster":{"price":400}}}"#,
    );
    let (dir, _) = purchase(
        "fields",
        &shipped("mall_qsr_400.request.json"),
        &example("changes.json"),
        r#""prices":{}"#,
    );
    let commissary = encode(&shipped("commissary_models_3200.request.json"));
    fs::write(dir.join("other_kitchen.json"), commissary).expect("kitchen");
    let days = fs::read_to_string(kitchens().join("mall_qsr_400.changes.json")).expect("changes");
    fs::write(dir.join("other_changes.json"), days).expect("changes");
    let audit = |v: &JsonValue| purchase_audit(&encode(v), &dir);
    let before = audit(&request).expect("audit");
    for (path, new, expect) in [
        (
            "schema",
            "\"other\"",
            Some("capex-audit reads your own kitchen"),
        ),
        ("kitchen", "\"other_kitchen.json\"", Some("combi-6pan-1")),
        ("kitchen", "\"missing.json\"", Some("missing.json")),
        (
            "changes",
            "\"other_changes.json\"",
            Some("no price for the option"),
        ),
        ("horizon_months", "12", None),
        ("horizon_months", "0", Some("horizon_months")),
        ("prices.smaller oven.price", "900", None),
        ("prices.smaller oven.price", "-1", Some("price")),
        ("prices.smaller oven.extra_cost_per_month", "0", None),
        ("prices.smaller oven.life_months", "18", None),
        ("prices.smaller oven.colour", "3", Some("not used here")),
        ("prices.bigger toaster.price", "100", None),
        (
            "prices.third option",
            "{\"price\":1}",
            Some("not an option"),
        ),
        ("tickets", "\"tickets.csv\"", Some("come together")),
        ("n_draws", "256", Some("not used here")),
    ] {
        let mut v = request.clone();
        set(&mut v, path, new);
        let outcome = audit(&v);
        println!(
            "field={path} new={new} {}",
            outcome.as_ref().map_or_else(Clone::clone, says)
        );
        match (expect, outcome) {
            (None, Ok(report)) => assert_ne!(encode(&report), encode(&before), "{path}"),
            (Some(why), Err(e)) => assert!(e.contains(why), "{path}: {e}"),
            (expect, outcome) => panic!("{path}: expected {expect:?}, got {outcome:?}"),
        }
    }
    // Another kitchen, another answer.
    let mut busier = shipped("mall_qsr_400.request.json");
    set(
        &mut busier,
        "operation.schedule.day_types.open.days_per_month",
        "20",
    );
    fs::write(dir.join("kitchen.json"), encode(&busier)).expect("kitchen");
    assert_ne!(encode(&audit(&request).expect("audit")), encode(&before));
}

#[test]
fn an_appliance_outside_the_bill_and_a_kitchen_without_a_tariff_are_not_judged() {
    let kitchen = shipped("mall_qsr_400.request.json");
    let JsonValue::Array(fixtures) = at(&kitchen, "assembly.fixtures") else {
        panic!("fixtures")
    };
    let mut second = fixtures
        .into_iter()
        .find(|f| at(f, "fixture_id") == json("\"microwave-1\""))
        .expect("microwave");
    set(&mut second, "fixture_id", "\"microwave-2\"");
    let changes = format!(
        r#"{{"schema":"frankensim.kitchen_changes.v1","options":[{{"name":"second microwave","ops":[{{"op":"add_fixture","fixture":{}}}]}}]}}"#,
        encode(&second)
    );
    let rest = r#""horizon_months":36,"prices":{"second microwave":{"price":0}}"#;
    let (dir, request) = purchase("unbilled", &kitchen, &changes, rest);
    let report = purchase_audit(&request, &dir).expect("audit");
    println!("{}", says(&report));
    let row = option(&report, "second microwave");
    assert_eq!(at(&row, "saved_per_month"), JsonValue::Null);
    assert_eq!(at(&row, "payback_months"), JsonValue::Null);
    assert_eq!(at(&row, "not_in_bill"), json("[\"microwave-2\"]"));
    assert!(says(&report).contains("not judged"));

    let mut untariffed = kitchen;
    let JsonValue::Object(op) = at_mut(&mut untariffed, "operation") else {
        panic!("operation")
    };
    op.remove("tariff");
    let (dir, request) = purchase("untariffed", &untariffed, &changes, rest);
    let err = purchase_audit(&request, &dir).unwrap_err();
    assert!(err.contains("operation.tariff"), "{err}");
}

#[test]
fn layout_feasibility_gate_rejects_hood_egress_aisle_and_panel_violations() {
    let env = ImmovableKitchenEnvelope::default();

    // 1. Planted negative: Hot grease appliance breaches immovable Type I hood capture overhang
    let bad_hood = CandidateLayout {
        layout_id: "planted-bad-hood".to_string(),
        fixtures: vec![LayoutFixture {
            fixture_id: "fryer-outside-hood".to_string(),
            archetype_id: "NSF-FRYER-TWIN-BATTERY-32IN".to_string(),
            role: FixtureRole::HotGreaseAppliance,
            footprint: Rect2dM::new(5.10, 5.888, 0.30, 1.15), // x_max > 5.40 - 0.152
            door_swing_m: 0.35,
            capex_usd: 0.0,
            throughput_contrib_ord_hr: 40.0,
        }],
        cookline_aisle_clear_m: 1.20,
        pivot_step_travel_m_per_order: 2.2,
        t1_cold_footprint_m2: 6.0,
        capex_usd: 0.0,
        peak_throughput_ord_hr: 100.0,
        genotype: vec![0.0],
    };
    let rep_hood = check_layout_code_feasibility(&env, &bad_hood);
    assert!(!rep_hood.feasible);
    assert_eq!(rep_hood.disclaimer, DESIGN_SCREEN_DISCLAIMER);
    assert!(
        rep_hood
            .violations
            .iter()
            .any(|v| v.kind == LayoutCodeViolationKind::HoodCaptureViolation)
    );

    // 2. Planted negative: Blocked NFPA 101 egress corridor
    let bad_egress = CandidateLayout {
        layout_id: "planted-bad-egress".to_string(),
        fixtures: vec![LayoutFixture {
            fixture_id: "walkin-blocking-exit".to_string(),
            archetype_id: "NSF-WALKIN-COOLER-8X10".to_string(),
            role: FixtureRole::ColdStorage,
            footprint: Rect2dM::new(5.20, 7.00, 4.00, 6.50), // overlaps egress x in [6.15, 7.20]
            door_swing_m: 0.72,
            capex_usd: 0.0,
            throughput_contrib_ord_hr: 0.0,
        }],
        cookline_aisle_clear_m: 1.20,
        pivot_step_travel_m_per_order: 2.4,
        t1_cold_footprint_m2: 4.5,
        capex_usd: 0.0,
        peak_throughput_ord_hr: 100.0,
        genotype: vec![0.0],
    };
    let rep_egress = check_layout_code_feasibility(&env, &bad_egress);
    assert!(!rep_egress.feasible);
    assert!(
        rep_egress
            .violations
            .iter()
            .any(|v| v.kind == LayoutCodeViolationKind::BlockedEgressPath)
    );

    // 3. Planted negative: Narrow aisle below 20.5"x26" speed-rack clearance
    let bad_aisle = CandidateLayout {
        layout_id: "planted-narrow-aisle".to_string(),
        fixtures: vec![
            LayoutFixture {
                fixture_id: "range-1".to_string(),
                archetype_id: "NSF-RANGE-6BURNER-36IN".to_string(),
                role: FixtureRole::HotGreaseAppliance,
                footprint: Rect2dM::new(0.60, 1.514, 0.30, 1.164),
                door_swing_m: 0.45,
                capex_usd: 0.0,
                throughput_contrib_ord_hr: 40.0,
            },
            LayoutFixture {
                fixture_id: "makeline-too-close".to_string(),
                archetype_id: "NSF-SANDWICH-PREP-TABLE-60IN".to_string(),
                role: FixtureRole::PrepOrMakeline,
                footprint: Rect2dM::new(0.60, 2.124, 1.88, 2.744), // only 0.716 m clear
                door_swing_m: 0.40,
                capex_usd: 0.0,
                throughput_contrib_ord_hr: 20.0,
            },
        ],
        cookline_aisle_clear_m: 0.716,
        pivot_step_travel_m_per_order: 1.6,
        t1_cold_footprint_m2: 6.0,
        capex_usd: 0.0,
        peak_throughput_ord_hr: 100.0,
        genotype: vec![0.0],
    };
    let rep_aisle = check_layout_code_feasibility(&env, &bad_aisle);
    assert!(!rep_aisle.feasible);
    assert!(
        rep_aisle
            .violations
            .iter()
            .any(|v| v.kind == LayoutCodeViolationKind::InsufficientSpeedRackAisle)
    );

    // 4. Planted negative: NEC 110.26 electrical panel working space obstruction
    let bad_panel = CandidateLayout {
        layout_id: "planted-panel-blocked".to_string(),
        fixtures: vec![LayoutFixture {
            fixture_id: "rack-blocking-panel".to_string(),
            archetype_id: "NSF-SPEED-RACK-20PAN".to_string(),
            role: FixtureRole::SpeedRackBay,
            footprint: Rect2dM::new(6.40, 6.92, 0.40, 1.06),
            door_swing_m: 0.0,
            capex_usd: 0.0,
            throughput_contrib_ord_hr: 0.0,
        }],
        cookline_aisle_clear_m: 1.25,
        pivot_step_travel_m_per_order: 2.0,
        t1_cold_footprint_m2: 6.0,
        capex_usd: 0.0,
        peak_throughput_ord_hr: 100.0,
        genotype: vec![0.0],
    };
    let rep_panel = check_layout_code_feasibility(&env, &bad_panel);
    assert!(!rep_panel.feasible);
    assert!(
        rep_panel
            .violations
            .iter()
            .any(|v| v.kind == LayoutCodeViolationKind::NecPanelClearanceBlocked)
    );
}

#[test]
fn map_elites_atlas_rejects_all_infeasible_and_illuminates_at_least_12_cells() {
    let env = ImmovableKitchenEnvelope::default();
    let atlas = illuminate_immovable_hood_atlas(&env, 240, 74_202_611)
        .expect("illuminate 4D immovable-hood layout atlas");

    assert_eq!(atlas.disclaimer, DESIGN_SCREEN_DISCLAIMER);
    assert_eq!(
        atlas.accepted_infeasible, 0,
        "100% of code-infeasible layouts must be rejected"
    );
    assert!(
        atlas.rejected_infeasible >= 40,
        "expected planted infeasible mutations to be caught and counted"
    );
    assert!(
        atlas.illuminated_cells >= 12,
        "expected >= 12 illuminated 4D cells, got {}",
        atlas.illuminated_cells
    );
    assert!(atlas.qd_score > 0.0);
    assert!(
        atlas
            .cells
            .iter()
            .all(|c| c.cvar_margin_fitness.is_finite() && c.cvar_margin_fitness >= 0.0)
    );

    let json = layout_atlas_to_canonical_json(&atlas).expect("serialize atlas JSON");
    assert!(json.contains(DESIGN_SCREEN_DISCLAIMER) && json.contains(BUILT_IN_NUMBERS));
    assert_eq!(find_oem_brand_leak(&json, true), None);
}

fn cli(args: &[&str]) -> fs_cli::CommandOutput {
    fs_cli::run(args.iter().map(|a| (*a).to_owned()))
}

#[test]
fn both_answers_run_from_the_command_line_and_say_what_they_found() {
    let prices = r#""horizon_months":36,"prices":{"smaller oven":{"price":1500},"bigger toaster":{"price":400}}"#;
    let (dir, _) = purchase("cli", &quick_service(), &example("changes.json"), prices);
    // The computed oven takes its power from its model, so the priced kitchen is the typed one.
    fs::write(
        dir.join("day.json"),
        fs::read_to_string(dir.join("kitchen.json")).expect("read"),
    )
    .expect("write");
    let typed = encode(&shipped("mall_qsr_400.request.json"));
    fs::write(dir.join("kitchen.json"), typed).expect("write");
    let out = dir.join("results");
    let path = |name: &str| dir.join(name).to_string_lossy().into_owned();
    for (sub, request, artifact, said) in [
        (
            "demand-shave",
            "day.json",
            "demand_shaver_report.json",
            "Switch on combi-6pan-1",
        ),
        (
            "capex-audit",
            "purchase.json",
            "capex_audit_report.json",
            "smaller oven: saves",
        ),
    ] {
        let results = out.to_string_lossy().into_owned();
        let text = cli(&["kitchen-capex", sub, &path(request), &results]);
        println!("{}", text.stdout);
        assert_eq!(text.exit_code, 0, "{}", text.stderr);
        assert!(text.stdout.starts_with(said), "{}", text.stdout);
        let machine = cli(&["--json", "kitchen-capex", sub, &path(request), &results]);
        let wire = json(machine.stdout.trim_end());
        assert_eq!(
            at(&wire, "disclaimer"),
            json(&format!("{DESIGN_SCREEN_DISCLAIMER:?}"))
        );
        let file = fs::read_to_string(out.join(artifact)).expect("artifact");
        assert_eq!(encode(&at(&wire, "report")), file);
        for output in [&text.stdout, &machine.stdout, &file] {
            assert!(
                !output.contains(BUILT_IN_NUMBERS),
                "{sub} uses the operator's numbers"
            );
        }
    }
    let refused = cli(&[
        "kitchen-capex",
        "demand-shave",
        &path("purchase.json"),
        "unused",
    ]);
    assert_eq!(refused.exit_code, 4);
    assert!(
        refused.stderr.contains("the one `kitchen-run` takes"),
        "{}",
        refused.stderr
    );
}

#[test]
fn every_answer_with_built_in_numbers_says_so_on_each_output() {
    let dir = temp_test_dir("demonstrations");
    let path = |name: &str| dir.join(name).to_string_lossy().into_owned();
    fs::write(dir.join("empty.json"), "{}").expect("write");
    let dates = r#"{"calibration_window_utc":"2026-12-01T00:00:00Z","calibration_expiry_utc":"2027-01-01T00:00:00Z","as_of_utc":"2026-12-24T00:00:00Z"}"#;
    fs::write(dir.join("dates.json"), dates).expect("write");
    let twin = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/kitchens/scenarios/portability/sea_level_72f.fsim.json");
    let twin = twin.to_string_lossy().into_owned();
    let (empty, dates, out) = (path("empty.json"), path("dates.json"), path("out"));
    for args in [
        vec!["kitchen-capex", "layout-atlas", &empty, &out],
        vec!["kitchen-opt", "qsr-whatif", &dates, &out],
        vec!["kitchen-wave4", "pilot-t1", &twin, &out],
        vec!["kitchen-wave4", "pilot-t2", &out],
    ] {
        for json in [false, true] {
            let mut argv = args.clone();
            if json {
                argv.insert(0, "--json");
            }
            let res = cli(&argv);
            assert_eq!(res.exit_code, 0, "{argv:?}: {}", res.stderr);
            assert!(
                res.stdout.contains(BUILT_IN_NUMBERS),
                "{argv:?}: {}",
                res.stdout
            );
        }
    }
    // The pack format of `qsr-whatif` has no field for the sentence; its files are named for it.
    for entry in fs::read_dir(&out).expect("results") {
        let file = entry.expect("entry").path();
        let bytes = fs::read(&file).expect("read");
        let named = file.to_string_lossy().contains(".demonstration.");
        let written = String::from_utf8_lossy(&bytes).contains(BUILT_IN_NUMBERS);
        println!("{} named={named} written={written}", file.display());
        assert!(named || written, "{} does not say so", file.display());
    }
    // It has its own room, and refuses to be given another.
    fs::write(dir.join("room.json"), r#"{"room_width_m":9.0}"#).expect("write");
    let refused = cli(&["kitchen-capex", "layout-atlas", &path("room.json"), &out]);
    assert_eq!(refused.exit_code, 4);
    assert!(
        refused.stderr.contains(BUILT_IN_NUMBERS),
        "{}",
        refused.stderr
    );
    // None of them is offered in the usage lines.
    for (verb, hidden) in [
        ("kitchen-capex", "layout-atlas"),
        ("kitchen-opt", "qsr-whatif"),
        ("kitchen-wave4", "pilot-t1"),
    ] {
        let help = cli(&[verb, "--help"]).stdout;
        let usage = help
            .lines()
            .find(|l| l.contains("frankensim"))
            .expect("usage");
        assert!(!usage.contains(hidden), "{usage}");
    }
}
