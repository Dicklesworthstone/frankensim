//! The operating month of a kitchen (`frankensim-hzfis.4.2`-`.4.4`) on the fine-dining exemplar:
//! the six-burner range and the four-zone induction suite run their days on the appliance-day
//! engine, every other powered fixture but the food processor runs a typed duty, and the month is
//! priced at a time-of-use tariff with a demand charge. The start-up card staggers the induction
//! suite against the afternoon prep load; the setback advisor explains why it has nothing to
//! offer appliances that never take a food load.

use std::collections::BTreeMap;
use std::f64::consts::FRAC_PI_2;
use std::fs;
use std::path::PathBuf;

use fs_cli::kitchen_appliance::basis;
use fs_cli::kitchen_run::{KITCHEN_RUN_REQUEST_SCHEMA, screen_request};
use fs_scenario::kitchen::{JsonValue, parse_canonical_json, write_canonical_json};

const HOUR: f64 = 3_600.0;
const LB_KG: f64 = 0.453_592_37;
const INCH_M: f64 = 0.0254;
const BTU_H_W: f64 = 1_055.055_852_62 / 3_600.0;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read_json(rel: &str) -> JsonValue {
    let text = fs::read_to_string(root().join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
    parse_canonical_json(&text).unwrap_or_else(|e| panic!("parse {rel}: {e}"))
}

fn obj(v: &JsonValue) -> &BTreeMap<String, JsonValue> {
    match v {
        JsonValue::Object(m) => m,
        other => panic!("expected object, got {other:?}"),
    }
}

fn obj_mut(v: &mut JsonValue) -> &mut BTreeMap<String, JsonValue> {
    match v {
        JsonValue::Object(m) => m,
        other => panic!("expected object, got {other:?}"),
    }
}

fn arr(v: &JsonValue) -> &[JsonValue] {
    match v {
        JsonValue::Array(a) => a,
        other => panic!("expected array, got {other:?}"),
    }
}

fn at<'a>(v: &'a JsonValue, path: &[&str]) -> &'a JsonValue {
    path.iter().fold(v, |cur, key| {
        obj(cur)
            .get(*key)
            .unwrap_or_else(|| panic!("missing {key} in {path:?}"))
    })
}

fn num(v: &JsonValue) -> f64 {
    match v {
        JsonValue::Number(n) => *n,
        other => panic!("expected number, got {other:?}"),
    }
}

fn st(v: &JsonValue) -> &str {
    match v {
        JsonValue::String(s) => s,
        other => panic!("expected string, got {other:?}"),
    }
}

fn s(v: &str) -> JsonValue {
    JsonValue::String(v.to_owned())
}

fn n(v: f64) -> JsonValue {
    JsonValue::Number(v)
}

fn o(pairs: &[(&str, JsonValue)]) -> JsonValue {
    JsonValue::Object(
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), v.clone()))
            .collect(),
    )
}

fn pairs(items: &[(f64, f64)]) -> JsonValue {
    JsonValue::Array(
        items
            .iter()
            .map(|&(a, b)| JsonValue::Array(vec![n(a), n(b)]))
            .collect(),
    )
}

/// Yaw in the scene3d contract: 0 faces -y, +pi/2 faces +x, pi faces +y.
fn facing_from_yaw(yaw: f64) -> &'static str {
    match ((yaw / FRAC_PI_2).round() as i64).rem_euclid(4) {
        0 => "-y",
        1 => "+x",
        2 => "+y",
        _ => "-x",
    }
}

/// The fine-dining exemplar assembly with `front_facing` from its scene3d poses.
fn fine_dining() -> JsonValue {
    let name = "fine_dining_950";
    let mut assembly = read_json(&format!(
        "assets/kitchens/exemplars/{name}/{name}.fsim.json"
    ));
    let scene = read_json(&format!(
        "assets/kitchens/exemplars/{name}/{name}.scene3d.v1.json"
    ));
    let yaw: BTreeMap<String, f64> = arr(at(&scene, &["fixtures"]))
        .iter()
        .map(|f| {
            (
                st(at(f, &["fixture_id"])).to_owned(),
                num(at(f, &["pose", "yaw_rad"])),
            )
        })
        .collect();
    let JsonValue::Array(fixtures) = obj_mut(&mut assembly)
        .get_mut("fixtures")
        .expect("fixtures")
    else {
        panic!("fixtures array");
    };
    for f in fixtures {
        let id = st(at(f, &["fixture_id"])).to_owned();
        obj_mut(f).insert("front_facing".to_owned(), s(facing_from_yaw(yaw[&id])));
    }
    assembly
}

/// A day of 900 s fractions: `base`, with each `(from_h, to_h, fraction)` span laid over it.
fn duty(base: f64, spans: &[(f64, f64, f64)]) -> JsonValue {
    JsonValue::Array(
        (0..96)
            .map(|i| {
                let h = f64::from(i) * 0.25;
                let f = spans
                    .iter()
                    .rev()
                    .find(|(a, b, _)| h >= *a && h < *b)
                    .map_or(base, |x| x.2);
                n(f)
            })
            .collect(),
    )
}

/// A 20 qt stainless stock pot with 20 lb of water.
fn stock_pot(emissivity: f64) -> JsonValue {
    o(&[
        ("water_kg", n(20.0 * LB_KG)),
        ("vessel_kg", n(6.4 * LB_KG)),
        ("vessel_cp_j_kg_k", n(0.22 * 4_186.8)),
        ("diameter_m", n(13.0 * INCH_M)),
        ("height_m", n(9.0 * INCH_M)),
        ("emissivity", n(emissivity)),
    ])
}

fn schedule() -> JsonValue {
    let models = o(&[
        (
            "range-saucier-1",
            o(&[
                ("kind", s("gas_hob")),
                ("units", n(6.0)),
                // 61,500 W of connected firing over six burners; a 500 Btu/h standing pilot each.
                ("input_hhv_w", n(61_500.0 / 6.0)),
                ("pilot_hhv_w", n(500.0 * BTU_H_W)),
                ("pot", stock_pot(0.07)),
            ]),
        ),
        (
            "induction-poisson-1",
            o(&[
                ("kind", s("induction_hob")),
                ("units", n(4.0)),
                ("input_w", n(3_500.0)),
                ("supply_v", n(208.0)),
                ("band_k", n(3.0)),
                ("pot", stock_pot(0.17)),
            ]),
        ),
    ]);
    // Dinner service 17:30-22:30, prep from 13:00.
    let weekday_typed = o(&[
        ("step_s", n(900.0)),
        (
            "fixtures",
            o(&[
                ("salamander-1", duty(0.0, &[(17.0, 22.5, 0.5)])),
                (
                    "charbroiler-rotisseur-1",
                    duty(0.0, &[(16.5, 17.0, 1.0), (17.0, 22.5, 0.6)]),
                ),
                (
                    "griddle-garnish-1",
                    duty(0.0, &[(16.5, 17.0, 1.0), (17.0, 22.5, 0.45)]),
                ),
                ("heatlamp-pass-left", duty(0.0, &[(17.5, 22.5, 1.0)])),
                ("heatlamp-pass-right", duty(0.0, &[(17.5, 22.5, 1.0)])),
                (
                    "combi-pastry-10pan",
                    duty(
                        0.0,
                        &[(13.0, 14.0, 0.8), (14.0, 17.0, 0.4), (17.0, 22.0, 0.3)],
                    ),
                ),
                ("sousvide-protein-1", duty(0.0, &[(12.0, 22.5, 0.35)])),
                ("sousvide-veg-2", duty(0.0, &[(12.0, 22.5, 0.35)])),
                ("reachin-retarder-1", duty(0.45, &[])),
                ("undercounter-garde-1", duty(0.45, &[])),
                ("slicer-garde-1", duty(0.0, &[(14.0, 16.0, 0.3)])),
                ("walkin-cooler-fd", duty(0.5, &[(17.0, 23.0, 0.6)])),
                (
                    "dishwasher-fd",
                    duty(0.0, &[(13.0, 16.0, 0.3), (17.5, 23.5, 0.55)]),
                ),
            ]),
        ),
    ]);
    let closed_typed = o(&[
        ("step_s", n(900.0)),
        (
            "fixtures",
            o(&[
                ("reachin-retarder-1", duty(0.35, &[])),
                ("undercounter-garde-1", duty(0.35, &[])),
                ("walkin-cooler-fd", duty(0.4, &[])),
            ]),
        ),
    ]);
    o(&[
        ("step_s", n(10.0)),
        ("room_k", n((75.0 - 32.0) / 1.8 + 273.15)),
        ("site_elevation_m", n(30.0)),
        ("models", models),
        (
            "day_types",
            o(&[
                (
                    "weekday",
                    o(&[
                        ("days_per_month", n(22.0)),
                        (
                            "appliances",
                            o(&[
                                (
                                    "range-saucier-1",
                                    o(&[
                                        ("on", pairs(&[(15.5 * HOUR, 22.5 * HOUR)])),
                                        // Full fire to the boil, then a simmer at a tenth.
                                        ("settings", pairs(&[(0.0, 1.0), (16.0 * HOUR, 0.1)])),
                                    ]),
                                ),
                                (
                                    "induction-poisson-1",
                                    o(&[
                                        ("on", pairs(&[(16.0 * HOUR, 22.5 * HOUR)])),
                                        // 185 F for poaching and holding sauces.
                                        (
                                            "setpoints",
                                            pairs(&[(0.0, (185.0 - 32.0) / 1.8 + 273.15)]),
                                        ),
                                    ]),
                                ),
                            ]),
                        ),
                        ("typed_duty", weekday_typed),
                    ]),
                ),
                (
                    "closed",
                    o(&[("days_per_month", n(8.0)), ("typed_duty", closed_typed)]),
                ),
            ]),
        ),
    ])
}

fn tariff() -> JsonValue {
    o(&[
        ("currency", s("USD")),
        ("fixed_per_month", n(45.0)),
        ("energy_per_kwh", n(0.11)),
        (
            "tou",
            JsonValue::Array(vec![o(&[
                ("name", s("on-peak")),
                ("from_h", n(16.0)),
                ("to_h", n(21.0)),
                ("per_kwh", n(0.24)),
                ("day_types", JsonValue::Array(vec![s("weekday")])),
            ])]),
        ),
        ("demand_per_kw_month", n(18.5)),
        ("gas_per_therm", n(1.35)),
    ])
}

fn operation() -> JsonValue {
    o(&[
        ("schedule", schedule()),
        ("tariff", tariff()),
        (
            "startup",
            o(&[
                ("day_type", s("weekday")),
                ("staff_arrive_s", n(13.0 * HOUR)),
                ("ready_by", o(&[("induction-poisson-1", n(17.0 * HOUR))])),
            ]),
        ),
        (
            "setback",
            o(&[
                ("min_gap_s", n(1_800.0)),
                (
                    "appliances",
                    o(&[
                        ("range-saucier-1", o(&[("setback_setting", n(0.05))])),
                        ("induction-poisson-1", o(&[("setback_k", n(330.0))])),
                    ]),
                ),
            ]),
        ),
    ])
}

fn request(operation: Option<JsonValue>) -> String {
    let mut fields = vec![
        ("schema", s(KITCHEN_RUN_REQUEST_SCHEMA)),
        ("assembly", fine_dining()),
    ];
    if let Some(op) = operation {
        fields.push(("operation", op));
    }
    write_canonical_json(&o(&fields)).expect("encode request")
}

fn row<'a>(rows: &'a JsonValue, key: &str, id: &str) -> &'a JsonValue {
    arr(rows)
        .iter()
        .find(|r| st(at(r, &[key])) == id)
        .unwrap_or_else(|| panic!("no row {key}={id}"))
}

#[test]
fn fine_dining_month_bill_startup_card_and_setback() {
    let text = request(Some(operation()));
    let report = screen_request(&text).unwrap_or_else(|e| panic!("bill refused: {e}"));
    let bill = at(&report, &["bill"]);
    for day in arr(at(bill, &["day_types"])) {
        println!(
            "bill day_type={} days={} electric_kwh={} gas_therm={} peak_15min_kw={} at={} \
             energy_cost={} gas_cost={}",
            st(at(day, &["day_type"])),
            num(at(day, &["days_per_month"])),
            num(at(day, &["electric_kwh"])),
            num(at(day, &["gas_therm"])),
            num(at(day, &["peak_15min_kw"])),
            st(at(day, &["peak_window_end"])),
            num(at(day, &["energy_cost"])),
            num(at(day, &["gas_cost"])),
        );
    }
    let month = at(bill, &["month"]);
    for line in arr(at(bill, &["lines"])) {
        println!(
            "bill line={:?} quantity={} {} rate={} amount={}",
            st(at(line, &["line"])),
            num(at(line, &["quantity"])),
            st(at(line, &["unit"])),
            num(at(line, &["rate"])),
            num(at(line, &["amount"])),
        );
    }
    println!(
        "bill month electric_kwh={} gas_therm={} peak_15min_kw={} total_cost={}",
        num(at(month, &["electric_kwh"])),
        num(at(month, &["gas_therm"])),
        num(at(month, &["peak_15min_kw"])),
        num(at(month, &["total_cost"])),
    );

    // The month is the day types weighted by their counts, and the lines add up to the total.
    let weekday = row(at(bill, &["day_types"]), "day_type", "weekday");
    let closed = row(at(bill, &["day_types"]), "day_type", "closed");
    let kwh = 22.0 * num(at(weekday, &["electric_kwh"])) + 8.0 * num(at(closed, &["electric_kwh"]));
    assert!(
        (num(at(month, &["electric_kwh"])) - kwh).abs() < 0.05,
        "{kwh}"
    );
    let lines: f64 = arr(at(bill, &["lines"]))
        .iter()
        .map(|l| num(at(l, &["amount"])))
        .sum();
    assert!(
        (num(at(month, &["total_cost"])) - lines).abs() < 0.01,
        "{lines}"
    );
    assert_eq!(st(at(month, &["peak_day_type"])), "weekday");
    assert!(num(at(weekday, &["peak_15min_kw"])) > num(at(closed, &["peak_15min_kw"])));
    let attributed: f64 = arr(at(month, &["peak_attribution"]))
        .iter()
        .map(|a| num(at(a, &["kw"])))
        .sum();
    assert!(
        (attributed - num(at(month, &["peak_15min_kw"]))).abs() < 0.02,
        "peak shares {attributed} sum to the peak"
    );

    // The pilots burn on closed days; the range is off, so they are its only gas.
    let range_closed = row(at(closed, &["appliances"]), "fixture_id", "range-saucier-1");
    let pilot_therm = 6.0 * 500.0 * 24.0 / 100_000.0;
    assert!(
        (num(at(range_closed, &["gas_therm"])) - pilot_therm).abs() < 0.001,
        "six standing pilots for a day"
    );
    // Each appliance row carries its model family's grades, typed duties their own label.
    let range = row(
        at(weekday, &["appliances"]),
        "fixture_id",
        "range-saucier-1",
    );
    assert_eq!(st(at(range, &["basis"])), basis("gas-ranges-and-woks"));
    let induction = row(
        at(weekday, &["appliances"]),
        "fixture_id",
        "induction-poisson-1",
    );
    assert_eq!(
        st(at(induction, &["basis"])),
        basis("electric-and-induction-ranges")
    );
    let combi = row(
        at(weekday, &["appliances"]),
        "fixture_id",
        "combi-pastry-10pan",
    );
    assert_eq!(st(at(combi, &["basis"])), "typed_duty");
    assert!(
        num(at(range, &["idle_hours"])) > 5.0,
        "the range simmers through service"
    );

    // The processor has neither a model nor a typed duty: named, flagged and left out.
    assert_eq!(
        arr(at(bill, &["fixtures_not_in_bill"])),
        &[s("processor-garde-1")]
    );
    assert!(arr(at(&report, &["flags"])).iter().any(|f| {
        st(at(f, &["code"])) == "FIXTURE_NOT_IN_BILL"
            && st(at(f, &["subject"])) == "processor-garde-1"
    }));
    let metric = |path: &str| {
        arr(at(&report, &["metrics"]))
            .iter()
            .find(|m| st(at(m, &["path"])) == path)
            .unwrap_or_else(|| panic!("no metric {path}"))
            .clone()
    };
    let total = metric("bill.month.total_cost");
    assert_eq!(st(at(&total, &["unit"])), "currency");
    assert_eq!(
        st(at(
            &metric("bill.day_types[weekday].appliances[range-saucier-1].gas_therm"),
            &["basis"]
        )),
        basis("gas-ranges-and-woks")
    );

    // The start-up card: the induction suite ready by 17:00 at a lower peak than switching it
    // on when staff arrive at 13:00, alongside the combi oven's prep load.
    let card = at(bill, &["startup_card"]);
    for r in arr(at(card, &["rows"])) {
        println!(
            "startup fixture={} switch_on={} ready={} ready_by={} preheat_s={}",
            st(at(r, &["fixture_id"])),
            st(at(r, &["switch_on"])),
            st(at(r, &["ready"])),
            st(at(r, &["ready_by"])),
            num(at(r, &["preheat_s"])),
        );
        assert!(num(at(r, &["ready_s"])) <= num(at(r, &["ready_by_s"])));
        assert!(num(at(r, &["switch_on_s"])) >= 13.0 * HOUR);
    }
    println!(
        "startup all_on_peak_kw={} card_peak_kw={} day_saved_kw={} month_peak_all_on={} \
         month_peak_card={} saved_per_month={} evaluations={}",
        num(at(card, &["all_on_at_arrival", "peak_15min_kw"])),
        num(at(card, &["card", "peak_15min_kw"])),
        num(at(card, &["day_peak_kw_saved"])),
        num(at(card, &["month_peak_kw_all_on"])),
        num(at(card, &["month_peak_kw_card"])),
        num(at(card, &["saved_per_month"])),
        num(at(card, &["evaluations"])),
    );
    assert!(
        num(at(card, &["day_peak_kw_saved"])) > 1.0,
        "the card cuts the day's peak"
    );
    assert!(num(at(card, &["saved_per_month"])) > 0.0);

    // The setback advisor: hobs never take a food load here, so no idle gap ends at one.
    let advisor = at(bill, &["setback_advisor"]);
    assert!(arr(at(advisor, &["alternatives"])).is_empty());
    for id in ["range-saucier-1", "induction-poisson-1"] {
        let idle = row(at(advisor, &["idle"]), "fixture_id", id);
        println!(
            "setback idle fixture={id} hours_per_year={} kwh_per_year={} therm_per_year={} \
             cost_per_year={}",
            num(at(idle, &["idle_hours_per_year"])),
            num(at(idle, &["idle_kwh_per_year"])),
            num(at(idle, &["idle_therm_per_year"])),
            num(at(idle, &["idle_cost_per_year"])),
        );
        assert!(num(at(idle, &["idle_hours_per_year"])) > 1_000.0);
        let reasons: Vec<&str> = arr(at(advisor, &["not_offered"]))
            .iter()
            .filter(|x| st(at(x, &["fixture_id"])) == id)
            .map(|x| st(at(x, &["reason"])))
            .collect();
        assert_eq!(reasons.len(), 2, "{id}: setback and off both explained");
        assert!(
            reasons.iter().all(|r| r.contains("food load")),
            "{reasons:?}"
        );
    }

    // Deterministic, and without a schedule the report is the same less the bill.
    let again = screen_request(&text).expect("again");
    assert_eq!(
        write_canonical_json(&again).expect("encode"),
        write_canonical_json(&report).expect("encode")
    );
    let plain = screen_request(&request(None)).expect("plain");
    let mut stripped = report.clone();
    let m = obj_mut(&mut stripped);
    m.remove("bill");
    if let Some(JsonValue::Array(metrics)) = m.get_mut("metrics") {
        metrics.retain(|x| !st(at(x, &["path"])).starts_with("bill."));
    }
    if let Some(JsonValue::Array(flags)) = m.get_mut("flags") {
        flags.retain(|x| st(at(x, &["code"])) != "FIXTURE_NOT_IN_BILL");
    }
    assert_eq!(
        write_canonical_json(&stripped).expect("encode"),
        write_canonical_json(&plain).expect("encode"),
        "the bill adds a section and nothing else"
    );
}

#[test]
fn bill_requests_are_refused_with_their_reason() {
    let refused = |op: JsonValue| screen_request(&request(Some(op))).unwrap_err();
    let err = refused(o(&[("tariff", tariff())]));
    assert!(err.contains("needs operation.schedule"), "{err}");

    // A gas-hob model cannot run the induction suite.
    let mut sched = schedule();
    obj_mut(at_mut(&mut sched, &["models", "induction-poisson-1"]))
        .insert("kind".to_owned(), s("gas_hob"));
    let err = refused(o(&[("schedule", sched)]));
    assert!(
        err.contains("cannot run fixture induction-poisson-1"),
        "{err}"
    );

    // A step that does not divide the demand window.
    let mut sched = schedule();
    obj_mut(&mut sched).insert("step_s".to_owned(), n(7.0));
    let err = refused(o(&[("schedule", sched)]));
    assert!(err.contains("divide the 900 s demand window"), "{err}");

    // A typed duty that does not cover the day.
    let mut sched = schedule();
    if let JsonValue::Array(f) = at_mut(
        &mut sched,
        &[
            "day_types",
            "closed",
            "typed_duty",
            "fixtures",
            "walkin-cooler-fd",
        ],
    ) {
        f.pop();
    }
    let err = refused(o(&[("schedule", sched)]));
    assert!(
        err.contains("95 fractions; 96 of 900 s cover the day"),
        "{err}"
    );

    // Overlapping time-of-use windows.
    let mut t = tariff();
    if let JsonValue::Array(tou) = obj_mut(&mut t).get_mut("tou").expect("tou") {
        tou.push(o(&[
            ("name", s("shoulder")),
            ("from_h", n(20.0)),
            ("to_h", n(23.0)),
            ("per_kwh", n(0.16)),
        ]));
    }
    let err = refused(o(&[("schedule", schedule()), ("tariff", t)]));
    assert!(err.contains("overlap"), "{err}");
}

fn at_mut<'a>(v: &'a mut JsonValue, path: &[&str]) -> &'a mut JsonValue {
    path.iter().fold(v, |cur, key| {
        obj_mut(cur)
            .get_mut(*key)
            .unwrap_or_else(|| panic!("missing {key}"))
    })
}
