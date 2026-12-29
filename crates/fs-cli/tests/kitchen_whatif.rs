//! `frankensim kitchen-whatif` (`frankensim-hzfis.3`): the five exemplar kitchens, with facings
//! from their scene3d poses, each put through the three operator questions the bead names:
//!
//! - move a Type I appliance out from under its hood: the option gains `TYPE1_APPLIANCE_UNHOODED`;
//! - hang strip curtains on the walk-in doors: door infiltration goes down;
//! - add a combi to the fullest circuit: the option gains `NEC_CONTINUOUS_LOAD_EXCEEDED`.
//!
//! Each case must show before, after and delta in `kitchen_whatif.json` and in `report.html`.
//! One line per exemplar logs the cases, the report sizes (under 200 KB) and the wall time. The
//! CLI tests write every file for three options on the mall exemplar and refuse a bad op by index.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use fs_blake3::hash_bytes;
use fs_cli::kitchen_run::{KITCHEN_RUN_REQUEST_SCHEMA, report_metrics, screen_request};
use fs_cli::kitchen_whatif::{
    KITCHEN_CHANGES_SCHEMA, KITCHEN_WHATIF_SCHEMA, OptionRun, facings_from_scene3d, html_escape,
    whatif, whatif_in,
};
use fs_scenario::kitchen::{JsonValue, parse_canonical_json, write_canonical_json};

const EXEMPLARS: [&str; 5] = [
    "mall_qsr_400",
    "freestanding_qsr_1450",
    "fast_casual_1100",
    "fine_dining_950",
    "commissary_catering_3200",
];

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

fn o(pairs: Vec<(&str, JsonValue)>) -> JsonValue {
    JsonValue::Object(pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
}

fn encode(v: &JsonValue) -> String {
    write_canonical_json(v).expect("encode")
}

fn exemplar(name: &str) -> JsonValue {
    let mut assembly = read_json(&format!(
        "assets/kitchens/exemplars/{name}/{name}.fsim.json"
    ));
    let scene = read_json(&format!(
        "assets/kitchens/exemplars/{name}/{name}.scene3d.v1.json"
    ));
    facings_from_scene3d(&mut assembly, &scene).expect("facings");
    assembly
}

/// Room-frame footprint of a fixture object at anchor `(x, y)`.
fn footprint(f: &JsonValue, x: f64, y: f64) -> [f64; 4] {
    let (w, d) = (num(at(f, &["width_mm"])), num(at(f, &["depth_mm"])));
    match st(at(f, &["front_facing"])) {
        "+x" => [x - d, y, x, y + w],
        "-x" => [x, y - w, x + d, y],
        "+y" => [x - w, y - d, x, y],
        _ => [x, y, x + w, y + d],
    }
}

/// A Type I appliance under a Type I hood and an anchor inside the room clear of every hood.
fn unhooding_move(assembly: &JsonValue, base: &JsonValue) -> Option<(String, f64, f64)> {
    let hood_rects: Vec<[f64; 4]> = arr(at(assembly, &["hoods"]))
        .iter()
        .map(|h| {
            [
                num(at(h, &["x_min_mm"])),
                num(at(h, &["y_min_mm"])),
                num(at(h, &["x_max_mm"])),
                num(at(h, &["y_max_mm"])),
            ]
        })
        .collect();
    let id = arr(at(base, &["hoods"]))
        .iter()
        .filter(|h| st(at(h, &["hood_type"])) == "TypeI")
        .flat_map(|h| arr(at(h, &["type1_appliances_under"])))
        .map(|v| st(v).to_owned())
        .next()?;
    let f = arr(at(assembly, &["fixtures"]))
        .iter()
        .find(|f| st(at(f, &["fixture_id"])) == id)?;
    let (room_w, room_d) = (
        num(at(assembly, &["shell", "width_mm"])),
        num(at(assembly, &["shell", "depth_mm"])),
    );
    for yi in 0..=((room_d / 100.0) as i64) {
        for xi in 0..=((room_w / 100.0) as i64) {
            let (x, y) = (xi as f64 * 100.0, yi as f64 * 100.0);
            let r = footprint(f, x, y);
            let inside = r[0] >= 0.0 && r[1] >= 0.0 && r[2] <= room_w && r[3] <= room_d;
            let clear = hood_rects
                .iter()
                .all(|h| r[2] <= h[0] || r[0] >= h[2] || r[3] <= h[1] || r[1] >= h[3]);
            if inside && clear {
                return Some((id, x, y));
            }
        }
    }
    None
}

fn walk_in_doors(assembly: &JsonValue, curtain: f64) -> Option<JsonValue> {
    let ids: Vec<String> = arr(at(assembly, &["walk_ins"]))
        .iter()
        .map(|w| st(at(w, &["walkin_id"])).to_owned())
        .collect();
    (!ids.is_empty()).then(|| {
        JsonValue::Object(
            ids.into_iter()
                .map(|id| {
                    (
                        id,
                        o(vec![
                            ("openings_per_hour", n(30.0)),
                            ("open_seconds", n(12.0)),
                            ("door_width_m", n(0.9)),
                            ("door_height_m", n(2.0)),
                            ("curtain_transmission", n(curtain)),
                            ("interior_rh", n(0.85)),
                        ]),
                    )
                })
                .collect(),
        )
    })
}

/// The mall's combi, renamed, on `circuit`, drawing enough to put it over its limit.
fn combi_on(circuit: &JsonValue, assembly: &JsonValue) -> JsonValue {
    let mall = exemplar("mall_qsr_400");
    let mut f = obj(arr(at(&mall, &["fixtures"]))
        .iter()
        .find(|f| st(at(f, &["fixture_id"])) == "combi-6pan-1")
        .expect("mall combi"))
    .clone();
    let over = num(at(circuit, &["continuous_limit_w"])) - num(at(circuit, &["connected_w"]));
    f.insert("fixture_id".to_owned(), s("whatif-combi-1"));
    f.insert(
        "circuit_id".to_owned(),
        at(circuit, &["circuit_id"]).clone(),
    );
    f.insert("rated_power_w".to_owned(), n((over + 2_000.0).round()));
    f.insert("gas_header_id".to_owned(), JsonValue::Null);
    f.insert(
        "x_mm".to_owned(),
        n((num(at(assembly, &["shell", "width_mm"])) / 2.0).round()),
    );
    f.insert(
        "y_mm".to_owned(),
        n((num(at(assembly, &["shell", "depth_mm"])) / 2.0).round()),
    );
    f.insert("front_facing".to_owned(), s("-y"));
    JsonValue::Object(f)
}

fn option<'a>(w: &'a [OptionRun], name: &str) -> &'a OptionRun {
    w.iter()
        .find(|o| o.name == name)
        .unwrap_or_else(|| panic!("no option {name}"))
}

fn option_json<'a>(json: &'a JsonValue, name: &str) -> &'a JsonValue {
    arr(at(json, &["options"]))
        .iter()
        .find(|o| st(at(o, &["name"])) == name)
        .unwrap_or_else(|| panic!("no option {name} in the JSON"))
}

fn has_flag(list: &JsonValue, code: &str, subject: &str) -> bool {
    arr(list)
        .iter()
        .any(|f| st(at(f, &["code"])) == code && st(at(f, &["subject"])) == subject)
}

/// The metric change at `path` in an option's JSON, with before, after and delta present.
fn change<'a>(option: &'a JsonValue, path: &str) -> &'a JsonValue {
    let c = arr(at(option, &["metric_changes"]))
        .iter()
        .find(|c| st(at(c, &["path"])) == path)
        .unwrap_or_else(|| panic!("no change at {path}"));
    for k in ["before", "after", "delta"] {
        assert!(
            matches!(at(c, &[k]), JsonValue::Number(_)),
            "{path}: {k} missing"
        );
    }
    c
}

#[test]
fn five_exemplars_answer_the_three_operator_questions() {
    for name in EXEMPLARS {
        let start = Instant::now();
        let assembly = exemplar(name);
        let mut request = vec![
            ("schema", s(KITCHEN_RUN_REQUEST_SCHEMA)),
            ("assembly", assembly.clone()),
        ];
        let doors = walk_in_doors(&assembly, 1.0);
        if let Some(d) = &doors {
            request.push(("operation", o(vec![("walk_in_doors", d.clone())])));
        }
        let request = encode(&o(request));
        let base = screen_request(&request).expect("base screens");

        let mut options = Vec::new();
        let unhood = unhooding_move(&assembly, &base);
        if let Some((id, x, y)) = &unhood {
            options.push(o(vec![
                ("name", s(&format!("Move {id} out from under the hood"))),
                (
                    "ops",
                    JsonValue::Array(vec![o(vec![
                        ("op", s("move_fixture")),
                        ("fixture_id", s(id)),
                        ("x_mm", n(*x)),
                        ("y_mm", n(*y)),
                    ])]),
                ),
            ]));
        }
        if let Some(curtained) = walk_in_doors(&assembly, 0.15) {
            options.push(o(vec![
                ("name", s("Strip curtains on the walk-in doors")),
                (
                    "ops",
                    JsonValue::Array(vec![o(vec![
                        ("op", s("set_operation")),
                        ("patch", o(vec![("walk_in_doors", curtained)])),
                    ])]),
                ),
            ]));
        }
        let fullest = arr(at(&base, &["circuits"]))
            .iter()
            .filter(|c| at(c, &["over_continuous_limit"]) == &JsonValue::Bool(false))
            .max_by(|a, b| num(at(a, &["utilization"])).total_cmp(&num(at(b, &["utilization"]))))
            .expect("a circuit with headroom")
            .clone();
        let circuit_id = st(at(&fullest, &["circuit_id"])).to_owned();
        options.push(o(vec![
            ("name", s(&format!("Add a combi on {circuit_id}"))),
            (
                "ops",
                JsonValue::Array(vec![o(vec![
                    ("op", s("add_fixture")),
                    ("fixture", combi_on(&fullest, &assembly)),
                ])]),
            ),
        ]));
        let changes = encode(&o(vec![
            ("schema", s(KITCHEN_CHANGES_SCHEMA)),
            ("options", JsonValue::Array(options)),
        ]));
        let w = whatif(&request, &changes).unwrap_or_else(|e| panic!("{name}: {e}"));
        let json = &w.json;
        assert_eq!(at(json, &["schema"]), &s(KITCHEN_WHATIF_SCHEMA));
        let json_bytes = encode(json).len();

        let mut cases = Vec::new();
        if let Some((id, _, _)) = &unhood {
            let label = format!("Move {id} out from under the hood");
            let oj = option_json(json, &label);
            assert!(
                has_flag(at(oj, &["flags_gained"]), "TYPE1_APPLIANCE_UNHOODED", id),
                "{name}: moving {id} must gain the unhooded flag"
            );
            assert!(
                !arr(at(oj, &["metric_changes"])).is_empty(),
                "{name}: the move changes the layout"
            );
            assert!(
                w.html
                    .contains(&html_escape(&format!("TYPE1_APPLIANCE_UNHOODED {id}")))
            );
            assert!(w.html.contains(&html_escape(&label)));
            cases.push(format!("unhooded={id}"));
        }
        if doors.is_some() {
            let label = "Strip curtains on the walk-in doors";
            let oj = option_json(json, label);
            for wi in arr(at(&assembly, &["walk_ins"])) {
                let wid = st(at(wi, &["walkin_id"]));
                let c = change(oj, &format!("walk_ins[{wid}].average_infiltration_w"));
                let (before, after) = (num(at(c, &["before"])), num(at(c, &["after"])));
                assert!(
                    after < before,
                    "{name}/{wid}: curtain {after} W not below open {before} W"
                );
                assert_eq!(st(at(c, &["direction"])), "better");
                assert!(
                    w.html
                        .contains(&html_escape(&format!("{wid} · average infiltration w")))
                );
                cases.push(format!("curtain[{wid}]={before:.1}->{after:.1}W"));
            }
            let r = option(&w.options, label);
            assert!(
                r.diff.flags_gained.is_empty(),
                "{name}: a curtain gains no flag"
            );
        }
        let label = format!("Add a combi on {circuit_id}");
        let oj = option_json(json, &label);
        assert!(
            has_flag(
                at(oj, &["flags_gained"]),
                "NEC_CONTINUOUS_LOAD_EXCEEDED",
                &circuit_id
            ),
            "{name}: the combi must overload {circuit_id}"
        );
        let c = change(oj, &format!("circuits[{circuit_id}].utilization"));
        assert!(num(at(c, &["after"])) > 1.0);
        assert!(w.html.contains(&html_escape(&format!(
            "NEC_CONTINUOUS_LOAD_EXCEEDED {circuit_id}"
        ))));
        assert!(
            w.html
                .contains(&html_escape(&format!("{circuit_id} · utilization")))
        );
        cases.push(format!(
            "nec[{circuit_id}]={:.3}->{:.3}",
            num(at(c, &["before"])),
            num(at(c, &["after"]))
        ));

        assert!(
            !w.html.contains("<script"),
            "{name}: report.html must not script"
        );
        assert!(
            !w.html.contains("http://") && !w.html.contains("https://"),
            "{name}: no network"
        );
        println!(
            "exemplar={name} options={} cases=[{}] json_bytes={json_bytes} html_bytes={} wall_ms={}",
            w.options.len(),
            cases.join(" "),
            w.html.len(),
            start.elapsed().as_millis()
        );
        assert!(
            w.html.len() < 200_000,
            "{name}: report.html is {} bytes",
            w.html.len()
        );
    }
}

fn mall_request_text() -> String {
    encode(&o(vec![
        ("schema", s(KITCHEN_RUN_REQUEST_SCHEMA)),
        ("assembly", exemplar("mall_qsr_400")),
    ]))
}

fn frankensim(args: &[&OsStr]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(args)
        .output()
        .expect("run frankensim")
}

#[test]
fn cli_writes_every_file_for_three_options_on_the_mall() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("kitchen_whatif_cli");
    fs::create_dir_all(&dir).expect("mkdir");
    let (req, changes, out) = (
        dir.join("request.json"),
        dir.join("changes.json"),
        dir.join("out"),
    );
    fs::write(&req, mall_request_text()).expect("write request");
    let ops = |v: Vec<JsonValue>| JsonValue::Array(v);
    let set = encode(&o(vec![
        ("schema", s(KITCHEN_CHANGES_SCHEMA)),
        (
            "objective",
            o(vec![("metric", s("circuits[ckt-hot-1ph-50a].utilization"))]),
        ),
        (
            "options",
            ops(vec![
                o(vec![
                    ("name", s("Move the fryer out from under the hood")),
                    (
                        "ops",
                        ops(vec![o(vec![
                            ("op", s("move_fixture")),
                            ("fixture_id", s("fryer-twin-1")),
                            ("x_mm", n(762.0)),
                            ("y_mm", n(6_000.0)),
                        ])]),
                    ),
                ]),
                o(vec![
                    ("name", s("A 1 kW microwave")),
                    (
                        "ops",
                        ops(vec![o(vec![
                            ("op", s("swap_fixture")),
                            ("fixture_id", s("microwave-1")),
                            ("fixture", o(vec![("rated_power_w", n(1_000.0))])),
                        ])]),
                    ),
                ]),
                o(vec![
                    ("name", s("Toaster on its own circuit")),
                    (
                        "ops",
                        ops(vec![o(vec![
                            ("op", s("set_circuit")),
                            ("circuit_id", s("ckt-toast-1ph-20a")),
                            (
                                "circuit",
                                o(vec![
                                    ("breaker_amps", n(20.0)),
                                    ("phases", n(1.0)),
                                    ("voltage_v", n(208.0)),
                                ]),
                            ),
                            ("fixtures", ops(vec![s("toaster-1")])),
                        ])]),
                    ),
                ]),
            ]),
        ),
    ]));
    fs::write(&changes, set).expect("write changes");
    let start = Instant::now();
    let run = frankensim(&[
        OsStr::new("--json"),
        OsStr::new("kitchen-whatif"),
        req.as_os_str(),
        changes.as_os_str(),
        out.as_os_str(),
    ]);
    assert!(
        run.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(stdout.contains("\"command\":\"kitchen-whatif\"") && stdout.contains("whatif_blake3"));
    let json =
        parse_canonical_json(&fs::read_to_string(out.join("kitchen_whatif.json")).expect("json"))
            .expect("parse");
    let html = fs::read_to_string(out.join("report.html")).expect("html");
    let digest = |file: &str| {
        hash_bytes(&fs::read(out.join(file)).unwrap_or_else(|e| panic!("{file}: {e}"))).to_string()
    };
    assert_eq!(
        st(at(&json, &["base", "request_blake3"])),
        digest("base.request.json")
    );
    let mut ranking = Vec::new();
    for (i, option) in arr(at(&json, &["options"])).iter().enumerate() {
        let file = st(at(option, &["request_file"]));
        assert_eq!(file, format!("option-{:02}.request.json", i + 1));
        assert_eq!(st(at(option, &["request_blake3"])), digest(file));
        let report = parse_canonical_json(
            &fs::read_to_string(out.join(st(at(option, &["report_file"])))).expect("report"),
        )
        .expect("report json");
        assert!(matches!(at(&report, &["metrics"]), JsonValue::Array(m) if !m.is_empty()));
        ranking.push(st(at(option, &["name"])).to_owned());
    }
    let ranked: Vec<&str> = arr(at(&json, &["ranking"])).iter().map(st).collect();
    // Utilization of the hot circuit: 0.445 with a 1 kW microwave, 0.385 once the toaster
    // leaves it, 0.709 unchanged when only the fryer moves.
    assert_eq!(
        ranked,
        [
            "Toaster on its own circuit",
            "A 1 kW microwave",
            "Move the fryer out from under the hood"
        ]
    );

    // Without `--json` the command says what each change is worth and which problem it brings.
    let words_dir = dir.join("words");
    let run = frankensim(&[
        OsStr::new("kitchen-whatif"),
        req.as_os_str(),
        changes.as_os_str(),
        words_dir.as_os_str(),
    ]);
    let said = String::from_utf8_lossy(&run.stdout);
    assert!(run.status.success(), "{said}");
    for option in arr(at(&json, &["options"])) {
        let starts = format!(
            "  {}. {}: {:.3}, ",
            num(at(option, &["rank"])),
            st(at(option, &["name"])),
            num(at(option, &["objective", "after"]))
        );
        assert!(
            said.lines().any(|line| line.starts_with(&starts)),
            "no line {starts:?} in\n{said}"
        );
        for flag in arr(at(option, &["flags_gained"])) {
            let told = format!("{} {}", st(at(flag, &["code"])), st(at(flag, &["subject"])));
            assert!(
                said.lines()
                    .any(|line| line.starts_with("     adds ") && line.contains(&told)),
                "no word of {told:?} in\n{said}"
            );
        }
    }
    assert!(
        said.contains("Toaster on its own circuit: 0.385, ") && said.contains(" less, better\n"),
        "{said}"
    );
    assert_eq!(
        fs::read(words_dir.join("kitchen_whatif.json")).expect("json"),
        fs::read(out.join("kitchen_whatif.json")).expect("json")
    );
    println!(
        "case=cli-mall-three-options files=ok json_bytes={} html_bytes={} ranking={ranked:?} wall_ms={}",
        encode(&json).len(),
        html.len(),
        start.elapsed().as_millis()
    );
}

#[test]
fn cli_refuses_an_unknown_fixture_by_op_index() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("kitchen_whatif_cli_refusal");
    fs::create_dir_all(&dir).expect("mkdir");
    let (req, changes) = (dir.join("request.json"), dir.join("changes.json"));
    fs::write(&req, mall_request_text()).expect("write request");
    fs::write(
        &changes,
        format!(
            r#"{{"schema":"{KITCHEN_CHANGES_SCHEMA}","options":[{{"name":"ghost","ops":[{{"op":"move_fixture","fixture_id":"no-such-fryer","x_mm":0,"y_mm":0}}]}}]}}"#
        ),
    )
    .expect("write changes");
    let run = frankensim(&[
        OsStr::new("--json"),
        OsStr::new("kitchen-whatif"),
        req.as_os_str(),
        changes.as_os_str(),
        dir.join("out").as_os_str(),
    ]);
    let stderr = String::from_utf8_lossy(&run.stderr);
    println!(
        "case=cli-refusal exit={:?} stderr={}",
        run.status.code(),
        stderr.trim()
    );
    assert_eq!(run.status.code(), Some(4));
    assert!(
        stderr.contains("option \\\"ghost\\\" op 0 (move_fixture)")
            && stderr.contains("unknown fixture id"),
        "{stderr}"
    );
}

/// `opens` used to add 28 idle days to the 30 open ones, so that opening two fewer days saved nothing.
#[test]
fn a_misspelt_day_type_does_not_make_a_month_of_58_days() {
    let dir = root().join("crates/fs-cli/tests/kitchen_wasm_parity");
    let changes = |day: &str| {
        format!(
            r#"{{"schema":"{KITCHEN_CHANGES_SCHEMA}","options":[{{"name":"Open two fewer days a month","ops":[{{"op":"set_operation","patch":{{"schedule":{{"day_types":{{"{day}":{{"days_per_month":28.0}}}}}}}}}}]}}]}}"#
        )
    };
    let request = fs::read_to_string(dir.join("mall_qsr_400.request.json")).expect("read request");
    let refused = whatif_in(&request, &changes("opens"), &dir)
        .err()
        .expect("58 days a month");
    assert!(
        refused.contains("Open two fewer days a month")
            && refused.contains("add up to 58 days a month (open 30, opens 28)"),
        "{refused}"
    );
    let right = whatif_in(&request, &changes("open"), &dir).expect("28 days");
    let cost = |report| num(at(report, &["bill", "month", "total_cost"]));
    assert!(cost(&right.options[0].report) < cost(&right.base_report));
}

/// A weighted dollar objective (`frankensim-hzfis.3.2`) on the fast-casual exemplar's month at its
/// time-of-use tariff: each option is scored by twelve months of its own energy and demand
/// charges, and the ranking runs from the cheapest year.
#[test]
fn a_weighted_dollar_objective_ranks_the_fast_casual_options_by_their_year() {
    let dir = root().join("crates/fs-cli/tests/kitchen_wasm_parity");
    let request =
        fs::read_to_string(dir.join("fast_casual_1100.request.json")).expect("read request");
    let changes = format!(
        r#"{{"schema":"{KITCHEN_CHANGES_SCHEMA}",
        "objective":{{"dollars":[{{"metric":"bill.month.energy_cost","weight":12}},
                                 {{"metric":"bill.month.demand_cost","weight":12}}]}},
        "options":[
          {{"name":"Demand charge rises to 25 USD per kW","ops":[{{"op":"set_operation","patch":{{"tariff":{{"demand_per_kw_month":25.0}}}}}}]}},
          {{"name":"Open two fewer days a month","ops":[{{"op":"set_operation","patch":{{"schedule":{{"day_types":{{"open":{{"days_per_month":28.0}}}}}}}}}}]}},
          {{"name":"Off-peak energy at 9 cents","ops":[{{"op":"set_operation","patch":{{"tariff":{{"energy_per_kwh":0.09}}}}}}]}}]}}"#
    );
    let start = Instant::now();
    let w = whatif_in(&request, &changes, &dir).expect("whatif");
    let year = |report: &JsonValue| {
        let metrics = report_metrics(report);
        let cost = |path: &str| {
            metrics
                .iter()
                .find(|m| m.path == path)
                .unwrap_or_else(|| panic!("no metric {path}"))
                .value
        };
        12.0 * (cost("bill.month.energy_cost") + cost("bill.month.demand_cost"))
    };
    let base = year(&w.base_report);
    let mut scored = Vec::new();
    for o in &w.options {
        let (before, after) = o.objective.expect("scored");
        let (before, after) = (before.expect("base value"), after.expect("option value"));
        println!(
            "case=dollar-objective option={:?} rank={} year_before={before:.2} year_after={after:.2}",
            o.name, o.rank
        );
        assert!(
            (before - base).abs() < 1e-6 * base.abs().max(1.0),
            "{before} {base}"
        );
        let own = year(&o.report);
        assert!(
            (after - own).abs() < 1e-6 * own.abs().max(1.0),
            "{after} {own}"
        );
        scored.push((o.rank, after));
    }
    scored.sort_by_key(|&(rank, _)| rank);
    assert!(
        scored.windows(2).all(|p| p[0].1 <= p[1].1),
        "ranked from the cheapest year: {scored:?}"
    );
    // A dearer demand charge on the same peak costs more; the other two cost less.
    let last = &w.options[w.ranking()[2]];
    assert_eq!(last.name, "Demand charge rises to 25 USD per kW");
    assert!(
        scored[2].1 > base && scored[0].1 < base && scored[1].1 < base,
        "{scored:?} {base}"
    );
    let objective = at(&w.json, &["objective"]);
    assert_eq!(st(at(objective, &["metric"])), "dollars");
    assert_eq!(st(at(objective, &["better"])), "lower");
    assert_eq!(arr(at(objective, &["terms"])).len(), 2);
    assert!(w.html.contains(
        "Ranked by a weighted dollar sum, 12 &times; <code>bill.month.energy_cost</code> + 12 \
         &times; <code>bill.month.demand_cost</code>; lower is better"
    ));
    println!(
        "case=dollar-objective base_year={base:.2} wall_ms={}",
        start.elapsed().as_millis()
    );
}
