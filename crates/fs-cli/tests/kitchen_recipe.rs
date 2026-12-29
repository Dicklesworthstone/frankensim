//! `frankensim kitchen-run` following food from prep to plate
//! (`frankensim-rc-1109-root-3gc12.29.42`): the fries and the loaf of `kitchen_recipe/`, held
//! against their own books, against the same recipe written another way, and against recipes no
//! model here can run.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use fs_cli::kitchen_appliance::{OvenFoodFaceSplit, oven_food_face_coefficients, with_cx};
use fs_cli::kitchen_food::{
    Boundary, ClosureFamily, FoodBody, FoodCard, FoodGeometry, FoodSpec, Surface, find_food_card,
    spheroid_surface_m2,
};
use fs_cli::kitchen_run::screen_request;
use fs_scenario::kitchen::{JsonValue, parse_canonical_json, write_canonical_json};

/// Books close to a tenth of a percent.
const CLOSES: f64 = 1.0e-3;

fn example(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/kitchen_recipe/{name}.json"))
}

fn json(text: &str) -> JsonValue {
    parse_canonical_json(text).expect("a JSON value")
}

/// The example `name`, with the JSON `value` put at each `path` of the request.
fn request(name: &str, changes: &[(&str, &str)]) -> JsonValue {
    let mut root = json(&fs::read_to_string(example(name)).expect("the example"));
    for (path, value) in changes {
        let (parents, last) = path.rsplit_once('/').expect("a path of two or more keys");
        let mut at = &mut root;
        for key in parents.split('/') {
            at = child(at, key);
        }
        match at {
            JsonValue::Object(m) => {
                m.insert(last.to_owned(), json(value));
            }
            JsonValue::Array(a) => a.insert(last.parse().expect("an index"), json(value)),
            other => panic!("{path} is in {other:?}"),
        }
    }
    root
}

fn run(name: &str, changes: &[(&str, &str)]) -> Result<JsonValue, String> {
    screen_request(&write_canonical_json(&request(name, changes)).expect("finite numbers"))
}

fn child<'a>(v: &'a mut JsonValue, key: &str) -> &'a mut JsonValue {
    match v {
        JsonValue::Object(m) => m.get_mut(key).unwrap_or_else(|| panic!("no {key}")),
        JsonValue::Array(a) => &mut a[key.parse::<usize>().expect("an index")],
        other => panic!("{key} below {other:?}"),
    }
}

fn get<'a>(v: &'a JsonValue, path: &str) -> &'a JsonValue {
    path.split('/').fold(v, |v, key| match v {
        JsonValue::Object(m) => m.get(key).unwrap_or_else(|| panic!("no {key} of {path}")),
        JsonValue::Array(a) => &a[key.parse::<usize>().expect("an index")],
        other => panic!("{key} of {path} below {other:?}"),
    })
}

fn items(v: &JsonValue) -> &[JsonValue] {
    match v {
        JsonValue::Array(a) => a,
        other => panic!("not an array: {other:?}"),
    }
}

fn num(v: &JsonValue, path: &str) -> f64 {
    match get(v, path) {
        JsonValue::Number(n) => *n,
        other => panic!("{path} is {other:?}"),
    }
}

fn string<'a>(v: &'a JsonValue, path: &str) -> &'a str {
    match get(v, path) {
        JsonValue::String(s) => s,
        other => panic!("{path} is {other:?}"),
    }
}

/// The one batch the example follows.
fn batch(report: &JsonValue) -> &JsonValue {
    get(report, "recipe/batches/0")
}

/// The step whose name holds `what`.
fn step<'a>(report: &'a JsonValue, what: &str) -> &'a JsonValue {
    items(get(batch(report), "steps"))
        .iter()
        .find(|s| string(s, "step").contains(what))
        .unwrap_or_else(|| panic!("no step {what}"))
}

#[test]
fn both_recipes_go_from_prep_to_plate_through_the_program() {
    for (name, first, last) in [
        ("fries", "cut into 90 pieces", "prep-table"),
        ("loaf", "in hold-cabinet-1", "prep-table"),
    ] {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("kitchen-recipe-{name}-{}", std::process::id()));
        let out = Command::new(env!("CARGO_BIN_EXE_frankensim"))
            .arg("kitchen-run")
            .arg(example(name))
            .arg(&dir)
            .output()
            .expect("run frankensim");
        assert!(
            out.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let report = json(&fs::read_to_string(dir.join("kitchen_run.json")).expect("the report"));
        let b = batch(&report);
        let steps = items(get(b, "steps"));
        assert!(string(&steps[0], "step").contains(first), "{name}");
        assert!(
            string(&steps[steps.len() - 1], "step").contains(last),
            "{name}"
        );
        let said = String::from_utf8(out.stdout).expect("UTF-8");
        let line = format!("\n  batch `{}` is served after ", string(b, "batch_id"));
        assert!(said.contains(&line), "{name}: {said}");
        // What the operator asked for: when, how warm and how much.
        for key in ["took_s", "core_k", "mean_k", "weight_kg", "yield_fraction"] {
            assert!(num(b, &format!("served/{key}")) > 0.0, "{name}: {key}");
        }
        assert!(string(b, "basis").starts_with("ungraded"), "{name}");
    }
}

#[test]
fn mass_and_energy_close_over_every_step_and_over_the_chain() {
    for name in ["fries", "loaf"] {
        let report = run(name, &[]).expect("the example runs");
        let b = batch(&report);
        let steps = items(get(b, "steps"));
        let (mut heat, mut vapour, mut oil) = (0.0, 0.0, 0.0);
        for (i, s) in steps.iter().enumerate() {
            let what = string(s, "step");
            let (m0, m1) = (num(s, "before/mass_kg"), num(s, "after/mass_kg"));
            let (h0, h1) = (num(s, "before/enthalpy_kj"), num(s, "after/enthalpy_kj"));
            println!(
                "case=recipe-{name} step=\"{what}\" s={}..{} kg={m0}->{m1} kj={h0}->{h1} \
                 core_k={}->{} residuals={:e},{:e}",
                num(s, "from_s"),
                num(s, "to_s"),
                num(s, "before/core_k"),
                num(s, "after/core_k"),
                num(s, "mass_residual_rel"),
                num(s, "energy_residual_rel"),
            );
            // Recomputed here from the two states and what crossed the surface.
            let crossed = num(s, "oil_in_kg") - num(s, "vapour_out_kg");
            assert!((m1 - m0 - crossed).abs() < CLOSES * m0, "{name}, {what}");
            assert!(num(s, "mass_residual_rel").abs() < CLOSES, "{name}, {what}");
            assert!(
                num(s, "energy_residual_rel").abs() < CLOSES,
                "{name}, {what}"
            );
            // Each step starts from the food the step before it left.
            if i > 0 {
                assert_eq!(
                    get(&steps[i - 1], "after"),
                    get(s, "before"),
                    "{name}, {what}"
                );
                assert_eq!(
                    get(&steps[i - 1], "to_s"),
                    get(s, "from_s"),
                    "{name}, {what}"
                );
            }
            heat += num(s, "heat_in_kj");
            vapour += num(s, "vapour_out_kg");
            oil += num(s, "oil_in_kg");
        }
        let chain = get(b, "chain");
        assert!(
            (heat - num(chain, "heat_in_kj")).abs() < 0.01,
            "{name}: {heat}"
        );
        assert!(
            (vapour - num(chain, "vapour_out_kg")).abs() < 1.0e-5,
            "{name}"
        );
        assert!((oil - num(chain, "oil_in_kg")).abs() < 1.0e-5, "{name}");
        assert!(num(chain, "mass_residual_rel").abs() < CLOSES, "{name}");
        assert!(num(chain, "energy_residual_rel").abs() < CLOSES, "{name}");
        for a in items(get(&report, "recipe/appliances")) {
            assert!(
                num(a, "energy_residual_rel").abs() < CLOSES,
                "{name}: {a:?}"
            );
        }
    }
}

#[test]
fn a_wait_split_in_two_changes_nothing() {
    const AT_THE_TABLE: &str = r#"{"gesture_id":"table","trigger":{"kind":"AtTime","time_s":1200},"action":{"op":"LoadVessel","vessel_id":"basket-1","fixture_id":"prep-table-48-1","batch_id":"potatoes"}}"#;
    const MOVED: &str = r#"{"gesture_id":"move","trigger":{"kind":"AtTime","time_s":1220},"action":{"op":"TransferStation","vessel_id":"basket-1","from_fixture_id":"prep-table-48-1","to_fixture_id":"prep-table-48-1","transfer_duration_s":6}}"#;
    let whole = run("fries", &[("assembly/gestures/2", AT_THE_TABLE)]).expect("one wait");
    let split = run(
        "fries",
        &[
            ("assembly/gestures/2", AT_THE_TABLE),
            ("assembly/gestures/3", MOVED),
        ],
    )
    .expect("the wait in two");
    let count = |r: &JsonValue| items(get(batch(r), "steps")).len();
    assert_eq!(count(&split), count(&whole) + 2);
    assert_eq!(get(batch(&whole), "served"), get(batch(&split), "served"));
    assert_eq!(
        get(&whole, "recipe/appliances"),
        get(&split, "recipe/appliances")
    );
}

#[test]
fn smaller_cuts_are_done_sooner() {
    // Each basket leaves the oil when its coldest point reaches 95 C.
    const DONE: &str = r#"{"kind":"TemperatureThreshold","target_id":"potatoes","threshold_k":368.15,"rising":true,"timeout_s":1800}"#;
    let mut before = 0.0;
    for (mm, pieces) in [("6.35", "200"), ("9.525", "90"), ("12.7", "50")] {
        let report = run(
            "fries",
            &[
                ("assembly/gestures/1/action/piece_thickness_mm", mm),
                ("assembly/gestures/1/action/piece_count", pieces),
                ("assembly/gestures/3/trigger", DONE),
            ],
        )
        .expect("the cut fries");
        let s = step(&report, "in fryer");
        let took = num(s, "to_s") - num(s, "from_s");
        println!("case=recipe-cut mm={mm} pieces={pieces} fry_and_drain_s={took}");
        assert!(took > 1.2 * before, "{mm} mm: {took} s after {before} s");
        before = took;
    }
}

#[test]
fn dough_rises_in_the_warm_cabinet_and_a_baked_one_names_what_is_wrong_with_it() {
    let report = run("loaf", &[]).expect("the loaf");
    let proof = step(&report, "in hold-cabinet-1");
    let risen = num(proof, "after/volume_ratio") / num(proof, "before/volume_ratio");
    let baked = num(step(&report, "in combi"), "after/volume_ratio");
    println!("case=recipe-loaf risen={risen} baked={baked}");
    // Yeast at its measured rate about doubles a dough in an hour; the oven adds to that.
    assert!((1.5..2.5).contains(&risen), "{risen}");
    assert!(baked > num(proof, "after/volume_ratio"));
    // A measured loaf bakes sooner and keeps more water, and the report says so where it is read.
    assert!(string(batch(&report), "known_gap").contains("frankensim-vnvos"));
    let flagged = |r: &JsonValue| {
        items(get(r, "flags"))
            .iter()
            .any(|f| string(f, "code") == "RECIPE_BREAD_BAKES_LATE_AND_DRIES_OUT")
    };
    assert!(flagged(&report));
    let fries = run("fries", &[]).expect("the fries");
    assert_eq!(get(batch(&fries), "known_gap"), &JsonValue::Null);
    assert!(!flagged(&fries));
}

/// The 810 g loaf of Papasidero, Manenti and Pierucci (Journal of Food Engineering 147, 2015,
/// 79-88, doi 10.1016/j.jfoodeng.2014.09.031), from what they report putting in: its mass, its
/// shape as it went in (a flattened ellipsoid 217 mm across and 50 mm high), the fan's 2 m/s,
/// and their fit to the oven's thermocouple, which the open door had cooled to 100 C and which
/// went back to 200 C with a time constant of 320 s. The dough is let rise until it is as large as
/// theirs was. Not reported, and taken here: an enamelled liner of emissivity 0.9 with 1.2 m^2 to
/// see, air that keeps the room's vapour (71 % at 25 C), and all of the face open.
///
/// Measured, and only compared: the core at 97 to 99 C after about 25 min, 8.9 % of the mass gone
/// and 51 % more volume after about 40. Computed: 95 C inside after 29.2 min (27.9 in half the
/// step, 31.0 on twice the cells), 13.2 % of the mass gone (13.9, 12.0) and 59 % more volume (68,
/// 46). So the volume agrees, the middle is about a fifth late and the loaf loses four points too
/// much, which is what `known_gap` prints. The limits below keep that from getting worse, and ask
/// for the text to be changed when it gets better.
#[test]
fn a_measured_loaf_bakes_a_fifth_late_and_loses_four_points_too_much() {
    const P: f64 = 101_325.0;
    let start = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let (_, text) = find_food_card(&start, "bread-dough-lean-70pct").expect("the dough card");
    let card = FoodCard::parse("bread-dough-lean-70pct", &text).expect("the dough card");
    let (across, high) = (0.217_f64, 0.050_f64);
    let aspect = high / across;
    let risen_m3 = std::f64::consts::PI / 6.0 * across * across * high;
    let spec = |radius_m| FoodSpec {
        card: card.clone(),
        family: ClosureFamily::Dough,
        geometry: FoodGeometry::Spheroid { radius_m, aspect },
        n_cells: 24,
    };
    let volume = |b: &FoodBody| b.state().cells.iter().map(|c| c.volume_m3).sum::<f64>();
    let ball_m = |v: f64| (0.75 * v / std::f64::consts::PI).cbrt();
    // The card's unrisen density, from a body of any size.
    let probe = FoodBody::new(&spec(0.05), 298.15, 1.0).expect("dough");
    let rho = probe
        .state()
        .cells
        .iter()
        .map(|c| c.total_mass_kg())
        .sum::<f64>()
        / volume(&probe);
    let mut loaf = FoodBody::new(&spec(ball_m(0.81 / rho)), 298.15, 0.81).expect("the loaf");
    let split = OvenFoodFaceSplit {
        air_speed_m_s: 2.0,
        food_emissivity: 0.96,
        liner_emissivity: 0.9,
        view_factor_scale: 1.0,
        liner_max_k: f64::INFINITY,
    };
    let e_sat = |t_k: f64| fs_porous::solver1d::saturation_vapor_pressure_water_pa(t_k);
    let room_pa = 0.71 * e_sat(298.15);
    let (mut core_95_s, mut trace) = (f64::NAN, Vec::new());
    with_cx(42, |cx| {
        while volume(&loaf) < risen_m3 {
            let warm = Surface::Air {
                t_k: 298.15,
                rh: 1.0,
                h_w_m2_k: 5.0,
            };
            loaf.step(10.0, Boundary::all(warm, P), cx).expect("rising");
        }
        let (mass_kg, volume_m3) = (loaf.mass_kg(), volume(&loaf));
        let dt = 1.0;
        for k in 1..=2400_u32 {
            let t = f64::from(k) * dt;
            let oven_k = 373.15 + 100.0 * (1.0 - (-t / 320.0).exp());
            let now = FoodGeometry::Spheroid {
                radius_m: ball_m(volume(&loaf)),
                aspect,
            };
            let area = spheroid_surface_m2(ball_m(volume(&loaf)), aspect);
            let h = oven_food_face_coefficients(split, now, oven_k, loaf.surface_k(), area, 1.2, P)
                .expect("the film");
            let air = Surface::AirWithRadiation {
                t_k: oven_k,
                rh: (room_pa / e_sat(oven_k)).min(1.0),
                h_conv_w_m2_k: h.h_conv_w_m2_k,
                h_rad_w_m2_k: h.h_rad_w_m2_k,
            };
            loaf.step(dt, Boundary::all(air, P), cx).expect("baking");
            if core_95_s.is_nan() && loaf.core_k() >= 368.15 {
                core_95_s = t;
            }
            if k % 300 == 0 {
                trace.push((
                    k / 60,
                    loaf.core_k() - 273.15,
                    100.0 * (1.0 - loaf.mass_kg() / mass_kg),
                    volume(&loaf) / volume_m3,
                    h.h_total_w_m2_k,
                ));
            }
        }
    });
    for (min, core_c, lost, grown, h) in &trace {
        println!(
            "case=measured-loaf min={min} core_c={core_c:.1} lost_pct={lost:.2} volume={grown:.3} h={h:.1}"
        );
    }
    println!("case=measured-loaf core_95_min={:.1}", core_95_s / 60.0);
    let (_, _, lost, grown, _) = trace.last().expect("a trace");
    let late = core_95_s / 1_500.0 - 1.0;
    assert!(late.abs() < 0.25, "{core_95_s} s to 95 C");
    assert!(*lost < 14.0, "{lost} % lost");
    assert!((grown / 1.51 - 1.0).abs() < 0.12, "{grown} of its volume");
    assert!(
        late > 0.1 && *lost > 8.9 + 1.5,
        "{core_95_s} s and {lost} % lost: closer than known_gap says, so change its text"
    );
}

#[test]
fn a_loaf_lies_flat_and_a_ball_of_dough_leaves_a_hot_oven() {
    const BATCH: &str = "operation/recipe/batches/dough";
    let shape = format!("{BATCH}/shape");
    let pieces = format!("{BATCH}/pieces");
    let baked = |name: &str, count: &str, mm: &str| {
        run(
            "loaf",
            &[
                (shape.as_str(), name),
                (pieces.as_str(), count),
                ("assembly/batches/0/thickness_mm", mm),
            ],
        )
    };
    let flat = baked("\"loaf\"", "2", "55").expect("two loaves");
    // Two balls of 1.4 kg of dough are about 107 mm across at the card's density.
    let balls = (100..116)
        .find_map(|mm| baked("\"sphere\"", "2", &mm.to_string()).ok())
        .expect("two balls, taken from the oven to the table");
    let core = |r: &JsonValue| num(step(r, "in combi"), "after/core_k");
    println!(
        "case=recipe-loaf-shape flat_core_k={} ball_core_k={}",
        core(&flat),
        core(&balls)
    );
    assert!(
        core(&flat) > core(&balls),
        "a flat loaf bakes through before a ball does"
    );
    let why = baked("\"loaf\"", "1", "20").expect_err("a pancake");
    assert!(why.contains("across"), "{why}");
}

#[test]
fn a_step_no_model_runs_is_refused_by_name() {
    const FLIP: &str = r#"{"gesture_id":"flip","trigger":{"kind":"TimerElapsed","after_gesture_id":"fry","delay_s":30},"action":{"op":"Flip","batch_id":"potatoes","fixture_id":"fryer-twin-1","vessel_id":"basket-1","face_index":1}}"#;
    const NEVER: &str = r#"{"kind":"TemperatureThreshold","target_id":"potatoes","threshold_k":500,"rising":true,"timeout_s":120}"#;
    let cases: [(&str, &str, &str, &[&str]); 8] = [
        (
            "fries",
            "assembly/gestures/3",
            FLIP,
            &["gesture flip", "no side to turn"],
        ),
        (
            "fries",
            "assembly/gestures/3/action/transfer_duration_s",
            "10",
            &["gesture lift", "at least the 20 s"],
        ),
        (
            "fries",
            "assembly/gestures/3/trigger",
            NEVER,
            &["gesture lift", "not reached within its 120 s"],
        ),
        (
            "fries",
            "assembly/gestures/1/action/piece_count",
            "2000",
            &["gesture cut", "2000 pieces"],
        ),
        (
            "fries",
            "operation/recipe/models",
            "{}",
            &["fryer-twin-1", "has no model of it"],
        ),
        (
            "fries",
            "operation/recipe/step_s",
            "5",
            &["at most 2 with a fryer"],
        ),
        (
            "fries",
            "operation/recipe/models/fryer-twin-1/units",
            "2",
            &["units must be 1"],
        ),
        (
            "loaf",
            "assembly/gestures/1/action/rh_fraction",
            "0.3",
            &["gesture heat-oven", "vented dry heat"],
        ),
    ];
    for (name, path, value, says) in cases {
        let why = run(name, &[(path, value)]).expect_err(path);
        println!("case=recipe-refused path={path} why={why}");
        for part in says.iter().chain(&["operation.recipe"]) {
            assert!(why.contains(part), "{path}: no \"{part}\" in: {why}");
        }
    }
}
