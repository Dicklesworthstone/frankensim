//! End to end: `kitchen-opt cook-yield` on the porous food model for the committed fixtures
//! (`tests/kitchen_cook_yield/`): top sirloin roasts and chicken breasts in the twelve-pan
//! combination oven of the committed ASTM F2861 record. Prints one line per program: case,
//! input digest, yield, dollars per batch, lethality margin, flags and wall time. Also checks
//! that the lumped path says it is a fast screen.

use std::ffi::OsStr;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use fs_blake3::hash_bytes;
use fs_cli::kitchen_cook_yield::{
    COOK_YIELD_FILE, COOK_YIELD_REQUEST_SCHEMA, COOK_YIELD_SCHEMA,
};
use fs_scenario::kitchen::{JsonValue, parse_canonical_json};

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

fn opt(v: &JsonValue) -> Option<f64> {
    match v {
        JsonValue::Number(x) => Some(*x),
        JsonValue::Null => None,
        other => panic!("not a number or null: {other:?}"),
    }
}

fn show(v: &JsonValue) -> String {
    opt(v).map_or_else(|| "none".to_owned(), |x| format!("{x:.2}"))
}

fn st(v: &JsonValue) -> &str {
    match v {
        JsonValue::String(s) => s,
        other => panic!("not a string: {other:?}"),
    }
}

/// Runs a request file and returns the parsed report plus stdout, checking conservation defects
/// and logging every program's temperatures, browning, yield/loss, cost, and rejection reasons.
fn run_request_file(name: &str, req: &std::path::Path) -> (JsonValue, String) {
    let input = fs::read_to_string(req).expect("request");
    let input_b3 = hash_bytes(input.as_bytes()).to_string()[..12].to_owned();
    let out = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("kitchen_cook_yield_{name}"));
    let started = Instant::now();
    let run = frankensim(&[
        OsStr::new("kitchen-opt"),
        OsStr::new("cook-yield"),
        req.as_os_str(),
        out.as_os_str(),
    ]);
    let wall_ms = started.elapsed().as_millis();
    let stdout = String::from_utf8_lossy(&run.stdout).into_owned();
    assert_eq!(
        run.status.code(),
        Some(0),
        "{stdout}{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(stdout.contains("model=porous"), "{stdout}");
    let report =
        parse_canonical_json(&fs::read_to_string(out.join(COOK_YIELD_FILE)).expect("report"))
            .expect("json");
    assert_eq!(st(at(&report, &["schema"])), COOK_YIELD_SCHEMA);
    assert_eq!(st(at(&report, &["basis"])), "ungraded");
    for key in [
        "max_food_enthalpy_defect",
        "max_food_mass_defect",
        "max_oven_defect",
    ] {
        let d = num(at(&report, &[key]));
        println!("case={name}/{key} value={d:e}");
        assert!(d < 1e-6, "{key} {d}");
    }
    let target = num(at(&report, &["lethality", "target_log10"]));
    let browning_min = num(at(&report, &["browning_min"]));
    let programs = arr(at(&report, &["programs"]));
    assert_eq!(
        stdout.lines().filter(|l| l.starts_with("program ")).count(),
        programs.len(),
        "one line per program"
    );
    let line = |kind: &str, p: &JsonValue| {
        let mut flags: Vec<String> = arr(at(p, &["why_not"]))
            .iter()
            .map(|w| st(w).replace(' ', "-"))
            .collect();
        if flags.is_empty() {
            flags.push("none".to_owned());
        }
        println!(
            "case={name}/{kind}/{} input_b3={input_b3} feasible={} pull_core_c={} surface_c={} peak_surface_c={} cook_min={} yield_pct={} loss_kg={} usd_per_batch={} lethality_margin_log={} browning={} energy_kwh={} rejection={} wall_ms={wall_ms}",
            st(at(p, &["id"])),
            matches!(at(p, &["feasible"]), JsonValue::Bool(true)),
            show(at(p, &["pull_core_c"])),
            show(at(p, &["pull_surface_c"])),
            show(at(p, &["peak_surface_c"])),
            show(at(p, &["cook_min"])),
            show(at(p, &["yield_pct"])),
            show(at(p, &["loss_kg"])),
            show(at(p, &["usd_per_batch"])),
            show(at(p, &["lethality_margin_log10"])),
            show(at(p, &["browning"])),
            show(at(p, &["energy_kwh"])),
            flags.join(","),
        );
    };
    let mut feasible_costs = Vec::new();
    for p in programs {
        line("program", p);
        if matches!(at(p, &["feasible"]), JsonValue::Bool(true)) {
            assert!(num(at(p, &["lethality_log10"])) >= target, "{p:?}");
            assert!(num(at(p, &["browning"])) >= browning_min, "{p:?}");
            feasible_costs.push(num(at(p, &["usd_per_batch"])));
        }
    }
    let current = at(&report, &["current"]);
    line("current", current);
    if matches!(at(current, &["feasible"]), JsonValue::Bool(true)) {
        feasible_costs.push(num(at(current, &["usd_per_batch"])));
    }
    let rec = at(&report, &["recommended"]);
    if !matches!(rec, JsonValue::Null) {
        line("recommended", rec);
        println!(
            "case={name}/savings input_b3={input_b3} status={} savings_usd_per_batch={} yield_gain_points={} wall_ms={wall_ms}",
            st(at(&report, &["recommendation_status"])),
            show(at(&report, &["savings_usd_per_batch"])),
            show(at(&report, &["yield_gain_points"])),
        );
        assert!(matches!(at(rec, &["feasible"]), JsonValue::Bool(true)));
        assert!(num(at(rec, &["lethality_log10"])) >= target);
        assert!(num(at(rec, &["browning"])) >= browning_min);
        let best_cost = num(at(rec, &["usd_per_batch"]));
        assert!(
            feasible_costs.iter().all(|&c| best_cost <= c + 1e-6),
            "{name}: the recommendation costs least"
        );
        if let Some(cur_cost) = opt(at(current, &["usd_per_batch"])) {
            assert!(
                best_cost <= cur_cost + 1e-6,
                "{name}: recommendation (${best_cost:.2}) must never cost more than current (${cur_cost:.2})"
            );
        }
        if let Some(s) = opt(at(&report, &["savings_usd_per_batch"])) {
            assert!(s >= 0.0, "{name}: savings {s}");
        }
    } else {
        println!(
            "case={name}/no-recommendation status={} note={}",
            st(at(&report, &["recommendation_status"])),
            st(at(&report, &["recommendation_note"])),
        );
    }
    (report, stdout)
}

fn run_fixture(name: &str) -> (JsonValue, String) {
    let req = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/kitchen_cook_yield")
        .join(format!("{name}.json"));
    run_request_file(name, &req)
}

#[test]
fn top_sirloin_roasts_in_the_combination_oven() {
    let (report, _) = run_fixture("beef_top_sirloin_roast");
    let current = at(&report, &["current"]);
    let cur_cook = num(at(current, &["cook_min"]));
    let cur_yield = num(at(current, &["yield_pct"]));
    let cur_usd = num(at(current, &["usd_per_batch"]));
    // USDA 3 lb top sirloin roast at 350 F (177 C) to 145 F (63 C): ~75-115 min.
    assert!(
        (70.0..=120.0).contains(&cur_cook),
        "beef top sirloin 177 C cook time {cur_cook:.1} min outside plausible 70-120 min band"
    );
    assert!(
        (76.0..=92.0).contains(&cur_yield),
        "beef top sirloin current yield {cur_yield:.2}% outside plausible 76-92% band"
    );
    assert_eq!(st(at(&report, &["recommendation_status"])), "recommended");
    let rec = at(&report, &["recommended"]);
    assert!(matches!(at(rec, &["feasible"]), JsonValue::Bool(true)));
    let rec_cook = num(at(rec, &["cook_min"]));
    let rec_yield = num(at(rec, &["yield_pct"]));
    let rec_usd = num(at(rec, &["usd_per_batch"]));
    let rec_browning = num(at(rec, &["browning"]));
    assert!(
        (30.0..=100.0).contains(&rec_cook),
        "beef recommended cook time {rec_cook:.1} min outside cookable 30-100 min band"
    );
    assert!(rec_yield >= 85.0, "beef recommended yield {rec_yield:.2}%");
    assert!(rec_browning >= 0.30, "beef browning {rec_browning:.3}");
    assert!(
        rec_usd < cur_usd,
        "beef recommendation (${rec_usd:.2}) must save money vs current (${cur_usd:.2})"
    );
    assert!(
        num(at(&report, &["savings_usd_per_batch"])) > 0.0,
        "beef recommendation must report positive savings"
    );
}

#[test]
fn chicken_breasts_in_the_combination_oven() {
    let (report, _) = run_fixture("chicken_breasts");
    let current = at(&report, &["current"]);
    let cur_cook = num(at(current, &["cook_min"]));
    let cur_yield = num(at(current, &["yield_pct"]));
    let cur_usd = num(at(current, &["usd_per_batch"]));
    // Common kitchen and USDA guidance for 22 mm boneless skinless chicken breast at 190 C
    // (375 F) to 74 C (165 F) is ~20-30 min (never 45.8 min).
    assert!(
        (18.0..=32.0).contains(&cur_cook),
        "chicken 190 C cook time {cur_cook:.1} min outside plausible 18-32 min band"
    );
    assert!(
        (80.0..=92.0).contains(&cur_yield),
        "chicken 190 C yield {cur_yield:.2}% outside plausible 80-92% band"
    );
    // The recommendation must be a program a cook would follow: crisp, safe, juicy, fast, and
    // cheaper than the current program (never 114.3 min at 160 C for $73.23).
    assert_eq!(st(at(&report, &["recommendation_status"])), "recommended");
    let rec = at(&report, &["recommended"]);
    assert!(matches!(at(rec, &["feasible"]), JsonValue::Bool(true)));
    let rec_cook = num(at(rec, &["cook_min"]));
    let rec_yield = num(at(rec, &["yield_pct"]));
    let rec_usd = num(at(rec, &["usd_per_batch"]));
    let rec_browning = num(at(rec, &["browning"]));
    let rec_surf = num(at(rec, &["peak_surface_c"]));
    assert!(
        (8.0..=30.0).contains(&rec_cook),
        "chicken recommended cook time {rec_cook:.1} min outside cookable 8-30 min band"
    );
    assert!(
        rec_yield >= 84.0,
        "chicken recommended yield {rec_yield:.2}% too low"
    );
    assert!(rec_browning >= 0.15, "chicken browning {rec_browning:.3}");
    assert!(
        rec_surf > 120.0,
        "chicken recommended peak surface {rec_surf:.1} C should dry and brown"
    );
    assert!(
        rec_usd < cur_usd,
        "chicken recommendation (${rec_usd:.2}) must beat current (${cur_usd:.2})"
    );
    assert!(
        num(at(&report, &["savings_usd_per_batch"])) > 0.0,
        "chicken recommendation must report positive savings"
    );
}

#[test]
fn browning_rises_with_oven_temperature_at_equal_core_temperature() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("kitchen_cook_yield_temp_mono");
    fs::create_dir_all(&dir).expect("mkdir");
    // Standard roasting temperatures 177 C (350 F) -> 190 C (375 F) -> 200 C (400 F) -> 230 C (450 F).
    let temps = [177.0_f64, 190.0, 200.0, 230.0];
    let mut results = Vec::new();
    for set_c in temps {
        let req_path = dir.join(format!("dry_{set_c:.0}.json"));
        let body = format!(
            r#"{{
              "schema":"{COOK_YIELD_REQUEST_SCHEMA}","model":"porous",
              "site":{{"elevation_m":30,"room_c":24,"room_rh":0.45}},
              "product":{{"id":"chicken-breasts","card":"chicken-breast-skinless","family":"muscle","shape":"slab","size_mm":[22,75,170],"batch_kg":9.0,"start_c":4,"usd_per_kg":7.7}},
              "lethality":{{"card":"usda-fsis-poultry-salmonella","target_log10":7.0}},
              "browning_min":0.0,"cavity_h_w_m2_k":27.5,"step_s":10,"max_cook_min":120,
              "prices":{{"electricity_usd_per_kwh":0.18,"oven_time_usd_per_h":24}},
              "oven":{{"astm_record":"astm-f2861/f2861-electric-combi-22kw-12-pan","differential_k":2,"water_in_c":15,"idle_before_load_min":15}},
              "current":{{"stages":[{{"mode":"dry","set_c":{set_c}}}],"pull_core_c":74,"rest_min":0}},
              "search":{{"first":[{{"mode":"dry","set_c":{set_c}}}],"finish":[],"pull_core_c":[73.5,74.5],"rest_min":[0]}}
            }}"#
        );
        fs::write(&req_path, body).expect("write");
        let (report, _) = run_request_file(&format!("temp_mono_{set_c:.0}"), &req_path);
        let cur = at(&report, &["current"]);
        let cook = num(at(cur, &["cook_min"]));
        let browning = num(at(cur, &["browning"]));
        let peak_surf = num(at(cur, &["peak_surface_c"]));
        results.push((set_c, cook, peak_surf, browning));
    }
    for w in results.windows(2) {
        let (t0, c0, s0, b0) = w[0];
        let (t1, c1, s1, b1) = w[1];
        assert!(
            b1 > b0,
            "browning must rise with oven temp at equal 74 C core: dry{t0:.0}={b0:.4} vs dry{t1:.0}={b1:.4}"
        );
        assert!(
            s1 > s0,
            "peak surface temp must rise with oven temp: dry{t0:.0}={s0:.1} C vs dry{t1:.0}={s1:.1} C"
        );
        assert!(
            c1 < c0,
            "cook time must fall with oven temp: dry{t0:.0}={c0:.1} min vs dry{t1:.0}={c1:.1} min"
        );
    }
}

#[test]
fn thicker_pieces_take_longer_in_both_modes() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("kitchen_cook_yield_thickness");
    fs::create_dir_all(&dir).expect("mkdir");

    // 1. Porous mode: 12.7 mm < 22 mm < 36 mm chicken breast slabs at 190 C to 74 C core.
    let mut porous_times = Vec::new();
    for thickness_mm in [12.7_f64, 22.0, 36.0] {
        let tag = format!("porous_{:.0}", thickness_mm * 10.0);
        let req_path = dir.join(format!("{tag}.json"));
        let body = format!(
            r#"{{
              "schema":"{COOK_YIELD_REQUEST_SCHEMA}","model":"porous",
              "site":{{"elevation_m":30,"room_c":24,"room_rh":0.45}},
              "product":{{"id":"chicken-breasts","card":"chicken-breast-skinless","family":"muscle","shape":"slab","size_mm":[{thickness_mm},75,170],"batch_kg":9.0,"start_c":4,"usd_per_kg":7.7}},
              "lethality":{{"card":"usda-fsis-poultry-salmonella","target_log10":7.0}},
              "browning_min":0.0,"cavity_h_w_m2_k":27.5,"step_s":10,"max_cook_min":120,
              "current":{{"stages":[{{"mode":"dry","set_c":190}}],"pull_core_c":74,"rest_min":0}},
              "search":{{"first":[{{"mode":"dry","set_c":190}}],"finish":[],"pull_core_c":[73.5,74.5],"rest_min":[0]}}
            }}"#
        );
        fs::write(&req_path, body).expect("write");
        let (report, _) = run_request_file(&tag, &req_path);
        let cook = num(at(&report, &["current", "cook_min"]));
        porous_times.push((thickness_mm, cook));
    }
    assert!(
        porous_times[0].1 < porous_times[1].1 && porous_times[1].1 < porous_times[2].1,
        "porous cook time must increase strictly with thickness: {porous_times:?}"
    );

    // 2. Lumped mode: 15 mm < 22 mm < 40 mm chicken breasts via CLI `--json`.
    let mut lumped_base = Vec::new();
    let mut lumped_opt = Vec::new();
    for thickness_mm in [15.0_f64, 22.0, 40.0] {
        let req_path = dir.join(format!("lumped_{thickness_mm:.0}.json"));
        let out_dir = dir.join(format!("lumped_out_{thickness_mm:.0}"));
        fs::write(
            &req_path,
            format!(r#"{{"protein":"chicken","thickness_mm":{thickness_mm}}}"#),
        )
        .expect("write");
        let o = frankensim(&[
            OsStr::new("--json"),
            OsStr::new("kitchen-opt"),
            OsStr::new("cook-yield"),
            req_path.as_os_str(),
            out_dir.as_os_str(),
        ]);
        let stdout = String::from_utf8_lossy(&o.stdout);
        assert_eq!(
            o.status.code(),
            Some(0),
            "lumped {thickness_mm}mm failed: {stdout}{}",
            String::from_utf8_lossy(&o.stderr)
        );
        let parsed = parse_canonical_json(&stdout).expect("lumped json");
        let base_min = num(at(&parsed, &["baseline_cook_min"]));
        let opt_min = num(at(&parsed, &["optimized_cook_min"]));
        println!(
            "case=lumped/thickness_{thickness_mm:.0}mm baseline_cook_min={base_min:.2} optimized_cook_min={opt_min:.2}"
        );
        lumped_base.push((thickness_mm, base_min));
        lumped_opt.push((thickness_mm, opt_min));
    }
    assert!(
        lumped_base[0].1 < lumped_base[1].1 && lumped_base[1].1 < lumped_base[2].1,
        "lumped baseline cook time must increase strictly with thickness: {lumped_base:?}"
    );
    assert!(
        lumped_opt[0].1 < lumped_opt[1].1 && lumped_opt[1].1 < lumped_opt[2].1,
        "lumped optimized cook time must increase strictly with thickness: {lumped_opt:?}"
    );
}

#[test]
fn published_roasts_match_usda_and_murphy_bands_without_tuning() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("kitchen_cook_yield_published");
    fs::create_dir_all(&dir).expect("mkdir");

    // Published roast 1 (not used for tuning): USDA FoodSafety.gov poultry roasting chart —
    // 6-8 oz (~22 mm thick) boneless skinless chicken breast halves at 350 F (177 C) to 165 F
    // (74 C) take 30-40 min (20-30 min for 4 oz halves).
    let usda_177 = dir.join("usda_chicken_177c.json");
    fs::write(
        &usda_177,
        format!(
            r#"{{
              "schema":"{COOK_YIELD_REQUEST_SCHEMA}","model":"porous",
              "site":{{"elevation_m":30,"room_c":24,"room_rh":0.45}},
              "product":{{"id":"usda-chicken-breast-22mm","card":"chicken-breast-skinless","family":"muscle","shape":"slab","size_mm":[22,75,170],"batch_kg":4.5,"start_c":4,"usd_per_kg":7.7}},
              "lethality":{{"card":"usda-fsis-poultry-salmonella","target_log10":7.0}},
              "browning_min":0.0,"cavity_h_w_m2_k":27.5,"step_s":10,"max_cook_min":90,
              "current":{{"stages":[{{"mode":"dry","set_c":177}}],"pull_core_c":74,"rest_min":0}},
              "search":{{"first":[{{"mode":"dry","set_c":177}}],"finish":[],"pull_core_c":[73.5,74.5],"rest_min":[0]}}
            }}"#
        ),
    )
    .expect("write");
    let (rep_177, _) = run_request_file("published_usda_177c", &usda_177);
    let cook_177 = num(at(&rep_177, &["current", "cook_min"]));
    assert!(
        (24.0..=40.0).contains(&cook_177),
        "USDA 350 F (177 C) 22 mm boneless chicken breast cook time {cook_177:.1} min outside 24-40 min band"
    );

    // Published roast 2 (not used for tuning): Murphy et al. (2001, Poultry Science 80:508-514)
    // thin 12.7 mm chicken breast patties cooked at 190 C in convection to 74 C core.
    let murphy_190 = dir.join("murphy_patty_12p7mm_190c.json");
    fs::write(
        &murphy_190,
        format!(
            r#"{{
              "schema":"{COOK_YIELD_REQUEST_SCHEMA}","model":"porous",
              "site":{{"elevation_m":30,"room_c":24,"room_rh":0.45}},
              "product":{{"id":"murphy-patty-12p7mm","card":"chicken-breast-skinless","family":"muscle","shape":"slab","size_mm":[12.7,100,100],"batch_kg":2.0,"start_c":4,"usd_per_kg":7.7}},
              "lethality":{{"card":"usda-fsis-poultry-salmonella","target_log10":7.0}},
              "browning_min":0.0,"cavity_h_w_m2_k":27.5,"step_s":10,"max_cook_min":60,
              "current":{{"stages":[{{"mode":"dry","set_c":190}}],"pull_core_c":74,"rest_min":0}},
              "search":{{"first":[{{"mode":"dry","set_c":190}}],"finish":[],"pull_core_c":[73.5,74.5],"rest_min":[0]}}
            }}"#
        ),
    )
    .expect("write");
    let (rep_murphy, _) = run_request_file("published_murphy_12p7mm", &murphy_190);
    let cook_murphy = num(at(&rep_murphy, &["current", "cook_min"]));
    assert!(
        (7.0..=18.0).contains(&cook_murphy),
        "Murphy et al. 12.7 mm chicken patty at 190 C cook time {cook_murphy:.1} min outside 7-18 min band"
    );
    assert!(
        cook_murphy < cook_177,
        "12.7 mm patty at 190 C ({cook_murphy:.1} m) must finish well before 22 mm breast at 177 C ({cook_177:.1} m)"
    );
}

#[test]
fn more_expensive_feasible_program_is_not_recommended_and_offers_near_misses() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("kitchen_cook_yield_honest");
    fs::create_dir_all(&dir).expect("mkdir");

    // Case 1: Current is pure steam to 74 C (very high yield, low cost, zero browning).
    // With finishing disabled and browning_min = 0.04, only dry230 is feasible, and it costs
    // strictly more than current. The optimizer must NOT recommend it, must explain why, and
    // must surface dry200/dry160 as single-constraint near-misses on browning.
    let pricey_req = dir.join("more_expensive.json");
    fs::write(
        &pricey_req,
        format!(
            r#"{{
              "schema":"{COOK_YIELD_REQUEST_SCHEMA}","model":"porous",
              "site":{{"elevation_m":30,"room_c":24,"room_rh":0.45}},
              "product":{{"id":"chicken-breasts","card":"chicken-breast-skinless","family":"muscle","shape":"slab","size_mm":[22,75,170],"batch_kg":9.0,"start_c":4,"usd_per_kg":7.7}},
              "lethality":{{"card":"usda-fsis-poultry-salmonella","target_log10":7.0}},
              "browning_min":0.04,"cavity_h_w_m2_k":27.5,"step_s":10,"max_cook_min":120,
              "prices":{{"electricity_usd_per_kwh":0.18,"oven_time_usd_per_h":24}},
              "oven":{{"astm_record":"astm-f2861/f2861-electric-combi-22kw-12-pan","differential_k":2,"water_in_c":15,"idle_before_load_min":15}},
              "current":{{"stages":[{{"mode":"steam"}}],"pull_core_c":74,"rest_min":0}},
              "search":{{"first":[{{"mode":"dry","set_c":160}},{{"mode":"dry","set_c":200}},{{"mode":"dry","set_c":230}}],"finish":[],"pull_core_c":[68,75],"rest_min":[0]}}
            }}"#
        ),
    )
    .expect("write");
    let (report, stdout) = run_request_file("more_expensive_feasible", &pricey_req);
    assert_eq!(
        st(at(&report, &["recommendation_status"])),
        "more-expensive-than-current"
    );
    assert!(
        matches!(at(&report, &["recommended"]), JsonValue::Null),
        "must not emit a recommendation that costs more than current"
    );
    let cheapest = at(&report, &["cheapest_feasible"]);
    assert!(
        !matches!(cheapest, JsonValue::Null),
        "cheapest_feasible must still name the costlier feasible program"
    );
    let cur_usd = num(at(&report, &["current", "usd_per_batch"]));
    let cf_usd = num(at(cheapest, &["usd_per_batch"]));
    assert!(
        cf_usd > cur_usd,
        "cheapest_feasible (${cf_usd:.2}) must exceed current (${cur_usd:.2}) in this fixture"
    );
    let misses = arr(at(&report, &["near_misses"]));
    assert!(
        !misses.is_empty(),
        "must offer closest single-constraint misses when refusing recommendation"
    );
    for nm in misses {
        assert_eq!(st(at(nm, &["missed_constraint"])), "browning");
        assert!(num(at(nm, &["shortfall"])) > 0.0);
        assert!(num(at(nm, &["lethality_log10"])) >= 7.0);
    }
    assert!(stdout.contains("recommendation status=more-expensive-than-current"));
    assert!(stdout.contains("near_miss "));

    // Case 2: No feasible program at all (browning_min = 0.50 with finish disabled).
    let infeas_req = dir.join("no_feasible.json");
    fs::write(
        &infeas_req,
        format!(
            r#"{{
              "schema":"{COOK_YIELD_REQUEST_SCHEMA}","model":"porous",
              "site":{{"elevation_m":30,"room_c":24,"room_rh":0.45}},
              "product":{{"id":"chicken-breasts","card":"chicken-breast-skinless","family":"muscle","shape":"slab","size_mm":[22,75,170],"batch_kg":9.0,"start_c":4,"usd_per_kg":7.7}},
              "lethality":{{"card":"usda-fsis-poultry-salmonella","target_log10":7.0}},
              "browning_min":0.50,"cavity_h_w_m2_k":27.5,"step_s":10,"max_cook_min":120,
              "current":{{"stages":[{{"mode":"dry","set_c":190}}],"pull_core_c":74,"rest_min":0}},
              "search":{{"first":[{{"mode":"dry","set_c":160}},{{"mode":"dry","set_c":230}}],"finish":[],"pull_core_c":[68,75],"rest_min":[0]}}
            }}"#
        ),
    )
    .expect("write");
    let (rep2, stdout2) = run_request_file("no_feasible", &infeas_req);
    assert_eq!(
        st(at(&rep2, &["recommendation_status"])),
        "no-feasible-program"
    );
    assert!(matches!(at(&rep2, &["recommended"]), JsonValue::Null));
    assert!(matches!(at(&rep2, &["cheapest_feasible"]), JsonValue::Null));
    let misses2 = arr(at(&rep2, &["near_misses"]));
    assert_eq!(misses2.len(), 2);
    // dry230 browns more than dry160, so dry230 must be ranked first as the closer miss.
    assert!(
        st(at(&misses2[0], &["id"])).starts_with("dry230"),
        "expected dry230 first in near_misses, got {:?}",
        misses2[0]
    );
    assert!(stdout2.contains("recommendation status=no-feasible-program"));
}

#[test]
fn the_lumped_path_says_it_is_a_fast_screen() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("kitchen_cook_yield_lumped");
    fs::create_dir_all(&dir).expect("mkdir");
    let req = dir.join("lumped.json");
    fs::write(&req, r#"{"protein":"beef"}"#).expect("write");
    let o = frankensim(&[
        OsStr::new("kitchen-opt"),
        OsStr::new("cook-yield"),
        req.as_os_str(),
        dir.join("out").as_os_str(),
    ]);
    let stdout = String::from_utf8_lossy(&o.stdout);
    assert_eq!(o.status.code(), Some(0), "{stdout}");
    assert!(stdout.contains("model=lumped-fast-screen"), "{stdout}");
    assert!(stdout.contains("thickness_mm="), "{stdout}");
    assert!(stdout.contains("baseline_cook_min="), "{stdout}");
    assert!(stdout.contains("optimized_cook_min="), "{stdout}");
    fs::write(&req, r#"{"protein":"beef","model":"finite-element"}"#).expect("write");
    let o = frankensim(&[
        OsStr::new("kitchen-opt"),
        OsStr::new("cook-yield"),
        req.as_os_str(),
        dir.join("out2").as_os_str(),
    ]);
    println!(
        "case=lumped/unknown-model exit={:?} stderr={}",
        o.status.code(),
        String::from_utf8_lossy(&o.stderr).trim()
    );
    assert_eq!(o.status.code(), Some(4), "an unknown model is refused");
}
