//! `frankensim pv-array` (FE bead B-W2-PV.1) from a request file to its
//! record: the cold voltage a caller compares with an inverter's limit, the
//! responses, and each refusal with its code. `fs-phs/tests/pv.rs` holds the
//! module's own cases, with the numbers' separate calculation.

use std::path::PathBuf;
use std::process::Command;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/pv-array\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

const CARD: &str = r#"{"id":"module-60","source":"illustrative sixty-cell module","license":"CC0-1.0",
    "cells_in_series":60,"reference":{"cell_temperature_k":298.15,"irradiance_w_m2":1000},
    "isc_a":9.8,"voc_v":40.2,"imp_a":9.3,"vmp_v":33.4,
    "alpha_isc_a_per_k":0.005,"beta_voc_v_per_k":-0.1165,"beta_voc_half_width_v_per_k":0.004,
    "band_gap_ev":1.121,"band_gap_relative_per_k":-2.677e-4,
    "validity":{"cell_temperature_k":[233.15,358.15],"irradiance_w_m2":[100,1300]}}"#;

/// One group of three strings of fourteen, hot, and bright at the reference
/// temperature, with a cold dawn.
fn request() -> String {
    format!(
        r#"{{"schema":"frankensim.pv-array.request.v1","card":{CARD},
  "groups":[{{"id":"roof","modules_per_string":14,"strings":3}}],
  "conditions":[
    {{"id":"hot","cell_temperature_k":338.15,"irradiance_w_m2":800}},
    {{"id":"cloud-edge","cell_temperature_k":298.15,"irradiance_w_m2":1250}}],
  "cold":{{"cell_temperature_k":243.15,"irradiance_w_m2":200}}}}"#
    )
}

fn file(name: &str, body: &str) -> String {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("pv_array_{name}.json"));
    std::fs::write(&path, body).unwrap();
    path.display().to_string()
}

fn run(name: &str, body: &str) -> fs_cli::CommandOutput {
    fs_cli::run([
        "pv-array".to_string(),
        file(name, body),
        "--json".to_string(),
    ])
}

/// The number after the first `key` that follows `from` in `text`.
fn number(text: &str, from: &str, key: &str) -> f64 {
    let start = text
        .find(from)
        .unwrap_or_else(|| panic!("{from} in {text}"));
    let tail = &text[start..];
    let at = tail
        .find(key)
        .unwrap_or_else(|| panic!("{key} after {from}"))
        + key.len();
    let tail = &tail[at..];
    let end = tail.find([',', '}', ']']).expect("the number ends");
    tail[..end].parse().expect("a number")
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * b.abs()
}

#[test]
fn a_cold_string_shows_the_voltage_a_limit_is_compared_with() {
    let out = run("cold", &request());
    let text = &out.stdout;
    let cold = "\"cold\":{";
    let voc = number(text, cold, "\"voc_v\":{\"value\":");
    let line = number(text, cold, "\"linear_voc_v\":");
    let width = number(text, cold, "\"half_width_v\":");
    // Fourteen modules are 562.8 V on the datasheet, under a 600 V input.
    verdict(
        "cold_string",
        out.exit_code == 0
            && near(voc, 14.0 * 44.554_314_505_966_06)
            && voc > 600.0
            && near(line, 14.0 * (40.2 + 0.1165 * 55.0))
            && near(width, 14.0 * 0.004 * 55.0)
            && text.contains("\"uncertainty_state\":\"card_coefficient_band\""),
        &format!("{voc} V, line {line} V, half width {width} V"),
    );
}

#[test]
fn a_string_and_its_group_are_both_reported_with_their_responses() {
    let out = run("groups", &request());
    let text = &out.stdout;
    let hot = "\"id\":\"hot\"";
    let bright = "\"id\":\"cloud-edge\"";
    let string = number(text, bright, "\"isc_a\":{\"value\":");
    let group_at = text.find(bright).expect("the condition");
    let group = number(&text[group_at..], "\"group\":", "\"isc_a\":{\"value\":");
    let hot_vmp = number(text, hot, "\"vmp_v\":{\"value\":");
    let slope = number(text, hot, "\"per_kelvin\":");
    let least = number(text, "\"over_listed_conditions\"", "\"vmp_v\":[");
    verdict(
        "string_and_group",
        near(string, 12.248_792_936_915_715)
            && near(group, 3.0 * string)
            && near(hot_vmp, 14.0 * 28.585_116_096_409_664)
            && slope < 0.0
            && near(least, hot_vmp),
        &format!("{string} A a string, {group} A a group, {hot_vmp} V hot"),
    );
}

#[test]
fn a_condition_outside_the_card_gives_a_reason_and_no_number() {
    let body = request().replace(
        "\"cell_temperature_k\":243.15",
        "\"cell_temperature_k\":228.15",
    );
    let out = run("outside", &body);
    verdict(
        "card_out_of_validity",
        out.exit_code == 4
            && out.stdout.contains(
                r#""refusal":{"code":"card_out_of_validity","card":"module-60","condition":"cold","property":"cell_temperature_k","value":228.15,"validity":[233.15,358.15],"outcome":"unresolved(unsupported_model)"}"#,
            )
            && !out.stdout.contains("voc_v")
            && out.stderr.contains("card_out_of_validity"),
        &out.stdout,
    );
}

#[test]
fn a_card_without_a_spread_says_so() {
    let body = request().replace(
        "\"beta_voc_half_width_v_per_k\":0.004",
        "\"beta_voc_half_width_v_per_k\":null",
    );
    let out = run("unknown", &body);
    let cold = out.stdout.find("\"cold\":{").expect("the cold result");
    verdict(
        "unknown_spread",
        out.exit_code == 0
            && out.stdout[cold..].contains("\"uncertainty_state\":\"unknown\"")
            && !out.stdout.contains("half_width_v\""),
        &out.stdout[cold..],
    );
}

#[test]
fn a_request_that_leaves_something_out_or_adds_something_is_refused() {
    let whole = request();
    let cases = [
        // Every field of the card is the caller's to state.
        (
            "spread",
            ",\"beta_voc_half_width_v_per_k\":0.004",
            "",
            "beta_voc_half_width_v_per_k",
        ),
        (
            "licence",
            "\"license\":\"CC0-1.0\"",
            "\"license\":\"\"",
            "license",
        ),
        ("strings", "\"strings\":3", "\"strings\":2.5", "strings"),
        (
            "unknown",
            "\"strings\":3",
            "\"strings\":3,\"tilt\":20",
            "tilt",
        ),
        ("twice", "\"id\":\"cloud-edge\"", "\"id\":\"hot\"", "twice"),
        ("schema", "request.v1", "request.v2", "schema"),
    ];
    for (name, old, new, named) in cases {
        let body = whole.replace(old, new);
        assert_ne!(body, whole, "{name} changes the request");
        let out = run(name, &body);
        verdict(
            name,
            out.exit_code == 3 && out.stdout.is_empty() && out.stderr.contains(named),
            &out.stderr,
        );
    }
    let impossible = run(
        "impossible",
        &whole.replace("\"imp_a\":9.3", "\"imp_a\":9.8"),
    );
    verdict(
        "impossible_card",
        impossible.exit_code == 4 && impossible.stdout.contains("\"code\":\"pv.card_invalid\""),
        &impossible.stdout,
    );
}

#[test]
fn the_program_prints_the_same_record_twice_and_refuses_no_file() {
    let path = file("program", &request());
    let program = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_frankensim"))
            .args(args)
            .output()
            .expect("frankensim runs")
    };
    let [first, second] = [0; 2].map(|_| program(&["pv-array", &path, "--json"]));
    let plain = program(&["pv-array", &path]);
    let table = String::from_utf8_lossy(&plain.stdout);
    verdict(
        "program",
        first.status.code() == Some(0)
            && first.stdout == second.stdout
            && first.stdout == run("program", &request()).stdout.as_bytes()
            && table.contains("Cold (243.15 K, 200 W/m²): Voc 623.76 V a string")
            && program(&["pv-array"]).status.code() == Some(2)
            && program(&["pv-array", "/nonexistent.json"]).status.code() == Some(3),
        &table,
    );
}
