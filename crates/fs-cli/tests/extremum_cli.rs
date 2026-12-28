//! `frankensim extremum` (FE B-W1-EXTREMA-02): known extrema found from a
//! request file, the reduced case replayed by `frankensim acnet`, the label
//! FE reads, and the refusals. fs-extremum's own suite holds the search's
//! properties.

use std::path::PathBuf;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/extremum\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn run(verb: &str, name: &str, body: &str) -> fs_cli::CommandOutput {
    let path =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("extremum_{verb}_{name}.json"));
    std::fs::write(&path, body).unwrap();
    let path = path.display().to_string();
    fs_cli::run([verb.to_string(), path, "--json".to_string()])
}

/// The JSON object after `key` in `text`.
fn object_after<'a>(text: &'a str, key: &str) -> &'a str {
    let at = text.find(key).unwrap_or_else(|| panic!("{key} in {text}")) + key.len();
    let mut depth = 0_i32;
    for (i, c) in text[at..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return &text[at..=at + i];
                }
            }
            _ => {}
        }
    }
    panic!("{key} holds an object")
}

fn number_after(text: &str, key: &str) -> f64 {
    let at = text.find(key).unwrap_or_else(|| panic!("{key} in {text}")) + key.len();
    let tail = &text[at..];
    let end = tail.find([',', '}', ']']).expect("a number ends");
    tail[..end].parse().expect("a number")
}

fn network(nodes: &str, elements: &str, tail: &str) -> String {
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,"convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},"reference":"g","nodes":{nodes},"elements":[{elements}]{tail}}}"#
    )
}

fn impedance(id: &str, a: &str, b: &str, z: [f64; 2]) -> String {
    format!(r#"{{"id":"{id}","kind":"impedance","a":"{a}","b":"{b}","z":{z:?}}}"#)
}

fn source(id: &str, pos: &str, volts: f64) -> String {
    format!(r#"{{"id":"{id}","kind":"ideal_source","pos":"{pos}","neg":"g","emf":[{volts:?},0]}}"#)
}

fn request(network: &str, dimensions: &str, modes: &str, rest: &str) -> String {
    format!(
        r#"{{"schema":"frankensim.extremum.request.v0","network":{network},"dimensions":[{dimensions}],"modes":[{modes}],{rest}}}"#
    )
}

const NORMAL: &str = r#"{"id":"normal","set":[]}"#;

/// The split-phase pair of FE App. B.12 with its two leg resistances free.
fn split_phase(rest: &str) -> String {
    let elements = [
        source("va", "a", 120.0),
        source("vb", "b", -120.0),
        impedance("leg_a", "a", "la", [1.0, 0.0]),
        impedance("leg_b", "b", "lb", [1.0, 0.0]),
        impedance("load_a", "la", "n", [12.0, 0.0]),
        impedance("load_b", "lb", "n", [12.0, 0.0]),
        impedance("neutral", "n", "g", [10.0, 0.0]),
    ]
    .join(",");
    let leg = |id: &str| {
        format!(
            r#"{{"id":"{id}_ohm","unit":"ohm","lo":1,"hi":6,"nominal":1,"sets":[{{"element":"{id}","field":["z",0],"factor":1,"offset":0}}]}}"#
        )
    };
    request(
        &network(r#"["g","a","b","la","lb","n"]"#, &elements, ""),
        &format!("{},{}", leg("leg_a"), leg("leg_b")),
        NORMAL,
        rest,
    )
}

const NEUTRAL: &str = r#""quantity":{"kind":"current","element":"neutral","terminal":0},"objective":"maximize","limit":1.0,"method":{"kind":"direct"},"max_evaluations":200"#;

#[test]
fn a_mixed_corner_is_found_and_its_reduced_case_replays_in_acnet() {
    let body = split_phase(NEUTRAL);
    let out = run("extremum", "neutral", &body);
    verdict("neutral/exit", out.exit_code == 0, &out.stderr);
    let worst = number_after(object_after(&out.stdout, "\"worst\":"), "\"value\":");
    verdict(
        "neutral/value",
        (worst - 1.102_941).abs() < 1e-6,
        &format!("{worst} A"),
    );
    let binding = object_after(&out.stdout, "\"binding\":");
    let ends = [("leg_a_ohm", "leg_b_ohm"), ("leg_b_ohm", "leg_a_ohm")]
        .iter()
        .any(|(lo, hi)| {
            binding.contains(&format!("\"at_lower\":[\"{lo}\"],\"at_upper\":[\"{hi}\"]"))
        });
    verdict("neutral/binding", ends, binding);
    verdict(
        "neutral/label",
        out.stdout.contains(
            r#""extremum_method":{"method":"bounded_search","budget":200,"solver_method":"corners+direct+state_boundaries"},"result_kind":"observed_extremum""#,
        ) && out.stdout.contains("\"beyond_limit\":true"),
        "FE reads this method label",
    );
    let small = object_after(&out.stdout, "\"minimal_case\":");
    let changed = small.contains("\"changed\":[\"leg_a_ohm\"]")
        || small.contains("\"changed\":[\"leg_b_ohm\"]");
    verdict("neutral/one_leg_changed", changed, small);

    let replayed = run("acnet", "replay", object_after(small, "\"request\":"));
    verdict(
        "neutral/replay_exit",
        replayed.exit_code == 0,
        &replayed.stderr,
    );
    let row = &replayed.stdout[replayed.stdout.find("{\"id\":\"neutral\"").expect("row")..];
    let current = number_after(row, "\"currents_into_terminals\":[[").abs();
    let reported = number_after(small, "\"value\":");
    verdict(
        "neutral/replay",
        (current - reported).abs() <= 1e-12 * reported,
        &format!("{current} A replayed, {reported} A reported"),
    );

    let again = run("extremum", "neutral_again", &body);
    verdict(
        "neutral/same_bytes",
        again.stdout == out.stdout,
        "the same request gives the same report",
    );
}

/// The two numbers of the pair after `key`.
fn pair_after(text: &str, key: &str) -> [f64; 2] {
    let at = text.find(key).unwrap_or_else(|| panic!("{key} in {text}")) + key.len();
    let end = text[at..].find(']').expect("a pair ends");
    let mut parts = text[at..at + end].split(',').map(|n| n.trim().parse());
    [(); 2].map(|()| parts.next().expect("two numbers").expect("a number"))
}

/// The reduced case of `out` changes `dimension` alone, and `frankensim acnet`
/// gives its value again: the magnitude of the pair at `key` after `row`.
fn replays(case: &str, out: &fs_cli::CommandOutput, dimension: &str, row: &str, key: &str) {
    verdict(&format!("{case}/exit"), out.exit_code == 0, &out.stderr);
    let small = object_after(&out.stdout, "\"minimal_case\":");
    verdict(
        &format!("{case}/one_input_changed"),
        small.contains(&format!("\"changed\":[\"{dimension}\"]")),
        small,
    );
    let again = run(
        "acnet",
        &format!("{case}_replay"),
        object_after(small, "\"request\":"),
    );
    verdict(
        &format!("{case}/replay_exit"),
        again.exit_code == 0,
        &again.stderr,
    );
    let found = &again.stdout[again.stdout.find(row).expect("the row")..];
    let [re, im] = pair_after(found, key);
    let reported = number_after(small, "\"value\":");
    verdict(
        &format!("{case}/replay"),
        (re.hypot(im) - reported).abs() <= 1e-12 * reported,
        &format!("{re} + j{im} replayed, {reported} reported"),
    );
}

/// FE App. B.13: a fault to the case, where only the return is long.
#[test]
fn a_touch_voltage_at_a_mixed_corner_is_found_and_replays() {
    let elements = [
        source("v", "s", 120.0),
        impedance("source", "s", "p", [0.1, 0.0]),
        impedance("line", "p", "case", [0.1, 0.0]),
        impedance("return", "case", "g", [0.1, 0.0]),
    ]
    .join(",");
    let leg = |id: &str| {
        format!(
            r#"{{"id":"{id}_ohm","unit":"ohm","lo":0.1,"hi":1,"nominal":0.1,"sets":[{{"element":"{id}","field":["z",0],"factor":1,"offset":0}}]}}"#
        )
    };
    let body = request(
        &network(r#"["g","s","p","case"]"#, &elements, ""),
        &format!("{},{}", leg("line"), leg("return")),
        NORMAL,
        r#""quantity":{"kind":"voltage","between":["case","g"]},"objective":"maximize","limit":60,"method":{"kind":"direct"},"max_evaluations":200"#,
    );
    let out = run("extremum", "touch", &body);
    let worst = object_after(&out.stdout, "\"worst\":");
    verdict(
        "touch/value",
        (number_after(worst, "\"value\":") - 100.0).abs() < 1e-9,
        worst,
    );
    replays("touch", &out, "return_ohm", "{\"node\":\"case\"", "\"v\":[");
}

#[test]
fn a_search_that_finds_no_counterexample_says_only_what_it_covered() {
    let rest = NEUTRAL.replace("\"limit\":1.0", "\"limit\":2.0");
    let out = run("extremum", "none", &split_phase(&rest));
    verdict("none/exit", out.exit_code == 0, &out.stderr);
    let coverage = object_after(&out.stdout, "\"coverage\":");
    verdict(
        "none/report",
        out.stdout
            .contains("\"beyond_limit\":false,\"minimal_case\":null")
            && out.stdout.contains("\"result_kind\":\"observed_extremum\"")
            && coverage.starts_with("{\"budget\":200,\"evaluations\":200,\"refused\":{}")
            && coverage.contains("\"corners_evaluated\":4,\"corners_total\":4"),
        coverage,
    );
}

#[test]
fn the_x_over_r_of_a_source_moves_both_parts_of_its_impedance() {
    let elements = [
        source("v", "s", 1.0),
        impedance("source", "s", "p", [1.0, 0.0]),
        impedance("line", "p", "g", [0.1, 1.0]),
    ]
    .join(",");
    let body = request(
        &network(r#"["g","s","p"]"#, &elements, ""),
        r#"{"id":"source_x_over_r","unit":"1","lo":0.2,"hi":1.0,"nominal":1.0,"sets":[{"element":"source","field":["z"],"x_over_r_at_magnitude":1.0}]}"#,
        NORMAL,
        r#""quantity":{"kind":"current","element":"line","terminal":0},"objective":"maximize","method":{"kind":"corners"},"max_evaluations":10"#,
    );
    let out = run("extremum", "x_over_r", &body);
    verdict("x_over_r/exit", out.exit_code == 0, &out.stderr);
    let worst = object_after(&out.stdout, "\"worst\":");
    verdict(
        "x_over_r/value",
        (number_after(worst, "\"value\":") - 0.620_371).abs() < 1e-6
            && worst.contains("\"values\":{\"source_x_over_r\":0.2}"),
        worst,
    );
    verdict(
        "x_over_r/label",
        out.stdout.contains(
            r#""extremum_method":{"method":"sampled_stress","evaluated_corners":2,"total_corners":2,"scheme":"deterministic_corners"},"result_kind":"observed_extremum""#,
        ) && out.stdout.contains("\"limit\":null")
            && out.stdout.contains("\"beyond_limit\":null"),
        "two ends of a range are not a bound",
    );
    let limited = body.replace(
        r#""objective":"maximize""#,
        r#""objective":"maximize","limit":0.6"#,
    );
    replays(
        "x_over_r",
        &run("extremum", "x_over_r_limited", &limited),
        "source_x_over_r",
        "{\"id\":\"line\"",
        "\"currents_into_terminals\":[[",
    );
}

fn load_of(rest: &str) -> String {
    let elements = [
        source("v", "s", 120.0),
        impedance("source", "s", "p", [1.0, 0.0]),
        impedance("load", "p", "g", [2.0, 0.0]),
    ]
    .join(",");
    request(
        &network(r#"["g","s","p"]"#, &elements, ""),
        r#"{"id":"load_ohm","unit":"ohm","lo":0.5,"hi":2,"nominal":2,"sets":[{"element":"load","field":["z",0],"factor":1,"offset":0}]}"#,
        NORMAL,
        rest,
    )
}

#[test]
fn a_load_that_is_worst_inside_its_range_is_found_by_both_searches() {
    for (name, method) in [
        ("direct", r#"{"kind":"direct"}"#),
        (
            "evolution",
            r#"{"kind":"differential_evolution","seed":11}"#,
        ),
    ] {
        let out = run(
            "extremum",
            name,
            &load_of(&format!(
                r#""quantity":{{"kind":"active_power","element":"load"}},"objective":"maximize","limit":3500,"method":{method},"max_evaluations":200"#
            )),
        );
        verdict("inside/exit", out.exit_code == 0, &out.stderr);
        let watts = number_after(object_after(&out.stdout, "\"worst\":"), "\"value\":");
        verdict(
            "inside/value",
            (watts - 3600.0).abs() < 1e-2
                && out.stdout.contains("\"interior\":[\"load_ohm\"]")
                && out.stdout.contains("\"result_kind\":\"observed_extremum\""),
            &format!("{name}: {watts} W; both ends give 3200 W"),
        );
    }
}

#[test]
fn the_lowest_regulated_voltage_is_found_at_a_tap_change() {
    // A regulator holds 119 to 121 V. Between two taps the voltage falls to
    // 119 V just before the next step.
    let elements = [
        source("v", "s", 120.0),
        r#"{"id":"reg","kind":"step_regulator","source":"s","load":"p","common":"g","ratio_per_step":0.00625,"tap":0,"z_ohm":[0.001,0]}"#.to_string(),
        impedance("load", "p", "g", [10.0, 0.0]),
    ]
    .join(",");
    let body = request(
        &network(
            r#"["g","s","p"]"#,
            &elements,
            r#","regulation":{"regulators":[{"element":"reg","tap_min":-16,"tap_max":16,"setpoint_v":120,"bandwidth_v":2,"line_drop_ohm":[0,0]}],"max_tap_changes":100}"#,
        ),
        r#"{"id":"supply_v","unit":"V","lo":110,"hi":128,"nominal":120,"sets":[{"element":"v","field":["emf",0],"factor":1,"offset":0}]}"#,
        NORMAL,
        r#""quantity":{"kind":"voltage","between":["p","g"]},"objective":"minimize","method":{"kind":"direct"},"max_evaluations":600"#,
    );
    let out = run("extremum", "taps", &body);
    verdict("taps/exit", out.exit_code == 0, &out.stderr);
    let volts = number_after(object_after(&out.stdout, "\"worst\":"), "\"value\":");
    let binding = object_after(&out.stdout, "\"binding\":");
    verdict(
        "taps/value",
        (119.0 - 1e-9..119.0 + 1e-6).contains(&volts)
            && binding.contains("\"at_state_boundary\":true")
            && binding.contains("\"state\":\"reg tap "),
        &format!("{volts} V, {binding}"),
    );
}

#[test]
fn a_finite_set_of_switch_positions_is_enumerated() {
    let elements = [
        source("v", "s", 120.0),
        impedance("source", "s", "p", [0.5, 0.0]),
        impedance("load", "p", "g", [10.0, 0.0]),
        r#"{"id":"tie","kind":"switch","a":"p","b":"q","closed":false}"#.to_string(),
        impedance("second", "q", "g", [10.0, 0.0]),
    ]
    .join(",");
    let rest = r#""quantity":{"kind":"voltage","between":["p","g"]},"objective":"minimize","method":{"kind":"exhaustive"},"max_evaluations":10"#;
    let body = request(
        &network(r#"["g","s","p","q"]"#, &elements, ""),
        "",
        r#"{"id":"tie_open","set":[]},{"id":"tie_closed","set":[{"element":"tie","field":["closed"],"value":true}]}"#,
        rest,
    );
    let out = run("extremum", "switches", &body);
    verdict("switches/exit", out.exit_code == 0, &out.stderr);
    let worst = object_after(&out.stdout, "\"worst\":");
    verdict(
        "switches/worst",
        (number_after(worst, "\"value\":") - 120.0 * 5.0 / 5.5).abs() < 1e-9
            && worst.contains("\"mode\":\"tie_closed\""),
        worst,
    );
    verdict(
        "switches/label",
        out.stdout.contains(
            r#""extremum_method":{"method":"exhaustive_enumeration","total_corners":2},"result_kind":"exact_discrete_extremum""#,
        ),
        "both positions were evaluated",
    );
}

#[test]
fn each_request_that_cannot_be_searched_is_refused_by_its_own_code() {
    let good = load_of(
        r#""quantity":{"kind":"active_power","element":"load"},"objective":"maximize","method":{"kind":"direct"},"max_evaluations":50"#,
    );
    let changed = |from: &str, to: &str| {
        assert_eq!(good.matches(from).count(), 1, "{from}");
        good.replace(from, to)
    };
    let cases = [
        (
            "unknown_element",
            changed(r#""element":"load","field""#, r#""element":"lod","field""#),
            3,
            "extremum.input",
        ),
        (
            "unknown_value",
            changed(r#""field":["z",0]"#, r#""field":["z",2]"#),
            3,
            "extremum.input",
        ),
        (
            "negative_resistance",
            changed(r#""offset":0"#, r#""offset":-1"#),
            3,
            "extremum.input",
        ),
        (
            "set_twice",
            changed(
                r#""set":[]"#,
                r#""set":[{"element":"load","field":["z"],"value":[1,0]}]"#,
            ),
            3,
            "extremum.input",
        ),
        (
            "nominal_outside_its_range",
            changed(r#""nominal":2"#, r#""nominal":3"#),
            3,
            "extremum.input",
        ),
        (
            "a_block_with_another_result",
            changed(r#""reference":"g","#, r#""reference":"g","faults":[],"#),
            3,
            "extremum.input",
        ),
        (
            "a_range_is_not_a_finite_set",
            changed(r#"{"kind":"direct"}"#, r#"{"kind":"exhaustive"}"#),
            3,
            "extremum.input",
        ),
        (
            "a_seed_for_a_search_without_one",
            changed(r#"{"kind":"direct"}"#, r#"{"kind":"direct","seed":1}"#),
            3,
            "extremum.input",
        ),
        (
            "a_quantity_the_network_lacks",
            changed(
                r#""kind":"active_power","element":"load""#,
                r#""kind":"active_power","element":"lod""#,
            ),
            4,
            "extremum.nothing_evaluated",
        ),
    ];
    for (case, body, exit_code, code) in cases {
        let out = run("extremum", case, &body);
        verdict(
            case,
            out.exit_code == exit_code
                && out.stdout.is_empty()
                && out.stderr.contains(&format!("\"code\":\"{code}\"")),
            &format!("exit {}: {}", out.exit_code, out.stderr),
        );
    }
    let out = fs_cli::run(["extremum".to_string(), "--json".to_string()]);
    verdict(
        "usage",
        out.exit_code == 2 && out.stderr.contains("extremum.usage"),
        &out.stderr,
    );
}
