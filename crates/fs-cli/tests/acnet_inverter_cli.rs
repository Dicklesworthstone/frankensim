//! The inverter elements of `frankensim acnet` (FE bead B-W2-PV.2): the
//! receipt of an island below its limit; the demand and the limit above it,
//! with no voltage; an array's power behind both kinds; and each refusal with
//! its code. fs-acnet's own suite (`tests/inverter.rs`) holds the closed forms.

use std::path::PathBuf;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-inverter\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

/// 185 A for one second, as a home battery may state for motor starting.
fn battery(dc: &str) -> String {
    format!(
        r#"{{"id":"inv","kind":"grid_forming_inverter","system":"split_phase_3wire","lines":["l1","l2"],"neutral":"n","line_to_neutral_v":120,"continuous_a":48,"surge":[{{"current_a":185,"duration_s":1}}]{dc}}}"#
    )
}

fn across(id: &str, ohm: &str) -> String {
    format!(r#"{{"id":"{id}","kind":"impedance","a":"l1","b":"l2","z":{ohm}}}"#)
}

fn sun(setpoint: &str, dc: &str) -> String {
    format!(
        r#"{{"id":"pv","kind":"grid_following_inverter","pos":"l1","neg":"l2","setpoint_va":{setpoint},"current_limit_a":25{dc}}}"#
    )
}

const NONLINEAR: &str = r#""nonlinear":{"voltage_tol_v":1e-9,"power_tol_va":1e-6,"fixed_point_max_iterations":200,"anderson_depth":4,"newton_max_iterations":30}"#;

/// The illustrative sixty-cell module of the `pv-array` tests.
const CARD: &str = r#"{"id":"module-60","source":"illustrative sixty-cell module","license":"CC0-1.0",
    "cells_in_series":60,"reference":{"cell_temperature_k":298.15,"irradiance_w_m2":1000},
    "isc_a":9.8,"voc_v":40.2,"imp_a":9.3,"vmp_v":33.4,
    "alpha_isc_a_per_k":0.005,"beta_voc_v_per_k":-0.1165,"beta_voc_half_width_v_per_k":0.004,
    "band_gap_ev":1.121,"band_gap_relative_per_k":-2.677e-4,
    "validity":{"cell_temperature_k":[233.15,358.15],"irradiance_w_m2":[100,1300]}}"#;

/// One string of ten modules at the reference condition: 3106.2 W.
fn array(irradiance: &str) -> String {
    format!(
        r#","dc":{{"efficiency":0.96,"array":{{"card":{CARD},"modules_per_string":10,"strings":1,"cell_temperature_k":298.15,"irradiance_w_m2":{irradiance}}}}}"#
    )
}

/// A request, its exit code and what its diagnostic says.
type Case<'a> = (&'a str, Vec<String>, Vec<&'a str>, u8, &'a str);

fn run(name: &str, elements: &[String], blocks: &[&str]) -> fs_cli::CommandOutput {
    let body = format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
"convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
"reference":"n","nodes":["n","l1","l2"],
"elements":[{}]{}}}"#,
        elements.join(","),
        blocks.iter().fold(String::new(), |all, b| all + "," + b)
    );
    let path =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("acnet_inverter_{name}.json"));
    std::fs::write(&path, body).unwrap();
    fs_cli::run([
        "acnet".to_string(),
        path.display().to_string(),
        "--json".to_string(),
    ])
}

/// What follows `key` in `text`, from its first occurrence.
fn after<'a>(text: &'a str, key: &str) -> &'a str {
    let at = text.find(key).unwrap_or_else(|| panic!("{key} in {text}"));
    &text[at + key.len()..]
}

/// The number after `"key":` in `text`, the first of a pair.
fn number(text: &str, key: &str) -> f64 {
    let rest = after(text, &format!("\"{key}\":")).trim_start_matches('[');
    let end = rest.find([',', '}', ']']).expect("a number's end");
    rest[..end].parse().expect("a number")
}

/// Six ohms across 240 V: 40 A.
const RUNNING: &str = "[6,0]";
/// A locked rotor of 120 A.
const LOCKED: &str = "[0.8,1.8330302779823360]";

#[test]
fn below_the_limit_the_receipt_has_the_islands_voltages() {
    let r = run(
        "running",
        &[battery(""), across("load", RUNNING)],
        &[r#""island":{"duration_s":null}"#],
    );
    verdict("running/exit", r.exit_code == 0, &r.stderr);
    let island = after(&r.stdout, "\"island\":");
    verdict(
        "running/island",
        island.starts_with(r#"{"id":"inv","system":"split_phase_3wire","line_to_neutral_v":120"#)
            && (number(island, "demand_a") - 40.0).abs() < 1e-9
            && (number(island, "power_w") - 9_600.0).abs() < 1e-6
            && island.contains(r#""duration_s":null,"limit":{"current_a":48"#)
            && island.contains(r#""dc":null"#),
        &island[..island.len().min(500)],
    );
    let l2 = after(after(&r.stdout, "\"node_voltages\":"), "\"node\":\"l2\"");
    verdict(
        "running/voltage",
        (number(l2, "v") + 120.0).abs() < 1e-9,
        &l2[..l2.len().min(120)],
    );
    // The model, its conditions, and what the island's block does not say.
    let domain = r#""domain":{"model":"linear-phasor-nodal-v1","predicates":["convention.rms_plus_jwt","elements.linear_single_frequency","topology.every_node_connected","topology.no_floating_island","ideal.constraints_consistent"]"#;
    let claim = r#""no_claim":"the steady state of the island with the inverter's line voltages at their set values;"#;
    verdict(
        "running/domain",
        r.stdout.contains(domain) && island.contains(claim),
        &r.stdout,
    );
}

#[test]
fn a_start_beyond_the_figure_gives_the_demand_and_no_voltage() {
    let start = |name: &str, seconds: &str| {
        run(
            name,
            &[battery(""), across("motor", LOCKED)],
            &[&format!(r#""island":{{"duration_s":{seconds}}}"#)],
        )
    };
    let short = start("short", "0.8");
    let limit = after(&short.stdout, "\"limit\":");
    verdict(
        "start/short",
        short.exit_code == 0 && (number(limit, "current_a") - 185.0).abs() < 1e-12,
        &short.stderr,
    );
    let long = start("long", "3");
    let found = after(&long.stderr, "\"source_current_limit_exceeded\":");
    verdict(
        "start/long",
        long.exit_code == 4
            && long.stdout.is_empty()
            && long.stderr.contains("acnet.source_current_limit_exceeded")
            && found.starts_with(r#"{"source":"inv","demand_a":"#)
            && (number(found, "demand_a") - 120.0).abs() < 1e-9
            && (number(found, "limit_a") - 48.0).abs() < 1e-12
            && found.contains(r#""limit_duration_s":null"#)
            && (number(found, "duration_s") - 3.0).abs() < 1e-12
            && !long.stderr.contains("node_voltages"),
        &long.stderr,
    );
}

#[test]
fn an_arrays_power_stands_behind_either_kind() {
    // The array has 2981.952 W for the terminals.
    let has = 0.96 * 10.0 * 33.4 * 9.3;
    let r = run(
        "sun",
        &[
            battery(""),
            across("load", RUNNING),
            sun("[4000,0]", &array("1000")),
        ],
        &[r#""island":{"duration_s":null}"#, NONLINEAR],
    );
    verdict("sun/exit", r.exit_code == 0, &r.stderr);
    let pv = after(&r.stdout, "\"grid_following_inverters\":");
    verdict(
        "sun/limits",
        pv.starts_with(r#"[{"id":"pv","limits":["dc_power"],"setpoint_va":[4000"#)
            && (number(pv, "power_va") - has).abs() < 1e-2
            && pv.contains(r#""card":{"id":"module-60","source":"illustrative sixty-cell module","license":"CC0-1.0"}"#),
        &pv[..pv.len().min(500)],
    );
    let island = after(&r.stdout, "\"island\":");
    verdict(
        "sun/battery",
        (number(island, "power_w") - (9_600.0 - has)).abs() < 1e-2,
        &island[..island.len().min(300)],
    );
    // The setpoint below what the array has, and the current below its limit.
    let r = run(
        "spare",
        &[
            battery(""),
            across("load", RUNNING),
            sun("[2400,0]", &array("1000")),
        ],
        &[r#""island":{"duration_s":null}"#, NONLINEAR],
    );
    verdict(
        "sun/spare",
        r.exit_code == 0 && r.stdout.contains(r#""id":"pv","limits":[],"#),
        &r.stderr,
    );
    // 9.6 kW of load on a battery inverter that has only the array behind it.
    let r = run(
        "short-of-sun",
        &[battery(&array("1000")), across("load", RUNNING)],
        &[r#""island":{"duration_s":null}"#],
    );
    let found = after(&r.stderr, "\"source_power_exceeded\":");
    verdict(
        "sun/short",
        r.exit_code == 4
            && r.stderr.contains("acnet.source_power_exceeded")
            && (number(found, "demand_w") - 9_600.0).abs() < 1e-6
            && (number(found, "available_w") - has).abs() < 1e-2,
        &r.stderr,
    );
    // Dusk is outside the card's box.
    let r = run(
        "dusk",
        &[battery(&array("20")), across("load", RUNNING)],
        &[r#""island":{"duration_s":null}"#],
    );
    verdict(
        "sun/dusk",
        r.exit_code == 4 && r.stderr.contains("card_out_of_validity"),
        &r.stderr,
    );
}

/// Across 240 V, 7 kW asks 29.2 A of an inverter that gives 25 A, and 4.8 kW
/// asks 20 A. The battery carries the rest of the load's 40 A.
#[test]
fn a_following_inverter_delivers_its_limit_and_says_so() {
    for (name, setpoint, limits, amperes) in [
        ("limited", "[7000,0]", r#"["current"]"#, 25.0),
        ("free", "[4800,0]", "[]", 20.0),
    ] {
        let r = run(
            name,
            &[battery(""), across("load", RUNNING), sun(setpoint, "")],
            &[r#""island":{"duration_s":null}"#, NONLINEAR],
        );
        verdict(&format!("{name}/exit"), r.exit_code == 0, &r.stderr);
        let pv = after(&r.stdout, "\"grid_following_inverters\":");
        let rest = number(after(&r.stdout, "\"island\":"), "demand_a");
        verdict(
            &format!("{name}/currents"),
            pv.starts_with(&format!(r#"[{{"id":"pv","limits":{limits},"#))
                && (number(pv, "current") - amperes).abs() < 1e-6
                && (rest - (40.0 - amperes)).abs() < 1e-6,
            &pv[..pv.len().min(500)],
        );
    }
}

#[test]
fn what_the_verb_cannot_read_or_solve_is_refused() {
    let load = across("load", RUNNING);
    let island = r#""island":{"duration_s":null}"#;
    let stated = |dc: &str| format!(r#","dc":{{"efficiency":0.96{dc}}}"#);
    let second = battery("").replace("\"inv\"", "\"other\"");
    let unknown = battery("").replace("split_phase_3wire", "delta");
    let one_line = battery("").replace(r#"["l1","l2"]"#, r#"["l1"]"#);
    let grid =
        r#"{"id":"grid","kind":"thevenin_source","pos":"l1","neg":"n","emf":[120,0],"z":[0.01,0]}"#;
    let cases: [Case; 11] = [
        ("no-block", vec![battery("")], vec![], 3, "acnet.input"),
        (
            "no-inverter",
            vec![load.clone()],
            vec![island],
            3,
            "acnet.input",
        ),
        ("system", vec![unknown], vec![island], 3, "acnet.input"),
        (
            "two-powers",
            vec![battery(&stated(r#","available_w":1,"array":{}"#))],
            vec![island],
            3,
            "acnet.input",
        ),
        (
            "no-power",
            vec![battery(&stated(""))],
            vec![island],
            3,
            "acnet.input",
        ),
        (
            "one-line",
            vec![one_line],
            vec![island],
            4,
            "acnet.bad_inverter",
        ),
        (
            "second",
            vec![battery(""), second],
            vec![island],
            4,
            "unsupported_configuration(parallel_grid_forming_without_droop)",
        ),
        (
            "grid",
            vec![battery(""), load.clone(), grid.to_string()],
            vec![island],
            4,
            "acnet.bad_inverter",
        ),
        (
            "faults",
            vec![battery(""), load.clone()],
            vec![island, r#""faults":[]"#],
            4,
            "acnet.unsupported",
        ),
        (
            "thermal",
            vec![battery(""), load.clone()],
            vec![island, r#""thermal":{}"#],
            4,
            "acnet.unsupported",
        ),
        (
            "not-nonlinear",
            vec![battery(""), load, sun("[1000,0]", "")],
            vec![island],
            3,
            "acnet.input",
        ),
    ];
    for (case, elements, blocks, exit, code) in cases {
        let r = run(case, &elements, &blocks);
        verdict(
            &format!("refused/{case}"),
            r.exit_code == exit && r.stderr.contains(code) && r.stdout.is_empty(),
            &format!("exit {}: {}", r.exit_code, r.stderr),
        );
    }
}
