//! `step_regulator` and the `regulation` block of `frankensim acnet` (FE bead
//! B-W1-ACNET-10): a receipt at the settled tap that is byte for byte the one
//! of a request stating that tap, but for `regulation`, faults included; a
//! tap at its limit; hunting and an exhausted limit as typed refusals; the
//! blocks it is refused with; and each malformed field. fs-acnet's own suite
//! (`tests/regulator.rs`) holds the oracles.

use std::path::PathBuf;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-regulator\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn run(name: &str, body: &str) -> fs_cli::CommandOutput {
    let path =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("acnet_regulator_{name}.json"));
    std::fs::write(&path, body).unwrap();
    fs_cli::run([
        "acnet".to_string(),
        path.display().to_string(),
        "--json".to_string(),
    ])
}

/// The number after `key` in `text`.
fn number_after(text: &str, key: &str) -> f64 {
    let tail = &text[text.find(key).expect("key present") + key.len()..];
    let end = tail
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E')))
        .unwrap_or(tail.len());
    tail[..end].parse().expect("number")
}

const FAULT: &str = r#","faults":[{"id":"f1","branches":[{"id":"bolt","from":"l","to":"gnd"}]}]"#;
const LOAD: &str = r#"{"id":"load","kind":"impedance","a":"l","b":"gnd","z":[30,12]}"#;

/// A source, a regulator at `tap`, `load`, and more blocks.
fn request(tap: i32, load: &str, tail: &str) -> String {
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd","s","l"],
  "elements":[
    {{"id":"src","kind":"thevenin_source","pos":"s","neg":"gnd","emf":[7200,0],"z":[0.5,2]}},
    {{"id":"reg","kind":"step_regulator","source":"s","load":"l","common":"gnd","ratio_per_step":0.00625,"tap":{tap},"z_ohm":[0.02,0.15]}},
    {load}
  ]{tail}}}"#
    )
}

fn regulation(setpoint: f64, bandwidth: f64, limit: usize) -> String {
    format!(
        r#","regulation":{{"regulators":[{{"element":"reg","tap_min":-16,"tap_max":16,"setpoint_v":{setpoint},"bandwidth_v":{bandwidth},"line_drop_ohm":[0,0]}}],"max_tap_changes":{limit}}}"#
    )
}

/// `text` without its `regulation` object.
fn without_regulation(text: &str) -> String {
    let start = text.find("\"regulation\":").expect("regulation");
    let len = text[start..].find("},").expect("its end") + 2;
    // The object holds one array of objects, so its end is the first `},`
    // after `no_claim`.
    let claim = text[start..].find("\"no_claim\":").expect("no_claim");
    let end = start + claim + text[start + claim..].find("},").expect("its end") + 2;
    assert!(end > start + len);
    format!("{}{}", &text[..start], &text[end..])
}

#[test]
fn the_receipt_is_the_one_of_the_settled_tap() {
    let settled = run(
        "settled",
        &request(
            0,
            LOAD,
            &format!("{FAULT}{}", regulation(7200.0, 110.0, 100)),
        ),
    );
    verdict("settled/exit", settled.exit_code == 0, &settled.stderr);
    let block = &settled.stdout[settled.stdout.find("\"regulation\":").expect("block")..];
    let tap = number_after(block, "\"tap\":");
    let relay = number_after(block, "\"relay_v\":");
    verdict(
        "settled/block",
        tap > 0.0
            && (relay - 7200.0).abs() <= 55.0
            && block.contains("\"tap_start\":0,")
            && block.contains("\"at_limit\":null,")
            && block.contains("\"in_band\":true}")
            && (number_after(block, "\"tap_changes\":") - tap).abs() < 0.5,
        block,
    );
    #[allow(clippy::cast_possible_truncation)]
    let stated = run("stated", &request(tap as i32, LOAD, FAULT));
    verdict(
        "settled/receipt-is-the-stated-taps",
        stated.exit_code == 0 && without_regulation(&settled.stdout) == stated.stdout,
        &stated.stdout,
    );
    let high = run("high", &request(0, LOAD, &regulation(9000.0, 110.0, 100)));
    verdict(
        "limit",
        high.exit_code == 0
            && high.stdout.contains("\"tap\":16,")
            && high.stdout.contains("\"at_limit\":\"tap_max\",")
            && high.stdout.contains("\"in_band\":false}"),
        &format!("{}{}", high.stdout, high.stderr),
    );
}

#[test]
fn a_nonlinear_load_settles_with_the_nonlinear_block() {
    let load = r#"{"id":"load","kind":"zip_load","a":"l","b":"gnd","v_ref_v":7200,"s_ref_va":[1400000,600000],"zip_p":[0,0,1],"zip_q":[0,0,1],"v_min_v":3000}"#;
    let solve = r#","nonlinear":{"voltage_tol_v":1e-7,"power_tol_va":1e-3,"fixed_point_max_iterations":400,"anderson_depth":3,"newton_max_iterations":40}"#;
    let out = run(
        "nonlinear",
        &request(
            0,
            load,
            &format!("{solve}{}", regulation(7200.0, 110.0, 100)),
        ),
    );
    verdict(
        "nonlinear",
        out.exit_code == 0
            && out.stdout.contains("\"in_band\":true}")
            && out.stdout.contains("\"nonlinear\":{"),
        &format!("{}{}", out.stdout, out.stderr),
    );
}

#[test]
fn taps_that_do_not_settle_are_typed_refusals() {
    // A band of 1 V, where one tap is some 40 V.
    let hunting = run("hunting", &request(0, LOAD, &regulation(7200.0, 1.0, 100)));
    verdict(
        "hunting",
        hunting.exit_code == 4
            && hunting.stdout.is_empty()
            && hunting
                .stderr
                .contains("\"code\":\"acnet.regulator_non_convergence\"")
            && hunting
                .stderr
                .contains("\"cause\":\"hunting\",\"taps\":[{\"element\":\"reg\",\"low\":"),
        &hunting.stderr,
    );
    let short = run("short", &request(0, LOAD, &regulation(7200.0, 110.0, 2)));
    verdict(
        "tap-change-limit",
        short.exit_code == 4
            && short
                .stderr
                .contains("\"cause\":\"tap_change_limit\",\"max_tap_changes\":2}"),
        &short.stderr,
    );
}

#[test]
fn refused_blocks_and_malformed_fields_are_named() {
    let subtransient = r#"{"id":"gen","kind":"subtransient_source","pos":"l","neg":"gnd","x_d_pp_pu":0.2,"base_kva":500,"base_v":7200}"#;
    let block = regulation(7200.0, 110.0, 100);
    let solve = r#","nonlinear":{"voltage_tol_v":1e-7,"power_tol_va":1e-3,"fixed_point_max_iterations":400,"anderson_depth":3,"newton_max_iterations":40}"#;
    let trace = r#","continuation":{"initial_step":0.1,"min_step":1e-6,"max_step":0.2,"max_steps":500,"nose_load_factor_tol":1e-6}"#;
    let cases = [
        (
            "subtransient",
            request(
                0,
                &format!("{LOAD},{subtransient}"),
                &format!("{FAULT}{block}"),
            ),
            4,
            "acnet.unsupported",
        ),
        (
            "continuation",
            request(0, LOAD, &format!("{solve}{trace}{block}")),
            4,
            "acnet.unsupported",
        ),
        (
            "no-line-drop",
            request(0, LOAD, &block.replace(r#","line_drop_ohm":[0,0]"#, "")),
            3,
            "line_drop_ohm",
        ),
        (
            "fractional-tap",
            request(
                0,
                LOAD,
                &block.replace(r#""tap_max":16"#, r#""tap_max":16.5"#),
            ),
            3,
            "tap_max must be an integer",
        ),
        (
            "no-regulators",
            request(
                0,
                LOAD,
                r#","regulation":{"regulators":[],"max_tap_changes":5}"#,
            ),
            3,
            "regulation.regulators",
        ),
        (
            "zero-limit",
            request(0, LOAD, &regulation(7200.0, 110.0, 0)),
            4,
            "acnet.bad_tap_change_limit",
        ),
        (
            "not-a-regulator",
            request(
                0,
                LOAD,
                &block.replace(r#""element":"reg""#, r#""element":"src""#),
            ),
            4,
            "acnet.bad_regulator_control",
        ),
        (
            "bad-element",
            request(0, LOAD, "").replace("0.00625", "0"),
            4,
            "acnet.bad_step_regulator",
        ),
    ];
    for (name, body, exit, text) in cases {
        let out = run(name, &body);
        verdict(
            name,
            out.exit_code == exit && out.stdout.is_empty() && out.stderr.contains(text),
            &format!("exit {} {}", out.exit_code, out.stderr),
        );
    }
}
