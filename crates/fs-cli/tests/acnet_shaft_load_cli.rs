//! An `induction_motor` that states `converted_w`, and the `shaft_loads` block
//! of `frankensim acnet` (FE fe-ld65): the solved slip in both places of the
//! receipt, the same network with that slip stated, and each refusal with its
//! code. fs-acnet's own suite (`tests/shaft_load.rs`) holds the slip values.

use std::path::PathBuf;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-shaft-load\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn run(name: &str, body: &str) -> fs_cli::CommandOutput {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("acnet_shaft_{name}.json"));
    std::fs::write(&path, body).unwrap();
    let path = path.display().to_string();
    fs_cli::run(["acnet".to_string(), path, "--json".to_string()])
}

/// A 208 V supply behind a feeder and one motor whose last field is `state`.
fn request(state: &str, tail: &str) -> String {
    let v = 208.0 / 3f64.sqrt();
    let (re, im) = (-0.5 * v, v * 3f64.sqrt() / 2.0);
    let source = |id: &str, node: &str, emf: [f64; 2]| {
        format!(
            r#"{{"id":"{id}","kind":"thevenin_source","pos":"{node}","neg":"gnd","emf":{emf:?},"z":[0.25,0.05]}}"#
        )
    };
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd","a","b","c"],
  "elements":[{},{},{},
    {{"id":"m","kind":"induction_motor","lines":["a","b","c"],"stator_ohm":[0.407,0.528],"magnetizing_ohm":[0,19.1],"rotor_ohm":[0.283,0.792]{state}}}
  ]{tail}}}"#,
        source("va", "a", [v, 0.0]),
        source("vb", "b", [re, -im]),
        source("vc", "c", [re, im]),
    )
}

const LOADED: &str = r#","converted_w":3822"#;
const BLOCK: &str = r#","shaft_loads":{"power_tol_w":1e-6,"max_solves":100}"#;

/// The text of the number after the first `key` in `text`.
fn number_after<'a>(text: &'a str, key: &str) -> &'a str {
    let at = text.find(key).expect("key present") + key.len();
    let tail = &text[at..];
    &tail[..tail.find([',', '}']).expect("a number ends")]
}

#[test]
fn a_motor_that_states_its_load_reports_the_slip_that_carries_it() {
    let out = run("loaded", &request(LOADED, BLOCK));
    verdict("loaded/exit", out.exit_code == 0, &out.stderr);
    let block = &out.stdout[out.stdout.find("\"shaft_loads\":").expect("the block")..];
    let slip = number_after(block, "\"slip\":");
    let value: f64 = slip.parse().unwrap();
    verdict(
        "loaded/slip",
        (value - 0.032_097_938_945).abs() < 1e-9,
        slip,
    );
    let converted: f64 = number_after(block, "\"converted_w\":").parse().unwrap();
    verdict(
        "loaded/power",
        (converted - 3822.0).abs() <= 1e-6,
        &format!("{converted} W"),
    );
    // The motor's own row is of the network at that slip.
    let motors = &out.stdout[out.stdout.find("\"motors\":[{\"id\"").expect("the row")..];
    verdict(
        "loaded/same-slip",
        number_after(motors, "\"slip\":") == slip,
        slip,
    );
    // Both blocks read one solve, to the last digit.
    verdict(
        "loaded/same-power",
        number_after(motors, "\"converted_w\":") == number_after(block, "\"converted_w\":"),
        number_after(motors, "\"converted_w\":"),
    );
    // The same network with the slip stated solves the same, without the block.
    let stated = run("stated", &request(&format!(",\"slip\":{slip}"), ""));
    let voltages = |text: &str| {
        let at = text.find("\"node_voltages\":").expect("voltages");
        text[at..at + text[at..].find("\"elements\":").expect("elements")].to_string()
    };
    verdict(
        "stated/voltages",
        stated.exit_code == 0 && voltages(&stated.stdout) == voltages(&out.stdout),
        &stated.stderr,
    );
    verdict(
        "stated/no-block",
        !stated.stdout.contains("shaft_load"),
        "a stated slip adds nothing to the receipt",
    );
}

#[test]
fn requests_that_do_not_settle_one_slip_are_refused() {
    let nonlinear = r#","nonlinear":{"voltage_tol_v":1e-9,"power_tol_va":1e-6,"fixed_point_max_iterations":400,"anderson_depth":3,"newton_max_iterations":40}"#;
    for (case, state, tail, code) in [
        (
            "both",
            r#","slip":0.03,"converted_w":3822"#,
            BLOCK,
            "acnet.input",
        ),
        ("neither", "", "", "acnet.input"),
        ("no-block", LOADED, "", "acnet.input"),
        ("block-alone", r#","slip":0.03"#, BLOCK, "acnet.input"),
        (
            "negative",
            r#","converted_w":-1"#,
            BLOCK,
            "acnet.bad_shaft_load",
        ),
        (
            "tolerance",
            LOADED,
            r#","shaft_loads":{"power_tol_w":0,"max_solves":100}"#,
            "acnet.bad_shaft_load_controls",
        ),
        (
            "beyond",
            r#","converted_w":20000"#,
            BLOCK,
            "acnet.shaft_load_not_carried",
        ),
        (
            "too-few",
            LOADED,
            r#","shaft_loads":{"power_tol_w":1e-6,"max_solves":2}"#,
            "acnet.shaft_load_not_carried",
        ),
    ] {
        let out = run(case, &request(state, tail));
        verdict(
            case,
            out.exit_code != 0 && out.stderr.contains(&format!("\"{code}\"")),
            &out.stderr,
        );
    }
    let out = run("beyond-fields", &request(r#","converted_w":20000"#, BLOCK));
    verdict(
        "beyond/fields",
        out.stderr
            .contains(r#""shaft_load_not_carried":{"cause":"beyond_largest_power","element":"m""#),
        &out.stderr,
    );
    let tail = format!("{BLOCK}{nonlinear}");
    let out = run("nonlinear", &request(LOADED, &tail));
    verdict(
        "nonlinear/exit",
        out.exit_code == 0 && out.stdout.contains("\"shaft_loads\":{"),
        &out.stderr,
    );
}
