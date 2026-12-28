//! An `induction_motor` in the `fault_preparation` block of `frankensim acnet`
//! (FE B-W1-STUDY-03): the fault current with the motor's contribution against
//! a closed form computed here, its record, `xr` of the prepared network, a
//! motor left out, and each refusal with its code. fs-acnet's own suite
//! (`tests/motor_fault.rs`) holds the circuit cases.

use std::path::PathBuf;

use fs_math::c64::C64;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-motor-fault\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn run(name: &str, body: &str) -> fs_cli::CommandOutput {
    let path =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("acnet_motor_fault_{name}.json"));
    std::fs::write(&path, body).unwrap();
    let path = path.display().to_string();
    fs_cli::run(["acnet".to_string(), path, "--json".to_string()])
}

/// The `[re, im]` after the first `key` that follows `from` in `text`.
fn complex_after(text: &str, from: &str, key: &str) -> C64 {
    let start = text.find(from).expect("the section");
    let tail = &text[start..];
    let at = tail.find(key).expect("the key") + key.len();
    let body = &tail[at + 1..at + tail[at..].find(']').expect("a pair")];
    let mut parts = body.split(',').map(|n| n.parse().expect("a number"));
    C64::new(parts.next().expect("re"), parts.next().expect("im"))
}

const DERIVED: &str = r#"{"element":"m","impedance":"constant_rotor_flux"}"#;
const OMITTED: &str = r#"{"element":"m","representation":"omitted"}"#;

/// A 208 V supply behind 0.02 + j0.05 ohm in each line, one motor, and a
/// bolted three-phase fault at its terminals.
fn request(regime: &str, loads: &str, motors: &str, tail: &str) -> String {
    let v = 208.0 / 3.0_f64.sqrt();
    let h = v * 3.0_f64.sqrt() / 2.0;
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd","a","b","c"],
  "elements":[
    {{"id":"va","kind":"thevenin_source","pos":"a","neg":"gnd","emf":[{v:?},0],"z":[0.02,0.05]}},
    {{"id":"vb","kind":"thevenin_source","pos":"b","neg":"gnd","emf":[{:?},{:?}],"z":[0.02,0.05]}},
    {{"id":"vc","kind":"thevenin_source","pos":"c","neg":"gnd","emf":[{:?},{h:?}],"z":[0.02,0.05]}},
    {{"id":"m","kind":"induction_motor","lines":["a","b","c"],"stator_ohm":[0.3,0.5],"magnetizing_ohm":[0,12],"rotor_ohm":[0.25,0.5],"slip":0.03}}
  ],
  "faults":[{{"id":"f","branches":[{{"id":"fa","from":"a","to":"gnd"}},{{"id":"fb","from":"b","to":"gnd"}},{{"id":"fc","from":"c","to":"gnd"}}]}}],
  "fault_preparation":{{"regime":"{regime}","prefault":"no_load","loads":[{loads}],"motors":[{motors}],"controls":[]}}{tail}}}"#,
        -v / 2.0,
        -h,
        -v / 2.0,
    )
}

#[test]
fn the_fault_current_holds_the_motors_contribution() {
    let v = C64::new(208.0 / 3.0_f64.sqrt(), 0.0);
    let line = C64::new(0.02, 0.05);
    let (m, x2) = (C64::new(0.0, 12.0), C64::new(0.0, 0.5));
    let z = C64::new(0.3, 0.5) + m * x2 / (m + x2);
    let key = "\"currents_into_terminals\":[";

    let xr = r#","xr":[{"id":"x","at":["a","b"]}]"#;
    let out = run("fed", &request("first_cycle", "", DERIVED, xr));
    verdict("fed/exit", out.exit_code == 0, &out.stderr);
    let total = complex_after(&out.stdout, "\"faults\":[", key);
    let expected = v / line + v / z;
    verdict(
        "fed/current",
        (total - expected).abs() < 1e-9 * expected.abs(),
        &format!("{total:?} vs {expected:?}"),
    );
    let stated = complex_after(&out.stdout, "\"subtransient_motor\"", "\"z_ohm\":");
    verdict(
        "fed/record",
        (stated - z).abs() < 1e-12
            && (out.stdout).contains(r#""star":"m.star","sources":["m.a","m.b","m.c"]"#)
            && out
                .stdout
                .contains("\"motors\":[{\"id\":\"m\",\"slip\":0.03,"),
        &format!("{stated:?} vs {z:?}"),
    );
    // Line to line, both phases in series: twice the line beside the motor.
    let seen = (line * z / (line + z)).scale(2.0);
    let read = complex_after(&out.stdout, "\"xr\":[", "\"z_ohm\":");
    verdict(
        "fed/xr",
        (read - seen).abs() < 1e-10,
        &format!("{read:?} vs {seen:?}"),
    );

    let number = format!(
        r#"{{"element":"m","z_subtransient_ohm":[{:?},{:?}]}}"#,
        z.re, z.im
    );
    let same = run("stated", &request("first_cycle", "", &number, xr));
    let twin = complex_after(&same.stdout, "\"faults\":[", key);
    verdict(
        "stated_is_derived",
        same.exit_code == 0 && (twin - total).abs() < 1e-9 * total.abs(),
        &same.stderr,
    );

    let out = run("omitted", &request("steady", OMITTED, "", ""));
    let alone = complex_after(&out.stdout, "\"faults\":[", key);
    verdict(
        "omitted",
        out.exit_code == 0 && (alone - v / line).abs() < 1e-9 * alone.abs(),
        &format!("{alone:?} {}", out.stderr),
    );
}

/// A motor that states its shaft load has its slip solved first; the fault then starts from that
/// state, as it does for the same motor with the solved slip written out.
#[test]
fn a_motor_that_states_its_load_is_solved_and_then_feeds_the_fault() {
    let ask = |name: &str, state: &str, tail: &str| {
        let body = request("first_cycle", "", DERIVED, tail)
            .replace("\"slip\":0.03", state)
            .replace("\"prefault\":\"no_load\"", "\"prefault\":\"solved\"");
        let out = run(name, &body);
        verdict(&format!("{name}/exit"), out.exit_code == 0, &out.stderr);
        out.stdout
    };
    let block = r#","shaft_loads":{"power_tol_w":1e-6,"max_solves":100}"#;
    let loaded = ask("load", r#""converted_w":3000"#, block);
    let row = &loaded[loaded
        .find("\"motors\":[{\"id\":\"m\"")
        .expect("the motor's row")..];
    let at = row.find("\"slip\":").expect("its slip") + "\"slip\":".len();
    let slip = &row[at..at + row[at..].find(',').expect("the next field")];
    let solved: f64 = slip.parse().expect("a number");
    verdict("load/slip", solved > 0.0 && solved < 0.2, slip);
    verdict(
        "load/both-blocks",
        loaded.contains("\"shaft_loads\":{") && loaded.contains("\"subtransient_motor\""),
        "the solved load and the prepared motor in one receipt",
    );

    let key = "\"currents_into_terminals\":[";
    let stated = ask("slip", &format!("\"slip\":{slip}"), "");
    let other = ask("other", r#""slip":0.2"#, "");
    let current = |text: &str| complex_after(text, "\"faults\":[", key);
    let (a, b, c) = (current(&loaded), current(&stated), current(&other));
    verdict(
        "load/same-fault",
        (a - b).abs() < 1e-9 * a.abs() && (a - c).abs() > 1e-4 * a.abs(),
        &format!("{a:?}, {b:?}, at slip 0.2 {c:?}"),
    );
}

#[test]
fn refusals_name_what_is_missing() {
    let both = r#"{"element":"m","impedance":"constant_rotor_flux","z_subtransient_ohm":[0,1]}"#;
    let unknown = r#"{"element":"m","impedance":"locked_rotor"}"#;
    let source = r#"{"element":"va","impedance":"constant_rotor_flux"}"#;
    let kept = r#"{"element":"m","representation":"kept"}"#;
    let cases = [
        ("undeclared", "", "", 4, "acnet.missing_input"),
        ("neither", "", r#"{"element":"m"}"#, 3, "z_subtransient_ohm"),
        (
            "both",
            "",
            both,
            3,
            "one of z_subtransient_ohm and impedance",
        ),
        ("unknown", "", unknown, 3, "constant_rotor_flux"),
        ("no-circuit", "", source, 3, "is not an induction_motor"),
        ("kept", kept, "", 4, "acnet.bad_fault_preparation"),
    ];
    for (case, loads, motors, code, named) in cases {
        let out = run(case, &request("first_cycle", loads, motors, ""));
        let said = format!("{}{}", out.stdout, out.stderr);
        verdict(
            case,
            out.exit_code == code && said.contains(named) && !said.contains("\"faults\":["),
            &said,
        );
    }
    let out = run("later", &request("interrupting", "", DERIVED, ""));
    let said = format!("{}{}", out.stdout, out.stderr);
    verdict(
        "later-regime",
        out.exit_code == 4 && said.contains("decrement_data"),
        &said,
    );
}
