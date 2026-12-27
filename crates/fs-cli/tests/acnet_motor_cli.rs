//! The `induction_motor` element of `frankensim acnet` (FE bead
//! B-W1-ACNET-04C): a balanced and an unbalanced supply against values
//! computed apart from this code, a receipt without a motor unchanged, and
//! each refusal with its code. fs-acnet's own suite (`tests/motor.rs`) holds
//! the circuit cases.

use std::path::PathBuf;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-motor\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn run(name: &str, body: &str) -> fs_cli::CommandOutput {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("acnet_motor_{name}.json"));
    std::fs::write(&path, body).unwrap();
    let path = path.display().to_string();
    fs_cli::run(["acnet".to_string(), path, "--json".to_string()])
}

/// The two numbers of the `[re, im]` after `key` in `text`.
fn complex_after(text: &str, key: &str) -> [f64; 2] {
    let at = text.find(key).expect("key present") + key.len();
    let tail = &text[at..];
    let body = &tail[1..tail.find(']').expect("a pair")];
    let mut parts = body.split(',').map(|n| n.parse().expect("number"));
    [parts.next().expect("re"), parts.next().expect("im")]
}

const MOTOR: &str = r#",
    {"id":"m","kind":"induction_motor","lines":["a","b","c"],"stator_ohm":[0.641,1.106],"magnetizing_ohm":[0,26.3],"rotor_ohm":[0.332,0.464],"slip":0.022}"#;

/// Ideal sources of `emf` to `gnd` on lines a, b and c, and `more`.
fn supply(emf: [[f64; 2]; 3], more: &str, tail: &str) -> String {
    let [a, b, c] = emf;
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd","a","b","c"],
  "elements":[
    {{"id":"va","kind":"ideal_source","pos":"a","neg":"gnd","emf":{a:?}}},
    {{"id":"vb","kind":"ideal_source","pos":"b","neg":"gnd","emf":{b:?}}},
    {{"id":"vc","kind":"ideal_source","pos":"c","neg":"gnd","emf":{c:?}}}{more}
  ]{tail}}}"#
    )
}

/// The set of a positive-sequence voltage `v1` and a negative-sequence `v2`,
/// both in phase with line a.
fn set(v1: f64, v2: f64) -> [[f64; 2]; 3] {
    let h = 3f64.sqrt() / 2.0;
    let (sum, difference) = (v1 + v2, v1 - v2);
    [
        [sum, 0.0],
        [-0.5 * sum, -h * difference],
        [-0.5 * sum, h * difference],
    ]
}

#[test]
fn a_motor_reports_both_sequences() {
    let v1 = 460.0 / 3f64.sqrt();
    let out = run("balanced", &supply(set(v1, 0.0), MOTOR, ""));
    verdict("balanced/exit", out.exit_code == 0, &out.stderr);
    let [re, im] = complex_after(&out.stdout, "\"i_positive_a\":");
    let (size, angle) = (re.hypot(im), im.atan2(re).to_degrees());
    verdict(
        "balanced/current",
        (size - 18.891_948_545).abs() < 1e-7 && (angle + 33.682_609_643).abs() < 1e-7,
        &format!("{size} A at {angle} degrees"),
    );
    verdict(
        "balanced/shape",
        out.stdout.contains(r#""motors":[{"id":"m","slip":0.022,"#)
            && [
                "rotor_loss_positive_w",
                "rotor_loss_negative_w",
                "converted_w",
            ]
            .iter()
            .all(|key| out.stdout.contains(&format!("\"{key}\":"))),
        &out.stdout,
    );

    // 3 % negative sequence draws 24 % negative-sequence current: Z1 is
    // 8.000 times Z2 at this slip.
    let out = run("unbalanced", &supply(set(v1, 0.03 * v1), MOTOR, ""));
    let size = |key| {
        let [re, im] = complex_after(&out.stdout, key);
        re.hypot(im)
    };
    let ratio = size("\"i_negative_a\":") / size("\"i_positive_a\":");
    verdict(
        "unbalanced/ratio",
        (ratio - 0.240_003_082_3).abs() < 1e-9,
        &format!("{ratio}"),
    );

    let plain = run("plain", &supply(set(v1, 0.0), "", ""));
    verdict(
        "no-motor",
        plain.exit_code == 0 && !plain.stdout.contains("\"motors\""),
        &plain.stdout,
    );
}

#[test]
fn malformed_motors_and_fault_studies_are_refused() {
    let emf = set(265.6, 0.0);
    let fault = r#","faults":[{"id":"f","branches":[{"id":"b","from":"a","to":"gnd"}]}]"#;
    let xr = r#","xr":[{"id":"x","at":["a"]}]"#;
    let edited = |from: &str, to: &str| {
        assert_eq!(MOTOR.matches(from).count(), 1, "{from}");
        supply(emf, &MOTOR.replace(from, to), "")
    };
    let cases = [
        ("slip", edited("0.022", "0"), "acnet.bad_induction_motor"),
        (
            "rotor",
            edited("[0.332,0.464]", "[0,0.464]"),
            "acnet.bad_induction_motor",
        ),
        ("lines", edited(r#""c"]"#, r#""c","a"]"#), "3 node names"),
        ("no-slip", edited(r#","slip":0.022"#, ""), "slip"),
        ("extra", edited(r#""slip""#, r#""poles":4,"slip""#), "poles"),
        ("fault", supply(emf, MOTOR, fault), "feeds a fault"),
        ("xr", supply(emf, MOTOR, xr), "feeds a fault"),
    ];
    for (case, body, named) in cases {
        let out = run(case, &body);
        let said = format!("{}{}", out.stdout, out.stderr);
        verdict(
            case,
            out.exit_code != 0 && said.contains(named) && !said.contains("\"motors\":["),
            &said,
        );
    }
}
