//! The `stall` block of `frankensim acnet` (FE bead B-W1-ACNET-04C): both
//! states of one motor against the closed divider, the running one byte for
//! byte the receipt without the block; a capacitor's path; a cascade; a
//! state with no equilibrium; and each refusal with its code. fs-acnet's own
//! suite (`tests/stall.rs`) holds the enumeration cases.

use std::path::PathBuf;
use std::process::Command;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-stall\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn write(name: &str, body: &str) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("acnet_stall_{name}.json"));
    std::fs::write(&path, body).unwrap();
    path
}

fn run(name: &str, body: &str) -> fs_cli::CommandOutput {
    let path = write(name, body).display().to_string();
    fs_cli::run(["acnet".to_string(), path, "--json".to_string()])
}

/// The number after the `nth` (from 0) `key` in `text`.
fn number_after(text: &str, key: &str, nth: usize) -> f64 {
    let (at, _) = text.match_indices(key).nth(nth).expect("key present");
    let tail = &text[at + key.len()..];
    let end = tail
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E')))
        .unwrap_or(tail.len());
    tail[..end].parse().expect("number")
}

const NONLINEAR: &str = r#","nonlinear":{"voltage_tol_v":1e-9,"power_tol_va":1e-6,"fixed_point_max_iterations":400,"anderson_depth":3,"newton_max_iterations":40}"#;

/// 240 V behind 1 + j0.3 ohm, and motor `m`: constant impedance while it
/// runs, 19.2 + j9.6 ohm. `more` is further elements, `tail` further blocks.
fn one_motor(more: &str, tail: &str) -> String {
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd","s","bus"],
  "elements":[
    {{"id":"vs","kind":"ideal_source","pos":"s","neg":"gnd","emf":[240,0]}},
    {{"id":"line","kind":"impedance","a":"s","b":"bus","z":[1,0.3]}},
    {{"id":"m","kind":"zip_load","a":"bus","b":"gnd","v_ref_v":240,"s_ref_va":[2400,1200],"zip_p":[1,0,0],"zip_q":[1,0,0],"v_min_v":100}}{more}
  ]{NONLINEAR}{tail}}}"#
    )
}

fn block(motors: &str) -> String {
    format!(r#","stall":{{"motors":[{motors}],"enumeration_cap":4}}"#)
}

const M: &str =
    r#"{"element":"m","stall_below_v":180,"reaccelerate_at_v":200,"locked_rotor_ohm":[2,2.5]}"#;

#[test]
fn one_motor_has_two_states() {
    let plain = run("plain", &one_motor("", ""));
    let with = run("two", &one_motor("", &block(M)));
    verdict(
        "two/exit",
        plain.exit_code == 0 && with.exit_code == 0,
        &format!("{} {}", plain.stderr, with.stderr),
    );
    let out = &with.stdout;
    let running = 240.0 * 19.2f64.hypot(9.6) / 20.2f64.hypot(9.9);
    let locked = 240.0 * 2f64.hypot(2.5) / 3f64.hypot(2.8);
    let volts = [0, 1].map(|k| number_after(out, "\"voltage_v\":", k));
    verdict(
        "two/voltages",
        (volts[0] - running).abs() < 1e-6 && (volts[1] - locked).abs() < 1e-6,
        &format!("{volts:?} against {running} and {locked}"),
    );
    verdict(
        "two/study",
        out.contains(
            r#""stall":{"path":{"kind":"bracket"},"enumeration_cap":4,"enumeration_closed":true,"solves":2,"least_stalled":0,"most_stalled":1,"states":[{"stalled":[],"#,
        ) && out.contains(r#"},{"stalled":["m"],"motors":[{"element":"m","stalled":true,"#)
            && out.contains(
                r#""unsolved":[],"stall_cascade_indicated":[],"stall_cascade_not_computed":[]},"no_claim":"#,
            ),
        out,
    );
    // The running state is the receipt without the block, field for field.
    let start = plain.stdout.find("\"node_voltages\":").expect("voltages");
    let end = plain
        .stdout
        .find("\"subtransient_sources\":")
        .expect("studies");
    let nonlinear = plain.stdout.find("\"nonlinear\":").expect("nonlinear");
    let claim = plain.stdout.find(",\"no_claim\":").expect("no_claim");
    let state = format!(
        "{}{}}}",
        &plain.stdout[start..end],
        &plain.stdout[nonlinear..claim]
    );
    verdict("two/running-state", out.contains(&state), &state);
    verdict(
        "two/no-top-level-state",
        !out[..out.find("\"stall\":").expect("stall")].contains("node_voltages"),
        "the network has no single steady state",
    );
    let path = write("binary", &one_motor("", &block(M)))
        .display()
        .to_string();
    let binary = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(["acnet", &path, "--json"])
        .output()
        .unwrap();
    verdict(
        "two/binary-parity",
        binary.status.code() == Some(0) && String::from_utf8_lossy(&binary.stdout) == *out,
        "bytewise",
    );
}

#[test]
fn a_capacitor_and_a_state_without_an_equilibrium_are_named() {
    let cap = r#",
    {"id":"cap","kind":"impedance","a":"bus","b":"gnd","z":[0,-60]}"#;
    let out = run("cap", &one_motor(cap, &block(M)));
    verdict(
        "cap/path",
        out.exit_code == 0
            && out.stdout.contains(
                r#""path":{"kind":"joint_enumeration","because":{"reason":"capacitance","element":"cap"}},"enumeration_cap":4,"enumeration_closed":true"#,
            ),
        &out.stdout,
    );
    // 60 kVA of constant power is past what the line can carry.
    let big = one_motor("", &block(M))
        .replace("[2400,1200]", "[60000,30000]")
        .replace("[1,0,0]", "[0,0,1]");
    let out = run("unsolved", &big);
    verdict(
        "unsolved",
        out.exit_code == 0
            && out.stdout.contains(
                r#""because":{"reason":"state_not_solved","stalled":[]}},"enumeration_cap":4,"enumeration_closed":false"#,
            )
            && out
                .stdout
                .contains(r#""unsolved":[{"stalled":[],"code":"acnet.non_convergence","message":"#)
            && out.stdout.contains(r#""stall_cascade_not_computed":["m"]"#),
        &out.stdout,
    );
}

#[test]
fn a_dragged_motor_is_named() {
    let body = r#"{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{"time_sign":"plus_j_omega_t","amplitude":"rms"},
  "reference":"gnd","nodes":["gnd","s","b1","b2"],
  "elements":[
    {"id":"vs","kind":"ideal_source","pos":"s","neg":"gnd","emf":[240,0]},
    {"id":"feeder","kind":"impedance","a":"s","b":"b1","z":[0.4,0.2]},
    {"id":"branch","kind":"impedance","a":"b1","b":"b2","z":[0.1,0.05]},
    {"id":"heater","kind":"impedance","a":"b2","b":"gnd","z":[57.6,0]},
    {"id":"a","kind":"zip_load","a":"b1","b":"gnd","v_ref_v":240,"s_ref_va":[3000,1500],"zip_p":[0.1,0,0.9],"zip_q":[0.1,0,0.9],"v_min_v":100},
    {"id":"b","kind":"zip_load","a":"b2","b":"gnd","v_ref_v":240,"s_ref_va":[1500,700],"zip_p":[0.1,0,0.9],"zip_q":[0.1,0,0.9],"v_min_v":100}
  ]"#;
    let motors = r#"{"element":"a","stall_below_v":190,"reaccelerate_at_v":215,"locked_rotor_ohm":[1.5,2]},
    {"element":"b","stall_below_v":203,"reaccelerate_at_v":222,"locked_rotor_ohm":[4,5]}"#;
    let out = run("cascade", &format!("{body}{NONLINEAR}{}}}", block(motors)));
    let found = r#""stall_cascade_indicated":[{"element":"b","voltage_before_v":"#;
    let volts = |key| number_after(&out.stdout, key, 0);
    verdict(
        "cascade",
        out.exit_code == 0
            && out.stdout.contains(found)
            && volts("\"voltage_before_v\":") >= 203.0
            && volts("\"voltage_after_v\":") < 203.0,
        &format!("{}{}", out.stderr, out.stdout),
    );
}

#[test]
fn refusals_name_their_codes() {
    let edit = |from: &str, to: &str| one_motor("", &block(&M.replace(from, to)));
    let beside = |tail: &str| one_motor("", &format!("{}{tail}", block(M)));
    let cases: [(&str, String, u8, &str); 8] = [
        (
            "no_controls",
            one_motor("", &block(M)).replace(NONLINEAR, ""),
            3,
            "acnet.input",
        ),
        (
            "unknown_field",
            edit("\"element\"", "\"id\""),
            3,
            "acnet.input",
        ),
        (
            "not_a_motor",
            edit("\"m\"", "\"line\""),
            4,
            "acnet.bad_stall_model",
        ),
        ("thresholds", edit("200", "180"), 4, "acnet.bad_stall_model"),
        ("below_v_min", edit("180", "90"), 4, "acnet.bad_stall_model"),
        (
            "no_cap",
            one_motor(
                "",
                &block(M).replace("\"enumeration_cap\":4", "\"enumeration_cap\":0"),
            ),
            4,
            "acnet.bad_nonlinear_controls",
        ),
        (
            "islands",
            beside(r#","islands":{}"#),
            4,
            "acnet.unsupported",
        ),
        (
            "unbalance",
            beside(r#","unbalance":[{"id":"u","lines":["s","bus","gnd"],"rotation":"abc"}]"#),
            4,
            "acnet.unsupported",
        ),
    ];
    for (name, body, exit_code, code) in cases {
        let out = run(name, &body);
        verdict(
            &format!("refused/{name}"),
            out.exit_code == exit_code && out.stdout.is_empty() && out.stderr.contains(code),
            &format!("{} {}", out.exit_code, out.stderr),
        );
    }
}

const TRACED: &str = r#","continuation":{"initial_step":0.01,"min_step":1e-9,"max_step":0.02,"max_steps":2000,"nose_load_factor_tol":1e-6}"#;

#[test]
fn a_continuation_block_names_the_branch_of_each_state() {
    let plain = run("untraced", &one_motor("", &block(M)));
    let with = run("traced", &one_motor("", &format!("{}{TRACED}", block(M))));
    let count = |text: &str, key: &str| text.matches(key).count();
    let named = r#""branch_id":"upper_voltage_continuation""#;
    verdict(
        "traced/branches",
        (plain.exit_code, with.exit_code) == (0, 0)
            && count(&plain.stdout, named) == 0
            && count(&with.stdout, named) == 2,
        &with.stderr,
    );
    let volts = |text: &str| [0, 1].map(|k| number_after(text, "\"voltage_v\":", k));
    let (before, after) = (volts(&plain.stdout), volts(&with.stdout));
    verdict(
        "traced/voltages",
        (0..2).all(|k| (before[k] - after[k]).abs() < 1e-6),
        &format!("{before:?} {after:?}"),
    );
    verdict(
        "traced/controls",
        with.stdout
            .contains(r#""stall_cascade_not_computed":[],"continuation":{"initial_step":0.01,"#)
            && !plain.stdout.contains("\"continuation\""),
        &with.stdout,
    );

    // The motor asks for ten times what the line can deliver: it has a state stalled only.
    let body = one_motor("", &format!("{}{TRACED}", block(M))).replace(
        r#""s_ref_va":[2400,1200],"zip_p":[1,0,0],"zip_q":[1,0,0]"#,
        r#""s_ref_va":[200000,0],"zip_p":[0,0,1],"zip_q":[0,0,1]"#,
    );
    let out = run("fold", &body);
    verdict(
        "traced/fold",
        out.exit_code == 0
            && out.stdout.contains(r#""states":[{"stalled":["m"],"#)
            && out.stdout.contains(
                r#""unsolved":[{"stalled":[],"code":"acnet.fold_before_demand","message":"#,
            ),
        &format!("{} {}", out.exit_code, out.stderr),
    );
}
