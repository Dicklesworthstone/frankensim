//! The `motor_start` block of `frankensim acnet` (FE bead B-W2-GEN.3): the
//! receipt of a start on a generator, once from the EMF behind `X'd` and once
//! from a datasheet curve that is deeper; the network the other outputs are of;
//! and each refusal with its code. fs-acnet's own suite (`tests/motor_start.rs`)
//! holds the closed forms.

use std::path::PathBuf;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-motor-start\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

const HOLD: &str = r#""voltage_hold":{"voltage_tol_v":1e-9,"max_solves":20}"#;
/// A 100 kVA machine at 480 V, 2.304 ohm per unit, and a motor at standstill
/// behind a feeder.
const NETWORK: &str = r#"{"id":"g","kind":"regulated_generator","lines":["a","b","c"],"neutral":"gnd","set_line_v":480,"rated_line_v":480,"z2_ohm":[0.01,0.3],"z0_ohm":[0.02,0.07],"derated":{"apparent_va":100000,"power_w":80000}},{"id":"fa","kind":"impedance","a":"a","b":"ma","z":[0.05,0.02]},{"id":"fb","kind":"impedance","a":"b","b":"mb","z":[0.05,0.02]},{"id":"fc","kind":"impedance","a":"c","b":"mc","z":[0.05,0.02]},{"id":"la","kind":"impedance","a":"a","b":"gnd","z":[4,3]},{"id":"lb","kind":"impedance","a":"b","b":"gnd","z":[4,3]},{"id":"lc","kind":"impedance","a":"c","b":"gnd","z":[4,3]},{"id":"m","kind":"induction_motor","lines":["ma","mb","mc"],"stator_ohm":[0.4,0.5],"magnetizing_ohm":[0,19],"rotor_ohm":[0.28,0.8],"slip":1}"#;
/// The dip at the motor by hand: an EMF behind 0.43776 ohm.
const MOTOR_DIP: f64 = 0.229_255_123;

fn block(curve: &str, more: &str) -> String {
    format!(
        r#""motor_start":{{"datasheet":{{"rated_va":100000,"rated_line_v":480,"frequency_hz":60,"pole_pairs":2,"xd_pu":2.9,"xd_transient_pu":0.19,"xd_subtransient_pu":0.12,"xq_pu":1.7,"xq_subtransient_pu":0.15,"td_transient_s":0.1,"td_subtransient_s":0.01,"tq_subtransient_s":0.012,"inertia_kg_m2":1.5,"excitation":"shunt"{curve}}},"starting":["m"],"elements":["la"],"reactance":"transient"{more}}}"#
    )
}

fn run(name: &str, elements: &str, blocks: &[&str]) -> fs_cli::CommandOutput {
    let body = format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
"convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
"reference":"gnd","nodes":["gnd","a","b","c","ma","mb","mc"],
"elements":[{elements}],{}}}"#,
        blocks.join(",")
    );
    let path =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("acnet_motor_start_{name}.json"));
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

/// The number after `"key":` in `text`.
fn number(text: &str, key: &str) -> f64 {
    let rest = after(text, &format!("\"{key}\":"));
    let end = rest.find([',', '}', ']']).expect("a number's end");
    rest[..end].parse().expect("a number")
}

/// The magnitude of the `[re, im]` after `key` in `text`.
fn magnitude(text: &str, key: &str) -> f64 {
    let rest = after(text, key).trim_start_matches('[');
    let pair = &rest[..rest.find(']').expect("a pair's end")];
    let (re, im) = pair.split_once(',').expect("a pair");
    let number = |s: &str| s.parse::<f64>().expect("a number");
    number(re).hypot(number(im))
}

#[test]
fn the_receipt_gives_the_dip_and_what_governs_it() {
    let r = run("emf", NETWORK, &[HOLD, &block("", "")]);
    verdict("emf/exit", r.exit_code == 0, &r.stderr);
    let start = after(&r.stdout, "\"motor_start\":");
    let motor = number(after(start, "{\"element\":\"m\""), "dip");
    verdict(
        "emf/dip",
        (motor - MOTOR_DIP).abs() < 1e-8,
        &format!("{motor} against {MOTOR_DIP}"),
    );
    verdict(
        "emf/basis",
        start.contains(r#""governs":"internal_emf""#)
            && start.contains(r#""curve_dip":null"#)
            && start.contains(r#""starting":["m"]"#),
        &start[..start.len().min(300)],
    );
    // The terminals held at 480 V would show the feeder's 2.8 % only.
    verdict(
        "emf/not-the-regulated-state",
        motor > 0.2,
        &format!("{motor}"),
    );
    // The node voltages are of the start: the watched load's own dip.
    let load = number(after(start, "{\"element\":\"la\""), "during_v");
    let node = number(after(&r.stdout, "\"node\":\"a\""), "magnitude");
    verdict(
        "emf/network",
        (load - node).abs() < 1e-6 && load < 230.0,
        &format!("{load} V and {node} V"),
    );

    let curve = r#","dip_curve":[[0,0],[100000,0.2],[400000,0.8]]"#;
    let r = run("curve", NETWORK, &[HOLD, &block(curve, "")]);
    let start = after(&r.stdout, "\"motor_start\":");
    let (emf, sheet) = (number(start, "emf_dip"), number(start, "curve_dip"));
    let kept = magnitude(
        after(start, "\"governs\":\"datasheet_dip_curve\",\"voltage_v\":"),
        "\"positive\":",
    );
    verdict(
        "curve/deeper",
        r.exit_code == 0
            && sheet > emf
            && (sheet - 0.321_920_426).abs() < 1e-8
            && (kept - 480.0 / 3f64.sqrt() * (1.0 - sheet)).abs() < 1e-6,
        &format!("{sheet} against {emf}, {kept} V"),
    );
}

#[test]
fn a_start_the_block_does_not_describe_is_refused() {
    let good = block("", "");
    let short = block(r#","dip_curve":[[0,0],[100000,0.2]]"#, "");
    let falling = block(r#","dip_curve":[[0,0.3],[400000,0.2]]"#, "");
    let shape = block(r#","dip_curve":[[0],[1,2]]"#, "");
    let nobody = good.replace("\"starting\":[\"m\"]", "\"starting\":[\"la\"]");
    let word = good.replace("\"transient\"", "\"steady\"");
    let running = NETWORK.replace("\"slip\":1}", "\"slip\":0.02}");
    let fault =
        r#""faults":[{"id":"f","branches":[{"id":"x","from":"a","to":"gnd","z_ohm":[0,0]}]}]"#;
    let cases: [(&str, &str, Vec<&str>, u8, &str); 9] = [
        (
            "short-curve",
            NETWORK,
            vec![HOLD, &short],
            4,
            "\"step_beyond_dip_curve\":{\"element\":\"g\",\"step_va\":1609",
        ),
        (
            "falling-curve",
            NETWORK,
            vec![HOLD, &falling],
            4,
            "acnet.bad_generator_datasheet",
        ),
        ("curve-shape", NETWORK, vec![HOLD, &shape], 3, "acnet.input"),
        (
            "not-a-motor",
            NETWORK,
            vec![HOLD, &nobody],
            4,
            "acnet.bad_motor_start",
        ),
        (
            "running",
            &running,
            vec![HOLD, &good],
            4,
            "acnet.bad_motor_start",
        ),
        ("word", NETWORK, vec![HOLD, &word], 3, "acnet.input"),
        ("no-hold", NETWORK, vec![&good], 3, "acnet.input"),
        // Without the block the regulated steady state does not answer.
        (
            "no-block",
            NETWORK,
            vec![HOLD],
            4,
            "acnet.bad_induction_motor",
        ),
        (
            "fault",
            NETWORK,
            vec![HOLD, &good, fault],
            4,
            "acnet.unsupported",
        ),
    ];
    for (case, elements, blocks, exit, text) in cases {
        let r = run(case, elements, &blocks);
        verdict(
            &format!("refused/{case}"),
            r.exit_code == exit && r.stderr.contains(text) && r.stdout.is_empty(),
            &format!("exit {}: {}", r.exit_code, r.stderr),
        );
    }
}
