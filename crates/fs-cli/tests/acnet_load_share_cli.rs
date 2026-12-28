//! The `load_share` block of `frankensim acnet` (FE bead B-W2-GEN.2): the
//! receipt of two generators on one bus against the numbers of their droops
//! worked by hand, and each refusal with its code. fs-acnet's own suite
//! (`tests/droop.rs`) holds the closed forms.

use std::path::PathBuf;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-load-share\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

const SHARE: &str =
    r#""load_share":{"voltage_tol_v":1e-7,"frequency_tol_hz":1e-8,"max_iterations":30}"#;
const HOLD: &str = r#""voltage_hold":{"voltage_tol_v":1e-9,"max_solves":20}"#;
const FIRST: &str = r#","droop":{"no_load_hz":61.8,"hz_per_w":3.75e-5,"v_per_var":3.2e-4}"#;
const SECOND: &str = r#","droop":{"no_load_hz":61.5,"hz_per_w":1.875e-5,"v_per_var":1.6e-4}"#;

/// A 480 V machine of 100 kVA and 80 kW.
fn generator(id: &str, droop: &str) -> String {
    format!(
        r#"{{"id":"{id}","kind":"regulated_generator","lines":["a","b","c"],"neutral":"gnd","set_line_v":480,"rated_line_v":480,"z2_ohm":[0.01,0.3],"z0_ohm":[0.02,0.07],"derated":{{"apparent_va":100000,"power_w":80000}}{droop}}}"#
    )
}

/// 1.8 + j0.9 ohm from each line to neutral, after `machines`.
fn network(machines: &[String]) -> String {
    let loads = ["a", "b", "c"].map(|l| {
        format!(r#"{{"id":"load-{l}","kind":"impedance","a":"{l}","b":"gnd","z":[1.8,0.9]}}"#)
    });
    [machines.join(","), loads.join(",")].join(",")
}

fn run(name: &str, elements: &str, blocks: &str) -> fs_cli::CommandOutput {
    let comma = if blocks.is_empty() { "" } else { "," };
    let body = format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
"convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
"reference":"gnd","nodes":["gnd","a","b","c"],
"elements":[{elements}]{comma}{blocks}}}"#
    );
    let path =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("acnet_load_share_{name}.json"));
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

#[test]
fn the_receipt_gives_each_machine_its_part_and_the_frequency() {
    let both = network(&[generator("g1", FIRST), generator("g2", SECOND)]);
    let r = run("both", &both, SHARE);
    verdict("both/exit", r.exit_code == 0, &r.stderr);
    let share = after(&r.stdout, "\"load_share\":");
    // By hand: 474.6595162926 V between lines and 60.3483241311 Hz.
    let near = |got: f64, want: f64| (got - want).abs() <= 1e-6 * want;
    let frequency = number(share, "frequency_hz");
    verdict(
        "both/frequency",
        near(frequency, 60.348_324_131),
        &format!("{frequency} Hz"),
    );
    for (id, power_w, reactive_var) in [
        ("g1", 38_711.356_5, 16_689.011_6),
        ("g2", 61_422.713_0, 33_378.023_2),
    ] {
        let part = after(share, &format!("{{\"id\":\"{id}\""));
        let load = after(part, "\"load\":");
        let got = (number(load, "power_w"), number(load, "reactive_var"));
        verdict(
            &format!("both/{id}"),
            near(got.0, power_w) && near(got.1, reactive_var),
            &format!("{got:?}"),
        );
    }
    verdict(
        "both/record",
        share.contains(r#""elements":["g2.a","g2.b","g2.c","g2.n"],"star":"g2.s""#)
            && share.contains("\"no_claim\":"),
        &share[..share.len().min(300)],
    );
}

#[test]
fn a_request_without_a_common_state_is_refused() {
    let both = network(&[generator("g1", FIRST), generator("g2", SECOND)]);
    let one_droop = network(&[generator("g1", FIRST), generator("g2", "")]);
    let alone = network(&[generator("g1", FIRST)]);
    let plain = network(&[generator("g1", "")]);
    let low = FIRST.replace("61.8", "61");
    let high = SECOND.replace("61.5", "61.9");
    let overloaded = network(&[generator("g1", &low), generator("g2", &high)]);
    let steps = SHARE.replace("\"max_iterations\":30", "\"max_iterations\":1");
    let and = |more: &str| format!("{SHARE},{more}");
    let fault =
        and(r#""faults":[{"id":"f","branches":[{"id":"x","from":"a","to":"gnd","z_ohm":[0,0]}]}]"#);
    let twice = and(HOLD);
    let typed = "unsupported_configuration(parallel_grid_forming_without_droop)";
    let cases = [
        ("no-droop", &one_droop, SHARE, 4, typed),
        ("no-droop-no-block", &one_droop, "", 4, typed),
        (
            "no-droop-code",
            &one_droop,
            SHARE,
            4,
            "acnet.unsupported_configuration",
        ),
        ("no-block", &both, "", 3, "acnet.input"),
        ("both-blocks", &both, twice.as_str(), 3, "acnet.input"),
        ("one-machine", &plain, SHARE, 3, "acnet.input"),
        ("droop-alone", &alone, HOLD, 3, "acnet.input"),
        ("fault", &both, fault.as_str(), 4, "acnet.unsupported"),
        (
            "limit",
            &overloaded,
            SHARE,
            4,
            "\"generator_limit_active\":{\"element\":\"g2\",\"limits\":[\"power\"],\"load_on_its_droop\"",
        ),
        (
            "steps",
            &both,
            steps.as_str(),
            4,
            "acnet.load_share_not_settled",
        ),
    ];
    for (case, elements, blocks, exit, text) in cases {
        let r = run(case, elements, blocks);
        verdict(
            &format!("refused/{case}"),
            r.exit_code == exit && r.stderr.contains(text) && r.stdout.is_empty(),
            &format!("exit {}: {}", r.exit_code, r.stderr),
        );
    }
}
