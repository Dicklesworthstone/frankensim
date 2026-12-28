//! The `sequence_source` element of `frankensim acnet` (FE bead
//! B-W1-STUDY-03): a line-to-neutral fault with a zero `Z0` beside the same
//! source with `Z0 = Z1`, whose receipt numbers are those of three separate
//! Thevenin sources; what the receipt lists for it; and each refusal with its
//! code. fs-acnet's own suite (`tests/sequence_source.rs`) holds the
//! sequence formulas.

use std::path::PathBuf;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-sequence-source\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn run(name: &str, elements: &str) -> fs_cli::CommandOutput {
    let body = format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
"convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
"reference":"gnd","nodes":["gnd","a","b","c"],
"elements":[{elements},
  {{"id":"load","kind":"impedance","a":"a","b":"gnd","z":[10,0]}}],
"faults":[{{"id":"f","branches":[{{"id":"bolt","from":"a","to":"gnd"}}]}}]}}"#
    );
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("acnet_sequence_source_{name}.json"));
    std::fs::write(&path, body).unwrap();
    fs_cli::run([
        "acnet".to_string(),
        path.display().to_string(),
        "--json".to_string(),
    ])
}

const EMFS: [&str; 3] = [
    "[120,0]",
    "[-60,-103.92304845413264]",
    "[-60,103.92304845413264]",
];

/// The source with one field changed.
fn source(change: (&str, &str)) -> String {
    let emfs = format!("[{}]", EMFS.join(","));
    let fields = [
        ("id", "\"util\""),
        ("kind", "\"sequence_source\""),
        ("lines", r#"["a","b","c"]"#),
        ("neutral", "\"gnd\""),
        ("emf_v", emfs.as_str()),
        ("z1_ohm", "[0.004,0.012]"),
        ("z2_ohm", "[0.004,0.012]"),
        ("z0_ohm", "[0,0]"),
    ];
    let fields: Vec<String> = fields
        .iter()
        .map(|(key, value)| {
            let value = if *key == change.0 { change.1 } else { value };
            format!("\"{key}\":{value}")
        })
        .collect();
    format!("{{{}}}", fields.join(","))
}

/// The magnitude of the current into the fault's branch at its `from`.
fn fault_current(receipt: &str) -> f64 {
    let faults = &receipt[receipt.find("\"faults\":").expect("faults")..];
    let bolt = &faults[faults.find("\"id\":\"bolt\"").expect("the branch")..];
    let open = bolt.find("[[").expect("currents") + 2;
    let pair = &bolt[open..open + bolt[open..].find(']').expect("a pair's end")];
    let (re, im) = pair.split_once(',').expect("a pair");
    re.parse::<f64>()
        .expect("a number")
        .hypot(im.parse().expect("a number"))
}

#[test]
fn a_fault_reads_the_stated_zero_sequence_impedance() {
    let zero = run("zero", &source(("", "")));
    let equal = run("equal", &source(("z0_ohm", "[0.004,0.012]")));
    verdict(
        "exit",
        zero.exit_code == 0 && equal.exit_code == 0,
        &format!("{} {}", zero.stderr, equal.stderr),
    );
    let three_phase = 120.0 / 0.004_f64.hypot(0.012);
    let ratio = |receipt: &str| fault_current(receipt) / three_phase;
    let (at_zero, at_equal) = (ratio(&zero.stdout), ratio(&equal.stdout));
    verdict(
        "ratio",
        (at_zero - 1.5).abs() < 1e-9 && (at_equal - 1.0).abs() < 1e-9,
        &format!("{at_zero} {at_equal}"),
    );
    verdict(
        "receipt",
        zero.stdout.contains(
            r#""sequence_sources":[{"id":"util","elements":["util.a","util.b","util.c","util.n"],"star":"util.s","#,
        ) && zero.stdout.contains(r#""node":"util.s""#)
            && zero.stdout.contains(r#""id":"util.n""#)
            && equal
                .stdout
                .contains(r#""elements":["util.a","util.b","util.c"],"star":null,"#),
        &zero.stdout,
    );
}

/// With `Z0 = Z1` the network is three separate Thevenin sources, and the
/// receipt differs from theirs by the added array only.
#[test]
fn an_equal_z0_is_three_separate_sources() {
    let equal = run("same", &source(("z0_ohm", "[0.004,0.012]"))).stdout;
    let separate: Vec<String> = ["a", "b", "c"]
        .iter()
        .zip(EMFS)
        .map(|(line, emf)| {
            format!(
                r#"{{"id":"util.{line}","kind":"thevenin_source","pos":"{line}","neg":"gnd","emf":{emf},"z":[0.004,0.012]}}"#
            )
        })
        .collect();
    let separate = run("separate", &separate.join(",")).stdout;
    let start = equal.find("\"sequence_sources\":[").expect("the array");
    let end = start + equal[start..].find("}],").expect("its end") + "}],".len();
    verdict(
        "separate",
        !separate.contains("sequence_sources")
            && format!("{}{}", &equal[..start], &equal[end..]) == separate,
        &equal[start..end],
    );
}

#[test]
fn a_malformed_source_is_refused_with_its_code() {
    let cases = [
        (
            "z2",
            ("z2_ohm", "[0.004,0.03]"),
            "acnet.bad_sequence_source",
            4,
        ),
        ("z1", ("z1_ohm", "[0,0]"), "acnet.bad_sequence_source", 4),
        ("r0", ("z0_ohm", "[-1,0]"), "acnet.bad_sequence_source", 4),
        ("two_lines", ("lines", r#"["a","b"]"#), "acnet.input", 3),
        ("two_emfs", ("emf_v", "[[120,0],[0,120]]"), "acnet.input", 3),
        ("not_a_number", ("z0_ohm", "null"), "acnet.input", 3),
        (
            "no_such_line",
            ("lines", r#"["a","b","d"]"#),
            "acnet.unknown_node",
            4,
        ),
    ];
    for (case, change, code, exit) in cases {
        let got = run(case, &source(change));
        verdict(
            case,
            got.exit_code == exit && got.stderr.contains(code) && got.stdout.is_empty(),
            &format!("{} {}", got.exit_code, got.stderr),
        );
    }
    // Nothing stands in for a missing impedance.
    let missing = source(("", "")).replace(",\"z0_ohm\":[0,0]", "");
    let got = run("missing", &missing);
    verdict(
        "missing",
        got.exit_code == 3 && got.stderr.contains("missing required field z0_ohm"),
        &got.stderr,
    );
}
