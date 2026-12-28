//! The `generator_fault` block of `frankensim acnet` (FE bead B-W2-GEN.2): a
//! fault's receipt with the regime, the representation and the currents over
//! time; what each excitation leaves; and each refusal with its code.
//! fs-acnet's own suite (`tests/generator_fault.rs`) holds the closed forms.

use std::path::PathBuf;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-generator-fault\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

/// A 100 kVA machine at 480 V, 2.304 ohm per unit.
const GENERATOR: &str = r#"{"id":"g","kind":"regulated_generator","lines":["a","b","c"],"neutral":"gnd","set_line_v":480,"rated_line_v":480,"z2_ohm":[0.009216,0.29952],"z0_ohm":[0.02304,0.06912],"derated":{"apparent_va":100000,"power_w":80000}}"#;
const FEEDER: &str = r#"{"id":"feeder","kind":"impedance","a":"a","b":"far","z":[0.05,0.01]},{"id":"load","kind":"impedance","a":"far","b":"gnd","z":[20,0]}"#;
const HOLD: &str = r#""voltage_hold":{"voltage_tol_v":1e-9,"max_solves":20}"#;
const FAULTS: &str = r#""faults":[{"id":"bus","branches":[{"id":"ab","from":"a","to":"b","z_ohm":[0,0]},{"id":"bc","from":"b","to":"c","z_ohm":[0,0]}]}]"#;

fn preparation(regime: &str) -> String {
    format!(
        r#""fault_preparation":{{"regime":"{regime}","prefault":"solved","loads":[],"motors":[],"controls":[]}}"#
    )
}

fn datasheet(excitation: &str) -> String {
    let sustained = if excitation == "shunt" {
        ""
    } else {
        r#","sustained":{"current_pu":3,"duration_s":10}"#
    };
    format!(
        r#""datasheet":{{"rated_va":100000,"rated_line_v":480,"frequency_hz":60,"pole_pairs":2,"xd_pu":2.9,"xd_transient_pu":0.19,"xd_subtransient_pu":0.12,"xq_pu":1.7,"xq_subtransient_pu":0.15,"td_transient_s":0.1,"td_subtransient_s":0.01,"tq_subtransient_s":0.012,"inertia_kg_m2":1.5,"excitation":"{excitation}"{sustained}}}"#
    )
}

fn block(excitation: &str, more: &str) -> String {
    format!(
        r#""generator_fault":{{{},"voltage_tol_v":1e-6,"times_s":[0,0.1,10,11],"elements":["feeder"]{more}}}"#,
        datasheet(excitation)
    )
}

fn run(name: &str, elements: &str, blocks: &[&str]) -> fs_cli::CommandOutput {
    let body = format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
"convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
"reference":"gnd","nodes":["gnd","a","b","c","far"],
"elements":[{elements}],{}}}"#,
        blocks.join(",")
    );
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("acnet_generator_fault_{name}.json"));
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

/// The magnitude of the `[re, im]` after `key` in `text`.
fn magnitude(text: &str, key: &str) -> f64 {
    let rest = after(text, key).trim_start_matches('[');
    let pair = &rest[..rest.find(']').expect("a pair's end")];
    let (re, im) = pair.split_once(',').expect("a pair");
    let number = |s: &str| s.parse::<f64>().expect("a number");
    number(re).hypot(number(im))
}

/// What the receipt says of the time `time`.
fn at<'a>(text: &'a str, time: &str) -> &'a str {
    let rest = after(text, &format!("\"time_s\":{time},"));
    &rest[..rest.find("\"time_s\"").unwrap_or(rest.len())]
}

#[test]
fn the_receipt_follows_the_current_from_the_first_cycle_to_the_last() {
    let r = run(
        "pmg",
        &[GENERATOR, FEEDER].join(","),
        &[
            HOLD,
            FAULTS,
            &preparation("time_delayed"),
            &block("PMG", r#","field":"excited""#),
        ],
    );
    verdict("pmg/exit", r.exit_code == 0, &r.stderr);
    let fault = after(&r.stdout, "\"faults\":[");
    verdict(
        "pmg/record",
        fault.starts_with(r#"{"id":"bus","method":"generator_fault","regime":"time_delayed""#)
            && fault.contains(r#""excitation":"PMG","field":"excited""#)
            && fault.contains(r#""basis":"datasheet_current""#)
            && fault.contains(r#""route":{"kind":"generator_decrement"}"#),
        &fault[..fault.len().min(400)],
    );
    // The machine carries a small load before, so its first current is a
    // little above the unloaded 1002.3 A; the last is three times rated.
    let line = r#""id":"g.a","currents_into_terminals":"#;
    let first = magnitude(at(fault, "0.0"), line);
    let last = magnitude(at(fault, "10.0"), line);
    let rated = 100e3 / (3f64.sqrt() * 480.0);
    verdict(
        "pmg/currents",
        first > 1002.3 && first < 1010.0 && (last - 3.0 * rated).abs() < 1e-6,
        &format!("{first} A at once, {last} A after ten seconds"),
    );
    let between = magnitude(at(fault, "0.1"), line);
    verdict(
        "pmg/between",
        between < first && between > last,
        &format!("{between} A after 0.1 s"),
    );
    let past = at(fault, "11.0");
    verdict(
        "pmg/past",
        past.starts_with(r#""known":false"#)
            && past.contains(r#"{"id":"feeder","currents_into_terminals":null}"#),
        &past[..past.len().min(200)],
    );
    // The steady state above the faults is the loaded network's.
    let steady = after(&r.stdout, "\"regulated_generator\":");
    verdict(
        "pmg/before",
        steady.contains("\"load\":"),
        &steady[..steady.len().min(200)],
    );
}

/// From no load and with its field held: `E / Xd''` at once, then the
/// datasheet's 0.01 s and 0.1 s down to `E / Xd`. fs-acnet's suite has the
/// same values, worked in a separate program.
#[test]
fn an_unloaded_machine_follows_its_datasheets_decrement() {
    let unloaded = FEEDER.split(",{\"id\":\"load\"").next();
    let elements = [GENERATOR, unloaded.expect("the feeder")].join(",");
    let held = block("PMG", r#","field":"held""#)
        .replace("[0,0.1,10,11]", "[0,0.016666666666666666,0.1,30]");
    for regime in ["time_delayed", "steady"] {
        let r = run(
            &format!("unloaded-{regime}"),
            &elements,
            &[HOLD, FAULTS, &preparation(regime), &held],
        );
        verdict(
            &format!("unloaded/{regime}/exit"),
            r.exit_code == 0,
            &r.stderr,
        );
        let fault = after(&r.stdout, "\"faults\":[");
        verdict(
            &format!("unloaded/{regime}/record"),
            fault.contains(&format!(
                r#""method":"generator_fault","regime":"{regime}""#
            )) && fault.contains(r#""rates_per_s":[10.0,100.0],"lasts_s":null"#),
            &fault[..fault.len().min(400)],
        );
        for (time, want) in [
            ("0.0", 1_002.344_217_343_1),
            ("0.016666666666666666", 611.989_546_811_3),
            ("0.1", 259.124_372_470_5),
            ("30.0", 480.0 / 3f64.sqrt() / (2.9 * 2.304)),
        ] {
            let got = magnitude(at(fault, time), r#""id":"g.a","currents_into_terminals":"#);
            verdict(
                &format!("unloaded/{regime}/{time}"),
                (got - want).abs() < 1e-6,
                &format!("{got} A against {want} A"),
            );
        }
    }
}

#[test]
fn a_shunt_machine_collapses_and_a_held_field_does_not() {
    let blocks = |excitation: &str, more: &str| {
        run(
            &format!("{excitation}-{}", more.len()),
            &[GENERATOR, FEEDER].join(","),
            &[
                HOLD,
                FAULTS,
                &preparation("steady"),
                &block(excitation, more),
            ],
        )
    };
    let shunt = blocks("shunt", r#","field":"excited""#);
    let line = r#""id":"g.a","currents_into_terminals":"#;
    let fault = after(&shunt.stdout, "\"faults\":[");
    let last = magnitude(at(fault, "10.0"), line);
    verdict(
        "shunt/collapse",
        shunt.exit_code == 0
            && fault.contains(r#""sustained":null,"basis":"shunt_collapse""#)
            && last < 1e-9,
        &format!("{last} A after ten seconds"),
    );
    let held = blocks("shunt", r#","field":"held""#);
    let fault = after(&held.stdout, "\"faults\":[");
    let last = magnitude(at(fault, "11.0"), line);
    let steady = 480.0 / 3f64.sqrt() / (2.9 * 2.304);
    verdict(
        "shunt/held",
        fault.contains(r#""basis":"prefault_field""#) && last >= steady && last < 1.3 * steady,
        &format!("{last} A against {steady} from no load"),
    );
}

#[test]
fn what_the_block_cannot_answer_is_refused() {
    let network = [GENERATOR, FEEDER].join(",");
    let excited = r#","field":"excited""#;
    let far =
        r#""faults":[{"id":"far","branches":[{"id":"f","from":"far","to":"gnd","z_ohm":[0,0]}]}]"#;
    let steady = preparation("steady");
    let good = block("shunt", excited);
    let other = good.replace("\"rated_line_v\":480", "\"rated_line_v\":208");
    let falling = good.replace("\"xd_pu\":2.9", "\"xd_pu\":0.1");
    let label = good.replace("\"shunt\"", "\"Shunt\"");
    let nowhere = good.replace("[\"feeder\"]", "[\"attic\"]");
    let held = block("shunt", r#","field":"held","shunt_field_ceiling_v":500"#);
    let without = FEEDER.replace("\"a\":\"a\"", "\"a\":\"gnd\"");
    let grid =
        r#"{"id":"u","kind":"thevenin_source","pos":"a","neg":"gnd","emf":[277,0],"z":[0.1,0]}"#;
    let ungenerated = [grid, &without].join(",");
    let cases: [(&str, &str, Vec<&str>, u8, &str); 9] = [
        (
            "ceiling",
            &network,
            vec![HOLD, far, &steady, &good],
            4,
            "acnet.missing_input",
        ),
        (
            "rating",
            &network,
            vec![HOLD, FAULTS, &steady, &other],
            4,
            "acnet.bad_generator_fault",
        ),
        (
            "datasheet",
            &network,
            vec![HOLD, FAULTS, &steady, &falling],
            4,
            "acnet.bad_generator_datasheet",
        ),
        (
            "label",
            &network,
            vec![HOLD, FAULTS, &steady, &label],
            3,
            "acnet.input",
        ),
        (
            "element",
            &network,
            vec![HOLD, FAULTS, &steady, &nowhere],
            3,
            "acnet.input",
        ),
        (
            "held-ceiling",
            &network,
            vec![HOLD, FAULTS, &steady, &held],
            3,
            "acnet.input",
        ),
        (
            "no-preparation",
            &network,
            vec![HOLD, FAULTS, &good],
            3,
            "acnet.input",
        ),
        (
            "no-generator",
            &ungenerated,
            vec![FAULTS, &steady, &good],
            3,
            "acnet.input",
        ),
        (
            "no-block",
            &network,
            vec![HOLD, FAULTS, &steady],
            4,
            "acnet.unsupported",
        ),
    ];
    for (case, elements, blocks, exit, code) in cases {
        let r = run(case, elements, &blocks);
        verdict(
            &format!("refused/{case}"),
            r.exit_code == exit && r.stderr.contains(code) && r.stdout.is_empty(),
            &format!("exit {}: {}", r.exit_code, r.stderr),
        );
    }
}
