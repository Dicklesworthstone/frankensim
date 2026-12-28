//! The `peak_multimode` block of `frankensim acnet` (FE bead B-W1-ACNET-14):
//! Counterexample E's factor through the request and receipt, beside a
//! receipt that is otherwise byte for byte the one without the block; the
//! prepared network's peak with its load's prefault current; a network
//! outside the domain and one over the state cap as exit-0 values; and each
//! malformed block. fs-acnet's own suite (`tests/multimode.rs`) holds the
//! oracles.

use std::path::PathBuf;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-multimode\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn run(name: &str, body: &str) -> fs_cli::CommandOutput {
    let path =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("acnet_multimode_{name}.json"));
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

const LIMITS: &str =
    r#","peak_multimode":{"max_states":16,"max_evaluations":100000,"relative_gap":1e-10}"#;
const FAULT: &str = r#","faults":[{"id":"f1","branches":[{"id":"bolt","from":"f","to":"gnd"}]}]"#;

/// Counterexample E's two sources at `f`, with more elements and blocks.
fn request(elements: &str, tail: &str) -> String {
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd","f"],
  "elements":[
    {{"id":"s1","kind":"thevenin_source","pos":"f","neg":"gnd","emf":[1,0],"z":[1,0.1]}},
    {{"id":"s2","kind":"thevenin_source","pos":"f","neg":"gnd","emf":[1,0],"z":[0.1,2]}}{elements}
  ]{tail}}}"#
    )
}

#[test]
fn counterexample_e_reaches_the_receipt() {
    let plain = run("plain", &request("", FAULT));
    let with = run("with", &request("", &format!("{FAULT}{LIMITS}")));
    verdict(
        "e/exit",
        plain.exit_code == 0 && with.exit_code == 0,
        &format!("{} {}", plain.stderr, with.stderr),
    );
    let start = with
        .stdout
        .find("\"peak_multimode\":")
        .expect("peak_multimode");
    let end = with.stdout.rfind("\"no_claim\":").expect("no_claim");
    verdict(
        "e/receipt-otherwise-unchanged",
        format!("{}{}", &with.stdout[..start], &with.stdout[end..]) == plain.stdout,
        &with.stdout,
    );
    let block = &with.stdout[start..end];
    let branch = &block[block.find("\"branches\":").expect("branches")..];
    verdict(
        "e/factor",
        (number_after(branch, "\"factor\":") - 1.381321159).abs() < 1e-8,
        branch,
    );
    let peak = number_after(branch, "\"peak_a\":");
    let bound = number_after(branch, "\"peak_bound_a\":");
    verdict(
        "e/bound",
        peak <= bound && bound <= peak * (1.0 + 2e-10),
        &format!("{peak} {bound}"),
    );
    verdict(
        "e/states-and-domain",
        block.contains("\"states\":2,")
            && block.contains("\"fault\":\"f1\"")
            && block.contains("no AC decrement"),
        block,
    );
}

/// A ZIP load held at its prefault impedance: the faults and their peaks are
/// of the prepared network, and the load's peak is its prefault crest.
#[test]
fn a_prepared_fault_starts_from_its_load_current() {
    let load = r#",
    {"id":"load","kind":"zip_load","a":"f","b":"gnd","v_ref_v":1,"s_ref_va":[0.1,0.05],
     "zip_p":[1,0,0],"zip_q":[1,0,0],"v_min_v":0.1}"#;
    let blocks = |representation: &str| {
        format!(
            r#"{FAULT}{LIMITS},"nonlinear":{{"voltage_tol_v":1e-10,"power_tol_va":1e-10,"fixed_point_max_iterations":50,
      "anderson_depth":3,"newton_max_iterations":20}},
    "fault_preparation":{{"regime":"first_cycle","prefault":"solved",
      "loads":[{{"element":"load","representation":"{representation}"}}],"motors":[],"controls":[]}}"#
        )
    };
    let out = run(
        "prepared",
        &request(load, &blocks("constant_impedance_at_prefault")),
    );
    verdict("prepared/exit", out.exit_code == 0, &out.stderr);
    let block = &out.stdout[out
        .stdout
        .find("\"peak_multimode\":")
        .expect("peak_multimode")..];
    let elements = &block[block.find("\"elements\":").expect("elements")..];
    let load_peak = &elements[elements.find("\"id\":\"load\"").expect("load")..];
    let (rms, peak) = (
        number_after(load_peak, "\"prefault_rms_a\":"),
        number_after(load_peak, "\"peak_a\":"),
    );
    verdict(
        "prepared/load-peaks-at-closing",
        rms > 0.05
            && (peak / (core::f64::consts::SQRT_2 * rms) - 1.0).abs() < 1e-12
            && number_after(load_peak, "\"time_s\":") == 0.0,
        &format!("{rms} {peak}"),
    );
    // Kept as its nonlinear law, the load puts the network outside.
    let kept = run("kept", &request(load, &blocks("kept")));
    verdict(
        "prepared/kept-load-is-outside",
        kept.exit_code == 0
            && kept.stdout.contains(
                r#"{"fault":"f1","not_computed":"method_out_of_range","cause":"nonlinear_load","element":"load","#,
            ),
        &format!("{} {}", kept.stderr, kept.stdout),
    );
}

#[test]
fn what_cannot_be_computed_is_a_value_and_names_its_cause() {
    let capacitor = r#",
    {"id":"cap","kind":"impedance","a":"f","b":"gnd","z":[0,-20]}"#;
    let out = run(
        "capacitor",
        &request(capacitor, &format!("{FAULT}{LIMITS}")),
    );
    verdict(
        "outside/capacitor",
        out.exit_code == 0
            && out.stdout.contains(
                r#""not_computed":"method_out_of_range","cause":"capacitive_reactance","element":"cap","#,
            ),
        &format!("{} {}", out.stderr, out.stdout),
    );
    let one = LIMITS.replace("\"max_states\":16", "\"max_states\":1");
    let out = run("states", &request("", &format!("{FAULT}{one}")));
    verdict(
        "outside/states",
        out.exit_code == 0
            && out.stdout.contains(
                r#""not_computed":"unavailable","cause":"state_count","element":null,"states":2,"limit":1"#,
            ),
        &format!("{} {}", out.stderr, out.stdout),
    );
}

#[test]
fn a_malformed_block_is_refused() {
    for (name, tail, code, exit) in [
        ("no-faults", LIMITS.to_string(), "acnet.input", 3),
        (
            "missing-gap",
            format!(r#"{FAULT},"peak_multimode":{{"max_states":4,"max_evaluations":100}}"#),
            "acnet.input",
            3,
        ),
        (
            "fraction",
            format!(
                r#"{FAULT},"peak_multimode":{{"max_states":4.5,"max_evaluations":100,"relative_gap":1e-6}}"#
            ),
            "acnet.input",
            3,
        ),
        (
            "zero-gap",
            format!(
                r#"{FAULT},"peak_multimode":{{"max_states":4,"max_evaluations":100,"relative_gap":0}}"#
            ),
            "acnet.bad_multimode_controls",
            4,
        ),
    ] {
        let out = run(name, &request("", &tail));
        verdict(
            &format!("malformed/{name}"),
            out.exit_code == exit && out.stderr.contains(code) && out.stdout.is_empty(),
            &format!("exit {}: {}", out.exit_code, out.stderr),
        );
    }
}
