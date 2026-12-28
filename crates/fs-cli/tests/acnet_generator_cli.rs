//! The `regulated_generator` element of `frankensim acnet` (FE bead
//! B-W2-GEN.1): what the receipt adds for a held voltage; the limit that is
//! active above the derated capability; each refusal with its code; and the
//! same operating point on fs-phs's wound-field machine, through its phasor
//! adapter once. fs-acnet's own suite (`tests/regulated_generator.rs`) holds
//! the closed forms.

use std::path::PathBuf;

use fs_math::c64::C64;
use fs_phs::rms::{alpha_beta_from_rms, peak_from_rms, rms_from_peak};
use fs_phs::wound_field::{Excitation, SustainedCurrent, WoundFieldCard, WoundFieldMachine};

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-generator\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

const HOLD: &str = r#""voltage_hold":{"voltage_tol_v":1e-9,"max_solves":20}"#;
const DERATED: &str = r#","derated":{"apparent_va":80000,"power_w":64000}"#;

fn generator(id: &str, derated: &str) -> String {
    format!(
        r#"{{"id":"{id}","kind":"regulated_generator","lines":["a","b","c"],"neutral":"gnd","set_line_v":208,"rated_line_v":208,"z2_ohm":[0.004,0.052],"z0_ohm":[0.003,0.015]{derated}}}"#
    )
}

/// Three impedances from line to neutral.
fn loads(ohm: &str) -> String {
    ["a", "b", "c"]
        .map(|l| format!(r#"{{"id":"load-{l}","kind":"impedance","a":"{l}","b":"gnd","z":{ohm}}}"#))
        .join(",")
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
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("acnet_generator_{name}.json"));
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

/// The `[re, im]` after `"key":` in `text`.
fn phasor(text: &str, key: &str) -> C64 {
    let rest = after(text, &format!("\"{key}\":["));
    let pair = &rest[..rest.find(']').expect("a pair's end")];
    let (re, im) = pair.split_once(',').expect("a pair");
    C64::new(re.parse().expect("a number"), im.parse().expect("a number"))
}

/// About half the derated load, at the power factor 0.8.
const HALF: &str = "[0.8,0.6]";

#[test]
fn the_receipt_holds_the_voltage_and_says_what_the_machine_gives() {
    let r = run(
        "half",
        &[generator("g", DERATED), loads(HALF)].join(","),
        &format!(r#"{HOLD},"unbalance":[{{"id":"u","lines":["a","b","c"],"rotation":"abc"}}]"#),
    );
    verdict("half/exit", r.exit_code == 0, &r.stderr);
    let g = after(&r.stdout, "\"regulated_generator\":");
    verdict(
        "half/elements",
        g.starts_with(r#"{"id":"g","elements":["g.a","g.b","g.c","g.n"],"star":"g.s","#),
        &g[..g.len().min(120)],
    );
    let v = phasor(after(g, "\"voltage_v\":"), "positive");
    let set = 208.0 / 3f64.sqrt();
    verdict(
        "half/voltage",
        (v - C64::new(set, 0.0)).abs() <= 1e-9,
        &format!("{v:?} against {set}"),
    );
    // The load is one ohm a phase, so its current in amperes is the voltage.
    let load = after(g, "\"load\":");
    verdict(
        "half/load",
        (number(load, "line_current_a") - set).abs() < 1e-8
            && (number(load, "power_w") - 0.8 * 208.0 * 208.0).abs() < 1e-5
            && (number(load, "reactive_var") - 0.6 * 208.0 * 208.0).abs() < 1e-5,
        &load[..load.len().min(200)],
    );
    let nodes = after(&r.stdout, "\"node_voltages\":");
    let a = phasor(after(nodes, "\"node\":\"a\""), "v");
    verdict(
        "half/network",
        (a - v).abs() < 1e-9 && r.stdout.contains(r#""node":"g.s""#),
        &format!("{a:?} at line a of the network's own solve"),
    );
}

#[test]
fn above_the_derated_capability_the_limit_is_active() {
    // 86.5 kVA at 0.8: both limits; 72.1 kVA at 1: the engine's.
    for (case, ohm, limits) in [
        ("both", "[0.4,0.3]", r#"["line_current","power"]"#),
        ("engine", "[0.6,0]", r#"["power"]"#),
    ] {
        let r = run(case, &[generator("g", DERATED), loads(ohm)].join(","), HOLD);
        let limits = format!(
            r#""generator_limit_active":{{"element":"g","limits":{limits},"load_at_set_voltage":"#
        );
        verdict(
            &format!("limit/{case}"),
            r.exit_code == 4
                && r.stdout.is_empty()
                && r.stderr.contains("acnet.generator_limit_active")
                && r.stderr.contains(&limits),
            &r.stderr,
        );
    }
}

#[test]
fn a_machine_without_its_capability_is_refused_with_the_missing_input() {
    let r = run(
        "missing",
        &[generator("g", ""), loads(HALF)].join(","),
        HOLD,
    );
    verdict(
        "missing-input",
        r.exit_code == 4
            && r.stderr.contains("acnet.missing_input")
            && r.stderr
                .contains(r#""element":"g","input":"derated_capability""#),
        &r.stderr,
    );
}

#[test]
fn a_request_the_held_state_does_not_answer_is_refused() {
    let machine = generator("g", DERATED);
    let one = [machine.clone(), loads(HALF)].join(",");
    let two = [machine.clone(), generator("h", DERATED), loads(HALF)].join(",");
    let utility = [
        machine.clone(),
        loads(HALF),
        r#"{"id":"u","kind":"thevenin_source","pos":"a","neg":"gnd","emf":[120,0],"z":[1,0]}"#
            .into(),
    ]
    .join(",");
    let motor = [
        machine,
        r#"{"id":"m","kind":"induction_motor","lines":["a","b","c"],"stator_ohm":[0.407,0.528],"magnetizing_ohm":[0,19.1],"rotor_ohm":[0.283,0.792],"slip":1}"#
            .into(),
    ]
    .join(",");
    let fault = format!(
        r#"{HOLD},"faults":[{{"id":"f","branches":[{{"id":"bolt","from":"a","to":"gnd"}}]}}]"#
    );
    let tight = r#""voltage_hold":{"voltage_tol_v":1e-9,"max_solves":1}"#;
    for (case, elements, blocks, exit, code) in [
        (
            "second-machine",
            two.as_str(),
            HOLD,
            4,
            "acnet.unsupported_configuration",
        ),
        (
            "fault",
            one.as_str(),
            fault.as_str(),
            4,
            "acnet.unsupported",
        ),
        (
            "utility-beside-it",
            utility.as_str(),
            HOLD,
            4,
            "acnet.bad_regulated_generator",
        ),
        (
            "motor-start",
            motor.as_str(),
            HOLD,
            4,
            "acnet.bad_induction_motor",
        ),
        (
            "one-solve",
            one.as_str(),
            tight,
            4,
            "acnet.generator_voltage_not_held",
        ),
        ("no-block", one.as_str(), "", 3, "acnet.input"),
    ] {
        let r = run(case, elements, blocks);
        verdict(
            &format!("refused/{case}"),
            r.exit_code == exit && r.stdout.is_empty() && r.stderr.contains(code),
            &format!("{} {}", r.exit_code, r.stderr),
        );
    }
    let load =
        r#"{"id":"s","kind":"thevenin_source","pos":"a","neg":"gnd","emf":[120,0],"z":[1,0]}"#;
    let r = run("block-alone", &format!("{load},{}", loads(HALF)), HOLD);
    verdict(
        "refused/block-alone",
        r.exit_code == 3 && r.stderr.contains("voltage_hold without"),
        &r.stderr,
    );
}

/// A 100 kVA machine with round-rotor reactances, so that its field voltage
/// has the closed form `|V + j Xd I|`.
fn machine() -> WoundFieldMachine {
    WoundFieldMachine::new(WoundFieldCard {
        rated_va: 100_000.0,
        rated_line_v: 208.0,
        angular_frequency_rad_s: 120.0 * std::f64::consts::PI,
        pole_pairs: 2,
        xd_pu: 2.5,
        xd_transient_pu: 0.2,
        xd_subtransient_pu: 0.12,
        xq_pu: 2.5,
        xq_subtransient_pu: 0.14,
        td_transient_s: 0.08,
        td_subtransient_s: 0.01,
        tq_subtransient_s: 0.01,
        inertia_kg_m2: 2.0,
        excitation: Excitation::Pmg,
        sustained: Some(SustainedCurrent {
            current_pu: 3.0,
            duration_s: 10.0,
        }),
        dip_curve: None,
    })
    .expect("the card is well formed")
}

/// The held state is an equilibrium of the wound-field machine: it gives the
/// receipt's current and power there, for a lagging and a leading load. Its
/// phasors in fs-phs's own convention, peak with `exp(-i w t)`, become the
/// receipt's through the adapter once. Without it, or with it twice, the
/// current is another one.
#[test]
fn the_wound_field_machine_gives_the_same_operating_point() {
    let machine = machine();
    let xd = machine.direct_ohm()[0];
    for (case, ohm) in [("lagging", "[0.8,0.6]"), ("leading", "[0.8,-0.6]")] {
        let r = run(
            &format!("machine-{case}"),
            &[generator("g", DERATED), loads(ohm)].join(","),
            HOLD,
        );
        verdict(&format!("{case}/exit"), r.exit_code == 0, &r.stderr);
        let g = after(&r.stdout, "\"regulated_generator\":");
        let v = phasor(after(g, "\"voltage_v\":"), "positive");
        let i = phasor(after(g, "\"current_a\":"), "positive");
        let power_w = number(after(g, "\"load\":"), "power_w");

        let point = machine.equilibrium(v, i).expect("an operating point");
        let own = machine.current(&point.state, point.angle_rad, v);
        verdict(
            &format!("{case}/current"),
            (own - i).abs() < 1e-8 * i.abs(),
            &format!("{own:?} against {i:?}"),
        );
        let field = (v + C64::new(0.0, xd) * i).abs();
        verdict(
            &format!("{case}/field"),
            (point.field_v - field).abs() < 1e-8 * field
                && (point.field_v > v.abs()) == (case == "lagging"),
            &format!("{} V against {field} V", point.field_v),
        );
        let shaft_w = machine.torque_nm(&point.state, point.angle_rad, v)
            * machine.card().angular_frequency_rad_s
            / f64::from(machine.card().pole_pairs);
        let ([va, vb], [ia, ib]) = (alpha_beta_from_rms(v), alpha_beta_from_rms(i));
        verdict(
            &format!("{case}/power"),
            (shaft_w - power_w).abs() < 1e-8 * power_w
                && (va * ia + vb * ib - power_w).abs() < 1e-8 * power_w,
            &format!("{shaft_w} W on the shaft against {power_w} W"),
        );
        let peak = peak_from_rms(own);
        let (once, twice) = (rms_from_peak(peak), rms_from_peak(rms_from_peak(peak)));
        verdict(
            &format!("{case}/adapter"),
            (once - i).abs() < 1e-8 * i.abs()
                && (peak - i).abs() > 0.4 * i.abs()
                && (twice - i).abs() > 0.2 * i.abs(),
            &format!("{peak:?} once {once:?} twice {twice:?}"),
        );
    }
}
