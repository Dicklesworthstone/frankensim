//! The equilibrium, branch and stability labels of `frankensim acnet` (FE
//! bead B-W1-ACNET-15, plan §6.3.1 R06), kept apart in every nonlinear
//! receipt: `equilibrium_found`, `branch_id` and `dynamic_stability`, and
//! `enumeration_closed` for a motor-state study. Transitions that a static
//! solve cannot place on a branch (a regulator's taps, a current limit, motor
//! states), and an equilibrium whose declared dynamics leave it. The two-bus
//! fold of App. B.10 is in `acnet_cli.rs`, `continuation/*`.

use std::path::PathBuf;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-labels\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

/// What a static solve without a trace may say of its equilibrium.
const LABELS: &str =
    r#""equilibrium_found":true,"branch_id":"undetermined","dynamic_stability":"not_assessed"}"#;

/// The verb's receipt for `body`, which must exit 0. No result in it calls an
/// equilibrium stable, names an upper branch without a trace, or claims that
/// no other state exists. (`no_claim` says what is not claimed.)
fn run(name: &str, body: &str) -> String {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("acnet_labels_{name}.json"));
    std::fs::write(&path, body).unwrap();
    let path = path.display().to_string();
    let out = fs_cli::run(["acnet".to_string(), path, "--json".to_string()]);
    verdict(&format!("{name}/exit"), out.exit_code == 0, &out.stderr);
    let words = [
        "stable",
        "unstable",
        "upper_voltage_continuation",
        "global_nonexistence",
    ];
    let results = out.stdout.rfind("\"no_claim\":").expect("no_claim");
    let found: Vec<&str> = out.stdout[..results]
        .split(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
        .filter(|token| words.contains(token))
        .collect();
    verdict(
        &format!("{name}/words"),
        found.is_empty(),
        &format!("{found:?}"),
    );
    out.stdout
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

/// A request on `nodes` (after `gnd`) with `elements`, the nonlinear block
/// and `tail`.
fn request(nodes: &[&str], elements: &str, tail: &str) -> String {
    let nodes: Vec<String> = nodes.iter().map(|n| format!("\"{n}\"")).collect();
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd",{}],"elements":[{elements}],
  "nonlinear":{{"voltage_tol_v":1e-8,"power_tol_va":1e-4,"fixed_point_max_iterations":400,"anderson_depth":3,"newton_max_iterations":40}}{tail}}}"#,
        nodes.join(",")
    )
}

/// A regulator that changes its taps under a constant-power load. The
/// equilibrium at the settled taps is found by a solve and not by a trace.
#[test]
fn a_regulator_transition_names_no_branch() {
    let elements = r#"
    {"id":"src","kind":"thevenin_source","pos":"s","neg":"gnd","emf":[7200,0],"z":[0.5,2]},
    {"id":"reg","kind":"step_regulator","source":"s","load":"l","common":"gnd","ratio_per_step":0.00625,"tap":0,"z_ohm":[0.02,0.15]},
    {"id":"load","kind":"zip_load","a":"l","b":"gnd","v_ref_v":7200,"s_ref_va":[1400000,600000],"zip_p":[0,0,1],"zip_q":[0,0,1],"v_min_v":3000}"#;
    let regulation = r#","regulation":{"regulators":[{"element":"reg","tap_min":-16,"tap_max":16,"setpoint_v":7200,"bandwidth_v":110,"line_drop_ohm":[0,0]}],"max_tap_changes":100}"#;
    let out = run("regulator", &request(&["s", "l"], elements, regulation));
    let changes = number_after(&out, "\"tap_changes\":", 0);
    verdict(
        "regulator/labels",
        changes >= 1.0 && out.matches(LABELS).count() == 1,
        &format!("{changes} tap changes"),
    );
}

/// A linear network has one solution. Its receipt has no branch or stability
/// label at all, so nothing in it reads as an assessment.
#[test]
fn a_linear_receipt_has_no_label() {
    let body = r#"{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{"time_sign":"plus_j_omega_t","amplitude":"rms"},
  "reference":"gnd","nodes":["gnd","s"],"elements":[
    {"id":"src","kind":"thevenin_source","pos":"s","neg":"gnd","emf":[120,0],"z":[0.1,0]},
    {"id":"load","kind":"impedance","a":"s","b":"gnd","z":[11.9,0]}]}"#;
    let out = run("linear", body);
    let labels = ["equilibrium_found", "branch_id", "dynamic_stability"];
    let found: Vec<&&str> = labels.iter().filter(|l| out.contains(**l)).collect();
    verdict("linear/labels", found.is_empty(), &format!("{found:?}"));
}

/// The same inverter below and at its current limit: the limit changes the
/// law the solve met, and neither state claims a branch.
#[test]
fn a_current_limit_transition_names_no_branch() {
    let delivered = |name: &str, limit: f64| {
        let elements = format!(
            r#"
    {{"id":"v","kind":"ideal_source","pos":"s","neg":"gnd","emf":[277,0]}},
    {{"id":"x","kind":"impedance","a":"s","b":"a","z":[0.002,0.02]}},
    {{"id":"g","kind":"current_limited_source","pos":"a","neg":"gnd","s_va":[100000,20000],"i_limit_a":{limit}}}"#
        );
        let out = run(name, &request(&["s", "a"], &elements, ""));
        verdict(
            &format!("{name}/labels"),
            out.matches(LABELS).count() == 1,
            "found, undetermined, not assessed",
        );
        let at = out.find("{\"id\":\"g\",").expect("the source");
        let pair = &out[at + out[at..].find("[[").expect("its currents") + 2..];
        let mut parts = pair[..pair.find(']').expect("a pair")].split(',');
        let mut part = || parts.next().expect("part").parse::<f64>().expect("number");
        part().hypot(part())
    };
    // 102 kVA at about 277 V is some 368 A.
    let (free, limited) = (
        delivered("below_limit", 400.0),
        delivered("at_limit", 300.0),
    );
    verdict(
        "limit/both-states",
        (350.0..385.0).contains(&free) && (limited - 300.0).abs() < 1e-6,
        &format!("{free} A and {limited} A"),
    );
}

/// Two constant-impedance motors on one feeder. With both running, `b` is
/// above the voltage where it would run again, so outside its band; `a`'s
/// stall pulls it into the band, where both of its states hold. An
/// enumeration that starts from the motors in their bands misses the last.
fn closure(cap: usize) -> String {
    let elements = r#"
    {"id":"vs","kind":"ideal_source","pos":"s","neg":"gnd","emf":[240,0]},
    {"id":"feeder","kind":"impedance","a":"s","b":"b1","z":[0.4,0.2]},
    {"id":"branch","kind":"impedance","a":"b1","b":"b2","z":[0.1,0.05]},
    {"id":"heater","kind":"impedance","a":"b2","b":"gnd","z":[57.6,0]},
    {"id":"a","kind":"zip_load","a":"b1","b":"gnd","v_ref_v":240,"s_ref_va":[3000,1500],"zip_p":[1,0,0],"zip_q":[1,0,0],"v_min_v":100},
    {"id":"b","kind":"zip_load","a":"b2","b":"gnd","v_ref_v":240,"s_ref_va":[1500,700],"zip_p":[1,0,0],"zip_q":[1,0,0],"v_min_v":100}"#;
    let stall = format!(
        r#","stall":{{"motors":[
    {{"element":"a","stall_below_v":190,"reaccelerate_at_v":215,"locked_rotor_ohm":[1.5,2]}},
    {{"element":"b","stall_below_v":195,"reaccelerate_at_v":212,"locked_rotor_ohm":[4,5]}}],"enumeration_cap":{cap}}}"#
    );
    request(&["s", "b1", "b2"], elements, &stall)
}

#[test]
fn a_motor_pushed_into_its_band_is_enumerated_to_closure() {
    let out = run("closure", &closure(2));
    let states = [
        r#"{"stalled":[],"#,
        r#"{"stalled":["a"],"#,
        r#"{"stalled":["a","b"],"#,
    ];
    let found: Vec<bool> = states.iter().map(|s| out.contains(s)).collect();
    verdict(
        "closure/states",
        found == [true; 3]
            && out.matches(r#"{"stalled":["#).count() == 3
            && out.contains("\"enumeration_closed\":true")
            && out.contains("\"least_stalled\":0,\"most_stalled\":2"),
        &format!("{found:?}"),
    );
    // Motor b, running: 228.371 V with a running and 202.019 V with a
    // stalled, from the closed divider computed apart from this code.
    let b = |k: usize| number_after(&out, r#""voltage_v":"#, k);
    verdict(
        "closure/pushed-into-its-band",
        (b(1) - 228.371_101).abs() < 1e-5 && (b(3) - 202.018_985).abs() < 1e-5,
        &format!("{} and {} V against a band of 195 to 212 V", b(1), b(3)),
    );
    verdict(
        "closure/labels",
        out.matches(LABELS).count() == 3,
        "each state has its own",
    );

    let capped = run("capped", &closure(1));
    verdict(
        "capped/open",
        capped.contains("\"enumeration_closed\":false")
            && !capped.contains("\"enumeration_closed\":true"),
        "two motors against a cap of 1",
    );
}

/// A motor at a stated slip beside a constant-power load. With a
/// constant-torque load on its shaft, its slip grows without bound from an
/// equilibrium past its breakdown slip, where more slip gives less torque.
/// The static solve finds both equilibria and assesses neither.
#[test]
fn an_equilibrium_its_declared_dynamics_leave_is_not_assessed() {
    let receipt = |name: &str, slip: f64| {
        let h = 60f64 * 3f64.sqrt();
        let elements = format!(
            r#"
    {{"id":"va","kind":"thevenin_source","pos":"a","neg":"gnd","emf":[120,0],"z":[0.02,0.05]}},
    {{"id":"vb","kind":"thevenin_source","pos":"b","neg":"gnd","emf":[-60,{:?}],"z":[0.02,0.05]}},
    {{"id":"vc","kind":"thevenin_source","pos":"c","neg":"gnd","emf":[-60,{h:?}],"z":[0.02,0.05]}},
    {{"id":"m","kind":"induction_motor","lines":["a","b","c"],"stator_ohm":[0.641,1.106],"magnetizing_ohm":[0,26.3],"rotor_ohm":[0.332,0.464],"slip":{slip:?}}},
    {{"id":"load","kind":"zip_load","a":"a","b":"gnd","v_ref_v":120,"s_ref_va":[1200,300],"zip_p":[0,0,1],"zip_q":[0,0,1],"v_min_v":60}}"#,
            -h
        );
        run(name, &request(&["a", "b", "c"], &elements, ""))
    };
    // Torque is the converted power over the speed.
    let torque = |out: &str, slip: f64| number_after(out, "\"converted_w\":", 0) / (1.0 - slip);
    let mut slopes = Vec::new();
    for (name, slip) in [("before_breakdown", 0.022), ("past_breakdown", 0.6)] {
        let out = receipt(name, slip);
        verdict(
            &format!("{name}/labels"),
            out.matches(LABELS).count() == 1,
            "found, undetermined, not assessed",
        );
        let more = receipt(&format!("{name}_more_slip"), slip + 1e-3);
        slopes.push(torque(&more, slip + 1e-3) - torque(&out, slip));
    }
    verdict(
        "breakdown/the-second-is-left",
        slopes[0] > 0.0 && slopes[1] < 0.0,
        &format!("torque changes by {slopes:?} W per 0.001 of slip"),
    );
}
