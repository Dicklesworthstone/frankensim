//! The `steady_states` block of `frankensim acnet` (FE bead fe-o2mj): both
//! states of three constant-power loads on a floating star, beside the plain
//! solve and beside a continuation; the receipt without the block; and each
//! refusal with its code. fs-acnet's own suite (`tests/steady_states.rs`)
//! holds the closed forms.

use std::path::PathBuf;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-steady-states\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

const SEARCH: &str =
    r#","steady_states":{"loads":["load0","load1","load2"],"distinct_voltage_v":0.1}"#;
const TRACE: &str = r#","continuation":{"initial_step":0.1,"min_step":1e-6,"max_step":0.25,"max_steps":400,"nose_load_factor_tol":1e-6}"#;

/// Loads of 1200, 1200 and 1000 W, constant power, from three 114 V lines
/// to one floating point, and further request blocks.
fn run(name: &str, tail: &str) -> fs_cli::CommandOutput {
    run_with(name, "0.001,0.00025", None, tail)
}

/// [`run`] with `line0` ohms in the first line and one more element.
fn run_with(name: &str, line0: &str, element: Option<&str>, tail: &str) -> fs_cli::CommandOutput {
    let mut elements = Vec::new();
    for (i, (emf, watts)) in [
        ("114,0", 1200),
        ("-57,-98.726896031426", 1200),
        ("-57,98.726896031426", 1000),
    ]
    .into_iter()
    .enumerate()
    {
        let z = if i == 0 { line0 } else { "0.001,0.00025" };
        elements.push(format!(
            r#"{{"id":"v{i}","kind":"ideal_source","pos":"s{i}","neg":"gnd","emf":[{emf}]}},
{{"id":"z{i}","kind":"impedance","a":"s{i}","b":"l{i}","z":[{z}]}},
{{"id":"load{i}","kind":"zip_load","a":"l{i}","b":"star","v_ref_v":120,"s_ref_va":[{watts},0],"zip_p":[0,0,1],"zip_q":[0,0,1],"v_min_v":30}}"#
        ));
    }
    elements.extend(element.map(str::to_string));
    let body = format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
"convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
"reference":"gnd","nodes":["gnd","l0","l1","l2","s0","s1","s2","star"],
"elements":[{}],
"nonlinear":{{"voltage_tol_v":1e-7,"power_tol_va":1e-5,"fixed_point_max_iterations":100,"anderson_depth":4,"newton_max_iterations":60}}{tail}}}"#,
        elements.join(",")
    );
    let path =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("acnet_steady_states_{name}.json"));
    std::fs::write(&path, body).unwrap();
    fs_cli::run([
        "acnet".to_string(),
        path.display().to_string(),
        "--json".to_string(),
    ])
}

/// The two numbers of `node`'s voltage in `text`.
fn voltage(text: &str, node: &str) -> (f64, f64) {
    let from = text
        .find(&format!("{{\"node\":\"{node}\""))
        .expect("the node");
    let open = text[from..].find('[').expect("a pair") + from + 1;
    let close = text[open..].find(']').expect("a pair's end") + open;
    let mut parts = text[open..close]
        .split(',')
        .map(|p| p.trim().parse::<f64>().expect("a number"));
    (parts.next().unwrap(), parts.next().unwrap())
}

/// The three loads' voltages of the first network in `text`.
fn loads(text: &str) -> [f64; 3] {
    let star = voltage(text, "star");
    ["l0", "l1", "l2"].map(|n| {
        let l = voltage(text, n);
        (l.0 - star.0).hypot(l.1 - star.1)
    })
}

fn near(a: [f64; 3], b: [f64; 3]) -> bool {
    a.iter().zip(b).all(|(a, b)| (a - b).abs() < 0.1)
}

const LOW: [f64; 3] = [103.93, 103.93, 138.49];
const HIGH: [f64; 3] = [132.37, 132.38, 82.79];

/// A 50 ohm path from the star to ground. A trace needs one: at no load
/// nothing else fixes the star's voltage.
const TIE: &str = r#"{"id":"tie","kind":"impedance","a":"star","b":"gnd","z":[50,0]}"#;
const TIED_LOW: [f64; 3] = [105.08, 105.08, 134.97];
const TIED_HIGH: [f64; 3] = [135.78, 135.78, 77.76];

#[test]
fn both_states_are_listed_beside_the_one_reported() {
    for (name, tie, tail, low, high) in [
        ("plain", None, "", LOW, HIGH),
        ("traced", Some(TIE), TRACE, TIED_LOW, TIED_HIGH),
    ] {
        let line0 = "0.001,0.00025";
        let without = run_with(&format!("{name}_without"), line0, tie, tail);
        let with = run_with(name, line0, tie, &format!("{tail}{SEARCH}"));
        verdict(
            &format!("{name}/exit"),
            without.exit_code == 0 && with.exit_code == 0,
            &format!("{}{}", without.stderr, with.stderr),
        );
        let at = with
            .stdout
            .find("\"steady_states\":{")
            .expect("the block's object");
        // Everything before the object is the receipt without the block.
        verdict(
            &format!("{name}/top-level-unchanged"),
            without.stdout.starts_with(&with.stdout[..at]),
            &with.stdout[..at.min(400)],
        );
        let (top, search) = with.stdout.split_at(at);
        let states: Vec<[f64; 3]> = search
            .match_indices("{\"start\":")
            .map(|(k, _)| loads(&search[k..]))
            .collect();
        verdict(
            &format!("{name}/both"),
            states.len() == 2
                && states.iter().any(|s| near(*s, low))
                && states.iter().any(|s| near(*s, high))
                && search.contains("\"starts\":7,\"exhaustive\":false,")
                && search.contains("\"unsolved\":[]"),
            &format!("{states:?}"),
        );
        let index = states
            .iter()
            .position(|s| near(*s, loads(top)))
            .expect("the reported state is one of them");
        verdict(
            &format!("{name}/reported-state"),
            search.contains(&format!("\"reported_state\":{index},")),
            &format!("{:?}", loads(top)),
        );
    }
}

/// A caller that asks for a load's own voltage gets it in every state, not
/// only in the reported one.
#[test]
fn each_state_carries_the_readings_the_request_asks_for() {
    let ask = r#","unbalance":[{"id":"at-load2","lines":["l2","star","gnd"],"rotation":"abc"}]"#;
    let got = run("readings", &format!("{ask}{SEARCH}"));
    verdict("readings/exit", got.exit_code == 0, &got.stderr);
    let at = got
        .stdout
        .find("\"steady_states\":{")
        .expect("the block's object");
    let (top, search) = got.stdout.split_at(at);
    let first_magnitude = |text: &str| {
        let key = "\"magnitudes_v\":[";
        let from = text.find(key).expect("a reading") + key.len();
        let end = text[from..].find(',').expect("three magnitudes") + from;
        text[from..end].trim().parse::<f64>().expect("a number")
    };
    let mut read: Vec<f64> = Vec::new();
    for text in std::iter::once(top).chain(
        search
            .match_indices("{\"start\":")
            .map(|(k, _)| &search[k..]),
    ) {
        let magnitude = first_magnitude(text);
        verdict(
            "readings/of-its-own-state",
            (magnitude - loads(text)[2]).abs() < 1e-6,
            &format!("{magnitude} against {:?}", loads(text)),
        );
        read.push(magnitude);
    }
    read.remove(0);
    read.sort_by(f64::total_cmp);
    verdict(
        "readings/differ-between-states",
        read.len() == 2 && (read[0] - HIGH[2]).abs() < 0.1 && (read[1] - LOW[2]).abs() < 0.1,
        &format!("{read:?}"),
    );
}

/// A motor that states its power has another slip in each state. The two
/// slips are the values of `each_state_has_the_slip_that_carries_the_motor_there`
/// in fs-acnet's suite.
#[test]
fn each_state_has_its_own_motor_slip() {
    let motor = r#"{"id":"m","kind":"induction_motor","lines":["l0","l1","l2"],"stator_ohm":[0.407,0.528],"magnetizing_ohm":[0,19.1],"rotor_ohm":[0.283,0.792],"converted_w":3822}"#;
    let block = r#","shaft_loads":{"power_tol_w":1e-6,"max_solves":100}"#;
    let got = run_with(
        "motor",
        "0.1,0.025",
        Some(motor),
        &format!("{block}{SEARCH}"),
    );
    verdict("motor/exit", got.exit_code == 0, &got.stderr);
    let at = got
        .stdout
        .find("\"steady_states\":{")
        .expect("the block's object");
    let (top, search) = got.stdout.split_at(at);
    let slip = |text: &str| {
        let block = &text[text.find("\"shaft_loads\":").expect("the slips")..];
        let from = block.find("\"slip\":").expect("a slip") + "\"slip\":".len();
        let end = block[from..].find(',').expect("a number ends") + from;
        block[from..end].parse::<f64>().expect("a number")
    };
    let mut slips: Vec<f64> = search
        .match_indices("{\"start\":")
        .map(|(k, _)| slip(&search[k..]))
        .collect();
    let shown = slips.iter().any(|s| (s - slip(top)).abs() < 1e-9);
    slips.sort_by(f64::total_cmp);
    verdict(
        "motor/own-slips",
        shown
            && slips.len() == 2
            && (slips[0] - 0.034_544_068).abs() < 1e-8
            && (slips[1] - 0.034_570_400).abs() < 1e-8,
        &format!("{slips:?}, reported {}", slip(top)),
    );
}

#[test]
fn a_search_that_cannot_be_run_is_refused_with_its_code() {
    let block =
        |loads: &str| format!(r#","steady_states":{{"loads":{loads},"distinct_voltage_v":0.1}}"#);
    for (case, tail, code, exit) in [
        (
            "not_a_load",
            block(r#"["z0"]"#),
            "acnet.bad_state_search",
            4,
        ),
        ("no_loads", block("[]"), "acnet.bad_state_search", 4),
        ("not_names", block("[1]"), "acnet.input", 3),
        (
            "unknown_field",
            r#","steady_states":{"loads":["load0"],"distinct_voltage_v":0.1,"seed":1}"#.to_string(),
            "acnet.input",
            3,
        ),
        (
            "with_islands",
            format!("{SEARCH},\"islands\":{{}}"),
            "acnet.",
            0,
        ),
        (
            "traced_on_a_floating_star",
            format!("{TRACE}{SEARCH}"),
            "acnet.unsupported",
            4,
        ),
    ] {
        let got = run(&format!("refuse_{case}"), &tail);
        verdict(
            &format!("refuse/{case}"),
            got.exit_code != 0
                && (exit == 0 || got.exit_code == exit)
                && got.stderr.contains(&format!("\"code\":\"{code}")),
            &format!("{} {}", got.exit_code, got.stderr),
        );
    }
}
