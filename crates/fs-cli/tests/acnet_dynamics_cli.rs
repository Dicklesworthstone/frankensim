//! The `dynamics` block of `frankensim acnet` (FE bead B-W2-ACNET-RMS.4).
//! - A motor on a weak source whose static solve finds the upper-voltage
//!   equilibrium stalls after a small dip: `leaves_domain`, beside the static
//!   labels as they were.
//! - Two starts of one request that settle at two speeds.
//! - A motor that starts on a generator set, with the dips.
//! - A regulator with a 30 s delay, which taps once, 30 s after the voltage
//!   leaves its band.
//! - A static stall bracket as a start, blocks of another state, and malformed
//!   requests are refused with their codes.
//!
//! fs-acnet's own suites (`tests/dynamics.rs`, `tests/assessment.rs`) hold the
//! closed forms. The numbers here come from the same separate programs.

use std::path::PathBuf;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-dynamics\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

/// Three sources behind 0.8 + j1.2 ohm and a motor on the bus.
const WEAK: &str = r#"
{"id":"va","kind":"thevenin_source","pos":"a","neg":"gnd","emf":[277.12812921102034,0],"z":[0.8,1.2]},
{"id":"vb","kind":"thevenin_source","pos":"b","neg":"gnd","emf":[-138.56406460551017,-240],"z":[0.8,1.2]},
{"id":"vc","kind":"thevenin_source","pos":"c","neg":"gnd","emf":[-138.56406460551017,240],"z":[0.8,1.2]},
{"id":"m","kind":"induction_motor","lines":["a","b","c"],"stator_ohm":[0.4,0.5],"magnetizing_ohm":[0,19],"rotor_ohm":[0.28,0.8],"slip":0.04}"#;
/// 2 kW of constant power from each line to neutral.
const LOADS: &str = r#",
{"id":"la","kind":"zip_load","a":"a","b":"gnd","v_ref_v":277,"s_ref_va":[2000,0],"zip_p":[0,0,1],"zip_q":[0,0,1],"v_min_v":50},
{"id":"lb","kind":"zip_load","a":"b","b":"gnd","v_ref_v":277,"s_ref_va":[2000,0],"zip_p":[0,0,1],"zip_q":[0,0,1],"v_min_v":50},
{"id":"lc","kind":"zip_load","a":"c","b":"gnd","v_ref_v":277,"s_ref_va":[2000,0],"zip_p":[0,0,1],"zip_q":[0,0,1],"v_min_v":50}"#;
const SOLVE: &str = r#""nonlinear":{"voltage_tol_v":1e-9,"power_tol_va":1e-6,"fixed_point_max_iterations":300,"anderson_depth":4,"newton_max_iterations":30},
"continuation":{"initial_step":0.25,"min_step":0.001,"max_step":0.5,"max_steps":200,"nose_load_factor_tol":0.001}"#;

/// A name, the elements, the blocks, the exit code and what the diagnostic says.
type Case<'a> = (&'a str, &'a str, &'a [&'a str], u8, &'a str);

fn run(name: &str, nodes: &str, elements: &str, blocks: &[&str]) -> fs_cli::CommandOutput {
    let body = format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
"convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
"reference":"gnd","nodes":["gnd","a","b","c"{nodes}],
"elements":[{elements}],{}}}"#,
        blocks.join(",")
    );
    let path =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("acnet_dynamics_{name}.json"));
    std::fs::write(&path, body).unwrap();
    fs_cli::run([
        "acnet".to_string(),
        path.display().to_string(),
        "--json".to_string(),
    ])
}

/// The three source voltages at `share` of their own from `time_s`.
fn sources(time_s: f64, share: f64) -> String {
    let at = |id: &str, re: f64, im: f64| {
        let (re, im) = (share * re, share * im);
        format!(r#"{{"time_s":{time_s},"source":"{id}","emf_v":[{re},{im}]}}"#)
    };
    let (long, half) = (480.0 / 3f64.sqrt(), 240.0 / 3f64.sqrt());
    [
        at("va", long, 0.0),
        at("vb", -half, -240.0),
        at("vc", -half, 240.0),
    ]
    .join(",")
}

/// The block for the motor on the weak source.
fn block(load: &str, events: &str, starts: &str, horizon_s: f64) -> String {
    format!(
        r#""dynamics":{{"motors":[{{"element":"m","pole_pairs":2,"inertia_kg_m2":0.4,"load_torque_nm":{load}}}],
"disconnected":[],"events":[{events}],"watched":["m"],"initial_states":[{starts}],
"settled":{{"over_s":0.5,"within":0.0001}},"horizon_s":{horizon_s},"sample_s":0.02,"tolerance":1e-6,"emf_tol_v":1e-9,"max_solves":100000}}"#
    )
}

const FLAT: &str = "[[0,110],[400,110]]";
const RUNNING: &str = r#"{"id":"running","from":"equilibrium"}"#;

fn receipt(r: &fs_cli::CommandOutput) -> &str {
    assert_eq!(r.exit_code, 0, "{}", r.stderr);
    &r.stdout
}

/// The value after each of `keys` in turn, from its first occurrence on.
fn at<'a>(text: &'a str, keys: &[&str]) -> &'a str {
    keys.iter().fold(text, |text, key| {
        let key = format!("\"{key}\":");
        let found = text.find(&key);
        &text[found.unwrap_or_else(|| panic!("{key} of {keys:?}")) + key.len()..]
    })
}

fn number(text: &str, keys: &[&str]) -> f64 {
    let rest = at(text, keys);
    let end = rest.find([',', '}', ']']).expect("a number's end");
    rest[..end].parse().expect("a number")
}

/// The voltage of node `a`.
fn bus_v(receipt: &str) -> f64 {
    let found = receipt.find("\"node\":\"a\"").expect("the node is there");
    number(&receipt[found..], &["magnitude"])
}

/// What the assessment of start `run` says.
fn assessed(receipt: &str, run: usize) -> &str {
    let all = at(receipt, &["dynamics"]);
    let mut each = all.split("\"assessed\":").skip(run + 1);
    each.next().expect("an assessment for each start")
}

/// The slip at which a run settles.
fn settled(case: &str, assessed: &str) -> f64 {
    let outcome = at(assessed, &["outcome"]);
    let start = &outcome[..outcome.len().min(200)];
    verdict(
        case,
        outcome.starts_with("{\"settles\":{\"to_equilibrium\":"),
        start,
    );
    number(outcome, &["motors", "slip"])
}

#[test]
fn a_small_dip_stalls_a_motor_whose_static_equilibrium_exists() {
    let elements = format!("{WEAK}{LOADS}");
    let dip = |seconds: f64| {
        let events = format!("{},{}", sources(0.1, 0.85), sources(0.1 + seconds, 1.0));
        block(FLAT, &events, RUNNING, 3.0)
    };
    let r = run("stall", "", &elements, &[SOLVE, &dip(0.6)]);
    let (r, first) = (receipt(&r), assessed(receipt(&r), 0));
    let out = at(first, &["outcome"]);
    let out = &out[..out.len().min(200)];
    // The motor comes to rest at 2.054 s, and a sample falls every 20 ms.
    verdict(
        "stall/outcome",
        out.starts_with(
            "{\"leaves_domain\":{\"variable\":\"shaft speed (rad/s), at rest under its load\"",
        ) && out.contains("\"element\":\"m\"")
            && (number(out, &["time_s"]) - 2.06).abs() < 1e-9,
        out,
    );
    verdict(
        "stall/label",
        r.contains("{\"dynamic_stability\":{\"assessed\":{\"model\":\"phasor network snapshots"),
        &first[..first.len().min(200)],
    );
    // The samples run from the start's slip to rest, one each 20 ms.
    let samples = at(r, &["dynamics", "samples"]);
    let samples = &samples[..samples.find("],\"solves\":").expect("the samples' end")];
    let last = &samples[samples.rfind("{\"time_s\":").expect("a sample")..];
    let (from, to) = (number(samples, &["slip"]), number(last, &["slip"]));
    verdict(
        "stall/samples",
        samples.matches("{\"time_s\":").count() >= 151
            && (from - 0.050_920_908).abs() < 1e-7
            && (number(last, &["time_s"]) - 3.0).abs() < 1e-9
            && (to - 1.0).abs() < 1e-12,
        &format!("slip {from} to {to}"),
    );
    // The static answers are of the start and stay what they were.
    let solved = at(r, &["nonlinear", "equilibrium_found"]);
    verdict(
        "stall/static-labels",
        solved.starts_with("true")
            && at(solved, &["branch_id"]).starts_with("\"upper_voltage_continuation\"")
            && at(solved, &["dynamic_stability"]).starts_with("\"not_assessed\""),
        &solved[..solved.len().min(200)],
    );
    let slip = number(first, &["initial_state", "slips", "slip"]);
    verdict(
        "stall/start",
        first.contains("\"from\":\"equilibrium\"") && (slip - 0.050_920_908).abs() < 1e-7,
        &format!("slip {slip}"),
    );
    let bus = bus_v(r);
    let before = number(first, &["dips", "before_v"]);
    verdict(
        "stall/static-voltage",
        (bus - 219.063_957_5).abs() < 1e-4 && (before - bus).abs() < 1e-6,
        &format!("{bus} V and {before} V"),
    );
    let events = at(first, &["disturbance", "events"]);
    let events = &events[..events.find("]}]").expect("the events' end")];
    verdict(
        "stall/disturbance",
        events.matches("\"source\":").count() == 6
            && first.starts_with("{\"model\":\"phasor network snapshots"),
        events,
    );

    // The same dip for 50 ms is ridden through.
    let r = run("ride", "", &elements, &[SOLVE, &dip(0.05)]);
    let end = settled("ride/settles", assessed(receipt(&r), 0));
    verdict(
        "ride/slip",
        (end - 0.050_920_9).abs() < 1e-5,
        &format!("slip {end}"),
    );
}

#[test]
fn two_starts_are_reported_with_their_own_ends() {
    let starts = r#"{"id":"running","from":"carried","slips":[{"element":"m","slip":0.05}]},
{"id":"crawling","from":"carried","slips":[{"element":"m","slip":0.98}]}"#;
    let load = "[[0,0],[40,48],[400,57]]";
    let r = run("two", "", WEAK, &[&block(load, "", starts, 8.0)]);
    let r = receipt(&r);
    for (k, id, from, to) in [
        (0, "running", 0.05, 0.016_029_471),
        (1, "crawling", 0.98, 0.791_687_742),
    ] {
        let start = at(assessed(r, k), &["initial_state"]);
        let slip = number(start, &["slips", "slip"]);
        let end = settled(&format!("two/{id}-settles"), start);
        verdict(
            &format!("two/{id}"),
            start.starts_with(&format!("{{\"id\":\"{id}\""))
                && (slip - from).abs() < 1e-12
                && (end - to).abs() < 1e-5,
            &format!("slip {slip} to {end}"),
        );
    }
    // The other outputs are of the first start.
    let motors = r
        .rfind("\"motors\":[{\"id\":\"m\"")
        .expect("the static motors");
    let first = number(&r[motors..], &["slip"]);
    verdict(
        "two/static",
        (first - 0.05).abs() < 1e-12,
        &format!("{first}"),
    );
}

/// The generator with a load on its terminals and the motor behind a feeder.
const ISLAND: &str = r#"{"id":"g","kind":"regulated_generator","lines":["a","b","c"],"neutral":"gnd","set_line_v":480,"rated_line_v":480,"z2_ohm":[0.01,0.3],"z0_ohm":[0.02,0.07],"derated":{"apparent_va":100000,"power_w":80000}},
{"id":"za","kind":"impedance","a":"a","b":"gnd","z":[4,3]},
{"id":"zb","kind":"impedance","a":"b","b":"gnd","z":[4,3]},
{"id":"zc","kind":"impedance","a":"c","b":"gnd","z":[4,3]},
{"id":"fa","kind":"impedance","a":"a","b":"ma","z":[0.05,0.02]},
{"id":"fb","kind":"impedance","a":"b","b":"mb","z":[0.05,0.02]},
{"id":"fc","kind":"impedance","a":"c","b":"mc","z":[0.05,0.02]},
{"id":"m","kind":"induction_motor","lines":["ma","mb","mc"],"stator_ohm":[0.4,0.5],"magnetizing_ohm":[0,19],"rotor_ohm":[0.28,0.8],"slip":1}"#;
const SET: &str = r#""generator":{"datasheet":{"rated_va":100000,"rated_line_v":480,"frequency_hz":60,"pole_pairs":2,"xd_pu":2.9,"xd_transient_pu":0.19,"xd_subtransient_pu":0.12,"xq_pu":1.7,"xq_subtransient_pu":0.15,"td_transient_s":0.1,"td_subtransient_s":0.01,"tq_subtransient_s":0.012,"inertia_kg_m2":1.5,"excitation":"PMG","sustained":{"current_pu":3,"duration_s":10}},
"regulator":{"gain":8,"integral_per_s":40,"exciter_time_s":0.05,"ceiling_v":1500},
"governor":{"no_load_rad_s":192.26547039969532,"droop_rad_s_per_nm":0.022206609902451054,"time_constant_s":0.15,"max_torque_nm":700}},"#;

/// The motor starts at a tenth of a second against a fan's torque.
fn island(generator: &str) -> String {
    let fan: Vec<String> = (0..=400)
        .map(|k| {
            let speed = 0.55 * f64::from(k);
            format!("[{speed},{}]", 60.0 * (speed / 200.0) * (speed / 200.0))
        })
        .collect();
    format!(
        r#""dynamics":{{{generator}"motors":[{{"element":"m","pole_pairs":2,"inertia_kg_m2":0.4,"load_torque_nm":[{}]}}],
"disconnected":["m"],"events":[{{"time_s":0.1,"connect":"m"}}],"watched":["zb","m"],"state_of_charge":0.375,
"initial_states":[{{"id":"rest","from":"equilibrium"}}],"settled":{{"over_s":1,"within":0.001}},
"horizon_s":5,"sample_s":0.01,"tolerance":1e-6,"emf_tol_v":1e-9,"max_solves":100000}}"#,
        fan.join(",")
    )
}

#[test]
fn a_motor_start_on_a_generator_reports_its_dips() {
    let nodes = r#","ma","mb","mc""#;
    let r = run("island", nodes, ISLAND, &[&island(SET)]);
    let r = receipt(&r);
    let first = assessed(r, 0);
    let dip = at(first, &["generator_dip"]);
    let phase = 480.0 / 3f64.sqrt();
    let near = |got: f64, want: f64| (got - want).abs() < 1e-4 * want;
    verdict(
        "island/dips",
        near(number(dip, &["lowest_v"]) / phase, 0.716_254_86)
            && near(number(dip, &["lowest_hz"]), 56.449)
            && near(number(first, &["dips", "dip"]), 1.0 - 0.716_254_86),
        &dip[..dip.len().min(200)],
    );
    let slip = settled("island/settles", first);
    let volts = number(first, &["outcome", "generator", "voltage_v"]);
    verdict(
        "island/end",
        near(volts, phase) && near(slip, 0.012_742),
        &format!("{volts} V, slip {slip}"),
    );
    let machine = at(r, &["dynamics", "generator"]);
    verdict(
        "island/recorded",
        near(number(machine, &["state_of_charge"]), 0.375) && machine.starts_with("{\"id\":\"g\""),
        &machine[..machine.len().min(200)],
    );
    // The static outputs are of the start: the set voltage, without the motor.
    let bus = bus_v(r);
    verdict(
        "island/static",
        near(bus, phase) && !r.contains("\"motors\":[{\"id\":\"m\""),
        &format!("{bus} V"),
    );
}

#[test]
fn a_regulator_waits_out_its_delay_and_taps_once() {
    const LINE: &str = r#"{"id":"s","kind":"ideal_source","pos":"a","neg":"gnd","emf":[240,0]},
{"id":"r","kind":"step_regulator","source":"a","load":"b","common":"gnd","ratio_per_step":0.00625,"tap":0,"z_ohm":[0.001,0]},
{"id":"load","kind":"impedance","a":"b","b":"gnd","z":[20,0]},
{"id":"idle","kind":"impedance","a":"c","b":"gnd","z":[1,0]}"#;
    // The source falls at 1 s to a voltage that one tap brings back.
    let taps = |name: &str, volts: f64| {
        let block = format!(
            r#""dynamics":{{"motors":[],"disconnected":[],
"regulators":[{{"element":"r","tap_min":-16,"tap_max":16,"setpoint_v":240,"bandwidth_v":3,"line_drop_ohm":[0,0],"delay_s":30,"repeat_delay_s":5}}],
"events":[{{"time_s":1,"source":"s","emf_v":[{volts},0]}}],"watched":["load"],"initial_states":[{{"id":"steady","from":"equilibrium"}}],
"settled":{{"over_s":35,"within":0.0001}},"horizon_s":75,"sample_s":0.5,"tolerance":1e-6,"emf_tol_v":1e-9,"max_solves":100000}}"#
        );
        let r = run(name, "", LINE, &[&block]);
        let list = at(receipt(&r), &["dynamics", "tap_changes"]);
        list[..=list.find(']').expect("the list's end")].to_string()
    };
    let one = taps("tap", 237.5);
    verdict(
        "tap/once-after-its-delay",
        one.matches("\"time_s\":").count() == 1
            && one.ends_with(",\"element\":\"r\",\"tap\":1}]")
            && (number(&one, &["time_s"]) - 31.0).abs() < 1e-9,
        &one,
    );
    // Still inside the band: nothing to wait for.
    let none = taps("no_tap", 239.0);
    verdict("tap/none-inside-the-band", none == "[]", &none);
}

#[test]
fn a_request_without_a_start_or_beside_another_state_is_refused() {
    let dip = sources(0.1, 0.9);
    let good = block(FLAT, &dip, RUNNING, 3.0);
    let bracket = block(FLAT, &dip, r#"{"id":"x","from":"stall_bracket"}"#, 3.0);
    let stall = r#""stall":{"motors":["m"]}"#;
    let word = block(FLAT, &dip, r#"{"id":"x","from":"steady"}"#, 3.0);
    let nobody = block(FLAT, &dip, "", 3.0);
    let twice = block(FLAT, &dip, &format!("{RUNNING},{RUNNING}"), 3.0);
    let heavy = block("[[0,150],[400,150]]", &dip, RUNNING, 3.0);
    let calm = block(FLAT, "", RUNNING, 3.0);
    let falling = block("[[10,1],[0,1]]", &dip, RUNNING, 3.0);
    let both = block(
        FLAT,
        r#"{"time_s":1,"connect":"m","disconnect":"m"}"#,
        RUNNING,
        3.0,
    );
    let source = block(FLAT, r#"{"time_s":1,"disconnect":"va"}"#, RUNNING, 3.0);
    let load = block(
        FLAT,
        &dip,
        r#"{"id":"x","from":"carried","slips":[{"element":"va","slip":1}]}"#,
        3.0,
    );
    let taps = r#""regulation":{"regulators":[],"max_tap_changes":5}"#;
    let set = good.replace("\"motors\"", &format!("{SET}\"motors\""));
    let stopped = block(FLAT, &sources(0.1, 0.3), RUNNING, 3.0);
    let loaded = format!("{WEAK}{LOADS}");
    let solve = SOLVE.split(",\n").next().expect("the nonlinear block");
    let cases: [Case; 14] = [
        ("bracket", WEAK, &[&bracket], 4, "acnet.stall_bracket_start"),
        (
            "stall",
            WEAK,
            &[&good, stall],
            4,
            "acnet.stall_bracket_start",
        ),
        ("word", WEAK, &[&word], 3, "acnet.input"),
        ("no-start", WEAK, &[&nobody], 3, "acnet.input"),
        ("one-id-twice", WEAK, &[&twice], 3, "acnet.input"),
        (
            "too-heavy",
            WEAK,
            &[&heavy],
            4,
            "acnet.equilibrium_not_found",
        ),
        ("calm", WEAK, &[&calm], 4, "acnet.bad_dynamics"),
        ("curve", WEAK, &[&falling], 4, "acnet.bad_dynamics"),
        ("two-changes", WEAK, &[&both], 3, "acnet.input"),
        ("a-source-out", WEAK, &[&source], 4, "acnet.unsupported"),
        ("slip-of-a-source", WEAK, &[&load], 3, "acnet.input"),
        ("taps", WEAK, &[&good, taps], 4, "acnet.unsupported"),
        ("set-without-machine", WEAK, &[&set], 3, "acnet.input"),
        // 6 kW of constant power is more than 30 % of the voltage carries.
        (
            "no-solution",
            &loaded,
            &[solve, &stopped],
            4,
            "\"dynamics_stopped\":{\"initial_state\":\"running\",\"time_s\":0.1}",
        ),
    ];
    for (name, elements, blocks, code, what) in cases {
        let r = run(name, "", elements, blocks);
        verdict(
            &format!("refused/{name}"),
            r.exit_code == code && r.stderr.contains(what) && r.stdout.is_empty(),
            &format!("exit {} {}", r.exit_code, r.stderr),
        );
    }
    // A solve that fails is that, and no finding of voltage collapse.
    let r = run("no-solution-words", "", &loaded, &[solve, &stopped]);
    verdict(
        "refused/no-solution-is-numerical",
        r.stderr.contains("\"code\":\"acnet.non_convergence\"")
            && r.stderr
                .contains("this is a numerical failure, not a physical finding")
            && !r.stderr.to_ascii_lowercase().contains("collapse"),
        &r.stderr,
    );
}
