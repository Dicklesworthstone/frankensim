//! The `islands` block of `frankensim acnet` (FE bead B-W1-ACNET-05): what
//! an open switch leaves dead and what its capacitors held, what an opened
//! bond leaves ungrounded, both beside a receipt that is otherwise byte for
//! byte the one without the block; the earlier network solved linearly and
//! with the request's nonlinear controls; the appendix cases of a lost
//! neutral, a floating secondary with and without a measurement path, and the
//! neutral current; and each refusal with its code. fs-acnet's own suite
//! (`tests/islands.rs`) holds their closed forms.

use std::path::PathBuf;
use std::process::Command;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-islands\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn write(name: &str, body: &str) -> PathBuf {
    let path =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("acnet_islands_{name}.json"));
    std::fs::write(&path, body).unwrap();
    path
}

fn run(name: &str, body: &str) -> fs_cli::CommandOutput {
    let path = write(name, body).display().to_string();
    fs_cli::run(["acnet".to_string(), path, "--json".to_string()])
}

/// The number after `key` in `text`.
fn number_after(text: &str, key: &str) -> f64 {
    let tail = &text[text.find(key).expect("key present") + key.len()..];
    let end = tail
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E')))
        .unwrap_or(tail.len());
    tail[..end].parse().expect("number")
}

/// A 120 V source `s`, an open breaker, and a load and a capacitor of 20 ohm
/// reactance on the bus beyond it. `live` is an element on the source side.
fn breaker(live: &str, tail: &str) -> String {
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd","s","bus"],
  "elements":[
    {{"id":"vs","kind":"ideal_source","pos":"s","neg":"gnd","emf":[120,0]}},
    {{"id":"breaker","kind":"switch","a":"s","b":"bus","closed":false}},
    {{"id":"load","kind":"impedance","a":"bus","b":"gnd","z":[10,0]}},
    {{"id":"cap","kind":"impedance","a":"bus","b":"gnd","z":[0,-20]}}{live}
  ]{tail}}}"#
    )
}

const BEFORE: &str = r#","islands":{"before_switching":[{"id":"breaker","closed":true}]}"#;

/// C V_rms^2 = V^2 / (w Xc): the capacitor's energy at the voltage crest.
fn crest_joules() -> f64 {
    120.0 * 120.0 / (core::f64::consts::TAU * 60.0 * 20.0)
}

#[test]
fn a_dead_bus_reports_its_scope_and_its_charged_capacitor() {
    let plain = run("plain", &breaker("", ""));
    let with = run("before", &breaker("", BEFORE));
    verdict(
        "dead/exit",
        plain.exit_code == 0 && with.exit_code == 0,
        &format!("{} {}", plain.stderr, with.stderr),
    );
    let start = with.stdout.find("\"islands\":").expect("islands");
    let end = with.stdout.find("\"no_claim\":").expect("no_claim");
    verdict(
        "dead/receipt-otherwise-unchanged",
        !plain.stdout.contains("\"islands\"")
            && format!("{}{}", &with.stdout[..start], &with.stdout[end..]) == plain.stdout,
        "bytewise without the object",
    );
    let islands = &with.stdout[start..end];
    let joules = number_after(islands, "\"prefault_energy_j\":");
    verdict(
        "dead/stored-energy",
        (joules - crest_joules()).abs() < 1e-12 * crest_joules(),
        &format!("{joules} J against {} J", crest_joules()),
    );
    let expected = format!(
        "\"islands\":{{\"de_energized\":[{{\"nodes\":[\"bus\"],\"gauges\":[],\"open_switches\":[\"breaker\"],\"coupling_scope\":{{\"included\":[\"conduction\",\"coupling_within_declared_elements\"],\"excluded\":[\"undeclared_capacitive_coupling_to_energized_circuits\",\"undeclared_inductive_coupling_to_energized_circuits\",\"stored_energy\"]}},\"stored_energy\":{{\"status\":\"present\",\"elements\":[\"cap\"],\"prefault_energy_j\":{joules:?}}}}}],\"ungrounded_subnetworks\":[]}},"
    );
    verdict("dead/object", islands == expected, islands);

    // Without the earlier state the energy is a missing input.
    let without = run("no_before", &breaker("", r#","islands":{}"#));
    verdict(
        "dead/prefault-state-missing",
        without.exit_code == 0
            && without.stdout.contains(
                r#""stored_energy":{"status":"not_computed","missing_input":"prefault_state","elements":["cap"]}"#,
            ),
        &without.stdout,
    );

    // The built binary writes the same bytes.
    let path = write("binary", &breaker("", BEFORE)).display().to_string();
    let binary = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(["acnet", &path, "--json"])
        .output()
        .unwrap();
    verdict(
        "dead/binary-parity",
        binary.status.code() == Some(0) && String::from_utf8_lossy(&binary.stdout) == with.stdout,
        "bytewise",
    );
}

#[test]
fn the_earlier_network_is_solved_with_the_requests_nonlinear_controls() {
    let zip = r#",
    {"id":"zip","kind":"zip_load","a":"s","b":"gnd","v_ref_v":120,"s_ref_va":[600,0],"zip_p":[0,0,1],"zip_q":[0,0,1],"v_min_v":60}"#;
    let controls = r#","nonlinear":{"voltage_tol_v":1e-11,"power_tol_va":1e-7,"fixed_point_max_iterations":200,"anderson_depth":3,"newton_max_iterations":30}"#;
    let out = run("nonlinear", &breaker(zip, &format!("{controls}{BEFORE}")));
    verdict(
        "nonlinear/exit",
        out.exit_code == 0 && out.stdout.contains("\"islands\":"),
        &out.stderr,
    );
    let joules = number_after(&out.stdout, "\"prefault_energy_j\":");
    verdict(
        "nonlinear/stored-energy",
        (joules - crest_joules()).abs() < 1e-9 * crest_joules(),
        &format!("{joules} J against {} J", crest_joules()),
    );
}

/// An isolating unit whose secondary is bonded to the reference through a
/// switch.
fn bonded_secondary(bond_closed: bool) -> String {
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd","h","x1","x2"],
  "elements":[
    {{"id":"vs","kind":"ideal_source","pos":"h","neg":"gnd","emf":[480,0]}},
    {{"id":"t1","kind":"coupled_unit","s_rated_va":25000,
      "windings":[{{"id":"H","pos":"h","neg":"gnd","v_rated_v":480,"tap":1}},{{"id":"X","pos":"x1","neg":"x2","v_rated_v":480,"tap":1}}],
      "leakage":[{{"windings":["H","X"],"r_pct":1,"x_pct":2,"base":{{"s_va":25000,"taps":[1,1],"reference_temperature_c":75}}}}]}},
    {{"id":"load","kind":"impedance","a":"x1","b":"x2","z":[20,0]}},
    {{"id":"bond","kind":"switch","a":"x2","b":"gnd","closed":{bond_closed}}}
  ],"islands":{{}}}}"#
    )
}

#[test]
fn an_opened_bond_is_named_as_the_likely_cause() {
    let open = run("bond_open", &bonded_secondary(false));
    verdict(
        "ungrounded/open-bond",
        open.exit_code == 0
            && open.stdout.contains(
                r#""islands":{"de_energized":[],"ungrounded_subnetworks":[{"gauge":"x1","nodes":["x1","x2"],"likely_cause":{"cause":"open_switch","elements":["bond"]},"earth_referenced":{"status":"not_computed","missing_input":"earth_reference"}}]},"#,
            ),
        &format!("{}{}", open.stdout, open.stderr),
    );
    let closed = run("bond_closed", &bonded_secondary(true));
    verdict(
        "ungrounded/planted-bond-closed",
        closed.exit_code == 0
            && closed
                .stdout
                .contains(r#""islands":{"de_energized":[],"ungrounded_subnetworks":[]},"#),
        &format!("{}{}", closed.stdout, closed.stderr),
    );
}

/// The complex number written after `key` as `[re,im]`.
fn pair_after(text: &str, key: &str) -> [f64; 2] {
    let tail = &text[text.find(key).unwrap_or_else(|| panic!("{key} in {text}")) + key.len()..];
    let body = &tail[1..tail.find(']').expect("a closing bracket")];
    let (re, im) = body.split_once(',').expect("two parts");
    [re.parse().expect("real"), im.parse().expect("imaginary")]
}

fn volts(receipt: &str, node: &str) -> [f64; 2] {
    pair_after(receipt, &format!("{{\"node\":\"{node}\",\"v\":"))
}

/// `|a - b|`.
fn between(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn request(nodes: &str, elements: &str, tail: &str) -> String {
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":[{nodes}],"elements":[{elements}]{tail}}}"#
    )
}

#[test]
fn a_lost_neutral_divides_the_line_voltage() {
    // App. B.2 (no path) and B.2a: legs of 10 and 40 ohm, the neutral open,
    // a path of 25 or 1 ohm, at 120 V and at the band top. The voltages are
    // leg -+ V_n with V_n = (leg/10 - leg/40) / (1/10 + 1/40 + 1/R_p).
    for (name, leg, path, a, b) in [
        ("open", 120, None, 48.0, 192.0),
        ("path25", 120, Some(25), 720.0 / 11.0, 1920.0 / 11.0),
        ("path1", 120, Some(1), 112.0, 128.0),
        ("top25", 126, Some(25), 756.0 / 11.0, 2016.0 / 11.0),
        ("top1", 126, Some(1), 117.6, 134.4),
    ] {
        let path = path.map_or(String::new(), |r| {
            format!(r#",{{"id":"path","kind":"impedance","a":"n","b":"gnd","z":[{r},0]}}"#)
        });
        let body = request(
            r#""gnd","l1","l2","n""#,
            &format!(
                r#"{{"id":"s1","kind":"ideal_source","pos":"l1","neg":"gnd","emf":[{leg},0]}},
    {{"id":"s2","kind":"ideal_source","pos":"l2","neg":"gnd","emf":[-{leg},0]}},
    {{"id":"a","kind":"impedance","a":"l1","b":"n","z":[10,0]}},
    {{"id":"b","kind":"impedance","a":"l2","b":"n","z":[40,0]}},
    {{"id":"neutral","kind":"switch","a":"n","b":"gnd","closed":false}}{path}"#
            ),
            r#","islands":{}"#,
        );
        let out = run(&format!("lost_{name}"), &body);
        verdict("lost-neutral/exit", out.exit_code == 0, &out.stderr);
        let n = volts(&out.stdout, "n");
        let got = [
            between(volts(&out.stdout, "l1"), n),
            between(volts(&out.stdout, "l2"), n),
        ];
        verdict(
            &format!("lost-neutral/{name}"),
            (got[0] - a).abs() < 1e-9
                && (got[1] - b).abs() < 1e-9
                && out
                    .stdout
                    .contains(r#""islands":{"de_energized":[],"ungrounded_subnetworks":[]},"#),
            &format!("{got:?} V against {a} and {b} V"),
        );
    }
}

/// [`bonded_secondary`]'s unit with no bond, its lines named `x` and `y`.
fn secondary(x: &str, y: &str, more: &str, tail: &str) -> String {
    request(
        &format!(r#""gnd","h","{x}","{y}""#),
        &format!(
            r#"{{"id":"vs","kind":"ideal_source","pos":"h","neg":"gnd","emf":[480,0]}},
    {{"id":"t1","kind":"coupled_unit","s_rated_va":25000,
      "windings":[{{"id":"H","pos":"h","neg":"gnd","v_rated_v":480,"tap":1}},{{"id":"X","pos":"{x}","neg":"{y}","v_rated_v":480,"tap":1}}],
      "leakage":[{{"windings":["H","X"],"r_pct":1,"x_pct":2,"base":{{"s_va":25000,"taps":[1,1],"reference_temperature_c":75}}}}]}},
    {{"id":"load","kind":"impedance","a":"{x}","b":"{y}","z":[20,0]}}{more}"#
        ),
        &format!(r#","islands":{{}}{tail}"#),
    )
}

#[test]
fn a_floating_secondary_is_one_statement_in_three_places() {
    let out = run("floating", &secondary("x1", "x2", "", ""));
    let s = &out.stdout;
    verdict(
        "floating/statements",
        out.exit_code == 0
            && s.contains(
                r#""gauge_islands":[{"gauge":"x1","nodes":["x1","x2"],"link":"windings","voltages":"relative_to_gauge"}],"#,
            )
            && s.contains(r#""topology.floating_island_gauge_fixed""#)
            && !s.contains(r#""topology.no_floating_island""#)
            && s.contains(
                r#""ungrounded_subnetworks":[{"gauge":"x1","nodes":["x1","x2"],"likely_cause":{"cause":"no_bond","elements":["t1"]},"earth_referenced":{"status":"not_computed","missing_input":"earth_reference"}}]"#,
            ),
        &format!("{s}{}", out.stderr),
    );
    // R07: the line voltage and the current do not depend on which line is
    // held at 0 V. Under other names it is the other one.
    let other = run("floating_other", &secondary("y9", "a1", "", ""));
    let o = &other.stdout;
    let line = between(volts(s, "x1"), volts(s, "x2"));
    let amps = |text: &str| pair_after(text, r#"{"id":"load","currents_into_terminals":["#);
    // 480 V on 20 ohm behind 1 + j2 % of 9.216 ohm.
    let expect = 480.0 * 20.0 / 20.092_16_f64.hypot(0.184_32);
    verdict(
        "floating/gauge-shift",
        other.exit_code == 0
            && between(volts(s, "x1"), [0.0; 2]) <= 0.0
            && between(volts(o, "a1"), [0.0; 2]) <= 0.0
            && (line - expect).abs() < 1e-9
            && (between(volts(o, "y9"), volts(o, "a1")) - line).abs() < 1e-9
            && between(amps(s), amps(o)) < 1e-9,
        &format!("{line} V against {expect} V"),
    );

    // A quantity against earth needs an earth reference.
    let ask = r#","thevenin":[{"id":"x1","terminals":["x1"]}]"#;
    let refused = run("floating_asked", &secondary("x1", "x2", "", ask));
    verdict(
        "floating/earth-refused",
        refused.exit_code == 4 && refused.stderr.contains("acnet.island_common_mode"),
        &refused.stderr,
    );
    // Equal 1 Mohm measurement paths are one: half the line voltage on each
    // line, and 500 kohm behind either.
    let paths = r#",
    {"id":"m1","kind":"impedance","a":"x1","b":"gnd","z":[1000000,0]},
    {"id":"m2","kind":"impedance","a":"x2","b":"gnd","z":[1000000,0]}"#;
    let out = run("measured", &secondary("x1", "x2", paths, ask));
    let s = &out.stdout;
    verdict("measured/exit", out.exit_code == 0, &out.stderr);
    let [p, q] = ["x1", "x2"].map(|n| volts(s, n));
    let z = pair_after(s, r#""z_ohm":[["#);
    verdict(
        "measured/earth-reference",
        (p[0].hypot(p[1]) - expect / 2.0).abs() < 1e-3
            && between(p, [-q[0], -q[1]]) < 1e-3
            && (z[0] - 5e5).abs() < 0.1
            && s.contains(r#""gauge_islands":[],"#)
            && s.contains(r#""topology.no_floating_island""#)
            && s.contains(r#""ungrounded_subnetworks":[]"#),
        &format!("x1 {p:?} x2 {q:?} V, {z:?} ohm"),
    );
}

#[test]
fn the_neutral_carries_what_the_phases_do_not_cancel() {
    // App. B.6 on 208Y/120 V: 12 ohm on each loaded phase and 1 mohm in the
    // neutral, 0 A, 120 / 12.001 A and 120 / 12.002 A.
    for (name, on, amps) in [
        ("three", [true, true, true], 0.0),
        ("one", [true, false, false], 120.0 / 12.001),
        ("two", [true, true, false], 120.0 / 12.002),
    ] {
        let half = 60.0 * 3f64.sqrt();
        let phases: String = [[120.0, 0.0], [-60.0, -half], [-60.0, half]]
            .iter()
            .zip(on)
            .enumerate()
            .map(|(k, ([re, im], on))| {
                format!(
                    r#"{{"id":"e{k}","kind":"ideal_source","pos":"p{k}","neg":"gnd","emf":[{re:?},{im:?}]}},
    {{"id":"sw{k}","kind":"switch","a":"p{k}","b":"l{k}","closed":{on}}},
    {{"id":"load{k}","kind":"impedance","a":"l{k}","b":"n","z":[12,0]}},"#
                )
            })
            .collect();
        let body = request(
            r#""gnd","p0","p1","p2","l0","l1","l2","n""#,
            &format!(
                r#"{phases}{{"id":"neutral","kind":"impedance","a":"n","b":"gnd","z":[0.001,0]}}"#
            ),
            "",
        );
        let out = run(&format!("neutral_{name}"), &body);
        verdict("neutral/exit", out.exit_code == 0, &out.stderr);
        let i = pair_after(
            &out.stdout,
            r#"{"id":"neutral","currents_into_terminals":["#,
        );
        verdict(
            &format!("neutral/{name}"),
            (i[0].hypot(i[1]) - amps).abs() < 1e-9,
            &format!("{i:?} A against {amps} A"),
        );
    }
}

#[test]
fn what_a_capacitor_held_is_never_guessed() {
    // Two open switches in line: the bus was already dead before the second
    // one opened, so nobody has said what its capacitor held.
    let feeder = |cap: &str| {
        request(
            r#""gnd","s","mid","bus""#,
            &format!(
                r#"{{"id":"vs","kind":"ideal_source","pos":"s","neg":"gnd","emf":[120,0]}},
    {{"id":"first","kind":"switch","a":"s","b":"mid","closed":false}},
    {{"id":"second","kind":"switch","a":"mid","b":"bus","closed":false}},
    {{"id":"load","kind":"impedance","a":"mid","b":"gnd","z":[10,0]}},{cap}"#
            ),
            r#","islands":{"before_switching":[{"id":"second","closed":true}]}"#,
        )
    };
    let shunt = r#"{"id":"cap","kind":"impedance","a":"bus","b":"gnd","z":[0,-20]}"#;
    let out = run("dead_before", &feeder(shunt));
    verdict(
        "held/dead-before-too",
        out.exit_code == 0
            && out.stdout.contains(
                r#""stored_energy":{"status":"not_computed","missing_input":"prefault_state","elements":["cap"]}"#,
            )
            && !out.stdout.contains(r#""status":"uncharged""#),
        &format!("{}{}", out.stdout, out.stderr),
    );
    // The same capacitor written as a one-conductor series branch, fed before.
    let series = |x: i32| {
        breaker("", BEFORE).replace(
            r#""id":"cap","kind":"impedance","a":"bus","b":"gnd","z":[0,-20]"#,
            &format!(r#""id":"cap","kind":"series","from":["bus"],"to":["gnd"],"z":[[0,{x}]]"#),
        )
    };
    let out = run("series", &series(-20));
    verdict("held/series-exit", out.exit_code == 0, &out.stderr);
    let joules = number_after(&out.stdout, "\"prefault_energy_j\":");
    verdict(
        "held/series-capacitor",
        (joules - crest_joules()).abs() < 1e-12 * crest_joules()
            && out
                .stdout
                .contains(r#""status":"present","elements":["cap"]"#),
        &format!("{joules} J against {} J", crest_joules()),
    );
    // Planted: a coil in its place.
    let out = run("series_coil", &series(20));
    verdict(
        "held/planted-coil",
        out.stdout
            .contains(r#""stored_energy":{"status":"no_capacitance"}"#),
        &out.stdout,
    );
}

#[test]
fn each_phase_of_a_capacitor_bank_holds_its_own_energy() {
    // One element is a three-phase bank of 20 ohm per phase behind three
    // switches. Opened, each phase is a set of its own.
    let bank = |x: [i32; 3], earlier: &[&str]| {
        let lines: String = [[120.0, 0.0], [-60.0, -103.923], [-60.0, 103.923]]
            .iter()
            .enumerate()
            .map(|(k, [re, im])| {
                format!(
                    r#"{{"id":"e{k}","kind":"ideal_source","pos":"s{k}","neg":"gnd","emf":[{re:?},{im:?}]}},
    {{"id":"sw{k}","kind":"switch","a":"s{k}","b":"b{k}","closed":false}},"#
                )
            })
            .collect();
        let [p, q, r] = x;
        let closed: Vec<String> = earlier
            .iter()
            .map(|id| format!(r#"{{"id":"{id}","closed":true}}"#))
            .collect();
        request(
            r#""gnd","s0","s1","s2","b0","b1","b2""#,
            &format!(
                r#"{lines}{{"id":"bank","kind":"series","from":["b0","b1","b2"],"to":["gnd","gnd","gnd"],
      "z":[[0,{p}],[0,0],[0,0],[0,0],[0,{q}],[0,0],[0,0],[0,0],[0,{r}]]}}"#
            ),
            &format!(
                r#","islands":{{"before_switching":[{}]}}"#,
                closed.join(",")
            ),
        )
    };
    let all = ["sw0", "sw1", "sw2"];
    let out = run("bank", &bank([-20, -20, -20], &all));
    let key = r#""status":"present","elements":["bank"],"prefault_energy_j":"#;
    let held: Vec<f64> = out
        .stdout
        .split(key)
        .skip(1)
        .map(|t| number_after(&format!("{key}{t}"), key))
        .collect();
    verdict(
        "bank/each-phase",
        out.exit_code == 0
            && held.len() == 3
            && held
                .iter()
                .all(|j| (j - crest_joules()).abs() < 1e-5 * crest_joules()),
        &format!(
            "{held:?} J against {} J each {}",
            crest_joules(),
            out.stderr
        ),
    );
    // One phase was open before too: nobody has said what it held.
    let out = run("bank_open_phase", &bank([-20, -20, -20], &all[..2]));
    let s = &out.stdout;
    verdict(
        "bank/open-phase",
        s.matches(key).count() == 2
            && s.matches(r#""missing_input":"prefault_state","elements":["bank"]"#)
                .count()
                == 1,
        &format!("{s}{}", out.stderr),
    );
    // Planted: coils on two phases take nothing from the third's energy.
    let out = run("bank_coils", &bank([-20, 40, 60], &all));
    let s = &out.stdout;
    verdict(
        "bank/planted-coils",
        s.matches(key).count() == 1
            && (number_after(s, key) - crest_joules()).abs() < 1e-9 * crest_joules()
            && s.matches(r#"{"status":"no_capacitance"}"#).count() == 2,
        &format!("{s}{}", out.stderr),
    );
}

#[test]
fn a_bonded_screen_does_not_join_the_phases_of_a_cable() {
    // 1e-4 S from each phase to a screen that is bonded at both ends.
    let cable = |earlier: &[&str]| {
        let lines: String = [[120.0, 0.0], [-60.0, -103.923], [-60.0, 103.923]]
            .iter()
            .enumerate()
            .map(|(k, [re, im])| {
                format!(
                    r#"{{"id":"e{k}","kind":"ideal_source","pos":"s{k}","neg":"gnd","emf":[{re:?},{im:?}]}},
    {{"id":"sw{k}","kind":"switch","a":"s{k}","b":"b{k}","closed":false}},"#
                )
            })
            .collect();
        let matrix = |of: &dyn Fn(usize, usize) -> String| {
            let all: Vec<String> = (0..16).map(|i| of(i / 4, i % 4)).collect();
            all.join(",")
        };
        let z = matrix(&|r, s| if r == s { "[0.1,0]" } else { "[0,0]" }.to_string());
        let shunt = matrix(&|r, s| {
            match (r, s) {
                (3, 3) => "[0,3e-4]",
                _ if r == s => "[0,1e-4]",
                _ if r == 3 || s == 3 => "[0,-1e-4]",
                _ => "[0,0]",
            }
            .to_string()
        });
        let closed: Vec<String> = earlier
            .iter()
            .map(|id| format!(r#"{{"id":"{id}","closed":true}}"#))
            .collect();
        request(
            r#""gnd","s0","s1","s2","b0","b1","b2","n","t0","t1","t2","m""#,
            &format!(
                r#"{lines}{{"id":"bond_n","kind":"switch","a":"n","b":"gnd","closed":true}},
    {{"id":"bond_m","kind":"switch","a":"m","b":"gnd","closed":true}},
    {{"id":"cable","kind":"series","from":["b0","b1","b2","n"],"to":["t0","t1","t2","m"],
      "z":[{z}],"shunt_half":[{shunt}]}}"#
            ),
            &format!(
                r#","islands":{{"before_switching":[{}]}}"#,
                closed.join(",")
            ),
        )
    };
    let own = 2.0 * 120.0 * 120.0 * 1e-4 / (core::f64::consts::TAU * 60.0);
    let key = r#""status":"present","elements":["cable"],"prefault_energy_j":"#;
    let unknown = r#""missing_input":"prefault_state","elements":["cable"]"#;
    for (case, earlier) in [("three", &["sw0", "sw1", "sw2"][..]), ("one", &["sw0"])] {
        let path = write(&format!("screen_{case}"), &cable(earlier));
        let out = Command::new(env!("CARGO_BIN_EXE_frankensim"))
            .args(["acnet", &path.display().to_string(), "--json"])
            .output()
            .unwrap();
        let said = String::from_utf8(out.stdout).unwrap();
        let held: Vec<f64> = said
            .split(key)
            .skip(1)
            .map(|t| number_after(&format!("{key}{t}"), key))
            .collect();
        verdict(
            &format!("screen/{case}-fed-before"),
            out.status.code() == Some(0)
                && held.len() == earlier.len()
                && held.iter().all(|j| (j - own).abs() < 1e-5 * own)
                && said.matches(unknown).count() == 3 - earlier.len(),
            &format!("{held:?} J against {own} J each: {said}"),
        );
    }
}

#[test]
fn a_floating_winding_is_named_beside_a_fault_and_a_nonlinear_load() {
    // The unit's secondary floats while the primary is faulted, and while a
    // constant-power load on it is solved by iteration.
    let gauge = r#""topology.floating_island_gauge_fixed""#;
    let none = r#""topology.no_floating_island""#;
    let fault = r#","faults":[{"id":"f","branches":[{"id":"g","from":"h2","to":"gnd"}]}]"#;
    let feeder = r#",
    {"id":"feeder","kind":"impedance","a":"h","b":"h2","z":[0.1,0.1]}"#;
    let zip = r#",
    {"id":"zip","kind":"zip_load","a":"x1","b":"x2","v_ref_v":480,"s_ref_va":[1000,300],"zip_p":[0,0,1],"zip_q":[0,0,1],"v_min_v":300}"#;
    let nonlinear = r#","nonlinear":{"voltage_tol_v":1e-9,"power_tol_va":1e-6,"fixed_point_max_iterations":200,"anderson_depth":3,"newton_max_iterations":30}"#;
    let bond = r#",
    {"id":"bond","kind":"ideal_connection","a":"x2","b":"gnd"}"#;
    let with_feeder = |body: String| body.replace(r#""gnd","h","#, r#""gnd","h","h2","#);
    let faulted =
        |more: &str| with_feeder(secondary("x1", "x2", &format!("{feeder}{more}"), fault));
    for (name, body, floats) in [
        ("fault", faulted(""), true),
        ("fault_bonded", faulted(bond), false),
        ("nonlinear", secondary("x1", "x2", zip, nonlinear), true),
        (
            "nonlinear_bonded",
            secondary("x1", "x2", &format!("{zip}{bond}"), nonlinear),
            false,
        ),
    ] {
        let out = run(&format!("named_{name}"), &body);
        let s = &out.stdout;
        let (named, denied) = (s.contains(gauge), s.contains(none));
        verdict(
            &format!("named/{name}"),
            out.exit_code == 0 && named == floats && denied != floats,
            &format!("{named} {denied} {}", out.stderr),
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)] // A table of refusals.
fn island_refusals_carry_stable_codes() {
    let subtransient = r#",
    {"id":"m","kind":"subtransient_source","pos":"s","neg":"gnd","x_d_pp_pu":0.2,"base_kva":10,"base_v":120}"#;
    let cases: [(&str, String, u8, [&str; 2]); 9] = [
        (
            "unknown-field",
            breaker("", r#","islands":{"after":[]}"#),
            3,
            ["acnet.input", "islands: unknown field"],
        ),
        (
            "no-switch-named",
            breaker("", r#","islands":{"before_switching":[]}"#),
            3,
            ["acnet.input", "islands.before_switching names no switch"],
        ),
        (
            "not-a-switch",
            breaker(
                "",
                r#","islands":{"before_switching":[{"id":"load","closed":true}]}"#,
            ),
            3,
            ["acnet.input", "names no switch"],
        ),
        (
            "position-not-boolean",
            breaker(
                "",
                r#","islands":{"before_switching":[{"id":"breaker","closed":1}]}"#,
            ),
            3,
            [
                "acnet.input",
                "islands.before_switching[0].closed must be a boolean",
            ],
        ),
        (
            "same-position",
            breaker(
                "",
                r#","islands":{"before_switching":[{"id":"breaker","closed":false}]}"#,
            ),
            3,
            ["acnet.input", "is not in another position in the request"],
        ),
        (
            "named-twice",
            breaker(
                "",
                r#","islands":{"before_switching":[{"id":"breaker","closed":true},{"id":"breaker","closed":true}]}"#,
            ),
            3,
            ["acnet.input", "islands.before_switching[1]"],
        ),
        (
            "with-a-subtransient-source",
            breaker(subtransient, BEFORE),
            4,
            [
                "acnet.unsupported",
                "islands.before_switching with a subtransient_source",
            ],
        ),
        (
            "with-fault-preparation",
            breaker(
                "",
                r#","islands":{},"faults":[{"id":"f","branches":[{"id":"b","from":"s","to":"gnd","z_ohm":[1,0]}]}],"fault_preparation":{"regime":"first_cycle","prefault":"solved","loads":[],"motors":[],"controls":[]}"#,
            ),
            4,
            ["acnet.unsupported", "islands with fault_preparation"],
        ),
        (
            // Closing the bus onto a second source at another EMF.
            "earlier-network-refused",
            breaker(
                r#",
    {"id":"v2","kind":"ideal_source","pos":"bus","neg":"gnd","emf":[121,0]}"#,
                BEFORE,
            ),
            4,
            [
                "acnet.inconsistent_ideal_source",
                "islands.before_switching",
            ],
        ),
    ];
    for (name, body, code, needles) in cases {
        let out = run(&format!("refuse_{name}"), &body);
        verdict(
            &format!("refuse/{name}"),
            out.exit_code == code
                && out.stdout.is_empty()
                && needles.iter().all(|n| out.stderr.contains(n)),
            &format!("exit {} {}", out.exit_code, out.stderr.trim()),
        );
    }
    // A subtransient source is refused only with an earlier state.
    let out = run("subtransient", &breaker(subtransient, r#","islands":{}"#));
    verdict("subtransient-alone", out.exit_code == 0, &out.stderr);
    let help = fs_cli::run(["acnet".to_string(), "--help".to_string()]);
    verdict(
        "help",
        help.stdout
            .contains("islands {before_switching? [{id, closed}]}"),
        "documents the block",
    );
}
