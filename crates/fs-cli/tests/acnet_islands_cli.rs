//! The `islands` block of `frankensim acnet` (FE bead B-W1-ACNET-05): what
//! an open switch leaves dead and what its capacitors held, what an opened
//! bond leaves ungrounded, both beside a receipt that is otherwise byte for
//! byte the one without the block; the earlier network solved linearly and
//! with the request's nonlinear controls; and each refusal with its code.
//! fs-acnet's own suite (`tests/islands.rs`) holds the appendix cases.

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
