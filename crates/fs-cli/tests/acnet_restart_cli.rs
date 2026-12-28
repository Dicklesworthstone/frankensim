//! `frankensim acnet` on a network whose fixed point ends where Newton
//! cannot go on (FE beads fe-99wp and fe-btc5): the receipt says when the
//! state came from a second run, and is unchanged when it did not.
//! fs-acnet's own suite (`tests/nonlinear_restart.rs`) holds the oracles.

use std::path::PathBuf;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-restart\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

/// Constant-power loads of 800, 500 and 500 W from three 114 V lines to one
/// floating point, with `fixed_point` iterations at Anderson depth 4.
fn run(fixed_point: usize) -> fs_cli::CommandOutput {
    let mut elements = Vec::new();
    for (i, (emf, watts, ohms)) in [
        ("114,0", 800, "0.02,0.005"),
        ("-57,-98.726896031426", 500, "0.1,0.025"),
        ("-57,98.726896031426", 500, "0.5,0.125"),
    ]
    .into_iter()
    .enumerate()
    {
        elements.push(format!(
            r#"{{"id":"v{i}","kind":"ideal_source","pos":"s{i}","neg":"gnd","emf":[{emf}]}},
{{"id":"z{i}","kind":"impedance","a":"s{i}","b":"l{i}","z":[{ohms}]}},
{{"id":"load{i}","kind":"zip_load","a":"l{i}","b":"star","v_ref_v":120,"s_ref_va":[{watts},0],"zip_p":[0,0,1],"zip_q":[0,0,1],"v_min_v":60}}"#
        ));
    }
    let body = format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
"convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
"reference":"gnd","nodes":["gnd","l0","l1","l2","s0","s1","s2","star"],
"elements":[{}],
"nonlinear":{{"voltage_tol_v":1e-7,"power_tol_va":1e-7,"fixed_point_max_iterations":{fixed_point},"anderson_depth":4,"newton_max_iterations":40}}}}"#,
        elements.join(",")
    );
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("acnet_restart_{fixed_point}.json"));
    std::fs::write(&path, body).unwrap();
    fs_cli::run([
        "acnet".to_string(),
        path.display().to_string(),
        "--json".to_string(),
    ])
}

/// The receipt's node voltages, as printed.
fn voltages(text: &str) -> &str {
    let from = text.find("\"node_voltages\":").expect("node voltages");
    let end = text[from..].find("}]").expect("the list's end") + from;
    &text[from..end]
}

#[test]
fn the_receipt_names_a_second_run_and_only_that() {
    const NAMED: &str = ",\"restarted_from_linear_solve\":true,\"equilibrium_found\":true,";
    let linear = run(0);
    let capped = run(100);
    verdict(
        "both-settle",
        linear.exit_code == 0 && capped.exit_code == 0,
        &format!("{} {}", linear.stderr, capped.stderr),
    );
    verdict(
        "named-once",
        capped.stdout.contains(NAMED) && capped.stdout.contains("\"fixed_point_iterations\":100,"),
        &capped.stdout,
    );
    verdict(
        "absent-otherwise",
        !linear.stdout.contains("restarted_from_linear_solve"),
        &linear.stdout,
    );
    verdict(
        "the-same-state",
        voltages(&linear.stdout) == voltages(&capped.stdout),
        &format!(
            "{} / {}",
            voltages(&linear.stdout),
            voltages(&capped.stdout)
        ),
    );
}
