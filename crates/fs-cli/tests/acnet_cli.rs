//! `frankensim acnet` (B-W0-ACNET-01): file-driven phasor network solves,
//! library/binary parity, and typed refusals with stable codes.

use std::path::PathBuf;
use std::process::Command;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn write(name: &str, body: &str) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("acnet_{name}.json"));
    std::fs::write(&path, body).unwrap();
    path
}

/// Split-phase service whose load-side neutral `m` reaches the source
/// neutral only through `zn` (a failing neutral).
fn lost_neutral(time_sign: &str, amplitude: &str) -> String {
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"{time_sign}","amplitude":"{amplitude}"}},
  "reference":"gnd","nodes":["gnd","l1","l2","m"],
  "elements":[
    {{"id":"leg1","kind":"ideal_source","pos":"l1","neg":"gnd","emf":[120,0]}},
    {{"id":"leg2","kind":"ideal_source","pos":"l2","neg":"gnd","emf":[-120,0]}},
    {{"id":"a","kind":"impedance","a":"l1","b":"m","z":[7.2,0]}},
    {{"id":"b","kind":"impedance","a":"l2","b":"m","z":[72,0]}},
    {{"id":"zn","kind":"impedance","a":"m","b":"gnd","z":[50,0]}}
  ]}}"#
    )
}

fn run(path: &PathBuf) -> fs_cli::CommandOutput {
    fs_cli::run([
        "acnet".to_string(),
        path.display().to_string(),
        "--json".to_string(),
    ])
}

/// The first number after `key` in `text`.
fn number_after(text: &str, key: &str) -> f64 {
    let start = text.find(key).expect("key present") + key.len();
    let tail = &text[start..];
    let end = tail
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E')))
        .unwrap_or(tail.len());
    tail[..end].parse().expect("number")
}

#[test]
fn solves_lost_neutral_and_matches_millman() {
    let path = write("lost_neutral", &lost_neutral("plus_j_omega_t", "rms"));
    let out = run(&path);
    verdict("solve/exit-ok", out.exit_code == 0, &out.stderr);
    let s = &out.stdout;
    verdict(
        "solve/envelope",
        s.starts_with(
            "{\"schema\":\"frankensim.cli.result.v1\",\"command\":\"acnet\",\"status\":\"ok\"",
        ),
        &s[..s.len().min(120)],
    );
    let vm = number_after(s, "\"node\":\"m\",\"v\":[");
    let expect = (120.0 / 7.2 + (-120.0) / 72.0) / (1.0 / 7.2 + 1.0 / 72.0 + 1.0 / 50.0);
    verdict(
        "solve/millman-neutral-shift",
        (vm - expect).abs() <= 1e-9 * expect.abs(),
        &format!("{vm} vs {expect}"),
    );
    verdict(
        "solve/held-leg-exact",
        s.contains("{\"node\":\"l1\",\"v\":[120.0,0.0]"),
        "ideal source node",
    );
    verdict(
        "solve/evidence-estimated-unknown-spread",
        s.contains("\"color\":\"estimated\"") && s.contains("\"uncertainty_state\":\"unknown\""),
        "never verified",
    );
    let binary = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(["acnet", &path.display().to_string(), "--json"])
        .output()
        .unwrap();
    verdict(
        "solve/library-binary-parity",
        binary.status.code() == Some(0) && String::from_utf8_lossy(&binary.stdout) == *s,
        "bytewise",
    );
}

/// A negative-zero component is written as `0.0`; strict canonical-JSON
/// readers refuse `-0.0`. The ideal source fixes `l2` to its emf exactly, so
/// the `-0.0` imaginary part reaches the report writer.
#[test]
fn reports_write_no_negative_zero() {
    let body =
        lost_neutral("plus_j_omega_t", "rms").replace("\"emf\":[-120,0]", "\"emf\":[-120,-0.0]");
    let out = run(&write("negative_zero", &body));
    let negative_zero = out.stdout.match_indices("-0.0").any(|(i, m)| {
        !out.stdout[i + m.len()..].starts_with(|c: char| c.is_ascii_digit() || c == 'e')
    });
    verdict(
        "negative-zero",
        out.exit_code == 0 && out.stdout.contains("\"v\":[-120.0,0.0]") && !negative_zero,
        &format!("exit {} {}", out.exit_code, out.stdout.trim()),
    );
}

#[test]
fn refusals_carry_stable_codes() {
    let cases: [(&str, String, u8, &str); 9] = [
        (
            // Every input and the solve are finite, but node l1 sits at the
            // 1e16 V emf, at or above 2^53, which strict canonical JSON
            // refuses: the run refuses instead of writing it.
            "report-out-of-range",
            lost_neutral("plus_j_omega_t", "rms").replace("\"emf\":[120,0]", "\"emf\":[1e16,0]"),
            4,
            "acnet.report_out_of_range",
        ),
        (
            // A 1e300 V source: its absorbed power (about 1e300 V x 2.7e298 A)
            // overflows, but the node voltages come first in the report and
            // are already past 2^53, so the run refuses there, never writing
            // `null` where a number belongs.
            "overflowing-report",
            lost_neutral("plus_j_omega_t", "rms").replace("\"emf\":[120,0]", "\"emf\":[1e300,0]"),
            4,
            "acnet.report_out_of_range",
        ),
        (
            "time-sign",
            lost_neutral("minus_i_omega_t", "rms"),
            4,
            "acnet.convention_mismatch",
        ),
        (
            "amplitude",
            lost_neutral("plus_j_omega_t", "peak"),
            4,
            "acnet.convention_mismatch",
        ),
        (
            "missing-convention",
            lost_neutral("plus_j_omega_t", "rms").replace(
                "\"convention\":{\"time_sign\":\"plus_j_omega_t\",\"amplitude\":\"rms\"},",
                "",
            ),
            3,
            "missing required field convention",
        ),
        (
            "kind-typo",
            lost_neutral("plus_j_omega_t", "rms").replace("\"kind\":\"impedance\",\"a\":\"m\"", "\"kind\":\"impedence\",\"a\":\"m\""),
            3,
            "did you mean \\\"impedance\\\"",
        ),
        (
            "unknown-field",
            lost_neutral("plus_j_omega_t", "rms").replace("\"z\":[50,0]", "\"z\":[50,0],\"length_m\":30"),
            3,
            "unknown field",
        ),
        (
            "schema",
            lost_neutral("plus_j_omega_t", "rms").replace("acnet.request.v1", "acnet.request.v9"),
            3,
            "request.schema",
        ),
        (
            "floating-island",
            lost_neutral("plus_j_omega_t", "rms")
                .replace("\"nodes\":[\"gnd\",\"l1\",\"l2\",\"m\"]", "\"nodes\":[\"gnd\",\"l1\",\"l2\",\"m\",\"p\",\"q\"]")
                .replace("\"z\":[50,0]}", "\"z\":[50,0]},{\"id\":\"pq\",\"kind\":\"impedance\",\"a\":\"p\",\"b\":\"q\",\"z\":[1,0]}"),
            4,
            "acnet.floating_island",
        ),
    ];
    for (name, body, code, needle) in cases {
        let path = write(name, &body);
        let out = run(&path);
        verdict(
            &format!("refuse/{name}"),
            out.exit_code == code && out.stdout.is_empty() && out.stderr.contains(needle),
            &format!("exit {} {}", out.exit_code, out.stderr.trim()),
        );
        if needle == "acnet.convention_mismatch" {
            // The built binary refuses the same request the same way.
            let binary = Command::new(env!("CARGO_BIN_EXE_frankensim"))
                .args(["acnet", &path.display().to_string(), "--json"])
                .output()
                .unwrap();
            verdict(
                &format!("refuse-binary/{name}"),
                binary.status.code() == Some(i32::from(code))
                    && binary.stdout.is_empty()
                    && String::from_utf8_lossy(&binary.stderr).contains(needle),
                &String::from_utf8_lossy(&binary.stderr),
            );
        }
    }
    let help = fs_cli::run(["acnet".to_string(), "--help".to_string()]);
    verdict(
        "help",
        help.exit_code == 0 && help.stdout.contains("plus_j_omega_t"),
        "documents the convention",
    );
}
