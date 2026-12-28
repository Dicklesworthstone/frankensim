//! `frankensim acnet` above fs-acnet's dense limit (FE bead B-W1-ACNET-09):
//! a 3,000-node chain against its closed form, the receipt's backend fields,
//! a small network's receipt without them, and the refusal of a nonsymmetric
//! matrix of that size. fs-acnet's own suite (`tests/sparse.rs`) holds the
//! numerical cases.

use std::fmt::Write as _;
use std::path::PathBuf;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-sparse\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn run(name: &str, body: &str) -> fs_cli::CommandOutput {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("acnet_sparse_{name}.json"));
    std::fs::write(&path, body).unwrap();
    let path = path.display().to_string();
    fs_cli::run(["acnet".to_string(), path, "--json".to_string()])
}

/// 120 V at `p0`, then `links` links of `0.01 + j0.02` ohm to `p{links}`, and
/// `more` elements.
fn chain(links: usize, more: &str) -> String {
    let mut nodes = String::from("\"gnd\"");
    let mut elements =
        String::from(r#"{"id":"s","kind":"ideal_source","pos":"p0","neg":"gnd","emf":[120,0]}"#);
    for k in 0..=links {
        let _ = write!(nodes, ",\"p{k}\"");
        if k > 0 {
            let _ = write!(
                elements,
                r#",{{"id":"z{k}","kind":"impedance","a":"p{}","b":"p{k}","z":[0.01,0.02]}}"#,
                k - 1
            );
        }
    }
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":[{nodes}],"elements":[{elements}{more}]}}"#
    )
}

/// The two numbers of the `[re, im]` after `key` in `text`.
fn complex_after(text: &str, key: &str) -> [f64; 2] {
    let at = text.find(key).expect("key present") + key.len();
    let tail = &text[at..];
    let body = &tail[1..tail.find(']').expect("a pair")];
    let mut parts = body.split(',').map(|n| n.parse().expect("number"));
    [parts.next().expect("re"), parts.next().expect("im")]
}

#[test]
fn a_network_past_the_dense_limit_is_solved_and_says_how() {
    const LINKS: usize = 3_000;
    let load =
        format!(r#",{{"id":"load","kind":"impedance","a":"p{LINKS}","b":"gnd","z":[30,60]}}"#);
    let out = run("chain", &chain(LINKS, &load));
    verdict("chain/exit", out.exit_code == 0, &out.stderr);
    // The links are 30 + j60 ohm in all, so the load holds half the voltage
    // and the middle of the chain three quarters of it.
    let v = |k: usize| complex_after(&out.stdout, &format!("{{\"node\":\"p{k}\",\"v\":"));
    let (end, middle) = (v(LINKS), v(LINKS / 2));
    let off = |[re, im]: [f64; 2], volts: f64| (re - volts).hypot(im);
    verdict(
        "chain/closed-form",
        off(end, 60.0) < 1e-6 && off(middle, 90.0) < 1e-6,
        &format!("{end:?} and {middle:?} V"),
    );
    let fields = [
        "\"unknowns\":3000,\"backend\":\"sparse_ldlt\",\"sparse_factor\":{\"nnz_matrix\":8998,",
        "\"pivots_delayed\":",
        "sparse-ldlt",
    ];
    let missing: Vec<&str> = fields
        .into_iter()
        .filter(|f| !out.stdout.contains(f))
        .collect();
    verdict(
        "chain/backend",
        missing.is_empty(),
        &format!("missing {missing:?}"),
    );

    let small = run(
        "small",
        &chain(
            3,
            r#",{"id":"load","kind":"impedance","a":"p3","b":"gnd","z":[1,0]}"#,
        ),
    );
    verdict(
        "small/backend",
        small.exit_code == 0
            && small
                .stdout
                .contains("\"unknowns\":3,\"backend\":\"dense_lu\",\"evidence\":")
            && !small.stdout.contains("sparse"),
        &small.stderr,
    );
}

#[test]
fn a_nonsymmetric_network_past_the_dense_limit_is_refused() {
    let motor = r#",{"id":"m","kind":"induction_motor","lines":["p2500","p2600","p2700"],"stator_ohm":[0.641,1.106],"magnetizing_ohm":[0,26.3],"rotor_ohm":[0.332,0.464],"slip":0.022}"#;
    let out = run("motor", &chain(3_000, motor));
    verdict(
        "motor/refused",
        out.exit_code == 4
            && out.stdout.is_empty()
            && out.stderr.contains("acnet.sparse_nonsymmetric")
            && out.stderr.contains("p2500")
            && out.stderr.contains("from elements"),
        &format!("exit {} {}", out.exit_code, out.stderr),
    );

    // Below the limit dense LU takes the same motor, and the receipt names it.
    let small = run(
        "small_motor",
        &chain(
            6,
            &motor
                .replace("p2500", "p2")
                .replace("p2600", "p4")
                .replace("p2700", "p6"),
        ),
    );
    let named = "\"nonreciprocal_elements\":[\"m\"]}";
    verdict(
        "motor/dense",
        small.exit_code == 0
            && small.stdout.contains("\"backend\":\"dense_lu\"")
            && small
                .stdout
                .contains("\"symmetry\":{\"class\":\"nonsymmetric\"")
            && small.stdout.contains(named),
        &small.stderr,
    );
    let plain = run("no_motor", &chain(6, ""));
    verdict(
        "no_motor/unnamed",
        plain.exit_code == 0 && !plain.stdout.contains("nonreciprocal"),
        &plain.stderr,
    );
}
