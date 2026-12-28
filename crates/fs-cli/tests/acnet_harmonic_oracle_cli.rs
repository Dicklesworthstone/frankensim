//! `frankensim acnet` against fs-phs's harmonic response (FE bead
//! B-W1-ACNET-07). fs-acnet's `tests/harmonic_oracle.rs` compares four networks
//! at three frequencies; this holds one of them, with its source turned by
//! 30 degrees, through the request and the receipt.
//!
//! fs-phs answers in peaks of `exp(-i w t)`, the receipt in RMS of
//! `exp(+j w t)`: divide by sqrt(2) and conjugate. Leaving out either fails.
//! Agreement is between two solvers of the same linear equations.

use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};
use std::path::PathBuf;

use fs_math::c64::C64;
use fs_phs::circuit::{Branch, CircuitGraph, assemble_circuit_with_mutual_inductance};
use fs_phs::harmonic::{HarmonicBudget, HarmonicModel};

const W: f64 = 2.0 * PI * 60.0;
/// The bound fs-acnet's `oracle_tolerances.json` registers for both.
const RELATIVE: f64 = 1e-12;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-harmonic-oracle\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn emf() -> C64 {
    let (sin, cos) = (PI / 6.0).sin_cos();
    C64::new(120.0 * cos, 120.0 * sin)
}

/// The voltage of `m` and the current of the series R-C branch, from the
/// receipt.
fn receipt() -> [C64; 2] {
    let e = emf();
    let body = format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
"convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},"reference":"gnd","nodes":["gnd","m","s"],
"elements":[{{"id":"e","kind":"ideal_source","pos":"s","neg":"gnd","emf":[{:?},{:?}]}},
{{"id":"feeder","kind":"impedance","a":"s","b":"m","z":[0.1,{:?}]}},
{{"id":"load_r","kind":"impedance","a":"m","b":"gnd","z":[10,0]}},
{{"id":"load_rc","kind":"impedance","a":"m","b":"gnd","z":[5,{:?}]}}]}}"#,
        e.re,
        e.im,
        W * 2e-4,
        -1.0 / (W * 1e-4)
    );
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("acnet_harmonic_oracle.json");
    std::fs::write(&path, body).unwrap();
    let out = fs_cli::run([
        "acnet".to_string(),
        path.display().to_string(),
        "--json".to_string(),
    ]);
    verdict("exit", out.exit_code == 0, &out.stderr);
    let pair = |row: &str, key: &str| {
        let row = &out.stdout[out.stdout.find(row).expect("the row")..];
        let tail = &row[row.find(key).expect("the pair") + key.len()..];
        let mut parts = tail[..tail.find(']').expect("its end")].split(',');
        let mut next = || {
            parts
                .next()
                .expect("two numbers")
                .parse()
                .expect("a number")
        };
        C64::new(next(), next())
    };
    [
        pair("{\"node\":\"m\"", "\"v\":["),
        pair("{\"id\":\"load_rc\"", "\"currents_into_terminals\":[["),
    ]
}

/// The same two from fs-phs, as peaks of `exp(-i w t)`.
fn harmonic() -> [C64; 2] {
    // 0 gnd, 1 s, 2 m, 3 inside the feeder, 4 inside the R-C branch.
    let graph = CircuitGraph {
        node_count: 5,
        branches: vec![
            (1, 3, Branch::Resistor { ohms: 0.1 }),
            (3, 2, Branch::Inductor { henries: 2e-4 }),
            (2, 0, Branch::Resistor { ohms: 10.0 }),
            (2, 4, Branch::Resistor { ohms: 5.0 }),
            (4, 0, Branch::Capacitor { farads: 1e-4 }),
            (1, 0, Branch::VoltageSource { port: 0 }),
        ],
        transformers: vec![],
    };
    let circuit = assemble_circuit_with_mutual_inductance(&graph, &[]).expect("circuit");
    let budget = HarmonicBudget {
        max_dimension: 64,
        max_dense_bytes: 2_000_000,
        max_dense_work: 4_000_000,
        relative_residual_tolerance: 1e-13,
    };
    let model = HarmonicModel::from_descriptor(&circuit.system, budget, || false).expect("model");
    let response = model
        .factor(W, || false)
        .and_then(|f| f.response(&[emf().scale(SQRT_2).conj()], || false))
        .expect("response");
    let at = |node: usize| response.state[circuit.node_potential_index[node - 1]];
    [at(2), (at(2) - at(4)).scale(1.0 / 5.0)]
}

#[test]
fn the_receipt_is_the_harmonic_response_in_its_own_convention() {
    let (ours, theirs) = (receipt(), harmonic());
    let apart = |map: fn(C64) -> C64| {
        (ours.iter().zip(theirs))
            .map(|(a, b)| (*a - map(b)).abs() / a.abs())
            .fold(0.0, f64::max)
    };
    let mapped = apart(|z| z.scale(FRAC_1_SQRT_2).conj());
    verdict("agrees", mapped <= RELATIVE, &format!("{mapped:e}"));
    // The magnitude of the voltage, worked by hand.
    let volts = ours[0].abs();
    verdict(
        "by-hand",
        (volts - 119.046_533_740_603_64).abs() < 1e-9,
        &format!("{volts} V"),
    );
    let no_conjugate = apart(|z| z.scale(FRAC_1_SQRT_2));
    let no_rms = apart(C64::conj);
    verdict(
        "half-a-mapping-fails",
        no_conjugate > 0.1 && no_rms > 0.1,
        &format!("{no_conjugate}, {no_rms}"),
    );
}
