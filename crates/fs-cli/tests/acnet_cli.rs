//! `frankensim acnet` (B-W0-ACNET-01): file-driven phasor network solves,
//! library/binary parity, and typed refusals with stable codes. Ideal
//! connections report their KCL currents or `ideal_loop` (B-W1-ACNET-02
//! slice 1).
//!
//! The `line` and `remote_return` kinds (B-W1-LINE-01 slice 4) run on a
//! synthetic linear-resistivity card, authored for these tests and not
//! measured metal. The real copper and aluminum cards at each of their points
//! are checked in xtask's `matdb_pack_cli` consumer test.
//!
//! The `thevenin` and `faults` studies and the `subtransient_source` kind
//! (B-W1-ACNET-02 slice 4) run App. B.1 through the verb, against its
//! closed form and bitwise against fs-acnet called directly.

use std::path::{Path, PathBuf};
use std::process::Command;

use fs_acnet::line::{
    BundleConductor, cradled_positions, segment_impedance, touching_pitch, triplexed_positions,
};
use fs_acnet::{
    Element, ElementKind, FaultBranch, FaultReport, NetworkSpec, PhasorConvention, TerminalCurrent,
    TheveninAtBus,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::hash_bytes;
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialStateId, NormalizedMaterialCardPack, NormalizedPack,
    ObservationDataset, PropertyClaim, PropertyKey, PropertyValue, Provenance, UncertaintyModel,
};
use fs_material::conductor::{ELECTRICAL_RESISTIVITY_DIMS, ELECTRICAL_RESISTIVITY_PROPERTY};
use fs_math::c64::C64;
use fs_qty::Temperature;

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

fn run(path: &Path) -> fs_cli::CommandOutput {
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

/// Ideal connections report what KCL forces through them (B-W1-ACNET-02
/// slice 1). The 10 A load returns over two jumpers in parallel, a loop
/// whose split is `ideal_loop`, then over the bond to gnd, a bridge that
/// carries all of it.
#[test]
fn ideal_connections_report_bridge_currents_and_loops() {
    let body = r#"{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{"time_sign":"plus_j_omega_t","amplitude":"rms"},
  "reference":"gnd","nodes":["gnd","l1","m","x"],
  "elements":[
    {"id":"leg1","kind":"ideal_source","pos":"l1","neg":"gnd","emf":[120,0]},
    {"id":"load","kind":"impedance","a":"l1","b":"m","z":[12,0]},
    {"id":"j1","kind":"ideal_connection","a":"m","b":"x"},
    {"id":"j2","kind":"switch","a":"x","b":"m","closed":true},
    {"id":"bond","kind":"ideal_connection","a":"x","b":"gnd"}
  ]}"#;
    let out = run(&write("ideal_constraints", body));
    let s = &out.stdout;
    let bond = number_after(s, "\"id\":\"bond\",\"currents_into_terminals\":[[");
    verdict(
        "ideal/bond-carries-the-return",
        out.exit_code == 0 && (bond - 10.0).abs() <= 1e-12,
        &format!("{bond} vs 10 A; {}", out.stderr),
    );
    verdict(
        "ideal/parallel-jumpers-are-a-loop",
        ["j1", "j2"].iter().all(|id| {
            s.contains(&format!(
                "{{\"id\":\"{id}\",\"currents_into_terminals\":null,\"indeterminate\":\"ideal_loop\",\"power_absorbed\":{{\"p_w\":0.0,\"q_var\":0.0}}}}"
            ))
        }),
        s,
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

// The FS-K3 `line` descriptor (B-W1-LINE-01 slice 4).

/// The synthetic card's law: rho(T) = RHO_20 (1 + ALPHA (T - 293.15 K)).
const RHO_20: f64 = 1.724e-8;
const ALPHA: f64 = 3.9e-3;
const SOURCE: &str =
    "authored linear-resistivity fixture for the acnet line verb, not measured metal";
const LICENSE: &str = "CC0: authored synthetic test data";
/// One straight 30 m segment of 1.0265 mm radius wire.
const LENGTH: f64 = 30.0;
const RADIUS: f64 = 1.0265e-3;
const SPACING: f64 = 4.0e-3;
const MU_0: f64 = 1.256_637_062_12e-6;

fn rho(kelvin: f64) -> f64 {
    RHO_20 * (1.0 + ALPHA * (kelvin - 293.15))
}

/// The synthetic card, rho(T) on T in [290, 400] K at 101325 Pa, written as
/// a canonical pack. Returns its path and the card's content hash.
fn card_pack() -> (PathBuf, String) {
    let provenance = || Provenance {
        source: SOURCE.into(),
        license: LICENSE.into(),
        artifact: None,
    };
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new(ELECTRICAL_RESISTIVITY_PROPERTY, ELECTRICAL_RESISTIVITY_DIMS),
            value: PropertyValue::Curve {
                abscissa: "T".into(),
                abscissa_dims: Temperature::DIMS,
                knots: vec![(290.0, rho(290.0)), (400.0, rho(400.0))],
                dims: ELECTRICAL_RESISTIVITY_DIMS,
            },
            validity: ValidityDomain::unconstrained()
                .with("T", 290.0, 400.0)
                .with("pressure", 101_325.0, 101_325.0),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::LinearInside,
            observations: Vec::new(),
            provenance: provenance(),
        })
        .unwrap();
    claims
        .register_observation(ObservationDataset {
            specimen: "authored synthetic fixture".into(),
            method: "analytic law, authored for tests".into(),
            artifact: hash_bytes(SOURCE.as_bytes()),
            caveats: "not measured; test data only".into(),
            provenance: provenance(),
        })
        .unwrap();
    let pack = NormalizedPack::new(
        "synthetic-acnet-line-fixture",
        "test-fixture-v1",
        hash_bytes(b"synthetic analytic data"),
        LICENSE,
        claims,
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    let card = NormalizedMaterialCardPack::new(
        MaterialStateId {
            chemistry: "synthetic conductor".into(),
            phase: "solid".into(),
            process: "authored linear resistivity".into(),
            revision: 0,
        },
        pack,
    )
    .unwrap();
    let hex = card.card().content_hash().to_hex();
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("acnet_line_card.fsmcdpk");
    std::fs::write(&path, card.to_bytes()).unwrap();
    (path, hex)
}

/// One conductor on the synthetic card at `kelvin`, with an explicit
/// position when given.
fn wire(card: &str, kelvin: f64, position: Option<[f64; 2]>) -> String {
    let position = position.map_or(String::new(), |[x, y]| {
        format!(r#""position_m":[{x:?},{y:?}],"#)
    });
    format!(
        r#"{{{position}"radius_m":{RADIUS:?},"material":{{"card":"{card}","state":[{{"name":"T","value":"{kelvin} K","kind":"legacy"}},{{"name":"pressure","value":"101325 Pa","kind":"legacy"}}]}}}}"#
    )
}

/// A 20 A current source drives a two-wire line shorted at its far end, so
/// V(src) = 20 A times the loop impedance.
fn loop_request(card: &str, kelvin: f64) -> String {
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd","src","far_l","far_n"],
  "tolerances":{{"bundle_current_imbalance":1e-9}},
  "elements":[
    {{"id":"drive","kind":"current_source","from":"gnd","to":"src","current":[20,0]}},
    {{"id":"line","kind":"line","from":["src","gnd"],"to":["far_l","far_n"],"length_m":{LENGTH:?},
      "raceway":"nonmetallic","arrangement":{{"kind":"explicit"}},
      "conductors":[{},{}]}},
    {{"id":"short","kind":"ideal_connection","a":"far_l","b":"far_n"}}
  ]}}"#,
        wire(card, kelvin, Some([0.0, 0.0])),
        wire(card, kelvin, Some([SPACING, 0.0])),
    )
}

/// Three conductors placed by `arrangement`: 10 A out on the first, back on
/// the other two.
fn three_wire_request(card: &str, arrangement: &str) -> String {
    let w = wire(card, 333.15, None);
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd","a","b","c","fa","fb","fc"],
  "tolerances":{{"bundle_current_imbalance":1e-9}},
  "elements":[
    {{"id":"drive","kind":"current_source","from":"gnd","to":"a","current":[10,0]}},
    {{"id":"line","kind":"line","from":["a","b","c"],"to":["fa","fb","fc"],"length_m":{LENGTH:?},
      "raceway":"none","arrangement":{arrangement},"conductors":[{w},{w},{w}]}},
    {{"id":"ab","kind":"ideal_connection","a":"fa","b":"fb"}},
    {{"id":"bc","kind":"ideal_connection","a":"fb","b":"fc"}},
    {{"id":"rb","kind":"impedance","a":"b","b":"gnd","z":[1,0]}},
    {{"id":"rc","kind":"impedance","a":"c","b":"gnd","z":[1,0]}}
  ]}}"#
    )
}

fn run_line(path: &Path, packs: &[&PathBuf]) -> fs_cli::CommandOutput {
    let mut args = vec!["acnet".to_string(), path.display().to_string()];
    for pack in packs {
        args.push("--materials".into());
        args.push(pack.display().to_string());
    }
    args.push("--json".into());
    fs_cli::run(args)
}

/// The first `n` numbers after `key`, skipping brackets and commas.
fn numbers_after(text: &str, key: &str, n: usize) -> Vec<f64> {
    let mut tail = &text[text.find(key).expect("key present") + key.len()..];
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        tail = tail.trim_start_matches(['[', ']', ',', ' ']);
        let end = tail
            .find(|c: char| !(c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E')))
            .unwrap_or(tail.len());
        out.push(tail[..end].parse().expect("number"));
        tail = &tail[end..];
    }
    out
}

#[test]
fn line_resolves_its_card_and_stamps_the_kernel() {
    let (pack, card) = card_pack();
    let kelvin = 333.15;
    let path = write("line_loop", &loop_request(&card, kelvin));
    let out = run_line(&path, &[&pack]);
    verdict("line/exit-ok", out.exit_code == 0, &out.stderr);
    let s = &out.stdout;
    let resistivity = number_after(s, "\"resistivity_ohm_m\":");
    verdict(
        "line/card-resistivity",
        (resistivity - rho(kelvin)).abs() <= 1e-14 * rho(kelvin),
        &format!(
            "{resistivity:e} vs the card law {:e} at {kelvin} K",
            rho(kelvin)
        ),
    );
    let kernel = segment_impedance(
        &[[0.0, 0.0], [SPACING, 0.0]].map(|position_m| BundleConductor {
            position_m,
            radius_m: RADIUS,
            resistivity_ohm_m: resistivity,
            stranding: None,
        }),
        LENGTH,
        60.0,
    )
    .unwrap();
    let z = numbers_after(s, "\"z_ohm\":", 8);
    let same = kernel
        .z_ohm
        .iter()
        .zip(z.chunks(2))
        .all(|(k, p)| k.re.to_bits() == p[0].to_bits() && k.im.to_bits() == p[1].to_bits());
    verdict(
        "line/kernel-parity",
        same,
        &format!("verb {z:?} vs fs-acnet {:?}", kernel.z_ohm),
    );
    let loop_z = kernel.z_ohm[0] - kernel.z_ohm[1] - kernel.z_ohm[2] + kernel.z_ohm[3];
    let v = numbers_after(s, "\"node\":\"src\",\"v\":", 2);
    let drop = C64::new(v[0], v[1]);
    let expected = loop_z * C64::from_re(20.0);
    verdict(
        "line/loop-drop",
        (drop - expected).abs() <= 1e-12 * expected.abs(),
        &format!("V(src) {drop:?} vs 20 A x Z_loop {expected:?}"),
    );
    // Re Z_loop is the two skin resistances: 2 R_dc (1 + rv^4/192 - ...).
    let r_dc = resistivity * LENGTH / (core::f64::consts::PI * RADIUS * RADIUS);
    let rv = RADIUS * (2.0 * core::f64::consts::PI * 60.0 * MU_0 / resistivity).sqrt();
    let rise = rv.powi(4) / 192.0;
    let residual = drop.re / (40.0 * r_dc) - 1.0 - rise;
    verdict(
        "line/drop-closed-form",
        residual.abs() <= rv.powi(8) / 1000.0 + 1e-12,
        &format!(
            "Re V {:e} V vs 20 A x 2 rho l / (pi r^2) = {:e} V; skin rise {rise:e}, residual {residual:e}",
            drop.re,
            40.0 * r_dc
        ),
    );
    verdict(
        "line/labels-and-gmd",
        s.contains("\"labels\":{\"proximity\":\"not_modelled\",\"ac_resistance\":\"skin_only\",\"inter_segment_coupling\":\"not_stamped\"}")
            && s.contains("\"gmd_validity\":{\"state\":\"closes\",\"tolerance\":1e-9}")
            && s.contains("\"internal_inductance_model\":\"bessel_exact\""),
        &format!(
            "imbalance {}",
            number_after(s, "\"bundle_current_imbalance\":")
        ),
    );
    verdict(
        "line/cards-used",
        s.contains(&format!("\"cards_used\":[{{\"card\":\"{card}\""))
            && s.contains("\"used_by\":[\"line[0]\",\"line[1]\"]")
            && s.contains("\"remote_returns\":[]"),
        "the one card, shared by both conductors",
    );
    let binary = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args([
            "acnet",
            &path.display().to_string(),
            "--materials",
            &pack.display().to_string(),
            "--json",
        ])
        .output()
        .unwrap();
    verdict(
        "line/library-binary-parity",
        binary.status.code() == Some(0) && String::from_utf8_lossy(&binary.stdout) == *s,
        "bytewise",
    );
}

#[test]
fn line_arrangements_place_their_conductors() {
    let (pack, card) = card_pack();
    let insulation = 0.38e-3;
    let pitch = touching_pitch(2.0 * RADIUS, insulation).unwrap();
    let flat = run_line(
        &write(
            "line_flat",
            &three_wire_request(
                &card,
                &format!(r#"{{"kind":"flat","insulation_thickness_m":{insulation:?}}}"#),
            ),
        ),
        &[&pack],
    );
    verdict(
        "line/flat-admitted",
        flat.exit_code == 0,
        &format!("exit {} {}", flat.exit_code, flat.stderr),
    );
    let echoed = number_after(
        &flat.stdout,
        "\"arrangement\":{\"kind\":\"flat\",\"pitch_m\":",
    );
    let third = numbers_after(&flat.stdout, "\"index\":2,\"position_m\":", 2);
    verdict(
        "line/flat-touching",
        flat.exit_code == 0
            && echoed.to_bits() == pitch.to_bits()
            && third[0].to_bits() == (2.0 * pitch).to_bits()
            && third[1].to_bits() == 0.0_f64.to_bits(),
        &format!(
            "exit {} pitch {echoed} third {third:?} {}",
            flat.exit_code, flat.stderr
        ),
    );
    for (name, arrangement, expected) in [
        (
            "triplexed",
            r#"{"kind":"triplexed","pitch_m":3.1e-3}"#.to_string(),
            triplexed_positions(3.1e-3).unwrap(),
        ),
        (
            "cradled",
            r#"{"kind":"cradled","pitch_m":3.1e-3,"raceway_inner_diameter_m":9e-3}"#.to_string(),
            cradled_positions(3.1e-3, 9e-3).unwrap(),
        ),
    ] {
        let out = run_line(
            &write(
                &format!("line_{name}"),
                &three_wire_request(&card, &arrangement),
            ),
            &[&pack],
        );
        verdict(
            &format!("line/{name}-admitted"),
            out.exit_code == 0,
            &format!("exit {} {}", out.exit_code, out.stderr),
        );
        let placed: Vec<Vec<f64>> = (0..3)
            .map(|i| numbers_after(&out.stdout, &format!("\"index\":{i},\"position_m\":"), 2))
            .collect();
        let same = placed.iter().zip(expected).all(|(got, want)| {
            got[0].to_bits() == want[0].to_bits() && got[1].to_bits() == want[1].to_bits()
        });
        verdict(
            &format!("line/{name}-positions"),
            out.exit_code == 0 && same && out.stdout.contains("\"state\":\"closes\""),
            &format!("{placed:?} vs {expected:?} {}", out.stderr),
        );
    }
}

/// A bolted line-to-EGC fault whose current returns partly through a bonded
/// remote path: the bundle no longer closes, and the remote path is the
/// labelled resistive bound.
#[test]
fn remote_return_is_a_labelled_bound_and_the_bundle_leaves() {
    let (pack, card) = card_pack();
    let body = format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd","src","fault","egc_far"],
  "tolerances":{{"bundle_current_imbalance":1e-6}},
  "elements":[
    {{"id":"source","kind":"ideal_source","pos":"src","neg":"gnd","emf":[120,0]}},
    {{"id":"line","kind":"line","from":["src","gnd"],"to":["fault","egc_far"],"length_m":{LENGTH:?},
      "raceway":"none","arrangement":{{"kind":"explicit"}},"conductors":[{},{}]}},
    {{"id":"bolted","kind":"ideal_connection","a":"fault","b":"egc_far"}},
    {{"id":"pipe","kind":"remote_return","a":"egc_far","b":"gnd","resistance_ohm":0.5,
      "geometry":{{"path_length_m":40.0,"distance_from_bundle_m":2.5}}}}
  ]}}"#,
        wire(&card, 333.15, Some([0.0, 0.0])),
        wire(&card, 333.15, Some([SPACING, 0.0])),
    );
    let out = run_line(&write("line_remote", &body), &[&pack]);
    let s = &out.stdout;
    let line = numbers_after(s, "\"id\":\"line\",\"currents_into_terminals\":", 4);
    let pipe = numbers_after(s, "\"id\":\"pipe\",\"currents_into_terminals\":", 2);
    let i0 = C64::new(line[0], line[1]);
    let i1 = C64::new(line[2], line[3]);
    let expected = C64::new(pipe[0], pipe[1]).abs() / i0.abs().max(i1.abs());
    let imbalance = number_after(s, "\"bundle_current_imbalance\":");
    verdict(
        "line/gmd-leaves",
        out.exit_code == 0
            && (imbalance - expected).abs() <= 1e-12
            && s.contains("\"gmd_validity\":{\"state\":\"leaves_bundle\",\"tolerance\":1e-6,\"loop_inductance_checks\":\"unsupported_configuration(remote_return_inductive_coupling)\"}"),
        &format!("imbalance {imbalance} vs |I_pipe| / max |i| {expected}; {}", out.stderr),
    );
    verdict(
        "line/remote-bound",
        s.contains("\"remote_returns\":[{\"id\":\"pipe\",\"a\":\"egc_far\",\"b\":\"gnd\",\"resistance_ohm\":0.5,\"geometry\":{\"path_length_m\":40.0,\"distance_from_bundle_m\":2.5},\"labels\":{\"remote_return_inductance\":\"bound_resistive_only\"}"),
        "the declared return, its echoed geometry and its label",
    );
}

/// Each refused request: name, body, whether the card pack is supplied, the
/// exit code and a needle in the diagnostic.
type RefusalCase = (&'static str, String, bool, u8, &'static str);

/// The unsupported configurations: exit 4 with their stable names.
fn configuration_refusals(card: &str, base: &str) -> [RefusalCase; 5] {
    let explicit = r#""arrangement":{"kind":"explicit"}"#;
    [
        (
            "magnetic-raceway",
            base.replace("\"nonmetallic\"", "\"magnetic\""),
            true,
            4,
            "unsupported_configuration(magnetic_raceway)",
        ),
        (
            "metallic-raceway",
            base.replace("\"nonmetallic\"", "\"nonmagnetic_metallic\""),
            true,
            4,
            "unsupported_configuration(metallic_raceway)",
        ),
        (
            "random-in-conduit",
            base.replace(explicit, r#""arrangement":{"kind":"random_in_conduit"}"#),
            true,
            4,
            "unsupported_configuration(random_in_conduit)",
        ),
        (
            "remote-return-geometry",
            base.replace(
                r#"{"id":"short","kind":"ideal_connection","a":"far_l","b":"far_n"}"#,
                r#"{"id":"short","kind":"ideal_connection","a":"far_l","b":"far_n"},{"id":"pipe","kind":"remote_return","a":"far_n","b":"gnd","resistance_ohm":0.5}"#,
            ),
            true,
            4,
            "unsupported_configuration(remote_return_geometry)",
        ),
        (
            "cradle-does-not-fit",
            three_wire_request(
                card,
                r#"{"kind":"cradled","pitch_m":3.1e-3,"raceway_inner_diameter_m":6e-3}"#,
            ),
            true,
            4,
            "unsupported_configuration(cradled_does_not_fit)",
        ),
    ]
}

/// The card-domain, missing-card and malformed-input refusals.
fn input_refusals(card: &str, base: &str) -> [RefusalCase; 8] {
    [
        (
            "below-the-card",
            loop_request(card, 289.0),
            true,
            4,
            "acnet.line_material_out_of_domain",
        ),
        (
            "above-the-card",
            loop_request(card, 401.0),
            true,
            4,
            "acnet.line_material_out_of_domain",
        ),
        (
            "card-not-supplied",
            base.to_string(),
            false,
            3,
            "acnet.line_card_not_supplied",
        ),
        (
            "no-tolerance",
            base.replace(r#""tolerances":{"bundle_current_imbalance":1e-9},"#, ""),
            true,
            3,
            "no default tolerance",
        ),
        (
            "position-with-helper",
            three_wire_request(card, r#"{"kind":"flat","pitch_m":3e-3}"#).replacen(
                r#"{"radius_m""#,
                r#"{"position_m":[0,0],"radius_m""#,
                1,
            ),
            true,
            3,
            "the arrangement places the conductors",
        ),
        (
            "gmr-factor-above-one",
            base.replacen(
                r#""radius_m""#,
                r#""stranding":{"area_eff_m2":3e-6,"gmr_factor":1.5},"radius_m""#,
                1,
            ),
            true,
            3,
            "acnet.line_input",
        ),
        (
            "bad-card-hash",
            base.replace(card, "not-a-hash"),
            true,
            3,
            "64-hex card content hash",
        ),
        (
            "unknown-raceway",
            base.replace("\"nonmetallic\"", "\"pvc\""),
            true,
            3,
            "is not none, nonmetallic",
        ),
    ]
}

#[test]
fn line_refusals_carry_stable_codes() {
    let (pack, card) = card_pack();
    let base = loop_request(&card, 333.15);
    let cases = configuration_refusals(&card, &base)
        .into_iter()
        .chain(input_refusals(&card, &base));
    for (name, body, with_pack, code, needle) in cases {
        let path = write(&format!("line_refuse_{name}"), &body);
        let packs: &[&PathBuf] = if with_pack { &[&pack] } else { &[] };
        let out = run_line(&path, packs);
        verdict(
            &format!("line-refuse/{name}"),
            out.exit_code == code && out.stdout.is_empty() && out.stderr.contains(needle),
            &format!("exit {} {}", out.exit_code, out.stderr.trim()),
        );
    }
    let usage = fs_cli::run([
        "acnet".to_string(),
        write("line_usage", &base).display().to_string(),
        "--materials".to_string(),
    ]);
    verdict(
        "line-refuse/materials-without-path",
        usage.exit_code == 2 && usage.stderr.contains("acnet.usage"),
        &format!("exit {}", usage.exit_code),
    );
}

// Thevenin and fault studies, and the subtransient source (B-W1-ACNET-02
// slice 4).

fn with_cx<T>(f: impl FnOnce(&Cx<'_>) -> T) -> T {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0,
                kernel_id: 4100,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

/// App. B.1's phases and their EMF angles in degrees.
const PHASES: [(&str, f64); 3] = [("a", 0.0), ("b", -120.0), ("c", 120.0)];

/// App. B.1's per-phase source EMF at `pu` of 480 V.
fn b1_emf(pu: f64, deg: f64) -> C64 {
    let v = pu * 480.0 / 3.0_f64.sqrt();
    let r = deg.to_radians();
    C64::new(v * r.cos(), v * r.sin())
}

/// The 2,000 kVA, 480 V transformer's reactance at `z_pct`, in ohms.
fn b1_x_t(z_pct: f64) -> f64 {
    z_pct * 480.0 * 480.0 / 2.0e6
}

/// App. B.1's switchboard: per phase, an ideal source at `pu` behind the
/// transformer reactance, and with `motors` the 1,500 kVA group of X''d
/// 0.17 as a `subtransient_source`. `studies` follows the elements.
fn b1_request(z_pct: f64, pu: f64, motors: bool, studies: &str) -> String {
    let mut elements = Vec::new();
    for (p, deg) in PHASES {
        let emf = b1_emf(pu, deg);
        elements.push(format!(
            r#"{{"id":"v{p}","kind":"ideal_source","pos":"s{p}","neg":"gnd","emf":[{:?},{:?}]}}"#,
            emf.re, emf.im
        ));
        elements.push(format!(
            r#"{{"id":"x{p}","kind":"impedance","a":"s{p}","b":"{p}","z":[0,{:?}]}}"#,
            b1_x_t(z_pct)
        ));
        if motors {
            elements.push(format!(
                r#"{{"id":"m{p}","kind":"subtransient_source","pos":"{p}","neg":"gnd","x_d_pp_pu":0.17,"base_kva":1500,"base_v":480}}"#
            ));
        }
    }
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd","sa","sb","sc","a","b","c"],
  "elements":[{}]{studies}}}"#,
        elements.join(",")
    )
}

/// The same switchboard for fs-acnet directly; each motor is a Thevenin
/// source with the given E'' behind 0.17 x 480^2 / 1.5e6 ohms.
fn b1_spec(z_pct: f64, pu: f64, motor_emfs: Option<[C64; 3]>) -> NetworkSpec {
    let mut elements = Vec::new();
    for (i, (p, deg)) in PHASES.into_iter().enumerate() {
        elements.push(Element {
            id: format!("v{p}"),
            kind: ElementKind::IdealSource {
                pos: format!("s{p}"),
                neg: "gnd".into(),
                emf: b1_emf(pu, deg),
            },
        });
        elements.push(Element {
            id: format!("x{p}"),
            kind: ElementKind::Impedance {
                a: format!("s{p}"),
                b: p.into(),
                z: C64::new(0.0, b1_x_t(z_pct)),
            },
        });
        if let Some(e) = motor_emfs {
            elements.push(Element {
                id: format!("m{p}"),
                kind: ElementKind::TheveninSource {
                    pos: p.into(),
                    neg: "gnd".into(),
                    emf: e[i],
                    z: C64::new(0.0, 0.17 * 480.0 * 480.0 / 1.5e6),
                },
            });
        }
    }
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: ["gnd", "sa", "sb", "sc", "a", "b", "c"]
            .map(String::from)
            .to_vec(),
        elements,
    }
}

/// App. B.1's eight corner cases: name, %Z, prefault pu, with the motor
/// group, the closed-form bolted current per phase, and B.1's printed value
/// (fs-acnet's conformance `b1_cases`).
fn b1_cases() -> [(&'static str, f64, f64, bool, f64, f64); 8] {
    let i_fl = 2.0e6 / (3.0_f64.sqrt() * 480.0);
    let i_m = 1.5e6 / (3.0_f64.sqrt() * 480.0 * 0.17);
    let (c57, ul) = (0.0575 * 0.925, 0.0575 * 0.90);
    [
        ("c57-nameplate", 0.0575, 1.0, false, i_fl / 0.0575, 41_837.0),
        ("c57-z-low", c57, 1.0, false, i_fl / c57, 45_229.0),
        ("c57-corner", c57, 1.05, false, 1.05 * i_fl / c57, 47_490.0),
        ("ul1561-z-low", ul, 1.0, false, i_fl / ul, 46_486.0),
        ("ul1561-corner", ul, 1.05, false, 1.05 * i_fl / ul, 48_810.0),
        (
            "c57-nameplate-motors",
            0.0575,
            1.0,
            true,
            i_fl / 0.0575 + i_m,
            52_450.0,
        ),
        (
            "c57-z-low-motors",
            c57,
            1.0,
            true,
            i_fl / c57 + i_m,
            55_842.0,
        ),
        (
            "c57-corner-motors",
            c57,
            1.05,
            true,
            1.05 * (i_fl / c57 + i_m),
            58_634.0,
        ),
    ]
}

/// A Thevenin study at the three phases, the pairwise three-phase fault
/// (its CA closes a bolted loop) and phase a to ground.
const B1_STUDIES: &str = r#","thevenin":[{"id":"abc","terminals":["a","b","c"]}],
  "faults":[
    {"id":"3ph","branches":[{"id":"ab","from":"a","to":"b"},{"id":"bc","from":"b","to":"c"},{"id":"ca","from":"c","to":"a"}]},
    {"id":"lg-a","branches":[{"id":"ag","from":"a","to":"gnd"}]}]"#;

/// The receipt from object `{"id":"<id>",<next>` on.
fn object_from<'a>(s: &'a str, id: &str, next: &str) -> &'a str {
    let key = format!("{{\"id\":\"{id}\",\"{next}\"");
    &s[s.find(&key).expect("object present in the receipt")..]
}

/// The complex number right after `key`.
fn complex_after(text: &str, key: &str) -> C64 {
    let v = numbers_after(text, key, 2);
    C64::new(v[0], v[1])
}

/// A fault terminal's current into the fault and its stated magnitude.
fn terminal(fault: &str, node: &str) -> (C64, f64) {
    let key = format!("{{\"node\":\"{node}\",\"current_into_fault\":");
    let at = &fault[fault.find(&key).expect("terminal present")..];
    (
        complex_after(at, &key),
        number_after(at, "\"magnitude_a\":"),
    )
}

/// Bitwise, but for the sign of zero: receipts write `-0.0` as `0.0`.
fn same(a: C64, b: C64) -> bool {
    let bits = |x: f64| if x == 0.0 { 0 } else { x.to_bits() };
    bits(a.re) == bits(b.re) && bits(a.im) == bits(b.im)
}

/// fs-acnet's current into the fault at `node`; NaN when it is missing or
/// indeterminate, so the parity verdict fails and shows it.
fn computed(f: &FaultReport, node: &str) -> C64 {
    match f
        .terminals
        .iter()
        .find(|t| t.node == node)
        .map(|t| t.current_into_fault)
    {
        Some(TerminalCurrent::Computed(c)) => c,
        _ => C64::new(f64::NAN, f64::NAN),
    }
}

fn bolted(id: &str, from: &str, to: &str) -> FaultBranch {
    FaultBranch {
        id: id.into(),
        from: from.into(),
        to: to.into(),
        z_ohm: C64::ZERO,
    }
}

#[test]
fn subtransient_source_converts_its_basis_and_holds_v_pre() {
    let x_ohm = 0.17 * 480.0 * 480.0 / 1.5e6;
    let i_m = 1.5e6 / (3.0_f64.sqrt() * 480.0 * 0.17);
    let plain = run(&write("b1_plain", &b1_request(0.0575, 1.0, false, "")));
    let out = run(&write("b1_motors", &b1_request(0.0575, 1.0, true, "")));
    let s = &out.stdout;
    verdict(
        "subtransient/exit-ok",
        out.exit_code == 0 && plain.exit_code == 0,
        &format!("{} {}", out.stderr, plain.stderr),
    );
    let ma = object_from(s, "ma", "pos");
    verdict(
        "subtransient/basis-echoed-and-ohms",
        ma.starts_with(&format!(
            "{{\"id\":\"ma\",\"pos\":\"a\",\"neg\":\"gnd\",\"basis\":{{\"x_d_pp_pu\":0.17,\"base_kva\":1500.0,\"base_v\":480.0}},\"z_ohm\":[0.0,{x_ohm:?}]"
        )),
        &ma[..ma.len().min(200)],
    );
    for (p, _) in PHASES {
        let motor = object_from(s, &format!("m{p}"), "pos");
        let e_pp = complex_after(motor, "\"e_pp\":{\"v\":");
        let v_pre = complex_after(&plain.stdout, &format!("{{\"node\":\"{p}\",\"v\":"));
        verdict(
            &format!("subtransient/e-pp-is-the-no-load-v-pre/{p}"),
            same(e_pp, v_pre) && motor.contains("\"label\":\"as_declared(v_pre)\""),
            &format!("{e_pp:?} vs {v_pre:?}"),
        );
        let i = complex_after(
            s,
            &format!("{{\"id\":\"m{p}\",\"currents_into_terminals\":"),
        );
        verdict(
            &format!("subtransient/no-prefault-current/{p}"),
            i.abs() <= 1e-12 * i_m,
            &format!("{i:?}"),
        );
        let v = complex_after(s, &format!("{{\"node\":\"{p}\",\"v\":"));
        verdict(
            &format!("subtransient/prefault-state-unchanged/{p}"),
            (v - v_pre).abs() <= 1e-12 * v_pre.abs(),
            &format!("{v:?} vs {v_pre:?}"),
        );
    }
    let lost = run(&write(
        "lost_neutral_no_studies",
        &lost_neutral("plus_j_omega_t", "rms"),
    ));
    verdict(
        "studies/empty-when-unused",
        lost.stdout.contains(
            "\"cards_used\":[],\"subtransient_sources\":[],\"thevenin\":[],\"faults\":[],\"no_claim\"",
        ),
        &lost.stdout[lost.stdout.len().saturating_sub(300)..],
    );
}

/// App. B.1 at all eight corners through the verb, each motor group a
/// `subtransient_source`: the closed form and B.1's printed values, the
/// receipt's labels and diagnoses, and fs-acnet called directly with the
/// receipt's E'' (bitwise).
#[test]
fn faults_through_the_verb_reproduce_b1_and_the_library() {
    for (name, z_pct, pu, motors, want, printed) in b1_cases() {
        let out = run(&write(
            &format!("b1_{name}"),
            &b1_request(z_pct, pu, motors, B1_STUDIES),
        ));
        let s = &out.stdout;
        verdict(
            &format!("b1-verb/{name}/exit-ok"),
            out.exit_code == 0,
            &out.stderr,
        );
        let three = object_from(s, "3ph", "method");
        let lg = object_from(s, "lg-a", "method");
        let currents: Vec<(C64, f64)> = PHASES.iter().map(|(p, _)| terminal(three, p)).collect();
        verdict(
            &format!("b1-verb/{name}/three-phase-closed-form"),
            currents.iter().all(|&(i, m)| {
                m.to_bits() == i.abs().to_bits()
                    && (m - want).abs() <= 1e-12 * want
                    && (m - printed).abs() <= 1.0
            }),
            &format!("{currents:?} vs {want} (printed {printed})"),
        );
        let (i_lg, m_lg) = terminal(lg, "a");
        verdict(
            &format!("b1-verb/{name}/line-to-ground-closed-form"),
            (m_lg - want).abs() <= 1e-12 * want,
            &format!("{i_lg:?} vs {want}"),
        );
        verdict(
            &format!("b1-verb/{name}/labels-and-loop-diagnosis"),
            three.starts_with(
                "{\"id\":\"3ph\",\"method\":\"compensation_incidence\",\"fault_model\":\"as_declared(fixed_linear)\",\"columns\":2,",
            ) && three.contains(
                "\"diagnoses\":[{\"code\":\"redundant_constraint\",\"kind\":\"loop\",\"branch\":\"ca\",\"terminals\":[\"c\",\"a\"]}]",
            ) && ["ab\",\"from\":\"a\",\"to\":\"b", "bc\",\"from\":\"b\",\"to\":\"c", "ca\",\"from\":\"c\",\"to\":\"a"]
                .iter()
                .all(|b| {
                    three.contains(&format!(
                        "{{\"id\":\"{b}\",\"z_ohm\":[0.0,0.0],\"currents_into_terminals\":null,\"indeterminate\":\"bolted_loop\""
                    ))
                })
                && lg.contains("\"diagnoses\":[],")
                && three.contains("\"predicates\":[")
                && three.contains("fault.fixed_linear_as_declared"),
            &three[..three.len().min(400)],
        );

        // fs-acnet directly, each motor at the receipt's E''.
        let emfs = motors.then(|| {
            PHASES.map(|(p, _)| {
                complex_after(object_from(s, &format!("m{p}"), "pos"), "\"e_pp\":{\"v\":")
            })
        });
        let spec = b1_spec(z_pct, pu, emfs);
        let (lib_three, lib_lg, lib_t): (FaultReport, FaultReport, TheveninAtBus) = with_cx(|cx| {
            let network = fs_acnet::factor(&spec, cx).unwrap();
            let three = network
                .fault(
                    &[
                        bolted("ab", "a", "b"),
                        bolted("bc", "b", "c"),
                        bolted("ca", "c", "a"),
                    ],
                    cx,
                )
                .unwrap();
            let lg = network.fault(&[bolted("ag", "a", "gnd")], cx).unwrap();
            let t = network
                .thevenin(&["a".into(), "b".into(), "c".into()], cx)
                .unwrap();
            (three, lg, t)
        });
        let thevenin = object_from(s, "abc", "terminals");
        let v_open = numbers_after(thevenin, "\"v_open\":", 6);
        let z_ohm = numbers_after(thevenin, "\"z_ohm\":", 18);
        let mut pairs: Vec<(C64, C64)> = PHASES
            .iter()
            .enumerate()
            .map(|(k, (p, _))| (currents[k].0, computed(&lib_three, p)))
            .collect();
        pairs.push((i_lg, computed(&lib_lg, "a")));
        pairs.extend((0..3).map(|k| (C64::new(v_open[2 * k], v_open[2 * k + 1]), lib_t.v_open[k])));
        pairs.extend((0..9).map(|k| (C64::new(z_ohm[2 * k], z_ohm[2 * k + 1]), lib_t.z_ohm[k])));
        let differ: Vec<_> = pairs.iter().filter(|(v, l)| !same(*v, *l)).collect();
        verdict(
            &format!("b1-verb/{name}/library-parity-bitwise"),
            differ.is_empty(),
            &format!("terminal currents, v_open and z_ohm; differ (verb, library): {differ:?}"),
        );
        // Phase a to ground is |V_open / Z_aa| of the same receipt.
        let by_thevenin = (C64::new(v_open[0], v_open[1]) / C64::new(z_ohm[0], z_ohm[1])).abs();
        verdict(
            &format!("b1-verb/{name}/fault-equals-thevenin"),
            (m_lg - by_thevenin).abs() <= 1e-12 * by_thevenin,
            &format!("{m_lg} vs {by_thevenin}"),
        );
    }
}

/// An explicit zero `z_ohm`, of either sign, is the omitted (bolted) branch:
/// one path for one fault, so the receipts are byte for byte the same. A
/// 1 mohm branch is not bolted and closes no loop.
#[test]
fn explicit_zero_fault_impedance_is_the_bolted_branch() {
    let receipt = |name: &str, zs: [&str; 3]| {
        let b = |id: &str, from: &str, to: &str, z: &str| {
            format!(r#"{{"id":"{id}","from":"{from}","to":"{to}"{z}}}"#)
        };
        let studies = format!(
            r#","faults":[{{"id":"f","branches":[{},{},{}]}}]"#,
            b("ab", "a", "b", zs[0]),
            b("bc", "b", "c", zs[1]),
            b("ca", "c", "a", zs[2])
        );
        run(&write(
            &format!("bolted_{name}"),
            &b1_request(0.0575, 1.0, true, &studies),
        ))
    };
    let omitted = receipt("omitted", ["", "", ""]);
    let zero = receipt("zero", [r#","z_ohm":[0,0]"#; 3]);
    let negative = receipt(
        "negative_zero",
        [
            r#","z_ohm":[-0.0,0]"#,
            r#","z_ohm":[0,-0.0]"#,
            r#","z_ohm":[-0.0,-0.0]"#,
        ],
    );
    let resistive = receipt("one_milliohm", [r#","z_ohm":[0.001,0]"#, "", ""]);
    verdict(
        "bolted/omitted-closes-the-loop",
        omitted.exit_code == 0
            && omitted
                .stdout
                .contains("\"kind\":\"loop\",\"branch\":\"ca\""),
        &omitted.stderr,
    );
    verdict(
        "bolted/explicit-zero-is-the-omitted-branch",
        zero.exit_code == 0 && zero.stdout == omitted.stdout,
        &zero.stderr,
    );
    verdict(
        "bolted/negative-zero-is-the-omitted-branch",
        negative.exit_code == 0 && negative.stdout == omitted.stdout,
        &negative.stderr,
    );
    verdict(
        "bolted/a-milliohm-is-not-bolted",
        resistive.exit_code == 0
            && resistive.stdout != omitted.stdout
            && !resistive.stdout.contains("\"kind\":\"loop\""),
        &resistive.stderr,
    );
}

/// A bolted branch across one node group (the jumpers join `m` and `x`) is
/// a `fault_across_ideal_connection` diagnosis with no column; the
/// post-fault network is the steady state, byte for byte.
#[test]
fn a_fault_across_an_ideal_connection_is_diagnosed() {
    let body = r#"{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{"time_sign":"plus_j_omega_t","amplitude":"rms"},
  "reference":"gnd","nodes":["gnd","l1","m","x"],
  "elements":[
    {"id":"leg1","kind":"ideal_source","pos":"l1","neg":"gnd","emf":[120,0]},
    {"id":"load","kind":"impedance","a":"l1","b":"m","z":[12,0]},
    {"id":"j1","kind":"ideal_connection","a":"m","b":"x"},
    {"id":"bond","kind":"ideal_connection","a":"x","b":"gnd"}
  ],
  "faults":[{"id":"f","branches":[{"id":"mx","from":"m","to":"x"}]}]}"#;
    let out = run(&write("fault_across_ideal_connection", body));
    let s = &out.stdout;
    let fault = object_from(s, "f", "method");
    let voltages = |text: &str| {
        let start = text.find("\"node_voltages\":").expect("voltages present");
        let end = start + text[start..].find("],").expect("voltages end");
        text[start..end].to_string()
    };
    verdict(
        "across/diagnosed-without-a-column",
        out.exit_code == 0
            && fault.contains("\"columns\":0,")
            && fault.contains(
                "\"diagnoses\":[{\"code\":\"redundant_constraint\",\"kind\":\"fault_across_ideal_connection\",\"branch\":\"mx\",\"terminals\":[\"m\",\"x\"]}]",
            )
            && fault.contains(
                "{\"id\":\"mx\",\"from\":\"m\",\"to\":\"x\",\"z_ohm\":[0.0,0.0],\"currents_into_terminals\":null,\"indeterminate\":\"fault_across_ideal_connection\"",
            ),
        &format!("{} {}", out.stderr, &fault[..fault.len().min(600)]),
    );
    verdict(
        "across/network-unchanged",
        voltages(s) == voltages(fault),
        &voltages(fault),
    );
}

/// A nonreciprocal two-conductor series element makes the Thevenin matrix
/// nonsymmetric, so its rows are distinguishable from its columns; the
/// verb's `v_open` and `z_ohm` rows are fs-acnet's, bitwise.
#[test]
fn thevenin_through_the_verb_is_the_library_equivalent() {
    let body = r#"{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{"time_sign":"plus_j_omega_t","amplitude":"rms"},
  "reference":"gnd","nodes":["gnd","x1","x2","y1","y2"],
  "elements":[
    {"id":"vs","kind":"thevenin_source","pos":"x1","neg":"gnd","emf":[230,0],"z":[0.2,0.6]},
    {"id":"x2g","kind":"impedance","a":"x2","b":"gnd","z":[3,1]},
    {"id":"pair","kind":"series","from":["x1","x2"],"to":["y1","y2"],"z":[[0.4,0.9],[0.05,0.3],[0.1,0.2],[0.5,1.1]]},
    {"id":"y1g","kind":"impedance","a":"y1","b":"gnd","z":[8,2]},
    {"id":"y2g","kind":"impedance","a":"y2","b":"gnd","z":[12,-3]}
  ],
  "thevenin":[{"id":"far","terminals":["y1","y2","gnd"]}]}"#;
    let out = run(&write("thevenin_nonreciprocal", body));
    verdict("thevenin/exit-ok", out.exit_code == 0, &out.stderr);
    let at = object_from(&out.stdout, "far", "terminals");
    let v_open = numbers_after(at, "\"v_open\":", 6);
    let z = numbers_after(at, "\"z_ohm\":", 18);
    let c = |re: f64, im: f64| C64::new(re, im);
    let imp = |id: &str, a: &str, b: &str, z: C64| Element {
        id: id.into(),
        kind: ElementKind::Impedance {
            a: a.into(),
            b: b.into(),
            z,
        },
    };
    let spec = NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: ["gnd", "x1", "x2", "y1", "y2"].map(String::from).to_vec(),
        elements: vec![
            Element {
                id: "vs".into(),
                kind: ElementKind::TheveninSource {
                    pos: "x1".into(),
                    neg: "gnd".into(),
                    emf: c(230.0, 0.0),
                    z: c(0.2, 0.6),
                },
            },
            imp("x2g", "x2", "gnd", c(3.0, 1.0)),
            Element {
                id: "pair".into(),
                kind: ElementKind::Series {
                    from: vec!["x1".into(), "x2".into()],
                    to: vec!["y1".into(), "y2".into()],
                    z: vec![c(0.4, 0.9), c(0.05, 0.3), c(0.1, 0.2), c(0.5, 1.1)],
                    shunt_half: None,
                },
            },
            imp("y1g", "y1", "gnd", c(8.0, 2.0)),
            imp("y2g", "y2", "gnd", c(12.0, -3.0)),
        ],
    };
    let lib = with_cx(|cx| {
        fs_acnet::factor(&spec, cx)
            .unwrap()
            .thevenin(&["y1".into(), "y2".into(), "gnd".into()], cx)
            .unwrap()
    });
    let zv = |k: usize| c(z[2 * k], z[2 * k + 1]);
    verdict(
        "thevenin/nonreciprocal",
        !same(lib.z_ohm[1], lib.z_ohm[3]),
        &format!("{:?} vs {:?}", lib.z_ohm[1], lib.z_ohm[3]),
    );
    verdict(
        "thevenin/library-parity-bitwise",
        (0..3).all(|k| same(c(v_open[2 * k], v_open[2 * k + 1]), lib.v_open[k]))
            && (0..9).all(|k| same(zv(k), lib.z_ohm[k])),
        &format!("{z:?}"),
    );
    verdict(
        "thevenin/reference-row-and-column-zero",
        [2, 5, 6, 7, 8]
            .iter()
            .all(|&k| zv(k).re == 0.0 && zv(k).im == 0.0),
        &format!("{z:?}"),
    );
}

/// A refused study request: name, body, exit code and two needles in the
/// diagnostic.
type StudyRefusal = (&'static str, String, u8, [&'static str; 2]);

/// The subtransient-source and Thevenin refusals.
fn source_and_thevenin_refusals() -> [StudyRefusal; 5] {
    let b1 = |motors: bool, studies: &str| b1_request(0.0575, 1.0, motors, studies);
    [
        (
            "subtransient-x-not-positive",
            b1(true, "").replacen("\"x_d_pp_pu\":0.17", "\"x_d_pp_pu\":0", 1),
            3,
            ["acnet.input", "elements[2].x_d_pp_pu must be a positive number"],
        ),
        (
            "subtransient-unknown-field",
            b1(true, "").replacen("\"base_v\":480}", "\"base_v\":480,\"emf\":[1,0]}", 1),
            3,
            ["acnet.input", "unknown field \\\"emf\\\""],
        ),
        (
            "subtransient-without-a-network",
            lost_neutral("plus_j_omega_t", "rms")
                .replace("\"nodes\":[\"gnd\",\"l1\",\"l2\",\"m\"]", "\"nodes\":[\"gnd\",\"l1\",\"l2\",\"m\",\"p\"]")
                .replace("\"z\":[50,0]}", "\"z\":[50,0]},{\"id\":\"mp\",\"kind\":\"subtransient_source\",\"pos\":\"p\",\"neg\":\"gnd\",\"x_d_pp_pu\":0.2,\"base_kva\":50,\"base_v\":240}"),
            4,
            ["acnet.floating_node", "subtransient_source prefault solve (E'' = V_pre)"],
        ),
        (
            "thevenin-unknown-terminal",
            b1(false, r#","thevenin":[{"id":"t","terminals":["q"]}]"#),
            4,
            ["acnet.unknown_terminal", r#"thevenin[0] \"t\": "#],
        ),
        (
            "thevenin-no-terminals",
            b1(false, r#","thevenin":[{"id":"t","terminals":[]}]"#),
            3,
            ["acnet.input", "thevenin[0].terminals must name at least one node"],
        ),
    ]
}

/// The fault refusals. `z_aa` is the driving-point impedance at a, which
/// the last case's branch cancels.
fn fault_refusals(z_aa: C64) -> [StudyRefusal; 8] {
    let b1 = |studies: &str| b1_request(0.0575, 1.0, false, studies);
    let one_fault = |branches: &str| {
        b1(&format!(
            r#","faults":[{{"id":"f","branches":[{branches}]}}]"#
        ))
    };
    [
        (
            "fault-unknown-node",
            one_fault(r#"{"id":"x","from":"a","to":"q"}"#),
            4,
            ["acnet.unknown_node", r#"faults[0] \"f\": "#],
        ),
        (
            "fault-across-a-source",
            lost_neutral("plus_j_omega_t", "rms").replace(
                "\n  ]}",
                "\n  ],\"faults\":[{\"id\":\"f\",\"branches\":[{\"id\":\"x\",\"from\":\"l1\",\"to\":\"gnd\"}]}]}",
            ),
            4,
            ["acnet.inconsistent_ideal_source", r#"faults[0] \"f\": "#],
        ),
        (
            "fault-duplicate-branch",
            one_fault(r#"{"id":"x","from":"a","to":"gnd"},{"id":"x","from":"b","to":"gnd"}"#),
            4,
            ["acnet.duplicate_element", r#"faults[0] \"f\": "#],
        ),
        (
            "fault-no-branches",
            one_fault(""),
            3,
            ["acnet.input", "faults[0].branches must hold at least one branch"],
        ),
        (
            "fault-duplicate-id",
            b1(
                r#","faults":[{"id":"f","branches":[{"id":"x","from":"a","to":"gnd"}]},{"id":"f","branches":[{"id":"x","from":"b","to":"gnd"}]}]"#,
            ),
            3,
            ["acnet.input", r#"request.faults: duplicate id \"f\""#],
        ),
        (
            "faults-not-an-array",
            b1(r#","faults":{}"#),
            3,
            ["acnet.input", "request.faults must be an array"],
        ),
        (
            "fault-impedance-malformed",
            one_fault(r#"{"id":"x","from":"a","to":"gnd","z_ohm":[1]}"#),
            3,
            ["acnet.input", "faults[0].branches[0].z_ohm must be [re, im]"],
        ),
        (
            "fault-cancels-the-driving-point",
            one_fault(&format!(
                r#"{{"id":"x","from":"a","to":"gnd","z_ohm":[{:?},{:?}]}}"#,
                -z_aa.re, -z_aa.im
            )),
            4,
            ["acnet.numerical_rank_loss", r#"faults[0] \"f\": "#],
        ),
    ]
}

#[test]
fn study_refusals_carry_stable_codes() {
    // The driving-point impedance at a, for the branch that cancels it.
    let probe = run(&write(
        "rank_probe",
        &b1_request(
            0.0575,
            1.0,
            false,
            r#","thevenin":[{"id":"t","terminals":["a"]}]"#,
        ),
    ));
    verdict("study-refuse/probe", probe.exit_code == 0, &probe.stderr);
    let z_aa = complex_after(object_from(&probe.stdout, "t", "terminals"), "\"z_ohm\":[[");
    let cases = source_and_thevenin_refusals()
        .into_iter()
        .chain(fault_refusals(z_aa));
    for (name, body, code, needles) in cases {
        let out = run(&write(&format!("study_{name}"), &body));
        verdict(
            &format!("study-refuse/{name}"),
            out.exit_code == code
                && out.stdout.is_empty()
                && needles.iter().all(|n| out.stderr.contains(n)),
            &format!("exit {} {}", out.exit_code, out.stderr.trim()),
        );
    }
    let help = fs_cli::run(["acnet".to_string(), "--help".to_string()]);
    verdict(
        "study-help",
        help.stdout
            .contains("subtransient_source {pos, neg, x_d_pp_pu, base_kva, base_v}")
            && help
                .stdout
                .contains("faults [{id, branches [{id, from, to, z_ohm?}]}]")
            && help
                .stdout
                .contains("thevenin [{id, terminals [nodes, at most 16]}]"),
        "documents the studies",
    );
}
