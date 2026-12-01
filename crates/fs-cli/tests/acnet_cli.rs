//! `frankensim acnet` (B-W0-ACNET-01): file-driven phasor network solves,
//! library/binary parity, and typed refusals with stable codes. Ideal
//! connections report their KCL currents or `ideal_loop` (B-W1-ACNET-02
//! slice 1).
//!
//! The `line` and `remote_return` kinds (B-W1-LINE-01 slice 4) run on a
//! synthetic linear-resistivity card, authored for these tests and not
//! measured metal. The real copper and aluminum cards at each of their points
//! are checked in xtask's `matdb_pack_cli` consumer test.

use std::path::{Path, PathBuf};
use std::process::Command;

use fs_acnet::line::{
    BundleConductor, cradled_positions, segment_impedance, touching_pitch, triplexed_positions,
};
use fs_blake3::hash_bytes;
use fs_evidence::ValidityDomain;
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
