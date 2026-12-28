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
//!
//! The `zip_load` kind and the `nonlinear` block (B-W1-ACNET-04A slice 4)
//! run App. B.10 through the verb at both stages, against its closed form
//! and bitwise against fs-acnet. Linear requests keep their v1 bytes,
//! pinned by BLAKE3 from the verb before that slice.
//!
//! The `continuation` block (B-W1-ACNET-04B slice 3) traces B.10 to its
//! upper root and to its nose through the verb, bitwise against fs-acnet,
//! with a fold as a receipt that has no top-level steady state. Requests
//! with the `nonlinear` block alone keep their bytes, pinned from the verb
//! before that slice.
//!
//! The `xr` and `unbalance` blocks (B-W1-ACNET-06 slice 4) run App. B.16,
//! single R-L models and the sizing's 480/470/460 V set through the verb,
//! number for number against fs-acnet, with values that do not exist as
//! exit-0 `not_computed` entries, `unbalance` read from the linear,
//! nonlinear and traced steady states and never from a fold's nose, and two
//! receipts pinned by BLAKE3 from the verb at that slice.
//!
//! The `fault_preparation` block and the `current_limited_source` kind
//! (B-W1-ACNET-13 slice 5) run B.1's motor group as running loads (at no
//! load bitwise the `subtransient_source` receipt and B.1's closed form;
//! from the loaded prefault bitwise fs-acnet) and the bead's R04 case, a
//! limit inactive before the fault and active under it, which the verb
//! solves nonlinearly after fs-acnet refuses one-shot compensation: the
//! closed form, fs-acnet bitwise and the built binary bytewise. Every receipt,
//! diagnostic and help text the suite writes is scanned for L-5's claim
//! words and `unverified` (see [`cli`]).

use std::path::{Path, PathBuf};
use std::process::Command;

use fs_acnet::line::{
    BundleConductor, cradled_positions, segment_impedance, touching_pitch, triplexed_positions,
};
use fs_acnet::{
    BankMagnetizing, BankSide, CentreTappedUnit, Connection, CoreType, CoupledUnit, Element,
    ElementKind, FaultBranch, FaultReport, HalfFactors, HalfPair, HalfWinding, Magnetizing,
    NetworkSpec, PhasorConvention, Side, TerminalCurrent, TestBase, TheveninAtBus, ThreePhaseBank,
    ZeroSequenceMagnetizing,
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
    cli(
        &stem(path),
        [
            "acnet".to_string(),
            path.display().to_string(),
            "--json".to_string(),
        ],
    )
}

fn stem(path: &Path) -> String {
    path.file_stem()
        .map_or_else(String::new, |s| s.to_string_lossy().into_owned())
}

/// L-5's claim words, and `unverified`. FE passes the verb's receipts and
/// diagnostics through to its outputs, so none may hold one as a whole
/// token (tokens split at every non-alphanumeric character, compared
/// case-insensitively).
const CLAIM_WORDS: [&str; 7] = [
    "verified",
    "compliant",
    "certified",
    "guaranteed",
    "safe",
    "complete",
    "unverified",
];

/// `fs_cli::run(args)`, with one verdict, `claim-words/<name>`, that its
/// stdout and stderr hold no claim word. Every receipt, diagnostic and help
/// text this suite writes goes through here; the built binary's runs repeat
/// requests run here first.
fn cli(name: &str, args: impl IntoIterator<Item = String>) -> fs_cli::CommandOutput {
    let out = fs_cli::run(args);
    let mut tokens = 0_usize;
    let hits = [&out.stdout, &out.stderr]
        .into_iter()
        .flat_map(|text| text.split(|ch: char| !ch.is_ascii_alphanumeric()))
        .filter(|t| !t.is_empty())
        .inspect(|_| tokens += 1)
        .map(str::to_ascii_lowercase)
        .filter(|t| CLAIM_WORDS.contains(&t.as_str()))
        .collect::<Vec<_>>();
    verdict(
        &format!("claim-words/{name}"),
        hits.is_empty(),
        &format!("{tokens} tokens; claim words {hits:?}"),
    );
    out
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
    let cases: [(&str, String, u8, &str); 8] = [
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
            lost_neutral("plus_j_omega_t", "rms").replace(
                "\"kind\":\"impedance\",\"a\":\"m\"",
                "\"kind\":\"impedence\",\"a\":\"m\"",
            ),
            3,
            "did you mean \\\"impedance\\\"",
        ),
        (
            "unknown-field",
            lost_neutral("plus_j_omega_t", "rms")
                .replace("\"z\":[50,0]", "\"z\":[50,0],\"length_m\":30"),
            3,
            "unknown field",
        ),
        (
            "schema",
            lost_neutral("plus_j_omega_t", "rms").replace("acnet.request.v1", "acnet.request.v9"),
            3,
            "request.schema",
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
    let help = cli("help", ["acnet".to_string(), "--help".to_string()]);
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
    // Tests run in parallel and several write this pack: each writes its
    // own copy and renames it into place, so no reader sees a partial file.
    let staged = path.with_extension(format!("fsmcdpk.{:?}", std::thread::current().id()));
    std::fs::write(&staged, card.to_bytes()).unwrap();
    std::fs::rename(&staged, &path).unwrap();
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
    cli(&stem(path), args)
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
    let usage = cli(
        "line_usage",
        [
            "acnet".to_string(),
            write("line_usage", &base).display().to_string(),
            "--materials".to_string(),
        ],
    );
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
    let help = cli("study-help", ["acnet".to_string(), "--help".to_string()]);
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

// The nonlinear steady state through the verb (B-W1-ACNET-04A slice 4).

/// One pinned run: name, exit code, and BLAKE3 of its stdout (angles
/// masked) and stderr.
type Pin = (&'static str, u8, &'static str, &'static str);

/// The v1 bytes of linear requests, pinned from the verb before slice 4
/// (main 0a8fc2d41c). A request without the `nonlinear` block keeps them,
/// byte for byte: receipts, study receipts, a line receipt, and refusal
/// diagnostics in JSON and in text. Each `angle_deg` is the platform's
/// `atan2` (the receipt's one libm value), so it is checked against the
/// `v` it follows and masked before hashing; every other byte is pinned.
/// The ninth pin, a node set linked to nothing refused as
/// `acnet.floating_island`, was retired by FE B-W1-ACNET-13 slice 1: that
/// request now solves, and its receipt is checked by
/// `an_isolated_island_is_reported_without_a_coupled_unit`.
const LINEAR_PINS: [Pin; 7] = [
    (
        "lost-neutral",
        0,
        "3d063a042761b22ee3f6b05ed159ac8d8d240246b80259ad089cdbeddc261161",
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
    ),
    (
        "ideal-constraints",
        0,
        "bca8182cd9fc54bd9d569a4106ed1408f9ed11b6e321b4eb9516de3673051c9d",
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
    ),
    (
        "three-phase-motors-thevenin-faults",
        0,
        "efbca33f9ac2e29cabf294b75d59aea3d4491ac1d385a3b2413f4e968a5b0754",
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
    ),
    (
        "line-loop",
        0,
        "a69a459a363abf90dae96cb83eb826e7a75f4e97592c8b399c87447d82170e4f",
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
    ),
    (
        "refuse-convention",
        4,
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
        "5b4df95739eecb168e9f344a83c3c839d18a1d8dafc267cb03268ff6890acb37",
    ),
    (
        "refuse-thevenin-unknown-terminal",
        4,
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
        "44dfede5ffac59398a4f8bb8b08a50576dee327004607fb936483a310215a122",
    ),
    (
        "refuse-convention-text",
        4,
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
        "1b1dc2565feb774464ccacad67175bf5c92cf83a807a216e5c8f5fdb6b7b778a",
    ),
];

fn blake3_hex(bytes: &str) -> String {
    hash_bytes(bytes.as_bytes()).to_hex()
}

/// `text` with every `angle_deg` number replaced by `_`, once each is
/// checked to be the verb's `atan2(im, re)` in degrees of the `v` before
/// it (either sign of a zero `im`, which the receipt writes as `0.0`).
/// `None` when one is not.
fn mask_angles(text: &str) -> Option<String> {
    const KEY: &str = "\"angle_deg\":";
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find(KEY) {
        let (head, tail) = rest.split_at(at + KEY.len());
        let v = numbers_after(&head[head.rfind("\"v\":[")?..], "\"v\":[", 2);
        let end = tail
            .find(|c: char| !(c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E')))
            .unwrap_or(tail.len());
        let written: f64 = tail[..end].parse().ok()?;
        let signs: &[f64] = if v[1] == 0.0 { &[0.0, -0.0] } else { &[v[1]] };
        let agrees = signs.iter().any(|&im| {
            let a = im.atan2(v[0]).to_degrees();
            (if a == 0.0 { 0.0 } else { a }).to_bits() == written.to_bits()
        });
        if !agrees {
            return None;
        }
        out.push_str(head);
        out.push('_');
        rest = &tail[end..];
    }
    out.push_str(rest);
    Some(out)
}

/// A three-phase switchboard with subtransient motors, a Thevenin study
/// and two faults, with literal EMFs (no platform trigonometry).
fn pin_three_phase_request() -> String {
    let mut elements = Vec::new();
    for (p, emf) in [
        ("a", "[277.128,0]"),
        ("b", "[-138.564,-240]"),
        ("c", "[-138.564,240]"),
    ] {
        elements.push(format!(
            r#"{{"id":"v{p}","kind":"ideal_source","pos":"s{p}","neg":"gnd","emf":{emf}}},{{"id":"x{p}","kind":"impedance","a":"s{p}","b":"{p}","z":[0,0.006624]}},{{"id":"m{p}","kind":"subtransient_source","pos":"{p}","neg":"gnd","x_d_pp_pu":0.17,"base_kva":1500,"base_v":480}}"#
        ));
    }
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd","sa","sb","sc","a","b","c"],
  "elements":[{}]{B1_STUDIES}}}"#,
        elements.join(",")
    )
}

#[test]
fn linear_requests_keep_their_v1_bytes() {
    let ideal = r#"{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{"time_sign":"plus_j_omega_t","amplitude":"rms"},
  "reference":"gnd","nodes":["gnd","l1","m","x"],
  "elements":[
    {"id":"leg1","kind":"ideal_source","pos":"l1","neg":"gnd","emf":[120,0]},
    {"id":"load","kind":"impedance","a":"l1","b":"m","z":[12,0]},
    {"id":"j1","kind":"ideal_connection","a":"m","b":"x"},
    {"id":"j2","kind":"switch","a":"x","b":"m","closed":true},
    {"id":"bond","kind":"ideal_connection","a":"x","b":"gnd"}
  ]}"#;
    let thevenin = pin_three_phase_request()
        .replace(B1_STUDIES, r#","thevenin":[{"id":"t","terminals":["q"]}]"#);
    let (pack, card) = card_pack();
    let text_mode = cli(
        "pin_convention_text",
        [
            "acnet".to_string(),
            write(
                "pin_convention_text",
                &lost_neutral("minus_i_omega_t", "rms"),
            )
            .display()
            .to_string(),
        ],
    );
    let outputs = [
        run(&write(
            "pin_lost_neutral",
            &lost_neutral("plus_j_omega_t", "rms"),
        )),
        run(&write("pin_ideal", ideal)),
        run(&write("pin_three_phase", &pin_three_phase_request())),
        run_line(&write("pin_line", &loop_request(&card, 293.15)), &[&pack]),
        run(&write(
            "pin_convention",
            &lost_neutral("minus_i_omega_t", "rms"),
        )),
        run(&write("pin_thevenin", &thevenin)),
        text_mode,
    ];
    check_pins("v1-bytes", &LINEAR_PINS, outputs);
}

/// One verdict per pin: the exit code, and BLAKE3 of the stdout (angles
/// masked) and of the stderr.
fn check_pins<const N: usize>(prefix: &str, pins: &[Pin; N], outputs: [fs_cli::CommandOutput; N]) {
    for (&(name, code, stdout, stderr), out) in pins.iter().zip(outputs) {
        let masked = mask_angles(&out.stdout);
        let got = (
            masked
                .as_deref()
                .map_or_else(|| "angle-mismatch".into(), blake3_hex),
            blake3_hex(&out.stderr),
        );
        verdict(
            &format!("{prefix}/{name}"),
            out.exit_code == code && got.0 == stdout && got.1 == stderr,
            &format!(
                "exit {} stdout {} stderr {} ({} and {} bytes)",
                out.exit_code,
                got.0,
                got.1,
                out.stdout.len(),
                out.stderr.len()
            ),
        );
    }
}

// App. B.10 through the verb: 120 V behind 0.3 + j0.1 ohm, PF 0.9 lagging.

const B10_Z: C64 = C64::new(0.3, 0.1);

fn b10_tan_phi() -> f64 {
    0.9_f64.acos().tan()
}

/// B.10's `P_max` (the quartic's discriminant is zero).
fn b10_p_max() -> f64 {
    let t = b10_tan_phi();
    let a = 2.0 * (B10_Z.re + t * B10_Z.im);
    let b = (1.0 + t * t) * B10_Z.norm_sq();
    120.0 * 120.0 / (a + 2.0 * b.sqrt())
}

/// The quartic's upper root `|V|` at load `p`.
fn b10_upper_root(p: f64) -> f64 {
    let q = p * b10_tan_phi();
    let b = 2.0 * (p * B10_Z.re + q * B10_Z.im) - 120.0 * 120.0;
    let c = (p * p + q * q) * B10_Z.norm_sq();
    ((-b + (b * b - 4.0 * c).sqrt()) / 2.0).sqrt()
}

/// A nonlinear block: tolerances 1e-11 V and 1e-7 VA, and the three counts.
fn nonlinear_block(fixed_point: usize, depth: usize, newton: usize) -> String {
    format!(
        r#","nonlinear":{{"voltage_tol_v":1e-11,"power_tol_va":1e-7,"fixed_point_max_iterations":{fixed_point},"anderson_depth":{depth},"newton_max_iterations":{newton}}}"#
    )
}

/// App. B.10 with a constant-power `zip_load` at `fraction` of `P_max`
/// and minimum voltage `v_min`, followed by `tail` (the nonlinear block).
fn b10_request(fraction: f64, v_min: f64, tail: &str) -> String {
    let p = fraction * b10_p_max();
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd","s","bus"],
  "elements":[
    {{"id":"vs","kind":"ideal_source","pos":"s","neg":"gnd","emf":[120,0]}},
    {{"id":"line","kind":"impedance","a":"s","b":"bus","z":[0.3,0.1]}},
    {{"id":"load","kind":"zip_load","a":"bus","b":"gnd","v_ref_v":120,"s_ref_va":[{p:?},{:?}],"zip_p":[0,0,1],"zip_q":[0,0,1],"v_min_v":{v_min:?}}}
  ]{tail}}}"#,
        p * b10_tan_phi()
    )
}

/// The same network for fs-acnet directly.
fn b10_spec(fraction: f64, v_min: f64) -> NetworkSpec {
    let p = fraction * b10_p_max();
    let el = |id: &str, kind| Element {
        id: id.into(),
        kind,
    };
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: ["gnd", "s", "bus"].map(String::from).to_vec(),
        elements: vec![
            el(
                "vs",
                ElementKind::IdealSource {
                    pos: "s".into(),
                    neg: "gnd".into(),
                    emf: C64::new(120.0, 0.0),
                },
            ),
            el(
                "line",
                ElementKind::Impedance {
                    a: "s".into(),
                    b: "bus".into(),
                    z: B10_Z,
                },
            ),
            el(
                "load",
                ElementKind::ZipLoad {
                    a: "bus".into(),
                    b: "gnd".into(),
                    v_ref_v: 120.0,
                    s_ref_va: C64::new(p, p * b10_tan_phi()),
                    zip_p: [0.0, 0.0, 1.0],
                    zip_q: [0.0, 0.0, 1.0],
                    v_min_v: v_min,
                },
            ),
        ],
    }
}

#[test]
fn b10_through_the_verb_reaches_the_upper_root_at_both_stages() {
    let upper = b10_upper_root(0.95 * b10_p_max());
    for (name, fixed_point, depth, newton, stage, estimator) in [
        (
            "fixed-point",
            200,
            3,
            30,
            "fixed_point",
            "fs-acnet/fixed-point-anderson-dense-lu-v1",
        ),
        (
            "capped-fixed-point-then-newton",
            3,
            0,
            30,
            "newton",
            "fs-acnet/newton-armijo-real-dense-lu-v1",
        ),
        (
            "newton-from-the-linear-start",
            0,
            0,
            30,
            "newton",
            "fs-acnet/newton-armijo-real-dense-lu-v1",
        ),
    ] {
        let path = write(
            &format!("b10_{name}"),
            &b10_request(0.95, 30.0, &nonlinear_block(fixed_point, depth, newton)),
        );
        let out = run(&path);
        let s = &out.stdout;
        let v = complex_after(s, "\"node\":\"bus\",\"v\":[");
        let controls = fs_acnet::NonlinearControls {
            voltage_tol_v: 1e-11,
            power_tol_va: 1e-7,
            fixed_point_max_iterations: fixed_point,
            anderson_depth: depth,
            newton_max_iterations: newton,
        };
        let library = with_cx(|cx| fs_acnet::solve_nonlinear(&b10_spec(0.95, 30.0), &controls, cx));
        let parity = library.as_ref().is_ok_and(|r| {
            r.network
                .node_voltages
                .iter()
                .find(|n| n.node == "bus")
                .is_some_and(|n| same(n.voltage, v))
                && s.contains(&format!(
                    "\"nonlinear\":{{\"stage\":\"{stage}\",\"fixed_point_iterations\":{},\"newton_iterations\":{},",
                    r.fixed_point_iterations, r.newton_iterations
                ))
        });
        verdict(
            &format!("nonlinear/b10-{name}"),
            out.exit_code == 0 && (v.abs() - upper).abs() <= 1e-9,
            &format!("|V| {} vs closed form {upper}; {}", v.abs(), out.stderr),
        );
        verdict(
            &format!("nonlinear/b10-{name}-library-parity"),
            parity,
            &format!("bus {v:?}; library {library:?}"),
        );
        let newton_count = number_after(s, "\"newton_iterations\":");
        verdict(
            &format!("nonlinear/b10-{name}-receipt"),
            s.contains(&format!("\"estimator\":\"{estimator}\""))
                && s.contains("\"model\":\"nonlinear-phasor-zip-v1\"")
                && s.contains(&format!(
                    "\"controls\":{{\"voltage_tol_v\":1e-11,\"power_tol_va\":1e-7,\"fixed_point_max_iterations\":{fixed_point},\"anderson_depth\":{depth},\"newton_max_iterations\":{newton}}}"
                ))
                && s.contains("\"equilibrium_found\":true,\"branch_id\":\"undetermined\",\"dynamic_stability\":\"not_assessed\"}")
                && s.contains("\"subtransient_sources\":[],\"thevenin\":[],\"faults\":[],\"nonlinear\":{")
                && s.contains("\"no_claim\":\"Nonlinear single-frequency phasor steady state")
                && number_after(s, "\"achieved_voltage_update_v\":") <= 1e-11
                && number_after(s, "\"achieved_power_mismatch_va\":") <= 1e-7
                && (stage == "fixed_point" || (1.0..=8.0).contains(&newton_count)),
            s,
        );
        let load = object_from(s, "load", "currents_into_terminals");
        let p = number_after(load, "\"p_w\":");
        let q = number_after(load, "\"q_var\":");
        let p0 = 0.95 * b10_p_max();
        verdict(
            &format!("nonlinear/b10-{name}-load-absorbs-s"),
            (p - p0).abs() <= 1e-9 * p0 && (q - p0 * b10_tan_phi()).abs() <= 1e-9 * p0,
            &format!("{p} W, {q} var"),
        );
        if name == "newton-from-the-linear-start" {
            let binary = Command::new(env!("CARGO_BIN_EXE_frankensim"))
                .args(["acnet", &path.display().to_string(), "--json"])
                .output()
                .unwrap();
            verdict(
                "nonlinear/library-binary-parity",
                binary.status.code() == Some(0) && String::from_utf8_lossy(&binary.stdout) == *s,
                "bytewise",
            );
        }
    }
}

#[test]
fn a_network_without_zip_loads_is_the_linear_receipt_through_the_nonlinear_block() {
    // O0: the same node voltages, element results, residuals and the rest
    // of the solve, byte for byte; only the evidence, domain, the
    // `nonlinear` object and the no-claim differ.
    let linear = run(&write("o0_linear", &lost_neutral("plus_j_omega_t", "rms")));
    let body = lost_neutral("plus_j_omega_t", "rms");
    let body = format!(
        "{}{}}}",
        &body[..body.len() - 1],
        nonlinear_block(200, 3, 30)
    );
    let nonlinear = run(&write("o0_nonlinear", &body));
    let solve_part = |s: &str| {
        let start = s.find("\"node_voltages\":").unwrap_or(0);
        let end = s.find(",\"evidence\":").unwrap_or(0);
        s[start..end].to_string()
    };
    verdict(
        "nonlinear/o0-is-the-linear-solve-bytewise",
        linear.exit_code == 0
            && nonlinear.exit_code == 0
            && !solve_part(&linear.stdout).is_empty()
            && solve_part(&linear.stdout) == solve_part(&nonlinear.stdout)
            && nonlinear.stdout.contains("\"nonlinear\":{\"stage\":\"fixed_point\",\"fixed_point_iterations\":1,\"newton_iterations\":0,")
            && nonlinear.stdout.contains("\"achieved_voltage_update_v\":0.0,"),
        &format!("{}\n{}", linear.stdout, nonlinear.stdout),
    );
}

#[test]
fn nonlinear_refusals_carry_typed_fields() {
    let pm = b10_p_max();
    // v_min 80 V: B.10's upper root, 73.5 V, is refused at its voltage.
    let below = run(&write(
        "nonlinear_below_v_min",
        &b10_request(0.95, 80.0, &nonlinear_block(200, 3, 30)),
    ));
    let library = with_cx(|cx| {
        fs_acnet::solve_nonlinear(
            &b10_spec(0.95, 80.0),
            &fs_acnet::NonlinearControls {
                voltage_tol_v: 1e-11,
                power_tol_va: 1e-7,
                fixed_point_max_iterations: 200,
                anderson_depth: 3,
                newton_max_iterations: 30,
            },
            cx,
        )
    });
    let library_v = match &library {
        Err(fs_acnet::AcNetError::ConstantPowerBelowMinimumVoltage { voltage_v, .. }) => *voltage_v,
        _ => f64::NAN,
    };
    verdict(
        "nonlinear-refuse/below-v-min-typed",
        below.exit_code == 4
            && below.stdout.is_empty()
            && below.stderr.contains("\"code\":\"acnet.constant_power_below_minimum_voltage\"")
            && below.stderr.contains(&format!(
                ",\"constant_power_below_minimum_voltage\":{{\"element\":\"load\",\"voltage_v\":{library_v:?},\"v_min_v\":80.0}}}}"
            ))
            && (library_v - b10_upper_root(0.95 * pm)).abs() <= 1e-9,
        below.stderr.trim(),
    );
    // Beyond P_max: Newton stalls, naming the bus.
    let beyond = run(&write(
        "nonlinear_beyond",
        &b10_request(1.05, 30.0, &nonlinear_block(200, 0, 30)),
    ));
    verdict(
        "nonlinear-refuse/beyond-p-max-typed",
        beyond.exit_code == 4
            && beyond.stderr.contains("\"code\":\"acnet.non_convergence\"")
            && beyond.stderr.contains(",\"non_convergence\":{\"stage\":\"newton\",\"cause\":\"line_search_stall\",\"fixed_point_iterations\":200,\"newton_iterations\":")
            && beyond.stderr.contains("\"worst_node\":\"bus\",\"mismatch_va\":"),
        beyond.stderr.trim(),
    );
    // Text mode carries the message alone.
    let text = cli(
        "nonlinear_beyond_text",
        [
            "acnet".to_string(),
            write(
                "nonlinear_beyond_text",
                &b10_request(1.05, 30.0, &nonlinear_block(200, 0, 30)),
            )
            .display()
            .to_string(),
        ],
    );
    verdict(
        "nonlinear-refuse/text-mode-message-only",
        text.exit_code == 4
            && text.stderr.starts_with("acnet.non_convergence: ")
            && !text.stderr.contains("\"non_convergence\":"),
        text.stderr.trim(),
    );
}

/// The nonlinear input and study refusals: name, body, exit code and two
/// needles in the diagnostic.
fn nonlinear_input_refusals() -> [StudyRefusal; 11] {
    let ok = nonlinear_block(200, 3, 30);
    let b10 = |tail: &str| b10_request(0.95, 30.0, tail);
    [
        (
            "zip-load-without-the-block",
            b10(""),
            3,
            ["acnet.input", "zip_load \\\"load\\\" needs the request's nonlinear block"],
        ),
        (
            "zip-load-missing-v-min",
            b10(&ok).replace(",\"v_min_v\":30.0", ""),
            3,
            ["acnet.input", "missing required field v_min_v"],
        ),
        (
            "zip-shares-not-three",
            b10(&ok).replace("\"zip_p\":[0,0,1]", "\"zip_p\":[0,1]"),
            3,
            ["acnet.input", "zip_p must be [z, i, p], three numbers"],
        ),
        (
            "zip-shares-do-not-sum-to-one",
            b10(&ok).replace("\"zip_q\":[0,0,1]", "\"zip_q\":[0,0.5,1]"),
            4,
            ["acnet.bad_zip_load", "zip_q shares must be finite and sum to 1"],
        ),
        (
            "block-missing-a-control",
            b10(&ok.replace(",\"newton_max_iterations\":30", "")),
            3,
            ["acnet.input", "missing required field newton_max_iterations"],
        ),
        (
            "block-count-not-an-integer",
            b10(&ok.replace("\"fixed_point_max_iterations\":200", "\"fixed_point_max_iterations\":2e2")),
            3,
            ["acnet.input", "fixed_point_max_iterations must be a non-negative integer"],
        ),
        (
            "block-unknown-field",
            b10(&ok.replace("\"anderson_depth\":3", "\"anderson_depth\":3,\"damping\":0.5")),
            3,
            ["acnet.input", "nonlinear: unknown field \\\"damping\\\""],
        ),
        (
            "block-newton-cap-zero",
            b10(&nonlinear_block(200, 3, 0)),
            4,
            ["acnet.bad_nonlinear_controls", "newton_max_iterations"],
        ),
        (
            "block-with-faults",
            b10(&format!("{ok},\"faults\":[{{\"id\":\"f\",\"branches\":[{{\"id\":\"g\",\"from\":\"bus\",\"to\":\"gnd\"}}]}}]")),
            4,
            ["acnet.unsupported", "faults with the nonlinear block need the request's fault_preparation block (B-W1-ACNET-13)"],
        ),
        (
            "block-with-thevenin",
            b10(&format!("{ok},\"thevenin\":[{{\"id\":\"t\",\"terminals\":[\"bus\"]}}]")),
            4,
            ["acnet.unsupported", "thevenin with the nonlinear block"],
        ),
        (
            "block-with-a-subtransient-source",
            b10(&ok).replace(
                "{\"id\":\"line\"",
                "{\"id\":\"m\",\"kind\":\"subtransient_source\",\"pos\":\"bus\",\"neg\":\"gnd\",\"x_d_pp_pu\":0.17,\"base_kva\":15,\"base_v\":120},{\"id\":\"line\"",
            ),
            4,
            ["acnet.unsupported", "subtransient_source with the nonlinear block"],
        ),
    ]
}

#[test]
fn nonlinear_input_refusals_carry_stable_codes() {
    for (name, body, code, needles) in nonlinear_input_refusals() {
        let out = run(&write(&format!("nonlinear_{name}"), &body));
        verdict(
            &format!("nonlinear-refuse/{name}"),
            out.exit_code == code
                && out.stdout.is_empty()
                && needles.iter().all(|n| out.stderr.contains(n))
                && !out.stderr.contains("\"non_convergence\":"),
            &format!("exit {} {}", out.exit_code, out.stderr.trim()),
        );
    }
    let help = cli(
        "nonlinear-help",
        ["acnet".to_string(), "--help".to_string()],
    );
    verdict(
        "nonlinear-help",
        help.stdout.contains(
            "zip_load {a, b, v_ref_v, s_ref_va, zip_p [z, i, p], zip_q [z, i, p], v_min_v}",
        ) && help.stdout.contains(
            "nonlinear {voltage_tol_v, power_tol_va, fixed_point_max_iterations, anderson_depth,",
        ),
        "documents zip_load and the nonlinear block",
    );
}

/// App. B.10 with literal numbers, so that no platform trigonometry enters
/// the request: `s_ref_va` `[p, q]` and `v_min_v`, followed by `tail`.
fn b10_literal(p: &str, q: &str, v_min: &str, tail: &str) -> String {
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd","s","bus"],
  "elements":[
    {{"id":"vs","kind":"ideal_source","pos":"s","neg":"gnd","emf":[120,0]}},
    {{"id":"line","kind":"impedance","a":"s","b":"bus","z":[0.3,0.1]}},
    {{"id":"load","kind":"zip_load","a":"bus","b":"gnd","v_ref_v":120,"s_ref_va":[{p},{q}],"zip_p":[0,0,1],"zip_q":[0,0,1],"v_min_v":{v_min}}}
  ]{tail}}}"#
    )
}

/// The bytes of B.10 requests with the `nonlinear` block, pinned from the
/// verb before B-W1-ACNET-04B slice 3 (main 351d8363a8): receipts at both
/// stages and both typed diagnostics. The `continuation` block leaves a
/// request without it as it was.
const NONLINEAR_PINS: [Pin; 4] = [
    (
        "b10-fixed-point",
        0,
        "29972bb24aaac7b1db6c2345e28153db50340e79f2b04c45606311c3e29915e2",
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
    ),
    (
        "b10-newton",
        0,
        "475965d06163c675e74fbbce85384d24c8a7cad762e3ef9d324f24533a80451f",
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
    ),
    (
        "b10-beyond-p-max",
        4,
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
        "8724325f2bcdf2e22e1bd788b920405543ccf82ca605fd62045622f8d7042ae9",
    ),
    (
        "b10-below-v-min",
        4,
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
        "e1d987abef7dc0997b2ba56cf5b842edb3d83175f16fdfbf17c0aa29107d8722",
    ),
];

#[test]
fn nonlinear_requests_keep_their_04a_bytes() {
    let b10 = |name: &str, p: &str, q: &str, v_min: &str, block: String| {
        run(&write(name, &b10_literal(p, q, v_min, &block)))
    };
    let outputs = [
        b10(
            "pin_b10_fixed_point",
            "9775",
            "4734",
            "30",
            nonlinear_block(200, 3, 30),
        ),
        b10(
            "pin_b10_newton",
            "9775",
            "4734",
            "30",
            nonlinear_block(0, 0, 30),
        ),
        b10(
            "pin_b10_beyond",
            "11000",
            "5327",
            "30",
            nonlinear_block(200, 0, 30),
        ),
        b10(
            "pin_b10_below_v_min",
            "9775",
            "4734",
            "80",
            nonlinear_block(200, 3, 30),
        ),
    ];
    check_pins("nonlinear-bytes", &NONLINEAR_PINS, outputs);
}

// The continuation block through the verb (B-W1-ACNET-04B slice 3).

/// The corrector's controls: fs-acnet's own trace tests use them.
const NEWTON: fs_acnet::NonlinearControls = fs_acnet::NonlinearControls {
    voltage_tol_v: 1e-11,
    power_tol_va: 1e-7,
    fixed_point_max_iterations: 0,
    anderson_depth: 0,
    newton_max_iterations: 30,
};

/// The trace's controls: fs-acnet's own trace tests use them.
const TRACE: fs_acnet::ContinuationControls = fs_acnet::ContinuationControls {
    initial_step: 0.05,
    min_step: 1e-9,
    max_step: 0.2,
    max_steps: 500,
    nose_load_factor_tol: 1e-11,
};

/// A continuation block with nose tolerance 1e-11.
fn continuation_block(initial: f64, min: f64, max: f64, steps: usize) -> String {
    format!(
        r#","continuation":{{"initial_step":{initial:?},"min_step":{min:?},"max_step":{max:?},"max_steps":{steps},"nose_load_factor_tol":1e-11}}"#
    )
}

/// The nonlinear block of `NEWTON` and the continuation block of `TRACE`.
fn traced_tail() -> String {
    format!(
        "{}{}",
        nonlinear_block(0, 0, 30),
        continuation_block(0.05, 1e-9, 0.2, 500)
    )
}

/// B.10's nose voltage in closed form: at `P_max` the quartic's double
/// root is `|V|^2 = (V_s^2 - 2 (P R + Q X)) / 2`.
fn b10_nose_voltage() -> f64 {
    let p = b10_p_max();
    let q = p * b10_tan_phi();
    ((120.0 * 120.0 - 2.0 * (p * B10_Z.re + q * B10_Z.im)) / 2.0).sqrt()
}

/// The receipt's `trace` object for fs-acnet's `t`.
fn trace_text(t: &fs_acnet::TraceStats) -> String {
    format!(
        "\"trace\":{{\"accepted_steps\":{},\"rejected_steps\":{},\"corrector_iterations\":{},\"bisections\":{},\"v_scale_v\":{:?}}}",
        t.accepted_steps, t.rejected_steps, t.corrector_iterations, t.bisections, t.v_scale_v
    )
}

/// The built binary writes the same bytes as the library run.
fn binary_parity(case: &str, path: &Path, library: &fs_cli::CommandOutput) {
    let binary = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(["acnet", &path.display().to_string(), "--json"])
        .output()
        .unwrap();
    verdict(
        case,
        binary.status.code() == Some(i32::from(library.exit_code))
            && String::from_utf8_lossy(&binary.stdout) == library.stdout
            && String::from_utf8_lossy(&binary.stderr) == library.stderr,
        "bytewise",
    );
}

#[test]
fn b10_traced_through_the_verb_reaches_the_upper_root() {
    let path = write(
        "continuation_b10_reached",
        &b10_request(0.95, 30.0, &traced_tail()),
    );
    let out = run(&path);
    let s = &out.stdout;
    let v = complex_after(s, "\"node\":\"bus\",\"v\":[");
    let upper = b10_upper_root(0.95 * b10_p_max());
    verdict(
        "continuation/b10-reached",
        out.exit_code == 0 && out.stderr.is_empty() && (v.abs() - upper).abs() <= 1e-9,
        &format!("|V| {} vs closed form {upper}; {}", v.abs(), out.stderr),
    );
    let library =
        with_cx(|cx| fs_acnet::trace_load_family(&b10_spec(0.95, 30.0), &NEWTON, &TRACE, cx));
    let parity = match &library {
        Ok(fs_acnet::ContinuationOutcome::Reached(r)) => {
            let n = &r.steady_state;
            n.network
                .node_voltages
                .iter()
                .find(|x| x.node == "bus")
                .is_some_and(|x| same(x.voltage, v))
                && s.contains(&format!(
                    "\"nonlinear\":{{\"stage\":\"continuation\",\"fixed_point_iterations\":0,\"newton_iterations\":{},",
                    n.newton_iterations
                ))
                && s.contains(&format!(
                    "\"achieved_voltage_update_v\":{:?},\"achieved_power_mismatch_va\":{:?},",
                    n.achieved_voltage_update_v, n.achieved_power_mismatch_va
                ))
                && s.contains(&trace_text(&r.trace))
        }
        _ => false,
    };
    verdict(
        "continuation/b10-reached-library-parity",
        parity,
        &format!("bus {v:?}; library {library:?}"),
    );
    verdict(
        "continuation/b10-reached-receipt",
        s.contains("\"equilibrium_found\":true,\"branch_id\":\"upper_voltage_continuation\",\"dynamic_stability\":\"not_assessed\"}")
            && s.contains("\"continuation\":{\"outcome\":\"reached\",\"family\":{\"label\":\"loads_scaled_from_no_load{zip}\",\"scaled_zip_loads\":[\"load\"],\"held_current_sources\":[]},\"trace\":{")
            && s.contains("\"controls\":{\"initial_step\":0.05,\"min_step\":1e-9,\"max_step\":0.2,\"max_steps\":500,\"nose_load_factor_tol\":1e-11}},\"no_claim\":")
            && s.contains("\"estimator\":\"fs-acnet/pseudo-arclength-continuation-real-dense-lu-v1\"")
            && s.contains("\"continuation.load_factor_rising_from_no_load\"")
            && s.contains("\"no_claim\":\"Nonlinear single-frequency phasor steady state of the stated network with ZIP loads, reached by tracing its load family from no load")
            && !s.contains("fold_indicated")
            && !s.contains("nose_network")
            && !results_say_stable(s),
        s,
    );
    binary_parity(
        "continuation/b10-reached-library-binary-parity",
        &path,
        &out,
    );
}

/// Whether a receipt's results, before what it does not claim, use the word
/// "stable" or "unstable".
fn results_say_stable(receipt: &str) -> bool {
    let results = receipt.rfind("\"no_claim\":").expect("no_claim");
    receipt[..results]
        .split(|ch: char| !ch.is_ascii_alphanumeric())
        .any(|token| matches!(token, "stable" | "unstable"))
}

#[test]
fn b10_beyond_p_max_is_a_fold_receipt_with_no_steady_state() {
    let path = write(
        "continuation_b10_fold",
        &b10_request(1.05, 30.0, &traced_tail()),
    );
    let out = run(&path);
    let s = &out.stdout;
    let nose = s.find("\"nose_network\":{");
    let after_nose = |key: &str| s.find(key).is_some_and(|at| nose.is_some_and(|n| at > n));
    verdict(
        "continuation/b10-fold-has-no-top-level-steady-state",
        out.exit_code == 0
            && out.stderr.is_empty()
            && s.contains("\"status\":\"ok\",")
            && s.contains("\"convention\":{\"time_sign\":\"plus_j_omega_t\",\"amplitude\":\"rms\"},\"continuation\":{\"outcome\":\"fold_indicated\",")
            && after_nose("\"node_voltages\":")
            && after_nose("\"elements\":")
            && after_nose("\"residuals\":")
            && !s.contains("\"nonlinear\":")
            && !s.contains("\"thevenin\":")
            && !results_say_stable(s),
        s,
    );
    let lf = number_after(s, "\"nose_load_factor\":");
    let nv = number_after(s, "\"nose_voltage_v\":");
    let (want_lf, want_v) = (1.0 / 1.05, b10_nose_voltage());
    verdict(
        "continuation/b10-fold-nose-against-b10",
        (lf - want_lf).abs() <= 1e-6 * want_lf
            && (nv - want_v).abs() <= 1e-3
            && s.contains("\"critical_node\":\"bus\","),
        &format!("load factor {lf} vs {want_lf}; |V| {nv} vs {want_v} V"),
    );
    let library =
        with_cx(|cx| fs_acnet::trace_load_family(&b10_spec(1.05, 30.0), &NEWTON, &TRACE, cx));
    let parity = match &library {
        Ok(fs_acnet::ContinuationOutcome::Fold(f)) => {
            f.network
                .node_voltages
                .iter()
                .find(|x| x.node == "bus")
                .is_some_and(|x| same(x.voltage, complex_after(s, "\"node\":\"bus\",\"v\":[")))
                && s.contains(&format!(
                    "\"nose_load_factor\":{:?},\"nose_voltage_v\":{:?},\"critical_node\":{:?},\"achieved_voltage_update_v\":{:?},\"achieved_power_mismatch_va\":{:?},",
                    f.nose_load_factor,
                    f.nose_voltage_v,
                    f.critical_node,
                    f.achieved_voltage_update_v,
                    f.achieved_power_mismatch_va
                ))
                && s.contains(&trace_text(&f.trace))
        }
        _ => false,
    };
    verdict(
        "continuation/b10-fold-library-parity",
        parity,
        &format!("library {library:?}"),
    );
    let load = object_from(s, "load", "currents_into_terminals");
    let p = number_after(load, "\"p_w\":");
    let p_nose = lf * 1.05 * b10_p_max();
    verdict(
        "continuation/b10-fold-receipt",
        s.contains("\"dynamic_stability\":\"not_assessed\",\"family\":{\"label\":\"loads_scaled_from_no_load{zip}\",")
            && s.contains("\"nonlinear_controls\":{\"voltage_tol_v\":1e-11,\"power_tol_va\":1e-7,\"fixed_point_max_iterations\":0,\"anderson_depth\":0,\"newton_max_iterations\":30},\"nose_network\":{")
            && s.contains("\"estimator\":\"fs-acnet/pseudo-arclength-continuation-real-dense-lu-v1\"")
            && s.contains("\"continuation.family_member_at_nose_load_factor\"")
            && s.contains("\"cards_used\":[]}},\"no_claim\":\"Static trace of the load family of the stated network")
            && s.contains("nose_network is the family member at the nose, not the stated network")
            && (p - p_nose).abs() <= 1e-9 * p_nose,
        &format!("nose load draws {p} W vs {p_nose} W; {s}"),
    );
    binary_parity("continuation/b10-fold-library-binary-parity", &path, &out);
}

#[test]
fn a_network_without_zip_loads_is_traced_to_its_linear_receipt() {
    // O0: the solve part (node voltages through symmetry, merged groups and
    // unknowns) is byte for byte the linear receipt's.
    let body = lost_neutral("plus_j_omega_t", "rms");
    let open = &body[..body.len() - 1];
    let linear = run(&write("o0_continuation_linear", &body));
    let traced = run(&write(
        "o0_continuation_traced",
        &format!("{open}{}}}", traced_tail()),
    ));
    let solve_part = |s: &str| {
        let start = s.find("\"node_voltages\":").unwrap_or(0);
        let end = s.find(",\"evidence\":").unwrap_or(0);
        s[start..end].to_string()
    };
    verdict(
        "continuation/o0-is-the-linear-solve-bytewise",
        linear.exit_code == 0
            && traced.exit_code == 0
            && !solve_part(&linear.stdout).is_empty()
            && solve_part(&linear.stdout) == solve_part(&traced.stdout)
            && traced.stdout.contains("\"continuation\":{\"outcome\":\"reached\",\"family\":{\"label\":\"loads_scaled_from_no_load{}\",\"scaled_zip_loads\":[],\"held_current_sources\":[]},"),
        &format!("{}\n{}", linear.stdout, traced.stdout),
    );
    // A current source is held, and the label says so.
    let held = b10_request(0.5, 30.0, &traced_tail()).replace(
        "{\"id\":\"line\"",
        "{\"id\":\"inj\",\"kind\":\"current_source\",\"from\":\"gnd\",\"to\":\"bus\",\"current\":[1,0]},{\"id\":\"line\"",
    );
    let out = run(&write("continuation_held_current_source", &held));
    verdict(
        "continuation/current-source-held-and-named",
        out.exit_code == 0
            && out.stdout.contains("\"family\":{\"label\":\"loads_scaled_from_no_load{zip};held{current_source}\",\"scaled_zip_loads\":[\"load\"],\"held_current_sources\":[\"inj\"]}"),
        &format!("exit {} {}", out.exit_code, out.stderr.trim()),
    );
}

/// The continuation input and control refusals: name, body, exit code and
/// two needles in the diagnostic.
fn continuation_input_refusals() -> [StudyRefusal; 8] {
    let b10 = |tail: &str| b10_request(0.95, 30.0, tail);
    let nl = nonlinear_block(0, 0, 30);
    let ok = continuation_block(0.05, 1e-9, 0.2, 500);
    let body = lost_neutral("plus_j_omega_t", "rms");
    [
        (
            "without-the-nonlinear-block",
            format!("{}{ok}}}", &body[..body.len() - 1]),
            3,
            [
                "acnet.input",
                "the continuation block needs the request's nonlinear block {voltage_tol_v, power_tol_va, fixed_point_max_iterations, anderson_depth, newton_max_iterations}",
            ],
        ),
        (
            "missing-a-control",
            b10(&format!("{nl}{}", ok.replace(",\"max_steps\":500", ""))),
            3,
            ["acnet.input", "missing required field max_steps"],
        ),
        (
            "steps-not-an-integer",
            b10(&format!(
                "{nl}{}",
                ok.replace("\"max_steps\":500", "\"max_steps\":5e2")
            )),
            3,
            [
                "acnet.input",
                "continuation.max_steps must be a non-negative integer",
            ],
        ),
        (
            "unknown-field",
            b10(&format!(
                "{nl}{}",
                ok.replace(
                    "\"max_steps\":500",
                    "\"max_steps\":500,\"corrector\":\"newton\""
                )
            )),
            3,
            [
                "acnet.input",
                "continuation: unknown field \\\"corrector\\\"",
            ],
        ),
        (
            "min-step-above-the-initial-step",
            b10(&format!("{nl}{}", continuation_block(0.05, 0.1, 0.2, 500))),
            4,
            [
                "acnet.bad_nonlinear_controls",
                "min_step <= initial_step <= max_step",
            ],
        ),
        (
            "max-steps-zero",
            b10(&format!("{nl}{}", continuation_block(0.05, 1e-9, 0.2, 0))),
            4,
            [
                "acnet.bad_nonlinear_controls",
                "max_steps must be in 1..=MAX_CONTINUATION_STEPS",
            ],
        ),
        (
            "with-thevenin",
            b10(&format!(
                "{nl}{ok},\"thevenin\":[{{\"id\":\"t\",\"terminals\":[\"bus\"]}}]"
            )),
            4,
            [
                "acnet.unsupported",
                "thevenin with the nonlinear block: this verb computes no Thevenin equivalent of a network with ZIP loads or current-limited sources",
            ],
        ),
        (
            "with-faults",
            b10(&format!(
                "{nl}{ok},\"faults\":[{{\"id\":\"f\",\"branches\":[{{\"id\":\"g\",\"from\":\"bus\",\"to\":\"gnd\"}}]}}]"
            )),
            4,
            ["acnet.unsupported", "faults with the nonlinear block"],
        ),
    ]
}

/// The refusals of the trace itself: name, body, exit code and two needles
/// in the diagnostic.
fn continuation_trace_refusals() -> [StudyRefusal; 4] {
    let b10 = |tail: &str| b10_request(0.95, 30.0, tail);
    let nl = nonlinear_block(0, 0, 30);
    let ok = continuation_block(0.05, 1e-9, 0.2, 500);
    let zip_only = b10(&format!("{nl}{ok}"))
        .replace("[\"gnd\",\"s\",\"bus\"]", "[\"gnd\",\"s\",\"bus\",\"mid\"]")
        .replace(
            "{\"id\":\"load\",\"kind\":\"zip_load\",\"a\":\"bus\"",
            "{\"id\":\"upper\",\"kind\":\"zip_load\",\"a\":\"bus\",\"b\":\"mid\",\"v_ref_v\":120,\"s_ref_va\":[100,0],\"zip_p\":[0,0,1],\"zip_q\":[0,0,1],\"v_min_v\":10},{\"id\":\"load\",\"kind\":\"zip_load\",\"a\":\"mid\"",
        );
    [
        (
            "a-node-only-zip-loads-connect",
            zip_only,
            4,
            [
                "acnet.unsupported",
                "continuation from no load across a node group that only ZIP loads connect (it has no state at load factor 0) is not supported in this landing",
            ],
        ),
        (
            "step-below-minimum",
            b10(&format!(
                "{}{}",
                nonlinear_block(0, 0, 2),
                continuation_block(0.5, 0.5, 0.5, 500)
            )),
            4,
            [
                "acnet.non_convergence",
                ",\"non_convergence\":{\"stage\":\"continuation\",\"cause\":\"step_below_minimum\",\"fixed_point_iterations\":0,\"newton_iterations\":",
            ],
        ),
        (
            "max-steps-is-an-iteration-cap",
            b10(&format!("{nl}{}", continuation_block(0.01, 0.01, 0.01, 2))),
            4,
            [
                "acnet.non_convergence",
                ",\"non_convergence\":{\"stage\":\"continuation\",\"cause\":\"iteration_cap\",\"fixed_point_iterations\":0,",
            ],
        ),
        (
            "below-v-min",
            b10_request(0.95, 80.0, &format!("{nl}{ok}")),
            4,
            [
                "acnet.constant_power_below_minimum_voltage",
                ",\"constant_power_below_minimum_voltage\":{\"element\":\"load\",\"voltage_v\":",
            ],
        ),
    ]
}

#[test]
fn continuation_refusals_carry_stable_codes() {
    let refusals = continuation_input_refusals()
        .into_iter()
        .chain(continuation_trace_refusals());
    for (name, body, code, needles) in refusals {
        let out = run(&write(&format!("continuation_{name}"), &body));
        verdict(
            &format!("continuation-refuse/{name}"),
            out.exit_code == code
                && out.stdout.is_empty()
                && needles.iter().all(|n| out.stderr.contains(n)),
            &format!("exit {} {}", out.exit_code, out.stderr.trim()),
        );
    }
    // The typed fields are fs-acnet's, number for number.
    let path = write(
        "continuation_step_below_minimum_parity",
        &b10_request(
            0.95,
            30.0,
            &format!(
                "{}{}",
                nonlinear_block(0, 0, 2),
                continuation_block(0.5, 0.5, 0.5, 500)
            ),
        ),
    );
    let out = run(&path);
    let tight = fs_acnet::NonlinearControls {
        newton_max_iterations: 2,
        ..NEWTON
    };
    let wide = fs_acnet::ContinuationControls {
        initial_step: 0.5,
        min_step: 0.5,
        max_step: 0.5,
        ..TRACE
    };
    let library =
        with_cx(|cx| fs_acnet::trace_load_family(&b10_spec(0.95, 30.0), &tight, &wide, cx));
    let fields = match &library {
        Err(fs_acnet::AcNetError::NonConvergence {
            newton_iterations,
            worst_node,
            mismatch,
            ..
        }) => format!(
            ",\"non_convergence\":{{\"stage\":\"continuation\",\"cause\":\"step_below_minimum\",\"fixed_point_iterations\":0,\"newton_iterations\":{newton_iterations},\"worst_node\":{worst_node:?},\"mismatch_va\":{mismatch:?}}}}}"
        ),
        _ => "library did not refuse".into(),
    };
    verdict(
        "continuation-refuse/step-below-minimum-library-parity",
        out.stderr.trim_end().ends_with(&fields),
        &format!("{}; expected {fields}", out.stderr.trim()),
    );
    binary_parity("continuation-refuse/library-binary-parity", &path, &out);
    let help = cli(
        "continuation-help",
        ["acnet".to_string(), "--help".to_string()],
    );
    verdict(
        "continuation-help",
        help.stdout.contains(
            "continuation {initial_step, min_step, max_step, max_steps, nose_load_factor_tol}: only with the",
        ) && help.stdout.contains("fold_indicated (no steady state of the stated network"),
        "documents the continuation block and both outcomes",
    );
}

// X/R, peak_equivalent_xr and voltage unbalance through the verb
// (B-W1-ACNET-06 slice 4). Each network is written once, as the
// NetworkSpec fs-acnet takes, and its request is written from it.

/// `v` as the receipt writes it (a zero of either sign as `0.0`).
fn jnum(v: f64) -> String {
    format!("{:?}", if v == 0.0 { 0.0 } else { v })
}

fn jpair(z: C64) -> String {
    format!("[{},{}]", jnum(z.re), jnum(z.im))
}

fn jlist<T>(items: &[T], each: impl Fn(&T) -> String) -> String {
    format!("[{}]", items.iter().map(each).collect::<Vec<_>>().join(","))
}

fn jnames<S: AsRef<str>>(names: &[S]) -> String {
    jlist(names, |s| format!("{:?}", s.as_ref()))
}

/// `e` as a request element (the kinds these tests use).
fn element_json(e: &Element) -> String {
    let id = &e.id;
    match &e.kind {
        ElementKind::Impedance { a, b, z } => format!(
            r#"{{"id":"{id}","kind":"impedance","a":"{a}","b":"{b}","z":{}}}"#,
            jpair(*z)
        ),
        ElementKind::IdealSource { pos, neg, emf } => format!(
            r#"{{"id":"{id}","kind":"ideal_source","pos":"{pos}","neg":"{neg}","emf":{}}}"#,
            jpair(*emf)
        ),
        ElementKind::TheveninSource { pos, neg, emf, z } => format!(
            r#"{{"id":"{id}","kind":"thevenin_source","pos":"{pos}","neg":"{neg}","emf":{},"z":{}}}"#,
            jpair(*emf),
            jpair(*z)
        ),
        ElementKind::Series {
            from,
            to,
            z,
            shunt_half,
        } => format!(
            r#"{{"id":"{id}","kind":"series","from":{},"to":{},"z":{}{}}}"#,
            jnames(from),
            jnames(to),
            jlist(z, |&v| jpair(v)),
            shunt_half.as_ref().map_or_else(String::new, |y| format!(
                ",\"shunt_half\":{}",
                jlist(y, |&v| jpair(v))
            ))
        ),
        ElementKind::CurrentSource { from, to, current } => format!(
            r#"{{"id":"{id}","kind":"current_source","from":"{from}","to":"{to}","current":{}}}"#,
            jpair(*current)
        ),
        ElementKind::IdealConnection { a, b } => {
            format!(r#"{{"id":"{id}","kind":"ideal_connection","a":"{a}","b":"{b}"}}"#)
        }
        ElementKind::CoupledUnit(u) => coupled_unit_json(id, u),
        _ => format!("{{\"id\":\"{id}\",\"kind\":\"no request form in these tests\"}}"),
    }
}

/// A test base as the request and the receipt write it.
fn base_json(b: &TestBase) -> String {
    format!(
        r#"{{"s_va":{},"taps":[{},{}],"reference_temperature_c":{}}}"#,
        jnum(b.s_va),
        jnum(b.taps[0]),
        jnum(b.taps[1]),
        jnum(b.reference_temperature_c)
    )
}

/// `u` as a `coupled_unit` request element.
fn coupled_unit_json(id: &str, u: &CoupledUnit) -> String {
    let windings = jlist(&u.windings, |w| {
        format!(
            r#"{{"id":"{}","pos":"{}","neg":"{}","v_rated_v":{},"tap":{}}}"#,
            w.id,
            w.pos,
            w.neg,
            jnum(w.v_rated_v),
            jnum(w.tap)
        )
    });
    let leakage = jlist(&u.leakage, |p| {
        format!(
            r#"{{"windings":{},"r_pct":{},"x_pct":{},"base":{}}}"#,
            jnames(&p.windings),
            jnum(p.r_pct),
            jnum(p.x_pct),
            base_json(&p.base)
        )
    });
    format!(
        r#"{{"id":"{id}","kind":"coupled_unit","s_rated_va":{},"windings":{windings},"leakage":{leakage}{}}}"#,
        jnum(u.s_rated_va),
        magnetizing_json(u.magnetizing.as_ref())
    )
}

/// A unit's optional `magnetizing` member, with its leading comma.
fn magnetizing_json(m: Option<&Magnetizing>) -> String {
    m.map_or_else(String::new, |m| {
        format!(
            r#","magnetizing":{{"winding":"{}","g_pct":{},"b_pct":{}}}"#,
            m.winding,
            jnum(m.g_pct),
            jnum(m.b_pct)
        )
    })
}

/// `u` as a `centre_tapped_unit` request element.
fn centre_tap_json(id: &str, u: &CentreTappedUnit) -> String {
    let pair = |p: &HalfPair| {
        format!(
            r#"{{"r_pct":{},"x_pct":{},"base":{}}}"#,
            jnum(p.r_pct),
            jnum(p.x_pct),
            base_json(&p.base)
        )
    };
    let factors = |f: &HalfFactors| format!(r#"{{"k_r":{},"k_x":{}}}"#, jnum(f.k_r), jnum(f.k_x));
    let halves = match &u.halves {
        None => String::new(),
        Some(HalfWinding::Declared {
            h_x1x2,
            h_x2x3,
            x1x2_x2x3,
        }) => format!(
            r#","halves":{{"declared":{{"h_x1x2":{},"h_x2x3":{},"x1x2_x2x3":{}}}}}"#,
            pair(h_x1x2),
            pair(h_x2x3),
            pair(x1x2_x2x3)
        ),
        Some(HalfWinding::Factors { x1x2, x2x3 }) => format!(
            r#","halves":{{"factors":{{"x1x2":{},"x2x3":{}}}}}"#,
            factors(x1x2),
            factors(x2x3)
        ),
    };
    format!(
        r#"{{"id":"{id}","kind":"centre_tapped_unit","s_rated_va":{},"high":{},"v_high_v":{},"high_tap":{},"low":{},"v_half_v":{},"low_tap":{},"r_pct":{},"x_pct":{},"base":{}{halves}{}}}"#,
        jnum(u.s_rated_va),
        jnames(&u.high),
        jnum(u.v_high_v),
        jnum(u.high_tap),
        jnames(&u.low),
        jnum(u.v_half_v),
        jnum(u.low_tap),
        jnum(u.r_pct),
        jnum(u.x_pct),
        base_json(&u.base),
        magnetizing_json(u.magnetizing.as_ref())
    )
}

/// `bank` as a `three_phase_bank` request element.
fn bank_json(id: &str, bank: &ThreePhaseBank) -> String {
    let side = |s: &BankSide| {
        let connection = match &s.connection {
            Connection::Wye { neutral } => format!(r#""connection":"wye","neutral":"{neutral}""#),
            Connection::Delta => r#""connection":"delta""#.to_string(),
        };
        format!(
            r#"{{"lines":{},{connection},"v_line_v":{},"tap":{}}}"#,
            jnames(&s.lines),
            jnum(s.v_line_v),
            jnum(s.tap)
        )
    };
    let core = match bank.core {
        CoreType::SinglePhase => "single_phase",
        CoreType::ThreeLimb => "three_limb",
        CoreType::FiveLimb => "five_limb",
        CoreType::Shell => "shell",
    };
    let magnetizing = bank.magnetizing.as_ref().map_or_else(String::new, |m| {
        let side = match m.side {
            Side::High => "high",
            Side::Low => "low",
        };
        format!(
            r#","magnetizing":{{"side":"{side}","g_pct":{},"b_pct":{}{}}}"#,
            jnum(m.g_pct),
            jnum(m.b_pct),
            m.zero_sequence.map_or_else(String::new, |z| format!(
                r#","zero_sequence":{{"r_pct":{},"x_pct":{}}}"#,
                jnum(z.r_pct),
                jnum(z.x_pct)
            ))
        )
    });
    format!(
        r#"{{"id":"{id}","kind":"three_phase_bank","s_rated_va":{},"high":{},"low":{},"clock":{},"core":"{core}","r_pct":{},"x_pct":{},"base":{}{magnetizing}}}"#,
        jnum(bank.s_rated_va),
        side(&bank.high),
        side(&bank.low),
        bank.clock,
        jnum(bank.r_pct),
        jnum(bank.x_pct),
        base_json(&bank.base)
    )
}

/// The request of `spec` with request elements `elements`, followed by
/// `tail`.
fn request_from(spec: &NetworkSpec, elements: &[String], tail: &str) -> String {
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":{:?},
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":{:?},"nodes":{},
  "elements":[{}]{tail}}}"#,
        spec.frequency_hz,
        spec.reference,
        jnames(&spec.nodes),
        elements.join(","),
    )
}

/// The request of `spec`, followed by `tail`.
fn request_of(spec: &NetworkSpec, tail: &str) -> String {
    let elements: Vec<String> = spec.elements.iter().map(element_json).collect();
    request_from(spec, &elements, tail)
}

fn el_named(id: &str, kind: ElementKind) -> Element {
    Element {
        id: id.into(),
        kind,
    }
}

fn el_z(id: &str, a: &str, b: &str, re: f64, im: f64) -> Element {
    el_named(
        id,
        ElementKind::Impedance {
            a: a.into(),
            b: b.into(),
            z: C64::new(re, im),
        },
    )
}

fn el_e(id: &str, pos: &str, re: f64, im: f64) -> Element {
    el_named(
        id,
        ElementKind::IdealSource {
            pos: pos.into(),
            neg: "gnd".into(),
            emf: C64::new(re, im),
        },
    )
}

fn el_series(id: &str, from: &[&str], to: &[&str], z: Vec<C64>) -> Element {
    el_named(
        id,
        ElementKind::Series {
            from: from.iter().map(|n| (*n).to_string()).collect(),
            to: to.iter().map(|n| (*n).to_string()).collect(),
            z,
            shunt_half: None,
        },
    )
}

fn net(nodes: &[&str], elements: Vec<Element>) -> NetworkSpec {
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: nodes.iter().map(|n| (*n).to_string()).collect(),
        elements,
    }
}

/// App. B.16: in-phase 1 V sources feed `f` through 1 + j0.1 and
/// 0.1 + j2 ohm.
fn b16_network() -> NetworkSpec {
    net(
        &["gnd", "s1", "s2", "f"],
        vec![
            el_e("e1", "s1", 1.0, 0.0),
            el_e("e2", "s2", 1.0, 0.0),
            el_z("z1", "s1", "f", 1.0, 0.1),
            el_z("z2", "s2", "f", 0.1, 2.0),
        ],
    )
}

/// One R-L model, every impedance at X/R 4: a 277 V Thevenin source, a
/// feeder to `u` and a line on to `f`, unloaded.
fn rl_network() -> NetworkSpec {
    net(
        &["gnd", "s", "u", "f"],
        vec![
            el_named(
                "src",
                ElementKind::TheveninSource {
                    pos: "s".into(),
                    neg: "gnd".into(),
                    emf: C64::new(277.0, 0.0),
                    z: C64::new(0.02, 0.08),
                },
            ),
            el_z("feed", "s", "u", 0.1, 0.4),
            el_series("line", &["u"], &["f"], vec![C64::new(0.05, 0.2)]),
        ],
    )
}

/// Two sources 30 degrees apart feeding `p` and `q` at X/R 4, which only a
/// fault between them connects.
fn two_phases_network() -> NetworkSpec {
    net(
        &["gnd", "s1", "s2", "p", "q"],
        vec![
            el_e("e1", "s1", 1.0, 0.0),
            el_e("e2", "s2", 0.866_025_403_784_438_6, 0.5),
            el_z("z1", "s1", "p", 1.0, 4.0),
            el_z("z2", "s2", "q", 0.5, 2.0),
        ],
    )
}

/// A feeder and a line to `f`, with two resistive loads and a reactor at
/// `u`: the R network shorts the reactor, the X network both loads.
fn shorted_upstream_network() -> NetworkSpec {
    net(
        &["gnd", "s", "u", "f"],
        vec![
            el_e("e", "s", 1.0, 0.0),
            el_z("feed", "s", "u", 0.1, 0.5),
            el_z("line", "u", "f", 0.05, 0.2),
            el_z("m_load", "u", "gnd", 5.0, 0.0),
            el_z("c_load", "u", "gnd", 3.0, 0.0),
            el_z("a_reactor", "u", "gnd", 0.0, 8.0),
        ],
    )
}

fn xr_tail(id: &str, at: &[&str]) -> String {
    format!(r#","xr":[{{"id":{id:?},"at":{}}}]"#, jnames(at))
}

/// fs-acnet's `peak_equivalent_xr` of `spec` at `at` (one or two nodes).
fn library_peak(
    spec: &NetworkSpec,
    at: &[&str],
) -> Result<fs_acnet::PeakEquivalentXr, fs_acnet::AcNetError> {
    let dp = match at {
        [p, q] => fs_acnet::DrivingPoint::Between((*p).into(), (*q).into()),
        _ => fs_acnet::DrivingPoint::ToReference(
            at.first().map_or_else(String::new, |p| (*p).into()),
        ),
    };
    with_cx(|cx| fs_acnet::peak_equivalent_xr(spec, &dp, cx))
}

/// The receipt's `xr` entry for `id` at `at`, written from fs-acnet's
/// result `p` and the reason's text, when both ratios, the separate
/// reduction and both factors exist.
fn xr_entry(id: &str, at: &[&str], p: &fs_acnet::PeakEquivalentXr, reason: &str) -> Option<String> {
    let ratio = p.xr.complex_thevenin.ok()?;
    let s = p.xr.separate_rx.as_ref().ok()?;
    let factor = |f: &Result<fs_acnet::PeakFactor, fs_acnet::PeakFactorUndefined>| {
        f.as_ref().ok().map(|f| {
            format!(
                "{{\"x_over_r\":{},\"factor\":{},\"peak_a\":{}}}",
                jnum(f.x_over_r),
                jnum(f.factor),
                jnum(f.peak_a)
            )
        })
    };
    Some(format!(
        "{{\"id\":{id:?},\"at\":{},\"z_ohm\":{},\"i_sym_a\":{},\"complex_thevenin\":{{\"x_over_r\":{}}},\"separate_rx\":{{\"r_sep_ohm\":{},\"x_sep_ohm\":{},\"x_over_r\":{},\"shorted_in_r_network\":{},\"shorted_in_x_network\":{}}},\"peak_equivalent_xr\":{{\"label\":{:?},\"reason\":{reason},\"complex_thevenin\":{},\"separate_rx\":{}}},\"domains\":{{\"complex_thevenin\":{:?},\"separate_rx\":{:?},\"peak_equivalent_xr\":{:?}}}}}",
        jnames(at),
        jpair(p.xr.z_ohm),
        jnum(p.i_sym_a?),
        jnum(ratio),
        jnum(s.r_sep_ohm),
        jnum(s.x_sep_ohm),
        jnum(s.x_over_r),
        jnames(&s.shorted_in_r_network),
        jnames(&s.shorted_in_x_network),
        p.label.label(),
        factor(&p.complex_thevenin)?,
        factor(&p.separate_rx)?,
        fs_acnet::COMPLEX_THEVENIN_DOMAIN,
        fs_acnet::SEPARATE_RX_DOMAIN,
        fs_acnet::PEAK_EQUIVALENT_XR_DOMAIN,
    ))
}

/// A network whose ratios and factors all exist: name, network, driving
/// point, and the receipt text of the label's reason.
type XrCase = (&'static str, NetworkSpec, Vec<&'static str>, &'static str);

fn xr_cases() -> Vec<XrCase> {
    let mut shunted = rl_network();
    if let ElementKind::Series { shunt_half, .. } = &mut shunted.elements[2].kind {
        *shunt_half = Some(vec![C64::new(0.0, 1e-4)]);
    }
    let mut injected = rl_network();
    injected.elements.push(el_named(
        "inj",
        ElementKind::CurrentSource {
            from: "gnd".into(),
            to: "u".into(),
            current: C64::new(1.0, 0.0),
        },
    ));
    let mut loaded = rl_network();
    loaded.elements.push(el_z("load", "u", "gnd", 2.0, 8.0));
    vec![
        (
            "b16",
            b16_network(),
            vec!["f"],
            r#"{"kind":"several_ratios","first":"z1","second":"z2"}"#,
        ),
        ("one-rl", rl_network(), vec!["f"], "null"),
        ("two-phases", two_phases_network(), vec!["p", "q"], "null"),
        (
            "shorted-upstream",
            shorted_upstream_network(),
            vec!["f"],
            r#"{"kind":"several_ratios","first":"a_reactor","second":"c_load"}"#,
        ),
        (
            "line-shunt",
            shunted,
            vec!["f"],
            r#"{"kind":"shunt_admittance","element":"line"}"#,
        ),
        (
            "current-source",
            injected,
            vec!["f"],
            r#"{"kind":"current_source","element":"inj"}"#,
        ),
        (
            "prefault-load",
            loaded,
            vec!["f"],
            r#"{"kind":"prefault_current","element":"feed"}"#,
        ),
    ]
}

/// `i_sym_a` and both peak factors of the first `xr` entry in `receipt`.
fn peak_numbers(receipt: &str) -> (f64, f64, f64) {
    let peak = &receipt[receipt.find("\"peak_equivalent_xr\":").unwrap_or(0)..];
    let separate = &peak[peak.find("\"separate_rx\":").unwrap_or(0)..];
    (
        number_after(receipt, "\"i_sym_a\":"),
        number_after(peak, "\"factor\":"),
        number_after(separate, "\"factor\":"),
    )
}

#[test]
fn xr_through_the_verb_is_fs_acnet_peak_equivalent_xr() {
    let mut receipts = Vec::new();
    for (name, spec, at, reason) in xr_cases() {
        let path = write(
            &format!("xr_{name}"),
            &request_of(&spec, &xr_tail(name, &at)),
        );
        let out = run(&path);
        let library = library_peak(&spec, &at);
        let want = library
            .as_ref()
            .ok()
            .and_then(|p| xr_entry(name, &at, p, reason));
        verdict(
            &format!("xr/{name}-library-parity"),
            out.exit_code == 0
                && out.stderr.is_empty()
                && want.as_ref().is_some_and(|w| {
                    out.stdout
                        .contains(&format!("\"faults\":[],\"xr\":[{w}],\"no_claim\":"))
                }),
            &format!(
                "expected {want:?} from {library:?}; {}{}",
                out.stdout, out.stderr
            ),
        );
        if name == "b16" {
            binary_parity("xr/b16-library-binary-parity", &path, &out);
        }
        receipts.push((name, out.stdout));
    }
    let receipt = |name: &str| {
        receipts
            .iter()
            .find(|(n, _)| *n == name)
            .map_or("", |(_, s)| s.as_str())
    };
    let rel = |a: f64, b: f64| ((a - b) / b).abs();
    // O1 (App. B.16) and Counterexample E: the complex ratio's factor
    // 1.014579196, and the separate ratio 22/21's 1.077364446547285.
    let (_, complex, separate) = peak_numbers(receipt("b16"));
    verdict(
        "xr/b16-factors",
        (complex - 1.014_579_196).abs() <= 1e-9
            && (separate - 1.077_364_446_547_285).abs() <= 1e-15
            && receipt("b16").contains("\"label\":\"estimate(single_rl_equivalent)\""),
        &format!("{complex} and {separate}"),
    );
    // One R-L model: I_sym = 277 / (0.17 sqrt(17)), both factors kappa(4).
    let one = receipt("one-rl");
    let (i_sym, complex, separate) = peak_numbers(one);
    let peak_a = number_after(&one[one.find("\"factor\":").unwrap_or(0)..], "\"peak_a\":");
    verdict(
        "xr/one-rl-exact",
        rel(i_sym, 277.0 / (0.17 * 17f64.sqrt())) <= 1e-14
            && (complex - 1.477_393_063_716_972_8).abs() <= 1e-15
            && complex.to_bits() == separate.to_bits()
            && rel(peak_a, 825.690_790_295_628) <= 1e-14
            && one.contains("\"label\":\"exact(single_rl)\",\"reason\":null,"),
        &format!("I_sym {i_sym}, factors {complex} and {separate}, peak {peak_a} A"),
    );
    // Between p and q: I_sym = |E1 - E2| / |Z1 + Z2| = 2 sin 15 / (1.5 sqrt(17)).
    let (i_sym, _, _) = peak_numbers(receipt("two-phases"));
    let want = (2.0 - 3f64.sqrt()).sqrt() / (1.5 * 17f64.sqrt());
    verdict(
        "xr/two-phases-between",
        rel(i_sym, want) <= 1e-14 && receipt("two-phases").contains("\"at\":[\"p\",\"q\"],"),
        &format!("I_sym {i_sym} vs {want}"),
    );
    let shorted = receipt("shorted-upstream");
    let (r_sep, x_sep) = (
        number_after(shorted, "\"r_sep_ohm\":"),
        number_after(shorted, "\"x_sep_ohm\":"),
    );
    verdict(
        "xr/shorted-lists",
        shorted.contains(
            "\"shorted_in_r_network\":[\"a_reactor\"],\"shorted_in_x_network\":[\"c_load\",\"m_load\"]}",
        ) && rel(r_sep, 0.05) <= 1e-14
            && rel(x_sep, 0.2) <= 1e-14,
        &format!("R_sep {r_sep}, X_sep {x_sep}"),
    );
}

#[test]
fn xr_values_that_do_not_exist_are_not_computed() {
    let source = || el_e("e", "s", 1.0, 0.0);
    let mut bolted = rl_network();
    bolted.elements.push(el_named(
        "bolt",
        ElementKind::IdealConnection {
            a: "f".into(),
            b: "gnd".into(),
        },
    ));
    let pure_x = |x: f64| C64::new(0.0, x);
    let cases: [(&str, NetworkSpec, &str, [&str; 2]); 5] = [
        (
            "lossless",
            net(
                &["gnd", "s", "f"],
                vec![source(), el_z("reactor", "s", "f", 0.0, 0.5)],
            ),
            "f",
            [
                r#""complex_thevenin":{"not_computed":"zero_resistance"},"separate_rx":{"not_computed":"separate_rx_undefined","part":"resistance","cause":"shorted_at_driving_point","element":"reactor","error":null},"#,
                r#""complex_thevenin":{"not_computed":"ratio_not_computed"},"separate_rx":{"not_computed":"ratio_not_computed"}},"#,
            ],
        ),
        (
            "capacitive",
            net(
                &["gnd", "s", "f"],
                vec![source(), el_z("cap", "s", "f", 1.0, -2.0)],
            ),
            "f",
            [
                r#""complex_thevenin":{"x_over_r":-2.0},"#,
                r#""complex_thevenin":{"not_computed":"negative_ratio"},"separate_rx":{"not_computed":"negative_ratio"}},"#,
            ],
        ),
        (
            "bolted",
            bolted,
            "f",
            [
                r#""i_sym_a":null,"complex_thevenin":{"not_computed":"zero_resistance"},"separate_rx":{"not_computed":"separate_rx_undefined","part":"resistance","cause":"shorted_at_driving_point","element":null,"error":null},"#,
                r#""complex_thevenin":{"not_computed":"ratio_not_computed"},"separate_rx":{"not_computed":"ratio_not_computed"}},"#,
            ],
        ),
        (
            "resistor-across-a-source",
            net(
                &["gnd", "s", "f"],
                vec![
                    source(),
                    el_z("r_across", "s", "gnd", 10.0, 0.0),
                    el_z("feed", "s", "f", 0.1, 0.3),
                    el_z("load", "f", "gnd", 3.0, 1.0),
                ],
            ),
            "f",
            [
                r#""separate_rx":{"not_computed":"separate_rx_undefined","part":"reactance","cause":"refused","element":"r_across","error":"acnet.inconsistent_ideal_source"},"#,
                r#""separate_rx":{"not_computed":"ratio_not_computed"}},"#,
            ],
        ),
        (
            "not-separable",
            net(
                &["gnd", "s", "a", "b"],
                vec![
                    source(),
                    el_series(
                        "cable2",
                        &["s", "s"],
                        &["a", "b"],
                        vec![pure_x(0.5), pure_x(0.1), pure_x(0.1), pure_x(0.6)],
                    ),
                    el_z("la", "a", "gnd", 1.0, 0.5),
                    el_z("lb", "b", "gnd", 1.0, 0.5),
                ],
            ),
            "a",
            [
                r#""separate_rx":{"not_computed":"separate_rx_undefined","part":"resistance","cause":"not_separable","element":"cable2","error":null},"#,
                r#""separate_rx":{"not_computed":"ratio_not_computed"}},"#,
            ],
        ),
    ];
    for (name, spec, at, needles) in cases {
        let out = run(&write(
            &format!("xr_undefined_{name}"),
            &request_of(&spec, &xr_tail(name, &[at])),
        ));
        verdict(
            &format!("xr-not-computed/{name}"),
            out.exit_code == 0
                && out.stderr.is_empty()
                && needles.iter().all(|n| out.stdout.contains(n)),
            &format!("{}{}", out.stdout, out.stderr),
        );
    }
}

/// The `xr` refusals.
fn xr_refusals() -> Vec<StudyRefusal> {
    let b16 = |tail: &str| request_of(&b16_network(), tail);
    vec![
        (
            "xr-with-the-nonlinear-block",
            b10_request(
                0.95,
                30.0,
                &format!("{}{}", nonlinear_block(0, 0, 30), xr_tail("x", &["bus"])),
            ),
            4,
            ["acnet.unsupported", "xr with the nonlinear block"],
        ),
        (
            "xr-with-continuation",
            b10_request(
                0.95,
                30.0,
                &format!("{}{}", traced_tail(), xr_tail("x", &["bus"])),
            ),
            4,
            ["acnet.unsupported", "xr with the nonlinear block"],
        ),
        (
            "xr-unknown-node",
            b16(&xr_tail("x", &["nowhere"])),
            4,
            [
                "acnet.unknown_terminal",
                r#"xr[0] \"x\": Thevenin terminal \"nowhere\""#,
            ],
        ),
        (
            "xr-three-nodes",
            b16(&xr_tail("x", &["f", "s1", "s2"])),
            3,
            ["acnet.input", "xr[0].at names 3 nodes"],
        ),
        (
            "xr-no-node",
            b16(&xr_tail("x", &[])),
            3,
            ["acnet.input", "xr[0].at names 0 nodes"],
        ),
        (
            "xr-duplicate-id",
            b16(r#","xr":[{"id":"x","at":["f"]},{"id":"x","at":["s1"]}]"#),
            3,
            ["acnet.input", r#"request.xr: duplicate id \"x\""#],
        ),
        (
            "xr-unknown-field",
            b16(r#","xr":[{"id":"x","at":["f"],"peak":false}]"#),
            3,
            ["acnet.input", r#"xr[0]: unknown field \"peak\""#],
        ),
        (
            "xr-not-an-array",
            b16(r#","xr":{"id":"x","at":["f"]}"#),
            3,
            ["acnet.input", "request.xr must be an array"],
        ),
    ]
}

/// The `unbalance` refusals.
fn unbalance_refusals() -> Vec<StudyRefusal> {
    let unbalance =
        |entries: &str| request_of(&b16_network(), &format!(",\"unbalance\":[{entries}]"));
    let entry = r#"{"id":"u","lines":["s1","s2","f"],"rotation":"abc"}"#;
    vec![
        (
            "unbalance-two-lines",
            unbalance(r#"{"id":"u","lines":["s1","s2"],"rotation":"abc"}"#),
            3,
            ["acnet.input", "unbalance[0].lines names 2 nodes"],
        ),
        (
            "unbalance-rotation-missing",
            unbalance(r#"{"id":"u","lines":["s1","s2","f"]}"#),
            3,
            [
                "acnet.input",
                "unbalance[0]: missing required field rotation",
            ],
        ),
        (
            "unbalance-rotation-unknown",
            unbalance(r#"{"id":"u","lines":["s1","s2","f"],"rotation":"cba"}"#),
            3,
            ["acnet.input", "unbalance[0].rotation must be"],
        ),
        (
            "unbalance-unknown-node",
            unbalance(r#"{"id":"u","lines":["s1","s2","nowhere"],"rotation":"abc"}"#),
            3,
            [
                "acnet.input",
                r#"unbalance[0].lines[2] \"nowhere\" is not in request.nodes"#,
            ],
        ),
        (
            "unbalance-node-twice",
            unbalance(r#"{"id":"u","lines":["s1","f","s1"],"rotation":"abc"}"#),
            3,
            ["acnet.input", r#"unbalance[0].lines names \"s1\" twice"#],
        ),
        (
            "unbalance-duplicate-id",
            unbalance(&format!("{entry},{entry}")),
            3,
            ["acnet.input", r#"request.unbalance: duplicate id \"u\""#],
        ),
    ]
}

#[test]
fn xr_and_unbalance_refusals_carry_stable_codes() {
    for (name, body, code, needles) in xr_refusals().into_iter().chain(unbalance_refusals()) {
        let out = run(&write(&format!("derived_{name}"), &body));
        verdict(
            &format!("derived-refuse/{name}"),
            out.exit_code == code
                && out.stdout.is_empty()
                && needles.iter().all(|n| out.stderr.contains(n)),
            &format!("exit {} {}", out.exit_code, out.stderr.trim()),
        );
    }
    let help = cli("derived-help", ["acnet".to_string(), "--help".to_string()]);
    verdict(
        "derived-help",
        help.stdout
            .contains("xr [{id, at [p] | [p, q]}]: X/R at the driving point")
            && help
                .stdout
                .contains("unbalance [{id, lines [a, b, c], rotation: abc | acb}]")
            && help.stdout.contains("nor with xr."),
        "documents the xr and unbalance blocks",
    );
}

/// Line-to-line 480, 470 and 460 V (the ACNET-06 sizing's example): the
/// lines held at 0, -480 and (x, y) V behind delta loads.
fn unbalanced_network() -> NetworkSpec {
    let x = -230.3125_f64;
    let y = (460.0_f64 * 460.0 - x * x).sqrt();
    net(
        &["gnd", "a", "b", "c"],
        vec![
            el_e("va", "a", 0.0, 0.0),
            el_e("vb", "b", -480.0, 0.0),
            el_e("vc", "c", x, y),
            el_z("zab", "a", "b", 10.0, 2.0),
            el_z("zbc", "b", "c", 12.0, 3.0),
            el_z("zca", "c", "a", 9.0, 1.0),
        ],
    )
}

/// An `unbalance` block of `lines` read both ways, as entries `abc` and
/// `acb`.
fn unbalance_tail(lines: [&str; 3]) -> String {
    format!(
        r#","unbalance":[{{"id":"abc","lines":{l},"rotation":"abc"}},{{"id":"acb","lines":{l},"rotation":"acb"}}]"#,
        l = jnames(&lines)
    )
}

/// One `unbalance_tail` entry's receipt text from fs-acnet, through its
/// `definitions` key: the voltages of `lines` in `report`, read under
/// `rotation`.
fn unbalance_entry(
    report: &fs_acnet::NetworkReport,
    lines: [&str; 3],
    id: &str,
    rotation: fs_acnet::Rotation,
) -> Option<String> {
    let mut v = [C64::ZERO; 3];
    for (slot, node) in v.iter_mut().zip(lines) {
        *slot = report
            .node_voltages
            .iter()
            .find(|x| x.node == node)?
            .voltage;
    }
    let u = fs_acnet::voltage_unbalance(v, rotation).ok()?;
    let s = &u.sequences;
    Some(format!(
        "{{\"id\":\"{id}\",\"lines\":{},\"rotation\":\"{id}\",\"line_to_line_v\":{},\"magnitudes_v\":{},\"average_v\":{},\"max_deviation_ratio\":{},\"negative_sequence_ratio\":{},\"sequences\":{{\"zero\":{},\"positive\":{},\"negative\":{}}},\"definitions\":",
        jnames(&lines),
        jlist(&u.line_to_line_v, |&z| jpair(z)),
        jlist(&u.magnitudes_v, |&m| jnum(m)),
        jnum(u.average_v),
        jnum(u.max_deviation_ratio),
        jnum(u.negative_sequence_ratio),
        jpair(s.zero),
        jpair(s.positive),
        jpair(s.negative),
    ))
}

/// One verdict: both of `out`'s `unbalance` entries are fs-acnet's, read
/// from `report`, number for number.
fn unbalance_parity(
    case: &str,
    out: &fs_cli::CommandOutput,
    report: Option<&fs_acnet::NetworkReport>,
    lines: [&str; 3],
) {
    let want = report.and_then(|r| {
        [
            ("abc", fs_acnet::Rotation::Abc),
            ("acb", fs_acnet::Rotation::Acb),
        ]
        .into_iter()
        .map(|(id, rotation)| unbalance_entry(r, lines, id, rotation))
        .collect::<Option<Vec<_>>>()
    });
    verdict(
        case,
        out.exit_code == 0
            && out.stderr.is_empty()
            && want
                .as_ref()
                .is_some_and(|w| w.iter().all(|e| out.stdout.contains(e.as_str()))),
        &format!("expected {want:?}; {}{}", out.stdout, out.stderr),
    );
}

#[test]
fn unbalance_reads_the_linear_steady_state() {
    let lines = ["a", "b", "c"];
    let spec = unbalanced_network();
    let path = write(
        "unbalance_480_470_460",
        &request_of(&spec, &unbalance_tail(lines)),
    );
    let out = run(&path);
    let report = with_cx(|cx| fs_acnet::factor(&spec, cx).and_then(|f| f.solve(cx)));
    unbalance_parity(
        "unbalance/linear-library-parity",
        &out,
        report.as_ref().ok(),
        lines,
    );
    binary_parity("unbalance/library-binary-parity", &path, &out);
    let s = &out.stdout;
    let abc = object_from(s, "abc", "lines");
    let deviation = number_after(abc, "\"max_deviation_ratio\":");
    let negative = number_after(abc, "\"negative_sequence_ratio\":");
    let reverse = number_after(
        object_from(s, "acb", "lines"),
        "\"negative_sequence_ratio\":",
    );
    let magnitudes = numbers_after(abc, "\"magnitudes_v\":", 3);
    verdict(
        "unbalance/480-470-460-hand-values",
        (100.0 * deviation - 2.1277).abs() <= 5e-5
            && (100.0 * negative - 2.4576).abs() <= 5e-5
            && (negative * reverse - 1.0).abs() <= 1e-12
            && magnitudes
                .iter()
                .zip([480.0, 470.0, 460.0])
                .all(|(m, w)| (m - w).abs() <= 1e-9 * w),
        &format!("magnitudes {magnitudes:?}; {deviation} and {negative} (acb {reverse})"),
    );
    // Three lines at one potential: no deviation ratio exists.
    let mut dead = b16_network();
    dead.nodes.extend(["x", "y", "z"].map(String::from));
    for n in ["x", "y", "z"] {
        dead.elements
            .push(el_z(&format!("r{n}"), n, "gnd", 1.0, 0.0));
    }
    let out = run(&write(
        "unbalance_dead_lines",
        &request_of(
            &dead,
            r#","unbalance":[{"id":"dead","lines":["x","y","z"],"rotation":"abc"}]"#,
        ),
    ));
    verdict(
        "unbalance/zero-average-not-computed",
        out.exit_code == 0
            && out.stdout.contains(
                r#""unbalance":[{"id":"dead","lines":["x","y","z"],"rotation":"abc","not_computed":"zero_average","definitions":"#,
            ),
        &format!("{}{}", out.stdout, out.stderr),
    );
}

#[test]
fn unbalance_reads_the_nonlinear_and_traced_steady_states_and_no_fold() {
    // The nonlinear steady state, and the traced one at the same load.
    let b10_lines = ["s", "bus", "gnd"];
    let tail = |block: String| format!("{block}{}", unbalance_tail(b10_lines));
    let out = run(&write(
        "unbalance_b10_newton",
        &b10_request(0.95, 30.0, &tail(nonlinear_block(0, 0, 30))),
    ));
    let library = with_cx(|cx| fs_acnet::solve_nonlinear(&b10_spec(0.95, 30.0), &NEWTON, cx));
    unbalance_parity(
        "unbalance/nonlinear-library-parity",
        &out,
        library.as_ref().ok().map(|r| &r.network),
        b10_lines,
    );
    let out = run(&write(
        "unbalance_b10_reached",
        &b10_request(0.95, 30.0, &tail(traced_tail())),
    ));
    let library =
        with_cx(|cx| fs_acnet::trace_load_family(&b10_spec(0.95, 30.0), &NEWTON, &TRACE, cx));
    let reached = match &library {
        Ok(fs_acnet::ContinuationOutcome::Reached(r)) => Some(&r.steady_state.network),
        _ => None,
    };
    unbalance_parity("unbalance/reached-library-parity", &out, reached, b10_lines);
    // A fold has no steady state of the stated network: each entry is
    // not computed, and none is read from the nose member.
    let out = run(&write(
        "unbalance_b10_fold",
        &b10_request(1.05, 30.0, &tail(traced_tail())),
    ));
    let s = &out.stdout;
    let block = s
        .find("\"unbalance\":[")
        .zip(s.find("],\"no_claim\":"))
        .map_or("", |(a, b)| s.get(a..b).unwrap_or(""));
    verdict(
        "unbalance/fold-has-no-steady-state",
        out.exit_code == 0
            && s.contains("\"outcome\":\"fold_indicated\",")
            && block.contains(
                r#"{"id":"abc","lines":["s","bus","gnd"],"rotation":"abc","not_computed":"no_steady_state","definitions":"#,
            )
            && block.contains(
                r#"{"id":"acb","lines":["s","bus","gnd"],"rotation":"acb","not_computed":"no_steady_state","definitions":"#,
            )
            && !block.contains("\"line_to_line_v\":"),
        &format!("{}{}", out.stdout, out.stderr),
    );
}

/// The derived receipts' bytes, pinned from the verb at slice 4: App. B.16's
/// `xr` with its peak, and the 480/470/460 V unbalance read both ways.
/// ACNET-03 slice 1 repinned `b16-xr`: its three domain strings now name
/// the coupled unit's magnetizing branch; with the old strings put back the
/// masked bytes hash to the slice-4 pin `a6869d3e…0c72`.
const DERIVED_PINS: [Pin; 2] = [
    (
        "b16-xr",
        0,
        "df298799e1980b357feac883def7636e45fafd5bd6ae570eed2d0e1384224f0c",
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
    ),
    (
        "unbalance-480-470-460",
        0,
        "fb812bd89405275e2e25dbafd05353a73f6b20218028392a837bab68127998a3",
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
    ),
];

#[test]
fn xr_and_unbalance_receipts_keep_their_bytes() {
    let outputs = [
        run(&write(
            "pin_b16_xr",
            &request_of(&b16_network(), &xr_tail("f", &["f"])),
        )),
        run(&write(
            "pin_unbalance",
            &request_of(&unbalanced_network(), &unbalance_tail(["a", "b", "c"])),
        )),
    ];
    check_pins("derived-bytes", &DERIVED_PINS, outputs);
}

// Coupled units through the verb (B-W1-ACNET-03 slice 4): App. B.1 on a
// Dyn1 `three_phase_bank` and App. B.2b on a `centre_tapped_unit`, each
// against its closed form and bitwise against fs-acnet's own builders; every
// field the verb reads, bitwise; the refusals. Each request is written from
// the fs-acnet value it describes.

/// App. B.1's 2,000 kVA Dyn1 bank `t`, 13.8 kV delta to 480 V wye (neutral
/// `n`), single-phase cores, purely reactive at `z_pct`.
fn b1_bank(z_pct: f64) -> ThreePhaseBank {
    let side = |prefix: &str, connection: Connection, v_line_v: f64| BankSide {
        lines: [1, 2, 3].map(|k| format!("{prefix}{k}")),
        connection,
        v_line_v,
        tap: 1.0,
    };
    ThreePhaseBank {
        s_rated_va: 2.0e6,
        high: side("H", Connection::Delta, 13_800.0),
        low: side(
            "X",
            Connection::Wye {
                neutral: "n".into(),
            },
            480.0,
        ),
        clock: 1,
        core: CoreType::SinglePhase,
        r_pct: 0.0,
        x_pct: z_pct,
        base: TestBase {
            s_va: 2.0e6,
            taps: [1.0, 1.0],
            reference_temperature_c: 85.0,
        },
        magnetizing: None,
    }
}

/// `bank` as `t` on an infinite bus at `pu` of 13.8 kV (positive
/// sequence), its low neutral `n` tied to gnd when `grounded`, as fs-acnet
/// takes it.
fn bank_spec(bank: &ThreePhaseBank, pu: f64, grounded: bool) -> NetworkSpec {
    let v = pu * 13_800.0 / 3.0_f64.sqrt();
    let mut elements: Vec<Element> = (0..3_u8)
        .map(|k| {
            let deg = (-120.0 * f64::from(k)).to_radians();
            el_e(
                &format!("src{k}"),
                &format!("H{}", k + 1),
                v * deg.cos(),
                v * deg.sin(),
            )
        })
        .collect();
    if grounded {
        elements.push(el_named(
            "xn",
            ElementKind::IdealConnection {
                a: "n".into(),
                b: "gnd".into(),
            },
        ));
    }
    elements.extend(bank.elements("t").unwrap().elements);
    let mut nodes = vec!["gnd", "H1", "H2", "H3", "X1", "X2", "X3", "n"];
    if let Connection::Wye { neutral } = &bank.high.connection {
        nodes.push(neutral);
    }
    net(&nodes, elements)
}

/// That network as a request, the bank as one `three_phase_bank`, followed
/// by `tail`.
fn bank_request(bank: &ThreePhaseBank, pu: f64, grounded: bool, tail: &str) -> String {
    let spec = bank_spec(bank, pu, grounded);
    let mut elements: Vec<String> = spec
        .elements
        .iter()
        .filter(|e| !e.id.starts_with("t."))
        .map(element_json)
        .collect();
    elements.push(bank_json("t", bank));
    request_from(&spec, &elements, tail)
}

/// App. B.1's bank network (see `bank_spec`).
fn b1_bank_spec(z_pct: f64, pu: f64, grounded: bool) -> NetworkSpec {
    bank_spec(&b1_bank(z_pct), pu, grounded)
}

/// App. B.1's bank request (see `bank_request`).
fn b1_bank_request(z_pct: f64, pu: f64, grounded: bool, tail: &str) -> String {
    bank_request(&b1_bank(z_pct), pu, grounded, tail)
}

/// The receipt's `coupled_units` entry fs-acnet's stamp of `id` in `spec`
/// gives (pairs bitwise, as the receipt writes them).
fn unit_entry(spec: &NetworkSpec, id: &str) -> String {
    let unit = spec
        .elements
        .iter()
        .find_map(|e| match &e.kind {
            ElementKind::CoupledUnit(u) if e.id == id => Some(u),
            _ => None,
        })
        .unwrap();
    let pairs = jlist(&unit.stamped_pairs(id).unwrap(), |p| {
        format!(
            r#"{{"windings":{},"z_pu":{},"r_pct":{},"x_pct":{},"base":{}}}"#,
            jnames(&p.windings),
            jpair(p.z_pu),
            jnum(p.r_pct),
            jnum(p.x_pct),
            base_json(&p.base)
        )
    });
    format!(
        r#"{{"id":"{id}","leakage_passive":{},"pairs":{pairs}}}"#,
        unit.passivity(id).unwrap().passive()
    )
}

const B1_BANK_FAULTS: &str = r#","faults":[
    {"id":"3ph","branches":[{"id":"a","from":"X1","to":"gnd"},{"id":"b","from":"X2","to":"gnd"},{"id":"c","from":"X3","to":"gnd"}]},
    {"id":"lg","branches":[{"id":"a","from":"X1","to":"gnd"}]}]"#;

/// App. B.1 through a `three_phase_bank`, at `b1_cases`' five cases without
/// the motor group: the closed form and B.1's printed values, bitwise
/// against fs-acnet on the bank's own cores, and the same receipt as the
/// three cores given as `coupled_unit` elements.
#[test]
fn b1_through_a_three_phase_bank_is_the_library_and_the_appendix() {
    for (name, z, pu, motors, want, printed) in b1_cases() {
        if motors {
            continue;
        }
        let z_pct = 100.0 * z;
        let out = run(&write(
            &format!("bank_b1_{name}"),
            &b1_bank_request(z_pct, pu, true, B1_BANK_FAULTS),
        ));
        let s = &out.stdout;
        verdict(
            &format!("bank-verb/{name}/exit-ok"),
            out.exit_code == 0,
            &out.stderr,
        );
        let three = object_from(s, "3ph", "method");
        let currents: Vec<(C64, f64)> = ["X1", "X2", "X3"]
            .iter()
            .map(|p| terminal(three, p))
            .collect();
        let (i_lg, m_lg) = terminal(object_from(s, "lg", "method"), "X1");
        verdict(
            &format!("bank-verb/{name}/closed-form-and-appendix"),
            currents
                .iter()
                .chain([(i_lg, m_lg)].iter())
                .all(|&(_, m)| (m - want).abs() <= 1e-9 * want && (m - printed).abs() <= 1.0),
            &format!(
                "3-phase {currents:?}, L-G {m_lg} A; closed form {want} A, App. B.1 {printed} A"
            ),
        );
        let spec = b1_bank_spec(z_pct, pu, true);
        let (lib3, lib_lg) = with_cx(|cx| {
            let network = fs_acnet::factor(&spec, cx).unwrap();
            let three = network
                .fault(
                    &[
                        bolted("a", "X1", "gnd"),
                        bolted("b", "X2", "gnd"),
                        bolted("c", "X3", "gnd"),
                    ],
                    cx,
                )
                .unwrap();
            (
                three,
                network.fault(&[bolted("a", "X1", "gnd")], cx).unwrap(),
            )
        });
        let mut pairs: Vec<(C64, C64)> = ["X1", "X2", "X3"]
            .iter()
            .enumerate()
            .map(|(k, p)| (currents[k].0, computed(&lib3, p)))
            .collect();
        pairs.push((i_lg, computed(&lib_lg, "X1")));
        let differ: Vec<_> = pairs.iter().filter(|(v, l)| !same(*v, *l)).collect();
        verdict(
            &format!("bank-verb/{name}/library-parity-bitwise"),
            differ.is_empty(),
            &format!("differ (verb, library): {differ:?}"),
        );
        let cores = run(&write(
            &format!("bank_b1_{name}_cores"),
            &request_of(&spec, B1_BANK_FAULTS),
        ));
        let bank_entry = r#""banks":[{"id":"t","cores":["t.a","t.b","t.c"],"notes":[]}]"#;
        verdict(
            &format!("bank-verb/{name}/the-bank-is-its-three-cores"),
            cores.exit_code == 0
                && s.contains(bank_entry)
                && *s == cores.stdout.replacen("\"banks\":[]", bank_entry, 1),
            &format!("exit {}; {}", cores.exit_code, cores.stderr),
        );
        let entries = ["t.a", "t.b", "t.c"]
            .map(|id| unit_entry(&spec, id))
            .join(",");
        verdict(
            &format!("bank-verb/{name}/echo-predicate-and-islands"),
            s.contains(&format!("\"coupled_units\":[{entries}],"))
                && s.contains(
                    "\"pairs\":[{\"windings\":[\"H\",\"X\"],\"z_pu\":[0.0,",
                )
                && s.contains(r#""base":{"s_va":666666.6666666666,"taps":[1.0,1.0],"reference_temperature_c":85.0}"#)
                && s.contains("\"coupled_unit.r_at_stated_reference_temperature\"")
                && s.contains("\"gauge_islands\":[],"),
            {
                let tail = &s[s.find("\"coupled_units\"").unwrap_or(0)..];
                &tail[..tail.len().min(400)]
            },
        );
    }
}

/// App. B.1's motor group at the terminals of a `three_phase_bank`, which is
/// one element of the request and three of the network. The motors keep the
/// voltage behind them whether they follow the bank or come before it.
#[test]
fn b1_motors_behind_a_three_phase_bank_feed_the_fault() {
    let motors: Vec<String> = [1, 2, 3]
        .iter()
        .map(|k| {
            format!(
                r#"{{"id":"m{k}","kind":"subtransient_source","pos":"X{k}","neg":"gnd","x_d_pp_pu":0.17,"base_kva":1500,"base_v":480}}"#
            )
        })
        .collect();
    let network = |z: f64, pu: f64| {
        let bank = b1_bank(100.0 * z);
        let spec = bank_spec(&bank, pu, true);
        let mut elements: Vec<String> = spec
            .elements
            .iter()
            .filter(|e| !e.id.starts_with("t."))
            .map(element_json)
            .collect();
        elements.push(bank_json("t", &bank));
        (spec, elements)
    };
    let mut seen = 0;
    for (name, z, pu, with_motors, want, printed) in b1_cases() {
        if !with_motors {
            continue;
        }
        let (spec, elements) = network(z, pu);
        for (order, elements) in [
            ("after", [elements.clone(), motors.clone()].concat()),
            ("before", [motors.clone(), elements].concat()),
        ] {
            let out = run(&write(
                &format!("bank_{name}_{order}"),
                &request_from(&spec, &elements, B1_BANK_FAULTS),
            ));
            let s = &out.stdout;
            verdict(
                &format!("bank-motors/{name}/{order}/exit-ok"),
                out.exit_code == 0,
                &out.stderr,
            );
            let three = object_from(s, "3ph", "method");
            let currents = ["X1", "X2", "X3"].map(|p| terminal(three, p).1);
            verdict(
                &format!("bank-motors/{name}/{order}/closed-form-and-appendix"),
                currents
                    .iter()
                    .all(|m| (m - want).abs() <= 1e-9 * want && (m - printed).abs() <= 1.0),
                &format!("{currents:?} A; closed form {want} A, App. B.1 {printed} A"),
            );
            // E'' is the no-load voltage, so the motors leave it as it is.
            let bus = complex_after(s, "{\"node\":\"X1\",\"v\":").abs();
            let no_load = pu * 480.0 / 3.0_f64.sqrt();
            verdict(
                &format!("bank-motors/{name}/{order}/no-load-voltage"),
                (bus - no_load).abs() <= 1e-9 * no_load,
                &format!("{bus} V, no load {no_load} V"),
            );
            seen += 1;
        }
    }
    verdict("bank-motors/cases", seen == 6, &format!("{seen}"));
    // A source that shares its id with another element has no one voltage.
    let (spec, elements) = network(0.0575, 1.0);
    let twin = r#"{"id":"m1","kind":"impedance","a":"X1","b":"gnd","z":[1000,0]}"#;
    let twice = [vec![twin.to_string()], elements, motors].concat();
    let out = run(&write(
        "bank_motors_twice",
        &request_from(&spec, &twice, B1_BANK_FAULTS),
    ));
    verdict(
        "bank-motors/shared-id-refused",
        out.exit_code == 4 && out.stderr.contains("\"acnet.duplicate_element\""),
        &out.stderr,
    );
}

/// A bank on a three-limb, five-limb or shell core names fs-acnet's model
/// notes for that core in its `banks` entry.
#[test]
fn a_bank_receipt_names_its_core_notes() {
    for (name, core) in [
        ("three_limb", CoreType::ThreeLimb),
        ("five_limb", CoreType::FiveLimb),
        ("shell", CoreType::Shell),
    ] {
        let request = b1_bank_request(5.75, 1.0, true, "").replacen(
            "\"core\":\"single_phase\"",
            &format!("\"core\":\"{name}\""),
            1,
        );
        let out = run(&write(&format!("bank_notes_{name}"), &request));
        let notes = ThreePhaseBank {
            core,
            ..b1_bank(5.75)
        }
        .elements("t")
        .unwrap()
        .notes;
        let entry = format!(
            r#""banks":[{{"id":"t","cores":["t.a","t.b","t.c"],"notes":{}}}]"#,
            jnames(&notes)
        );
        verdict(
            &format!("bank-verb/notes/{name}"),
            out.exit_code == 0 && !notes.is_empty() && out.stdout.contains(&entry),
            &format!("exit {} {}; expected {entry}", out.exit_code, out.stderr),
        );
    }
}

/// An ungrounded wye secondary is a gauge island: its voltages are
/// relative to its first node, and every line-to-line voltage is exact.
#[test]
fn an_ungrounded_secondary_is_reported_as_a_gauge_island() {
    let out = run(&write(
        "bank_gauge_island",
        &b1_bank_request(5.75, 1.0, false, ""),
    ));
    let s = &out.stdout;
    let v = |node: &str| complex_after(s, &format!("{{\"node\":\"{node}\",\"v\":"));
    let ll = [("X1", "X2"), ("X2", "X3"), ("X3", "X1")].map(|(a, b)| (v(a) - v(b)).abs());
    verdict(
        "bank-verb/gauge-island",
        out.exit_code == 0
            && s.contains(
                r#""gauge_islands":[{"gauge":"X1","nodes":["X1","X2","X3","n"],"link":"windings","voltages":"relative_to_gauge"}],"#,
            )
            && v("X1") == C64::ZERO
            && ll.iter().all(|m| (m - 480.0).abs() <= 1e-9 * 480.0),
        &format!("exit {} {}; |V_LL| {ll:?}", out.exit_code, out.stderr),
    );
}

/// A node set with no path to the reference or an ideal source (FE
/// B-W1-ACNET-13, the plan's `floating_gauge`; refused as
/// `acnet.floating_island` before): solved with its first node by name held
/// at 0 V, listed in `gauge_islands` with link `isolated` although the
/// network holds no coupled unit, and named by the domain predicate. The
/// current source inside it, drawn from p into q, sets `V_q - V_p = I Z`.
#[test]
fn an_isolated_island_is_reported_without_a_coupled_unit() {
    let body = lost_neutral("plus_j_omega_t", "rms")
        .replace(
            "\"nodes\":[\"gnd\",\"l1\",\"l2\",\"m\"]",
            "\"nodes\":[\"gnd\",\"l1\",\"l2\",\"m\",\"p\",\"q\"]",
        )
        .replace(
            "\"z\":[50,0]}",
            "\"z\":[50,0]},{\"id\":\"pq\",\"kind\":\"impedance\",\"a\":\"p\",\"b\":\"q\",\"z\":[3,4]},{\"id\":\"loop\",\"kind\":\"current_source\",\"from\":\"p\",\"to\":\"q\",\"current\":[2,-1]}",
        );
    let out = run(&write("isolated_island", &body));
    let s = &out.stdout;
    let v = |node: &str| complex_after(s, &format!("{{\"node\":\"{node}\",\"v\":"));
    let lv = v("q") - v("p");
    let iz = C64::new(2.0, -1.0) * C64::new(3.0, 4.0);
    verdict(
        "isolated-verb/island",
        out.exit_code == 0
            && s.contains(
                r#""gauge_islands":[{"gauge":"p","nodes":["p","q"],"link":"isolated","voltages":"relative_to_gauge"}],"#,
            )
            && !s.contains("\"coupled_units\"")
            && s.contains("\"topology.floating_island_gauge_fixed\"")
            && !s.contains("\"topology.no_floating_island\"")
            && v("p") == C64::ZERO
            && (lv - iz).abs() <= 1e-12 * iz.abs(),
        &format!("exit {} {}; V_q - V_p {lv:?}", out.exit_code, out.stderr),
    );
}

/// App. B.2b's 25 kVA unit `t1`, 7,200 V to 120/240 V (`H1`-gnd high;
/// `X1`, gnd and `X3` low), purely reactive at `z_pct`, both halves at the
/// per-half factors `k`.
fn b2b_unit(z_pct: f64, k: (f64, f64)) -> CentreTappedUnit {
    let half = HalfFactors { k_r: k.0, k_x: k.1 };
    CentreTappedUnit {
        s_rated_va: 25_000.0,
        high: ["H1".into(), "gnd".into()],
        v_high_v: 7_200.0,
        high_tap: 1.0,
        low: ["X1".into(), "gnd".into(), "X3".into()],
        v_half_v: 120.0,
        low_tap: 1.0,
        r_pct: 0.0,
        x_pct: z_pct,
        base: TestBase {
            s_va: 25_000.0,
            taps: [1.0, 1.0],
            reference_temperature_c: 85.0,
        },
        halves: Some(HalfWinding::Factors {
            x1x2: half,
            x2x3: half,
        }),
        magnetizing: None,
    }
}

const B2B_FAULTS: &str = r#","faults":[
    {"id":"l1n","branches":[{"id":"f","from":"X1","to":"gnd"}]},
    {"id":"l2n","branches":[{"id":"f","from":"X3","to":"gnd"}]},
    {"id":"l1l2","branches":[{"id":"f","from":"X1","to":"X3"}]}]"#;

/// `unit` as `t1` on an infinite bus at `v_h` volts on `H1`, as fs-acnet
/// takes it.
fn ct_spec(unit: &CentreTappedUnit, v_h: f64) -> NetworkSpec {
    net(
        &["gnd", "H1", "X1", "X3"],
        vec![el_e("utility", "H1", v_h, 0.0), unit.element("t1").unwrap()],
    )
}

/// That network as a request, the unit as a `centre_tapped_unit` (written
/// even when fs-acnet would refuse it), with B.2b's three faults.
fn ct_request(unit: &CentreTappedUnit, v_h: f64) -> String {
    let bus = net(
        &["gnd", "H1", "X1", "X3"],
        vec![el_e("utility", "H1", v_h, 0.0)],
    );
    let elements = [element_json(&bus.elements[0]), centre_tap_json("t1", unit)];
    request_from(&bus, &elements, B2B_FAULTS)
}

/// App. B.2b's duty values through a `centre_tapped_unit`, with FE's
/// factors and corner as inputs: each its closed form, the appendix value,
/// bitwise against fs-acnet's builder, and the leakage set's passivity
/// (1.0/0.90 halves are not passive; the linear solve admits them).
#[test]
fn b2b_through_a_centre_tapped_unit_is_the_library_and_the_appendix() {
    let z_ohm = 0.02 * 240.0 * 240.0 / 25_000.0;
    // name, %Z, factors, prefault, (fault, closed form, App. B.2b), passive
    let cases = [
        (
            "nameplate-1.0-0.90",
            2.0,
            (1.0, 0.9),
            1.0,
            [
                ("l1n", 120.0 / (0.225 * z_ohm), 11_574.0),
                ("l1l2", 240.0 / z_ohm, 5_208.0),
            ],
            false,
        ),
        (
            "corner-1.0-0.90",
            2.0 * 0.9,
            (1.0, 0.9),
            1.05,
            [
                ("l1n", 1.05 * 120.0 / (0.90 * 0.225 * z_ohm), 13_503.0),
                ("l1l2", 1.05 * 240.0 / (0.90 * z_ohm), 6_076.0),
            ],
            false,
        ),
        (
            "corner-point-to-point",
            2.0 * 0.9,
            (1.5, 1.2),
            1.05,
            [
                ("l1n", 1.05 * 120.0 / (0.90 * 0.30 * z_ohm), 10_127.0),
                ("l1l2", 1.05 * 240.0 / (0.90 * z_ohm), 6_076.0),
            ],
            true,
        ),
    ];
    for (name, z_pct, k, pu, faults, passive) in cases {
        let unit = b2b_unit(z_pct, k);
        let (spec, request) = (
            ct_spec(&unit, pu * 7_200.0),
            ct_request(&unit, pu * 7_200.0),
        );
        let out = run(&write(&format!("b2b_{name}"), &request));
        let s = &out.stdout;
        verdict(
            &format!("centre-tap-verb/{name}/exit-ok"),
            out.exit_code == 0,
            &out.stderr,
        );
        let lib = with_cx(|cx| {
            let network = fs_acnet::factor(&spec, cx).unwrap();
            [("X1", "gnd"), ("X3", "gnd"), ("X1", "X3")]
                .map(|(from, to)| network.fault(&[bolted("f", from, to)], cx).unwrap())
        });
        let (i_l2n, m_l2n) = terminal(object_from(s, "l2n", "method"), "X3");
        for (fault, closed, appendix) in faults {
            let (i, m) = terminal(object_from(s, fault, "method"), "X1");
            let library = computed(if fault == "l1n" { &lib[0] } else { &lib[2] }, "X1");
            verdict(
                &format!("centre-tap-verb/{name}/{fault}"),
                (m - closed).abs() <= 1e-12 * closed
                    && (m - appendix).abs() < 0.5
                    && same(i, library),
                &format!(
                    "{m} A, closed form {closed} A, App. B.2b {appendix} A; verb {i:?}, library {library:?}"
                ),
            );
        }
        verdict(
            &format!("centre-tap-verb/{name}/equal-halves-equal-l-n"),
            same(i_l2n, computed(&lib[1], "X3"))
                && (m_l2n - terminal(object_from(s, "l1n", "method"), "X1").1).abs()
                    <= 1e-12 * m_l2n,
            &format!("L2-N {m_l2n} A"),
        );
        let entry = unit_entry(&spec, "t1");
        verdict(
            &format!("centre-tap-verb/{name}/echo-and-passivity"),
            s.contains(&format!("\"coupled_units\":[{entry}],\"banks\":[],"))
                && entry.contains(&format!("\"leakage_passive\":{passive}"))
                && entry.contains("[\"H\",\"X1X2\"]")
                && entry.contains("[\"X1X2\",\"X2X3\"]"),
            &entry,
        );
    }
}

/// A fault of a coupled-unit parity case: its id, its branches, and the
/// nodes whose terminal currents are compared.
type CoupledFault<'a> = (&'a str, Vec<FaultBranch>, &'a [&'a str]);

/// The verb's receipt `out` of `spec` against fs-acnet, bit for bit: every
/// node voltage, each fault's terminal currents, and every coupled unit's
/// `coupled_units` entry.
fn coupled_parity(
    case: &str,
    spec: &NetworkSpec,
    out: &fs_cli::CommandOutput,
    faults: &[CoupledFault<'_>],
) {
    verdict(&format!("{case}/exit-ok"), out.exit_code == 0, &out.stderr);
    let s = &out.stdout;
    let (report, library) = with_cx(|cx| {
        let network = fs_acnet::factor(spec, cx).unwrap();
        (
            fs_acnet::solve(spec, cx).unwrap(),
            faults
                .iter()
                .map(|(_, branches, _)| network.fault(branches, cx).unwrap())
                .collect::<Vec<_>>(),
        )
    });
    let mut differ = Vec::new();
    for n in &report.node_voltages {
        let v = complex_after(s, &format!("{{\"node\":\"{}\",\"v\":", n.node));
        if !same(v, n.voltage) {
            differ.push(format!("V({}) {v:?} vs {:?}", n.node, n.voltage));
        }
    }
    let mut currents = 0;
    for ((id, _, nodes), fault) in faults.iter().zip(&library) {
        for node in *nodes {
            let (verb, lib) = (
                terminal(object_from(s, id, "method"), node).0,
                computed(fault, node),
            );
            currents += 1;
            if !same(verb, lib) {
                differ.push(format!("{id} {node} {verb:?} vs {lib:?}"));
            }
        }
    }
    let units: Vec<&str> = spec
        .elements
        .iter()
        .filter(|e| matches!(e.kind, ElementKind::CoupledUnit(_)))
        .map(|e| e.id.as_str())
        .collect();
    for id in &units {
        if !s.contains(&unit_entry(spec, id)) {
            differ.push(format!("coupled_units entry {id}"));
        }
    }
    verdict(
        &format!("{case}/library-parity-bitwise"),
        differ.is_empty() && !units.is_empty(),
        &format!(
            "{} voltages, {currents} terminal currents, units {units:?}; differ {differ:?}",
            report.node_voltages.len()
        ),
    );
}

/// B.2b's unit with unequal per-half factors, resistance and magnetizing,
/// at high tap 1.025 and low tap 0.975, its base measured at those taps.
fn off_rated_factors_unit() -> CentreTappedUnit {
    CentreTappedUnit {
        r_pct: 0.9,
        halves: Some(HalfWinding::Factors {
            x1x2: HalfFactors {
                k_r: 1.1,
                k_x: 0.95,
            },
            x2x3: HalfFactors {
                k_r: 1.4,
                k_x: 1.25,
            },
        }),
        magnetizing: Some(Magnetizing {
            winding: "H".into(),
            g_pct: 0.3,
            b_pct: 1.2,
        }),
        high_tap: 1.025,
        low_tap: 0.975,
        base: TestBase {
            s_va: 25_000.0,
            taps: [1.025, 0.975],
            reference_temperature_c: 85.0,
        },
        ..b2b_unit(1.7, (1.0, 1.0))
    }
}

/// B.1's bank, resistive and magnetized on its high side, at high tap
/// 1.025 and low tap 0.95, its base measured at those taps.
fn off_rated_bank() -> ThreePhaseBank {
    let mut bank = ThreePhaseBank {
        r_pct: 0.8,
        magnetizing: Some(BankMagnetizing {
            side: Side::High,
            g_pct: 0.2,
            b_pct: 1.5,
            zero_sequence: None,
        }),
        base: TestBase {
            s_va: 2.0e6,
            taps: [1.025, 0.95],
            reference_temperature_c: 85.0,
        },
        ..b1_bank(5.75)
    };
    bank.high.tap = 1.025;
    bank.low.tap = 0.95;
    bank
}

/// Every coupled-unit field the verb reads reaches fs-acnet unchanged:
/// unequal per-half factors with resistance and magnetizing, declared halves
/// on their own test bases and reference temperatures, and a resistive bank
/// magnetized on its high side, which is also the receipt of its three
/// cores sent as `coupled_unit` elements. The factors unit and the bank
/// operate off rated taps, high and low unequal and each base measured at
/// them, so a tap read from the other winding's field is refused as taps
/// unlike the test taps (or moves the voltages if both are misread).
#[test]
fn coupled_fields_reach_fs_acnet_unchanged() {
    let half = |r_pct, x_pct, s_va, reference_temperature_c| HalfPair {
        r_pct,
        x_pct,
        base: TestBase {
            s_va,
            taps: [1.0, 1.0],
            reference_temperature_c,
        },
    };
    let factors = off_rated_factors_unit();
    let declared = CentreTappedUnit {
        r_pct: 0.9,
        halves: Some(HalfWinding::Declared {
            h_x1x2: half(1.0, 1.5, 25_000.0, 85.0),
            h_x2x3: half(0.6, 0.9, 12_500.0, 85.0),
            x1x2_x2x3: half(0.5, 0.7, 25_000.0, 75.0),
        }),
        ..b2b_unit(1.7, (1.0, 1.0))
    };
    let ct_faults: [CoupledFault<'_>; 3] = [
        ("l1n", vec![bolted("f", "X1", "gnd")], &["X1"]),
        ("l2n", vec![bolted("f", "X3", "gnd")], &["X3"]),
        ("l1l2", vec![bolted("f", "X1", "X3")], &["X1", "X3"]),
    ];
    for (name, unit) in [("factors", factors), ("declared", declared)] {
        let out = run(&write(
            &format!("ct_fields_{name}"),
            &ct_request(&unit, 7_200.0),
        ));
        coupled_parity(
            &format!("coupled-fields/{name}"),
            &ct_spec(&unit, 7_200.0),
            &out,
            &ct_faults,
        );
    }
    let bank = off_rated_bank();
    let spec = bank_spec(&bank, 1.0, true);
    let out = run(&write(
        "bank_fields",
        &bank_request(&bank, 1.0, true, B1_BANK_FAULTS),
    ));
    let phases = ["X1", "X2", "X3"];
    coupled_parity(
        "coupled-fields/magnetized-bank",
        &spec,
        &out,
        &[
            (
                "3ph",
                vec![
                    bolted("a", "X1", "gnd"),
                    bolted("b", "X2", "gnd"),
                    bolted("c", "X3", "gnd"),
                ],
                &phases,
            ),
            ("lg", vec![bolted("a", "X1", "gnd")], &phases[..1]),
        ],
    );
    // The cores' request carries each core's magnetizing, so this also sends
    // `coupled_unit`'s `magnetizing` member.
    let cores_request = request_of(&spec, B1_BANK_FAULTS);
    let cores = run(&write("bank_fields_cores", &cores_request));
    let bank_entry = r#""banks":[{"id":"t","cores":["t.a","t.b","t.c"],"notes":[]}]"#;
    verdict(
        "coupled-fields/magnetized-bank/the-bank-is-its-three-cores",
        cores.exit_code == 0
            && cores_request
                .matches(r#""magnetizing":{"winding":"#)
                .count()
                == 3
            && out.stdout.contains(bank_entry)
            && out.stdout == cores.stdout.replacen("\"banks\":[]", bank_entry, 1),
        &format!("exit {} {}", cores.exit_code, cores.stderr),
    );
}

/// A three-limb wye-wye unit with its zero-sequence magnetizing impedance
/// stated (FE B-W1-ACNET-11) is the library's network, its shared branch
/// `t.m` in the elements and not among the cores; the same data on a bank of
/// single-phase units is refused.
#[test]
fn a_three_limb_wye_wye_bank_takes_its_zero_sequence_data() {
    let mut bank = ThreePhaseBank {
        clock: 0,
        core: CoreType::ThreeLimb,
        r_pct: 0.8,
        magnetizing: Some(BankMagnetizing {
            side: Side::High,
            g_pct: 0.2,
            b_pct: 1.5,
            zero_sequence: Some(ZeroSequenceMagnetizing {
                r_pct: 5.0,
                x_pct: 50.0,
            }),
        }),
        ..b1_bank(5.75)
    };
    bank.high.connection = Connection::Wye {
        neutral: "N".into(),
    };
    let request = bank_request(&bank, 1.0, true, B1_BANK_FAULTS);
    let out = run(&write("bank_three_limb_wye_wye", &request));
    let line = vec![bolted("a", "X1", "gnd")];
    coupled_parity(
        "bank-verb/three-limb-wye-wye",
        &bank_spec(&bank, 1.0, true),
        &out,
        &[("lg", line, &["X1"])],
    );
    let entry = format!(
        r#""banks":[{{"id":"t","cores":["t.a","t.b","t.c"],"notes":{}}}]"#,
        jnames(&[fs_acnet::ZERO_SEQUENCE_NOTE])
    );
    verdict(
        "bank-verb/three-limb-wye-wye/cores-and-note",
        out.stdout.contains(&entry) && out.stdout.contains(r#""id":"t.m""#),
        &entry,
    );
    let request = request.replacen("three_limb", "single_phase", 1);
    let out = run(&write("bank_single_phase_zero_sequence", &request));
    verdict(
        "bank-verb/single-phase-takes-no-zero-sequence",
        out.exit_code == 4
            && out.stderr.contains("acnet.bad_coupled_unit")
            && out.stderr.contains("share no flux path"),
        &format!("exit {} {}", out.exit_code, out.stderr),
    );
}

/// The B.1 bank request (grounded, nameplate) with its first `from` made
/// `to`.
fn bank_edit(from: &str, to: &str) -> String {
    b1_bank_request(5.75, 1.0, true, "").replacen(from, to, 1)
}

/// The B.2b request (1.0/0.90 factors, nameplate) with its first `from`
/// made `to`.
fn unit_edit(from: &str, to: &str) -> String {
    ct_request(&b2b_unit(2.0, (1.0, 0.9)), 7_200.0).replacen(from, to, 1)
}

/// The coupled-unit refusals of a request the verb understood (exit 4): a
/// builder's typed refusal, with its fields, and a study on a gauge
/// island.
fn coupled_refusals() -> Vec<StudyRefusal> {
    let (bank, unit) = (bank_edit, unit_edit);
    let bare = ct_request(
        &CentreTappedUnit {
            halves: None,
            ..b2b_unit(2.0, (1.0, 0.9))
        },
        7_200.0,
    );
    vec![
        (
            "centre-tap-without-half-windings",
            bare,
            4,
            [
                "acnet.missing_input",
                r#""element":"t1","input":"half_winding_impedance""#,
            ],
        ),
        (
            "bank-three-limb-wye-wye",
            bank(
                r#""connection":"delta""#,
                r#""connection":"wye","neutral":"N""#,
            )
            .replacen(
                "\"clock\":1,\"core\":\"single_phase\"",
                "\"clock\":0,\"core\":\"three_limb\"",
                1,
            ),
            4,
            [
                "acnet.missing_input",
                r#""element":"t","input":"zero_sequence_magnetizing""#,
            ],
        ),
        (
            "bank-clock-parity",
            bank("\"clock\":1", "\"clock\":2"),
            4,
            ["acnet.bad_coupled_unit", "take an even clock number"],
        ),
        (
            "centre-tap-zero-factor",
            unit("\"k_x\":0.9", "\"k_x\":0.0"),
            4,
            ["acnet.bad_coupled_unit", "halves.x1x2.k_x"],
        ),
        (
            "fault-on-a-gauge-island",
            b1_bank_request(
                5.75,
                1.0,
                false,
                r#","faults":[{"id":"lg","branches":[{"id":"a","from":"X1","to":"gnd"}]}]"#,
            ),
            4,
            ["acnet.island_common_mode", r#"faults[0] \"lg\": "#],
        ),
    ]
}

/// The malformed coupled-unit requests (exit 3).
fn coupled_input_refusals() -> Vec<StudyRefusal> {
    let (bank, unit) = (bank_edit, unit_edit);
    let cores = request_of(&b1_bank_spec(5.75, 1.0, true), "");
    vec![
        (
            "bank-connection-unknown",
            bank(r#""connection":"delta""#, r#""connection":"zigzag""#),
            3,
            [
                "acnet.input",
                r#"elements[4].high.connection \"zigzag\" is not wye or delta"#,
            ],
        ),
        (
            "bank-wye-without-neutral",
            bank(r#","neutral":"n""#, ""),
            3,
            [
                "acnet.input",
                "elements[4].low: missing required field neutral",
            ],
        ),
        (
            "bank-delta-with-neutral",
            bank(
                r#""connection":"delta""#,
                r#""connection":"delta","neutral":"N""#,
            ),
            3,
            [
                "acnet.input",
                r#"elements[4].high: unknown field \"neutral\""#,
            ],
        ),
        (
            "bank-clock-not-an-integer",
            bank("\"clock\":1", "\"clock\":1.5"),
            3,
            [
                "acnet.input",
                "elements[4].clock must be a non-negative integer",
            ],
        ),
        (
            "bank-core-unknown",
            bank("\"single_phase\"", "\"toroid\""),
            3,
            [
                "acnet.input",
                r#"elements[4].core \"toroid\" is not single_phase, three_limb, five_limb or shell"#,
            ],
        ),
        (
            "centre-tap-both-half-forms",
            unit(
                r#""halves":{"factors""#,
                r#""halves":{"declared":{},"factors""#,
            ),
            3,
            [
                "acnet.input",
                "elements[1].halves must hold exactly one of declared and factors",
            ],
        ),
        (
            "centre-tap-two-low-nodes",
            unit(r#""low":["X1","gnd","X3"]"#, r#""low":["X1","X3"]"#),
            3,
            ["acnet.input", "elements[1].low must hold 3 names"],
        ),
        (
            "centre-tap-one-tap",
            unit(r#""taps":[1.0,1.0]"#, r#""taps":[1.0]"#),
            3,
            [
                "acnet.input",
                "elements[1].base.taps must be an array of 2 numbers",
            ],
        ),
        (
            "coupled-unit-unknown-field",
            cores.replacen(
                "\"kind\":\"coupled_unit\",",
                "\"kind\":\"coupled_unit\",\"clock\":1,",
                1,
            ),
            3,
            ["acnet.input", r#"elements[4]: unknown field \"clock\""#],
        ),
        (
            "coupled-unit-pair-of-three",
            cores.replacen(r#""windings":["H","X"]"#, r#""windings":["H","X","Y"]"#, 1),
            3,
            [
                "acnet.input",
                "elements[4].leakage[0].windings must hold 2 names",
            ],
        ),
    ]
}

#[test]
fn coupled_refusals_carry_stable_codes() {
    for (name, body, code, needles) in coupled_refusals()
        .into_iter()
        .chain(coupled_input_refusals())
    {
        let out = run(&write(&format!("coupled_{name}"), &body));
        verdict(
            &format!("coupled-refuse/{name}"),
            out.exit_code == code
                && out.stdout.is_empty()
                && needles.iter().all(|n| out.stderr.contains(n)),
            &format!("exit {} {}", out.exit_code, out.stderr.trim()),
        );
    }
    let help = cli("coupled-help", ["acnet".to_string(), "--help".to_string()]);
    verdict(
        "coupled-help",
        [
            "coupled_unit {s_rated_va",
            "three_phase_bank {s_rated_va",
            "centre_tapped_unit {s_rated_va",
        ]
        .iter()
        .all(|k| help.stdout.contains(k)),
        "documents the coupled-unit kinds",
    );
}

// Fault-model preparation (B-W1-ACNET-13 slice 5).

/// B.1's two faults alone: the prepared path refuses `thevenin`.
const B1_FAULTS: &str = r#","faults":[
    {"id":"3ph","branches":[{"id":"ab","from":"a","to":"b"},{"id":"bc","from":"b","to":"c"},{"id":"ca","from":"c","to":"a"}]},
    {"id":"lg-a","branches":[{"id":"ag","from":"a","to":"gnd"}]}]"#;

/// `nonlinear_block(200, 3, 30)` as fs-acnet's controls.
const PREP_CONTROLS: fs_acnet::NonlinearControls = fs_acnet::NonlinearControls {
    voltage_tol_v: 1e-11,
    power_tol_va: 1e-7,
    fixed_point_max_iterations: 200,
    anderson_depth: 3,
    newton_max_iterations: 30,
};

/// The motor group's `z''` per phase, in ohms: B.1's 1,500 kVA at X''d 0.17.
fn motor_z() -> C64 {
    C64::new(0.0, 0.17 * 480.0 * 480.0 / 1.5e6)
}

/// The motor group's running load per phase (test input): 500 kVA at
/// power factor 0.85, constant power, referred to 480 V line to line.
fn motor_s() -> C64 {
    C64::new(425e3, 500e3 * 0.85_f64.mul_add(-0.85, 1.0).sqrt())
}

fn motor_v_ref() -> f64 {
    480.0 / 3.0_f64.sqrt()
}

/// B.1 at its C57 nameplate, each motor group a running `zip_load` `m{p}`
/// declared in `fault_preparation.motors` under `prefault`, then `tail`.
fn b1_motor_request(prefault: &str, tail: &str) -> String {
    let s = motor_s();
    let motors = PHASES.map(|(p, _)| {
        format!(
            r#"{{"id":"m{p}","kind":"zip_load","a":"{p}","b":"gnd","v_ref_v":{:?},"s_ref_va":[{:?},{:?}],"zip_p":[0,0,1],"zip_q":[0,0,1],"v_min_v":100}}"#,
            motor_v_ref(),
            s.re,
            s.im
        )
    });
    let declared = PHASES.map(|(p, _)| {
        format!(
            r#"{{"element":"m{p}","z_subtransient_ohm":[0,{:?}]}}"#,
            motor_z().im
        )
    });
    let studies = format!(
        r#"{B1_FAULTS}{},"fault_preparation":{{"regime":"first_cycle","prefault":"{prefault}","loads":[],"motors":[{}],"controls":[]}}{tail}"#,
        nonlinear_block(200, 3, 30),
        declared.join(",")
    );
    b1_request(0.0575, 1.0, false, &studies).replacen(
        "\"elements\":[",
        &format!("\"elements\":[{},", motors.join(",")),
        1,
    )
}

/// The same network for fs-acnet directly, its motors first as in the
/// request.
fn b1_motor_spec() -> NetworkSpec {
    let mut spec = b1_spec(0.0575, 1.0, None);
    let mut motors = PHASES
        .map(|(p, _)| Element {
            id: format!("m{p}"),
            kind: ElementKind::ZipLoad {
                a: p.into(),
                b: "gnd".into(),
                v_ref_v: motor_v_ref(),
                s_ref_va: motor_s(),
                zip_p: [0.0, 0.0, 1.0],
                zip_q: [0.0, 0.0, 1.0],
                v_min_v: 100.0,
            },
        })
        .to_vec();
    motors.append(&mut spec.elements);
    spec.elements = motors;
    spec
}

/// The three-phase fault's current into each phase, and phase a's to
/// ground, from a receipt.
fn b1_fault_currents(receipt: &str) -> ([C64; 3], C64) {
    let three = object_from(receipt, "3ph", "method");
    (
        PHASES.map(|(p, _)| terminal(three, p).0),
        terminal(object_from(receipt, "lg-a", "method"), "a").0,
    )
}

/// fs-acnet's own `solved` preparation of [`b1_motor_spec`] (the request's
/// controls), factored: the three-phase and line-to-ground faults, and
/// each motor's E''.
fn b1_motor_library() -> (FaultReport, FaultReport, Vec<C64>) {
    with_cx(|cx| {
        let preparation = fs_acnet::FaultPreparation {
            regime: fs_acnet::FaultRegime::FirstCycle,
            prefault: fs_acnet::Prefault::Solved(PREP_CONTROLS),
            loads: vec![],
            motors: PHASES
                .map(|(p, _)| fs_acnet::MotorFaultModel {
                    element: format!("m{p}"),
                    z_subtransient_ohm: motor_z(),
                })
                .to_vec(),
            controls: vec![],
        };
        let prepared = fs_acnet::prepare_fault(&b1_motor_spec(), &preparation, cx).unwrap();
        let network = prepared.factor(cx).unwrap();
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
        let emfs: Vec<C64> = prepared
            .elements
            .iter()
            .filter_map(|e| match e.representation {
                fs_acnet::FaultRepresentation::Subtransient { emf, .. } => Some(emf),
                _ => None,
            })
            .collect();
        (three, lg, emfs)
    })
}

/// B.1's motor group as running loads prepared through the verb. At no
/// load each motor's E'' is its prefault voltage, so the faults are the
/// `subtransient_source` receipt's, bitwise, and B.1's closed form. From
/// the loaded prefault E'' moves, and each fault and E'' is fs-acnet's,
/// bitwise.
#[test]
fn prepared_motors_through_the_verb_reproduce_b1_and_the_library() {
    let i_fl = 2.0e6 / (3.0_f64.sqrt() * 480.0);
    let i_m = 1.5e6 / (3.0_f64.sqrt() * 480.0 * 0.17);
    let want = i_fl / 0.0575 + i_m;
    let no_load = run(&write(
        "prepare_b1_no_load",
        &b1_motor_request("no_load", ""),
    ));
    verdict(
        "prepare/b1-no-load/exit-ok",
        no_load.exit_code == 0 && no_load.stderr.is_empty(),
        &no_load.stderr,
    );
    let s = &no_load.stdout;
    let declared = run(&write(
        "prepare_b1_declared",
        &b1_request(0.0575, 1.0, true, B1_FAULTS),
    ));
    let (p3, p_lg) = b1_fault_currents(s);
    let (d3, d_lg) = b1_fault_currents(&declared.stdout);
    verdict(
        "prepare/b1-no-load/subtransient-parity",
        p3.iter().zip(&d3).all(|(a, b)| same(*a, *b))
            && same(p_lg, d_lg)
            && p3.iter().all(|i| (i.abs() - want).abs() <= 1e-12 * want),
        &format!("prepared {p3:?}, subtransient_source {d3:?}, closed form {want} A"),
    );
    verdict(
        "prepare/b1-no-load/record",
        s.contains("\"fault_preparation\":{\"regime\":\"first_cycle\",\"prefault\":\"no_load\",")
            && s.contains("\"route\":{\"kind\":\"one_shot_compensation\"}")
            && PHASES.iter().all(|(p, _)| {
                s.contains(&format!(
                    "{{\"element\":\"m{p}\",\"representation\":\"subtransient\",\"v_pre\":"
                ))
            })
            && object_from(s, "3ph", "method")
                .starts_with("{\"id\":\"3ph\",\"method\":\"compensation_incidence\","),
        &s[s.find("\"fault_preparation\"").unwrap_or(0)..]
            .chars()
            .take(600)
            .collect::<String>(),
    );

    let loaded = run(&write("prepare_b1_solved", &b1_motor_request("solved", "")));
    verdict(
        "prepare/b1-solved/exit-ok",
        loaded.exit_code == 0 && loaded.stderr.is_empty(),
        &loaded.stderr,
    );
    let s = &loaded.stdout;
    let (lib3, lib_lg, lib_emfs) = b1_motor_library();
    let (v3, v_lg) = b1_fault_currents(s);
    let verb_emfs: Vec<C64> = PHASES
        .iter()
        .map(|(p, _)| {
            let key = format!("{{\"element\":\"m{p}\",\"representation\":\"subtransient\"");
            complex_after(&s[s.find(&key).expect("motor record")..], "\"emf\":")
        })
        .collect();
    verdict(
        "prepare/b1-solved/library-parity-bitwise",
        PHASES
            .iter()
            .enumerate()
            .all(|(k, (p, _))| same(v3[k], computed(&lib3, p)))
            && same(v_lg, computed(&lib_lg, "a"))
            && verb_emfs.len() == lib_emfs.len()
            && verb_emfs.iter().zip(&lib_emfs).all(|(a, b)| same(*a, *b)),
        &format!("3ph {v3:?}; E'' verb {verb_emfs:?}, library {lib_emfs:?}"),
    );
    verdict(
        "prepare/b1-solved/loaded-prefault-moves-the-motor-contribution",
        v3.iter()
            .zip(&p3)
            .all(|(a, b)| (a.abs() - b.abs()).abs() > 1e-3 * b.abs())
            && s.contains("\"prefault\":\"solved\""),
        &format!(
            "|I| loaded {:?} A, no load {:?} A",
            v3.map(C64::abs),
            p3.map(C64::abs)
        ),
    );
}

/// fs-acnet's R04 case (its tests/nonlinear_fault.rs): B.1's phase a with a
/// 100 + j20 kVA current-limited source `g` at the bus, limited to 400 A,
/// the nonlinear block, then `tail`.
fn r04_request(tail: &str) -> String {
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd","s","a"],
  "elements":[
    {{"id":"v","kind":"ideal_source","pos":"s","neg":"gnd","emf":[{:?},0]}},
    {{"id":"x","kind":"impedance","a":"s","b":"a","z":[0,{:?}]}},
    {{"id":"g","kind":"current_limited_source","pos":"a","neg":"gnd","s_va":[100000,20000],"i_limit_a":400}}
  ]{}{tail}}}"#,
        motor_v_ref(),
        b1_x_t(0.0575),
        nonlinear_block(200, 3, 30)
    )
}

const R04_JUSTIFICATION: &str = "the inverter's current limit acts within the first cycle";

/// The R04 request with a fault at `a` (`z_f` its `z_ohm` field, or empty
/// for bolted) and the preparation with the limit `state`.
fn r04_prepared(z_f: &str, state: &str) -> String {
    r04_request(&format!(
        r#","faults":[{{"id":"near","branches":[{{"id":"f","from":"a","to":"gnd"{z_f}}}]}}],"fault_preparation":{{"regime":"first_cycle","prefault":"solved","loads":[],"motors":[],"controls":[{{"element":"g","state":"{state}","justification":"{R04_JUSTIFICATION}"}}]}}"#
    ))
}

/// The same network for fs-acnet directly.
fn r04_spec() -> NetworkSpec {
    let el = |id: &str, kind| Element {
        id: id.into(),
        kind,
    };
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: ["gnd", "s", "a"].map(String::from).to_vec(),
        elements: vec![
            el(
                "v",
                ElementKind::IdealSource {
                    pos: "s".into(),
                    neg: "gnd".into(),
                    emf: C64::new(motor_v_ref(), 0.0),
                },
            ),
            el(
                "x",
                ElementKind::Impedance {
                    a: "s".into(),
                    b: "a".into(),
                    z: C64::new(0.0, b1_x_t(0.0575)),
                },
            ),
            el(
                "g",
                ElementKind::CurrentLimitedSource {
                    pos: "a".into(),
                    neg: "gnd".into(),
                    s_va: C64::new(100e3, 20e3),
                    i_limit_a: 400.0,
                },
            ),
        ],
    }
}

/// The limited bus voltage in closed form (fs-acnet's
/// tests/nonlinear_fault.rs): with the delivered current `k V / |V|`,
/// `k = 400 conj(S) / |S|`, KCL at the bus gives `r = |V|` from
/// `|r Y - k| = |E / Z_T|`, `Y = 1/Z_T + 1/z_p`, and `V = r (E / Z_T) / (r Y - k)`.
fn r04_bus_voltage(z_p: C64) -> C64 {
    let z_t = C64::new(0.0, b1_x_t(0.0575));
    let s = C64::new(100e3, 20e3);
    let one = C64::new(1.0, 0.0);
    let y = one / z_t + one / z_p;
    let k = s.conj().scale(400.0 / s.abs());
    let b = C64::new(motor_v_ref(), 0.0) / z_t;
    let re = (y * k.conj()).re;
    let y2 = y.norm_sq();
    let r = (re + y2.mul_add(-(k.norm_sq() - b.norm_sq()), re * re).sqrt()) / y2;
    (b / (y.scale(r) - k)).scale(r)
}

/// The bead's R04 case through the verb: the limit is inactive at the
/// prefault point and active under a close fault, so fs-acnet refuses
/// one-shot compensation and the verb solves the fault nonlinearly. The
/// result is the closed form and fs-acnet's, bitwise, and the built binary
/// writes the same bytes.
#[test]
fn a_limit_that_activates_under_the_fault_is_solved_nonlinearly_through_the_verb() {
    let path = write(
        "prepare_r04",
        &r04_prepared(",\"z_ohm\":[0.002,0]", "solved"),
    );
    let out = run(&path);
    verdict(
        "prepare/r04/exit-ok",
        out.exit_code == 0 && out.stderr.is_empty(),
        &out.stderr,
    );
    let s = &out.stdout;
    let fault = object_from(s, "near", "method");
    let v = complex_after(fault, "\"node\":\"a\",\"v\":");
    let want = r04_bus_voltage(C64::new(0.002, 0.0));
    let limit = &fault[fault.find("\"limits\":[").expect("limits")..];
    let unlimited = number_after(limit, "\"unlimited_a\":");
    let active = &limit[limit.find("\"active\":").expect("active")..];
    verdict(
        "prepare/r04/compensation-refused-and-limit-activates",
        s.contains("\"route\":{\"kind\":\"nonlinear_fault_solve\",\"compensation_refused\":{\"code\":\"acnet.outside_compensation_domain\",\"elements\":[\"g\"]}}")
            && s.contains("\"limit_active_at_prefault\":false")
            && fault.starts_with(&format!(
                "{{\"id\":\"near\",\"method\":\"{}\",\"regime\":\"first_cycle\",",
                fs_acnet::NONLINEAR_FAULT_METHOD
            ))
            && limit.starts_with("\"limits\":[{\"element\":\"g\",")
            && active.starts_with("\"active\":true")
            && unlimited > 3.0 * 400.0
            && (v - want).abs() <= 1e-9 * want.abs(),
        &format!("V_a {v:?} vs closed form {want:?}; unlimited {unlimited} A"),
    );
    let (lib_v, lib_i, lib_limit) = with_cx(|cx| {
        let preparation = fs_acnet::FaultPreparation {
            regime: fs_acnet::FaultRegime::FirstCycle,
            prefault: fs_acnet::Prefault::Solved(PREP_CONTROLS),
            loads: vec![],
            motors: vec![],
            controls: vec![fs_acnet::ControlFaultModel {
                element: "g".into(),
                state: fs_acnet::ControlState::Solved,
                justification: R04_JUSTIFICATION.into(),
            }],
        };
        let prepared = fs_acnet::prepare_fault(&r04_spec(), &preparation, cx).unwrap();
        let branch = FaultBranch {
            id: "f".into(),
            from: "a".into(),
            to: "gnd".into(),
            z_ohm: C64::new(0.002, 0.0),
        };
        let r = prepared.solve_fault(&[branch], &PREP_CONTROLS, cx).unwrap();
        let v = r
            .steady_state
            .network
            .node_voltages
            .iter()
            .find(|n| n.node == "a")
            .map_or(C64::new(f64::NAN, f64::NAN), |n| n.voltage);
        let i = match &r.branches[0].currents {
            fs_acnet::ElementCurrents::Computed(c) => c[0],
            fs_acnet::ElementCurrents::Indeterminate(_) => C64::new(f64::NAN, f64::NAN),
        };
        (v, i, r.limits[0].current)
    });
    let branch = &fault[fault.find("{\"id\":\"f\",").expect("branch")..];
    let verb_i = complex_after(branch, "\"currents_into_terminals\":");
    let verb_limit = complex_after(limit, "\"current\":");
    verdict(
        "prepare/r04/library-parity-bitwise",
        same(v, lib_v) && same(verb_i, lib_i) && same(verb_limit, lib_limit),
        &format!(
            "V_a {v:?} vs {lib_v:?}; I_f {verb_i:?} vs {lib_i:?}; I_g {verb_limit:?} vs {lib_limit:?}"
        ),
    );
    binary_parity("prepare/r04/binary-bytewise", &path, &out);
    let steady = run(&write("prepare_r04_steady", &r04_request("")));
    verdict(
        "prepare/r04/steady-state-states-the-source-domain",
        steady.exit_code == 0
            && steady.stdout.contains("\"faults\":[],\"nonlinear\":{")
            && steady.stdout.contains("not an inverter response envelope"),
        &steady.stderr,
    );
}

/// The block's refusals: name, body, exit code and two needles.
fn preparation_refusals() -> [StudyRefusal; 9] {
    let empty = r#","fault_preparation":{"regime":"first_cycle","prefault":"solved","loads":[],"motors":[],"controls":[]}"#;
    let ok = r04_prepared(",\"z_ohm\":[0.002,0]", "solved");
    [
        (
            "without-faults",
            r04_request(empty),
            3,
            ["acnet.input", "fault_preparation needs faults"],
        ),
        (
            "with-thevenin",
            b1_request(0.0575, 1.0, false, &format!("{B1_STUDIES}{empty}")),
            4,
            ["acnet.unsupported", "thevenin with fault_preparation"],
        ),
        (
            "undeclared-limit",
            ok.replace(
                &format!(
                    r#"[{{"element":"g","state":"solved","justification":"{R04_JUSTIFICATION}"}}]"#
                ),
                "[]",
            ),
            4,
            [
                "acnet.missing_input",
                "element \\\"g\\\": its configuration needs fault_representation",
            ],
        ),
        (
            "frozen-limit",
            r04_prepared(",\"z_ohm\":[0.002,0]", "frozen"),
            4,
            [
                "acnet.bad_fault_preparation",
                "fault preparation of \\\"g\\\"",
            ],
        ),
        (
            "unknown-regime",
            ok.replace("\"first_cycle\"", "\"subtransient\""),
            3,
            [
                "acnet.input",
                "fault_preparation.regime \\\"subtransient\\\" is not one of first_cycle, interrupting, time_delayed, steady",
            ],
        ),
        (
            "unknown-field",
            ok.replace("\"loads\":[]", "\"loads\":[],\"decrement\":1"),
            3,
            [
                "acnet.input",
                "fault_preparation: unknown field \\\"decrement\\\"",
            ],
        ),
        (
            "limited-source-without-the-nonlinear-block",
            r04_request("").replace(&nonlinear_block(200, 3, 30), ""),
            3,
            [
                "acnet.input",
                "current_limited_source \\\"g\\\" needs the request's nonlinear block",
            ],
        ),
        (
            "bolted-at-the-limited-source",
            r04_prepared("", "solved"),
            4,
            [
                "acnet.current_limited_source_angle_undefined",
                "faults[0] \\\"near\\\"",
            ],
        ),
        (
            "faults-without-the-block",
            r04_request(
                r#","faults":[{"id":"near","branches":[{"id":"f","from":"a","to":"gnd","z_ohm":[0.002,0]}]}]"#,
            ),
            4,
            [
                "acnet.unsupported",
                "faults with the nonlinear block need the request's fault_preparation block",
            ],
        ),
    ]
}

#[test]
fn preparation_refusals_carry_stable_codes() {
    for (name, body, code, needles) in preparation_refusals() {
        let out = run(&write(&format!("prepare_{name}"), &body));
        verdict(
            &format!("prepare-refuse/{name}"),
            out.exit_code == code
                && out.stdout.is_empty()
                && needles.iter().all(|n| out.stderr.contains(n)),
            &format!("exit {} {}", out.exit_code, out.stderr.trim()),
        );
    }
    let help = cli("prepare-help", ["acnet".to_string(), "--help".to_string()]);
    verdict(
        "prepare-help",
        [
            "current_limited_source {pos, neg, s_va, i_limit_a}",
            "fault_preparation {regime",
        ]
        .iter()
        .all(|k| help.stdout.contains(k)),
        "documents the kind and the block",
    );
}

/// Two lines from one 120 V source: `running` feeds 1,500 W and `idle` a load
/// at zero demand, with an equipment conductor beside its neutral.
fn idle_request(card: &str, idle_m: f64) -> String {
    let [a, b, c] = [
        wire(card, 333.15, Some([0.0, 0.0])),
        wire(card, 333.15, Some([SPACING, 0.0])),
        wire(card, 333.15, Some([2.0 * SPACING, 0.0])),
    ];
    let load = |id: &str, a: &str, b: &str, watts: f64| {
        format!(
            r#"{{"id":"{id}","kind":"zip_load","a":"{a}","b":"{b}","v_ref_v":120,"s_ref_va":[{watts:?},0],"zip_p":[0,0,1],"zip_q":[1,0,0],"v_min_v":50}}"#
        )
    };
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd","s","on_l","on_n","off_l","off_n","off_g"],
  "tolerances":{{"bundle_current_imbalance":1e-8}},
  "elements":[
    {{"id":"vs","kind":"thevenin_source","pos":"s","neg":"gnd","emf":[120,0],"z":[0.01,0.02]}},
    {{"id":"running","kind":"line","from":["s","gnd"],"to":["on_l","on_n"],"length_m":13.7,
      "raceway":"nonmetallic","arrangement":{{"kind":"explicit"}},"conductors":[{a},{b}]}},
    {{"id":"idle","kind":"line","from":["s","gnd","gnd"],"to":["off_l","off_n","off_g"],"length_m":{idle_m:?},
      "raceway":"nonmetallic","arrangement":{{"kind":"explicit"}},"conductors":[{a},{b},{c}]}},
    {},
    {}
  ],
  "nonlinear":{{"voltage_tol_v":1e-7,"power_tol_va":1e-4,"fixed_point_max_iterations":400,"anderson_depth":3,"newton_max_iterations":40}}}}"#,
        load("on", "on_l", "on_n", 1500.0),
        load("off", "off_l", "off_n", 0.0),
    )
}

#[test]
fn a_line_to_a_load_at_zero_demand_carries_no_current() {
    let (pack, card) = card_pack();
    for idle_m in [9.3_f64, 21.3, 30.0] {
        let name = format!("line_idle_{}", idle_m.to_bits());
        let out = run_line(&write(&name, &idle_request(&card, idle_m)), &[&pack]);
        let s = &out.stdout;
        let line = |id: &str| {
            let at = s.find(&format!("{{\"id\":\"{id}\",\"length_m\":"));
            at.map_or("", |at| {
                &s[at..at + s[at..].find("\"no_claim\"").unwrap_or(0)]
            })
        };
        let (idle, running) = (line("idle"), line("running"));
        verdict(
            "line/idle-has-no-current",
            out.exit_code == 0
                && idle.contains("\"bundle_current_imbalance\":null")
                && idle.contains("\"gmd_validity\":{\"state\":\"no_current\",\"tolerance\":1e-8}")
                && running.contains("\"gmd_validity\":{\"state\":\"closes\",\"tolerance\":1e-8}"),
            &format!("{idle_m} m, exit {}: {} {idle}", out.exit_code, out.stderr),
        );
    }
}
