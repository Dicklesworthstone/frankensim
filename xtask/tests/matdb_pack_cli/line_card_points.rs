//! FE bead B-W1-LINE-01: App. B.3 at each card point. The composed copper
//! (MP-01) and two aluminum (MP-02) conductor cards, compiled by the xtask
//! binary, drive the FS-K3 `line` descriptor of the `acnet` verb.
//!
//! App. B.3 is a 12 AWG pair (3.31 mm2) running 30 m one way and carrying
//! 20 A. Its drop is the closed form 2 I l rho(T) / A: 6.25 V for copper at
//! 20 C. At every resistivity knot of each card:
//! - the verb's resolved resistivity is the knot;
//! - the real part of the solved 60 Hz loop drop is the closed form, raised
//!   only by the skin effect, rv^4/192 to leading order;
//! - the bundle closes.
//!
//! Just outside each card's span the verb refuses, one planted case on each
//! side: copper below 10 C and above 100 C, aluminum below 0 C and above
//! 100 C.
//!
//! Source transport and consumer wiring only: not a wire, cable, ampacity or
//! code finding.

use super::aluminum_conductor::{ALUMINUM, ALUMINUM_8176, ANNEALED_8176, STATE_8176};
use super::copper_conductor::{COPPER, RESISTIVITY, Wire, compile_card, curve};
use super::fixture_dir;
use std::path::{Path, PathBuf};

/// App. B.3: 12 AWG, 3.31 mm2, 30 m one way, 20 A.
const AREA_M2: f64 = 3.31e-6;
const LENGTH_M: f64 = 30.0;
const CURRENT_A: f64 = 20.0;
/// 15 mil (0.38 mm) insulation sets the touching pitch of the flat pair.
const INSULATION_M: f64 = 0.38e-3;
const FREQUENCY_HZ: f64 = 60.0;
const MU_0: f64 = 1.256_637_062_12e-6;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"xtask/line_card_points\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

/// The first number after `key` in `text`.
fn number_after(text: &str, key: &str) -> f64 {
    let start = text.find(key).expect("the key is in the report") + key.len();
    let tail = &text[start..];
    let end = tail
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E')))
        .unwrap_or(tail.len());
    tail[..end].parse().expect("number")
}

/// A 20 A current source drives the pair, shorted at its far end, so
/// V(src) = 20 A times the loop impedance.
fn request(card: &str, kelvin: f64) -> String {
    let radius = (AREA_M2 / std::f64::consts::PI).sqrt();
    let conductor = format!(
        r#"{{"radius_m":{radius:?},"material":{{"card":"{card}","state":[
          {{"name":"temperature","value":"{kelvin:?} K","kind":"absolute-temperature"}},
          {{"name":"pressure","value":"100000 Pa","kind":"pressure"}},
          {{"name":"source-pressure-known","value":"0","kind":"dimensional"}}]}}}}"#
    );
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":{FREQUENCY_HZ:?},
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd","src","far_l","far_n"],
  "tolerances":{{"bundle_current_imbalance":1e-9}},
  "elements":[
    {{"id":"drive","kind":"current_source","from":"gnd","to":"src","current":[{CURRENT_A:?},0]}},
    {{"id":"b3","kind":"line","from":["src","gnd"],"to":["far_l","far_n"],"length_m":{LENGTH_M:?},
      "raceway":"nonmetallic","arrangement":{{"kind":"flat","insulation_thickness_m":{INSULATION_M:?}}},
      "conductors":[{conductor},{conductor}]}},
    {{"id":"short","kind":"ideal_connection","a":"far_l","b":"far_n"}}
  ]}}"#
    )
}

fn solve(directory: &Path, pack: &Path, name: &str, body: &str) -> fs_cli::CommandOutput {
    let path: PathBuf = directory.join(format!("{name}.json"));
    std::fs::write(&path, body).unwrap();
    fs_cli::run([
        "acnet".to_string(),
        path.display().to_string(),
        "--materials".to_string(),
        pack.display().to_string(),
        "--json".to_string(),
    ])
}

/// Every knot of the card's resistivity solves to App. B.3's closed form,
/// and one point past each end of its span is refused.
fn card_points(wire: &Wire, slug: &str, state: [&str; 4], below_k: f64, above_k: f64) {
    let directory = fixture_dir();
    let card = compile_card(&directory, wire, slug, state);
    let knots = curve(card.card().claims(), RESISTIVITY);
    let hash = card.card().content_hash().to_hex();
    let pack = directory.join(format!("{}.fsmcdpk", wire.material));
    assert_eq!(
        (knots[0].0, knots[knots.len() - 1].0),
        wire.span_k,
        "the knots cover the card's span"
    );
    for &(kelvin, knot) in &knots {
        let case = format!("{}/{kelvin}K", wire.material);
        let out = solve(&directory, &pack, "b3", &request(&hash, kelvin));
        let s = &out.stdout;
        verdict(&format!("{case}/exit-ok"), out.exit_code == 0, &out.stderr);
        let resolved = number_after(s, "\"resistivity_ohm_m\":");
        verdict(
            &format!("{case}/knot"),
            (resolved - knot).abs() <= 1e-15 * knot,
            &format!("resolved {resolved:e} vs knot {knot:e} ohm m"),
        );
        let closed_form = 2.0 * CURRENT_A * LENGTH_M * knot / AREA_M2;
        let drop = number_after(s, "\"node\":\"src\",\"v\":[");
        let radius = (AREA_M2 / std::f64::consts::PI).sqrt();
        let rv = radius * (2.0 * std::f64::consts::PI * FREQUENCY_HZ * MU_0 / knot).sqrt();
        let rise = rv.powi(4) / 192.0;
        let residual = drop / closed_form - 1.0 - rise;
        verdict(
            &format!("{case}/b3-drop"),
            residual.abs() <= rv.powi(8) / 1000.0 + 1e-12,
            &format!(
                "Re V {drop} V vs 2 I l rho / A {closed_form} V; skin rise {rise:e}, residual {residual:e}"
            ),
        );
        verdict(
            &format!("{case}/closes"),
            s.contains("\"gmd_validity\":{\"state\":\"closes\"")
                && s.contains("\"used_by\":[\"b3[0]\",\"b3[1]\"]"),
            &format!(
                "imbalance {}",
                number_after(s, "\"bundle_current_imbalance\":")
            ),
        );
    }
    for (side, kelvin) in [("below", below_k), ("above", above_k)] {
        let out = solve(&directory, &pack, "b3_outside", &request(&hash, kelvin));
        verdict(
            &format!("{}/{side}-span-{kelvin}K", wire.material),
            out.exit_code == 4
                && out.stdout.is_empty()
                && out.stderr.contains("acnet.line_material_out_of_domain"),
            &format!("exit {} {}", out.exit_code, out.stderr.trim()),
        );
    }
}

#[test]
fn b3_drop_at_each_card_point_and_refusals_past_each_span() {
    card_points(
        &COPPER,
        "copper-annealed-iacs-conductor-hb100-tp3287",
        [
            "copper, standard annealed IACS conductor",
            "solid",
            "annealed",
            "0",
        ],
        282.15,
        374.15,
    );
    card_points(
        &ALUMINUM,
        "aluminum-ec-h19-conductor-hb109-tp3287",
        ["aluminum, EC-H19 electrical conductor", "solid", "H19", "0"],
        272.15,
        374.15,
    );
    card_points(&ALUMINUM_8176, ANNEALED_8176, STATE_8176, 272.15, 374.15);
}
