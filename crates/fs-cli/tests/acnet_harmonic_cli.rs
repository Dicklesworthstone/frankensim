//! The `harmonics` block of `frankensim acnet` (FE B-W1-HARM-01): FE App.
//! B.8's shared neutral through the verb, the bound that replaces a phasor when
//! no angle reference is stated, a line whose heat at the 3rd harmonic is that
//! of its own resistance at 180 Hz, the fundamental's receipt left as it was,
//! and each refusal with its code. fs-acnet's own suite (`tests/harmonic.rs`)
//! holds the network cases.

use std::path::PathBuf;

use fs_blake3::hash_bytes;
use fs_evidence::ValidityDomain;
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialStateId, NormalizedMaterialCardPack, NormalizedPack,
    ObservationDataset, PropertyClaim, PropertyKey, PropertyValue, Provenance, UncertaintyModel,
};
use fs_material::conductor::{ELECTRICAL_RESISTIVITY_DIMS, ELECTRICAL_RESISTIVITY_PROPERTY};
use fs_qty::Temperature;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-harmonic\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn run(name: &str, body: &str, pack: Option<&PathBuf>) -> fs_cli::CommandOutput {
    let path =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("acnet_harmonic_{name}.json"));
    std::fs::write(&path, body).unwrap();
    let mut args = vec!["acnet".to_string(), path.display().to_string()];
    if let Some(pack) = pack {
        args.extend(["--materials".to_string(), pack.display().to_string()]);
    }
    args.push("--json".to_string());
    fs_cli::run(args)
}

/// Three 10 A loads on 120 V phases that share a neutral, and `tail`.
fn shared_neutral(tail: &str) -> String {
    let (re, im) = (-60.0, 120.0 * 3f64.sqrt() / 2.0);
    let phase = |p: &str, emf: [f64; 2]| {
        format!(
            r#"{{"id":"v{p}","kind":"ideal_source","pos":"s{p}","neg":"gnd","emf":{emf:?}}},
    {{"id":"line-{p}","kind":"impedance","a":"s{p}","b":"{p}","z":[0.05,0.02]}},
    {{"id":"load-{p}","kind":"impedance","a":"{p}","b":"n","z":[11.95,-0.02]}}"#
        )
    };
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd","n","sa","sb","sc","a","b","c"],
  "elements":[{},{},{},
    {{"id":"neutral","kind":"impedance","a":"n","b":"gnd","z":[0.05,0.02]}}
  ]{tail}}}"#,
        phase("a", [120.0, 0.0]),
        phase("b", [re, -im]),
        phase("c", [re, im]),
    )
}

const DOMAIN: &str =
    r#""domain":{"thd_v_max":1,"individual_v_max":1,"band_orders":0.5,"band_samples":9}"#;

/// The block with the same `fields` and spectrum for every phase's load.
fn block(fields: &str, spectrum: &str, domain: &str) -> String {
    let loads = ["a", "b", "c"]
        .map(|p| format!(r#"{{"element":"load-{p}",{fields},"spectrum":[{spectrum}]}}"#));
    format!(r#","harmonics":{{"loads":[{}],{domain}}}"#, loads.join(","))
}

const PER_FUNDAMENTAL: &str =
    r#""angle_reference":"fundamental_voltage","magnitude_normalization":"per_fundamental""#;
const THIRD: &str = r#"{"order":3,"magnitude":0.7,"angle_deg":0}"#;

/// The part of `text` from `key` on.
fn from<'a>(text: &'a str, key: &str) -> &'a str {
    &text[text.find(key).unwrap_or_else(|| panic!("{key} in {text}"))..]
}

/// The number after the first `key` in `text`.
fn number_after(text: &str, key: &str) -> f64 {
    let tail = &from(text, key)[key.len()..];
    let end = tail.find([',', '}', ']']).expect("a number ends");
    tail[..end].parse().expect("a number")
}

#[test]
fn a_shared_neutral_carries_the_triplen_currents() {
    let body = shared_neutral(&block(PER_FUNDAMENTAL, THIRD, DOMAIN));
    let out = run("b8", &body, None);
    verdict("b8/exit", out.exit_code == 0, &out.stderr);
    let harmonics = from(&out.stdout, "\"harmonics\":{\"tier\":\"H0\"");
    let totals = from(harmonics, "\"totals\":[");
    let neutral = from(totals, "{\"id\":\"neutral\"");
    let rms = number_after(neutral, "\"rms_a\":");
    verdict("b8/neutral", (rms - 21.0).abs() < 1e-9, &format!("{rms} A"));
    let phase = number_after(from(totals, "{\"id\":\"line-a\""), "\"rms_a\":");
    verdict(
        "b8/phase",
        (phase - 149f64.sqrt()).abs() < 1e-9,
        &format!("{phase} A"),
    );
    verdict(
        "b8/phasors",
        !harmonics.contains("{\"bound\":") && neutral.contains("\"bound\":false"),
        "every angle is stated",
    );
    // The rest of the receipt is that of the request without the block.
    let plain = run("plain", &shared_neutral(""), None);
    let at = out.stdout.find("\"harmonics\":").expect("the block");
    verdict(
        "b8/rest-unchanged",
        plain.stdout.starts_with(&out.stdout[..at]) && out.stdout.ends_with(&plain.stdout[at..]),
        &plain.stdout,
    );
    // Without a reference the angles are unknown, and the 5th may add up too.
    let fields = r#""magnitude_normalization":"absolute_amperes""#;
    let fifth = r#"{"order":5,"magnitude":7,"angle_deg":0}"#;
    let out = run(
        "bound",
        &shared_neutral(&block(fields, fifth, DOMAIN)),
        None,
    );
    let orders = from(&out.stdout, "\"harmonics\":");
    let bound = number_after(from(orders, "{\"id\":\"neutral\""), "{\"bound\":");
    verdict(
        "bound/neutral",
        out.exit_code == 0 && (bound - 21.0).abs() < 1e-9,
        &format!("{bound} A; {}", out.stderr),
    );
}

#[test]
fn a_harmonic_study_that_cannot_be_applied_is_refused() {
    let voltage = r#""angle_reference":"fundamental_voltage""#;
    let normalization = r#""magnitude_normalization":"absolute_amperes""#;
    let spelled = |name: &str| format!(r#""angle_reference":"{name}",{normalization}"#);
    let whole = |fields: &str| block(fields, THIRD, DOMAIN);
    let tight =
        r#""domain":{"thd_v_max":1,"individual_v_max":1e-6,"band_orders":0.5,"band_samples":9}"#;
    let zip = r#","harmonics":{"loads":[{"element":"load-a","magnitude_normalization":"absolute_amperes","spectrum":[]}],"domain":{"thd_v_max":1,"individual_v_max":1,"band_orders":0.5,"band_samples":9}}"#;
    for (case, tail, exit, code) in [
        (
            "old-voltage-name",
            whole(&spelled("voltage_fundamental")),
            3,
            "acnet.input",
        ),
        (
            "old-current-name",
            whole(&spelled("current_fundamental")),
            3,
            "acnet.input",
        ),
        (
            "hyphens",
            whole(&spelled("fundamental-voltage")),
            3,
            "acnet.input",
        ),
        (
            "rating-missing",
            whole(&format!(
                r#"{voltage},"magnitude_normalization":"per_rated""#
            )),
            3,
            "acnet.input",
        ),
        (
            "rating-unused",
            whole(&format!(
                r#"{voltage},{normalization},"rated_current_a":15"#
            )),
            3,
            "acnet.input",
        ),
        (
            "direct-current",
            block(PER_FUNDAMENTAL, r#"{"order":0,"magnitude":0.1}"#, DOMAIN),
            4,
            "acnet.bad_harmonic_study",
        ),
        (
            "nothing-stated",
            zip.to_string(),
            4,
            "acnet.bad_harmonic_study",
        ),
        (
            "distorted",
            block(PER_FUNDAMENTAL, THIRD, tight),
            4,
            "acnet.harmonic_injection_domain",
        ),
        (
            "beside-faults",
            format!(
                "{},\"thevenin\":[{{\"id\":\"t\",\"terminals\":[\"a\"]}}]",
                block(PER_FUNDAMENTAL, THIRD, DOMAIN)
            ),
            4,
            "acnet.unsupported",
        ),
    ] {
        let out = run(case, &shared_neutral(&tail), None);
        verdict(
            &format!("refuse/{case}"),
            out.exit_code == exit
                && out.stdout.is_empty()
                && out.stderr.contains(&format!("\"code\":\"{code}\"")),
            &format!("exit {}: {}", out.exit_code, out.stderr),
        );
        if case == "distorted" {
            verdict(
                "refuse/distorted/fields",
                out.stderr.contains(
                    "\"harmonic_injection_domain\":{\"element\":\"load-a\",\"cause\":\"individual_voltage\",\"order\":3",
                ),
                &out.stderr,
            );
        }
    }
}

const LINEAR: &str =
    "authored linear-resistivity fixture for the acnet harmonic block, not measured metal";
const LICENSE: &str = "CC0: authored synthetic test data";

/// A synthetic card, 1.7e-8 to 2.4e-8 ohm m over 290 to 400 K, as a pack.
fn card_pack() -> (PathBuf, String) {
    let provenance = || Provenance {
        source: LINEAR.into(),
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
                knots: vec![(290.0, 1.7e-8), (400.0, 2.4e-8)],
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
            artifact: hash_bytes(LINEAR.as_bytes()),
            caveats: "not measured; test data only".into(),
            provenance: provenance(),
        })
        .unwrap();
    let pack = NormalizedPack::new(
        "synthetic-acnet-harmonic-fixture",
        "test-fixture-v1",
        hash_bytes(b"synthetic analytic data"),
        LICENSE,
        claims,
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    let state = MaterialStateId {
        chemistry: "synthetic conductor".into(),
        phase: "solid".into(),
        process: "authored linear resistivity".into(),
        revision: 0,
    };
    let card = NormalizedMaterialCardPack::new(state, pack).unwrap();
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("acnet_harmonic_card.fsmcdpk");
    std::fs::write(&path, card.to_bytes()).unwrap();
    (path, card.card().content_hash().to_hex())
}

/// A 120 V source on a 30 m line of two 5 mm conductors, 20 mm apart, whose
/// skin effect shows at 180 Hz. `line` holds more fields of the line.
fn line_request(card: &str, hz: f64, line: &str, tail: &str) -> String {
    let wire = |x: f64| {
        format!(
            r#"{{"position_m":[{x:?},0.0],"radius_m":0.005,"material":{{"card":"{card}","state":[{{"name":"T","value":"333.15 K","kind":"legacy"}},{{"name":"pressure","value":"101325 Pa","kind":"legacy"}}]}}}}"#
        )
    };
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":{hz:?},
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd","s","a","n"],"tolerances":{{"bundle_current_imbalance":1e-6}},
  "elements":[
    {{"id":"v","kind":"ideal_source","pos":"s","neg":"gnd","emf":[120,0]}},
    {{"id":"cable","kind":"line","from":["s","gnd"],"to":["a","n"],"length_m":30.0,"raceway":"none",{line}
      "arrangement":{{"kind":"explicit"}},"conductors":[{},{}]}},
    {{"id":"load","kind":"impedance","a":"a","b":"n","z":[1.2,0]}}
  ]{tail}}}"#,
        wire(0.0),
        wire(0.02),
    )
}

#[test]
fn a_line_heats_by_its_own_resistance_at_the_harmonic() {
    let (pack, card) = card_pack();
    let resistance = |hz: f64| {
        let out = run(
            &format!("line-{hz}"),
            &line_request(&card, hz, "", ""),
            Some(&pack),
        );
        verdict("line/plain", out.exit_code == 0, &out.stderr);
        number_after(from(&out.stdout, "\"lines\":["), "\"z_ohm\":[[")
    };
    let (r1, r3) = (resistance(60.0), resistance(180.0));
    verdict(
        "line/skin-effect-shows",
        r3 > 1.01 * r1,
        &format!("{r1} ohm at 60 Hz, {r3} ohm at 180 Hz"),
    );
    let tail = format!(
        r#","harmonics":{{"loads":[{{"element":"load","angle_reference":"fundamental_current","magnitude_normalization":"absolute_amperes","spectrum":[{{"order":3,"magnitude":60,"angle_deg":0}}]}}],{DOMAIN}}}"#
    );
    let out = run("line", &line_request(&card, 60.0, "", &tail), Some(&pack));
    verdict("line/exit", out.exit_code == 0, &out.stderr);
    let cable = from(from(&out.stdout, "\"totals\":["), "{\"id\":\"cable\"");
    let first = number_after(cable, "\"fundamental_a\":");
    let watts = number_after(cable, "\"heating_w\":[");
    let hand = r1 * first * first + r3 * 3600.0;
    verdict(
        "line/heating",
        (watts - hand).abs() < 1e-9 * hand,
        &format!("{watts} W against {hand} W"),
    );
}

#[test]
fn a_line_with_the_proximity_effect_says_so_and_loses_more() {
    let (pack, card) = card_pack();
    let ask = |name: &str, field: &str| {
        run(
            &format!("proximity-{name}"),
            &line_request(&card, 180.0, field, ""),
            Some(&pack),
        )
    };
    let (plain, stated) = (
        ask("none", ""),
        ask("stated", r#""proximity":"not_modelled","#),
    );
    verdict(
        "proximity/default",
        plain.exit_code == 0 && plain.stdout == stated.stdout,
        &plain.stderr,
    );
    let near = ask("multipole", r#""proximity":"multipole","#);
    verdict("proximity/exit", near.exit_code == 0, &near.stderr);
    let line = |text: &str| from(text, "\"lines\":[").to_string();
    let (skin, both) = (line(&plain.stdout), line(&near.stdout));
    verdict(
        "proximity/labels",
        skin.contains(r#""proximity":"not_modelled","ac_resistance":"skin_only""#)
            && !skin.contains("proximity_loss_w")
            && both.contains(r#""proximity":"multipole","ac_resistance":"skin_and_proximity""#),
        &both,
    );
    // The loop's resistance rises by the two conductors' loss over |I|^2.
    let loop_ohm = |text: &str| {
        let z: Vec<f64> = from(text, "\"z_ohm\":[[")
            .split([',', '[', ']'])
            .filter_map(|n| n.parse().ok())
            .take(8)
            .collect();
        z[0] + z[6] - z[2] - z[4]
    };
    let loss = 2.0 * number_after(&both, "\"proximity_loss_w\":");
    let amperes = {
        let key = "\"id\":\"cable\",\"currents_into_terminals\":[[";
        let current = from(&near.stdout, key);
        number_after(current, key).hypot(number_after(&current[key.len()..], ","))
    };
    let (rise, heat) = (
        loop_ohm(&both) - loop_ohm(&skin),
        loss / (amperes * amperes),
    );
    verdict(
        "proximity/loss",
        rise > 0.01 * loop_ohm(&skin) && (rise / heat - 1.0).abs() < 1e-6,
        &format!("resistance rises by {rise} ohm, the conductors lose {heat} ohm"),
    );
    // Its harmonic heat is that of its loop resistance at each frequency, the
    // same as without the effect but for the resistances.
    let tail = format!(
        r#","harmonics":{{"loads":[{{"element":"load","angle_reference":"fundamental_current","magnitude_normalization":"absolute_amperes","spectrum":[{{"order":3,"magnitude":60,"angle_deg":0}}]}}],{DOMAIN}}}"#
    );
    let field = r#""proximity":"multipole","#;
    let request = line_request(&card, 60.0, field, &tail);
    let out = run("proximity-heat", &request, Some(&pack));
    verdict("proximity/heat/exit", out.exit_code == 0, &out.stderr);
    let cable = from(from(&out.stdout, "\"totals\":["), "{\"id\":\"cable\"");
    let first = number_after(cable, "\"fundamental_a\":");
    let watts = 2.0 * number_after(cable, "\"heating_w\":[");
    let hand = loop_ohm(&line(&out.stdout)) * first * first + loop_ohm(&both) * 3600.0;
    verdict(
        "proximity/heat",
        (watts - hand).abs() < 1e-9 * hand,
        &format!("{watts} W against {hand} W"),
    );
    let odd = ask("odd", r#""proximity":"arnold","#);
    verdict(
        "proximity/unknown_model",
        odd.exit_code == 3 && odd.stderr.contains("is not not_modelled or multipole"),
        &odd.stderr,
    );
}
