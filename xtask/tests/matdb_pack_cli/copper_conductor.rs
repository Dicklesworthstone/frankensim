//! MP-01 (FE bead B-W0-MP-01): copper resistivity, specific heat capacity and
//! density over one span, 10..100 C, driving the `system` verb. The revised
//! IACS card admits its source's measured 10..100 C. The composed card carries
//! the same resistivity, NBS Handbook 100's standard density with the
//! handbook's own linear expansion coefficient, and NASA TP-3287's crystal heat
//! capacity, so the `nickel_wire_heater` structure, a `resistor_branch` heating
//! an `enthalpy_body`, runs on copper at a conductor operating temperature. The
//! scene is checked against the adiabatic quadrature of the card's own tables.
//! Source transport and consumer wiring only: not a wire, cable, ampacity or
//! short-circuit model. The scene helpers take a [`Wire`] and also drive the
//! aluminum card in `aluminum_conductor.rs`.

use super::common_material_acquisition::{close, compile, point};
use super::{fixture_dir, workspace_path};
use fs_cli::SystemScene;
use fs_matdb::{ClaimSet, NormalizedMaterialCardPack, PropertyValue, SelectionPolicy};
use std::process::Command;

const IACS: &str = "copper-annealed-iacs-nbs-hb100";
const COMPOSED: &str = "copper-annealed-iacs-conductor-hb100-tp3287";
const CRYSTAL: &str = "copper-solid-nasa-tp3287";
pub(super) const RESISTIVITY: &str = "electrical_resistivity";
pub(super) const DENSITY: &str = "density";
pub(super) const HEAT_CAPACITY: &str = "specific_heat_capacity";

/// NBS Handbook 100: rho20 0.017241 ohm mm2/m and 0.0000681 ohm mm2/m per C
/// (printed p.4, Appendix 2 p.35); 8.89 g/cm3 at 20 C and the coefficient of
/// linear expansion 0.000017 per C (pp.4-5); Dellinger's measured 10..100 C.
const RHO_20_OHM_M: f64 = 1.7241e-8;
const RHO_SLOPE_OHM_M_K: f64 = 6.81e-11;
const DENSITY_20_KG_M3: f64 = 8890.0;
const LINEAR_EXPANSION_PER_K: f64 = 1.7e-5;
pub(super) const T20_K: f64 = 293.15;
const SPAN_K: (f64, f64) = (283.15, 373.15);
/// NASA TP-3287/REV1 Table III.15 crystal rows [K, J/(mol K)] and molar mass.
const TP3287_CP: [(f64, f64); 4] = [
    (200.0, 22.640),
    (298.15, 24.440),
    (300.0, 24.460),
    (400.0, 25.339),
];
const MOLAR_MASS_KG_MOL: f64 = 0.063_546;

// Scene inputs, not material claims: 1 m of 2e-7 m^2 wire on a fixed voltage
// heating a body of the wire's own mass (the card's 20 C density times its
// volume), 120 steps of 0.5 s, as in examples/system/nickel_wire_heater.json.
pub(super) const LENGTH_M: f64 = 1.0;
pub(super) const AREA_M2: f64 = 2.0e-7;
const DURATION_S: f64 = 60.0;
pub(super) const STEP_S: f64 = 0.5;

/// One composed conductor card driving the wire heater scene.
pub(super) struct Wire {
    /// The scene's material key; the card is compiled to `{material}.fsmcdpk`.
    pub(super) material: &'static str,
    /// The card's common temperature span [K].
    pub(super) span_k: (f64, f64),
    /// The body's temperature at the start [K].
    pub(super) start_k: f64,
    /// The scene's fixed step.
    pub(super) step_s: f64,
    /// Steps by which the 1 V run may leave the span before or after the
    /// quadrature does: the fixed step's own error.
    pub(super) step_slack: u64,
    /// The body: the card's 20 C density times the wire's volume.
    pub(super) mass_kg: f64,
    pub(super) volts: f64,
    /// The adiabatic quadrature's end temperature after 60 s, recorded before
    /// the first scene run.
    pub(super) oracle_end_k: f64,
}

/// t = integral of m cp(T) R(T) / V^2 dT from the start over the card's
/// piecewise-linear tables ends at 362.55 K (89.4 C, a conductor operating
/// temperature).
pub(super) const COPPER: Wire = Wire {
    material: "copper",
    span_k: SPAN_K,
    start_k: T20_K,
    step_s: STEP_S,
    step_slack: 0,
    mass_kg: 1.778e-3,
    volts: 0.28,
    oracle_end_k: 362.547_610_252,
};

/// A compiled curve's knots, [K, value].
pub(super) type Table = Vec<(f64, f64)>;

/// The one curve claim for `name`, as compiled.
pub(super) fn curve(claims: &ClaimSet, name: &str) -> Table {
    let found = claims.claims_for(name);
    assert_eq!(found.len(), 1, "{name}: exactly one claim");
    let PropertyValue::Curve { knots, .. } = &found[0].1.value else {
        panic!("{name}: not a curve");
    };
    knots.clone()
}

/// The table's linear interpolant inside its knots.
pub(super) fn linear(knots: &[(f64, f64)], kelvin: f64) -> f64 {
    let segment = knots
        .iter()
        .rposition(|&(knot, _)| knot <= kelvin)
        .expect("inside the table")
        .min(knots.len() - 2);
    let ((t0, y0), (t1, y1)) = (knots[segment], knots[segment + 1]);
    y0 + (y1 - y0) * (kelvin - t0) / (t1 - t0)
}

/// Seconds for the adiabatic body to go from its start to `end` at `volts`:
/// the integral of m cp(T) R(T) / V^2, by Simpson's rule on every piece
/// between knots, exact there because the integrand is a product of two
/// linear functions.
fn seconds_to(wire: &Wire, rho: &[(f64, f64)], cp: &[(f64, f64)], volts: f64, end: f64) -> f64 {
    let mut breaks: Vec<f64> = rho
        .iter()
        .chain(cp)
        .map(|&(knot, _)| knot)
        .filter(|&knot| wire.start_k < knot && knot < end)
        .collect();
    breaks.extend([wire.start_k, end]);
    breaks.sort_by(f64::total_cmp);
    breaks.dedup();
    let rate =
        |t: f64| wire.mass_kg * linear(cp, t) * linear(rho, t) * LENGTH_M / AREA_M2 / volts / volts;
    breaks
        .windows(2)
        .map(|w| (w[1] - w[0]) / 6.0 * (rate(w[0]) + 4.0 * rate(0.5 * (w[0] + w[1])) + rate(w[1])))
        .sum()
}

/// The end temperature after `seconds`, by bisection of [`seconds_to`].
fn quadrature_end(wire: &Wire, rho: &[(f64, f64)], cp: &[(f64, f64)], seconds: f64) -> f64 {
    let (mut lower, mut upper) = (wire.start_k, wire.span_k.1);
    for _ in 0..200 {
        let middle = 0.5 * (lower + upper);
        if seconds_to(wire, rho, cp, wire.volts, middle) < seconds {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    0.5 * (lower + upper)
}

/// Specific enthalpy gained from `start` to `end` on the linear cp table.
fn enthalpy_rise(cp: &[(f64, f64)], start: f64, end: f64) -> f64 {
    let mut breaks: Vec<f64> = cp
        .iter()
        .map(|&(knot, _)| knot)
        .filter(|&knot| start < knot && knot < end)
        .collect();
    breaks.extend([start, end]);
    breaks.sort_by(f64::total_cmp);
    breaks
        .windows(2)
        .map(|w| 0.5 * (w[1] - w[0]) * (linear(cp, w[0]) + linear(cp, w[1])))
        .sum()
}

/// The `nickel_wire_heater` structure on a composed conductor card.
fn scene(wire: &Wire, volts: f64, min_k: f64, max_k: f64) -> String {
    let material = wire.material;
    let (mass_kg, step_s) = (wire.mass_kg, wire.step_s);
    format!(
        r#"{{
  "schema": "frankensim.system.v0",
  "duration_s": {DURATION_S:?},
  "step_s": {step_s:?},
  "materials": {{
    "{material}": {{
      "pack": "{material}.fsmcdpk",
      "phase": "solid",
      "temperature_axis": "temperature",
      "temperature_kind": "absolute-temperature",
      "state": [
        {{"name": "pressure", "value": "100000 Pa", "kind": "pressure"}},
        {{"name": "source-pressure-known", "value": "0", "kind": "dimensional"}}
      ],
      "temperature_min_k": {min_k:?},
      "temperature_max_k": {max_k:?},
      "reference_specific_enthalpy_j_kg": 0.0,
      "heat_capacity_property": "{HEAT_CAPACITY}",
      "density_property": "{DENSITY}",
      "resistivity_property": "{RESISTIVITY}"
    }}
  }},
  "elements": {{
    "wire": {{"kind": "resistor_branch", "material": "{material}", "length_m": {LENGTH_M:?}, "area_m2": {AREA_M2:?}}},
    "body": {{"kind": "enthalpy_body", "material": "{material}", "mass_kg": {mass_kg:?}, "specific_enthalpy_j_kg": 0.0}}
  }},
  "connections": [
    {{"prescribe": "wire.a", "voltage_v": {volts:?}}},
    {{"prescribe": "wire.b", "voltage_v": 0}},
    {{"join": ["body.heat", "wire.heat"]}}
  ]
}}
"#
    )
}

fn scene_context(body: impl FnOnce(&fs_exec::Cx<'_>)) {
    let gate = fs_exec::CancelGate::new_clock_free();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let key = fs_exec::StreamKey {
            seed: 0,
            kernel_id: 0x4d50,
            tile: 0,
            iteration: 0,
        };
        let cx = fs_exec::Cx::new(
            &gate,
            arena,
            key,
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        );
        body(&cx);
    });
}

fn probe(scene: &SystemScene, path: &str) -> f64 {
    scene
        .probe(path)
        .unwrap()
        .unwrap_or_else(|| panic!("{path} is not reported"))
}

/// The number after `"key":` that follows `anchor` in a JSON report.
fn report_number(json: &str, anchor: &str, key: &str) -> f64 {
    let tail = &json[json
        .find(anchor)
        .unwrap_or_else(|| panic!("{anchor} not in report"))..];
    let field = format!("\"{key}\":");
    let start = tail
        .find(&field)
        .unwrap_or_else(|| panic!("{key} not after {anchor}"))
        + field.len();
    let digits: String = tail[start..]
        .chars()
        .take_while(|c| c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E'))
        .collect();
    digits.parse().unwrap()
}

/// The revised IACS card: ten knots on HB100's line, admitted 10..100 C only.
fn check_iacs() -> Vec<(f64, f64)> {
    let (pack, _) = compile(IACS);
    let rho = curve(pack.claims(), RESISTIVITY);
    assert_eq!(rho.len(), 10);
    for &(kelvin, value) in &rho {
        close(value, RHO_20_OHM_M + RHO_SLOPE_OHM_M_K * (kelvin - T20_K));
    }
    let claim = pack.claims().claims_for(RESISTIVITY)[0].1;
    assert_eq!(claim.validity.bound("T"), Some(SPAN_K));
    for (kelvin, admitted) in [
        (SPAN_K.1, true),
        (SPAN_K.1 + 1.0, false),
        (SPAN_K.0 - 1.0, false),
    ] {
        let answer = pack.claims().query_typed(
            &claim.key,
            &point(claim, &[("T", kelvin)]),
            SelectionPolicy::SingleClaimOnly,
        );
        assert_eq!(answer.is_ok(), admitted, "IACS resistivity at {kelvin} K");
    }
    rho
}

/// A composed card compiled by the xtask binary as the named material state
/// `chemistry, phase, process, revision` into `directory/{material}.fsmcdpk`.
pub(super) fn compile_card(
    directory: &std::path::Path,
    wire: &Wire,
    slug: &str,
    state: [&str; 4],
) -> NormalizedMaterialCardPack {
    let pack_path = directory.join(format!("{}.fsmcdpk", wire.material));
    let run = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .arg("matdb-pack")
        .arg("--manifest")
        .arg(workspace_path(&format!(
            "data/matdb/seed-v1/{slug}/manifest.tsv"
        )))
        .arg("--out")
        .arg(&pack_path)
        .arg("--material-state")
        .args(state)
        .env("CARGO_WORKSPACE_DIR", workspace_path(""))
        .output()
        .expect("run xtask matdb-pack");
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    NormalizedMaterialCardPack::from_bytes(&std::fs::read(&pack_path).unwrap()).unwrap()
}

/// Each claim's temperature validity is the card's span (cp is TP-3287's
/// 200..400 K), and each answers on the span and refuses just past its top.
/// Both cards' spans end at 373.15 K.
pub(super) fn check_span(claims: &ClaimSet, span: (f64, f64)) {
    for (name, past, admitted) in [
        (RESISTIVITY, 0.5, span),
        (DENSITY, 0.5, span),
        (HEAT_CAPACITY, 27.5, (200.0, 400.0)),
    ] {
        let claim = claims.claims_for(name)[0].1;
        assert_eq!(
            claim.validity.bound("temperature"),
            Some(admitted),
            "{name} validity"
        );
        let query = |kelvin: f64| {
            claims.query_typed(
                &claim.key,
                &point(claim, &[("temperature", kelvin)]),
                SelectionPolicy::SingleClaimOnly,
            )
        };
        for kelvin in [span.0, T20_K, 333.15, span.1] {
            assert!(query(kelvin).is_ok(), "{name} at {kelvin} K");
        }
        assert!(query(span.1 + past).is_err(), "{name} past its span");
    }
}

/// The composed card, compiled by the xtask binary as a named material state;
/// its tables are HB100's and TP-3287's, and it answers on the common span.
fn composed_card(directory: &std::path::Path, iacs_rho: &[(f64, f64)]) -> (Table, Table) {
    let card = compile_card(
        directory,
        &COPPER,
        COMPOSED,
        [
            "copper, standard annealed IACS conductor",
            "solid",
            "annealed",
            "0",
        ],
    );
    let claims = card.card().claims();
    let rho = curve(claims, RESISTIVITY);
    assert_eq!(rho, iacs_rho, "the composed resistivity is the IACS card's");
    let density = curve(claims, DENSITY);
    assert_eq!(density.len(), rho.len());
    for (&(kelvin, value), &(rho_kelvin, _)) in density.iter().zip(&rho) {
        assert_eq!(kelvin.to_bits(), rho_kelvin.to_bits(), "{kelvin} K");
        close(
            value,
            DENSITY_20_KG_M3 / (1.0 + LINEAR_EXPANSION_PER_K * (kelvin - T20_K)).powi(3),
        );
    }
    // The handbook's own statement: 8.89 at 20 C corresponds to 8.90 at 0 C.
    let at_zero = DENSITY_20_KG_M3 / (1.0 - LINEAR_EXPANSION_PER_K * 20.0).powi(3);
    assert!((8_895.0..8_905.0).contains(&at_zero), "{at_zero}");
    let cp = curve(claims, HEAT_CAPACITY);
    let (crystal, _) = compile(CRYSTAL);
    let crystal_cp = curve(crystal.claims(), "specific-heat-capacity");
    assert_eq!(cp.len(), TP3287_CP.len());
    for (&(kelvin, value), &(row_kelvin, molar)) in cp.iter().zip(&TP3287_CP) {
        assert_eq!(kelvin.to_bits(), row_kelvin.to_bits(), "{kelvin} K");
        close(value, molar / MOLAR_MASS_KG_MOL);
        assert!(
            crystal_cp.contains(&(kelvin, value)),
            "{kelvin} K differs from {CRYSTAL}"
        );
    }
    check_span(claims, SPAN_K);
    (rho, cp)
}

/// Past the card on either side the scene refuses at admission, and a wire
/// driven at 1 V is refused at the step that would leave the span.
fn check_refusals(
    wire: &Wire,
    rho: &[(f64, f64)],
    cp: &[(f64, f64)],
    scene_path: &std::path::Path,
) {
    let material = wire.material;
    for (case, min_k, max_k) in [
        ("below the span", wire.span_k.0 - 10.0, wire.span_k.1),
        ("past the span", wire.start_k, wire.span_k.1 + 10.0),
    ] {
        let Err(error) = SystemScene::from_text(&scene(wire, wire.volts, min_k, max_k), scene_path)
        else {
            panic!("{material} {case}: admitted");
        };
        eprintln!(
            "{material} refusal {case}: exit {}: {}",
            error.exit_code, error.message
        );
        assert!(error.message.contains(DENSITY), "{case}: {}", error.message);
    }
    let crossing_s = seconds_to(wire, rho, cp, 1.0, wire.span_k.1);
    let mut accepted = 0_u32;
    while f64::from(accepted + 1) * wire.step_s < crossing_s {
        accepted += 1;
    }
    scene_context(|cx| {
        let text = scene(wire, 1.0, wire.start_k, wire.span_k.1);
        let mut hot = SystemScene::from_text(&text, scene_path).unwrap();
        let error = loop {
            match hot.advance(f64::MAX, cx) {
                Ok(true) => {}
                Ok(false) => panic!("1 V finished inside the span"),
                Err(error) => break error,
            }
        };
        eprintln!(
            "{material} refusal 1 V: exit {} after {} steps, quadrature leaves the span at {crossing_s} s: {}",
            error.exit_code,
            hot.steps(),
            error.message
        );
        assert_eq!(error.exit_code, fs_cli::exit::REFUSED);
        assert!(
            hot.steps().abs_diff(u64::from(accepted)) <= wire.step_slack,
            "{} steps against the quadrature's {accepted}",
            hot.steps()
        );
        assert!(probe(&hot, "body.temperature_k") < wire.span_k.1);
    });
}

/// The scene in process: 60 s against the quadrature, and the wire's
/// reported resistance, current and stored energy against the card.
fn run_scene(
    wire: &Wire,
    rho: &[(f64, f64)],
    cp: &[(f64, f64)],
    text: &str,
    scene_path: &std::path::Path,
) -> f64 {
    let oracle = wire.oracle_end_k;
    let tolerance = 0.1_f64.max(1e-3 * (oracle - wire.start_k));
    let mut end = f64::NAN;
    scene_context(|cx| {
        let mut scene = SystemScene::from_text(text, scene_path).unwrap();
        scene.run(cx).unwrap();
        #[allow(clippy::cast_precision_loss)]
        let simulated_s = scene.steps() as f64 * wire.step_s;
        assert!(
            (simulated_s - DURATION_S).abs() < 0.5 * wire.step_s,
            "{} steps of {} s",
            scene.steps(),
            wire.step_s
        );
        end = probe(&scene, "body.temperature_k");
        let read = probe(&scene, "wire.temperature_k");
        let resistance = probe(&scene, "wire.resistance_ohm");
        let current = probe(&scene, "wire.current_a");
        let ledger = scene.ledger();
        let (stored, residual) = (ledger.stored_change_j(), ledger.energy_residual_j());
        println!(
            "{{\"suite\":\"xtask/matdb_pack_cli/{}_conductor\",\"case\":\"scene\",\"steps\":{},\"end_k\":{end},\"oracle_k\":{oracle},\"difference_k\":{},\"tolerance_k\":{tolerance},\"wire_read_k\":{read},\"resistance_ohm\":{resistance},\"current_a\":{current},\"stored_j\":{stored},\"residual_j\":{residual}}}",
            wire.material,
            scene.steps(),
            end - oracle
        );
        assert!(
            (end - oracle).abs() <= tolerance,
            "end {end} K against the quadrature's {oracle} K (allowed {tolerance} K)"
        );
        let expected = linear(rho, read) * LENGTH_M / AREA_M2;
        assert!(
            (resistance / expected - 1.0).abs() <= 1e-12,
            "{resistance} ohm against {expected}"
        );
        assert!(
            (current * resistance / wire.volts - 1.0).abs() <= 1e-12,
            "{current} A"
        );
        let gained = wire.mass_kg * enthalpy_rise(cp, wire.start_k, end);
        assert!(
            (stored - gained).abs() <= 1e-7,
            "stored {stored} J against {gained} J"
        );
        assert!(residual.abs() <= 1e-9, "ledger residual {residual:e} J");
    });
    end
}

/// The composed card in `directory` heats the wire scene to the quadrature of
/// its own tables, in process and through the verb's command surface, and is
/// refused outside its span.
pub(super) fn heat_wire(
    wire: &Wire,
    directory: &std::path::Path,
    rho: &[(f64, f64)],
    cp: &[(f64, f64)],
) {
    let material = wire.material;
    let oracle = quadrature_end(wire, rho, cp, DURATION_S);
    println!(
        "{{\"suite\":\"xtask/matdb_pack_cli/{material}_conductor\",\"case\":\"oracle\",\"voltage_v\":{},\"duration_s\":{DURATION_S},\"end_k\":{oracle}}}",
        wire.volts
    );
    assert!(
        (oracle - wire.oracle_end_k).abs() <= 1e-6,
        "quadrature {oracle} K moved"
    );
    let scene_path = directory.join(format!("{material}_wire_heater.json"));
    let text = scene(wire, wire.volts, wire.start_k, wire.span_k.1);
    std::fs::write(&scene_path, &text).unwrap();
    let end = run_scene(wire, rho, cp, &text, &scene_path);

    // The verb's own command surface runs the same scene file and binds the card.
    let path = scene_path.to_str().unwrap();
    let output = fs_cli::run(["--json", "system", path].map(String::from));
    assert_eq!(output.exit_code, fs_cli::exit::SUCCESS, "{}", output.stderr);
    let reported = report_number(&output.stdout, "{\"name\":\"body\"", "temperature_k");
    assert!(
        (reported - end).abs() <= 1e-9,
        "the verb reported {reported} K"
    );
    for member in [
        format!("\"wire\":[\"{material}\"]"),
        format!("\"body\":[\"{material}\"]"),
        "\"property\":\"electrical_resistivity\"".to_string(),
    ] {
        assert!(
            output.stdout.contains(&member),
            "{member} not in {}",
            output.stdout
        );
    }
    check_refusals(wire, rho, cp, &scene_path);
}

#[test]
fn g1_g3_copper_card_heats_a_system_wire_to_its_own_quadrature() {
    let directory = fixture_dir();
    let (rho, cp) = composed_card(&directory, &check_iacs());
    close(DENSITY_20_KG_M3 * LENGTH_M * AREA_M2, COPPER.mass_kg);
    heat_wire(&COPPER, &directory, &rho, &cp);
}
