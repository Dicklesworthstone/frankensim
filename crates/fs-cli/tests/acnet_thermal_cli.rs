//! The `thermal` block of `frankensim acnet` (FE bead B-W1-THERM-01B): the
//! verb passes the whole block to fs-acnet-thermal and every field of its
//! answer back; the rest of the receipt, faults included, is of the network at
//! the settled temperatures; and each refusal has its code and no receipt.
//! The crate's own suite (`tests/fixed_point.rs`) holds the hand balances.

use std::fmt::Write as _;
use std::path::PathBuf;

use fs_acnet::{Element, ElementKind, NetworkSpec, PhasorConvention};
use fs_acnet_thermal::{
    ConductorRun, ElectrothermalControls, ElectrothermalReport, Installation, solve_electrothermal,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_conduction::ConductivityTable;
use fs_convection::cable::{
    AirGapLaw, AirPoint, AirTable, CableControls, CableLayer, CableProblem, CableSurroundings,
    CableUncertainty, ConductorHeat, Exposure, Raceway, Rooftop, RooftopWind, RoundCable,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-thermal\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

/// Dry air at 101325 Pa from the equations of the US Standard Atmosphere 1976:
/// temperature, k, nu and alpha.
const AIR: [[f64; 4]; 5] = [
    [250.0, 0.02227, 1.133e-5, 1.57e-5],
    [300.0, 0.02625, 1.569e-5, 2.221e-5],
    [350.0, 0.03004, 2.056e-5, 2.965e-5],
    [400.0, 0.03366, 2.59e-5, 3.796e-5],
    [450.0, 0.03711, 3.166e-5, 4.709e-5],
];

fn air() -> String {
    AIR.map(|[t, k, nu, alpha]| {
        format!(
            r#"{{"temperature_k":{t},"conductivity_w_m_k":{k},"kinematic_viscosity_m2_s":{nu:e},"thermal_diffusivity_m2_s":{alpha:e}}}"#
        )
    })
    .join(",")
}

const UNCERTAINTY: &str = r#""uncertainty":{"air_properties_rel":0.02,"emissivity_abs":0.05,"conductivity_rel":0.1,"resistance_rel":0.02,"dimension_rel":0.01,"interior_rel":0.2,"absorptivity_abs":0.1,"irradiance_rel":0.05,"wind_rel":0.1}"#;

fn cable(id: &str, element: &str, length: f64) -> String {
    format!(
        r#"{{"id":"{id}","element":"{element}","conductor":0,"length_m":{length},"conductor_diameter_m":0.002053,
"conductor_conductivity_w_m_k":391,"layers":[{{"name":"insulation","thickness_m":0.00038,"conductivity_w_m_k":[[250,0.16],[450,0.18]]}},{{"name":"jacket","thickness_m":0.0001,"conductivity_w_m_k":0.25}}],
"resistance_ohm_per_m":[[250,0.0043],[540,0.0102]],"added_w_per_m":0}}"#
    )
}

/// Two circuits in one raceway on a roof, then the first alone indoors.
fn installations() -> String {
    let gap = |a: f64| {
        format!(r#"{{"a_k_m_per_w":{a},"b_per_m":60,"c_per_m_k":0.5,"reference_k":293.15}}"#)
    };
    format!(
        r#"[{{"id":"roof","air_k":308.15,"gravity_m_s2":9.80665,"emissivity":0.85,
"exposure":{{"kind":"rooftop","sky_k":285,"roof_k":330,"sky_view":0.5,"irradiance_w_m2":900,"absorptivity":0.6,
"wind":{{"speed_m_s":3,"height_m":10,"surface_height_m":0.1,"height_factor":0.4,"least_m_s":0.3}}}},
"raceway":{{"inner_diameter_m":0.0158,"wall":[{{"name":"wall","thickness_m":0.0011,"conductivity_w_m_k":50}}],"cable_to_air":{},"air_to_wall":{},"shared_diameter_m":0.008}},
{UNCERTAINTY},"cables":[{},{}]}},
{{"id":"indoors","air_k":298.15,"gravity_m_s2":9.80665,"emissivity":0.9,"exposure":{{"kind":"enclosed","surroundings_k":298.15}},
{UNCERTAINTY},"cables":[{}]}}]"#,
        gap(0.6),
        gap(0.3),
        cable("first", "run-0", 12.0),
        cable("second", "run-1", 12.0),
        cable("first-indoors", "run-0", 18.0),
    )
}

fn thermal(limits: &str, installations: &str) -> String {
    format!(
        r#""thermal":{{"enabled":true,{limits},"cable":{{"temperature_tolerance_k":1e-7,"max_solves":2000,"temperature_range_k":[250,500]}},"air_properties":[{}],"installations":{installations}}}"#,
        air()
    )
}

const LIMITS: &str = r#""temperature_tolerance_k":1e-5,"max_iterations":100,"damping":1"#;

/// Two circuits of one source. `resistance` is `run-0`'s own.
fn run(name: &str, resistance: f64, blocks: &str) -> fs_cli::CommandOutput {
    let body = format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
"convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
"reference":"gnd","nodes":["gnd","bus","end-0","end-1"],
"elements":[{{"id":"source","kind":"ideal_source","pos":"bus","neg":"gnd","emf":[120,0]}},
{{"id":"run-0","kind":"impedance","a":"bus","b":"end-0","z":[{resistance},0.004]}},
{{"id":"run-1","kind":"impedance","a":"bus","b":"end-1","z":[0,0.002]}},
{{"id":"load-0","kind":"impedance","a":"end-0","b":"gnd","z":[6,0]}},
{{"id":"load-1","kind":"impedance","a":"end-1","b":"gnd","z":[8,1]}}],
{blocks}}}"#
    );
    let path =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("acnet_thermal_{name}.json"));
    std::fs::write(&path, body).unwrap();
    fs_cli::run([
        "acnet".to_string(),
        path.display().to_string(),
        "--json".to_string(),
    ])
}

/// The same problem handed to the crate without the verb.
#[allow(clippy::too_many_lines)] // One problem, stated whole.
fn direct() -> ElectrothermalReport {
    let element = |id: &str, a: &str, b: &str, z: C64| Element {
        id: id.to_string(),
        kind: ElementKind::Impedance {
            a: a.to_string(),
            b: b.to_string(),
            z,
        },
    };
    let spec = NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".to_string(),
        nodes: ["gnd", "bus", "end-0", "end-1"]
            .map(str::to_string)
            .to_vec(),
        elements: vec![
            Element {
                id: "source".to_string(),
                kind: ElementKind::IdealSource {
                    pos: "bus".to_string(),
                    neg: "gnd".to_string(),
                    emf: C64::new(120.0, 0.0),
                },
            },
            element("run-0", "bus", "end-0", C64::new(0.0, 0.004)),
            element("run-1", "bus", "end-1", C64::new(0.0, 0.002)),
            element("load-0", "end-0", "gnd", C64::new(6.0, 0.0)),
            element("load-1", "end-1", "gnd", C64::new(8.0, 1.0)),
        ],
    };
    let layer = |name: &str, thickness_m: f64, conductivity| CableLayer {
        name: name.to_string(),
        thickness_m,
        conductivity,
    };
    let constant = |k: f64| ConductivityTable::declared(k).unwrap();
    let cable = |id: &str| RoundCable {
        id: id.to_string(),
        conductor_diameter_m: 0.002_053,
        conductor_conductivity: constant(391.0),
        layers: vec![
            layer(
                "insulation",
                0.000_38,
                ConductivityTable::declared_curve(vec![(250.0, 0.16), (450.0, 0.18)]).unwrap(),
            ),
            layer("jacket", 0.000_1, constant(0.25)),
        ],
        heat: ConductorHeat {
            current_a: 0.0,
            resistance: vec![(250.0, 0.0043), (540.0, 0.0102)],
            added_w_per_m: 0.0,
        },
    };
    let gap = |a_k_m_per_w| AirGapLaw {
        a_k_m_per_w,
        b_per_m: 60.0,
        c_per_m_k: 0.5,
        reference_k: 293.15,
    };
    let around = |air_k, exposure| CableSurroundings {
        properties: AirTable::new(
            AIR.map(|[t, k, nu, alpha]| AirPoint {
                temperature_k: t,
                conductivity_w_m_k: k,
                kinematic_viscosity_m2_s: nu,
                thermal_diffusivity_m2_s: alpha,
            })
            .to_vec(),
        )
        .unwrap(),
        air_k,
        gravity_m_s2: 9.806_65,
        exposure,
    };
    let uncertainty = CableUncertainty {
        air_properties_rel: Some(0.02),
        emissivity_abs: Some(0.05),
        conductivity_rel: Some(0.1),
        resistance_rel: Some(0.02),
        dimension_rel: Some(0.01),
        interior_rel: Some(0.2),
        absorptivity_abs: Some(0.1),
        irradiance_rel: Some(0.05),
        wind_rel: Some(0.1),
    };
    let part = |element: &str, length_m| ConductorRun {
        element: element.to_string(),
        conductor: 0,
        length_m,
    };
    let installations = [
        Installation {
            id: "roof".to_string(),
            cables: CableProblem {
                cables: vec![cable("first"), cable("second")],
                raceway: Some(Raceway {
                    inner_diameter_m: 0.0158,
                    wall: vec![layer("wall", 0.0011, constant(50.0))],
                    cable_to_air: gap(0.6),
                    air_to_wall: gap(0.3),
                    shared_diameter_m: 0.008,
                }),
                emissivity: 0.85,
                surroundings: around(
                    308.15,
                    Exposure::Rooftop(Rooftop {
                        sky_k: 285.0,
                        roof_k: 330.0,
                        sky_view: 0.5,
                        irradiance_w_m2: 900.0,
                        absorptivity: 0.6,
                        wind: Some(RooftopWind {
                            speed_m_s: 3.0,
                            height_m: 10.0,
                            surface_height_m: 0.1,
                            height_factor: 0.4,
                            least_m_s: Some(0.3),
                        }),
                    }),
                ),
            },
            uncertainty,
            runs: vec![part("run-0", 12.0), part("run-1", 12.0)],
        },
        Installation {
            id: "indoors".to_string(),
            cables: CableProblem {
                cables: vec![cable("first-indoors")],
                raceway: None,
                emissivity: 0.9,
                surroundings: around(
                    298.15,
                    Exposure::Enclosed {
                        surroundings_k: 298.15,
                    },
                ),
            },
            uncertainty,
            runs: vec![part("run-0", 18.0)],
        },
    ];
    let controls = ElectrothermalControls {
        temperature_tolerance_k: 1e-5,
        max_iterations: 100,
        damping: 1.0,
        cable: CableControls {
            temperature_tolerance_k: 1e-7,
            max_solves: 2000,
            temperature_range_k: [250.0, 500.0],
        },
        loads: None,
    };
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed: 0x0000_E1EC_7207_4E13,
            kernel_id: 63,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        solve_electrothermal(&spec, &installations, &controls, &cx).unwrap()
    })
}

/// What follows `key` in `text`, from its first occurrence.
fn after<'a>(text: &'a str, key: &str) -> &'a str {
    let at = text.find(key).unwrap_or_else(|| panic!("{key} in {text}"));
    &text[at + key.len()..]
}

/// The number at the start of `text`.
fn leading(text: &str) -> f64 {
    let end = text
        .find(|c: char| !(c.is_ascii_digit() || "+-.e".contains(c)))
        .unwrap_or(text.len());
    text[..end]
        .parse()
        .unwrap_or_else(|_| panic!("a number at {}", &text[..end.min(40)]))
}

#[test]
fn the_receipt_carries_the_crates_answer_and_the_settled_network() {
    let out = run(
        "receipt",
        0.0,
        &format!(
            r#""faults":[{{"id":"at-end","branches":[{{"id":"bolt","from":"end-0","to":"gnd"}}]}}],{}"#,
            thermal(LIMITS, &installations())
        ),
    );
    assert_eq!(out.exit_code, 0, "{}", out.stderr);
    let receipt = &out.stdout;
    let expected = direct();

    let mut same = true;
    let mut detail = String::new();
    for (name, state) in [("estimate", &expected.estimate), ("upper", &expected.upper)] {
        let text = after(receipt, &format!("\"{name}\":{{\"conductors\":["));
        for c in &state.conductors {
            let at = after(text, &format!("\"cable\":\"{}\"", c.cable));
            for (key, value) in [
                ("\"temperature_k\":", c.temperature_k),
                ("\"current_a\":", c.current_a),
                ("\"resistance_ohm\":", c.resistance_ohm),
            ] {
                let written = leading(after(at, key));
                same &= written.to_bits() == value.to_bits();
                write!(detail, "{name}.{}{key}{written} {value}; ", c.cable).unwrap();
            }
        }
        let text = after(text, "\"installations\":[");
        for (id, t) in ["roof", "indoors"].iter().zip(&state.installations) {
            let written = leading(after(
                after(text, &format!("\"id\":\"{id}\"")),
                "\"outer_surface_k\":",
            ));
            same &= written.to_bits() == t.outer_surface_k.to_bits();
            write!(detail, "{name}.{id} surface {written}; ").unwrap();
        }
    }
    let gain = expected.gain.unwrap();
    let written = leading(after(receipt, "\"spectral_radius\":"));
    same &= written.to_bits() == gain.spectral_radius.to_bits();
    verdict("same_as_the_crate", same, &detail);

    // The faulted conductor has the resistance of its two warm parts. A cold
    // conductor would let more current through.
    let warm: f64 = expected
        .estimate
        .conductors
        .iter()
        .filter(|c| c.element == "run-0")
        .map(|c| c.resistance_ohm)
        .sum();
    let magnitude = leading(after(after(receipt, "\"faults\":["), "\"magnitude_a\":"));
    let by_hand = 120.0 / warm.hypot(0.004);
    let cold = 120.0 / (30.0f64 * 0.005_18).hypot(0.004);
    verdict(
        "fault_at_the_settled_temperatures",
        (magnitude / by_hand - 1.0).abs() < 1e-9 && cold > magnitude * 1.02,
        &format!("{magnitude} A, by hand {by_hand} A, cold {cold} A"),
    );
    verdict(
        "basis_and_limits",
        receipt.contains("\"driver\":\"wind\"")
            && receipt.contains("\"driver\":\"buoyancy\"")
            && receipt.contains("\"basis\":\"engineering_allowance\"")
            && receipt.contains("\"irradiance_rel\":0.05")
            && receipt.contains("\"interior_air_k\":")
            && receipt.contains("no statement about physical stability or runaway"),
        "films, rows, raceway and no_claim",
    );
}

/// The exit code and the diagnostic, checking that nothing went to stdout.
fn refused(name: &str, resistance: f64, blocks: &str) -> (u8, String) {
    let out = run(name, resistance, blocks);
    assert!(out.stdout.is_empty(), "{name}: {}", out.stdout);
    (out.exit_code, out.stderr)
}

#[test]
fn each_refusal_has_its_code() {
    let all = installations();
    let block = |limits: &str| thermal(limits, &all);
    let once = r#""temperature_tolerance_k":1e-5,"max_iterations":1,"damping":1"#;
    let cases = [
        // One iteration cannot settle a loaded conductor. No word on runaway.
        (
            "iterations",
            0.0,
            block(once),
            4,
            "acnet.numerical_nonconvergence",
            "\"numerical_nonconvergence\":{\"iterations\":1,\"last_change_k\":",
        ),
        (
            "missing_row",
            0.0,
            block(LIMITS).replacen("\"resistance_rel\":0.02,", "", 1),
            4,
            "acnet.missing_input",
            "\"missing_input\":{\"installation\":\"roof\",\"input\":\"uncertainty.resistance_rel\"}",
        ),
        (
            "narrow_table",
            0.0,
            block(LIMITS).replace("[[250,0.0043],[540,0.0102]]", "[[250,0.0043],[309,0.0055]]"),
            4,
            "acnet.thermal_table_range",
            "\"quantity\":\"conductor resistance\"",
        ),
        // The element's own resistance would be counted beside its runs'.
        (
            "own_resistance",
            0.15,
            block(LIMITS),
            4,
            "acnet.bad_thermal_request",
            "must be zero",
        ),
        (
            "another_state",
            0.0,
            format!(r#""islands":{{}},{}"#, block(LIMITS)),
            4,
            "acnet.unsupported",
            "thermal with islands",
        ),
        (
            "disabled",
            0.0,
            block(LIMITS).replace("\"enabled\":true", "\"enabled\":false"),
            3,
            "acnet.input",
            "leaves the block out",
        ),
        (
            "unknown_field",
            0.0,
            block(LIMITS).replacen("\"emissivity\":", "\"emisivity\":", 1),
            3,
            "acnet.input",
            "emisivity",
        ),
        (
            "unknown_exposure",
            0.0,
            block(LIMITS).replace("\"kind\":\"enclosed\"", "\"kind\":\"buried\""),
            3,
            "acnet.input",
            "buried",
        ),
    ];
    for (name, resistance, blocks, exit, code, says) in cases {
        let (exit_code, text) = refused(name, resistance, &blocks);
        verdict(
            name,
            exit_code == exit
                && text.contains(&format!("\"code\":\"{code}\""))
                && text.contains(says)
                && !text.contains("runaway"),
            &format!("exit {exit_code}: {text}"),
        );
    }
}
