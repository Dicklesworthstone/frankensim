//! The `thermal` block of `frankensim acnet` (FE bead B-W1-THERM-01B): the
//! verb passes the whole block to fs-acnet-thermal and every field of its
//! answer back; the rest of the receipt, faults included, is of the network at
//! the settled temperatures; and each refusal has its code and no receipt.
//! The crate's own suite (`tests/fixed_point.rs`) holds the hand balances.

use std::fmt::Write as _;
use std::path::PathBuf;

use fs_acnet::{Element, ElementKind, NetworkSpec, PhasorConvention};
use fs_acnet_thermal::{
    Cables, ConductorRun, ElectrothermalControls, ElectrothermalReport, Installation,
    PartConductor, Temperatures, solve_electrothermal,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_conduction::ConductivityTable;
use fs_convection::cable::{
    AirGapLaw, AirPoint, AirTable, CableControls, CableLayer, CableProblem, CableSurroundings,
    CableUncertainty, ConductorHeat, Exposure, Raceway, Rooftop, RooftopWind, RoundCable,
};
use fs_convection::cable_section::{
    FlatCable, SectionControls, SectionFace, SectionPart, SectionProblem, SectionShape,
    SectionUncertainty,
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
    let elements = format!(
        r#"{{"id":"source","kind":"ideal_source","pos":"bus","neg":"gnd","emf":[120,0]}},
{{"id":"run-0","kind":"impedance","a":"bus","b":"end-0","z":[{resistance},0.004]}},
{{"id":"run-1","kind":"impedance","a":"bus","b":"end-1","z":[0,0.002]}},
{{"id":"load-0","kind":"impedance","a":"end-0","b":"gnd","z":[6,0]}},
{{"id":"load-1","kind":"impedance","a":"end-1","b":"gnd","z":[8,1]}}"#
    );
    run_on(name, &elements, blocks)
}

/// The verb on these elements between the same nodes.
fn run_on(name: &str, elements: &str, blocks: &str) -> fs_cli::CommandOutput {
    let body = format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
"convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
"reference":"gnd","nodes":["gnd","bus","end-0","end-1"],
"elements":[{elements}],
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

/// The circuits of `run` with these installations, handed to the crate without
/// the verb.
fn settled(installations: &[Installation]) -> ElectrothermalReport {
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
        solve_electrothermal(&spec, installations, &controls, &cx).unwrap()
    })
}

/// The same problem as `installations()` for the crate.
#[allow(clippy::too_many_lines)] // One problem, stated whole.
fn direct() -> ElectrothermalReport {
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
            cables: Cables::Air {
                problem: CableProblem {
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
            },
            runs: vec![part("run-0", 12.0), part("run-1", 12.0)],
        },
        Installation {
            id: "indoors".to_string(),
            cables: Cables::Air {
                problem: CableProblem {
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
            },
            runs: vec![part("run-0", 18.0)],
        },
    ];
    settled(&installations)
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
            let Temperatures::Air(t) = t else {
                panic!("{id} is in air");
            };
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

/// A flat cable with the conductors of both circuits, and a pipe beside it, in
/// the insulation between a hot attic and a room.
fn attic() -> String {
    r#"[{"id":"attic","insulation":{"depth_m":0.1,"conductivity_w_m_k":0.04,"margin_m":0.3,
"lower":{"ambient_k":297,"coefficient_w_m2_k":8},"upper":{"ambient_k":325,"coefficient_w_m2_k":6}},
"flat_cables":[{"id":"nm","centre_m":[0,0.05],"turned_rad":0,"width_m":0.011,"height_m":0.0052,"jacket_m":0.0008,
"conductor_diameter_m":0.002,"insulation_m":0.0005,"bare_diameter_m":0.002,"separator_m":0.0002,"clearance_m":0.0001,
"conductivity_w_m_k":{"conductor":391,"insulation":0.17,"separator":0.1,"jacket":0.17,"filler":0.03}}],
"parts":[{"name":"pipe","conductivity_w_m_k":0.3,"round":{"centre_m":[0.05,0.03],"diameter_m":0.012}}],
"conductors":[
{"part":"nm:conductor-1","element":"run-0","conductor":0,"length_m":12,"resistance_ohm_per_m":[[250,0.0043],[540,0.0102]],"added_w_per_m":0},
{"part":"nm:conductor-2","element":"run-1","conductor":0,"length_m":12,"resistance_ohm_per_m":[[250,0.0043],[540,0.0102]],"added_w_per_m":0.1}],
"mesh":{"chords":8,"refinements":1,"max_vertices":60000},
"uncertainty":{"conductivity_rel":0.1,"film_rel":0.2,"resistance_rel":0.02}}]"#
        .to_string()
}

/// The `thermal` block for cables in insulation only, which needs no air.
fn buried(installations: &str) -> String {
    let block = thermal(LIMITS, installations);
    let (before, rest) = block.split_once("\"air_properties\":[").unwrap();
    let (_, rest) = rest.split_once("],").unwrap();
    format!("{before}{rest}")
}

/// `attic()` for the crate.
fn direct_attic() -> ElectrothermalReport {
    let constant = |k: f64| ConductivityTable::declared(k).unwrap();
    let face = |ambient_k, coefficient_w_m2_k| SectionFace {
        ambient_k,
        coefficient_w_m2_k,
    };
    let cable = FlatCable {
        id: "nm".to_string(),
        width_m: 0.011,
        height_m: 0.0052,
        jacket_m: 0.0008,
        conductor_diameter_m: 0.002,
        insulation_m: 0.0005,
        bare_diameter_m: 0.002,
        separator_m: 0.0002,
        clearance_m: 0.000_1,
        conductor: constant(391.0),
        insulation: constant(0.17),
        separator: constant(0.1),
        jacket: constant(0.17),
        filler: constant(0.03),
    };
    let mut parts = cable.parts([0.0, 0.05], 0.0).unwrap();
    parts.push(SectionPart {
        name: "pipe".to_string(),
        shape: SectionShape::Round {
            centre_m: [0.05, 0.03],
            diameter_m: 0.012,
        },
        conductivity: constant(0.3),
    });
    let conductors = cable.conductors().into_iter().zip([0.0, 0.1]);
    settled(&[Installation {
        id: "attic".to_string(),
        cables: Cables::Insulation {
            problem: SectionProblem {
                depth_m: 0.1,
                insulation: constant(0.04),
                lower: face(297.0, 8.0),
                upper: face(325.0, 6.0),
                margin_m: 0.3,
                parts,
            },
            controls: SectionControls {
                chords: 8,
                refinements: 1,
                max_vertices: 60_000,
            },
            conductors: conductors
                .map(|(part, added_w_per_m)| PartConductor {
                    part,
                    heat: ConductorHeat {
                        current_a: 0.0,
                        resistance: vec![(250.0, 0.0043), (540.0, 0.0102)],
                        added_w_per_m,
                    },
                })
                .collect(),
            uncertainty: SectionUncertainty {
                conductivity_rel: Some(0.1),
                film_rel: Some(0.2),
                resistance_rel: Some(0.02),
            },
        },
        runs: ["run-0", "run-1"]
            .map(|element| ConductorRun {
                element: element.to_string(),
                conductor: 0,
                length_m: 12.0,
            })
            .to_vec(),
    }])
}

#[test]
fn cables_in_insulation_come_back_as_the_crate_finds_them() {
    let (out, expected) = std::thread::scope(|scope| {
        let out = scope.spawn(|| run("attic", 0.0, &buried(&attic())));
        let expected = direct_attic();
        (out.join().unwrap(), expected)
    });
    assert_eq!(out.exit_code, 0, "{}", out.stderr);
    let receipt = &out.stdout;
    let mut same = true;
    let mut detail = String::new();
    let mut compare = |text: &str, key: &str, value: f64| {
        let written = leading(after(text, key));
        same &= written.to_bits() == value.to_bits();
        write!(detail, "{key}{written} {value}; ").unwrap();
    };
    for (name, state, count) in [
        ("estimate", &expected.estimate, 1),
        ("upper", &expected.upper, 4),
    ] {
        let text = after(receipt, &format!("\"{name}\":{{\"conductors\":["));
        for c in &state.conductors {
            let at = after(text, &format!("\"cable\":\"{}\"", c.cable));
            compare(at, "\"temperature_k\":", c.temperature_k);
            compare(at, "\"current_a\":", c.current_a);
        }
        let Temperatures::Insulation(sections) = &state.installations[0] else {
            panic!("in insulation");
        };
        assert_eq!(sections.len(), count);
        let mut text = after(text, "\"sections\":[");
        for section in sections {
            for part in &section.parts {
                text = after(text, &format!("\"name\":\"{}\"", part.name));
                compare(text, "\"hottest_k\":", part.hottest_k);
                compare(text, "\"mesh_change_k\":", part.mesh_change_k);
            }
            compare(text, "\"upper_w_per_m\":", section.upper_w_per_m);
        }
    }
    verdict("insulation_same_as_the_crate", same, &detail);
    let [loaded, _] = &expected.estimate.conductors[..] else {
        panic!("two conductors");
    };
    let upper = &expected.upper.conductors[0];
    verdict(
        "insulation_warms_the_cable",
        loaded.temperature_k > 325.0 + 10.0 && upper.temperature_k > loaded.temperature_k + 1.0,
        &format!(
            "{} K, upper {} K",
            loaded.temperature_k, upper.temperature_k
        ),
    );
    verdict(
        "insulation_basis",
        receipt.contains("\"film_rel\":0.2") && receipt.contains("the films are the caller's"),
        "rows and no_claim",
    );
}

#[test]
fn each_refusal_of_a_section_has_its_code() {
    let block = |old: &str, new: &str| {
        let all = attic();
        assert_eq!(all.matches(old).count(), 1, "{old}");
        buried(&all.replace(old, new))
    };
    let cases = [
        (
            "attic_row",
            block("\"film_rel\":0.2,", ""),
            4,
            "acnet.missing_input",
            "\"missing_input\":{\"installation\":\"attic\",\"input\":\"uncertainty.film_rel\"}",
        ),
        (
            "attic_part",
            block("\"part\":\"nm:conductor-1\"", "\"part\":\"nm:conductor-3\""),
            4,
            "acnet.bad_thermal_request",
            "no part nm:conductor-3",
        ),
        (
            "attic_fit",
            block("\"height_m\":0.0052", "\"height_m\":0.0040"),
            4,
            "acnet.bad_thermal_request",
            "inside its jacket",
        ),
        (
            "attic_table",
            block(
                "\"conductivity_w_m_k\":0.04",
                "\"conductivity_w_m_k\":[[290,0.04],[326,0.045]]",
            ),
            4,
            "acnet.thermal_table_range",
            "\"quantity\":\"thermal conductivity\"",
        ),
        (
            "attic_shape",
            block("\"round\":", "\"square\":"),
            3,
            "acnet.input",
            "square",
        ),
        // Cables in air still need the air's properties.
        (
            "attic_air",
            buried(&installations()),
            3,
            "acnet.input",
            "air_properties",
        ),
    ];
    for (name, blocks, exit, code, says) in cases {
        let (exit_code, text) = refused(name, 0.0, &blocks);
        verdict(
            name,
            exit_code == exit
                && text.contains(&format!("\"code\":\"{code}\""))
                && text.contains(says),
            &format!("exit {exit_code}: {text}"),
        );
    }
}

/// Both circuits as bare wires in the layer of `attic()`.
fn wires() -> String {
    let all = attic();
    let (layer, rest) = all.split_once("\"flat_cables\":").unwrap();
    let (_, rest) = rest.split_once("\"conductors\":").unwrap();
    let wire = |name: &str, y: f64| {
        format!(
            r#"{{"name":"{name}","conductivity_w_m_k":391,"round":{{"centre_m":[0,{y}],"diameter_m":0.002}}}}"#
        )
    };
    let parts = [wire("first", 0.05), wire("second", 0.07)].join(",");
    format!("{layer}\"parts\":[{parts}],\"conductors\":{rest}")
        .replace("nm:conductor-1", "first")
        .replace("nm:conductor-2", "second")
}

/// A thermal block that also asks what the conductors do. A row is the
/// installation, the cable, its limit and, where it is not zero, its start.
fn asking(block: &str, rows: &[(&str, &str, f64, f64)]) -> String {
    let rows: Vec<String> = rows
        .iter()
        .map(|(installation, cable, limit, start)| {
            let start = if *start > 0.0 {
                format!(",\"start_k\":{start}")
            } else {
                String::new()
            };
            format!(
                r#"{{"installation":"{installation}","cable":"{cable}","limit_k":{limit},"heat_capacity_j_per_m_k":11.4{start}}}"#
            )
        })
        .collect();
    let question = format!(
        r#""stability":{{"temperature_tolerance_k":1e-6,"newton_max_iterations":20,"least_current_step":1e-3,
"largest_jump_k":20,"transient_tolerance_k":2e-2,"end_time_s":1e5,"max_time_steps":5000,"conductors":[{}]}}"#,
        rows.join(",")
    );
    block.replacen(
        "\"enabled\":true,",
        &format!("\"enabled\":true,{question},"),
        1,
    )
}

#[test]
fn a_settled_state_comes_with_its_stability() {
    let rows = |limit| {
        [
            ("attic", "first", limit, 0.0),
            ("attic", "second", 400.0, 0.0),
        ]
    };
    for (name, limit, outcome) in [
        ("stays", 400.0, "equilibrium_within_limit"),
        ("too_warm", 330.0, "equilibrium_above_limit"),
    ] {
        let out = run(name, 0.0, &asking(&buried(&wires()), &rows(limit)));
        assert_eq!(out.exit_code, 0, "{}", out.stderr);
        let receipt = &out.stdout;
        let answer = after(receipt, "\"stability\":{");
        let own = leading(after(answer, "\"temperature_k\":"));
        let settled = after(receipt, "\"estimate\":{\"conductors\":[");
        let settled = leading(after(settled, "\"temperature_k\":"));
        let above = r#""above":[{"installation":"attic","cable":"first"}]"#;
        verdict(
            name,
            answer.starts_with(&format!("\"outcome\":\"{outcome}\""))
                && answer.contains("\"stable\":true")
                && leading(after(answer, "\"largest_real_part_per_s\":")) < 0.0
                && (own - settled).abs() < 1e-3
                && own > 330.0
                && answer.contains(above) == (limit < 400.0),
            &format!("{outcome}: {own} K, the iteration {settled} K"),
        );
    }
}

/// The cable indoors as `run-0`, with a resistance that rises tenfold between
/// 330 and 350 K.
fn steep() -> String {
    let all = installations();
    let (_, indoors) = all.split_once(",\n{\"id\":\"indoors\"").unwrap();
    thermal(LIMITS, &format!("[{{\"id\":\"indoors\"{indoors}")).replace(
        "[[250,0.0043],[540,0.0102]]",
        "[[250,0.005],[330,0.005],[350,0.05],[540,0.05]]",
    )
}

#[test]
fn a_conductor_without_an_operating_point_is_refused_with_what_it_does() {
    // 40 A, held by the load. No state near the room's temperature is left.
    let held = r#"{"id":"source","kind":"ideal_source","pos":"bus","neg":"gnd","emf":[4000,0]},
{"id":"run-0","kind":"impedance","a":"bus","b":"end-0","z":[0,1e-6]},
{"id":"load-0","kind":"impedance","a":"end-0","b":"gnd","z":[100,0]},
{"id":"load-1","kind":"impedance","a":"bus","b":"end-1","z":[8,1]},
{"id":"load-2","kind":"impedance","a":"end-1","b":"gnd","z":[8,1]}"#;
    let ask = |limit, start| asking(&steep(), &[("indoors", "first-indoors", limit, start)]);
    let out = run_on("runs_away", held, &ask(363.15, 320.0));
    let answer = after(&out.stderr, "\"stability\":{");
    let start = leading(after(answer, "\"trajectory\":[["));
    let first = leading(after(after(answer, "\"trajectory\":[["), ",["));
    verdict(
        "runaway_with_its_trajectory",
        out.exit_code == 4
            && out.stdout.is_empty()
            && out
                .stderr
                .contains("\"code\":\"acnet.thermal_no_operating_point\"")
            && answer.starts_with("\"outcome\":\"runaway_demonstrated\"")
            && answer.contains(r#""crossed":{"installation":"indoors","cable":"first-indoors"}"#)
            && leading(after(answer, "\"least_rate_k_per_s\":")) > 0.0
            && start == 0.0
            && (first - 320.0).abs() < 1e-9,
        &format!("exit {}: {:.300}", out.exit_code, answer),
    );

    // Without a limit on the way the air's table ends first.
    let out = run_on("table_ends", held, &ask(600.0, 0.0));
    let answer = after(&out.stderr, "\"stability\":{");
    verdict(
        "a_table_that_ends_is_no_runaway",
        out.exit_code == 4 && answer.starts_with("\"outcome\":\"card_domain_exhausted\""),
        &format!("exit {}: {:.300}", out.exit_code, answer),
    );

    let short = ask(363.15, 0.0).replace("\"end_time_s\":1e5", "\"end_time_s\":1");
    let out = run_on("undecided", held, &short);
    verdict(
        "a_short_transient_decides_nothing",
        out.exit_code == 4
            && out.stderr.contains("\"code\":\"acnet.thermal_undecided\"")
            && !out.stderr.contains("runaway"),
        &format!("exit {}: {:.300}", out.exit_code, out.stderr),
    );
}

#[test]
fn an_iteration_that_diverges_does_not_hide_a_stable_state() {
    // 0.45 V along each metre: a hotter conductor makes less heat.
    let across = r#"{"id":"source","kind":"ideal_source","pos":"bus","neg":"gnd","emf":[8.1,0]},
{"id":"run-0","kind":"impedance","a":"bus","b":"gnd","z":[0,1e-6]},
{"id":"load-0","kind":"impedance","a":"bus","b":"end-0","z":[1,0]},
{"id":"load-1","kind":"impedance","a":"end-0","b":"end-1","z":[1,0]},
{"id":"load-2","kind":"impedance","a":"end-1","b":"gnd","z":[1,0]}"#;
    // It swings past 450 K, so the insulation is stated further, on its line.
    let further = steep().replace("[[250,0.16],[450,0.18]]", "[[250,0.16],[540,0.189]]");
    assert_ne!(further, steep());
    let block = asking(&further, &[("indoors", "first-indoors", 363.15, 0.0)]);
    let out = run_on("diverges", across, &block);
    let answer = after(&out.stderr, "\"stability\":{");
    let t = leading(after(answer, "\"temperature_k\":"));
    verdict(
        "stable_although_the_iteration_diverges",
        out.exit_code == 4
            && out
                .stderr
                .contains("\"code\":\"acnet.numerical_nonconvergence\"")
            && answer.starts_with("\"outcome\":\"equilibrium_within_limit\"")
            && answer.contains("\"stable\":true")
            && (330.0..350.0).contains(&t),
        &format!("exit {}: {t} K, {:.300}", out.exit_code, out.stderr),
    );
}

#[test]
fn a_stability_question_names_every_conductor_once() {
    let one = ("attic", "first", 400.0, 0.0);
    let two = ("attic", "second", 400.0, 0.0);
    let started = ("attic", "second", 400.0, 320.0);
    let bare = ("attic", "third", 400.0, 0.0);
    for (name, rows, says) in [
        ("left_out", vec![one], "leaves out"),
        ("not_a_conductor", vec![one, bare], "does not have"),
        ("twice", vec![one, two, one], "names twice"),
        ("one_start", vec![one, started], "for some conductors only"),
    ] {
        let (exit_code, text) = refused(name, 0.0, &asking(&buried(&wires()), &rows));
        verdict(
            name,
            exit_code == 3 && text.contains("\"code\":\"acnet.input\"") && text.contains(says),
            &format!("exit {exit_code}: {text}"),
        );
    }
}
