//! fs-acnet slip of a loaded induction motor (FE fe-ld65). O1: on ideal
//! sources the root of the per-phase circuit written again here; on a feeder,
//! at low voltage and on an unbalanced supply, slips computed by a separate
//! nodal model. O0: the solved power meets the load, and less voltage means
//! more slip and more current. Refusals: a load beyond the largest power (not
//! answered with a slip from the far side), too few solves, and malformed
//! loads. One JSONL verdict per case.
//!
//! No-claim boundary: constant-power loads on one constant-parameter circuit.

use fs_acnet::{
    AcNetError, Element, ElementCurrents, ElementKind, InductionMotor, NetworkSpec,
    PhasorConvention, ShaftLoad, ShaftLoadCause, ShaftLoadControls, ShaftLoadReport,
    carry_shaft_loads,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/shaft-load\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0,
                kernel_id: 0x1d65,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

const fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

const STATOR: C64 = c(0.407, 0.528);
const MAGNETIZING: C64 = c(0.0, 19.1);
const ROTOR: C64 = c(0.283, 0.792);
const LOAD_W: f64 = 3822.0;
const FEEDER: C64 = c(0.25, 0.05);

/// Line-to-neutral sources of `scale` times 208/sqrt(3) V on phases a, b, c.
fn emf(scale: [f64; 3]) -> [C64; 3] {
    let v = 208.0 / 3f64.sqrt();
    let h = 3f64.sqrt() / 2.0;
    let turn = [c(1.0, 0.0), c(-0.5, -h), c(-0.5, h)];
    [0, 1, 2].map(|k| turn[k].scale(v * scale[k]))
}

/// Sources behind `line`, or ideal ones without it, and one motor per name.
fn network(emf: [C64; 3], line: Option<C64>, motors: &[&str]) -> NetworkSpec {
    let lines = ["a", "b", "c"].map(String::from);
    let mut elements: Vec<Element> = motors
        .iter()
        .map(|id| Element {
            id: (*id).to_string(),
            kind: ElementKind::InductionMotor(InductionMotor {
                lines: lines.clone(),
                stator_ohm: STATOR,
                magnetizing_ohm: MAGNETIZING,
                rotor_ohm: ROTOR,
                // Not used once the motor has a load.
                slip: 1.0,
            }),
        })
        .collect();
    for (node, emf) in lines.iter().zip(emf) {
        let (pos, neg) = (node.clone(), "gnd".to_string());
        elements.push(Element {
            id: format!("v{node}"),
            kind: match line {
                Some(z) => ElementKind::TheveninSource { pos, neg, emf, z },
                None => ElementKind::IdealSource { pos, neg, emf },
            },
        });
    }
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: ["gnd", "a", "b", "c"].map(String::from).to_vec(),
        elements,
    }
}

fn controls(loads: &[(&str, f64)]) -> ShaftLoadControls {
    ShaftLoadControls {
        motors: loads
            .iter()
            .map(|(element, converted_w)| ShaftLoad {
                element: (*element).to_string(),
                converted_w: *converted_w,
            })
            .collect(),
        power_tol_w: 1e-6,
        max_solves: 100,
        solve: None,
    }
}

fn carry(spec: &NetworkSpec, c: &ShaftLoadControls) -> Result<ShaftLoadReport, AcNetError> {
    with_cx(|cx| carry_shaft_loads(spec, c, cx))
}

/// The largest line current of element `id`.
fn current(r: &ShaftLoadReport, id: &str) -> f64 {
    let network = r.steady_state.network();
    let e = network.elements.iter().find(|e| e.id == id).unwrap();
    match &e.currents {
        ElementCurrents::Computed(i) => i.iter().map(|i| i.abs()).fold(0.0, f64::max),
        ElementCurrents::Indeterminate(_) => f64::NAN,
    }
}

/// Converted power of the balanced circuit at `slip` on 208 V, three phases.
fn balanced_power(slip: f64) -> f64 {
    let rotor = c(ROTOR.re / slip, ROTOR.im);
    let parallel = C64::ONE / (C64::ONE / MAGNETIZING + C64::ONE / rotor);
    let i1 = c(208.0 / 3f64.sqrt(), 0.0) / (STATOR + parallel);
    let i2 = i1 * parallel / rotor;
    3.0 * i2.norm_sq() * ROTOR.re * (1.0 - slip) / slip
}

#[test]
fn a_stiff_supply_gives_the_root_of_the_circuit() {
    let r = carry(
        &network(emf([1.0; 3]), None, &["m"]),
        &controls(&[("m", LOAD_W)]),
    )
    .unwrap();
    // The first crossing from synchronous speed, by bisection.
    let (mut low, mut high) = (1e-6, 0.1);
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if balanced_power(middle) < LOAD_W {
            low = middle;
        } else {
            high = middle;
        }
    }
    let m = &r.motors[0];
    verdict(
        "stiff/slip",
        (m.slip - high).abs() < 1e-10,
        &format!("{} against {high}", m.slip),
    );
    verdict(
        "stiff/solves",
        r.solves <= 3,
        &format!("{} solves: the voltage does not move", r.solves),
    );
    verdict(
        "stiff/power",
        (m.converted_w - LOAD_W).abs() <= 1e-6 && m.load_w == LOAD_W,
        &format!("{} W", m.converted_w),
    );
}

#[test]
fn weak_low_and_unbalanced_supplies_match_a_separate_model() {
    let mut seen = Vec::new();
    for (case, scale, slip, amps) in [
        ("feeder", [1.0; 3], 0.032_097_938_945, 13.918_983_316),
        ("low", [0.9; 3], 0.042_317_042_280, 15.496_597_851),
        (
            "unbalanced",
            [1.0, 0.95, 1.02],
            0.032_931_611_987,
            15.611_153_586,
        ),
    ] {
        let spec = network(emf(scale), Some(FEEDER), &["m"]);
        let r = carry(&spec, &controls(&[("m", LOAD_W)])).unwrap();
        let (m, i) = (&r.motors[0], current(&r, "m"));
        verdict(
            case,
            (m.slip - slip).abs() < 1e-9
                && (i - amps).abs() < 1e-6
                && (m.converted_w - LOAD_W).abs() <= 1e-6,
            &format!("slip {}, {i} A, {} W", m.slip, m.converted_w),
        );
        // The returned network is the solved one.
        let ElementKind::InductionMotor(solved) = &r.network.elements[0].kind else {
            panic!("the motor stays an induction motor");
        };
        assert_eq!(solved.slip.to_bits(), m.slip.to_bits());
        seen.push((m.slip, i));
    }
    verdict(
        "less-voltage",
        seen[1].0 > seen[0].0 && seen[1].1 > seen[0].1,
        &format!("{seen:?}"),
    );
}

#[test]
fn two_motors_share_one_feeder() {
    let spec = network(emf([1.0; 3]), Some(FEEDER), &["n", "m"]);
    let alone = carry(
        &network(emf([1.0; 3]), Some(FEEDER), &["m"]),
        &controls(&[("m", LOAD_W)]),
    )
    .unwrap();
    let r = carry(&spec, &controls(&[("n", 0.5 * LOAD_W), ("m", LOAD_W)])).unwrap();
    let names: Vec<_> = r.motors.iter().map(|m| m.element.as_str()).collect();
    let met = r
        .motors
        .iter()
        .all(|m| (m.converted_w - m.load_w).abs() <= 1e-6);
    verdict(
        "two/loads",
        names == ["m", "n"] && met && r.motors[1].slip < r.motors[0].slip,
        &format!("{:?}", r.motors),
    );
    verdict(
        "two/more-slip-than-alone",
        r.motors[0].slip > alone.motors[0].slip,
        &format!("{} against {}", r.motors[0].slip, alone.motors[0].slip),
    );
    // A motor without a load keeps the slip it states: here a locked rotor.
    let r = carry(&spec, &controls(&[("n", 0.25 * LOAD_W)])).unwrap();
    let ElementKind::InductionMotor(other) = &r.network.elements[1].kind else {
        panic!("the second element is motor m");
    };
    verdict(
        "two/other-kept",
        r.motors.len() == 1 && other.slip.to_bits() == 1.0f64.to_bits(),
        &format!("{:?}", r.motors),
    );
}

#[test]
fn a_load_beyond_the_largest_power_has_no_slip() {
    // The separate model converts at most 3409 W behind this supply.
    let weak = network(emf([1.0; 3]), Some(c(1.5, 1.5)), &["m"]);
    let e = carry(&weak, &controls(&[("m", LOAD_W)])).unwrap_err();
    let named = matches!(&e, AcNetError::ShaftLoadNotCarried {
        cause: ShaftLoadCause::BeyondLargestPower { element, load_w, largest_w },
    } if element == "m" && *load_w == LOAD_W && *largest_w < LOAD_W);
    verdict("beyond/weak", named, &e.to_string());
    // 9558 W is the most this circuit converts on a stiff 208 V supply.
    let stiff = network(emf([1.0; 3]), None, &["m"]);
    let most = carry(&stiff, &controls(&[("m", 9_550.0)])).unwrap();
    verdict(
        "beyond/just-below",
        most.motors[0].slip < 0.161_074,
        &format!("{}", most.motors[0].slip),
    );
    let e = carry(&stiff, &controls(&[("m", 9_570.0)])).unwrap_err();
    verdict(
        "beyond/stiff",
        matches!(
            &e,
            AcNetError::ShaftLoadNotCarried {
                cause: ShaftLoadCause::BeyondLargestPower { .. }
            }
        ),
        &e.to_string(),
    );
}

#[test]
fn malformed_loads_and_controls_are_refused() {
    let spec = network(emf([1.0; 3]), Some(FEEDER), &["m"]);
    for (case, loads) in [
        ("no-such-motor", vec![("x", LOAD_W)]),
        ("a-source", vec![("va", LOAD_W)]),
        ("twice", vec![("m", LOAD_W), ("m", LOAD_W)]),
        ("zero", vec![("m", 0.0)]),
        ("infinite", vec![("m", f64::INFINITY)]),
    ] {
        let e = carry(&spec, &controls(&loads)).unwrap_err();
        verdict(
            case,
            matches!(e, AcNetError::BadShaftLoad { .. }),
            &e.to_string(),
        );
    }
    for (case, tol, solves) in [
        ("tolerance", 0.0, 100),
        ("no-solves", 1e-6, 0),
        ("too-many-solves", 1e-6, 201),
    ] {
        let mut c = controls(&[("m", LOAD_W)]);
        (c.power_tol_w, c.max_solves) = (tol, solves);
        let e = carry(&spec, &c).unwrap_err();
        verdict(
            case,
            matches!(e, AcNetError::BadShaftLoadControls { .. }),
            &e.to_string(),
        );
    }
    let mut few = controls(&[("m", LOAD_W)]);
    few.max_solves = 3;
    let e = carry(&spec, &few).unwrap_err();
    verdict(
        "solve-limit",
        matches!(
            e,
            AcNetError::ShaftLoadNotCarried {
                cause: ShaftLoadCause::SolveLimit(3)
            }
        ),
        &e.to_string(),
    );
}
