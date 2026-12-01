//! fs-acnet's general multi-winding coupled unit (B-W1-ACNET-03 slice 1).
//! One JSONL verdict per case.
//! - O1: a two-winding unit on an infinite bus; FE App. B.2b on the
//!   explicit centre-tapped model (X1, X2, X3; X2 bonded): the L1-N / L1-L2
//!   ratios from declared half-winding R and X at the point-to-point
//!   factors, unequal halves, the full-winding-impedance contrast, and the
//!   1.0/0.90 factors (`0.225 Z_full`, 6,076 A and 13,503 A at the corner FE
//!   compiles).
//! - The stamp: exact symmetry, exact apparent-power base conversion,
//!   ampere-turn balance, taps and the magnetizing branch against closed
//!   forms.
//! - Passivity: the 1.0/0.90 halves fail in the reactance part and sit on
//!   the singular boundary in the resistance part; the nonlinear steady
//!   state and continuation refuse such a unit; the linear solve does not.
//! - X/R and the peak factor through a unit; typed refusals.
//!
//! No-claim boundary: the stamp of the declared pairwise `%Z` at one
//! frequency. Nothing here chooses half-winding factors, tolerance corners
//! or prefault levels (FE's policy), and resistance is used at its stated
//! reference temperature.

// Exact comparisons are the point where they appear: taps are discrete
// settings, and the stamp's symmetry and base conversion are bitwise.
#![allow(clippy::float_cmp)]

use fs_acnet::{
    AcNetError, ContinuationControls, CoupledUnit, DrivingPoint, Element, ElementCurrents,
    ElementKind, EstimateReason, LeakagePair, Magnetizing, NetworkReport, NetworkSpec,
    NonlinearControls, PeakLabel, PhasorConvention, SplitCause, SplitCulprit, SplitPart, Symmetry,
    TestBase, Winding, assemble, peak_equivalent_xr, solve, solve_nonlinear, trace_load_family,
    x_over_r,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

/// One JSONL verdict; the detail is written escaped.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/coupled\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 7,
                kernel_id: 4117,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn rel(x: f64, y: f64) -> f64 {
    (x - y).abs() / x.abs().max(y.abs())
}

fn el(id: &str, kind: ElementKind) -> Element {
    Element {
        id: id.to_string(),
        kind,
    }
}

fn winding(id: &str, pos: &str, neg: &str, v: f64, tap: f64) -> Winding {
    Winding {
        id: id.into(),
        pos: pos.into(),
        neg: neg.into(),
        v_rated_v: v,
        tap,
    }
}

fn pair(a: &str, b: &str, r_pct: f64, x_pct: f64, s_va: f64) -> LeakagePair {
    LeakagePair {
        windings: [a.into(), b.into()],
        r_pct,
        x_pct,
        base: TestBase {
            s_va,
            taps: [1.0, 1.0],
            reference_temperature_c: 85.0,
        },
    }
}

fn source(id: &str, pos: &str, v: f64) -> Element {
    el(
        id,
        ElementKind::IdealSource {
            pos: pos.into(),
            neg: "gnd".into(),
            emf: C64::new(v, 0.0),
        },
    )
}

fn tie(id: &str, a: &str, b: &str) -> Element {
    el(
        id,
        ElementKind::IdealConnection {
            a: a.into(),
            b: b.into(),
        },
    )
}

fn spec(nodes: &[&str], elements: Vec<Element>) -> NetworkSpec {
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: nodes.iter().map(|n| (*n).to_string()).collect(),
        elements,
    }
}

fn solved(case: &str, s: &NetworkSpec) -> NetworkReport {
    match with_cx(|cx| solve(s, cx)) {
        Ok(r) => r,
        Err(e) => {
            verdict(case, false, &format!("refused: {e}"));
            unreachable!("a failing verdict panics")
        }
    }
}

/// Currents INTO element `id` at its terminals.
fn currents(case: &str, r: &NetworkReport, id: &str) -> Vec<C64> {
    match r.elements.iter().find(|e| e.id == id).map(|e| &e.currents) {
        Some(ElementCurrents::Computed(c)) => c.clone(),
        other => {
            verdict(
                case,
                false,
                &format!("{id} has no computed currents: {other:?}"),
            );
            unreachable!("a failing verdict panics")
        }
    }
}

fn voltage(r: &NetworkReport, node: &str) -> C64 {
    r.node_voltages
        .iter()
        .find(|v| v.node == node)
        .map_or(C64::new(f64::NAN, f64::NAN), |v| v.voltage)
}

/// FE App. B.2b's unit: 25 kVA, H (7,200 V) / X1-X2 and X2-X3 (120 V each),
/// with the pair %Z given per unit of the full winding's %Z.
const S_B2B: f64 = 25_000.0;
const V_H: f64 = 7_200.0;
const V_HALF: f64 = 120.0;

/// The centre-tapped unit from the full winding's `R%`, `X%` and each
/// half's factors `(k_R, k_X)`. The half-to-half pair follows from the
/// nameplate: per unit on the full kVA, `Z_ab = 2 (Z_Ha + Z_Hb) - 4 Z_full`.
fn centre_tapped(r: f64, x: f64, half_a: (f64, f64), half_b: (f64, f64)) -> CoupledUnit {
    let (ra, xa) = (half_a.0 * r, half_a.1 * x);
    let (rb, xb) = (half_b.0 * r, half_b.1 * x);
    CoupledUnit {
        s_rated_va: S_B2B,
        windings: vec![
            winding("H", "H1", "gnd", V_H, 1.0),
            winding("X1X2", "X1", "gnd", V_HALF, 1.0),
            winding("X2X3", "gnd", "X3", V_HALF, 1.0),
        ],
        leakage: vec![
            pair("H", "X1X2", ra, xa, S_B2B),
            pair("H", "X2X3", rb, xb, S_B2B),
            pair(
                "X1X2",
                "X2X3",
                2.0 * (ra + rb) - 4.0 * r,
                2.0 * (xa + xb) - 4.0 * x,
                S_B2B,
            ),
        ],
        magnetizing: None,
    }
}

/// The centre-tapped network with the primary at `v_h` and one bolted
/// fault: `"L1N"` (X1 to X2), `"L2N"` (X3 to X2) or `"L1L2"` (X1 to X3).
fn b2b_fault(unit: CoupledUnit, v_h: f64, fault: &str) -> NetworkSpec {
    let f = match fault {
        "L1N" => tie("fault", "X1", "gnd"),
        "L2N" => tie("fault", "X3", "gnd"),
        _ => tie("fault", "X1", "X3"),
    };
    spec(
        &["gnd", "H1", "X1", "X3"],
        vec![
            source("utility", "H1", v_h),
            el("t1", ElementKind::CoupledUnit(unit)),
            f,
        ],
    )
}

/// The fault current: what leaves the unit at X1 (or X3 for L2-N).
fn fault_amps(case: &str, unit: &CoupledUnit, v_h: f64, fault: &str) -> f64 {
    let r = solved(case, &b2b_fault(unit.clone(), v_h, fault));
    let i = currents(case, &r, "t1");
    // Terminal order: H1, gnd, X1, gnd, gnd, X3.
    if fault == "L2N" {
        i[5].abs()
    } else {
        i[2].abs()
    }
}

/// The full winding's R% and X% at |Z| = 2 % and the given X/R.
fn full_rx(xr: f64) -> (f64, f64) {
    let r = 2.0 / xr.mul_add(xr, 1.0).sqrt();
    (r, r * xr)
}

#[test]
fn two_winding_unit_on_an_infinite_bus_is_its_closed_form() {
    let case = "o1/two-winding-infinite-bus";
    // 25 kVA 7,200/240 V at 2 % and X/R 3: a bolted secondary fault draws
    // S / (V2 |z|) = 5,208.3 A at -atan(3) from the open-circuit voltage.
    let (r, x) = full_rx(3.0);
    let unit = CoupledUnit {
        s_rated_va: S_B2B,
        windings: vec![
            winding("H", "H1", "gnd", V_H, 1.0),
            winding("X", "X1", "gnd", 240.0, 1.0),
        ],
        leakage: vec![pair("H", "X", r, x, S_B2B)],
        magnetizing: None,
    };
    let open = spec(
        &["gnd", "H1", "X1"],
        vec![
            source("utility", "H1", V_H),
            el("t1", ElementKind::CoupledUnit(unit.clone())),
        ],
    );
    let v2 = voltage(&solved(case, &open), "X1");
    verdict(
        &format!("{case}/open-circuit"),
        (v2 - C64::new(240.0, 0.0)).abs() < 1e-9,
        &format!("V_X1 = {v2:?}, expected 240 V at 0 deg"),
    );
    let faulted = spec(
        &["gnd", "H1", "X1"],
        vec![
            source("utility", "H1", V_H),
            el("t1", ElementKind::CoupledUnit(unit)),
            tie("fault", "X1", "gnd"),
        ],
    );
    let i = -currents(case, &solved(case, &faulted), "t1")[2];
    let z_ohm = C64::new(r, x).scale(0.01 * 240.0 * 240.0 / S_B2B);
    let expected = C64::new(240.0, 0.0) / z_ohm;
    verdict(
        &format!("{case}/bolted"),
        rel(i.abs(), expected.abs()) < 1e-12 && (i - expected).abs() < 1e-9 * expected.abs(),
        &format!("I = {i:?} A, closed form {expected:?} A (|I| 5208.33)"),
    );
}

#[test]
fn b2b_ratios_from_declared_half_winding_r_and_x() {
    // FE App. B.2b's table at the point-to-point factors (R x 1.5, X x 1.2):
    // Z_LN in ohms on the 120 V base and I_LN / I_LL, to its three decimals.
    let table = [
        (0.5, 0.01665, 1.384),
        (1.0, 0.01565, 1.472),
        (1.5, 0.01497, 1.539),
        (2.0, 0.01458, 1.580),
        (3.0, 0.01421, 1.622),
        (5.0, 0.01397, 1.649),
    ];
    for (xr, z_ln_table, ratio_table) in table {
        let case = format!("o1/b2b/xr-{xr}");
        let (r, x) = full_rx(xr);
        let unit = centre_tapped(r, x, (1.5, 1.2), (1.5, 1.2));
        let i_ll = fault_amps(&case, &unit, V_H, "L1L2");
        let i_ln = fault_amps(&case, &unit, V_H, "L1N");
        let z_ln = V_HALF / i_ln;
        // Closed forms: I_LL = 240 / |Z_full| and I_LN = 120 / |Z_LN| with
        // Z_full = 2 % on 240^2 / 25 kVA and Z_LN on 120^2 / 25 kVA.
        let i_ll_closed = 240.0 / (0.02 * 240.0 * 240.0 / S_B2B);
        let i_ln_closed =
            V_HALF / (C64::new(1.5 * r, 1.2 * x).abs() * 0.01 * V_HALF * V_HALF / S_B2B);
        verdict(
            &case,
            rel(i_ll, i_ll_closed) < 1e-12
                && rel(i_ln, i_ln_closed) < 1e-12
                && (z_ln - z_ln_table).abs() < 5e-6
                && (i_ln / i_ll - ratio_table).abs() < 5e-4,
            &format!(
                "I_LL {i_ll} A (closed {i_ll_closed}), I_LN {i_ln} A (closed {i_ln_closed}), \
                 Z_LN {z_ln} ohm (table {z_ln_table}), ratio {} (table {ratio_table})",
                i_ln / i_ll
            ),
        );
        if (xr - 1.5_f64).abs() < 1e-12 {
            verdict(
                "o1/b2b/example-at-xr-1.5",
                (i_ln - 8_015.0).abs() < 0.5,
                &format!("I_LN {i_ln} A, App. B.2b's example 8,015 A"),
            );
        }
        // The wrong method (the full winding's impedance for a 120 V fault)
        // gives 120 / 0.04608 = 2,604 A: the model is 2 x ratio times it.
        let wrong = V_HALF / (0.02 * 240.0 * 240.0 / S_B2B);
        verdict(
            &format!("{case}/full-winding-contrast"),
            rel(i_ln / wrong, 2.0 * i_ln / i_ll) < 1e-12 && i_ln / wrong > 2.7,
            &format!("I_LN / I_wrong = {} (I_wrong {wrong} A)", i_ln / wrong),
        );
    }
}

#[test]
fn unequal_halves_give_unequal_line_to_neutral_faults() {
    // One half at X x 0.90 and the other at X x 1.20 (the sketch's two
    // halves of one unit): L1-N and L2-N each follow their own pair.
    let case = "o1/b2b/unequal-halves";
    let (r, x) = full_rx(1.5);
    let unit = centre_tapped(r, x, (1.0, 0.9), (1.0, 1.2));
    let i1 = fault_amps(case, &unit, V_H, "L1N");
    let i2 = fault_amps(case, &unit, V_H, "L2N");
    let base = 0.01 * V_HALF * V_HALF / S_B2B;
    let c1 = V_HALF / (C64::new(r, 0.9 * x).abs() * base);
    let c2 = V_HALF / (C64::new(r, 1.2 * x).abs() * base);
    verdict(
        case,
        rel(i1, c1) < 1e-12 && rel(i2, c2) < 1e-12 && i1 > i2 * 1.2,
        &format!("L1-N {i1} A (closed {c1}), L2-N {i2} A (closed {c2})"),
    );
}

#[test]
fn half_winding_factors_one_and_nine_tenths_reproduce_the_maximum_duty_values() {
    // X-dominant, R = 0: Z_LN = 0.225 Z_full in ohms, so I_LN / I_LL = 2.22.
    let case = "o1/b2b/factors-1.0-0.90";
    let unit = centre_tapped(0.0, 2.0, (1.0, 0.9), (1.0, 0.9));
    let i_ll = fault_amps(case, &unit, V_H, "L1L2");
    let i_ln = fault_amps(case, &unit, V_H, "L1N");
    verdict(
        &format!("{case}/nameplate"),
        rel(i_ln / i_ll, 2.0 / 0.9) < 1e-12 && (i_ln - 11_574.0).abs() < 0.5,
        &format!(
            "I_LN {i_ln} A (App. B.2b 11,574), ratio {} (2 / 0.9)",
            i_ln / i_ll
        ),
    );
    // The corner FE compiles: %Z at its -10 % end (2.0 x 0.90) and the
    // primary at 1.05 pu. App. B.2b: I_LL 6,076 A, I_LN 13,503 A.
    let corner = centre_tapped(0.0, 2.0 * 0.9, (1.0, 0.9), (1.0, 0.9));
    let i_ll = fault_amps(case, &corner, 1.05 * V_H, "L1L2");
    let i_ln = fault_amps(case, &corner, 1.05 * V_H, "L1N");
    let ll_closed = 1.05 * 240.0 / (0.90 * 0.04608);
    let ln_closed = 1.05 * 120.0 / (0.90 * 0.225 * 0.04608);
    verdict(
        &format!("{case}/corner"),
        rel(i_ll, ll_closed) < 1e-12
            && rel(i_ln, ln_closed) < 1e-12
            && (i_ll - 6_076.0).abs() < 0.5
            && (i_ln - 13_503.0).abs() < 0.5,
        &format!("I_LL {i_ll} A (6,076), I_LN {i_ln} A (13,503)"),
    );
}

#[test]
fn passivity_of_the_half_winding_sets() {
    let (r, x) = full_rx(3.0);
    // 1.0/0.90 on both halves: Im(Zb) = [[0.9, 1.1], [1.1, 0.9]] X (per unit
    // of the full winding), eigenvalues -0.2 X and 2.0 X; Re(Zb) = [[R, R],
    // [R, R]], singular. The half-to-half pair is -0.4 X.
    let gym = centre_tapped(r, x, (1.0, 0.9), (1.0, 0.9));
    let p = gym.passivity("t1").expect("a well-formed unit");
    let xpu = x / 100.0;
    let failing = p.failing();
    verdict(
        "passivity/factors-1.0-0.90",
        !p.passive()
            && matches!(failing, Some((SplitPart::Reactance, _)))
            && rel(p.reactance.min_eigenvalue, -0.2 * xpu) < 1e-9
            && p.resistance.passes()
            && p.resistance.min_eigenvalue.abs() <= p.resistance.tolerance
            && p.negative_pairs.len() == 1
            && p.negative_pairs[0].windings == ["X1X2".to_string(), "X2X3".to_string()]
            && p.negative_pairs[0].part == SplitPart::Reactance
            && rel(p.negative_pairs[0].value_pu, -0.4 * xpu) < 1e-9,
        &format!("{p:?}"),
    );
    let p2p = centre_tapped(r, x, (1.5, 1.2), (1.5, 1.2));
    let q = p2p.passivity("t1").expect("a well-formed unit");
    verdict(
        "passivity/point-to-point",
        q.passive() && q.negative_pairs.is_empty() && q.reactance.min_eigenvalue > 0.0,
        &format!("{q:?}"),
    );
    // Bifilar halves (1.0/1.0) sit on the boundary: Z_ab = 0, passive.
    let bifilar = centre_tapped(r, x, (1.0, 1.0), (1.0, 1.0));
    let b = bifilar.passivity("t1").expect("a well-formed unit");
    verdict(
        "passivity/bifilar-boundary",
        b.passive() && b.negative_pairs.is_empty(),
        &format!("{b:?}"),
    );
}

const CONTROLS: NonlinearControls = NonlinearControls {
    voltage_tol_v: 1e-9,
    power_tol_va: 1e-6,
    fixed_point_max_iterations: 200,
    anderson_depth: 3,
    newton_max_iterations: 30,
};

#[test]
fn a_non_passive_unit_is_refused_where_every_winding_is_loaded() {
    let (r, x) = full_rx(3.0);
    let loaded = |unit: CoupledUnit| {
        spec(
            &["gnd", "H1", "X1", "X3"],
            vec![
                source("utility", "H1", V_H),
                el("t1", ElementKind::CoupledUnit(unit)),
                el(
                    "load",
                    ElementKind::ZipLoad {
                        a: "X1".into(),
                        b: "X3".into(),
                        v_ref_v: 240.0,
                        s_ref_va: C64::new(5_000.0, 1_000.0),
                        zip_p: [0.0, 0.0, 1.0],
                        zip_q: [0.0, 0.0, 1.0],
                        v_min_v: 120.0,
                    },
                ),
            ],
        )
    };
    let gym = loaded(centre_tapped(r, x, (1.0, 0.9), (1.0, 0.9)));
    let refused = |e: &AcNetError| {
        matches!(e, AcNetError::NonPassiveLeakage {
                element, part: SplitPart::Reactance, negative_pairs, ..
            } if element == "t1"
                && negative_pairs == &[["X1X2".to_string(), "X2X3".to_string()]])
    };
    let nl = with_cx(|cx| solve_nonlinear(&gym, &CONTROLS, cx));
    verdict(
        "passivity/nonlinear-refuses",
        nl.as_ref().err().is_some_and(refused),
        &format!("{:?}", nl.as_ref().err()),
    );
    let trace = ContinuationControls {
        initial_step: 0.05,
        min_step: 1e-9,
        max_step: 0.2,
        max_steps: 500,
        nose_load_factor_tol: 1e-11,
    };
    let ct = with_cx(|cx| trace_load_family(&gym, &CONTROLS, &trace, cx));
    verdict(
        "passivity/continuation-refuses",
        ct.as_ref().err().is_some_and(refused),
        &format!("{:?}", ct.as_ref().err()),
    );
    // The same load on a passive (point-to-point) unit solves.
    let p2p = loaded(centre_tapped(r, x, (1.5, 1.2), (1.5, 1.2)));
    let ok = with_cx(|cx| solve_nonlinear(&p2p, &CONTROLS, cx));
    verdict(
        "passivity/passive-unit-solves-nonlinear",
        ok.is_ok(),
        &format!("{:?}", ok.err()),
    );
}

/// A three-winding unit with taps, magnetizing and unequal pairs.
fn three_winding(s_test: f64, pct_scale: f64) -> CoupledUnit {
    let p = |a: &str, b: &str, r: f64, x: f64| LeakagePair {
        base: TestBase {
            s_va: s_test,
            taps: [1.0, 1.025],
            reference_temperature_c: 75.0,
        },
        ..pair(a, b, r * pct_scale, x * pct_scale, s_test)
    };
    let hl = p("H", "L", 0.8, 5.5);
    let mut ht = p("H", "T", 1.1, 7.0);
    ht.base.taps = [1.0, 1.0];
    let mut lt = p("L", "T", 0.6, 3.2);
    lt.base.taps = [1.025, 1.0];
    CoupledUnit {
        s_rated_va: 500_000.0,
        windings: vec![
            winding("H", "HA", "gnd", 13_800.0, 1.0),
            winding("L", "LA", "gnd", 480.0, 1.025),
            winding("T", "TA", "TB", 240.0, 1.0),
        ],
        leakage: vec![hl, ht, lt],
        magnetizing: Some(Magnetizing {
            winding: "H".into(),
            g_pct: 0.2,
            b_pct: 1.1,
        }),
    }
}

fn three_winding_net(unit: CoupledUnit) -> NetworkSpec {
    spec(
        &["gnd", "HA", "LA", "TA", "TB"],
        vec![
            source("utility", "HA", 13_800.0),
            el("t1", ElementKind::CoupledUnit(unit)),
            el(
                "load-l",
                ElementKind::Impedance {
                    a: "LA".into(),
                    b: "gnd".into(),
                    z: C64::new(0.9, 0.3),
                },
            ),
            el(
                "load-t",
                ElementKind::Impedance {
                    a: "TA".into(),
                    b: "TB".into(),
                    z: C64::new(1.2, 0.5),
                },
            ),
            tie("bond-t", "TB", "gnd"),
        ],
    )
}

#[test]
fn the_stamp_is_exactly_symmetric_and_converts_bases_exactly() {
    let net = three_winding_net(three_winding(500_000.0, 1.0));
    let asm = assemble(&net).expect("assembles");
    let n = asm.unknowns();
    let y = asm.matrix();
    let asym = (0..n)
        .flat_map(|r| (0..n).map(move |c| (r, c)))
        .filter(|&(r, c)| y[r * n + c] != y[c * n + r])
        .count();
    let report = solved("stamp/symmetry", &net);
    verdict(
        "stamp/exact-symmetry",
        asym == 0
            && matches!(report.symmetry, Symmetry::ComplexSymmetric { max_asym_rel }
                if max_asym_rel == 0.0),
        &format!("{asym} asymmetric entries, {:?}", report.symmetry),
    );
    // The same unit's %Z measured on twice the apparent power: every
    // stamped bit and every reported voltage is the same.
    let doubled = solved(
        "stamp/base",
        &three_winding_net(three_winding(1_000_000.0, 2.0)),
    );
    let same = report
        .node_voltages
        .iter()
        .zip(&doubled.node_voltages)
        .all(|(a, b)| {
            a.voltage.re.to_bits() == b.voltage.re.to_bits()
                && a.voltage.im.to_bits() == b.voltage.im.to_bits()
        });
    verdict(
        "stamp/exact-base-conversion",
        same,
        &format!("{:?} vs {:?}", report.node_voltages, doubled.node_voltages),
    );
    // Ampere-turn balance with the magnetizing current: per unit on each
    // winding's own voltage, sum_k I_k V_k = (magnetizing current) V_H.
    let i = currents("stamp/ampere-turns", &report, "t1");
    let v_h = voltage(&report, "HA");
    let y_m = C64::new(0.2, -1.1).scale(0.01 * 500_000.0 / (13_800.0 * 13_800.0));
    let balance = i[0].scale(13_800.0) + i[2].scale(480.0 * 1.025) + i[4].scale(240.0);
    let magnetizing = (v_h * y_m).scale(13_800.0);
    let galvanic = (0..3).all(|k| (i[2 * k] + i[2 * k + 1]).abs() < 1e-9 * i[2 * k].abs().max(1.0));
    verdict(
        "stamp/ampere-turn-balance",
        (balance - magnetizing).abs() < 1e-9 * (i[0].abs() * 13_800.0) && galvanic,
        &format!("sum I_k V_k = {balance:?}, magnetizing {magnetizing:?}, currents {i:?}"),
    );
}

#[test]
fn taps_and_the_magnetizing_branch_follow_their_closed_forms() {
    // Secondary at tap 1.025 with its pair measured there: the open
    // secondary sits at 240 x 1.025 V; the primary draws only the
    // magnetizing current S (g - j b) / (100 V).
    let unit = CoupledUnit {
        s_rated_va: S_B2B,
        windings: vec![
            winding("H", "H1", "gnd", V_H, 1.0),
            winding("X", "X1", "gnd", 240.0, 1.025),
        ],
        leakage: vec![LeakagePair {
            base: TestBase {
                s_va: S_B2B,
                taps: [1.0, 1.025],
                reference_temperature_c: 85.0,
            },
            ..pair("H", "X", 0.6, 1.9, S_B2B)
        }],
        magnetizing: Some(Magnetizing {
            winding: "H".into(),
            g_pct: 0.3,
            b_pct: 1.4,
        }),
    };
    let net = spec(
        &["gnd", "H1", "X1"],
        vec![
            source("utility", "H1", V_H),
            el("t1", ElementKind::CoupledUnit(unit.clone())),
        ],
    );
    let r = solved("taps/open", &net);
    let v2 = voltage(&r, "X1");
    let i_h = currents("taps/open", &r, "t1")[0];
    let expected = C64::new(0.3, -1.4).scale(S_B2B / (100.0 * V_H));
    verdict(
        "taps/open-secondary-at-tap",
        (v2 - C64::new(246.0, 0.0)).abs() < 1e-9,
        &format!("V_X1 = {v2:?}, expected 246 V"),
    );
    verdict(
        "magnetizing/open-circuit-current",
        (i_h - expected).abs() < 1e-12 * expected.abs(),
        &format!("I_H = {i_h:?}, closed form {expected:?}"),
    );
    // The same pair measured at the rated tap: refused, naming both taps.
    let mut off = unit;
    off.leakage[0].base.taps = [1.0, 1.0];
    let net = spec(
        &["gnd", "H1", "X1"],
        vec![
            source("utility", "H1", V_H),
            el("t1", ElementKind::CoupledUnit(off)),
        ],
    );
    let e = with_cx(|cx| solve(&net, cx)).err();
    verdict(
        "taps/off-test-tap-refused",
        matches!(&e, Some(AcNetError::LeakageOffTestTap { element, windings, operating, test })
            if element == "t1" && windings == &["H".to_string(), "X".to_string()]
                && operating == &[1.0, 1.025] && test == &[1.0, 1.0]),
        &format!("{e:?}"),
    );
}

#[test]
fn a_secondary_with_no_path_to_the_reference_is_a_floating_island() {
    // The windings couple magnetically: a secondary grounded nowhere has no
    // common-mode voltage, a typed refusal and not a solver error.
    let unit = CoupledUnit {
        s_rated_va: S_B2B,
        windings: vec![
            winding("H", "H1", "gnd", V_H, 1.0),
            winding("X", "X1", "X2", 240.0, 1.0),
        ],
        leakage: vec![pair("H", "X", 0.6, 1.9, S_B2B)],
        magnetizing: None,
    };
    let net = spec(
        &["gnd", "H1", "X1", "X2"],
        vec![
            source("utility", "H1", V_H),
            el("t1", ElementKind::CoupledUnit(unit)),
        ],
    );
    let e = with_cx(|cx| solve(&net, cx)).err();
    verdict(
        "topology/floating-secondary",
        matches!(&e, Some(AcNetError::FloatingIsland { nodes })
            if nodes == &["X1".to_string(), "X2".to_string()]),
        &format!("{e:?}"),
    );
}

#[test]
fn x_over_r_and_the_peak_factor_through_a_unit() {
    let (r, x) = full_rx(3.0);
    let two = |magnetizing: Option<Magnetizing>| {
        spec(
            &["gnd", "H1", "X1"],
            vec![
                source("utility", "H1", V_H),
                el(
                    "t1",
                    ElementKind::CoupledUnit(CoupledUnit {
                        s_rated_va: S_B2B,
                        windings: vec![
                            winding("H", "H1", "gnd", V_H, 1.0),
                            winding("X", "X1", "gnd", 240.0, 1.0),
                        ],
                        leakage: vec![pair("H", "X", r, x, S_B2B)],
                        magnetizing,
                    }),
                ),
            ],
        )
    };
    let at = DrivingPoint::ToReference("X1".into());
    let p = with_cx(|cx| peak_equivalent_xr(&two(None), &at, cx)).expect("computes");
    let complex = p.xr.complex_thevenin.as_ref().ok().copied();
    let separate = p.xr.separate_rx.as_ref().ok().map(|s| s.x_over_r);
    verdict(
        "xr/two-winding-unit",
        complex.is_some_and(|v| rel(v, 3.0) < 1e-12)
            && separate.is_some_and(|v| rel(v, 3.0) < 1e-12)
            && p.label == PeakLabel::ExactSingleRl,
        &format!(
            "complex {complex:?}, separate {separate:?}, label {:?}",
            p.label
        ),
    );
    let m = with_cx(|cx| {
        peak_equivalent_xr(
            &two(Some(Magnetizing {
                winding: "X".into(),
                g_pct: 0.3,
                b_pct: 1.4,
            })),
            &at,
            cx,
        )
    })
    .expect("computes");
    verdict(
        "peak/magnetizing-is-a-shunt",
        m.label
            == PeakLabel::EstimateSingleRlEquivalent(EstimateReason::ShuntAdmittance {
                element: "t1".into(),
            }),
        &format!("{:?}", m.label),
    );
    // The magnetizing branch on the faulted side: in the complex Thevenin
    // ratio, out of the separate one (bit for bit the unit without it).
    let m_complex = m.xr.complex_thevenin.as_ref().ok().copied();
    let m_separate = m.xr.separate_rx.as_ref().ok().map(|s| s.x_over_r);
    verdict(
        "xr/magnetizing-in-complex-out-of-separate",
        m_complex.is_some_and(|v| (v - 3.0).abs() > 1e-6)
            && m_separate.map(f64::to_bits) == separate.map(f64::to_bits),
        &format!("complex {m_complex:?}, separate {m_separate:?} (without: {separate:?})"),
    );
    // Pairs with different X/R make several ratios, both named by the unit.
    let mut three = three_winding(500_000.0, 1.0);
    three.magnetizing = None;
    let bare = spec(
        &["gnd", "HA", "LA", "TA", "TB"],
        vec![
            source("utility", "HA", 13_800.0),
            el("t1", ElementKind::CoupledUnit(three)),
            tie("bond-t", "TB", "gnd"),
        ],
    );
    let q = with_cx(|cx| peak_equivalent_xr(&bare, &DrivingPoint::ToReference("LA".into()), cx))
        .expect("computes");
    verdict(
        "peak/several-ratios-across-pairs",
        q.label
            == PeakLabel::EstimateSingleRlEquivalent(EstimateReason::SeveralRatios {
                first: "t1".into(),
                second: "t1".into(),
            }),
        &format!("{:?}", q.label),
    );
}

#[test]
fn a_singular_kept_part_is_not_separable() {
    let (r, x) = full_rx(3.0);
    // The 1.0/0.90 halves: the R network's leakage is singular (the
    // half-to-half pair has R = 0), so the separate X/R is not_separable,
    // naming the unit. A unit with zero R is not separable either.
    let not_separable = |s: &NetworkSpec, node: &str| {
        let r = with_cx(|cx| x_over_r(s, &DrivingPoint::ToReference(node.into()), cx))
            .expect("computes");
        matches!(&r.separate_rx, Err(u) if u.part == SplitPart::Resistance
            && u.cause == SplitCause::NotSeparable
            && u.culprit == SplitCulprit::Element("t1".into()))
    };
    let gym = spec(
        &["gnd", "H1", "X1", "X3"],
        vec![
            source("utility", "H1", V_H),
            el(
                "t1",
                ElementKind::CoupledUnit(centre_tapped(r, x, (1.0, 0.9), (1.0, 0.9))),
            ),
            el(
                "load",
                ElementKind::Impedance {
                    a: "X3".into(),
                    b: "gnd".into(),
                    z: C64::new(2.0, 0.0),
                },
            ),
        ],
    );
    let lossless = spec(
        &["gnd", "H1", "X1"],
        vec![
            source("utility", "H1", V_H),
            el(
                "t1",
                ElementKind::CoupledUnit(CoupledUnit {
                    s_rated_va: S_B2B,
                    windings: vec![
                        winding("H", "H1", "gnd", V_H, 1.0),
                        winding("X", "X1", "gnd", 240.0, 1.0),
                    ],
                    leakage: vec![pair("H", "X", 0.0, 2.0, S_B2B)],
                    magnetizing: None,
                }),
            ),
        ],
    );
    verdict(
        "xr/not-separable",
        not_separable(&gym, "X1") && not_separable(&lossless, "X1"),
        "the 1.0/0.90 unit and the zero-R unit",
    );
}

fn refusal(unit: CoupledUnit) -> Option<AcNetError> {
    let net = spec(
        &["gnd", "H1", "X1", "X3"],
        vec![
            source("utility", "H1", V_H),
            el("t1", ElementKind::CoupledUnit(unit)),
            tie("bond", "X3", "gnd"),
        ],
    );
    with_cx(|cx| solve(&net, cx)).err()
}

/// Whether a refusal is the one a malformed unit must get.
type Expect = Box<dyn Fn(Option<&AcNetError>) -> bool>;

/// `BadCoupledUnit` on `t1` with `want` in its reason.
fn bad_reason(e: Option<&AcNetError>, want: &str) -> bool {
    matches!(e, Some(AcNetError::BadCoupledUnit { element, reason, .. })
        if element == "t1" && reason.contains(want))
}

#[test]
#[allow(clippy::too_many_lines)] // One planted negative per refusal.
fn malformed_units_are_refused_with_typed_errors() {
    let (r, x) = full_rx(3.0);
    let good = || centre_tapped(r, x, (1.5, 1.2), (1.5, 1.2));
    let mut cases: Vec<(&str, CoupledUnit, Expect)> = Vec::new();
    let mut u = good();
    u.windings.truncate(1);
    u.leakage.clear();
    cases.push((
        "one-winding",
        u,
        Box::new(move |e| bad_reason(e, "at least two windings")),
    ));
    let mut u = good();
    u.windings[2].id = "X1X2".into();
    cases.push((
        "duplicate-winding",
        u,
        Box::new(move |e| bad_reason(e, "declared twice")),
    ));
    let mut u = good();
    u.windings[1].neg = "X1".into();
    cases.push((
        "winding-shorted",
        u,
        Box::new(move |e| bad_reason(e, "same node")),
    ));
    let mut u = good();
    u.windings[1].v_rated_v = 0.0;
    cases.push((
        "zero-voltage",
        u,
        Box::new(move |e| bad_reason(e, "v_rated_v")),
    ));
    let mut u = good();
    u.windings[1].tap = -1.0;
    cases.push(("negative-tap", u, Box::new(move |e| bad_reason(e, "tap"))));
    let mut u = good();
    u.leakage.pop();
    cases.push((
        "missing-pair",
        u,
        Box::new(|e| {
            matches!(e, Some(AcNetError::BadCoupledUnit { reason, windings, .. })
                if reason.contains("no leakage entry")
                    && windings == &["X1X2".to_string(), "X2X3".to_string()])
        }),
    ));
    let mut u = good();
    u.leakage[2].windings = ["X2X3".into(), "H".into()];
    cases.push((
        "duplicate-pair",
        u,
        Box::new(move |e| bad_reason(e, "two leakage entries")),
    ));
    let mut u = good();
    u.leakage[2].windings = ["X1X2".into(), "X1X2".into()];
    cases.push((
        "self-pair",
        u,
        Box::new(move |e| bad_reason(e, "one winding twice")),
    ));
    let mut u = good();
    u.leakage[2].windings = ["X1X2".into(), "Y".into()];
    cases.push((
        "unknown-winding",
        u,
        Box::new(move |e| bad_reason(e, "does not have")),
    ));
    let mut u = good();
    u.leakage[0].x_pct = f64::NAN;
    cases.push((
        "non-finite-z",
        u,
        Box::new(|e| matches!(e, Some(AcNetError::NonFinite { element, .. }) if element == "t1")),
    ));
    let mut u = good();
    u.leakage[0].base.s_va = 0.0;
    cases.push((
        "zero-test-power",
        u,
        Box::new(move |e| bad_reason(e, "base.s_va")),
    ));
    let mut u = good();
    u.leakage[0].r_pct = 0.0;
    u.leakage[0].x_pct = 0.0;
    u.leakage[1].r_pct = 0.0;
    u.leakage[1].x_pct = 0.0;
    u.leakage[2].r_pct = 0.0;
    u.leakage[2].x_pct = 0.0;
    cases.push((
        "zero-leakage",
        u,
        Box::new(|e| matches!(e, Some(AcNetError::SingularLeakage { element }) if element == "t1")),
    ));
    let mut u = good();
    u.magnetizing = Some(Magnetizing {
        winding: "Q".into(),
        g_pct: 0.1,
        b_pct: 1.0,
    });
    cases.push((
        "magnetizing-unknown-winding",
        u,
        Box::new(move |e| bad_reason(e, "magnetizing branch names")),
    ));
    let mut u = good();
    u.magnetizing = Some(Magnetizing {
        winding: "H".into(),
        g_pct: -0.1,
        b_pct: 1.0,
    });
    cases.push((
        "magnetizing-negative",
        u,
        Box::new(move |e| bad_reason(e, "non-negative")),
    ));
    let mut u = good();
    u.windings[1].pos = "nowhere".into();
    cases.push((
        "unknown-node",
        u,
        Box::new(|e| {
            matches!(e, Some(AcNetError::UnknownNode { element, node })
                if element == "t1" && node == "nowhere")
        }),
    ));
    let mut u = good();
    u.windings = (0..17)
        .map(|k| winding(&format!("w{k}"), "H1", "gnd", 100.0, 1.0))
        .collect();
    cases.push((
        "too-many-windings",
        u,
        Box::new(|e| {
            matches!(
                e,
                Some(AcNetError::TooLarge {
                    count: 17,
                    limit: 16,
                    ..
                })
            )
        }),
    ));
    for (name, unit, ok) in cases {
        let e = refusal(unit);
        verdict(&format!("refuse/{name}"), ok(e.as_ref()), &format!("{e:?}"));
        let text = e.map(|e| e.to_string()).unwrap_or_default();
        let lower = text.to_lowercase();
        let barred = [
            "verified",
            "compliant",
            "certified",
            "guaranteed",
            "safe",
            "complete",
        ];
        verdict(
            &format!("refuse/{name}/no-claim-words"),
            !barred.iter().any(|w| lower.contains(w)),
            &text,
        );
    }
}
