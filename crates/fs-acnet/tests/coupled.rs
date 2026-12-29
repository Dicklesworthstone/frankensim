//! fs-acnet's general multi-winding coupled unit (B-W1-ACNET-03 slices 1,
//! 2 and 3). One JSONL verdict per case.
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
//! - Gauge islands: an ungrounded secondary solved relative to its first
//!   node, exact for differences and currents (closed forms, the
//!   constraint-stamped cross-check); quantities against the reference or
//!   across the island's boundary refused; a unit linked to nothing
//!   energized solved as two isolated islands at zero.
//! - Three-phase banks: FE App. B.1 on a Dyn1 bank (41,837 / 45,229 /
//!   47,491 A in the C57.12.00 regime, 46,486 / 48,810 A in UL 1561's,
//!   52,450 / 55,842 / 58,634 A with the motor group; L-G = three-phase);
//!   the phase displacement of every admitted clock number and connection
//!   pair, and the parity refusals; the documented Dyn1/YNd1 windings; an
//!   ungrounded delta's three-phase fault and its refused ground fault; the
//!   core-type rules; malformed banks; zero sequence blocked by a delta
//!   (voltage and current) and passed by a grounded wye pair.
//! - The centre-tapped builder: its factors form against the explicit model
//!   bit for bit and against the nameplate, App. B.2b's duty values through
//!   it, declared halves on their own test bases, the
//!   `half_winding_impedance` refusal and malformed units.
//! - The test-base echo of each stamped pair, and the resistance-temperature
//!   domain predicate on every report of a network with a coupled unit.
//!
//! No-claim boundary: the stamp of the declared pairwise `%Z` at one
//! frequency. Nothing here chooses half-winding factors, tolerance corners
//! or prefault levels (FE's policy), and resistance is used at its stated
//! reference temperature.

// Exact comparisons are the point where they appear: taps are discrete
// settings, and the stamp's symmetry and base conversion are bitwise.
#![allow(clippy::float_cmp)]

use fs_acnet::{
    AcNetError, BankSide, COUPLED_UNIT_PREDICATE, CentreTappedUnit, Connection,
    ContinuationControls, CoreType, CoupledUnit, DrivingPoint, Element, ElementCurrents,
    ElementKind, EstimateReason, FIVE_LIMB_NOTE, FaultBranch, GaugeIsland, HalfFactors, HalfPair,
    HalfWinding, IslandLink, LeakagePair, Magnetizing, NetworkReport, NetworkSpec,
    NonlinearControls, PeakLabel, PhasorConvention, SHELL_NOTE, SplitCause, SplitCulprit,
    SplitPart, Symmetry, TerminalCurrent, TestBase, ThreePhaseBank, Winding, assemble, factor,
    peak_equivalent_xr, solve, solve_nonlinear, trace_load_family, x_over_r,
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

/// A 25 kVA, 7,200/240 V unit whose secondary is grounded nowhere, feeding a
/// rated-power resistive load between X1 and X2.
fn ungrounded_secondary(extra: Vec<Element>) -> NetworkSpec {
    let unit = CoupledUnit {
        s_rated_va: S_B2B,
        windings: vec![
            winding("H", "H1", "gnd", V_H, 1.0),
            winding("X", "X1", "X2", 240.0, 1.0),
        ],
        leakage: vec![pair("H", "X", 0.6, 1.9, S_B2B)],
        magnetizing: None,
    };
    let mut elements = vec![
        source("utility", "H1", V_H),
        el("t1", ElementKind::CoupledUnit(unit)),
        el(
            "load",
            ElementKind::Impedance {
                a: "X1".into(),
                b: "X2".into(),
                z: C64::new(LOAD_OHM, 0.0),
            },
        ),
    ];
    elements.extend(extra);
    spec(&["gnd", "H1", "X1", "X2"], elements)
}

/// The rated load of the 25 kVA unit at 240 V.
const LOAD_OHM: f64 = 240.0 * 240.0 / S_B2B;

/// The unit's leakage referred to its 240 V winding, in ohms.
fn leak_ohm() -> C64 {
    C64::new(0.6, 1.9).scale(0.01 * 240.0 * 240.0 / S_B2B)
}

#[test]
fn an_ungrounded_secondary_is_solved_relative_to_its_gauge_node() {
    // The windings couple magnetically, which fixes no common-mode voltage.
    // The secondary is held at its first node by name (X1 = 0 V), which is
    // exact for its voltage difference and every current.
    let net = ungrounded_secondary(Vec::new());
    let r = solved("gauge/solve", &net);
    let island = r.gauge_islands.first();
    verdict(
        "gauge/island",
        r.gauge_islands.len() == 1
            && island.is_some_and(|g| g.gauge == "X1" && g.nodes == ["X1", "X2"]),
        &format!("{:?}", r.gauge_islands),
    );
    // Its domain says so too: windings feed the island and ground nothing.
    let says = |word: &str| r.domain.predicates.contains(&word);
    verdict(
        "gauge/predicate",
        says("topology.floating_island_gauge_fixed") && !says("topology.no_floating_island"),
        &format!("{:?}", r.domain.predicates),
    );
    let i_load = currents("gauge/load", &r, "load")[0];
    let closed = C64::new(240.0, 0.0) / (leak_ohm() + C64::new(LOAD_OHM, 0.0));
    let v_x1 = voltage(&r, "X1");
    let v_x2 = voltage(&r, "X2");
    verdict(
        "gauge/load-current",
        (i_load - closed).abs() <= 1e-12 * closed.abs()
            && v_x1 == C64::ZERO
            && ((v_x1 - v_x2) - closed.scale(LOAD_OHM)).abs() <= 1e-12 * 240.0,
        &format!("I {i_load:?} closed form {closed:?}, X1 {v_x1:?}, X2 {v_x2:?}"),
    );
    verdict(
        "gauge/residual",
        r.residuals.kcl_relative < 1e-12,
        &format!("{:?}", r.residuals),
    );
    // The constraint-stamped formulation holds the same gauge node.
    let stamped = with_cx(|cx| fs_acnet::solve_constraint_stamped(&net, cx));
    let same = stamped.as_ref().is_ok_and(|s| {
        s.gauge_islands == r.gauge_islands
            && s.node_voltages
                .iter()
                .zip(&r.node_voltages)
                .all(|(a, b)| a.node == b.node && (a.voltage - b.voltage).abs() <= 1e-9 * V_H)
    });
    verdict("gauge/constraint-stamped", same, &format!("{stamped:?}"));
}

#[test]
fn quantities_against_the_reference_on_a_gauge_island_are_refused() {
    let net = ungrounded_secondary(Vec::new());
    let common = |e: Option<&AcNetError>, node: &str| matches!(e, Some(AcNetError::IslandCommonMode { node: n, gauge }) if n == node && gauge == "X1");
    let factored = with_cx(|cx| factor(&net, cx));
    let Ok(factored) = factored else {
        verdict("gauge/factor", false, &format!("{factored:?}"));
        return;
    };
    for node in ["X1", "X2"] {
        let th = with_cx(|cx| factored.thevenin(&[node.to_string()], cx));
        verdict(
            &format!("gauge/thevenin-{node}"),
            common(th.as_ref().err(), node),
            &format!("{th:?}"),
        );
    }
    // A ground fault on the ungrounded secondary, and one across its
    // boundary to the primary, would be returned by the gauge.
    for (name, from, to) in [("to-reference", "X2", "gnd"), ("to-primary", "X1", "H1")] {
        let f = with_cx(|cx| {
            factored.fault(
                &[FaultBranch {
                    id: "f".into(),
                    from: from.into(),
                    to: to.into(),
                    z_ohm: C64::ZERO,
                }],
                cx,
            )
        });
        verdict(
            &format!("gauge/fault-{name}"),
            common(f.as_ref().err(), from),
            &format!("{f:?}"),
        );
    }
    let xr = with_cx(|cx| x_over_r(&net, &DrivingPoint::ToReference("X2".into()), cx));
    verdict(
        "gauge/xr-to-reference",
        common(xr.as_ref().err(), "X2"),
        &format!("{xr:?}"),
    );
    // A current source from the reference into the island has no return.
    let driven = ungrounded_secondary(vec![el(
        "inject",
        ElementKind::CurrentSource {
            from: "gnd".into(),
            to: "X2".into(),
            current: C64::new(1.0, 0.0),
        },
    )]);
    let e = with_cx(|cx| solve(&driven, cx)).err();
    verdict(
        "gauge/current-source-across",
        common(e.as_ref(), "X2"),
        &format!("{e:?}"),
    );
    let text = e.map(|e| e.to_string()).unwrap_or_default();
    let lower = text.to_lowercase();
    verdict(
        "gauge/no-claim-words",
        ![
            "verified",
            "compliant",
            "certified",
            "guaranteed",
            "safe",
            "complete",
        ]
        .iter()
        .any(|w| lower.contains(w)),
        &text,
    );
}

#[test]
fn differential_quantities_inside_a_gauge_island_are_exact() {
    let net = ungrounded_secondary(Vec::new());
    // Driving point across X1-X2 with the source shorted: the referred
    // leakage in parallel with the load.
    let xr = with_cx(|cx| x_over_r(&net, &DrivingPoint::Between("X1".into(), "X2".into()), cx));
    let load = C64::new(LOAD_OHM, 0.0);
    let parallel = leak_ohm() * load / (leak_ohm() + load);
    verdict(
        "gauge/xr-between",
        xr.as_ref()
            .is_ok_and(|x| (x.z_ohm - parallel).abs() <= 1e-12 * parallel.abs()),
        &format!("{xr:?} closed form {parallel:?}"),
    );
    // A bolted fault across the secondary: 240 V over the referred leakage
    // (the load is shorted).
    let f = with_cx(|cx| {
        factor(&net, cx)?.fault(
            &[FaultBranch {
                id: "f".into(),
                from: "X1".into(),
                to: "X2".into(),
                z_ohm: C64::ZERO,
            }],
            cx,
        )
    });
    let closed = C64::new(240.0, 0.0) / leak_ohm();
    let i = f.as_ref().ok().and_then(|f| match f.terminals.first() {
        Some(t) => match t.current_into_fault {
            TerminalCurrent::Computed(i) => Some(i),
            TerminalCurrent::Indeterminate(_) => None,
        },
        None => None,
    });
    verdict(
        "gauge/fault-across",
        i.is_some_and(|i| (i - closed).abs() <= 1e-12 * closed.abs()),
        &format!("{i:?} closed form {closed:?} ({f:?})"),
    );
}

#[test]
fn a_unit_linked_to_nothing_energized_is_two_isolated_islands() {
    // Both windings float: magnetic coupling links the two sets to each
    // other but neither to a known voltage. Each winding is a galvanic set
    // of its own, gauge-fixed at its first node (H1, X1).
    let unit = |magnetizing: Option<Magnetizing>| CoupledUnit {
        s_rated_va: S_B2B,
        windings: vec![
            winding("H", "H1", "H2", V_H, 1.0),
            winding("X", "X1", "X2", 240.0, 1.0),
        ],
        leakage: vec![pair("H", "X", 0.6, 1.9, S_B2B)],
        magnetizing,
    };
    let net = |magnetizing| {
        spec(
            &["gnd", "H1", "H2", "X1", "X2"],
            vec![el("t1", ElementKind::CoupledUnit(unit(magnetizing)))],
        )
    };
    // With a magnetizing branch and no source anywhere, the state is
    // unique: every voltage and current exactly zero.
    let r = with_cx(|cx| {
        solve(
            &net(Some(Magnetizing {
                winding: "H".into(),
                g_pct: 0.2,
                b_pct: 1.1,
            })),
            cx,
        )
    });
    let island = |gauge: &str, nodes: [&str; 2]| GaugeIsland {
        gauge: gauge.into(),
        nodes: nodes.iter().map(|n| (*n).to_string()).collect(),
        link: IslandLink::Isolated,
    };
    verdict(
        "topology/de-energized-unit",
        r.as_ref().is_ok_and(|r| {
            r.gauge_islands == [island("H1", ["H1", "H2"]), island("X1", ["X1", "X2"])]
                && r.node_voltages.iter().all(|n| n.voltage == C64::ZERO)
                && r.elements.iter().all(|e| match &e.currents {
                    ElementCurrents::Computed(c) => c.iter().all(|i| *i == C64::ZERO),
                    ElementCurrents::Indeterminate(_) => false,
                })
        }),
        &format!("{r:?}"),
    );
    // Without one, leakage alone is rank one over the two gauged
    // windings: any pair of winding voltages in the turns ratio carries no
    // current, so the state is not unique. After gauge fixing that is rank
    // loss on H2 and X2 (plan §6.3.1 step 3), not lossless: no element
    // carries current in that mode, so none exchanges anything.
    let e = with_cx(|cx| solve(&net(None), cx)).err();
    verdict(
        "topology/de-energized-unit-without-magnetizing",
        matches!(&e, Some(AcNetError::NumericalRankLoss(r))
            if r.terminals == ["H2", "X2"] && !r.lossless_resonance_suspected),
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

// --- Three-phase banks (slice 2) -------------------------------------------

/// FE App. B.1's unit: 2,000 kVA, 480 V low side; the high side is 13.8 kV.
const S_B1: f64 = 2_000_000.0;
const V_LV: f64 = 480.0;
const V_HV: f64 = 13_800.0;

fn wye(neutral: &str) -> Connection {
    Connection::Wye {
        neutral: neutral.into(),
    }
}

fn side(prefix: &str, connection: Connection, v_line_v: f64) -> BankSide {
    BankSide {
        lines: [1, 2, 3].map(|k| format!("{prefix}{k}")),
        connection,
        v_line_v,
        tap: 1.0,
    }
}

/// A 2,000 kVA bank with a purely reactive `%Z` of `z_pct`.
fn bank(
    high: Connection,
    low: Connection,
    clock: u8,
    core: CoreType,
    z_pct: f64,
) -> ThreePhaseBank {
    ThreePhaseBank {
        s_rated_va: S_B1,
        high: side("H", high, V_HV),
        low: side("X", low, V_LV),
        clock,
        core,
        r_pct: 0.0,
        x_pct: z_pct,
        base: TestBase {
            s_va: S_B1,
            taps: [1.0, 1.0],
            reference_temperature_c: 85.0,
        },
        magnetizing: None,
    }
}

/// A bank `t`'s description refusal whose reason contains `want`.
fn bank_reason(e: Option<&AcNetError>, want: &str) -> bool {
    matches!(e, Some(AcNetError::BadCoupledUnit { element, reason, .. })
        if element == "t" && reason.contains(want))
}

/// `m` at `deg` degrees.
fn polar(m: f64, deg: f64) -> C64 {
    let r = deg.to_radians();
    C64::new(m * r.cos(), m * r.sin())
}

/// The bank `t` on an infinite bus at `pu` of the high side's rated
/// voltage (ideal positive-sequence sources H1-H3 to gnd), with the high
/// neutral `N` tied to gnd, the low neutral `n` tied to gnd when
/// `ground_low`, and `extra` elements.
fn bank_net(b: &ThreePhaseBank, pu: f64, ground_low: bool, extra: Vec<Element>) -> NetworkSpec {
    let mut nodes = vec!["gnd", "H1", "H2", "H3", "X1", "X2", "X3"];
    let mut elements: Vec<Element> = (0..3)
        .map(|k| {
            el(
                &format!("src.{k}"),
                ElementKind::IdealSource {
                    pos: format!("H{}", k + 1),
                    neg: "gnd".into(),
                    emf: polar(pu * V_HV / 3.0_f64.sqrt(), -120.0 * f64::from(k)),
                },
            )
        })
        .collect();
    if let Connection::Wye { neutral } = &b.high.connection {
        nodes.push("N");
        elements.push(tie("hn", neutral, "gnd"));
    }
    if let Connection::Wye { neutral } = &b.low.connection {
        nodes.push("n");
        if ground_low {
            elements.push(tie("xn", neutral, "gnd"));
        }
    }
    match b.elements("t") {
        Ok(cores) => elements.extend(cores.elements),
        Err(e) => verdict("bank/build", false, &format!("{e:?}")),
    }
    elements.extend(extra);
    spec(&nodes, elements)
}

/// The current into a bolted fault at its first terminal.
fn bolted(case: &str, net: &NetworkSpec, branches: &[(&str, &str)]) -> C64 {
    let branches: Vec<FaultBranch> = branches
        .iter()
        .enumerate()
        .map(|(k, (from, to))| FaultBranch {
            id: format!("f{k}"),
            from: (*from).into(),
            to: (*to).into(),
            z_ohm: C64::ZERO,
        })
        .collect();
    let f = with_cx(|cx| factor(net, cx)?.fault(&branches, cx));
    let Ok(Some(TerminalCurrent::Computed(i))) = f
        .as_ref()
        .map(|f| f.terminals.first().map(|t| t.current_into_fault))
    else {
        verdict(case, false, &format!("{f:?}"));
        unreachable!("a failing verdict panics")
    };
    i
}

#[test]
fn b1_dyn1_bank_on_an_infinite_bus_gives_the_appendix_values() {
    // FE App. B.1: I_FL = 2,000,000 / (sqrt 3 x 480) = 2,405.6 A over %Z,
    // a three-phase bolted fault at the low terminals. The corner factors
    // (%Z at the low end of its regime's tolerance, prefault at 1.05 pu)
    // are FE's policy; here they are inputs.
    let i_fl = S_B1 / (3.0_f64.sqrt() * V_LV);
    let three_phase = [("X1", "gnd"), ("X2", "gnd"), ("X3", "gnd")];
    let cases = [
        ("nameplate", 5.75, 1.0, 41_837.0),
        ("c57-low-z", 5.75 * 0.925, 1.0, 45_229.0),
        ("c57-corner", 5.75 * 0.925, 1.05, 47_491.0),
        ("ul1561-low-z", 5.75 * 0.90, 1.0, 46_486.0),
        ("ul1561-corner", 5.75 * 0.90, 1.05, 48_810.0),
    ];
    for (name, z_pct, pu, rounded) in cases {
        let b = bank(Connection::Delta, wye("n"), 1, CoreType::SinglePhase, z_pct);
        let net = bank_net(&b, pu, true, Vec::new());
        let i = bolted(name, &net, &three_phase).abs();
        let closed = pu * i_fl / (z_pct / 100.0);
        verdict(
            &format!("b1/{name}"),
            rel(i, closed) < 1e-9 && i.round() == rounded,
            &format!("I {i} A, closed form {closed} A, App. B.1 {rounded} A"),
        );
        // A bank of single-phase cores with a delta primary on an infinite
        // bus: the line-to-ground fault equals the three-phase fault.
        let lg = bolted(name, &net, &[("X1", "gnd")]).abs();
        verdict(
            &format!("b1/{name}/line-to-ground"),
            rel(lg, i) < 1e-9,
            &format!("L-G {lg} A, 3-phase {i} A"),
        );
    }
    // With a 1,500 kVA motor group, X''d = 0.17 pu on its own base, no-load
    // prefault (E'' = the prefault voltage), both impedances reactive.
    let z_motor = C64::new(0.0, 0.17 * V_LV * V_LV / 1_500_000.0);
    for (name, z_pct, pu, rounded) in [
        ("motors-nameplate", 5.75, 1.0, 52_450.0),
        ("motors-c57-low-z", 5.75 * 0.925, 1.0, 55_842.0),
        ("motors-c57-corner", 5.75 * 0.925, 1.05, 58_634.0),
    ] {
        let b = bank(Connection::Delta, wye("n"), 1, CoreType::SinglePhase, z_pct);
        let motors = (0..3)
            .map(|k| {
                el(
                    &format!("m.{k}"),
                    ElementKind::TheveninSource {
                        pos: format!("X{}", k + 1),
                        neg: "n".into(),
                        emf: polar(pu * V_LV / 3.0_f64.sqrt(), -120.0 * f64::from(k) - 30.0),
                        z: z_motor,
                    },
                )
            })
            .collect();
        let net = bank_net(&b, pu, true, motors);
        let i = bolted(name, &net, &three_phase).abs();
        let motor = pu * V_LV / 3.0_f64.sqrt() / z_motor.abs();
        let closed = pu * i_fl / (z_pct / 100.0) + motor;
        verdict(
            &format!("b1/{name}"),
            rel(i, closed) < 1e-9 && i.round() == rounded,
            &format!(
                "I {i} A (motor group {motor} A), closed form {closed} A, App. B.1 {rounded} A"
            ),
        );
    }
}

#[test]
fn every_clock_number_gives_its_phase_displacement() {
    // Open circuit on an infinite bus, the low side grounded nowhere (a
    // gauge island): its line-to-neutral (wye) or line-to-line (delta)
    // voltages at -120 p - 30 c (+30 for line-to-line) degrees, at rated
    // magnitude.
    let conns = [("Y", false), ("D", true)];
    let mut admitted = 0;
    for (hn, hd) in conns {
        for (ln, ld) in conns {
            for clock in 0..12_u8 {
                let high = if hd { Connection::Delta } else { wye("N") };
                let low = if ld { Connection::Delta } else { wye("n") };
                let b = bank(high, low, clock, CoreType::SinglePhase, 5.75);
                let case = format!("clock/{hn}{ln}{clock}");
                if (u8::from(hd) + u8::from(ld) + clock) % 2 == 1 {
                    let e = b.elements("t").err();
                    verdict(
                        &format!("{case}/parity-refused"),
                        bank_reason(e.as_ref(), "take an even clock number"),
                        &format!("{e:?}"),
                    );
                    continue;
                }
                admitted += 1;
                let r = solved(&case, &bank_net(&b, 1.0, false, Vec::new()));
                let c = f64::from(clock);
                let worst = [(0_usize, 0.0), (1, 1.0), (2, 2.0)]
                    .into_iter()
                    .map(|(p, pf)| {
                        let base = -120.0 * pf - 30.0 * c;
                        let x = |q: usize| voltage(&r, &format!("X{}", q % 3 + 1));
                        let (got, want) = if ld {
                            (x(p) - x(p + 1), polar(V_LV, base + 30.0))
                        } else {
                            (x(p) - voltage(&r, "n"), polar(V_LV / 3.0_f64.sqrt(), base))
                        };
                        (got - want).abs() / V_LV
                    })
                    .fold(0.0_f64, f64::max);
                let islands = &r.gauge_islands;
                verdict(
                    &case,
                    worst < 1e-12
                        && islands.len() == 1
                        && islands[0].gauge == "X1"
                        && matches!(r.symmetry, Symmetry::ComplexSymmetric { .. }),
                    &format!("worst {worst}, islands {islands:?}, {:?}", r.symmetry),
                );
            }
        }
    }
    verdict(
        "clock/admitted-count",
        admitted == 24,
        &format!("{admitted}"),
    );
    let e = bank(Connection::Delta, wye("n"), 12, CoreType::SinglePhase, 5.75)
        .elements("t")
        .err();
    verdict(
        "clock/above-11",
        bank_reason(e.as_ref(), "the clock number is above 11"),
        &format!("{e:?}"),
    );
}

#[test]
fn dyn1_and_ynd1_cores_carry_the_documented_windings() {
    let windings = |b: &ThreePhaseBank| -> Vec<(String, String, String, String)> {
        match b.elements("t") {
            Ok(cores) => cores
                .elements
                .iter()
                .filter_map(|e| match &e.kind {
                    ElementKind::CoupledUnit(u) => Some((
                        u.windings[0].pos.clone(),
                        u.windings[0].neg.clone(),
                        u.windings[1].pos.clone(),
                        u.windings[1].neg.clone(),
                    )),
                    _ => None,
                })
                .collect(),
            Err(_) => Vec::new(),
        }
    };
    let s = |a: &str, b: &str, c: &str, d: &str| (a.into(), b.into(), c.into(), d.into());
    let dyn1 = windings(&bank(
        Connection::Delta,
        wye("n"),
        1,
        CoreType::SinglePhase,
        5.75,
    ));
    verdict(
        "bank/dyn1-windings",
        dyn1 == [
            s("H1", "H3", "X1", "n"),
            s("H2", "H1", "X2", "n"),
            s("H3", "H2", "X3", "n"),
        ],
        &format!("{dyn1:?}"),
    );
    let ynd1 = windings(&bank(
        wye("N"),
        Connection::Delta,
        1,
        CoreType::SinglePhase,
        5.75,
    ));
    verdict(
        "bank/ynd1-windings",
        ynd1 == [
            s("H1", "N", "X1", "X2"),
            s("H2", "N", "X2", "X3"),
            s("H3", "N", "X3", "X1"),
        ],
        &format!("{ynd1:?}"),
    );
    // Per-core rating and winding voltages.
    let cores = bank(wye("N"), wye("n"), 0, CoreType::SinglePhase, 5.75).elements("t");
    let ok = cores.as_ref().is_ok_and(|c| {
        c.elements.len() == 3
            && c.notes.is_empty()
            && c.elements.iter().zip(["t.a", "t.b", "t.c"]).all(|(e, id)| {
                e.id == id
                    && matches!(&e.kind, ElementKind::CoupledUnit(u)
                        if u.s_rated_va == S_B1 / 3.0
                            && u.windings[0].v_rated_v == V_HV / 3.0_f64.sqrt()
                            && u.windings[1].v_rated_v == V_LV / 3.0_f64.sqrt()
                            && u.leakage[0].base.s_va == S_B1 / 3.0)
            })
    });
    verdict("bank/yy0-ratings", ok, &format!("{cores:?}"));
}

#[test]
fn an_ungrounded_delta_secondary_takes_its_three_phase_fault_and_refuses_ground_quantities() {
    // YNd1 and Dd0: the delta secondary is a gauge island. A three-phase
    // fault across its lines is exact (2,405.6 A / 5.75 %); a ground fault
    // there, or a Thevenin impedance to the reference, is refused.
    let i_fl = S_B1 / (3.0_f64.sqrt() * V_LV);
    for (name, high, clock) in [("ynd1", wye("N"), 1_u8), ("dd0", Connection::Delta, 0)] {
        let b = bank(high, Connection::Delta, clock, CoreType::SinglePhase, 5.75);
        let net = bank_net(&b, 1.0, false, Vec::new());
        let i = bolted(name, &net, &[("X1", "X2"), ("X2", "X3")]).abs();
        let closed = i_fl / 0.0575;
        verdict(
            &format!("gauge-bank/{name}/three-phase"),
            rel(i, closed) < 1e-9 && i.round() == 41_837.0,
            &format!("I {i} A, closed form {closed} A"),
        );
        // The same fault as ideal connections inside the island: its tie
        // currents come from KCL in a constraint tree off the reference.
        let tied = bank_net(
            &b,
            1.0,
            false,
            vec![tie("f12", "X1", "X2"), tie("f23", "X2", "X3")],
        );
        let r = solved(&format!("gauge-bank/{name}/ties"), &tied);
        let i12 = currents(&format!("gauge-bank/{name}/ties"), &r, "f12")[0].abs();
        let i23 = currents(&format!("gauge-bank/{name}/ties"), &r, "f23")[0].abs();
        let stamped = with_cx(|cx| fs_acnet::solve_constraint_stamped(&tied, cx));
        let same = stamped.as_ref().is_ok_and(|s| {
            s.node_voltages
                .iter()
                .zip(&r.node_voltages)
                .all(|(a, b)| (a.voltage - b.voltage).abs() <= 1e-9 * V_HV)
        });
        verdict(
            &format!("gauge-bank/{name}/ties"),
            r.gauge_islands.len() == 1
                && rel(i12, closed) < 1e-9
                && rel(i23, closed) < 1e-9
                && same,
            &format!(
                "tie currents {i12} A, {i23} A; islands {:?}",
                r.gauge_islands
            ),
        );
        let lg = with_cx(|cx| {
            factor(&net, cx)?.fault(
                &[FaultBranch {
                    id: "f".into(),
                    from: "X1".into(),
                    to: "gnd".into(),
                    z_ohm: C64::ZERO,
                }],
                cx,
            )
        });
        verdict(
            &format!("gauge-bank/{name}/ground-fault-refused"),
            matches!(&lg, Err(AcNetError::IslandCommonMode { node, gauge }) if node == "X1" && gauge == "X1"),
            &format!("{lg:?}"),
        );
    }
}

#[test]
fn core_types_follow_the_zero_sequence_rules() {
    // A three-limb core has no path for zero-sequence flux, whatever the
    // connections: without its data the unit is refused.
    for (name, high, low, clock) in [
        ("wye-wye", wye("N"), wye("n"), 0),
        ("dyn1", Connection::Delta, wye("n"), 1),
        ("ynd1", wye("N"), Connection::Delta, 1),
        ("dd0", Connection::Delta, Connection::Delta, 0),
    ] {
        let refused = bank(high, low, clock, CoreType::ThreeLimb, 5.75).elements("t");
        verdict(
            &format!("core/three-limb-{name}"),
            matches!(&refused, Err(AcNetError::MissingInput { element, input })
                if element == "t" && *input == "zero_sequence_magnetizing"),
            &format!("{refused:?}"),
        );
    }
    for (name, high, low, clock, core, note) in [
        (
            "five-limb-dyn1",
            Connection::Delta,
            wye("n"),
            1_u8,
            CoreType::FiveLimb,
            Some(FIVE_LIMB_NOTE),
        ),
        (
            "five-limb-yy0",
            wye("N"),
            wye("n"),
            0,
            CoreType::FiveLimb,
            Some(FIVE_LIMB_NOTE),
        ),
        (
            "shell-yy0",
            wye("N"),
            wye("n"),
            0,
            CoreType::Shell,
            Some(SHELL_NOTE),
        ),
        (
            "single-phase-yy0",
            wye("N"),
            wye("n"),
            0,
            CoreType::SinglePhase,
            None,
        ),
    ] {
        let b = bank(high, low, clock, core, 5.75);
        let built = b.elements("t");
        let notes = built.as_ref().map(|c| c.notes.clone());
        // The core type changes the notes, never the stamp.
        let same_stamp = built.as_ref().ok().map(|c| &c.elements)
            == bank(
                b.high.connection.clone(),
                b.low.connection.clone(),
                clock,
                CoreType::SinglePhase,
                5.75,
            )
            .elements("t")
            .ok()
            .map(|c| c.elements)
            .as_ref();
        verdict(
            &format!("core/{name}"),
            notes == Ok(note.into_iter().collect()) && same_stamp,
            &format!("{notes:?}"),
        );
        if let Some(n) = note {
            let lower = n.to_lowercase();
            verdict(
                &format!("core/{name}/no-claim-words"),
                ![
                    "verified",
                    "compliant",
                    "certified",
                    "guaranteed",
                    "safe",
                    "complete",
                ]
                .iter()
                .any(|w| lower.contains(w)),
                n,
            );
        }
    }
}

/// One malformed bank: its name, the bank, its id and the refusal it must
/// give.
type BankCase = (
    &'static str,
    ThreePhaseBank,
    &'static str,
    fn(Option<&AcNetError>) -> bool,
);

#[test]
fn malformed_banks_are_refused_with_typed_errors() {
    let good = || bank(Connection::Delta, wye("n"), 1, CoreType::SinglePhase, 5.75);
    let mut cases: Vec<BankCase> = Vec::new();
    let mut b = good();
    b.s_rated_va = 0.0;
    cases.push(("zero-rating", b, "t", |e| bank_reason(e, "s_rated_va")));
    let mut b = good();
    b.low.v_line_v = f64::NAN;
    cases.push((
        "nan-voltage",
        b,
        "t",
        |e| matches!(e, Some(AcNetError::NonFinite { field, .. }) if *field == "low.v_line_v"),
    ));
    let mut b = good();
    b.high.tap = -1.0;
    cases.push(("negative-tap", b, "t", |e| bank_reason(e, "tap")));
    let mut b = good();
    b.high.lines[2] = "H1".into();
    cases.push(("repeated-line", b, "t", |e| {
        bank_reason(e, "names one node twice")
    }));
    let mut b = good();
    b.low.connection = wye("X2");
    cases.push(("neutral-is-a-line", b, "t", |e| {
        bank_reason(e, "names one node twice")
    }));
    cases.push((
        "empty-id",
        good(),
        "",
        |e| matches!(e, Some(AcNetError::EmptyName { what, .. }) if *what == "bank"),
    ));
    for (name, b, id, ok) in cases {
        let e = b.elements(id).err();
        verdict(
            &format!("bank-refuse/{name}"),
            ok(e.as_ref()),
            &format!("{e:?}"),
        );
    }
    // A core's own description is checked where it is stamped.
    let mut b = good();
    b.x_pct = 0.0;
    let e = with_cx(|cx| solve(&bank_net(&b, 1.0, true, Vec::new()), cx)).err();
    verdict(
        "bank-refuse/zero-leakage-at-stamp",
        matches!(&e, Some(AcNetError::SingularLeakage { element }) if element == "t.a"),
        &format!("{e:?}"),
    );
}

/// Whether `text` holds none of L-5's claim words.
fn claim_free(text: &str) -> bool {
    let lower = text.to_lowercase();
    ![
        "verified",
        "compliant",
        "certified",
        "guaranteed",
        "safe",
        "complete",
    ]
    .iter()
    .any(|w| lower.contains(w))
}

/// App. B.2b's unit through the builder: `H1`-`gnd` high; `X1`, `gnd` (the
/// centre tap) and `X3` low; the nameplate at `r`, `x` on the full rating.
fn ct_unit(r: f64, x: f64, halves: Option<HalfWinding>) -> CentreTappedUnit {
    CentreTappedUnit {
        s_rated_va: S_B2B,
        high: ["H1".into(), "gnd".into()],
        v_high_v: V_H,
        high_tap: 1.0,
        low: ["X1".into(), "gnd".into(), "X3".into()],
        v_half_v: V_HALF,
        low_tap: 1.0,
        r_pct: r,
        x_pct: x,
        base: TestBase {
            s_va: S_B2B,
            taps: [1.0, 1.0],
            reference_temperature_c: 85.0,
        },
        halves,
        magnetizing: None,
    }
}

fn factors(a: (f64, f64), b: (f64, f64)) -> HalfWinding {
    HalfWinding::Factors {
        x1x2: HalfFactors { k_r: a.0, k_x: a.1 },
        x2x3: HalfFactors { k_r: b.0, k_x: b.1 },
    }
}

/// The builder's coupled unit `t1`, or a failing verdict.
fn ct_built(case: &str, unit: &CentreTappedUnit) -> CoupledUnit {
    match unit.element("t1").map(|e| e.kind) {
        Ok(ElementKind::CoupledUnit(u)) => u,
        other => {
            verdict(case, false, &format!("{other:?}"));
            unreachable!("a failing verdict panics")
        }
    }
}

#[test]
fn centre_tapped_factors_form_builds_the_explicit_model() {
    // The factors form is the hand-built model of the B.2b tests above, bit
    // for bit: H, X1X2 (X1 to X2) and X2X3 (X2 to X3), each half's pair at
    // its factors times the nameplate and the half-to-half pair from the
    // nameplate relation.
    for (name, xr, a, b) in [
        ("point-to-point", 1.5, (1.5, 1.2), (1.5, 1.2)),
        ("1.0-0.90", 3.0, (1.0, 0.9), (1.0, 0.9)),
        ("0.90-1.20", 3.0, (1.0, 0.9), (1.0, 1.2)),
    ] {
        let case = format!("centre-tap/factors-is-the-explicit-model/{name}");
        let (r, x) = full_rx(xr);
        let built = ct_built(&case, &ct_unit(r, x, Some(factors(a, b))));
        let hand = centre_tapped(r, x, a, b);
        verdict(
            &case,
            built == hand,
            &format!("built {built:?}; hand-built {hand:?}"),
        );
    }
    // Off-nominal taps: the nameplate measured at H 1.025 and X 0.975, with
    // the unit operating there. Each derived pair takes its own windings'
    // test taps, so the unit stamps (no LeakageOffTestTap).
    let case = "centre-tap/factors-test-taps";
    let (r, x) = full_rx(3.0);
    let mut u = ct_unit(r, x, Some(factors((1.0, 0.9), (1.0, 1.2))));
    u.base.taps = [1.025, 0.975];
    u.high_tap = 1.025;
    u.low_tap = 0.975;
    let unit = ct_built(case, &u);
    let taps: Vec<[f64; 2]> = unit
        .stamped_pairs("t1")
        .map(|p| p.iter().map(|q| q.base.taps).collect())
        .unwrap_or_default();
    let solves = with_cx(|cx| solve(&b2b_fault(unit, V_H, "L1L2"), cx)).is_ok();
    let ok = solves && taps == [[1.025, 0.975], [1.025, 0.975], [0.975, 0.975]];
    verdict(
        case,
        ok,
        &format!("pair test taps {taps:?}, solves {solves}"),
    );
}

#[test]
fn centre_tapped_unit_reproduces_the_nameplate_and_the_b2b_duty_values() {
    // Whatever the factors, the series halves reproduce Z_full from H to
    // X1-X3, so the 240 V bolted fault is 240 / |Z_full| (5,208.33 A).
    let (r, x) = full_rx(3.0);
    let z_full = C64::new(r, x).scale(0.01 * 240.0 * 240.0 / S_B2B);
    for (name, a, b) in [
        ("point-to-point", (1.5, 1.2), (1.5, 1.2)),
        ("1.0-0.90", (1.0, 0.9), (1.0, 0.9)),
        ("0.90-1.20", (1.0, 0.9), (1.0, 1.2)),
    ] {
        let case = format!("centre-tap/nameplate-reproduced/{name}");
        let unit = ct_built(&case, &ct_unit(r, x, Some(factors(a, b))));
        let i_ll = fault_amps(&case, &unit, V_H, "L1L2");
        let closed = 240.0 / z_full.abs();
        verdict(
            &case,
            rel(i_ll, closed) < 1e-12,
            &format!("I_LL {i_ll} A, closed form {closed} A (5,208.33)"),
        );
    }
    // App. B.2b's duty values on a reactive 2 % unit, with FE's factors and
    // corner as inputs: 1.0/0.90 at nameplate (11,574 A); the -10 % %Z,
    // 1.05 pu corner (I_LL 6,076 A, I_LN 13,503 A); and the point-to-point
    // estimate at that corner, reported beside it (10,127 A).
    let case = "centre-tap/b2b-duty";
    let z_ohm = 0.02 * 240.0 * 240.0 / S_B2B;
    let at = |z_pct: f64, k: (f64, f64), v_h: f64, fault: &str| {
        let unit = ct_built(case, &ct_unit(0.0, z_pct, Some(factors(k, k))));
        fault_amps(case, &unit, v_h, fault)
    };
    let got = [
        at(2.0, (1.0, 0.9), V_H, "L1N"),
        at(2.0 * 0.9, (1.0, 0.9), 1.05 * V_H, "L1L2"),
        at(2.0 * 0.9, (1.0, 0.9), 1.05 * V_H, "L1N"),
        at(2.0 * 0.9, (1.5, 1.2), 1.05 * V_H, "L1N"),
    ];
    let closed = [
        120.0 / (0.225 * z_ohm),
        1.05 * 240.0 / (0.90 * z_ohm),
        1.05 * 120.0 / (0.90 * 0.225 * z_ohm),
        1.05 * 120.0 / (0.90 * 0.30 * z_ohm),
    ];
    let appendix = [11_574.0, 6_076.0, 13_503.0, 10_127.0];
    verdict(
        case,
        got.iter().zip(&closed).all(|(g, c)| rel(*g, *c) < 1e-12)
            && got.iter().zip(&appendix).all(|(g, a)| (g - a).abs() < 0.5),
        &format!("I {got:?} A, closed forms {closed:?} A, App. B.2b {appendix:?} A"),
    );
}

#[test]
fn declared_half_windings_are_stamped_from_their_own_test_bases() {
    // Unequal halves from data: Z_H-X1X2 at 1.0/0.90 of the nameplate on
    // the full rating, Z_H-X2X3 at 1.0/1.20 declared on half the rating (so
    // its %Z is half), and Z_X1X2-X2X3 with its resistance stated at 75 C.
    // The stamp is the factors form's bit for bit, and the echo names each
    // pair's own base.
    let case = "centre-tap/declared";
    let (r, x) = full_rx(3.0);
    let base = |s_va: f64, t: f64| TestBase {
        s_va,
        taps: [1.0, 1.0],
        reference_temperature_c: t,
    };
    let (ra, xa, rb, xb) = (1.0 * r, 0.9 * x, 1.0 * r, 1.2 * x);
    let declared = ct_unit(
        r,
        x,
        Some(HalfWinding::Declared {
            h_x1x2: HalfPair {
                r_pct: ra,
                x_pct: xa,
                base: base(S_B2B, 85.0),
            },
            h_x2x3: HalfPair {
                r_pct: rb / 2.0,
                x_pct: xb / 2.0,
                base: base(S_B2B / 2.0, 85.0),
            },
            x1x2_x2x3: HalfPair {
                r_pct: 2.0 * (ra + rb) - 4.0 * r,
                x_pct: 2.0 * (xa + xb) - 4.0 * x,
                base: base(S_B2B, 75.0),
            },
        }),
    );
    let d = ct_built(case, &declared);
    let f = ct_built(case, &ct_unit(r, x, Some(factors((1.0, 0.9), (1.0, 1.2)))));
    match (d.stamped_pairs("t1"), f.stamped_pairs("t1")) {
        (Ok(dp), Ok(fp)) => {
            let same = dp.len() == 3
                && fp.len() == 3
                && dp
                    .iter()
                    .zip(&fp)
                    .all(|(p, q)| p.windings == q.windings && p.z_pu == q.z_pu);
            let echoed = dp[1].base == base(S_B2B / 2.0, 85.0)
                && dp[1].r_pct == rb / 2.0
                && dp[1].x_pct == xb / 2.0
                && dp[2].base == base(S_B2B, 75.0)
                && dp[0].base == base(S_B2B, 85.0);
            verdict(
                &format!("{case}/stamp-and-echo"),
                same && echoed,
                &format!("declared {dp:?}; factors {fp:?}"),
            );
        }
        other => verdict(
            &format!("{case}/stamp-and-echo"),
            false,
            &format!("{other:?}"),
        ),
    }
    // Unequal halves: L1-N and L2-N differ, each its own closed form.
    let i1 = fault_amps(case, &d, V_H, "L1N");
    let i2 = fault_amps(case, &d, V_H, "L2N");
    let ohm = 0.01 * V_HALF * V_HALF / S_B2B;
    let c1 = 120.0 / C64::new(ra, xa).scale(ohm).abs();
    let c2 = 120.0 / C64::new(rb, xb).scale(ohm).abs();
    verdict(
        &format!("{case}/unequal-halves"),
        rel(i1, c1) < 1e-12 && rel(i2, c2) < 1e-12 && i1 > i2,
        &format!("L1-N {i1} A (closed {c1}), L2-N {i2} A (closed {c2})"),
    );
}

#[test]
fn a_centre_tapped_unit_without_half_winding_data_or_malformed_is_refused() {
    let (r, x) = full_rx(3.0);
    let e = ct_unit(r, x, None).element("t1").err();
    let text = e.as_ref().map(ToString::to_string).unwrap_or_default();
    verdict(
        "centre-tap-refuse/no-half-winding-data",
        matches!(&e, Some(AcNetError::MissingInput { element, input })
            if element == "t1" && *input == "half_winding_impedance"),
        &format!("{e:?}"),
    );
    verdict(
        "centre-tap-refuse/no-half-winding-data/no-claim-words",
        claim_free(&text),
        &text,
    );
    let good = || ct_unit(r, x, Some(factors((1.0, 0.9), (1.0, 0.9))));
    let non_finite = |e: Option<&AcNetError>, want: &str| {
        matches!(e, Some(AcNetError::NonFinite { element, field })
            if element == "t1" && *field == want)
    };
    let mut cases: Vec<(&str, CentreTappedUnit, &str)> = Vec::new();
    let mut u = good();
    u.v_half_v = 0.0;
    cases.push(("zero-half-voltage", u, "v_half_v"));
    let mut u = good();
    u.low[2] = "X1".into();
    cases.push(("repeated-low-terminal", u, "name one node twice"));
    let mut u = good();
    u.halves = Some(factors((1.0, 0.0), (1.0, 0.9)));
    cases.push(("zero-k-x", u, "halves.x1x2.k_x"));
    let mut u = good();
    u.halves = Some(factors((1.0, 0.9), (-1.0, 0.9)));
    cases.push(("negative-k-r", u, "halves.x2x3.k_r"));
    for (name, u, want) in cases {
        let e = u.element("t1").err();
        verdict(
            &format!("centre-tap-refuse/{name}"),
            bad_reason(e.as_ref(), want),
            &format!("{e:?}"),
        );
    }
    let mut u = good();
    u.r_pct = f64::NAN;
    let e = u.element("t1").err();
    verdict(
        "centre-tap-refuse/nan-nameplate",
        non_finite(e.as_ref(), "r_pct"),
        &format!("{e:?}"),
    );
    let mut u = good();
    u.halves = Some(factors((1.0, 0.9), (1.0, f64::NAN)));
    let e = u.element("t1").err();
    verdict(
        "centre-tap-refuse/nan-factor",
        non_finite(e.as_ref(), "halves.x2x3.k_x"),
        &format!("{e:?}"),
    );
    let e = good().element("").err();
    verdict(
        "centre-tap-refuse/empty-id",
        matches!(&e, Some(AcNetError::EmptyName { what, .. }) if *what == "centre-tapped unit"),
        &format!("{e:?}"),
    );
    // The low halves at tap 1.025 against a nameplate measured at 1.0: the
    // unit's own check refuses it where it is stamped, naming the pair.
    let mut u = good();
    u.low_tap = 1.025;
    let unit = ct_built("centre-tap-refuse/off-test-tap", &u);
    let e = with_cx(|cx| solve(&b2b_fault(unit, V_H, "L1L2"), cx)).err();
    verdict(
        "centre-tap-refuse/off-test-tap",
        matches!(&e, Some(AcNetError::LeakageOffTestTap { element, .. }) if element == "t1"),
        &format!("{e:?}"),
    );
}

#[test]
fn results_echo_each_pair_test_base_and_label_the_resistance_temperature() {
    // A Dyn1 bank's core: its one pair on a third of the bank's test base,
    // with the declared %R and %X and the reference temperature echoed.
    let case = "echo/bank-core-pair";
    let b = bank(Connection::Delta, wye("n"), 1, CoreType::SinglePhase, 5.75);
    let pairs = b
        .elements("t")
        .ok()
        .and_then(|c| match &c.elements[0].kind {
            ElementKind::CoupledUnit(u) => u.stamped_pairs("t.a").ok(),
            _ => None,
        });
    let ok = pairs.as_ref().is_some_and(|p| {
        p.len() == 1
            && p[0].windings == ["H".to_string(), "X".to_string()]
            && p[0].r_pct == 0.0
            && p[0].x_pct == 5.75
            && p[0].base
                == TestBase {
                    s_va: S_B1 / 3.0,
                    taps: [1.0, 1.0],
                    reference_temperature_c: 85.0,
                }
            && p[0].z_pu == C64::new(0.0, 5.75 * 0.01)
    });
    verdict(case, ok, &format!("{pairs:?}"));
    // Every result with a coupled unit in its network names the resistance
    // domain; a network without one does not.
    let case = "echo/domain-predicate";
    let net = bank_net(&b, 1.0, true, vec![]);
    let nodal = solved(case, &net);
    let stamped = with_cx(|cx| fs_acnet::solve_constraint_stamped(&net, cx));
    let plain = solved(
        case,
        &spec(
            &["gnd", "a"],
            vec![
                source("s", "a", 120.0),
                el(
                    "z",
                    ElementKind::Impedance {
                        a: "a".into(),
                        b: "gnd".into(),
                        z: C64::new(1.0, 0.5),
                    },
                ),
            ],
        ),
    );
    let has = |r: &NetworkReport| r.domain.predicates.contains(&COUPLED_UNIT_PREDICATE);
    verdict(
        case,
        has(&nodal) && stamped.as_ref().is_ok_and(has) && !has(&plain),
        &format!(
            "nodal {:?}; constraint-stamped {:?}; plain {:?}",
            nodal.domain.predicates,
            stamped.as_ref().map(|r| &r.domain.predicates),
            plain.domain.predicates
        ),
    );
    verdict(
        "echo/domain-predicate/no-claim-words",
        claim_free(COUPLED_UNIT_PREDICATE),
        COUPLED_UNIT_PREDICATE,
    );
}

/// `net` with `v0` added to every high-side source's EMF.
fn with_zero_sequence(mut net: NetworkSpec, v0: C64) -> NetworkSpec {
    for e in &mut net.elements {
        if let ElementKind::IdealSource { emf, .. } = &mut e.kind {
            *emf = *emf + v0;
        }
    }
    net
}

#[test]
fn a_delta_winding_blocks_zero_sequence_and_a_grounded_wye_pair_passes_it() {
    // FE bead row: the zero-sequence blocking test for delta-wye. A Dyn1
    // bank and a YNyn0 bank of the same single-phase cores, each with its
    // low neutral grounded.
    let dyn1 = bank(Connection::Delta, wye("n"), 1, CoreType::SinglePhase, 5.75);
    let ynyn0 = bank(wye("N"), wye("n"), 0, CoreType::SinglePhase, 5.75);
    let lv = |r: &NetworkReport| ["X1", "X2", "X3"].map(|n| voltage(r, n));
    let v0 = polar(0.1 * V_HV / 3.0_f64.sqrt(), 25.0);

    // A zero-sequence voltage on the high side: the delta windings see only
    // line-to-line voltages, so the low side does not move; through YNyn0
    // it arrives at the turns ratio.
    let case = "zero-sequence/dyn1-voltage-blocked";
    let before = lv(&solved(case, &bank_net(&dyn1, 1.0, true, vec![])));
    let after = lv(&solved(
        case,
        &with_zero_sequence(bank_net(&dyn1, 1.0, true, vec![]), v0),
    ));
    let worst = before
        .iter()
        .zip(&after)
        .map(|(a, b)| (*a - *b).abs() / a.abs())
        .fold(0.0_f64, f64::max);
    verdict(
        case,
        worst < 1e-12,
        &format!("largest relative change of a low-side voltage {worst}"),
    );
    let case = "zero-sequence/ynyn0-voltage-passes";
    let before = lv(&solved(case, &bank_net(&ynyn0, 1.0, true, vec![])));
    let after = lv(&solved(
        case,
        &with_zero_sequence(bank_net(&ynyn0, 1.0, true, vec![]), v0),
    ));
    let moved =
        (after[0] + after[1] + after[2] - before[0] - before[1] - before[2]).scale(1.0 / 3.0);
    let expected = v0.scale(V_LV / V_HV);
    verdict(
        case,
        (moved - expected).abs() < 1e-12 * expected.abs(),
        &format!("low-side zero sequence {moved:?} V, expected {expected:?} V"),
    );

    // A line-to-ground fault at X1: through Dyn1 the high-side line
    // currents carry no zero sequence (H1 and H3 carry the fault at the
    // core's ratio, H2 nothing); through YNyn0 a third of it returns at the
    // turns ratio.
    let fault = || vec![tie("fault", "X1", "gnd")];
    let line = |case: &str, r: &NetworkReport| {
        [0, 1, 2].map(|k| currents(case, r, &format!("src.{k}"))[0])
    };
    let case = "zero-sequence/dyn1-current-blocked";
    let r = solved(case, &bank_net(&dyn1, 1.0, true, fault()));
    let ih = line(case, &r);
    let i_f = currents(case, &r, "fault")[0].abs();
    let i0 = (ih[0] + ih[1] + ih[2]).abs() / 3.0;
    let ratio = V_LV / 3.0_f64.sqrt() / V_HV;
    verdict(
        case,
        i0 < 1e-12 * ih[0].abs()
            && ih[1].abs() < 1e-12 * ih[0].abs()
            && rel(ih[0].abs(), i_f * ratio) < 1e-12
            && rel(ih[2].abs(), i_f * ratio) < 1e-12,
        &format!("high-side line currents {ih:?} A, zero sequence {i0} A, fault {i_f} A"),
    );
    let case = "zero-sequence/ynyn0-current-passes";
    let r = solved(case, &bank_net(&ynyn0, 1.0, true, fault()));
    let ih = line(case, &r);
    let i_f = currents(case, &r, "fault")[0].abs();
    let i0 = (ih[0] + ih[1] + ih[2]).abs() / 3.0;
    let expected = i_f / 3.0 * V_LV / V_HV;
    verdict(
        case,
        rel(i0, expected) < 1e-12,
        &format!("high-side zero sequence {i0} A, expected {expected} A (fault {i_f} A)"),
    );
}
