//! fs-acnet continuation, metamorphic and process tests (B-W1-ACNET-04B
//! slice 2). One JSONL verdict per case.
//! - O3 per-unit scaling of the trace and the nose, both relations of
//!   §6.3.5, bitwise at `2^±1` and `2^±20`.
//! - A balanced four-wire Y of App. B.10 loads is B.10 per phase, at the
//!   nose and below it.
//! - A two-load radial feeder's nose equals an independent oracle:
//!   bisection on the load level for which `solve_nonlinear` reaches an
//!   equilibrium.
//! - Cancellation latency during the trace.
//! - No report says `unverified`, and none uses L-5's claim words.
//!
//! No-claim boundary: as for `tests/continuation.rs`. A fold is one
//! family's, never a dynamic collapse or proof that no operating state
//! serves the load.

use fs_acnet::{
    AcNetError, BranchId, ContinuationControls, ContinuationOutcome, Element, ElementCurrents,
    ElementKind, NetworkReport, NetworkSpec, NonlinearControls, PhasorConvention, solve,
    solve_nonlinear, trace_load_family,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

/// One JSONL verdict; the detail is written escaped.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/continuation-metamorphic\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

const fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

fn polar(mag: f64, deg: f64) -> C64 {
    let r = deg.to_radians();
    c(mag * r.cos(), mag * r.sin())
}

fn el(id: &str, kind: ElementKind) -> Element {
    Element {
        id: id.to_string(),
        kind,
    }
}

fn imp(id: &str, a: &str, b: &str, z: C64) -> Element {
    el(
        id,
        ElementKind::Impedance {
            a: a.into(),
            b: b.into(),
            z,
        },
    )
}

fn src(id: &str, pos: &str, emf: C64) -> Element {
    el(
        id,
        ElementKind::IdealSource {
            pos: pos.into(),
            neg: "gnd".into(),
            emf,
        },
    )
}

/// A ZIP load model: reference voltage, power at it, shares, minimum.
#[derive(Clone, Copy)]
struct Zip {
    v_ref: f64,
    s: C64,
    p: [f64; 3],
    q: [f64; 3],
    v_min: f64,
}

const I_ONLY: [f64; 3] = [0.0, 1.0, 0.0];
const P_ONLY: [f64; 3] = [0.0, 0.0, 1.0];
const MIXED_P: [f64; 3] = [0.3, 0.3, 0.4];
const MIXED_Q: [f64; 3] = [0.5, 0.2, 0.3];

fn zip(id: &str, a: &str, b: &str, m: Zip) -> Element {
    el(
        id,
        ElementKind::ZipLoad {
            a: a.into(),
            b: b.into(),
            v_ref_v: m.v_ref,
            s_ref_va: m.s,
            zip_p: m.p,
            zip_q: m.q,
            v_min_v: m.v_min,
        },
    )
}

fn spec(nodes: &[&str], elements: Vec<Element>) -> NetworkSpec {
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: nodes.iter().map(|s| (*s).to_string()).collect(),
        elements,
    }
}

/// Run `f` with a deterministic execution context polling `gate`.
fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 7,
                kernel_id: 4108,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

const CONTROLS: NonlinearControls = NonlinearControls {
    voltage_tol_v: 1e-11,
    power_tol_va: 1e-7,
    fixed_point_max_iterations: 0,
    anderson_depth: 0,
    newton_max_iterations: 30,
};

const TRACE: ContinuationControls = ContinuationControls {
    initial_step: 0.05,
    min_step: 1e-9,
    max_step: 0.2,
    max_steps: 500,
    nose_load_factor_tol: 1e-11,
};

type Outcome = Result<ContinuationOutcome, AcNetError>;

fn trace_with(s: &NetworkSpec, controls: &NonlinearControls) -> Outcome {
    with_cx(&CancelGate::new(), |cx| {
        trace_load_family(s, controls, &TRACE, cx)
    })
}

fn voltage(r: &NetworkReport, node: &str) -> C64 {
    r.node_voltages
        .iter()
        .find(|v| v.node == node)
        .map_or(c(f64::NAN, f64::NAN), |v| v.voltage)
}

/// The steady state's or the nose's network.
fn network(o: &Outcome) -> Option<&NetworkReport> {
    match o {
        Ok(ContinuationOutcome::Reached(r)) => Some(&r.steady_state.network),
        Ok(ContinuationOutcome::Fold(f)) => Some(&f.network),
        Err(_) => None,
    }
}

// App. B.10: V_s = 120 V behind R + jX = 0.3 + j0.1 ohm, PF 0.9 lagging.
const VS: f64 = 120.0;
const ZL: C64 = c(0.3, 0.1);

fn tan_phi() -> f64 {
    0.9_f64.acos().tan()
}

fn p_max() -> f64 {
    let t = tan_phi();
    let a = 2.0 * (ZL.re + t * ZL.im);
    let b = (1.0 + t * t) * ZL.norm_sq();
    VS * VS / (a + 2.0 * b.sqrt())
}

/// The quartic's upper root `|V|` at load `p`.
fn upper_root(p: f64) -> f64 {
    let q = p * tan_phi();
    let b = 2.0 * (p * ZL.re + q * ZL.im) - VS * VS;
    let cc = (p * p + q * q) * ZL.norm_sq();
    ((-b + (b * b - 4.0 * cc).sqrt()) / 2.0).sqrt()
}

fn nose_voltage() -> f64 {
    let p = p_max();
    let b = 2.0 * (p * ZL.re + p * tan_phi() * ZL.im) - VS * VS;
    (-b / 2.0).sqrt()
}

fn b10_load(fraction: f64, v_min: f64) -> Zip {
    let p = fraction * p_max();
    Zip {
        v_ref: VS,
        s: c(p, p * tan_phi()),
        p: P_ONLY,
        q: P_ONLY,
        v_min,
    }
}

fn b10(fraction: f64) -> NetworkSpec {
    spec(
        &["gnd", "s", "bus"],
        vec![
            src("vs", "s", c(VS, 0.0)),
            imp("line", "s", "bus", ZL),
            zip("load", "bus", "gnd", b10_load(fraction, 30.0)),
        ],
    )
}

// ---------------------------------------------------------------- O3

#[derive(Clone, Copy)]
struct Factors {
    v: f64,
    z: f64,
    i: f64,
    p: f64,
}

/// Relation 1 (`V x s, Z x s`) or relation 2 (`V x s, Z x s^2`).
fn factors(relation: u8, s: f64) -> Factors {
    if relation == 1 {
        Factors {
            v: s,
            z: s,
            i: 1.0,
            p: s,
        }
    } else {
        Factors {
            v: s,
            z: s * s,
            i: 1.0 / s,
            p: 1.0,
        }
    }
}

/// `spec` under `f`: every quantity of §6.3.5's preconditions table.
fn transform(spec: &NetworkSpec, f: Factors) -> NetworkSpec {
    let mut out = spec.clone();
    for e in &mut out.elements {
        match &mut e.kind {
            ElementKind::Impedance { z, .. } => *z = z.scale(f.z),
            ElementKind::Series { z, shunt_half, .. } => {
                for v in z.iter_mut() {
                    *v = v.scale(f.z);
                }
                if let Some(y) = shunt_half {
                    for v in y.iter_mut() {
                        *v = v.scale(1.0 / f.z);
                    }
                }
            }
            ElementKind::TheveninSource { emf, z, .. } => {
                *emf = emf.scale(f.v);
                *z = z.scale(f.z);
            }
            ElementKind::IdealSource { emf, .. } => *emf = emf.scale(f.v),
            ElementKind::CurrentSource { current, .. } => *current = current.scale(f.i),
            ElementKind::ZipLoad {
                v_ref_v,
                s_ref_va,
                v_min_v,
                ..
            } => {
                *v_ref_v *= f.v;
                *s_ref_va = s_ref_va.scale(f.p);
                *v_min_v *= f.v;
            }
            // Its knee |S| / I_lim scales by p / i = v.
            ElementKind::CurrentLimitedSource {
                s_va, i_limit_a, ..
            } => {
                *s_va = s_va.scale(f.p);
                *i_limit_a *= f.i;
            }
            // Its impedances scale; the slip is a ratio.
            ElementKind::InductionMotor(m) => {
                for z in [&mut m.stator_ohm, &mut m.magnetizing_ohm, &mut m.rotor_ohm] {
                    *z = z.scale(f.z);
                }
            }
            ElementKind::StepRegulator(r) => r.z_ohm = r.z_ohm.scale(f.z),
            // Ohms on V^2 / S scale by v^2 / p = z; %Z and taps are unchanged.
            ElementKind::CoupledUnit(u) => {
                u.s_rated_va *= f.p;
                for w in &mut u.windings {
                    w.v_rated_v *= f.v;
                }
                for pair in &mut u.leakage {
                    pair.base.s_va *= f.p;
                }
            }
            ElementKind::IdealConnection { .. } | ElementKind::Switch { .. } => {}
        }
    }
    out
}

/// The tolerances under `f`: voltage `x v`, power `x p`. The continuation
/// controls are dimensionless and unchanged.
fn scaled_controls(f: Factors) -> NonlinearControls {
    NonlinearControls {
        voltage_tol_v: CONTROLS.voltage_tol_v * f.v,
        power_tol_va: CONTROLS.power_tol_va * f.p,
        ..CONTROLS
    }
}

/// 04A slice 3's scaling network: an ideal and a Thevenin source, a mesh,
/// a coupled two-conductor series branch with shunt admittance, an ideal
/// tie, a held current draw, and ZIP loads that are mixed,
/// constant-current, constant-power and Z+P, each at `k` times its power.
fn scaling_network(k: f64, v_min: f64) -> NetworkSpec {
    let load = |s: C64, p: [f64; 3], q: [f64; 3]| Zip {
        v_ref: 240.0,
        s: s.scale(k),
        p,
        q,
        v_min,
    };
    spec(
        &["gnd", "s1", "s2", "a", "b", "c", "d", "k"],
        vec![
            src("v1", "s1", c(240.0, 0.0)),
            el(
                "th",
                ElementKind::TheveninSource {
                    pos: "s2".into(),
                    neg: "gnd".into(),
                    emf: polar(236.0, -4.0),
                    z: c(0.05, 0.2),
                },
            ),
            imp("z1", "s1", "a", c(0.2, 0.6)),
            imp("z2", "s2", "b", c(0.3, 0.5)),
            imp("zab", "a", "b", c(0.1, 0.2)),
            el(
                "ser",
                ElementKind::Series {
                    from: vec!["a".into(), "b".into()],
                    to: vec!["c".into(), "d".into()],
                    z: vec![c(0.15, 0.4), c(0.05, 0.15), c(0.05, 0.15), c(0.15, 0.4)],
                    shunt_half: Some(vec![
                        c(0.0, 1e-4),
                        c(0.0, -2e-5),
                        c(0.0, -2e-5),
                        c(0.0, 1e-4),
                    ]),
                },
            ),
            el(
                "tie",
                ElementKind::IdealConnection {
                    a: "d".into(),
                    b: "k".into(),
                },
            ),
            el(
                "draw",
                ElementKind::CurrentSource {
                    from: "k".into(),
                    to: "gnd".into(),
                    current: c(3.0, -1.0),
                },
            ),
            zip("za", "a", "gnd", load(c(6000.0, 2500.0), MIXED_P, MIXED_Q)),
            zip("zc", "c", "gnd", load(c(3000.0, 1000.0), I_ONLY, I_ONLY)),
            zip("zd", "d", "gnd", load(c(4000.0, 1500.0), P_ONLY, P_ONLY)),
            zip(
                "zk",
                "k",
                "gnd",
                load(c(1500.0, 700.0), [0.5, 0.0, 0.5], [0.2, 0.0, 0.8]),
            ),
        ],
    )
}

fn bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

fn bits_c(a: C64, b: C64) -> bool {
    bits(a.re, b.re) && bits(a.im, b.im)
}

/// Every computed terminal current, in element and terminal order.
fn currents(r: &NetworkReport) -> Vec<C64> {
    r.elements
        .iter()
        .flat_map(|e| match &e.currents {
            ElementCurrents::Computed(c) => c.clone(),
            ElementCurrents::Indeterminate(_) => Vec::new(),
        })
        .collect()
}

/// Every voltage, current, power and residual of `got` is bitwise that of
/// `base` mapped by `f`.
fn network_maps(base: &NetworkReport, got: &NetworkReport, f: Factors) -> bool {
    let pairs = |a: Vec<C64>, b: Vec<C64>, k: f64| {
        a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| bits_c(*y, x.scale(k)))
    };
    let names = base
        .node_voltages
        .iter()
        .map(|v| &v.node)
        .eq(got.node_voltages.iter().map(|v| &v.node));
    let volts = |r: &NetworkReport| r.node_voltages.iter().map(|v| v.voltage).collect();
    let powers = |r: &NetworkReport| r.elements.iter().filter_map(|e| e.power_absorbed).collect();
    let (br, gr) = (&base.residuals, &got.residuals);
    names
        && pairs(volts(base), volts(got), f.v)
        && pairs(currents(base), currents(got), f.i)
        && pairs(powers(base), powers(got), f.p)
        && bits(gr.kcl_max_abs, br.kcl_max_abs * f.i)
        && bits(gr.kcl_relative, br.kcl_relative)
        && match (br.power_balance_abs, gr.power_balance_abs) {
            (Some(b), Some(g)) => bits(g, b * f.p),
            _ => false,
        }
}

/// `got` is bitwise `base` mapped by `f`: the same outcome, labels and
/// work, every quantity mapped.
fn outcome_maps(base: &Outcome, got: &Outcome, f: Factors) -> bool {
    match (base, got) {
        (Ok(ContinuationOutcome::Reached(b)), Ok(ContinuationOutcome::Reached(g))) => {
            let (bs, gs) = (&b.steady_state, &g.steady_state);
            network_maps(&bs.network, &gs.network, f)
                && bs.stage == gs.stage
                && bs.newton_iterations == gs.newton_iterations
                && bs.branch_id == gs.branch_id
                && bits(
                    gs.achieved_voltage_update_v,
                    bs.achieved_voltage_update_v * f.v,
                )
                && bits(
                    gs.achieved_power_mismatch_va,
                    bs.achieved_power_mismatch_va * f.p,
                )
                && b.family == g.family
                && same_work(&b.trace, &g.trace, f)
        }
        (Ok(ContinuationOutcome::Fold(b)), Ok(ContinuationOutcome::Fold(g))) => {
            network_maps(&b.network, &g.network, f)
                && bits(g.nose_load_factor, b.nose_load_factor)
                && bits(g.nose_voltage_v, b.nose_voltage_v * f.v)
                && g.critical_node == b.critical_node
                && bits(
                    g.achieved_voltage_update_v,
                    b.achieved_voltage_update_v * f.v,
                )
                && bits(
                    g.achieved_power_mismatch_va,
                    b.achieved_power_mismatch_va * f.p,
                )
                && b.family == g.family
                && same_work(&b.trace, &g.trace, f)
        }
        _ => false,
    }
}

fn same_work(b: &fs_acnet::TraceStats, g: &fs_acnet::TraceStats, f: Factors) -> bool {
    b.accepted_steps == g.accepted_steps
        && b.rejected_steps == g.rejected_steps
        && b.corrector_iterations == g.corrector_iterations
        && b.bisections == g.bisections
        && bits(g.v_scale_v, b.v_scale_v * f.v)
}

/// A one-line summary of an outcome for the verdict detail.
fn summary(o: &Outcome) -> String {
    match o {
        Ok(ContinuationOutcome::Reached(r)) => format!(
            "Reached after {:?}, {} landing iterations",
            r.trace, r.steady_state.newton_iterations
        ),
        Ok(ContinuationOutcome::Fold(f)) => format!(
            "Fold at {} ({} V at {}) after {:?}",
            f.nose_load_factor, f.nose_voltage_v, f.critical_node, f.trace
        ),
        Err(e) => format!("{e:?}"),
    }
}

#[test]
fn per_unit_scaling_of_the_trace_and_the_nose() {
    let cases = [
        ("scaling-network-reached", scaling_network(1.0, 120.0)),
        ("scaling-network-fold", scaling_network(FOLD_K, 20.0)),
        ("b10-fold", b10(1.05)),
    ];
    for (name, base_spec) in cases {
        let base = trace_with(&base_spec, &CONTROLS);
        let kind_ok = match name {
            "scaling-network-reached" => matches!(base, Ok(ContinuationOutcome::Reached(_))),
            _ => matches!(base, Ok(ContinuationOutcome::Fold(_))),
        };
        verdict(&format!("o3/{name}/base"), kind_ok, &summary(&base));
        for relation in [1_u8, 2] {
            for s in [2.0, 0.5, 1_048_576.0, 1.0 / 1_048_576.0] {
                let f = factors(relation, s);
                let got = trace_with(&transform(&base_spec, f), &scaled_controls(f));
                verdict(
                    &format!("o3/{name}/relation-{relation}/s-{s:e}"),
                    outcome_maps(&base, &got, f),
                    &format!("base {}; scaled {}", summary(&base), summary(&got)),
                );
            }
        }
    }
}

/// The scaling network's loads at this multiple fold before the stated
/// level.
const FOLD_K: f64 = 8.0;

// ------------------------------------------------- balanced three-phase

const Z_N: C64 = c(0.2, 0.05);

/// Three 120 V phases (abc rotation) each behind App. B.10's impedance,
/// with a B.10 load at `fraction` of `P_max` from each line to the load
/// neutral, which returns to the source neutral (the reference) through
/// `Z_N`.
fn four_wire(fraction: f64) -> NetworkSpec {
    let mut elements = Vec::new();
    for (ph, deg) in [("a", 0.0), ("b", -120.0), ("c", 120.0)] {
        elements.push(src(&format!("v{ph}"), &format!("s{ph}"), polar(VS, deg)));
        elements.push(imp(
            &format!("line_{ph}"),
            &format!("s{ph}"),
            &format!("l{ph}"),
            ZL,
        ));
        elements.push(zip(
            &format!("load_{ph}"),
            &format!("l{ph}"),
            "nl",
            b10_load(fraction, 30.0),
        ));
    }
    elements.push(imp("neutral", "nl", "gnd", Z_N));
    spec(&["gnd", "sa", "sb", "sc", "la", "lb", "lc", "nl"], elements)
}

/// Each phase's line-to-neutral voltage magnitude at the load.
fn line_to_neutral(r: &NetworkReport) -> [f64; 3] {
    let n = voltage(r, "nl");
    ["la", "lb", "lc"].map(|p| (voltage(r, p) - n).abs())
}

#[test]
fn a_balanced_four_wire_y_is_b10_per_phase() {
    let out = trace_with(&four_wire(1.05), &CONTROLS);
    let want = 1.0 / 1.05;
    let ok = match &out {
        Ok(ContinuationOutcome::Fold(f)) => {
            ["la", "lb", "lc"].contains(&f.critical_node.as_str())
                && (f.nose_load_factor - want).abs() <= 1e-6 * want
                && line_to_neutral(&f.network)
                    .iter()
                    .all(|v| (v - nose_voltage()).abs() <= 1e-3)
        }
        _ => false,
    };
    verdict(
        "three-phase/balanced-nose-is-b10-per-phase",
        ok,
        &format!(
            "{}; |V_LN| {:?} V vs B.10's nose {} V",
            summary(&out),
            network(&out).map(line_to_neutral),
            nose_voltage()
        ),
    );
    let out = trace_with(&four_wire(0.95), &CONTROLS);
    let upper = upper_root(0.95 * p_max());
    let ok = match &out {
        Ok(ContinuationOutcome::Reached(r)) => {
            r.steady_state.branch_id == BranchId::UpperVoltageContinuation
                && line_to_neutral(&r.steady_state.network)
                    .iter()
                    .all(|v| (v - upper).abs() <= 1e-9)
        }
        _ => false,
    };
    verdict(
        "three-phase/balanced-reached-is-b10-upper-root",
        ok,
        &format!(
            "{}; |V_LN| {:?} V vs B.10's upper root {upper} V",
            summary(&out),
            network(&out).map(line_to_neutral)
        ),
    );
}

// ------------------------------------------- radial nose against an oracle

/// A 240 V source behind two line sections, a constant-power load at each
/// bus, every load at `k` times its stated power.
fn radial(k: f64) -> NetworkSpec {
    let load = |s: C64| Zip {
        v_ref: 240.0,
        s: s.scale(k),
        p: P_ONLY,
        q: P_ONLY,
        v_min: 1.0,
    };
    spec(
        &["gnd", "s", "b1", "b2"],
        vec![
            src("vs", "s", c(240.0, 0.0)),
            imp("l1", "s", "b1", c(0.1, 0.05)),
            imp("l2", "b1", "b2", c(0.3, 0.12)),
            zip("near", "b1", "gnd", load(c(8_000.0, 3_000.0))),
            zip("far", "b2", "gnd", load(c(10_000.0, 4_000.0))),
        ],
    )
}

/// The oracle's solver: Newton from the linear start, up to its cap.
const ORACLE: NonlinearControls = NonlinearControls {
    voltage_tol_v: 1e-9,
    power_tol_va: 1e-6,
    fixed_point_max_iterations: 0,
    anderson_depth: 0,
    newton_max_iterations: 100,
};

fn equilibrium(k: f64) -> Option<NetworkReport> {
    with_cx(&CancelGate::new(), |cx| {
        solve_nonlinear(&radial(k), &ORACLE, cx).ok()
    })
    .map(|r| r.network)
}

#[test]
fn a_radial_nose_matches_a_bisection_oracle_on_solve_nonlinear() {
    // The oracle never traces: it bisects the load multiple between one at
    // which solve_nonlinear reaches an equilibrium (1) and one at which it
    // does not (10), 60 times.
    let (mut lo, mut hi) = (1.0_f64, 10.0_f64);
    let bracketed = equilibrium(lo).is_some() && equilibrium(hi).is_none();
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if equilibrium(mid).is_some() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let oracle = lo / 10.0;
    let at_lo = equilibrium(lo);
    let out = trace_with(&radial(10.0), &CONTROLS);
    let ok = match (&out, &at_lo) {
        (Ok(ContinuationOutcome::Fold(f)), Some(n)) => {
            bracketed
                && f.critical_node == "b2"
                && (f.nose_load_factor - oracle).abs() <= 1e-6 * oracle
                && (f.nose_voltage_v - voltage(n, "b2").abs()).abs() <= 1e-3
        }
        _ => false,
    };
    verdict(
        "radial/nose-matches-the-oracle",
        ok,
        &format!(
            "trace {}; oracle load factor {oracle} (bracket [{}, {}]), |V_b2| there {} V",
            summary(&out),
            lo / 10.0,
            hi / 10.0,
            at_lo.map_or(f64::NAN, |n| voltage(&n, "b2").abs())
        ),
    );
}

// --------------------------------------------------- cancellation latency

/// App. B.10 at 1.2 `P_max` with a 40-rung resistive ladder hung off the
/// source (43 unknowns): a trace that folds at 1/1.2, slow enough to time.
fn ladder() -> NetworkSpec {
    let mut s = b10(1.2);
    for k in 0..40 {
        let here = format!("r{k}");
        let prev = if k == 0 {
            "s".to_string()
        } else {
            format!("r{}", k - 1)
        };
        s.elements
            .push(imp(&format!("rs{k}"), &prev, &here, c(0.5, 0.1)));
        s.elements
            .push(imp(&format!("rg{k}"), &here, "gnd", c(50.0, 5.0)));
        s.nodes.push(here);
    }
    s
}

/// Fixed steps of 0.02 (halving allowed), at most `max_steps`.
fn steps(max_steps: usize) -> ContinuationControls {
    ContinuationControls {
        initial_step: 0.02,
        max_step: 0.02,
        max_steps,
        ..TRACE
    }
}

fn timed(s: &NetworkSpec, trace: &ContinuationControls) -> (Outcome, std::time::Duration) {
    with_cx(&CancelGate::new(), |cx| {
        let started = std::time::Instant::now();
        let got = trace_load_family(s, &CONTROLS, trace, cx);
        (got, started.elapsed())
    })
}

/// Trace `s` on a worker thread and request cancellation `delay` after the
/// worker starts; the result and the worker's time.
fn cancelled_after(
    s: &NetworkSpec,
    trace: &ContinuationControls,
    delay: std::time::Duration,
) -> (std::thread::Result<Outcome>, std::time::Duration) {
    let gate = CancelGate::new();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let worker = scope.spawn(|| {
            with_cx(&gate, |cx| {
                let started = std::time::Instant::now();
                let _ = tx.send(());
                let got = trace_load_family(s, &CONTROLS, trace, cx);
                (got, started.elapsed())
            })
        });
        let _ = rx.recv();
        std::thread::sleep(delay);
        gate.request();
        match worker.join() {
            Ok((got, elapsed)) => (Ok(got), elapsed),
            Err(e) => (Err(e), std::time::Duration::MAX),
        }
    })
}

fn capped(o: &Outcome) -> bool {
    matches!(
        o,
        Err(AcNetError::NonConvergence {
            cause: fs_acnet::NonConvergenceCause::IterationCap,
            ..
        })
    )
}

#[test]
fn cancellation_ends_a_trace_at_its_next_poll() {
    // Traces capped at 2 and 8 steps are timed; uncapped, the trace runs
    // about 42 steps and the nose's bisections to a fold. The request is
    // made halfway between the capped times, during the third to eighth
    // step, and the trace must end within the time of six steps after it.
    let s = ladder();
    let (two, t2) = timed(&s, &steps(2));
    let (eight, t8) = timed(&s, &steps(8));
    let (all, t_all) = timed(&s, &steps(MAX_STEPS));
    let ran = match &all {
        Ok(ContinuationOutcome::Fold(f)) => f.trace.accepted_steps,
        _ => 0,
    };
    verdict(
        "cancel/ladder-trace-runs-past-eight-steps",
        capped(&two) && capped(&eight) && ran > 8,
        &format!(
            "2 steps {t2:?}, 8 steps {t8:?}, uncapped {t_all:?} ({})",
            summary(&all)
        ),
    );
    let six = t8.saturating_sub(t2);
    let delay = t2 + six / 2;
    let (got, elapsed) = cancelled_after(&s, &steps(MAX_STEPS), delay);
    verdict(
        "cancel/during-the-steps",
        matches!(got, Ok(Err(AcNetError::Cancelled))) && elapsed <= delay + six,
        &format!(
            "{got:?} after {elapsed:?}; requested {delay:?} (2 steps {t2:?}, 8 steps {t8:?}, uncapped {t_all:?})"
        ),
    );
}

const MAX_STEPS: usize = fs_acnet::MAX_CONTINUATION_STEPS;

// ------------------------------------------------------------ word scans

/// L-5's claim words, matched as whole tokens, case-insensitive.
const L5_WORDS: [&str; 6] = [
    "verified",
    "compliant",
    "certified",
    "guaranteed",
    "safe",
    "complete",
];

/// A trace finds a branch, not its stability: no report calls one "stable
/// upper branch" (B-W1-ACNET-15).
const STABILITY_WORDS: [&str; 2] = ["stable", "unstable"];

/// The lower-case alphanumeric tokens of `text`.
fn tokens(text: &str) -> Vec<String> {
    text.split(|ch: char| !ch.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

/// Every kind of report the nonlinear and continuation paths return: the
/// linear steady state, both `solve_nonlinear` stages, both trace
/// outcomes, and each refusal kind (Debug and Display).
fn report_texts() -> Vec<(&'static str, String)> {
    let fixed_point = NonlinearControls {
        fixed_point_max_iterations: 200,
        anderson_depth: 3,
        ..CONTROLS
    };
    let mut linear = b10(0.95);
    linear.elements[2] = imp("load", "bus", "gnd", c(1.2, 0.4));
    let mut floating = b10(0.5);
    floating.nodes.push("mid".into());
    floating.elements[2] = zip("upper", "bus", "mid", b10_load(0.3, 10.0));
    floating
        .elements
        .push(zip("lower", "mid", "gnd", b10_load(0.3, 10.0)));
    let mut minimum = b10(0.95);
    minimum.elements[2] = zip("load", "bus", "gnd", b10_load(0.95, 80.0));
    let stalled = ContinuationControls {
        initial_step: 0.5,
        min_step: 0.5,
        max_step: 0.5,
        ..TRACE
    };
    let two = NonlinearControls {
        newton_max_iterations: 2,
        ..CONTROLS
    };
    let bad = ContinuationControls {
        max_steps: 0,
        ..TRACE
    };
    let mut texts: Vec<(&'static str, String)> = Vec::new();
    with_cx(&CancelGate::new(), |cx| {
        texts.push(("linear", format!("{:?}", solve(&linear, cx))));
        for (name, controls) in [("newton", &CONTROLS), ("fixed-point", &fixed_point)] {
            texts.push((
                name,
                format!("{:?}", solve_nonlinear(&b10(0.95), controls, cx)),
            ));
        }
        let beyond = solve_nonlinear(&b10(1.05), &CONTROLS, cx);
        texts.push(("newton-non-convergence", format!("{beyond:?}")));
        if let Err(e) = beyond {
            texts.push(("newton-non-convergence-display", e.to_string()));
        }
        for (name, s, controls, trace) in [
            ("reached", b10(0.95), &CONTROLS, &TRACE),
            ("fold", b10(1.05), &CONTROLS, &TRACE),
            ("below-minimum", minimum, &CONTROLS, &TRACE),
            ("floating", floating, &CONTROLS, &TRACE),
            ("step-below-minimum", b10(0.95), &two, &stalled),
            ("bad-controls", b10(0.95), &CONTROLS, &bad),
        ] {
            let out = trace_load_family(&s, controls, trace, cx);
            texts.push((name, format!("{out:?}")));
            if let Err(e) = out {
                texts.push((name, e.to_string()));
            }
        }
    });
    texts
}

fn is_barred(token: &str) -> bool {
    token == "unverified" || L5_WORDS.contains(&token) || STABILITY_WORDS.contains(&token)
}

#[test]
fn no_report_says_unverified_or_uses_a_claim_word() {
    let planted = tokens("branch: Stable upper branch, dynamic_stability: NotAssessed");
    let caught: Vec<&String> = planted.iter().filter(|t| is_barred(t)).collect();
    verdict(
        "words/planted",
        caught == ["stable"],
        &format!("{caught:?} of {planted:?}"),
    );
    let texts = report_texts();
    let mut hits = Vec::new();
    let mut count = 0;
    for (name, text) in &texts {
        for t in tokens(text) {
            count += 1;
            if is_barred(&t) {
                hits.push(format!("{name}: {t}"));
            }
        }
    }
    let kinds_seen = texts.iter().any(|(_, t)| t.contains("Reached("))
        && texts.iter().any(|(_, t)| t.contains("Fold("))
        && texts.iter().any(|(_, t)| t.contains("StepBelowMinimum"))
        && texts
            .iter()
            .any(|(_, t)| t.contains("ConstantPowerBelowMinimumVoltage"))
        && texts.iter().any(|(_, t)| t.contains("Unsupported"))
        && texts
            .iter()
            .any(|(_, t)| t.contains("BadNonlinearControls"))
        && texts.iter().any(|(_, t)| t.contains("LineSearchStall"));
    verdict(
        "words/reports",
        kinds_seen && hits.is_empty() && count > 1000,
        &format!(
            "{} texts, {count} tokens, every report kind present: {kinds_seen}; hits {hits:?}",
            texts.len()
        ),
    );
}

#[test]
fn no_source_says_unverified() {
    // Every source file of the crate, in any case: the label was renamed
    // from `unverified` to `undetermined` (plan revision 4).
    let sources = [
        ("lib.rs", include_str!("../src/lib.rs")),
        ("solve.rs", include_str!("../src/solve.rs")),
        ("constraint.rs", include_str!("../src/constraint.rs")),
        ("fault.rs", include_str!("../src/fault.rs")),
        ("thevenin.rs", include_str!("../src/thevenin.rs")),
        ("zip.rs", include_str!("../src/zip.rs")),
        ("anderson.rs", include_str!("../src/anderson.rs")),
        ("nonlinear.rs", include_str!("../src/nonlinear.rs")),
        ("continuation.rs", include_str!("../src/continuation.rs")),
        ("line.rs", include_str!("../src/line.rs")),
        ("line/bundle.rs", include_str!("../src/line/bundle.rs")),
    ];
    let found: Vec<&str> = sources
        .iter()
        .filter(|(_, text)| text.to_ascii_lowercase().contains("unverified"))
        .map(|(name, _)| *name)
        .collect();
    verdict(
        "words/sources",
        found.is_empty(),
        &format!(
            "{} source files ({} bytes) scanned; containing \"unverified\": {found:?}",
            sources.len(),
            sources.iter().map(|(_, t)| t.len()).sum::<usize>()
        ),
    );
}
