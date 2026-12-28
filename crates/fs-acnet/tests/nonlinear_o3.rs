//! fs-acnet nonlinear steady state, B-W1-ACNET-04A slice 3: the O3
//! metamorphic relations of plan §6.3.5 with ZIP loads, and three-phase
//! cases.
//!
//! - Per-unit scaling, both exact relations. Every quantity in §6.3.5's
//!   preconditions table that 04A has is scaled: source EMFs, impedances,
//!   shunt admittances, current sources, each ZIP load's reference voltage,
//!   power and minimum voltage, and both tolerances. Relation 1 is
//!   `V x s, Z x s`: currents unchanged, power `x s`. Relation 2 is
//!   `V x s, Z x s^2`: currents `x 1/s`, power unchanged. At `s = 2`,
//!   `1/2`, `2^20` and `2^-20` the result is bitwise the mapped one with
//!   the same iteration counts, because power-of-two scaling commutes with
//!   rounding (the far scales expose any absolute threshold in volts,
//!   amperes or ohms). At `s = 1/120` and `13.8` it agrees to `1e-10`
//!   relative. Both stages are run. Two negative controls show transforms
//!   that are invalid, not solver failures.
//! - Load monotonicity, restricted (C066, R18.5). A test-side predicate
//!   (radial, resistive or lagging, line-to-neutral ZIP loads with
//!   nonnegative shares, one source) is asserted before the run; networks
//!   outside it are excluded, never failed.
//! - Three-phase: a balanced four-wire Y of App. B.10 loads is B.10 per
//!   phase with zero neutral current; a balanced delta is its per-phase
//!   equivalent; one loaded phase returns its whole current in the
//!   neutral; and an unbalanced four-wire case with a neutral impedance,
//!   for which no closed form is claimed, is checked only by the residuals
//!   and by the two stages' agreement.
//!
//! One JSONL verdict per case. No-claim boundary: these relations show
//! that the solver respects the network's units and symmetry on these
//! networks. They are not evidence about any real network, load model or
//! stability.

use fs_acnet::{
    AcNetError, Element, ElementCurrents, ElementKind, NetworkReport, NetworkSpec,
    NonlinearControls, NonlinearReport, PhasorConvention, solve_nonlinear,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, ExecMode, StreamKey};
use fs_math::c64::C64;

/// One JSONL verdict; the detail is written escaped.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/nonlinear-o3\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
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

const Z_ONLY: [f64; 3] = [1.0, 0.0, 0.0];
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

const CONTROLS: NonlinearControls = NonlinearControls {
    voltage_tol_v: 1e-11,
    power_tol_va: 1e-7,
    fixed_point_max_iterations: 200,
    anderson_depth: 3,
    newton_max_iterations: 30,
};

/// Newton from the linear start: no fixed-point iterations.
const NEWTON_ONLY: NonlinearControls = NonlinearControls {
    fixed_point_max_iterations: 0,
    ..CONTROLS
};

const STAGES: [(&str, NonlinearControls); 2] = [("fixed-point", CONTROLS), ("newton", NEWTON_ONLY)];

fn nonlinear(s: &NetworkSpec, controls: &NonlinearControls) -> Result<NonlinearReport, AcNetError> {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = fs_exec::Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 7,
                kernel_id: 4106,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        solve_nonlinear(s, controls, &cx)
    })
}

fn voltage(r: &NetworkReport, node: &str) -> C64 {
    r.node_voltages
        .iter()
        .find(|v| v.node == node)
        .map_or(c(f64::NAN, f64::NAN), |v| v.voltage)
}

/// The current into terminal `a` and the absorbed power of element `id`.
fn element(r: &NetworkReport, id: &str) -> (C64, C64) {
    let nan = c(f64::NAN, f64::NAN);
    r.elements
        .iter()
        .find(|e| e.id == id)
        .map_or((nan, nan), |e| {
            let i = match &e.currents {
                ElementCurrents::Computed(c) => c.first().copied().unwrap_or(nan),
                ElementCurrents::Indeterminate(_) => nan,
            };
            (i, e.power_absorbed.unwrap_or(nan))
        })
}

// App. B.10: V_s = 120 V behind R + jX = 0.3 + j0.1 ohm, PF 0.9 lagging.
const VS: f64 = 120.0;
const ZL: C64 = c(0.3, 0.1);

fn tan_phi() -> f64 {
    0.9_f64.acos().tan()
}

/// B.10's P_max for source `vs` behind `z` (the quartic's discriminant is
/// zero).
fn p_max(vs: f64, z: C64) -> f64 {
    let t = tan_phi();
    let a = 2.0 * (z.re + t * z.im);
    let b = (1.0 + t * t) * z.norm_sq();
    vs * vs / (a + 2.0 * b.sqrt())
}

/// The quartic's upper root `|V|` at load `p`, PF 0.9 lagging.
fn upper_root(vs: f64, z: C64, p: f64) -> f64 {
    let q = p * tan_phi();
    let b = 2.0 * (p * z.re + q * z.im) - vs * vs;
    let cc = (p * p + q * q) * z.norm_sq();
    ((-b + (b * b - 4.0 * cc).sqrt()) / 2.0).sqrt()
}

fn b10_load(p: f64, shares: [f64; 3], v_min: f64) -> Zip {
    Zip {
        v_ref: VS,
        s: c(p, p * tan_phi()),
        p: shares,
        q: shares,
        v_min,
    }
}

fn b10(m: Zip) -> NetworkSpec {
    spec(
        &["gnd", "s", "bus"],
        vec![
            src("vs", "s", c(VS, 0.0)),
            imp("line", "s", "bus", ZL),
            zip("load", "bus", "gnd", m),
        ],
    )
}

// ---------------------------------------------------------------------
// Per-unit scaling
// ---------------------------------------------------------------------

/// The factors of a per-unit transform: voltage, impedance, current and
/// power.
#[derive(Clone, Copy, Debug)]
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

/// `spec` under the transform `f`: every quantity of §6.3.5's
/// preconditions table that 04A has. `scale_v_min: false` is the invalid
/// transform that leaves each ZIP load's minimum voltage unscaled.
fn transform(spec: &NetworkSpec, f: Factors, scale_v_min: bool) -> NetworkSpec {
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
                if scale_v_min {
                    *v_min_v *= f.v;
                }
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

/// The tolerances under `f`: voltage `x v`, power `x p`.
fn scaled_controls(controls: &NonlinearControls, f: Factors) -> NonlinearControls {
    NonlinearControls {
        voltage_tol_v: controls.voltage_tol_v * f.v,
        power_tol_va: controls.power_tol_va * f.p,
        ..*controls
    }
}

/// A network with every element kind but the switch: an ideal and a
/// Thevenin source, a mesh of impedances, a two-conductor coupled series
/// branch with shunt admittance, an ideal tie, a current draw, and ZIP
/// loads with mixed, constant-current, constant-power and Z+P shares.
fn scaling_network() -> NetworkSpec {
    let load = |s: C64, p: [f64; 3], q: [f64; 3]| Zip {
        v_ref: 240.0,
        s,
        p,
        q,
        v_min: 120.0,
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

/// How far `got` is from `base` mapped by `f`.
struct Deviation {
    /// Largest voltage deviation relative to the mapped largest voltage.
    voltage: f64,
    /// The same for terminal currents.
    current: f64,
    /// The same for absorbed powers.
    power: f64,
    /// Every voltage, current, power, residual and achieved value is
    /// bitwise the mapped one, with the same stage and iteration counts.
    bitwise: bool,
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

/// Every reported absorbed power, in element order.
fn powers(r: &NetworkReport) -> Vec<C64> {
    r.elements.iter().filter_map(|e| e.power_absorbed).collect()
}

/// Which elements have computed currents and a reported power.
fn determined(r: &NetworkReport) -> Vec<(bool, bool)> {
    r.elements
        .iter()
        .map(|e| {
            (
                matches!(e.currents, ElementCurrents::Computed(_)),
                e.power_absorbed.is_some(),
            )
        })
        .collect()
}

/// The largest `|got - k base|` relative to `k max |base|`, and whether
/// every pair is bitwise `k base`.
fn deviation(base: &[C64], got: &[C64], k: f64) -> (f64, bool) {
    if base.len() != got.len() {
        return (f64::INFINITY, false);
    }
    let scale = base.iter().fold(0.0_f64, |m, v| m.max(v.abs())) * k.abs();
    let mut worst = 0.0_f64;
    let mut exact = true;
    for (&b, &g) in base.iter().zip(got) {
        let want = b.scale(k);
        worst = worst.max((g - want).abs());
        exact &= bits_c(g, want);
    }
    (worst / scale, exact)
}

fn compare(base: &NonlinearReport, got: &NonlinearReport, f: Factors) -> Deviation {
    let (bn, gn) = (&base.network, &got.network);
    let names = bn
        .node_voltages
        .iter()
        .map(|v| &v.node)
        .eq(gn.node_voltages.iter().map(|v| &v.node))
        && bn
            .elements
            .iter()
            .map(|e| &e.id)
            .eq(gn.elements.iter().map(|e| &e.id))
        && determined(bn) == determined(gn);
    let bv: Vec<C64> = bn.node_voltages.iter().map(|v| v.voltage).collect();
    let gv: Vec<C64> = gn.node_voltages.iter().map(|v| v.voltage).collect();
    let (voltage, v_exact) = deviation(&bv, &gv, f.v);
    let (current, i_exact) = deviation(&currents(bn), &currents(gn), f.i);
    let (power, p_exact) = deviation(&powers(bn), &powers(gn), f.p);
    let (br, gr) = (&bn.residuals, &gn.residuals);
    let residuals = bits(gr.kcl_max_abs, br.kcl_max_abs * f.i)
        && bits(gr.kcl_relative, br.kcl_relative)
        && match (br.power_balance_abs, gr.power_balance_abs) {
            (Some(b), Some(g)) => bits(g, b * f.p),
            _ => false,
        };
    let counts = base.stage == got.stage
        && base.fixed_point_iterations == got.fixed_point_iterations
        && base.newton_iterations == got.newton_iterations
        && bits(
            got.achieved_voltage_update_v,
            base.achieved_voltage_update_v * f.v,
        )
        && bits(
            got.achieved_power_mismatch_va,
            base.achieved_power_mismatch_va * f.p,
        );
    Deviation {
        voltage,
        current,
        power,
        bitwise: names && v_exact && i_exact && p_exact && residuals && counts,
    }
}

#[test]
fn per_unit_scaling_both_relations() {
    let base_spec = scaling_network();
    for (stage, controls) in STAGES {
        let base = nonlinear(&base_spec, &controls);
        let Ok(base) = &base else {
            verdict(
                &format!("scaling/base-{stage}"),
                false,
                &format!("{base:?}"),
            );
            return;
        };
        for relation in [1_u8, 2] {
            for (name, s, exact) in [
                ("2", 2.0, true),
                ("half", 0.5, true),
                ("2-pow-20", 1_048_576.0, true),
                ("2-pow-minus-20", 1.0 / 1_048_576.0, true),
                ("1-over-120", 1.0 / 120.0, false),
                ("13.8", 13.8, false),
            ] {
                let f = factors(relation, s);
                let got = nonlinear(
                    &transform(&base_spec, f, true),
                    &scaled_controls(&controls, f),
                );
                let case = format!(
                    "scaling/relation-{relation}-s-{name}-{stage}-{}",
                    if exact { "bitwise" } else { "1e-10" }
                );
                let Ok(r) = &got else {
                    verdict(&case, false, &format!("{got:?}"));
                    return;
                };
                let d = compare(base, r, f);
                let pass = if exact {
                    d.bitwise
                } else {
                    d.voltage <= 1e-10 && d.current <= 1e-10 && d.power <= 1e-10
                };
                verdict(
                    &case,
                    pass,
                    &format!(
                        "{f:?}: bitwise {}, relative deviations voltage {:e}, current {:e}, power {:e}; iterations {}+{} (base {}+{})",
                        d.bitwise,
                        d.voltage,
                        d.current,
                        d.power,
                        r.fixed_point_iterations,
                        r.newton_iterations,
                        base.fixed_point_iterations,
                        base.newton_iterations
                    ),
                );
            }
        }
    }
}

#[test]
fn a_refusal_scales_with_the_network() {
    // B.10 at 0.95 P_max with v_min 80 V is refused at the upper root
    // (73.5 V). Under both relations at s = 2, with v_min scaled, the
    // refusal names the same load at exactly twice the voltage.
    let pm = p_max(VS, ZL);
    let base_spec = b10(b10_load(0.95 * pm, P_ONLY, 80.0));
    let base = nonlinear(&base_spec, &CONTROLS);
    for relation in [1_u8, 2] {
        let f = factors(relation, 2.0);
        let got = nonlinear(
            &transform(&base_spec, f, true),
            &scaled_controls(&CONTROLS, f),
        );
        let pass = match (&base, &got) {
            (
                Err(AcNetError::ConstantPowerBelowMinimumVoltage {
                    element: e0,
                    voltage_v: v0,
                    v_min_v: m0,
                }),
                Err(AcNetError::ConstantPowerBelowMinimumVoltage {
                    element,
                    voltage_v,
                    v_min_v,
                }),
            ) => e0 == element && bits(*voltage_v, v0 * 2.0) && bits(*v_min_v, m0 * 2.0),
            _ => false,
        };
        verdict(
            &format!("scaling/refusal-relation-{relation}-s-2-bitwise"),
            pass,
            &format!("{base:?} -> {got:?}"),
        );
    }
}

#[test]
fn invalid_transforms_are_not_solver_failures() {
    // App. G: "V x s, Z x s^2, currents unchanged" is false. The complete
    // relation-2 transform at s = 2 halves every current, so a test
    // asserting unchanged currents would fail a correct solver.
    let base_spec = scaling_network();
    let base = nonlinear(&base_spec, &CONTROLS);
    let f = factors(2, 2.0);
    let got = nonlinear(
        &transform(&base_spec, f, true),
        &scaled_controls(&CONTROLS, f),
    );
    let moved = match (&base, &got) {
        (Ok(b), Ok(g)) => deviation(&currents(&b.network), &currents(&g.network), 1.0).0,
        _ => f64::NAN,
    };
    verdict(
        "invalid-transform/app-g-v-s-z-s2-currents-unchanged-is-false",
        moved > 0.1,
        &format!(
            "invalid transform, not a solver failure: under V x 2, Z x 4 the currents moved by {moved:e} of the largest (relation 2 gives x 1/2)"
        ),
    );

    // Leaving v_min unscaled is the other invalid transform. B.10 with
    // v_min 80 V is refused at 73.5 V; at s = 2 with v_min still 80 V
    // (it should be 160 V) the doubled root 147.1 V is accepted.
    let pm = p_max(VS, ZL);
    let refused = b10(b10_load(0.95 * pm, P_ONLY, 80.0));
    let f = factors(1, 2.0);
    let base = nonlinear(&refused, &CONTROLS);
    let got = nonlinear(
        &transform(&refused, f, false),
        &scaled_controls(&CONTROLS, f),
    );
    let accepted = got
        .as_ref()
        .map_or(f64::NAN, |r| voltage(&r.network, "bus").abs());
    verdict(
        "invalid-transform/v-min-left-unscaled-changes-the-answer",
        matches!(
            base,
            Err(AcNetError::ConstantPowerBelowMinimumVoltage { .. })
        ) && (accepted - 2.0 * upper_root(VS, ZL, 0.95 * pm)).abs() <= 1e-9,
        &format!(
            "invalid transform, not a solver failure: base {base:?}; with v_min unscaled at s = 2, |V| {accepted} V is accepted"
        ),
    );
}

// ---------------------------------------------------------------------
// Load monotonicity, restricted
// ---------------------------------------------------------------------

/// Why `spec` is outside the restricted load-monotonicity class (§6.3.5,
/// C066, R18.5), or `None` inside it: exactly one ideal source, at the
/// reference; impedances resistive or lagging (no capacitors); ZIP loads
/// line-to-neutral, resistive or lagging, with nonnegative shares; no
/// other element kinds (current-limited or controlled sources, switched
/// elements and couplings are outside); and a radial (loop-free) series
/// network. A network outside the class belongs to another test class; it
/// is never a monotonicity failure.
fn outside_monotonicity_class(spec: &NetworkSpec) -> Option<String> {
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let index = |name: &str| spec.nodes.iter().position(|n| n == name);
    let mut parent: Vec<usize> = (0..spec.nodes.len()).collect();
    let mut sources = 0;
    for e in &spec.elements {
        match &e.kind {
            ElementKind::IdealSource { neg, .. } if *neg == spec.reference => sources += 1,
            ElementKind::Impedance { a, b, z } => {
                if z.re < 0.0 || z.im < 0.0 {
                    return Some(format!(
                        "{}: capacitive or negative-resistance impedance",
                        e.id
                    ));
                }
                if *a != spec.reference && *b != spec.reference {
                    let (Some(ia), Some(ib)) = (index(a), index(b)) else {
                        return Some(format!("{}: undeclared node", e.id));
                    };
                    let (ra, rb) = (find(&mut parent, ia), find(&mut parent, ib));
                    if ra == rb {
                        return Some(format!("{}: closes a loop (meshed network)", e.id));
                    }
                    parent[ra] = rb;
                }
            }
            ElementKind::ZipLoad {
                b,
                s_ref_va,
                zip_p,
                zip_q,
                ..
            } => {
                if *b != spec.reference {
                    return Some(format!("{}: not line-to-neutral", e.id));
                }
                if s_ref_va.re < 0.0 || s_ref_va.im < 0.0 {
                    return Some(format!("{}: leading or generating load", e.id));
                }
                if zip_p.iter().chain(zip_q).any(|&x| x < 0.0) {
                    return Some(format!("{}: negative ZIP share", e.id));
                }
            }
            _ => return Some(format!("{}: element kind outside the class", e.id)),
        }
    }
    (sources != 1).then(|| format!("{sources} sources, not one"))
}

/// A radial 240 V feeder with a lateral: lagging ZIP loads of every share
/// mix, each scaled by `k`.
fn feeder(k: f64, extra: Vec<Element>) -> NetworkSpec {
    let load = |s: C64, p: [f64; 3], q: [f64; 3]| Zip {
        v_ref: 240.0,
        s: s.scale(k),
        p,
        q,
        v_min: 100.0,
    };
    let mut elements = vec![
        src("v", "s", c(240.0, 0.0)),
        imp("l1", "s", "b1", c(0.1, 0.3)),
        imp("l2", "b1", "b2", c(0.15, 0.35)),
        imp("l3", "b2", "b3", c(0.2, 0.3)),
        imp("l4", "b1", "b4", c(0.25, 0.2)),
        zip("z1", "b1", "gnd", load(c(8000.0, 3000.0), MIXED_P, MIXED_Q)),
        zip("z2", "b2", "gnd", load(c(5000.0, 2000.0), P_ONLY, P_ONLY)),
        zip("z3", "b3", "gnd", load(c(4000.0, 1000.0), I_ONLY, I_ONLY)),
        zip("z4", "b4", "gnd", load(c(3000.0, 1500.0), Z_ONLY, Z_ONLY)),
    ];
    elements.extend(extra);
    spec(&["gnd", "s", "b1", "b2", "b3", "b4"], elements)
}

#[test]
fn load_monotonicity_on_radial_lagging_feeders() {
    let inside = outside_monotonicity_class(&feeder(1.0, Vec::new()));
    verdict(
        "monotonicity/predicate-admits-the-radial-lagging-feeder",
        inside.is_none(),
        &format!("{inside:?}"),
    );
    let ks = [0.25, 0.5, 0.75, 1.0, 1.25];
    for (stage, controls) in STAGES {
        let mut rows: Vec<Vec<f64>> = Vec::new();
        let mut failure = None;
        for k in ks {
            match nonlinear(&feeder(k, Vec::new()), &controls) {
                Ok(r) => rows.push(
                    ["b1", "b2", "b3", "b4"]
                        .iter()
                        .map(|n| voltage(&r.network, n).abs())
                        .collect(),
                ),
                Err(e) => failure = Some(format!("k {k}: {e:?}")),
            }
        }
        let monotone = failure.is_none()
            && rows.len() == ks.len()
            && rows
                .windows(2)
                .all(|w| w[1].iter().zip(&w[0]).all(|(b, a)| b < a));
        verdict(
            &format!("monotonicity/raising-every-load-lowers-every-voltage-{stage}"),
            monotone,
            &format!("k {ks:?}: |V| of b1..b4 {rows:?}; {failure:?}"),
        );
    }

    // Networks outside the class are excluded before any run: a capacitor
    // bank, a leading load, a loop. Never a monotonicity failure.
    let excluded = [
        (
            "capacitor-bank",
            feeder(1.0, vec![imp("cap", "b3", "gnd", c(0.0, -20.0))]),
        ),
        (
            "leading-load",
            feeder(
                1.0,
                vec![zip(
                    "lead",
                    "b4",
                    "gnd",
                    Zip {
                        v_ref: 240.0,
                        s: c(1000.0, -800.0),
                        p: Z_ONLY,
                        q: Z_ONLY,
                        v_min: 100.0,
                    },
                )],
            ),
        ),
        (
            "meshed",
            feeder(1.0, vec![imp("tie", "b3", "b4", c(0.3, 0.3))]),
        ),
    ];
    for (name, s) in excluded {
        let why = outside_monotonicity_class(&s);
        verdict(
            &format!("monotonicity/excluded-{name}"),
            why.is_some(),
            &format!(
                "excluded by the predicate ({why:?}): a different test class, never a monotonicity failure"
            ),
        );
    }
}

// ---------------------------------------------------------------------
// Three-phase
// ---------------------------------------------------------------------

/// A four-wire Y: 120 V phases (abc) behind ZL each, loads from each
/// phase to the load neutral `nl`, and the neutral `z_n` back to the
/// source neutral (the reference). `loads[k]` is phase k's load, if any.
fn four_wire(loads: &[Option<Zip>; 3], z_n: C64) -> NetworkSpec {
    let mut elements = Vec::new();
    for (k, (ph, deg)) in [("a", 0.0), ("b", -120.0), ("c", 120.0)].iter().enumerate() {
        elements.push(src(&format!("v{ph}"), &format!("s{ph}"), polar(VS, *deg)));
        elements.push(imp(
            &format!("line_{ph}"),
            &format!("s{ph}"),
            &format!("l{ph}"),
            ZL,
        ));
        if let Some(m) = loads[k] {
            elements.push(zip(&format!("load_{ph}"), &format!("l{ph}"), "nl", m));
        }
    }
    elements.push(imp("neutral", "nl", "gnd", z_n));
    spec(&["gnd", "sa", "sb", "sc", "la", "lb", "lc", "nl"], elements)
}

const Z_N: C64 = c(0.2, 0.05);

#[test]
fn balanced_four_wire_is_b10_per_phase_with_no_neutral_current() {
    let pm = p_max(VS, ZL);
    let m = b10_load(0.95 * pm, P_ONLY, 30.0);
    let upper = upper_root(VS, ZL, 0.95 * pm);
    let s = four_wire(&[Some(m); 3], Z_N);
    for (stage, controls) in STAGES {
        let got = nonlinear(&s, &controls);
        let pass = got.as_ref().is_ok_and(|r| {
            let n = voltage(&r.network, "nl");
            let va = voltage(&r.network, "la") - n;
            let vb = voltage(&r.network, "lb") - n;
            let vc = voltage(&r.network, "lc") - n;
            let (ia, _) = element(&r.network, "load_a");
            let (i_n, _) = element(&r.network, "neutral");
            [va, vb, vc].iter().all(|v| (v.abs() - upper).abs() <= 1e-9)
                && (vb - va * polar(1.0, -120.0)).abs() <= 1e-9
                && (vc - va * polar(1.0, 120.0)).abs() <= 1e-9
                && i_n.abs() <= 1e-9 * ia.abs()
        });
        verdict(
            &format!("three-phase/balanced-four-wire-b10-per-phase-{stage}"),
            pass,
            &format!("closed form {upper} V per phase; {got:?}"),
        );
    }
}

#[test]
fn balanced_delta_is_its_per_phase_equivalent() {
    // Each leg absorbs S at the line-to-line voltage; the per-phase
    // equivalent is S per phase at the line-to-neutral voltage, behind ZL
    // from 120 V: B.10 at that S, and |V_LL| = sqrt(3) |V_LN|.
    let p = 0.9 * p_max(VS, ZL);
    let rt3 = 3.0_f64.sqrt();
    let m = Zip {
        v_ref: VS * rt3,
        s: c(p, p * tan_phi()),
        p: P_ONLY,
        q: P_ONLY,
        v_min: 60.0,
    };
    let mut elements = Vec::new();
    for (ph, deg) in [("a", 0.0), ("b", -120.0), ("c", 120.0)] {
        elements.push(src(&format!("v{ph}"), &format!("s{ph}"), polar(VS, deg)));
        elements.push(imp(
            &format!("line_{ph}"),
            &format!("s{ph}"),
            &format!("l{ph}"),
            ZL,
        ));
    }
    elements.push(zip("ab", "la", "lb", m));
    elements.push(zip("bc", "lb", "lc", m));
    elements.push(zip("ca", "lc", "la", m));
    let s = spec(&["gnd", "sa", "sb", "sc", "la", "lb", "lc"], elements);
    let line_to_line = rt3 * upper_root(VS, ZL, p);
    for (stage, controls) in STAGES {
        let got = nonlinear(&s, &controls);
        let pass = got.as_ref().is_ok_and(|r| {
            let v = |n: &str| voltage(&r.network, n);
            let legs = [
                ("ab", v("la") - v("lb")),
                ("bc", v("lb") - v("lc")),
                ("ca", v("lc") - v("la")),
            ];
            legs.iter().all(|(id, vll)| {
                let (_, s_leg) = element(&r.network, id);
                (vll.abs() - line_to_line).abs() <= 1e-9 && (s_leg - m.s).abs() <= 1e-9 * m.s.abs()
            })
        });
        verdict(
            &format!("three-phase/balanced-delta-per-phase-equivalent-{stage}"),
            pass,
            &format!("closed form |V_LL| {line_to_line} V; {got:?}"),
        );
    }
}

#[test]
fn one_loaded_phase_returns_its_current_in_the_neutral() {
    let pm = p_max(VS, ZL);
    let s = four_wire(&[Some(b10_load(0.5 * pm, P_ONLY, 30.0)), None, None], Z_N);
    let got = nonlinear(&s, &CONTROLS);
    let pass = got.as_ref().is_ok_and(|r| {
        let (ia, _) = element(&r.network, "load_a");
        let (i_n, _) = element(&r.network, "neutral");
        (i_n - ia).abs() <= 1e-9 * ia.abs() && ia.abs() > 1.0
    });
    verdict(
        "three-phase/one-loaded-phase-neutral-current-equals-phase-current",
        pass,
        &format!("{got:?}"),
    );
}

#[test]
fn unbalanced_four_wire_no_closed_form_claimed() {
    // Unequal loads of different share mixes and a neutral impedance shift
    // the load neutral. No closed form is claimed: the checks are the KCL
    // and power-balance residuals, the neutral's KCL, and the two stages'
    // agreement on every node voltage. The loads are kept well inside
    // loadability: the neutral impedance is in series with every phase's
    // unbalanced share, so B.10's P_max per phase no longer applies.
    let pm = p_max(VS, ZL);
    let s = four_wire(
        &[
            Some(b10_load(0.4 * pm, P_ONLY, 30.0)),
            Some(Zip {
                p: MIXED_P,
                q: MIXED_Q,
                ..b10_load(0.25 * pm, P_ONLY, 30.0)
            }),
            Some(b10_load(0.15 * pm, I_ONLY, 30.0)),
        ],
        Z_N,
    );
    let fixed = nonlinear(&s, &CONTROLS);
    let newton = nonlinear(&s, &NEWTON_ONLY);
    let (pass, detail) = match (&fixed, &newton) {
        (Ok(f), Ok(n)) => {
            let names = f.network.node_voltages.iter().map(|v| &v.node).eq(n
                .network
                .node_voltages
                .iter()
                .map(|v| &v.node));
            let apart = f
                .network
                .node_voltages
                .iter()
                .zip(&n.network.node_voltages)
                .fold(0.0_f64, |m, (a, b)| m.max((a.voltage - b.voltage).abs()));
            let residuals: Vec<(f64, Option<f64>)> = [f, n]
                .iter()
                .map(|r| {
                    (
                        r.network.residuals.kcl_relative,
                        r.network.residuals.power_balance_relative,
                    )
                })
                .collect();
            let closed = residuals
                .iter()
                .all(|(k, p)| *k <= 1e-9 && p.is_some_and(|p| p <= 1e-9));
            let (ia, _) = element(&f.network, "load_a");
            let (ib, _) = element(&f.network, "load_b");
            let (ic, _) = element(&f.network, "load_c");
            let (i_n, _) = element(&f.network, "neutral");
            let neutral_kcl = (i_n - (ia + ib + ic)).abs() / ia.abs();
            let shift = voltage(&f.network, "nl").abs();
            let phases: Vec<f64> = ["la", "lb", "lc"]
                .iter()
                .map(|p| (voltage(&f.network, p) - voltage(&f.network, "nl")).abs())
                .collect();
            (
                names && apart <= 1e-9 && closed && neutral_kcl <= 1e-9 && shift > 0.1,
                format!(
                    "no closed form claimed; stages {}+{} and {}+{} iterations agree to {apart:e} V; \
                     residuals (kcl, power balance) relative {residuals:?}; neutral KCL {neutral_kcl:e} \
                     of |I_a| {}; neutral shift {shift} V; |V_LN| a, b, c {phases:?}",
                    f.fixed_point_iterations,
                    f.newton_iterations,
                    n.fixed_point_iterations,
                    n.newton_iterations,
                    ia.abs()
                ),
            )
        }
        _ => (false, format!("fixed point {fixed:?}; newton {newton:?}")),
    };
    verdict(
        "three-phase/unbalanced-four-wire-no-closed-form-claimed-stages-agree",
        pass,
        &detail,
    );
}
