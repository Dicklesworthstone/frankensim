//! fs-acnet nonlinear steady state (B-W1-ACNET-04A slice 1): ZIP loads by
//! fixed-point current injection with Anderson acceleration. O1 oracles are
//! closed forms computed here, independently of the solver: App. B.10's
//! two-bus constant-power quartic (P_max, the nose and both roots at
//! 0.95 P_max against the printed values), the constant-impedance voltage
//! divider, the constant-current-magnitude circle, and a scalar root for a
//! mixed ZIP load. O0: an all-impedance ZIP load and a network without one
//! are the linear solve; KCL and power balance close at the tolerances.
//! Refusals carry their typed errors; G4 cancellation and G5 determinism.
//! One JSONL verdict per case.
//!
//! No-claim boundary: these cases show that the iteration reaches the
//! equilibria of small networks with known answers. They are not evidence
//! that any real load is a ZIP load, that a reported equilibrium is the one
//! a real system settles at, or that it is dynamically stable
//! (`dynamic_stability: not_assessed`).

use fs_acnet::{
    AcNetError, BranchId, DynamicStability, Element, ElementCurrents, ElementKind,
    MAX_ANDERSON_DEPTH, MAX_NONLINEAR_ITERATIONS, NetworkReport, NetworkSpec, NonlinearControls,
    NonlinearReport, NonlinearStage, PhasorConvention, assemble, factor, solve,
    solve_constraint_stamped, solve_nonlinear,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

/// One JSONL verdict; the detail is written escaped.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/nonlinear\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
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
                kernel_id: 4104,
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
    max_iterations: 200,
    anderson_depth: 3,
};

fn nonlinear(s: &NetworkSpec, controls: &NonlinearControls) -> Result<NonlinearReport, AcNetError> {
    with_cx(&CancelGate::new(), |cx| solve_nonlinear(s, controls, cx))
}

fn linear(s: &NetworkSpec) -> Result<NetworkReport, AcNetError> {
    with_cx(&CancelGate::new(), |cx| solve(s, cx))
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

/// B.10's P_max for source `vs` behind `z`: the quartic's discriminant is
/// zero, `(a P - Vs^2)^2 = 4 b P^2` with `a = 2(R + tX)`,
/// `b = (1 + t^2)(R^2 + X^2)`.
fn p_max(vs: f64, z: C64) -> f64 {
    let t = tan_phi();
    let a = 2.0 * (z.re + t * z.im);
    let b = (1.0 + t * t) * z.norm_sq();
    vs * vs / (a + 2.0 * b.sqrt())
}

/// The quartic's two roots `|V|` (upper, lower) at load `p`, PF 0.9 lagging.
fn roots(vs: f64, z: C64, p: f64) -> (f64, f64) {
    let q = p * tan_phi();
    let b = 2.0 * (p * z.re + q * z.im) - vs * vs;
    let cc = (p * p + q * q) * z.norm_sq();
    let d = (b * b - 4.0 * cc).sqrt();
    (((-b + d) / 2.0).sqrt(), ((-b - d) / 2.0).sqrt())
}

/// The B.10 two-bus network with load model `m` on `bus`.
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

fn b10_load(p: f64, shares: [f64; 3], v_min: f64) -> Zip {
    Zip {
        v_ref: VS,
        s: c(p, p * tan_phi()),
        p: shares,
        q: shares,
        v_min,
    }
}

/// The labels and achieved values every converged report carries.
fn labels_hold(r: &NonlinearReport, controls: &NonlinearControls) -> bool {
    r.stage == NonlinearStage::FixedPoint
        && r.newton_iterations == 0
        && r.branch_id == BranchId::Undetermined
        && r.dynamic_stability == DynamicStability::NotAssessed
        && r.controls == *controls
        && r.achieved_voltage_update_v <= controls.voltage_tol_v
        && r.achieved_power_mismatch_va <= controls.power_tol_va
        && r.fixed_point_iterations >= 1
        && r.fixed_point_iterations <= controls.max_iterations
        && r.network.domain.model == "nonlinear-phasor-zip-v1"
}

#[test]
fn b10_constant_power_load_reaches_the_upper_root() {
    let pm = p_max(VS, ZL);
    let t = tan_phi();
    let nose = ((VS * VS - 2.0 * pm * (ZL.re + t * ZL.im)) / 2.0).sqrt();
    let (upper, lower) = roots(VS, ZL, 0.95 * pm);
    verdict(
        "b10/closed-form-matches-the-printed-values",
        (pm - 10_288.706_904).abs() <= 1e-6
            && (nose - 60.125_561_207).abs() <= 1e-9
            && (upper - 73.535_697_240).abs() <= 1e-9
            && (lower - 46.702_881_510).abs() <= 1e-9,
        &format!("P_max {pm} W, nose {nose} V, roots {upper} V, {lower} V"),
    );

    let m = b10_load(0.95 * pm, P_ONLY, 30.0);
    let mut iterations = Vec::new();
    for depth in [0, 3, 5] {
        let controls = NonlinearControls {
            anderson_depth: depth,
            ..CONTROLS
        };
        let got = nonlinear(&b10(m), &controls);
        let Ok(r) = &got else {
            verdict(
                &format!("b10/fixed-point-depth-{depth}"),
                false,
                &format!("{got:?}"),
            );
            return;
        };
        let v = voltage(&r.network, "bus");
        let (i, s_load) = element(&r.network, "load");
        let kcl_va = r.network.residuals.kcl_max_abs * v.abs();
        let balance = r.network.residuals.power_balance_abs.unwrap_or(f64::NAN);
        verdict(
            &format!("b10/fixed-point-depth-{depth}-upper-root"),
            (v.abs() - 73.535_697_240).abs() <= 1e-9
                && (v.abs() - upper).abs() <= 1e-9
                && (s_load - m.s).abs() <= 1e-9 * m.s.abs()
                && (i.abs() - m.s.abs() / v.abs()).abs() <= 1e-9 * i.abs()
                && labels_hold(r, &controls)
                && kcl_va <= r.achieved_power_mismatch_va + 1e-9
                && balance <= 10.0 * controls.power_tol_va,
            &format!(
                "|V| {} V (closed form {upper}), S {s_load:?}, {} iterations, update {} V, mismatch {} VA, KCL {kcl_va} VA, balance {balance} VA",
                v.abs(),
                r.fixed_point_iterations,
                r.achieved_voltage_update_v,
                r.achieved_power_mismatch_va
            ),
        );
        iterations.push(r.fixed_point_iterations);
    }
    verdict(
        "b10/anderson-cuts-iterations",
        iterations.len() == 3 && iterations[1] < iterations[0] && iterations[2] < iterations[0],
        &format!("depth 0, 3, 5: {iterations:?}"),
    );
}

#[test]
fn constant_impedance_load_is_the_voltage_divider() {
    let pm = p_max(VS, ZL);
    let m = b10_load(0.95 * pm, Z_ONLY, 30.0);
    let got = nonlinear(&b10(m), &CONTROLS);
    let z_load = c(VS * VS, 0.0) / m.s.conj();
    let divider = c(VS, 0.0) * z_load / (z_load + ZL);
    let lin = linear(&spec(
        &["gnd", "s", "bus"],
        vec![
            src("vs", "s", c(VS, 0.0)),
            imp("line", "s", "bus", ZL),
            imp("load", "bus", "gnd", z_load),
        ],
    ));
    let detail = format!("{got:?} vs divider {divider:?}");
    let pass = match (&got, &lin) {
        (Ok(r), Ok(l)) => {
            let v = voltage(&r.network, "bus");
            let (i, _) = element(&r.network, "load");
            let (il, _) = element(l, "load");
            (v - divider).abs() <= 1e-12 * divider.abs()
                && (v - voltage(l, "bus")).abs() <= 1e-12 * divider.abs()
                && (i - il).abs() <= 1e-12 * il.abs()
                && r.fixed_point_iterations == 1
                && r.achieved_voltage_update_v == 0.0
                && labels_hold(r, &CONTROLS)
        }
        _ => false,
    };
    verdict(
        "divider/one-solve-equals-closed-form-and-linear",
        pass,
        &detail,
    );
}

#[test]
fn constant_current_magnitude_matches_its_closed_form() {
    // |V| e^(j th) + Z I0 e^(j(th - phi)) = Vs, so | |V| + Z I0 e^(-j phi) | = Vs.
    let pm = p_max(VS, ZL);
    let m = b10_load(0.95 * pm, I_ONLY, 30.0);
    let i0 = m.s.abs() / m.v_ref;
    let phi = m.s.im.atan2(m.s.re);
    let w = ZL * polar(i0, -phi.to_degrees());
    let closed = -w.re + (VS * VS - w.im * w.im).sqrt();
    let got = nonlinear(&b10(m), &CONTROLS);
    let pass = got.as_ref().is_ok_and(|r| {
        let v = voltage(&r.network, "bus");
        let (i, _) = element(&r.network, "load");
        let displacement = (v * i.conj()).im.atan2((v * i.conj()).re);
        (v.abs() - closed).abs() <= 1e-9
            && (i.abs() - i0).abs() <= 1e-12 * i0
            && (displacement - phi).abs() <= 1e-12
            && labels_hold(r, &CONTROLS)
    });
    verdict(
        "constant-current/closed-form-magnitude-and-displacement",
        pass,
        &format!("closed form {closed} V; {got:?}"),
    );
}

#[test]
fn constant_current_follows_the_source_angle_a_fixed_phasor_does_not() {
    // [R17]: rotating the source by 30 degrees rotates the ZIP load's whole
    // solution; a fixed-phasor current source of the same unrotated current
    // gives a different |V|.
    let pm = p_max(VS, ZL);
    let m = b10_load(0.5 * pm, I_ONLY, 30.0);
    let rotated = |deg: f64| {
        spec(
            &["gnd", "s", "bus"],
            vec![
                src("vs", "s", polar(VS, deg)),
                imp("line", "s", "bus", ZL),
                zip("load", "bus", "gnd", m),
            ],
        )
    };
    let base = nonlinear(&rotated(0.0), &CONTROLS);
    let turned = nonlinear(&rotated(30.0), &CONTROLS);
    let detail = format!("{base:?} / {turned:?}");
    let pass = match (&base, &turned) {
        (Ok(a), Ok(b)) => {
            let (va, vb) = (voltage(&a.network, "bus"), voltage(&b.network, "bus"));
            let (ia, _) = element(&a.network, "load");
            let fixed = linear(&spec(
                &["gnd", "s", "bus"],
                vec![
                    src("vs", "s", polar(VS, 30.0)),
                    imp("line", "s", "bus", ZL),
                    el(
                        "load",
                        ElementKind::CurrentSource {
                            from: "bus".into(),
                            to: "gnd".into(),
                            current: ia,
                        },
                    ),
                ],
            ));
            let vf = fixed
                .as_ref()
                .map_or(c(f64::NAN, 0.0), |l| voltage(l, "bus"));
            (vb - va * polar(1.0, 30.0)).abs() <= 1e-9
                && (vb.abs() - va.abs()).abs() <= 1e-9
                && (vf.abs() - vb.abs()).abs() > 1.0
        }
        _ => false,
    };
    verdict("constant-current/angle-follows-the-source", pass, &detail);
}

/// `S(u)` of model `m` at `|V| = u`.
fn zip_power(m: Zip, u: f64) -> C64 {
    let r = u / m.v_ref;
    let share = |k: usize, f: f64| c(m.s.re * m.p[k] * f, m.s.im * m.q[k] * f);
    share(0, r * r) + share(1, r) + share(2, 1.0)
}

/// The upper root of `Vs u = | u^2 + Z conj(S(u)) |` by bracketing down from
/// `vs` and bisecting.
fn scalar_upper_root(vs: f64, z: C64, m: Zip) -> f64 {
    let h = |u: f64| (c(u * u, 0.0) + z * zip_power(m, u).conj()).abs() - vs * u;
    let mut hi = vs;
    let mut lo = vs - 0.25;
    while h(lo) >= 0.0 && lo > 0.25 {
        hi = lo;
        lo -= 0.25;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if h(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn mixed_zip_load_matches_the_scalar_root() {
    let pm = p_max(VS, ZL);
    let m = Zip {
        v_ref: VS,
        s: c(0.8 * pm, 0.8 * pm * tan_phi()),
        p: [0.3, 0.3, 0.4],
        q: [0.5, 0.2, 0.3],
        v_min: 30.0,
    };
    let root = scalar_upper_root(VS, ZL, m);
    let got = nonlinear(&b10(m), &CONTROLS);
    let pass = got.as_ref().is_ok_and(|r| {
        let v = voltage(&r.network, "bus");
        let (_, s_load) = element(&r.network, "load");
        let want = zip_power(m, v.abs());
        (v.abs() - root).abs() <= 1e-9
            && (s_load - want).abs() <= 1e-9 * want.abs()
            && labels_hold(r, &CONTROLS)
    });
    verdict(
        "mixed-zip/scalar-root",
        pass,
        &format!("scalar root {root} V; {got:?}"),
    );
}

#[test]
fn a_line_to_line_load_is_the_two_bus_case() {
    // +-120 V legs behind ZL each feed a constant-power load across the two
    // load nodes: the two-bus case with 240 V behind 2 ZL.
    let (vs, z) = (2.0 * VS, ZL + ZL);
    let p = 0.9 * p_max(vs, z);
    let m = Zip {
        v_ref: vs,
        s: c(p, p * tan_phi()),
        p: P_ONLY,
        q: P_ONLY,
        v_min: 60.0,
    };
    let s = spec(
        &["gnd", "a", "b", "la", "lb"],
        vec![
            src("va", "a", c(VS, 0.0)),
            src("vb", "b", c(-VS, 0.0)),
            imp("line_a", "a", "la", ZL),
            imp("line_b", "b", "lb", ZL),
            zip("load", "la", "lb", m),
        ],
    );
    let (upper, _) = roots(vs, z, p);
    let got = nonlinear(&s, &CONTROLS);
    let pass = got.as_ref().is_ok_and(|r| {
        let v = voltage(&r.network, "la") - voltage(&r.network, "lb");
        let (_, s_load) = element(&r.network, "load");
        (v.abs() - upper).abs() <= 1e-9
            && (s_load - m.s).abs() <= 1e-9 * m.s.abs()
            && labels_hold(r, &CONTROLS)
    });
    verdict(
        "line-to-line/two-bus-quartic",
        pass,
        &format!("closed form {upper} V; {got:?}"),
    );
}

/// A network without ZIP loads: sources, a tie, a current draw.
fn linear_network() -> NetworkSpec {
    spec(
        &["gnd", "s1", "s2", "m", "n", "k"],
        vec![
            src("v1", "s1", c(240.0, 0.0)),
            src("v2", "s2", polar(236.0, -4.0)),
            imp("z1", "s1", "m", c(0.2, 0.6)),
            imp("z2", "s2", "n", c(0.3, 0.5)),
            imp("zmn", "m", "n", c(0.1, 0.2)),
            imp("load", "m", "gnd", c(9.0, 3.0)),
            el(
                "jumper",
                ElementKind::IdealConnection {
                    a: "n".into(),
                    b: "k".into(),
                },
            ),
            el(
                "draw",
                ElementKind::CurrentSource {
                    from: "k".into(),
                    to: "gnd".into(),
                    current: c(-12.0, 4.0),
                },
            ),
        ],
    )
}

#[test]
fn without_zip_loads_the_nonlinear_entry_is_the_linear_solve() {
    let s = linear_network();
    let got = nonlinear(&s, &CONTROLS);
    let lin = linear(&s);
    let pass = match (&got, &lin) {
        (Ok(r), Ok(l)) => {
            r.network.node_voltages == l.node_voltages
                && r.network.elements == l.elements
                && r.network.residuals == l.residuals
                && r.fixed_point_iterations == 1
                && r.achieved_voltage_update_v == 0.0
                && labels_hold(r, &CONTROLS)
        }
        _ => false,
    };
    verdict(
        "o0/no-zip-is-the-linear-solve-bitwise",
        pass,
        &format!("{got:?} vs {lin:?}"),
    );
}

#[test]
fn linear_entry_points_refuse_a_zip_load() {
    let pm = p_max(VS, ZL);
    let s = b10(b10_load(0.5 * pm, P_ONLY, 30.0));
    let is_nonlinear =
        |e: &AcNetError| matches!(e, AcNetError::NonlinearElement { element } if element == "load");
    let outcomes = [
        ("assemble", assemble(&s).err()),
        ("solve", linear(&s).err()),
        (
            "factor",
            with_cx(&CancelGate::new(), |cx| factor(&s, cx)).err(),
        ),
        (
            "constraint-stamped",
            with_cx(&CancelGate::new(), |cx| solve_constraint_stamped(&s, cx)).err(),
        ),
    ];
    for (name, e) in outcomes {
        verdict(
            &format!("refuse/linear-{name}-nonlinear-element"),
            e.as_ref().is_some_and(is_nonlinear),
            &format!("{e:?}"),
        );
    }
}

#[test]
fn invalid_models_and_controls_are_refused() {
    let pm = p_max(VS, ZL);
    let good = b10_load(0.5 * pm, P_ONLY, 30.0);
    let bad_models = [
        ("v-ref-zero", Zip { v_ref: 0.0, ..good }),
        ("v-min-zero", Zip { v_min: 0.0, ..good }),
        ("v-min-at-v-ref", Zip { v_min: VS, ..good }),
        (
            "p-shares-sum",
            Zip {
                p: [0.5, 0.0, 0.4],
                ..good
            },
        ),
        (
            "q-shares-nan",
            Zip {
                q: [f64::NAN, 0.0, 1.0],
                ..good
            },
        ),
    ];
    for (name, m) in bad_models {
        let got = nonlinear(&b10(m), &CONTROLS);
        verdict(
            &format!("refuse/model-{name}"),
            matches!(&got, Err(AcNetError::BadZipLoad { element, .. }) if element == "load"),
            &format!("{got:?}"),
        );
    }
    let got = nonlinear(
        &b10(Zip {
            s: c(f64::INFINITY, 0.0),
            ..good
        }),
        &CONTROLS,
    );
    verdict(
        "refuse/model-non-finite-power",
        matches!(&got, Err(AcNetError::NonFinite { field, .. }) if *field == "s_ref_va"),
        &format!("{got:?}"),
    );
    let looped = spec(
        &["gnd", "s", "bus"],
        vec![
            src("vs", "s", c(VS, 0.0)),
            imp("line", "s", "bus", ZL),
            zip("load", "bus", "bus", good),
        ],
    );
    let got = nonlinear(&looped, &CONTROLS);
    verdict(
        "refuse/model-same-terminals",
        matches!(&got, Err(AcNetError::DegenerateElement { element, .. }) if element == "load"),
        &format!("{got:?}"),
    );

    let bad_controls = [
        (
            "voltage-tol",
            NonlinearControls {
                voltage_tol_v: 0.0,
                ..CONTROLS
            },
        ),
        (
            "power-tol",
            NonlinearControls {
                power_tol_va: f64::NAN,
                ..CONTROLS
            },
        ),
        (
            "no-iterations",
            NonlinearControls {
                max_iterations: 0,
                ..CONTROLS
            },
        ),
        (
            "too-many-iterations",
            NonlinearControls {
                max_iterations: MAX_NONLINEAR_ITERATIONS + 1,
                ..CONTROLS
            },
        ),
        (
            "depth",
            NonlinearControls {
                anderson_depth: MAX_ANDERSON_DEPTH + 1,
                ..CONTROLS
            },
        ),
    ];
    for (name, controls) in bad_controls {
        let got = nonlinear(&b10(good), &controls);
        verdict(
            &format!("refuse/controls-{name}"),
            matches!(got, Err(AcNetError::BadNonlinearControls { .. })),
            &format!("{got:?}"),
        );
    }
}

#[test]
fn beyond_p_max_is_a_refusal_never_a_collapse() {
    // No equilibrium of the load's law exists above P_max (B.10). The only
    // fixed point of the iteration map is on the floored extension below
    // v_min (a constant-impedance load always has one). The plain fixed
    // point (depth 0) is repelled by it, and Anderson at depth 3 has not
    // reached it within 200 iterations: both are NonConvergence, a
    // numerical refusal naming the worst node, not a finding.
    let pm = p_max(VS, ZL);
    for depth in [0, 3] {
        for frac in [1.05, 1.2] {
            let controls = NonlinearControls {
                anderson_depth: depth,
                ..CONTROLS
            };
            let got = nonlinear(&b10(b10_load(frac * pm, P_ONLY, 30.0)), &controls);
            verdict(
                &format!("refuse/non-convergence-at-{frac}-p-max-depth-{depth}"),
                matches!(&got, Err(AcNetError::NonConvergence { iterations, worst_node, mismatch })
                    if *iterations == controls.max_iterations
                        && worst_node == "bus"
                        && mismatch.is_finite()
                        && *mismatch > controls.power_tol_va),
                &format!("{got:?}"),
            );
        }
    }
    // Given 10,000 iterations, Anderson settles on that extension point:
    // refused too, with the load below v_min, nothing reported.
    let long = NonlinearControls {
        max_iterations: MAX_NONLINEAR_ITERATIONS,
        ..CONTROLS
    };
    let got = nonlinear(&b10(b10_load(1.2 * pm, P_ONLY, 30.0)), &long);
    verdict(
        "refuse/anderson-settles-on-the-floor-beyond-p-max",
        matches!(&got, Err(AcNetError::ConstantPowerBelowMinimumVoltage { element, voltage_v, .. })
            if element == "load" && *voltage_v < 30.0),
        &format!("{got:?}"),
    );
}

#[test]
fn an_equilibrium_below_v_min_is_refused() {
    // At 0.95 P_max the upper root is 73.5 V. With v_min = 80 V the
    // iteration settles where the load's floored extension (constant
    // impedance at 80 V) meets the network, below 80 V: refused, nothing
    // reported. The same load as constant impedance has no floor.
    let pm = p_max(VS, ZL);
    let got = nonlinear(&b10(b10_load(0.95 * pm, P_ONLY, 80.0)), &CONTROLS);
    verdict(
        "refuse/constant-power-below-minimum-voltage",
        matches!(&got, Err(AcNetError::ConstantPowerBelowMinimumVoltage { element, voltage_v, v_min_v })
            if element == "load" && *voltage_v < 80.0 && *voltage_v > 0.0 && v_min_v.to_bits() == 80.0_f64.to_bits()),
        &format!("{got:?}"),
    );
    let got = nonlinear(&b10(b10_load(0.95 * pm, Z_ONLY, 115.0)), &CONTROLS);
    verdict(
        "v-min/constant-impedance-has-no-floor",
        got.as_ref()
            .is_ok_and(|r| voltage(&r.network, "bus").abs() < 115.0),
        &format!("{got:?}"),
    );
}

#[test]
fn deterministic_and_independent_of_declaration_order() {
    let pm = p_max(VS, ZL);
    let m = Zip {
        v_ref: VS,
        s: c(0.8 * pm, 0.8 * pm * tan_phi()),
        p: [0.3, 0.3, 0.4],
        q: [0.5, 0.2, 0.3],
        v_min: 30.0,
    };
    let s = b10(m);
    let mut reversed = s.clone();
    reversed.elements.reverse();
    reversed.nodes.reverse();
    let a = nonlinear(&s, &CONTROLS);
    let b = nonlinear(&s, &CONTROLS);
    let r = nonlinear(&reversed, &CONTROLS);
    verdict(
        "g5/repeat-and-reordered-bitwise",
        a.is_ok() && a == b && a == r,
        &format!("{a:?} / {r:?}"),
    );
}

#[test]
fn cancellation_is_polled_before_and_during_the_iteration() {
    let pm = p_max(VS, ZL);
    let s = b10(b10_load(0.95 * pm, P_ONLY, 30.0));
    let gate = CancelGate::new();
    gate.request();
    let got = with_cx(&gate, |cx| solve_nonlinear(&s, &CONTROLS, cx));
    verdict(
        "g4/cancelled-before",
        got == Err(AcNetError::Cancelled),
        &format!("{got:?}"),
    );

    // Beyond P_max with a long resistive ladder, plain fixed point (depth 0):
    // the iteration map's only fixed point repels it, so it never settles.
    // Solves capped at 1 and at 50 iterations are timed (t1 holds the
    // factorization). The request is made t1 + 2 (t50 - t1) into a solve at
    // the largest cap: after the factorization, about 100 iterations in,
    // long before 10,000.
    let mut nodes = vec!["gnd".to_string(), "s".into(), "bus".into()];
    let mut elements = b10(b10_load(1.2 * pm, P_ONLY, 30.0)).elements;
    for k in 0..200 {
        let here = format!("r{k}");
        let prev = if k == 0 {
            "s".to_string()
        } else {
            format!("r{}", k - 1)
        };
        elements.push(imp(&format!("rs{k}"), &prev, &here, c(0.5, 0.1)));
        elements.push(imp(&format!("rg{k}"), &here, "gnd", c(50.0, 5.0)));
        nodes.push(here);
    }
    let ladder = NetworkSpec {
        nodes,
        elements,
        ..s
    };
    let timed = |cap: usize| {
        let controls = NonlinearControls {
            max_iterations: cap,
            anderson_depth: 0,
            ..CONTROLS
        };
        with_cx(&CancelGate::new(), |cx| {
            let started = std::time::Instant::now();
            let got = solve_nonlinear(&ladder, &controls, cx);
            (got, started.elapsed())
        })
    };
    let (once, t1) = timed(1);
    let (capped, t50) = timed(50);
    verdict(
        "g4/ladder-does-not-converge",
        [(&once, 1), (&capped, 50)].iter().all(|(got, cap)| {
            matches!(got, Err(AcNetError::NonConvergence { iterations, worst_node, .. })
                if iterations == cap && worst_node == "bus")
        }),
        &format!("{once:?} / {capped:?}"),
    );
    let delay = t1 + t50.saturating_sub(t1) * 2;
    let long = NonlinearControls {
        max_iterations: MAX_NONLINEAR_ITERATIONS,
        anderson_depth: 0,
        ..CONTROLS
    };
    let gate = CancelGate::new();
    let (tx, rx) = std::sync::mpsc::channel();
    let got = std::thread::scope(|scope| {
        let worker = scope.spawn(|| {
            with_cx(&gate, |cx| {
                let _ = tx.send(());
                solve_nonlinear(&ladder, &long, cx)
            })
        });
        let _ = rx.recv();
        std::thread::sleep(delay);
        gate.request();
        worker.join()
    });
    verdict(
        "g4/cancelled-during",
        matches!(got, Ok(Err(AcNetError::Cancelled))),
        &format!("{got:?}; requested {delay:?} in (1 iteration {t1:?}, 50 iterations {t50:?})"),
    );
}
