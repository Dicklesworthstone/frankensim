//! fs-acnet continuation and nose detection (B-W1-ACNET-04B slice 1). The
//! load family (every ZIP load scaled from no load) is traced by
//! pseudo-arclength continuation. O1: App. B.10's two-bus constant-power
//! quartic, computed here independently of the solver. The nose is located
//! to 1e-6 relative in load factor and 1e-3 V, and reported as
//! `fold_indicated` only beyond P_max. Below P_max the solution is the
//! quartic's upper root to 1e-9 V with `branch_id:
//! upper_voltage_continuation` and `dynamic_stability: not_assessed`, and
//! never the lower root. Also: the family's label and held current
//! sources; a network without ZIP loads; the `v_min_v` refusal where the
//! trace crosses it; a node only ZIP loads connect; the numerical-failure
//! refusals; invalid controls; cancellation and determinism. One JSONL
//! verdict per case.
//!
//! No-claim boundary: a fold on one static continuation family is neither
//! a dynamic collapse nor proof that no other admissible operating state
//! serves the load, and the upper-voltage branch is not a stability claim.

use fs_acnet::{
    AcNetError, BranchId, ContinuationControls, ContinuationOutcome, ContinuationReport,
    DynamicStability, Element, ElementKind, FoldIndicated, MAX_CONTINUATION_STEPS, NetworkReport,
    NetworkSpec, NonConvergenceCause, NonlinearControls, NonlinearStage, PhasorConvention, solve,
    solve_nonlinear, trace_load_family,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

/// One JSONL verdict; the detail is written escaped.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/continuation\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

const fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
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

/// A constant-power ZIP load of `s` volt-amperes at 120 V.
fn p_load(id: &str, a: &str, b: &str, s: C64, v_min: f64) -> Element {
    el(
        id,
        ElementKind::ZipLoad {
            a: a.into(),
            b: b.into(),
            v_ref_v: VS,
            s_ref_va: s,
            zip_p: [0.0, 0.0, 1.0],
            zip_q: [0.0, 0.0, 1.0],
            v_min_v: v_min,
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
                kernel_id: 4107,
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

fn trace(s: &NetworkSpec, trace: &ContinuationControls) -> Result<ContinuationOutcome, AcNetError> {
    with_cx(&CancelGate::new(), |cx| {
        trace_load_family(s, &CONTROLS, trace, cx)
    })
}

fn reached(o: &Result<ContinuationOutcome, AcNetError>) -> Option<&ContinuationReport> {
    match o {
        Ok(ContinuationOutcome::Reached(r)) => Some(r),
        _ => None,
    }
}

fn folded(o: &Result<ContinuationOutcome, AcNetError>) -> Option<&FoldIndicated> {
    match o {
        Ok(ContinuationOutcome::Fold(f)) => Some(f),
        _ => None,
    }
}

fn voltage(r: &NetworkReport, node: &str) -> C64 {
    r.node_voltages
        .iter()
        .find(|v| v.node == node)
        .map_or(c(f64::NAN, f64::NAN), |v| v.voltage)
}

/// The absorbed power of element `id`.
fn power(r: &NetworkReport, id: &str) -> C64 {
    r.elements
        .iter()
        .find(|e| e.id == id)
        .and_then(|e| e.power_absorbed)
        .unwrap_or(c(f64::NAN, f64::NAN))
}

/// The estimator and predicates a report names.
fn labels(r: &NetworkReport) -> (&str, &[&'static str]) {
    let estimator = match &r.evidence {
        fs_evidence::Color::Estimated { estimator, .. } => estimator.as_str(),
        _ => "",
    };
    (estimator, &r.domain.predicates)
}

const ESTIMATOR: &str = "fs-acnet/pseudo-arclength-continuation-real-dense-lu-v1";

// App. B.10: V_s = 120 V behind R + jX = 0.3 + j0.1 ohm, PF 0.9 lagging.
const VS: f64 = 120.0;
const ZL: C64 = c(0.3, 0.1);

fn tan_phi() -> f64 {
    0.9_f64.acos().tan()
}

/// B.10's P_max: the quartic's discriminant is zero.
fn p_max() -> f64 {
    let t = tan_phi();
    let a = 2.0 * (ZL.re + t * ZL.im);
    let b = (1.0 + t * t) * ZL.norm_sq();
    VS * VS / (a + 2.0 * b.sqrt())
}

/// The quartic's two roots `|V|` (upper, lower) at load `p`.
fn roots(p: f64) -> (f64, f64) {
    let q = p * tan_phi();
    let b = 2.0 * (p * ZL.re + q * ZL.im) - VS * VS;
    let cc = (p * p + q * q) * ZL.norm_sq();
    let d = (b * b - 4.0 * cc).sqrt();
    (((-b + d) / 2.0).sqrt(), ((-b - d) / 2.0).sqrt())
}

/// The nose voltage: the double root at P_max.
fn nose_voltage() -> f64 {
    let p = p_max();
    let b = 2.0 * (p * ZL.re + p * tan_phi() * ZL.im) - VS * VS;
    (-b / 2.0).sqrt()
}

fn b10_spec(fraction: f64, v_min: f64) -> NetworkSpec {
    let p = fraction * p_max();
    spec(
        &["gnd", "s", "bus"],
        vec![
            src("vs", "s", c(VS, 0.0)),
            imp("line", "s", "bus", ZL),
            p_load("load", "bus", "gnd", c(p, p * tan_phi()), v_min),
        ],
    )
}

#[test]
fn b10_closed_forms_match_the_printed_values() {
    let (upper, lower) = roots(0.95 * p_max());
    verdict(
        "b10-closed-forms",
        (p_max() - 10_288.706_904).abs() <= 1e-6
            && (nose_voltage() - 60.125_561_207).abs() <= 1e-9
            && (upper - 73.535_697_240).abs() <= 1e-9
            && (lower - 46.702_881_510).abs() <= 1e-9,
        &format!(
            "P_max {} W, nose {} V, roots {upper} V and {lower} V",
            p_max(),
            nose_voltage()
        ),
    );
}

#[test]
fn b10_beyond_p_max_is_a_fold_at_the_nose() {
    let out = trace(&b10_spec(1.05, 30.0), &TRACE);
    let Some(f) = folded(&out) else {
        verdict("b10-fold-1.05", false, &format!("{out:?}"));
        return;
    };
    let want = 1.0 / 1.05;
    let lambda_error = (f.nose_load_factor - want).abs() / want;
    let v_error = (f.nose_voltage_v - nose_voltage()).abs();
    verdict(
        "b10-fold-1.05-nose",
        lambda_error <= 1e-6 && v_error <= 1e-3 && f.critical_node == "bus",
        &format!(
            "nose_load_factor {} vs {want} (relative {lambda_error:.2e}); nose_voltage {} V vs {} V ({v_error:.2e} V) at {}; trace {:?}",
            f.nose_load_factor,
            f.nose_voltage_v,
            nose_voltage(),
            f.critical_node,
            f.trace
        ),
    );
    let s = power(&f.network, "load");
    let p = f.nose_load_factor * 1.05 * p_max();
    let (estimator, predicates) = labels(&f.network);
    verdict(
        "b10-fold-1.05-labels",
        f.dynamic_stability == DynamicStability::NotAssessed
            && f.family.label() == "loads_scaled_from_no_load{zip}"
            && f.family.scaled_zip_loads == ["load"]
            && f.family.held_current_sources.is_empty()
            && estimator == ESTIMATOR
            && predicates.contains(&"continuation.family_member_at_nose_load_factor")
            && f.network.node_voltages.len() == 3
            && (voltage(&f.network, "bus").abs() - f.nose_voltage_v).abs() == 0.0
            && (s.re - p).abs() <= 1e-9 * p
            && (s.im - p * tan_phi()).abs() <= 1e-9 * p
            && f.achieved_voltage_update_v <= CONTROLS.voltage_tol_v
            && f.achieved_power_mismatch_va <= CONTROLS.power_tol_va
            && f.trace.bisections > 0
            && f.trace.v_scale_v == VS,
        &format!(
            "load absorbs {s:?} at load factor {}; {estimator}; {predicates:?}; trace {:?}",
            f.nose_load_factor, f.trace
        ),
    );
}

#[test]
fn b10_below_p_max_reaches_the_upper_root_on_the_upper_branch() {
    let (upper, lower) = roots(0.95 * p_max());
    let out = trace(&b10_spec(0.95, 30.0), &TRACE);
    let Some(r) = reached(&out) else {
        verdict("b10-reached-0.95", false, &format!("{out:?}"));
        return;
    };
    let ss = &r.steady_state;
    let v = voltage(&ss.network, "bus").abs();
    verdict(
        "b10-reached-0.95-upper-root",
        (v - upper).abs() <= 1e-9 && (v - lower).abs() > 20.0,
        &format!("|V| {v} V vs upper {upper} V (lower {lower} V)"),
    );
    let (estimator, predicates) = labels(&ss.network);
    verdict(
        "b10-reached-0.95-labels",
        ss.branch_id == BranchId::UpperVoltageContinuation
            && ss.dynamic_stability == DynamicStability::NotAssessed
            && ss.stage == NonlinearStage::Continuation
            && ss.fixed_point_iterations == 0
            && ss.newton_iterations >= 1
            && ss.controls == CONTROLS
            && ss.achieved_voltage_update_v <= CONTROLS.voltage_tol_v
            && ss.achieved_power_mismatch_va <= CONTROLS.power_tol_va
            && estimator == ESTIMATOR
            && predicates.contains(&"continuation.load_factor_rising_from_no_load")
            && r.family.label() == "loads_scaled_from_no_load{zip}"
            && r.trace.accepted_steps > 0
            && r.trace.bisections == 0,
        &format!(
            "{:?} {:?}; {estimator}; trace {:?}",
            ss.branch_id, ss.stage, r.trace
        ),
    );
    let newton = with_cx(&CancelGate::new(), |cx| {
        solve_nonlinear(&b10_spec(0.95, 30.0), &CONTROLS, cx)
    });
    let agrees = newton.as_ref().is_ok_and(|n| {
        (voltage(&n.network, "bus") - voltage(&ss.network, "bus")).abs() <= 1e-9
            && n.branch_id == BranchId::Undetermined
    });
    verdict(
        "b10-reached-0.95-agrees-with-newton",
        agrees,
        &format!(
            "trace {:?}, Newton {:?}",
            voltage(&ss.network, "bus"),
            newton.map(|n| voltage(&n.network, "bus"))
        ),
    );
    let s = power(&ss.network, "load");
    let p = 0.95 * p_max();
    verdict(
        "b10-reached-0.95-load-absorbs-s",
        (s.re - p).abs() <= 1e-9 * p && (s.im - p * tan_phi()).abs() <= 1e-9 * p,
        &format!("{s:?}"),
    );
}

#[test]
fn b10_sweep_folds_only_beyond_p_max() {
    for fraction in [0.90, 0.99, 0.999, 1.001, 1.05, 1.5] {
        let out = trace(&b10_spec(fraction, 30.0), &TRACE);
        if fraction < 1.0 {
            let (upper, lower) = roots(fraction * p_max());
            let v =
                reached(&out).map_or(f64::NAN, |r| voltage(&r.steady_state.network, "bus").abs());
            let branch = reached(&out).map(|r| r.steady_state.branch_id);
            verdict(
                &format!("b10-sweep-{fraction}-reached"),
                (v - upper).abs() <= 1e-9
                    && v - lower > 0.5
                    && branch == Some(BranchId::UpperVoltageContinuation),
                &format!("|V| {v} V vs upper {upper} V, lower {lower} V; {branch:?}"),
            );
        } else {
            let want = 1.0 / fraction;
            let f = folded(&out);
            let (lambda, v) = f.map_or((f64::NAN, f64::NAN), |f| {
                (f.nose_load_factor, f.nose_voltage_v)
            });
            verdict(
                &format!("b10-sweep-{fraction}-fold"),
                (lambda - want).abs() <= 1e-6 * want
                    && lambda < 1.0
                    && (v - nose_voltage()).abs() <= 1e-3,
                &format!(
                    "nose_load_factor {lambda} vs {want}; nose_voltage {v} V vs {} V",
                    nose_voltage()
                ),
            );
        }
    }
}

#[test]
fn the_trace_refuses_at_the_first_checked_point_below_a_loads_minimum() {
    // v_min 80 V: the upper branch passes 80 V before 0.95 P_max (73.5 V).
    // The checked points are the accepted ones below the stated level, the
    // landed point and the nose; with these steps the first below 80 V is
    // the landed point, the upper root itself.
    let upper = roots(0.95 * p_max()).0;
    let out = trace(&b10_spec(0.95, 80.0), &TRACE);
    let ok = match &out {
        Err(AcNetError::ConstantPowerBelowMinimumVoltage {
            element,
            voltage_v,
            v_min_v,
        }) => {
            element == "load"
                && v_min_v.to_bits() == 80.0_f64.to_bits()
                && *voltage_v < 80.0
                && *voltage_v >= upper - 1e-9
        }
        _ => false,
    };
    verdict(
        "v-min-crossed-on-the-trace",
        ok,
        &format!("{out:?}; upper root {upper} V"),
    );
    // Small steps put an accepted point between 80 V and the upper root.
    let small = ContinuationControls {
        initial_step: 0.002,
        min_step: 1e-9,
        max_step: 0.002,
        max_steps: 2_000,
        ..TRACE
    };
    let out = trace(&b10_spec(0.95, 80.0), &small);
    let ok = match &out {
        Err(AcNetError::ConstantPowerBelowMinimumVoltage { voltage_v, .. }) => {
            *voltage_v < 80.0 && *voltage_v > upper + 1e-3
        }
        _ => false,
    };
    verdict(
        "v-min-crossed-at-an-accepted-point",
        ok,
        &format!("{out:?}; upper root {upper} V"),
    );
}

#[test]
fn a_network_without_zip_loads_traces_to_its_linear_steady_state() {
    let s = spec(
        &["gnd", "s", "bus"],
        vec![
            src("vs", "s", c(VS, 0.0)),
            imp("line", "s", "bus", ZL),
            imp("load", "bus", "gnd", c(1.2, 0.4)),
        ],
    );
    let out = trace(&s, &TRACE);
    let linear = with_cx(&CancelGate::new(), |cx| solve(&s, cx));
    let ok = match (reached(&out), &linear) {
        (Some(r), Ok(l)) => {
            let (a, b) = (voltage(&r.steady_state.network, "bus"), voltage(l, "bus"));
            (a - b).abs() <= 1e-12 * b.abs()
                && r.family.label() == "loads_scaled_from_no_load{}"
                && r.family.scaled_zip_loads.is_empty()
                && r.steady_state.branch_id == BranchId::UpperVoltageContinuation
        }
        _ => false,
    };
    verdict(
        "no-zip-loads-is-the-linear-solve",
        ok,
        &format!("{out:?} vs {linear:?}"),
    );
}

#[test]
fn current_sources_are_held_and_named() {
    let mut s = b10_spec(0.9, 30.0);
    s.elements.push(el(
        "draw",
        ElementKind::CurrentSource {
            from: "bus".into(),
            to: "gnd".into(),
            current: c(5.0, -2.0),
        },
    ));
    let out = trace(&s, &TRACE);
    let newton = with_cx(&CancelGate::new(), |cx| solve_nonlinear(&s, &CONTROLS, cx));
    let ok = match (reached(&out), &newton) {
        (Some(r), Ok(n)) => {
            (voltage(&r.steady_state.network, "bus") - voltage(&n.network, "bus")).abs() <= 1e-9
                && r.family.held_current_sources == ["draw"]
                && r.family.label() == "loads_scaled_from_no_load{zip};held{current_source}"
        }
        _ => false,
    };
    verdict(
        "current-source-held",
        ok,
        &format!(
            "{:?} vs {:?}",
            reached(&out).map(|r| (voltage(&r.steady_state.network, "bus"), r.family.label())),
            newton.map(|n| voltage(&n.network, "bus"))
        ),
    );
}

/// A source behind two line sections, a constant-power load at each bus.
fn radial(scale: f64) -> NetworkSpec {
    spec(
        &["gnd", "s", "b1", "b2"],
        vec![
            src("vs", "s", c(240.0, 0.0)),
            imp("l1", "s", "b1", c(0.1, 0.05)),
            imp("l2", "b1", "b2", c(0.3, 0.12)),
            p_load("near", "b1", "gnd", c(8_000.0, 3_000.0).scale(scale), 20.0),
            p_load("far", "b2", "gnd", c(10_000.0, 4_000.0).scale(scale), 20.0),
        ],
    )
}

#[test]
fn a_radial_feeder_reaches_newtons_point_and_folds_at_its_far_bus() {
    let light = trace(&radial(1.0), &TRACE);
    let newton = with_cx(&CancelGate::new(), |cx| {
        solve_nonlinear(&radial(1.0), &CONTROLS, cx)
    });
    let agrees = match (reached(&light), &newton) {
        (Some(r), Ok(n)) => ["b1", "b2"]
            .iter()
            .all(|b| (voltage(&r.steady_state.network, b) - voltage(&n.network, b)).abs() <= 1e-9),
        _ => false,
    };
    verdict(
        "radial-reached-agrees-with-newton",
        agrees,
        &format!(
            "{:?}",
            reached(&light).map(|r| voltage(&r.steady_state.network, "b2"))
        ),
    );
    let heavy = trace(&radial(10.0), &TRACE);
    let ok = folded(&heavy).is_some_and(|f| {
        f.critical_node == "b2"
            && f.nose_load_factor < 1.0
            && voltage(&f.network, "b2").abs() < voltage(&f.network, "b1").abs()
            && f.nose_voltage_v.to_bits() == voltage(&f.network, "b2").abs().to_bits()
    });
    verdict(
        "radial-fold-names-the-far-bus",
        ok,
        &format!(
            "{:?}",
            folded(&heavy).map(|f| (f.nose_load_factor, &f.critical_node, f.nose_voltage_v))
        ),
    );
}

#[test]
fn a_node_only_zip_loads_connect_has_no_no_load_state() {
    let p = 0.3 * p_max();
    let s = spec(
        &["gnd", "s", "bus", "mid"],
        vec![
            src("vs", "s", c(VS, 0.0)),
            imp("line", "s", "bus", ZL),
            p_load("upper", "bus", "mid", c(p, 0.0), 10.0),
            p_load("lower", "mid", "gnd", c(p, 0.0), 10.0),
        ],
    );
    let out = trace(&s, &TRACE);
    verdict(
        "no-load-floating-node-refused",
        matches!(out, Err(AcNetError::Unsupported { element: None, .. })),
        &format!("{out:?}"),
    );
    // Two nodes joined by an impedance that only ZIP loads connect to the
    // rest: without the loads they are an isolated island, which the ZIP
    // loads join to nodes outside it, so it has no state at load factor 0
    // either (FE B-W1-ACNET-13: such an island is solved, gauge-fixed, by
    // the linear solve, but not by the trace from no load).
    let s = spec(
        &["gnd", "s", "bus", "mid", "mid2"],
        vec![
            src("vs", "s", c(VS, 0.0)),
            imp("line", "s", "bus", ZL),
            p_load("upper", "bus", "mid", c(p, 0.0), 10.0),
            imp("link", "mid", "mid2", ZL),
            p_load("lower", "mid2", "gnd", c(p, 0.0), 10.0),
        ],
    );
    let out = trace(&s, &TRACE);
    verdict(
        "no-load-isolated-island-refused",
        matches!(out, Err(AcNetError::Unsupported { element: None, .. })),
        &format!("{out:?}"),
    );
}

#[test]
fn a_trace_that_cannot_proceed_is_a_numerical_failure() {
    // One corrector iteration per step accepts nothing past the start: the
    // step halves below min_step.
    let tight = NonlinearControls {
        newton_max_iterations: 2,
        ..CONTROLS
    };
    let wide = ContinuationControls {
        initial_step: 0.5,
        min_step: 0.5,
        max_step: 0.5,
        ..TRACE
    };
    let out = with_cx(&CancelGate::new(), |cx| {
        trace_load_family(&b10_spec(0.95, 30.0), &tight, &wide, cx)
    });
    let step_below = matches!(
        &out,
        Err(AcNetError::NonConvergence {
            stage: NonlinearStage::Continuation,
            cause: NonConvergenceCause::StepBelowMinimum,
            fixed_point_iterations: 0,
            newton_iterations,
            worst_node,
            mismatch,
        }) if *newton_iterations > 0 && worst_node == "bus" && mismatch.is_finite()
    );
    verdict("step-below-minimum", step_below, &format!("{out:?}"));
    let short = ContinuationControls {
        initial_step: 0.01,
        min_step: 0.01,
        max_step: 0.01,
        max_steps: 2,
        ..TRACE
    };
    let out = trace(&b10_spec(0.95, 30.0), &short);
    verdict(
        "max-steps-is-an-iteration-cap",
        matches!(
            &out,
            Err(AcNetError::NonConvergence {
                stage: NonlinearStage::Continuation,
                cause: NonConvergenceCause::IterationCap,
                ..
            })
        ),
        &format!("{out:?}"),
    );
}

#[test]
fn invalid_controls_are_refused() {
    let cases: [(&str, ContinuationControls); 9] = [
        (
            "initial-nan",
            ContinuationControls {
                initial_step: f64::NAN,
                ..TRACE
            },
        ),
        (
            "min-zero",
            ContinuationControls {
                min_step: 0.0,
                ..TRACE
            },
        ),
        (
            "max-infinite",
            ContinuationControls {
                max_step: f64::INFINITY,
                ..TRACE
            },
        ),
        (
            "min-above-initial",
            ContinuationControls {
                min_step: 0.1,
                ..TRACE
            },
        ),
        (
            "initial-above-max",
            ContinuationControls {
                initial_step: 0.3,
                ..TRACE
            },
        ),
        (
            "max-steps-zero",
            ContinuationControls {
                max_steps: 0,
                ..TRACE
            },
        ),
        (
            "max-steps-above-cap",
            ContinuationControls {
                max_steps: MAX_CONTINUATION_STEPS + 1,
                ..TRACE
            },
        ),
        (
            "tol-zero",
            ContinuationControls {
                nose_load_factor_tol: 0.0,
                ..TRACE
            },
        ),
        (
            "tol-one",
            ContinuationControls {
                nose_load_factor_tol: 1.0,
                ..TRACE
            },
        ),
    ];
    for (name, controls) in cases {
        let out = trace(&b10_spec(0.95, 30.0), &controls);
        verdict(
            &format!("controls-{name}"),
            refused_for(&out, "continuation "),
            &format!("{out:?}"),
        );
    }
    let bad = NonlinearControls {
        newton_max_iterations: 0,
        ..CONTROLS
    };
    let out = with_cx(&CancelGate::new(), |cx| {
        trace_load_family(&b10_spec(0.95, 30.0), &bad, &TRACE, cx)
    });
    verdict(
        "controls-newton-cap-zero",
        refused_for(&out, "newton_max_iterations"),
        &format!("{out:?}"),
    );
}

/// `BadNonlinearControls` whose reason starts with `prefix`.
fn refused_for(out: &Result<ContinuationOutcome, AcNetError>, prefix: &str) -> bool {
    matches!(out, Err(AcNetError::BadNonlinearControls { reason }) if reason.starts_with(prefix))
}

#[test]
fn cancellation_and_determinism() {
    let gate = CancelGate::new();
    gate.request();
    let out = with_cx(&gate, |cx| {
        trace_load_family(&b10_spec(1.05, 30.0), &CONTROLS, &TRACE, cx)
    });
    verdict(
        "cancelled-before-the-trace",
        matches!(out, Err(AcNetError::Cancelled)),
        &format!("{out:?}"),
    );
    for fraction in [0.95, 1.05] {
        let a = trace(&b10_spec(fraction, 30.0), &TRACE);
        let b = trace(&b10_spec(fraction, 30.0), &TRACE);
        verdict(
            &format!("deterministic-{fraction}"),
            a.is_ok() && a == b,
            "two runs, equal outcomes",
        );
    }
}
