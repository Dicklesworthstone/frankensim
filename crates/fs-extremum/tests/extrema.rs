//! Known extrema found from their domains alone (FE B-W1-EXTREMA-02): the
//! mixed neutral corner and the mixed touch-voltage corner (FE App. B.12,
//! B.13), the source X/R case (B.17), a load whose worst value lies inside its
//! range, and a clearing-time jump (B.18). The networks are solved by fs-acnet;
//! the expected values are closed forms of the same circuits.

use std::cell::RefCell;

use fs_acnet::{Element, ElementCurrents, ElementKind, NetworkSpec, PhasorConvention};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_extremum::{
    Dimension, Domain, Extremum, ExtremumError, FoundBy, Method, MethodLabel, Observation, Place,
    Plan, ResultKind, Sense, search,
};
use fs_math::c64::C64;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-extremum/extrema\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn with_gate<T>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> T) -> T {
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let stream = StreamKey {
            seed: 0,
            kernel_id: 4200,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(
            gate,
            arena,
            stream,
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn with_cx<T>(f: impl FnOnce(&Cx<'_>) -> T) -> T {
    with_gate(&CancelGate::new(), f)
}

fn dimension(id: &str, lo: f64, hi: f64, nominal: f64) -> Dimension {
    Dimension {
        id: id.into(),
        lo,
        hi,
        nominal,
    }
}

fn one_mode(dimensions: Vec<Dimension>) -> Domain {
    Domain {
        dimensions,
        modes: vec!["normal".into()],
    }
}

fn direct(max_evaluations: usize, limit: Option<f64>) -> Plan {
    Plan {
        sense: Sense::Largest,
        method: Method::Direct,
        max_evaluations,
        limit,
    }
}

/// A search whose model has one state and never refuses.
fn plain(domain: &Domain, plan: &Plan, mut f: impl FnMut(&[f64]) -> f64) -> Extremum {
    with_cx(|cx| {
        search(domain, plan, cx, &mut |_, x| {
            Ok(Observation {
                value: f(x),
                state: String::new(),
            })
        })
    })
    .expect("the search has a result")
}

fn resistor(id: &str, a: &str, b: &str, z: C64) -> Element {
    Element {
        id: id.into(),
        kind: ElementKind::Impedance {
            a: a.into(),
            b: b.into(),
            z,
        },
    }
}

fn source(id: &str, pos: &str, volts: f64) -> Element {
    Element {
        id: id.into(),
        kind: ElementKind::IdealSource {
            pos: pos.into(),
            neg: "g".into(),
            emf: C64::from_re(volts),
        },
    }
}

/// The current magnitude of element `of` in the network, by fs-acnet.
fn amps(cx: &Cx<'_>, nodes: &[&str], elements: Vec<Element>, of: &str) -> f64 {
    let spec = NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "g".into(),
        nodes: nodes.iter().map(|n| (*n).to_string()).collect(),
        elements,
    };
    let report = fs_acnet::solve(&spec, cx).expect("a linear network with a solution");
    let row = report.elements.iter().find(|e| e.id == of).expect("row");
    match &row.currents {
        ElementCurrents::Computed(i) => i[0].abs(),
        ElementCurrents::Indeterminate(_) => panic!("{of} has a determined current"),
    }
}

/// Neutral current of a split-phase pair with 12 ohm loads and a 10 ohm
/// neutral return, by its leg resistances (App. B.12).
fn neutral_current(cx: &Cx<'_>, x: &[f64]) -> f64 {
    amps(
        cx,
        &["g", "a", "b", "la", "lb", "n"],
        vec![
            source("va", "a", 120.0),
            source("vb", "b", -120.0),
            resistor("leg_a", "a", "la", C64::from_re(x[0])),
            resistor("leg_b", "b", "lb", C64::from_re(x[1])),
            resistor("load_a", "la", "n", C64::from_re(12.0)),
            resistor("load_b", "lb", "n", C64::from_re(12.0)),
            resistor("neutral", "n", "g", C64::from_re(10.0)),
        ],
        "neutral",
    )
}

fn legs() -> Domain {
    one_mode(vec![
        dimension("leg_a_ohm", 1.0, 6.0, 1.0),
        dimension("leg_b_ohm", 1.0, 6.0, 1.0),
    ])
}

fn search_legs(plan: &Plan) -> Extremum {
    with_cx(|cx| {
        search(&legs(), plan, cx, &mut |_, x| {
            Ok(Observation {
                value: neutral_current(cx, x),
                state: String::new(),
            })
        })
    })
    .expect("the search has a result")
}

#[test]
fn the_mixed_neutral_corner_is_found_and_reduced() {
    let found = search_legs(&direct(200, Some(1.0)));
    let exact = {
        let (ya, yb): (f64, f64) = (1.0 / 13.0, 1.0 / 18.0);
        120.0 * (ya - yb) / (ya + yb + 0.1) / 10.0
    };
    verdict(
        "neutral/value",
        (found.worst.value - exact).abs() < 1e-9 && (exact - 1.102_941).abs() < 1e-6,
        &format!("{:?} against {exact}", found.worst),
    );
    let places: Vec<Place> = legs()
        .dimensions
        .iter()
        .zip(&found.worst.point)
        .map(|(d, &x)| d.place(x))
        .collect();
    verdict(
        "neutral/mixed_corner",
        places.contains(&Place::Lower) && places.contains(&Place::Upper),
        &format!("{places:?}"),
    );
    let small = found.minimal.as_ref().expect("a state beyond 1 A");
    verdict(
        "neutral/one_leg_away_from_nominal",
        small.changed.len() == 1 && !small.mode_changed && small.sample.value > 1.0,
        &format!("{small:?}"),
    );
    verdict(
        "neutral/label",
        found.label().kind() == ResultKind::ObservedExtremum
            && matches!(
                found.label(),
                MethodLabel::BoundedSearch { budget: 200, .. }
            ),
        &format!("{:?}", found.label()),
    );
}

#[test]
fn a_search_without_a_counterexample_reports_its_coverage_and_no_bound() {
    let found = search_legs(&direct(60, Some(2.0)));
    let c = &found.coverage;
    verdict(
        "none/no_counterexample",
        found.minimal.is_none() && found.worst.value < 2.0,
        &format!("{:?}", found.minimal),
    );
    verdict(
        "none/coverage",
        c.budget == 60
            && c.evaluations == 60
            && c.corners_evaluated == 4
            && c.corners_total == 4
            && c.regions.len() == 1
            && c.regions[0].evaluated == 60
            && c.regions[0].stop == "evaluation_limit",
        &format!("{c:?}"),
    );
    verdict(
        "none/label",
        found.label().kind() == ResultKind::ObservedExtremum,
        &format!("{:?}", found.label()),
    );
}

#[test]
fn the_mixed_touch_voltage_corner_is_found() {
    // A bolted fault to the case: line and protective return in series, and the
    // case at the return's drop (App. B.13).
    let domain = one_mode(vec![
        dimension("line_ohm", 0.1, 1.0, 0.1),
        dimension("return_ohm", 0.1, 1.0, 0.1),
    ]);
    let found = with_cx(|cx| {
        search(&domain, &direct(200, Some(60.0)), cx, &mut |_, x| {
            let fault = amps(
                cx,
                &["g", "s", "p", "case"],
                vec![
                    source("v", "s", 120.0),
                    resistor("source", "s", "p", C64::from_re(0.1)),
                    resistor("line", "p", "case", C64::from_re(x[0])),
                    resistor("return", "case", "g", C64::from_re(x[1])),
                ],
                "return",
            );
            Ok(Observation {
                value: fault * x[1],
                state: String::new(),
            })
        })
    })
    .expect("the search has a result");
    verdict(
        "touch/value",
        (found.worst.value - 100.0).abs() < 1e-9 && found.worst.point == [0.1, 1.0],
        &format!("{:?}", found.worst),
    );
    let small = found.minimal.expect("a state beyond 60 V");
    verdict(
        "touch/only_the_return_is_long",
        small.changed == [1],
        &format!("{small:?}"),
    );
}

#[test]
fn the_lower_source_x_over_r_gives_the_larger_fault_current() {
    let domain = one_mode(vec![dimension("source_x_over_r", 0.2, 1.0, 1.0)]);
    let per_volt = |cx: &Cx<'_>, ratio: f64| {
        let r = 1.0 / 1.0_f64.hypot(ratio);
        amps(
            cx,
            &["g", "s", "p"],
            vec![
                source("v", "s", 1.0),
                resistor("source", "s", "p", C64::new(r, ratio * r)),
                resistor("line", "p", "g", C64::new(0.1, 1.0)),
            ],
            "line",
        )
    };
    let found = with_cx(|cx| {
        search(&domain, &direct(100, None), cx, &mut |_, x| {
            Ok(Observation {
                value: per_volt(cx, x[0]),
                state: String::new(),
            })
        })
    })
    .expect("the search has a result");
    let other = with_cx(|cx| per_volt(cx, 1.0));
    verdict(
        "x_over_r/values",
        (found.worst.value - 0.620_371).abs() < 1e-6 && (other - 0.529_580).abs() < 1e-6,
        &format!("{:?}, and {other} at X/R 1", found.worst),
    );
    verdict(
        "x_over_r/end",
        found.worst.point == [0.2] && found.minimal.is_some_and(|m| m.changed == [0]),
        "the low end of the range, which nominal does not hold",
    );
}

#[test]
fn a_worst_value_inside_the_range_is_found_where_both_ends_miss_it() {
    // 120 V behind 1 ohm: the load takes most power at 1 ohm.
    let domain = one_mode(vec![dimension("load_ohm", 0.5, 2.0, 2.0)]);
    let watts = |cx: &Cx<'_>, ohm: f64| {
        let i = amps(
            cx,
            &["g", "s", "p"],
            vec![
                source("v", "s", 120.0),
                resistor("source", "s", "p", C64::from_re(1.0)),
                resistor("load", "p", "g", C64::from_re(ohm)),
            ],
            "load",
        );
        i * i * ohm
    };
    let run = |method| {
        let plan = Plan {
            method,
            ..direct(200, Some(3500.0))
        };
        with_cx(|cx| {
            search(&domain, &plan, cx, &mut |_, x| {
                Ok(Observation {
                    value: watts(cx, x[0]),
                    state: String::new(),
                })
            })
        })
        .expect("the search has a result")
    };
    let ends = with_cx(|cx| [0.5, 2.0].map(|ohm| watts(cx, ohm)));
    verdict(
        "inside/both_ends_are_equal",
        ends.iter().all(|w| (w - 3200.0).abs() < 1e-8),
        &format!("{ends:?} W"),
    );
    let corners = run(Method::Corners);
    verdict(
        "inside/corners_miss_it",
        (corners.worst.value - 3200.0).abs() < 1e-8
            && corners.minimal.is_none()
            && corners.label()
                == MethodLabel::SampledStress {
                    n: 2,
                    scheme: "deterministic_corners",
                }
            && corners.label().kind() == ResultKind::ObservedExtremum,
        &format!("{:?}", corners.worst),
    );
    for method in [
        Method::Direct,
        Method::DifferentialEvolution { seed: 20_261_222 },
    ] {
        let found = run(method);
        verdict(
            "inside/found",
            (found.worst.value - 3600.0).abs() < 1e-2
                && (found.worst.point[0] - 1.0).abs() < 1e-2
                && domain.dimensions[0].place(found.worst.point[0]) == Place::Interior
                && found.minimal.is_some()
                && found.label().kind() == ResultKind::ObservedExtremum,
            &format!("{method:?}: {:?}", found.worst),
        );
    }
}

/// Let-through of a device that clears in 2 s below its pickup and in 0.02 s
/// from it up (App. B.18), over 300 to 600 A.
fn let_through(pickup: f64) -> Extremum {
    let domain = one_mode(vec![dimension("fault_a", 300.0, 600.0, 600.0)]);
    with_cx(|cx| {
        search(&domain, &direct(200, None), cx, &mut |_, x| {
            let (seconds, state) = if x[0] < pickup {
                (2.0, "delayed")
            } else {
                (0.02, "instantaneous")
            };
            Ok(Observation {
                value: x[0] * x[0] * seconds,
                state: state.into(),
            })
        })
    })
    .expect("the search has a result")
}

#[test]
fn the_worst_case_just_short_of_a_jump_moves_with_the_jump() {
    for pickup in [400.0, 380.0] {
        let found = let_through(pickup);
        let edge = 2.0 * pickup * pickup;
        verdict(
            "jump/value",
            found.worst.value < edge
                && edge - found.worst.value < 1e-6 * edge
                && found.worst.state == "delayed"
                && found.worst.found_by == FoundBy::Threshold,
            &format!("{:?} below {edge}", found.worst),
        );
        let at = found
            .thresholds
            .iter()
            .find(|t| t.inside.state == "delayed")
            .expect("the boundary was closed in on");
        verdict(
            "jump/both_sides",
            at.inside.point[0] < pickup
                && at.outside.point[0] >= pickup
                && at.outside.point[0] - at.inside.point[0] < 1e-6
                && at.outside.state == "instantaneous",
            &format!("{at:?}"),
        );
    }
    // Both ends of the range together miss it: 180,000 and 7,200.
    verdict(
        "jump/ends_are_lower",
        let_through(400.0).worst.value > 300.0 * 300.0 * 2.0 * 1.7,
        "the ends give 180000 and 7200",
    );
}

#[test]
fn each_mode_is_searched_on_its_own() {
    // The tie closed is worse, but only inside its range; the first mode's
    // worst value is at an end and says nothing about it.
    let domain = Domain {
        dimensions: vec![dimension("x", 0.0, 1.0, 0.0)],
        modes: vec!["open".into(), "closed".into()],
    };
    let found = with_cx(|cx| {
        search(&domain, &direct(400, Some(2.0)), cx, &mut |mode, x| {
            Ok(Observation {
                value: if mode == 0 {
                    x[0]
                } else {
                    3.0 - 40.0 * (x[0] - 0.4).powi(2)
                },
                state: String::new(),
            })
        })
    })
    .expect("the search has a result");
    let small = found.minimal.as_ref().expect("a state beyond 2");
    verdict(
        "modes/worst",
        found.worst.mode == 1 && (found.worst.value - 3.0).abs() < 1e-3 && small.mode_changed,
        &format!("{:?}", found.worst),
    );
    let regions = &found.coverage.regions;
    verdict(
        "modes/regions",
        regions.len() == 2
            && regions.iter().all(|r| r.evaluated > 50)
            && regions[0].worst == Some(1.0),
        &format!("{regions:?}"),
    );
}

#[test]
fn only_a_finite_set_with_every_member_evaluated_is_more_than_observed() {
    let domain = Domain {
        dimensions: vec![dimension("volts", 480.0, 480.0, 480.0)],
        modes: ["a", "b", "c"].map(String::from).to_vec(),
    };
    let plan = Plan {
        method: Method::Exhaustive,
        ..direct(10, None)
    };
    let run = |plan: &Plan, refuse: bool| {
        with_cx(|cx| {
            search(&domain, plan, cx, &mut |mode, _| {
                if refuse && mode == 2 {
                    return Err("no_steady_state".into());
                }
                Ok(Observation {
                    value: [3.0, 7.0, 5.0][mode],
                    state: String::new(),
                })
            })
        })
        .expect("the search has a result")
    };
    let all = run(&plan, false);
    verdict(
        "finite/all",
        all.label() == MethodLabel::ExhaustiveEnumeration { members: 3 }
            && all.label().kind() == ResultKind::ExactDiscreteExtremum
            && all.worst.mode == 1,
        &format!("{:?}", all.label()),
    );
    let short = Plan {
        max_evaluations: 2,
        ..plan
    };
    for (case, found) in [
        ("finite/one_refused", run(&plan, true)),
        ("finite/budget_too_small", run(&short, false)),
    ] {
        verdict(
            case,
            found.label().kind() == ResultKind::ObservedExtremum
                && matches!(found.label(), MethodLabel::SampledStress { n: 2, .. }),
            &format!("{:?}", found.label()),
        );
    }
}

#[test]
fn a_reduced_case_keeps_only_the_inputs_that_matter() {
    let names = ["a", "b", "c", "d", "e", "f"];
    let domain = one_mode(names.iter().map(|n| dimension(n, 0.0, 1.0, 0.25)).collect());
    // Only b and e matter; the limit needs both.
    let found = plain(&domain, &direct(400, Some(1.5)), |x| x[1] + x[4]);
    let small = found.minimal.expect("a state beyond 1.5");
    verdict(
        "reduced/changed",
        small.changed == [1, 4],
        &format!("{small:?}"),
    );
    let at_nominal = [0, 2, 3, 5]
        .iter()
        .all(|&i| small.sample.point[i].to_bits() == 0.25_f64.to_bits());
    verdict(
        "reduced/nominal",
        at_nominal,
        "the other four hold 0.25 exactly",
    );
}

#[test]
fn a_refused_point_is_counted_and_has_no_value() {
    let domain = one_mode(vec![dimension("x", 0.0, 1.0, 0.0)]);
    let run = |edge: f64| {
        with_cx(|cx| {
            search(&domain, &direct(100, None), cx, &mut |_, x| {
                if x[0] > edge {
                    return Err("non_convergence".into());
                }
                Ok(Observation {
                    value: x[0],
                    state: String::new(),
                })
            })
        })
    };
    let found = run(0.5).expect("half of the range has values");
    let refused = found.coverage.refused.get("non_convergence").copied();
    verdict(
        "refused/counted",
        refused.is_some_and(|n| n > 0 && n + found.coverage.regions[0].evaluated == 100)
            && found.worst.value <= 0.5
            && found.worst.value > 0.49,
        &format!("{:?} {refused:?}", found.worst),
    );
    let none = run(-1.0);
    verdict(
        "refused/all",
        matches!(&none, Err(ExtremumError::NothingEvaluated(c)) if c.contains_key("non_convergence")),
        &format!("{none:?}"),
    );
    let not_finite = with_cx(|cx| {
        search(&domain, &direct(100, None), cx, &mut |_, _| {
            Ok(Observation {
                value: f64::NAN,
                state: String::new(),
            })
        })
    });
    verdict(
        "refused/not_finite",
        matches!(&not_finite, Err(ExtremumError::NothingEvaluated(_))),
        &format!("{not_finite:?}"),
    );
}

#[test]
fn a_seed_and_a_budget_fix_every_point_visited() {
    let trace = |method: Method| {
        let visited = RefCell::new(Vec::new());
        let plan = Plan {
            method,
            ..direct(150, None)
        };
        let found = plain(&legs(), &plan, |x| {
            visited.borrow_mut().push([x[0].to_bits(), x[1].to_bits()]);
            (x[0] * 3.0).sin() + (x[1] * 2.0).cos()
        });
        (found, visited.into_inner())
    };
    for method in [Method::Direct, Method::DifferentialEvolution { seed: 7 }] {
        verdict(
            "replay/same",
            trace(method) == trace(method),
            &format!("{method:?} twice"),
        );
    }
    let other = trace(Method::DifferentialEvolution { seed: 8 });
    verdict(
        "replay/another_seed",
        trace(Method::DifferentialEvolution { seed: 7 }).1 != other.1,
        "another seed visits other points",
    );
}

#[test]
fn a_domain_or_plan_that_cannot_be_searched_is_refused() {
    let ok = legs();
    let changed = |f: &dyn Fn(&mut Domain)| {
        let mut d = legs();
        f(&mut d);
        d
    };
    let exhaustive = Plan {
        method: Method::Exhaustive,
        ..direct(10, None)
    };
    let cases = [
        ("no_modes", changed(&|d| d.modes.clear()), direct(10, None)),
        (
            "two_modes_alike",
            changed(&|d| d.modes.push("normal".into())),
            direct(10, None),
        ),
        (
            "two_dimensions_alike",
            changed(&|d| d.dimensions[1].id = "leg_a_ohm".into()),
            direct(10, None),
        ),
        (
            "nominal_outside",
            changed(&|d| d.dimensions[0].nominal = 7.0),
            direct(10, None),
        ),
        (
            "ends_swapped",
            changed(&|d| d.dimensions[0].lo = 9.0),
            direct(10, None),
        ),
        (
            "end_not_a_number",
            changed(&|d| d.dimensions[0].hi = f64::NAN),
            direct(10, None),
        ),
        ("no_budget", ok.clone(), direct(0, None)),
        ("limit_not_finite", ok.clone(), direct(10, Some(f64::NAN))),
        ("a_range_is_not_a_finite_set", ok, exhaustive),
        (
            "nothing_to_search",
            changed(&|d| {
                for d in &mut d.dimensions {
                    d.hi = d.lo;
                }
            }),
            direct(10, None),
        ),
    ];
    for (case, domain, plan) in cases {
        let result = with_cx(|cx| {
            search(&domain, &plan, cx, &mut |_, _| {
                panic!("a refused search evaluates nothing")
            })
        });
        verdict(
            case,
            matches!(result, Err(ExtremumError::Input(_))),
            &format!("{result:?}"),
        );
    }
}

#[test]
fn cancellation_reports_nothing() {
    let gate = CancelGate::new();
    let mut calls = 0;
    let result = with_gate(&gate, |cx| {
        search(&legs(), &direct(200, None), cx, &mut |_, _| {
            calls += 1;
            if calls == 5 {
                gate.request();
            }
            Ok(Observation {
                value: 1.0,
                state: String::new(),
            })
        })
    });
    verdict(
        "cancelled",
        result == Err(ExtremumError::Cancelled) && calls == 5,
        &format!("{result:?} after {calls} calls"),
    );
}
