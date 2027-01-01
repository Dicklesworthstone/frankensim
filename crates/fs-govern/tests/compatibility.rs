//! G0 battery for the cross-repository compatibility suite and release train.
//!
//! The registry tests pin structural integrity: every registered test belongs
//! to a claim its own surface declares, and every uncovered surface says why.
//! The delta tests use the REAL 2026-07-24 asupersync drift as their fixture,
//! because that incident is what this machinery exists to name. The bump tests
//! are all negative: an unrun suite, a failing suite, an empty execution, a
//! missing result, and an uncovered moved sibling must each refuse, and a
//! refusal reports every reason at once rather than one per attempt.

use fs_govern::compatibility::{
    BumpAttempt, BumpKind, BumpRefusal, BumpVerdict, EmergencyClass, GoldenDisposition, PinDelta,
    PinMovement, PinRow, ReviewPriority, SURFACES, SuiteOutcome, SuiteResult,
    coupled_golden_surfaces, evaluate_bump, moved, pin_delta, render_registry, surface,
};

/// The recorded lock as of 2026-07-24.
fn recorded() -> Vec<PinRow> {
    vec![
        PinRow::new(
            "asupersync",
            "0.3.8",
            "5973b0ff31f405ae90fa9e6e2ef5f61a75c5b78b",
        ),
        PinRow::new(
            "frankensqlite",
            "unversioned-workspace",
            "987cfb97f86d3fca4d9b44e7871f427636b10126",
        ),
    ]
}

/// Green results for every surface that is required on EVERY train: the
/// P1/P2 siblings that sit in the runtime graph.
fn fully_evidenced() -> Vec<SuiteResult> {
    vec![
        green("asupersync"),
        green("franken_numpy"),
        green("frankensqlite"),
    ]
}

fn green(lib: &str) -> SuiteResult {
    SuiteResult::new(
        lib,
        SuiteOutcome::Executed {
            passed: 6,
            failed: 0,
        },
    )
}

/// Every registered surface is internally consistent: a test may only cite a
/// claim its own surface declares, and a surface without tests must say why.
#[test]
fn registry_is_structurally_consistent() {
    assert!(!SURFACES.is_empty());

    let mut libs: Vec<&str> = SURFACES.iter().map(|entry| entry.lib).collect();
    let sorted = {
        let mut copy = libs.clone();
        copy.sort_unstable();
        copy
    };
    assert_eq!(libs, sorted, "surfaces must be in canonical lib order");
    libs.dedup();
    assert_eq!(libs.len(), SURFACES.len(), "no duplicate sibling");

    for entry in SURFACES {
        for test in entry.tests {
            assert!(
                entry.claims.contains(&test.claim),
                "{} test {} cites claim {:?} that its surface does not declare",
                entry.lib,
                test.test_name,
                test.claim
            );
            assert!(!test.crate_name.is_empty());
            assert!(!test.test_target.is_empty());
            assert!(!test.test_name.is_empty());
        }
        if entry.tests.is_empty() {
            assert!(
                entry.no_test_reason.is_some(),
                "{} has no tests and no recorded reason; an unexplained gap is not admissible",
                entry.lib
            );
            assert!(
                entry.selectors().is_empty(),
                "{} must not render a runnable selector with no tests",
                entry.lib
            );
        } else {
            assert!(
                entry.no_test_reason.is_none(),
                "{} has tests, so a no-test reason is contradictory",
                entry.lib
            );
            let selectors = entry.selectors();
            assert!(!selectors.is_empty(), "{} renders a selector", entry.lib);
            for selector in &selectors {
                assert!(selector.starts_with("cargo test --locked -p "));
                // A unit-test surface selects with --lib; an integration one
                // with --test. Every group must do one or the other, or the
                // invocation silently runs the whole crate.
                assert!(
                    selector.contains(" --lib ") || selector.contains(" --test "),
                    "{} selector runs the whole crate: {selector}",
                    entry.lib
                );
                // The invocation must run EXACTLY the registered claim set, or
                // a test outside it can fail the surface for a reason the
                // registry never claimed.
                assert!(
                    selector.contains(" -- --exact "),
                    "{} selector does not pin its test set: {selector}",
                    entry.lib
                );
            }
            // A feature-gated boundary MUST carry --features, or the selector
            // compiles the surface out and reports a vacuous pass.
            for test in entry.tests {
                if !test.required_features.is_empty() {
                    assert!(
                        selectors.iter().any(|selector| test
                            .required_features
                            .iter()
                            .all(|feature| selector.contains(feature))),
                        "{} test {} needs features {:?} that no selector enables",
                        entry.lib,
                        test.test_name,
                        test.required_features
                    );
                }
            }
        }
    }

    // The two critical siblings are the ones that must carry real coverage.
    for lib in ["asupersync", "frankensqlite"] {
        let entry = surface(lib).expect("critical sibling is registered");
        assert_eq!(entry.priority, ReviewPriority::P1);
        assert!(
            entry.test_count() >= 4,
            "{lib} carries only {} tests",
            entry.test_count()
        );
    }

    // Exactly one surface is uncovered, and it is the pinned-unused one.
    let uncovered: Vec<&str> = SURFACES
        .iter()
        .filter(|entry| entry.tests.is_empty())
        .map(|entry| entry.lib)
        .collect();
    assert_eq!(
        uncovered,
        vec!["frankenpandas"],
        "every sibling with a consumer must carry boundary coverage"
    );

    // A pinned-unused sibling makes no claim at all.
    let pandas = surface("frankenpandas").expect("registered");
    assert_eq!(pandas.priority, ReviewPriority::P4);
    assert!(pandas.claims.is_empty());
    assert!(!pandas.priority.required_every_train());
}

/// The 2026-07-24 incident: the aggregate hash said only "a constellation repo
/// moved". The delta must NAME asupersync and show both endpoints.
#[test]
fn pin_delta_names_the_sibling_that_moved() {
    let live = vec![
        PinRow::new(
            "asupersync",
            "0.3.9",
            "2691a88080d74b353405427d9af48d10e077699d",
        ),
        PinRow::new(
            "frankensqlite",
            "unversioned-workspace",
            "987cfb97f86d3fca4d9b44e7871f427636b10126",
        ),
    ];
    let deltas = pin_delta(&recorded(), &live);
    assert_eq!(
        deltas.len(),
        2,
        "every sibling is reported, not just movers"
    );

    let movers = moved(&deltas);
    assert_eq!(movers.len(), 1);
    assert_eq!(movers[0].lib, "asupersync");

    let description = movers[0].describe();
    assert!(description.contains("asupersync MOVED"), "{description}");
    assert!(description.contains("0.3.8@5973b0ff"), "{description}");
    assert!(description.contains("0.3.9@2691a880"), "{description}");

    // The sibling that did NOT move is reported as unchanged, not omitted.
    let quiet = deltas
        .iter()
        .find(|delta| delta.lib == "frankensqlite")
        .expect("present");
    assert_eq!(quiet.movement, PinMovement::Unchanged);
    assert!(!quiet.movement.is_movement());
}

/// A sibling appearing or disappearing is reported, never silently ignored.
#[test]
fn pin_delta_reports_added_and_removed_siblings() {
    let candidate = vec![
        PinRow::new(
            "asupersync",
            "0.3.8",
            "5973b0ff31f405ae90fa9e6e2ef5f61a75c5b78b",
        ),
        PinRow::new("newcomer", "0.1.0", "abc"),
    ];
    let deltas = pin_delta(&recorded(), &candidate);
    let by_lib = |lib: &str| {
        deltas
            .iter()
            .find(|delta| delta.lib == lib)
            .map(|delta| delta.movement.clone())
            .expect("present")
    };
    assert_eq!(by_lib("newcomer"), PinMovement::Added);
    assert_eq!(by_lib("frankensqlite"), PinMovement::Removed);
    assert_eq!(by_lib("asupersync"), PinMovement::Unchanged);
    assert_eq!(moved(&deltas).len(), 2);
}

/// An unrun suite is never a pass, and neither is an execution of zero tests.
#[test]
fn unrun_and_empty_suites_are_never_green() {
    assert!(!SuiteOutcome::NotRun.is_green());
    assert!(
        !SuiteOutcome::Executed {
            passed: 0,
            failed: 0
        }
        .is_green(),
        "a selector that matched nothing is not evidence"
    );
    assert!(
        !SuiteOutcome::Executed {
            passed: 5,
            failed: 1
        }
        .is_green()
    );
    assert!(
        SuiteOutcome::Executed {
            passed: 1,
            failed: 0
        }
        .is_green()
    );
}

fn attempt_with(results: Vec<SuiteResult>) -> BumpAttempt {
    BumpAttempt {
        kind: BumpKind::ReleaseTrain,
        deltas: vec![PinDelta {
            lib: "asupersync".to_string(),
            movement: PinMovement::Moved {
                from_version: "0.3.8".to_string(),
                from_head: "5973b0ff".to_string(),
                to_version: "0.3.9".to_string(),
                to_head: "2691a880".to_string(),
            },
        }],
        results,
        golden: GoldenDisposition::NoGoldenSurface,
        coupled_goldens: Vec::new(),
    }
}

/// The core gate: a bump cannot land without executed, green evidence.
#[test]
fn bump_is_refused_without_green_evidence() {
    // Not run at all.
    let verdict = evaluate_bump(&attempt_with(vec![
        SuiteResult::new("asupersync", SuiteOutcome::NotRun),
        green("frankensqlite"),
    ]));
    assert!(!verdict.admitted());
    let BumpVerdict::Refused { reasons } = verdict else {
        panic!("expected refusal")
    };
    assert!(reasons.contains(&BumpRefusal::NotExecuted {
        lib: "asupersync".to_string()
    }));

    // Executed with failures.
    let verdict = evaluate_bump(&attempt_with(vec![
        SuiteResult::new(
            "asupersync",
            SuiteOutcome::Executed {
                passed: 5,
                failed: 2,
            },
        ),
        green("frankensqlite"),
    ]));
    let BumpVerdict::Refused { reasons } = verdict else {
        panic!("expected refusal")
    };
    assert!(reasons.contains(&BumpRefusal::FailingSurface {
        lib: "asupersync".to_string(),
        failed: 2
    }));

    // Executed but empty.
    let verdict = evaluate_bump(&attempt_with(vec![
        SuiteResult::new(
            "asupersync",
            SuiteOutcome::Executed {
                passed: 0,
                failed: 0,
            },
        ),
        green("frankensqlite"),
    ]));
    let BumpVerdict::Refused { reasons } = verdict else {
        panic!("expected refusal")
    };
    assert!(reasons.contains(&BumpRefusal::EmptyExecution {
        lib: "asupersync".to_string()
    }));

    // No result reported at all.
    let verdict = evaluate_bump(&attempt_with(vec![green("frankensqlite")]));
    let BumpVerdict::Refused { reasons } = verdict else {
        panic!("expected refusal")
    };
    assert!(reasons.contains(&BumpRefusal::MissingResult {
        lib: "asupersync".to_string()
    }));
}

/// A sibling that did not move still blocks the train when it is P1/P2:
/// one sibling's move can break another's surface.
#[test]
fn unmoved_critical_surfaces_are_still_required() {
    // frankensqlite did not move, but its evidence is missing.
    let verdict = evaluate_bump(&attempt_with(vec![green("asupersync")]));
    let BumpVerdict::Refused { reasons } = verdict else {
        panic!("expected refusal")
    };
    assert!(reasons.contains(&BumpRefusal::MissingResult {
        lib: "frankensqlite".to_string()
    }));

    // A P3 sibling that did not move is not required.
    assert!(!reasons.iter().any(|reason| matches!(
        reason,
        BumpRefusal::MissingResult { lib } if lib == "frankentorch"
    )));
}

/// A moved sibling that ASSERTS NOTHING needs no evidence; a moved sibling
/// nobody registered cannot be adjudicated at all.
#[test]
fn vacuous_movers_are_admitted_and_unregistered_ones_are_refused() {
    // frankenpandas is pinned-unused: no claims, no runtime consumer. A pin
    // move cannot break something nothing depends on, so demanding evidence
    // would be demanding proof of a vacuous claim.
    let pandas = surface("frankenpandas").expect("registered");
    assert!(pandas.claims.is_empty() && pandas.runtime_consumers.is_empty());

    let mut vacuous = attempt_with(fully_evidenced());
    vacuous.deltas.push(PinDelta {
        lib: "frankenpandas".to_string(),
        movement: PinMovement::Moved {
            from_version: "0.1.2".to_string(),
            from_head: "803efc1c".to_string(),
            to_version: "0.1.2".to_string(),
            to_head: "2dded976".to_string(),
        },
    });
    assert!(
        evaluate_bump(&vacuous).admitted(),
        "a sibling asserting nothing cannot require evidence"
    );

    // But a sibling nobody registered is refused: it cannot be adjudicated,
    // and silence is not the same as "asserts nothing".
    let mut unknown = attempt_with(fully_evidenced());
    unknown.deltas.push(PinDelta {
        lib: "mystery-lib".to_string(),
        movement: PinMovement::Added,
    });
    let BumpVerdict::Refused { reasons } = evaluate_bump(&unknown) else {
        panic!("expected refusal")
    };
    assert!(reasons.contains(&BumpRefusal::UnregisteredSibling {
        lib: "mystery-lib".to_string()
    }));
}

/// The exemption above must not become a laundering hole: it requires BOTH no
/// claims AND no runtime consumer, and today every sibling that declares a
/// claim carries tests for it.
#[test]
fn every_claiming_sibling_carries_coverage() {
    for entry in SURFACES {
        if entry.claims.is_empty() {
            assert!(
                entry.runtime_consumers.is_empty(),
                "{} declares no claim yet is consumed at runtime — it cannot be exempt",
                entry.lib
            );
            assert!(entry.tests.is_empty());
        } else {
            assert!(
                !entry.tests.is_empty(),
                "{} declares claims but registers no test for them",
                entry.lib
            );
        }
    }
}

/// A bump with nothing to bump is refused, so an empty train cannot be
/// recorded as a successful one.
#[test]
fn a_bump_with_no_movement_is_refused() {
    let attempt = BumpAttempt {
        kind: BumpKind::ReleaseTrain,
        deltas: vec![PinDelta {
            lib: "asupersync".to_string(),
            movement: PinMovement::Unchanged,
        }],
        results: fully_evidenced(),
        golden: GoldenDisposition::NoGoldenSurface,
        coupled_goldens: Vec::new(),
    };
    let BumpVerdict::Refused { reasons } = evaluate_bump(&attempt) else {
        panic!("expected refusal")
    };
    assert!(reasons.contains(&BumpRefusal::NoMovement));
}

/// The admitted path, and the fact that refusal reports EVERY reason at once.
#[test]
fn a_fully_evidenced_bump_is_admitted_and_refusals_are_complete() {
    let verdict = evaluate_bump(&attempt_with(fully_evidenced()));
    let BumpVerdict::Admitted {
        moved: movers,
        green_surfaces,
    } = verdict
    else {
        panic!("expected admission")
    };
    assert_eq!(movers, vec!["asupersync".to_string()]);
    assert!(green_surfaces.contains(&"frankensqlite".to_string()));

    // Several independent problems are all reported from one evaluation.
    let verdict = evaluate_bump(&BumpAttempt {
        kind: BumpKind::Emergency(EmergencyClass::SecurityDefect),
        deltas: vec![PinDelta {
            lib: "asupersync".to_string(),
            movement: PinMovement::Unchanged,
        }],
        results: vec![SuiteResult::new("asupersync", SuiteOutcome::NotRun)],
        golden: GoldenDisposition::Rebased {
            justification: "surface moved".to_string(),
        },
        coupled_goldens: Vec::new(),
    });
    let BumpVerdict::Refused { reasons } = verdict else {
        panic!("expected refusal")
    };
    assert!(
        reasons.len() >= 3,
        "expected no-movement + unrun asupersync + missing frankensqlite, got {reasons:?}"
    );
    assert!(reasons.contains(&BumpRefusal::NoMovement));
}

/// Emergency justification is a closed classification. Convenience, upstream
/// features, and freshness are unrepresentable, so they cannot be argued.
#[test]
fn emergency_classes_are_a_closed_set() {
    let classes = [
        EmergencyClass::SecurityDefect,
        EmergencyClass::CredibleCorruption,
        EmergencyClass::FalseScientificResult,
        EmergencyClass::ContractViolation,
        EmergencyClass::SiblingUnavailable,
    ];
    let mut slugs: Vec<&str> = classes.iter().map(|class| class.slug()).collect();
    slugs.sort_unstable();
    slugs.dedup();
    assert_eq!(slugs.len(), classes.len(), "slugs are distinct");
    for slug in slugs {
        assert!(!slug.contains("convenience"));
        assert!(!slug.contains("freshness"));
    }
    assert_eq!(BumpKind::ReleaseTrain, BumpKind::ReleaseTrain);
}

/// The rendered registry is deterministic and shows uncovered surfaces loudly.
#[test]
fn registry_renders_deterministically_and_shows_gaps() {
    let first = render_registry();
    let second = render_registry();
    assert_eq!(first, second);
    assert!(first.contains("asupersync"));
    assert!(first.contains("frankensqlite"));
    assert!(
        first.contains("NO COVERAGE"),
        "uncovered surfaces must be visible, not blank: {first}"
    );
    assert!(first.contains("cargo test --locked -p fs-exec"));
    // Feature-gated boundaries render their features in the selector.
    assert!(first.contains("--features fnp-interop"), "{first}");
}

/// The 2026-07-24/25 rehearsed bump, as an executable transcript.
///
/// Not a synthetic drill. Every outcome below was measured against the live
/// checkouts: asupersync ran 25/25 green (`fs-exec` conformance 14,
/// constellation_smoke 1, lease_battery 10) at `0.3.9@054cff23`, and
/// franken_numpy ran 2/2 green at `0.2.0@c5b6339f` once its boundary tests
/// were correctly registered. The frankensqlite surface still could not build,
/// because `fsqlite-btree` fails under the `async-api` feature that
/// `fs-ledger`'s dev-dependency enables.
///
/// This transcript CORRECTS an earlier version of itself. The first recording
/// refused franken_numpy as an uncovered surface; that was wrong — dedicated
/// round-trip and refusal tests existed in `fs-sparse/src/interop_fnp.rs` all
/// along, as unit tests behind a non-default feature. The overall verdict is
/// unchanged, but it now rests on one true reason instead of one true and one
/// false one.
#[test]
fn rehearsed_bump_2026_07_24_is_refused() {
    let recorded = vec![
        PinRow::new(
            "asupersync",
            "0.3.8",
            "5973b0ff31f405ae90fa9e6e2ef5f61a75c5b78b",
        ),
        PinRow::new(
            "franken_numpy",
            "0.1.0",
            "7fca9f6006c9f4ecdb6c7432318a0893f3a7bea1",
        ),
        PinRow::new(
            "frankensqlite",
            "unversioned-workspace",
            "987cfb97f86d3fca4d9b44e7871f427636b10126",
        ),
    ];
    let candidate = vec![
        PinRow::new(
            "asupersync",
            "0.3.9",
            "054cff2356fc525e38d54100749ff3fa33e89d7a",
        ),
        PinRow::new(
            "franken_numpy",
            "0.2.0",
            "c5b6339f2c28bdecf7066201f74e570e925ee3dc",
        ),
        PinRow::new(
            "frankensqlite",
            "unversioned-workspace",
            "31fc4a3b3a108dc49243157ea29fb1ddfcb06fdc",
        ),
    ];

    let deltas = pin_delta(&recorded, &candidate);
    assert_eq!(moved(&deltas).len(), 3, "all three moved");

    let attempt = BumpAttempt {
        kind: BumpKind::ReleaseTrain,
        deltas,
        results: vec![
            // Measured: 14 + 1 + 10 across the three registered targets.
            SuiteResult::new(
                "asupersync",
                SuiteOutcome::Executed {
                    passed: 25,
                    failed: 0,
                },
            ),
            // Measured with --features fnp-interop --lib interop_fnp.
            SuiteResult::new(
                "franken_numpy",
                SuiteOutcome::Executed {
                    passed: 2,
                    failed: 0,
                },
            ),
            // The surface did not build, so nothing executed.
            SuiteResult::new("frankensqlite", SuiteOutcome::NotRun),
        ],
        golden: GoldenDisposition::NoGoldenSurface,
        coupled_goldens: Vec::new(),
    };

    let BumpVerdict::Refused { reasons } = evaluate_bump(&attempt) else {
        panic!("a bump with an unbuildable P1 surface must never be admitted")
    };

    // The durability surface never ran: refused, not quietly skipped.
    assert!(reasons.contains(&BumpRefusal::NotExecuted {
        lib: "frankensqlite".to_string()
    }));
    // Green surfaces do not launder the refusal, and are not themselves faulted.
    for lib in ["asupersync", "franken_numpy"] {
        assert!(!reasons.iter().any(|reason| matches!(
            reason,
            BumpRefusal::NotExecuted { lib: name }
                | BumpRefusal::FailingSurface { lib: name, .. }
                | BumpRefusal::MissingResult { lib: name }
                | BumpRefusal::UncoveredSurface { lib: name, .. }
                if name == lib
        )));
    }
    // The whole refusal now rests on the one surface that genuinely could not run.
    assert_eq!(
        reasons.len(),
        1,
        "expected exactly the frankensqlite refusal, got {reasons:?}"
    );
}

/// Pins and semantic goldens move together. A golden surface is coupled to a
/// sibling exactly when its owning crate consumes that sibling at runtime, and
/// declaring "no golden surface" while coupled goldens exist is a refusal.
#[test]
fn coupled_goldens_must_be_declared() {
    let all = [
        "fs-exec:solver-resume",
        "fs-exec:tile-reduction",
        "fs-ledger:artifact-envelope",
        "fs-adjoint:dwr-accept",
        "malformed-no-colon",
    ];

    let asup = coupled_golden_surfaces("asupersync", &all);
    assert_eq!(
        asup,
        vec!["fs-exec:solver-resume", "fs-exec:tile-reduction"]
    );
    assert_eq!(
        coupled_golden_surfaces("frankensqlite", &all),
        vec!["fs-ledger:artifact-envelope"]
    );
    // PREFIX-COLLISION GUARD: frankentorch's runtime consumer is `fs-ad`, and
    // `fs-adjoint` is a DIFFERENT crate. A naive `starts_with` would wrongly
    // couple every fs-adjoint golden to frankentorch; ownership is matched
    // whole, on the segment before the colon.
    assert!(
        coupled_golden_surfaces("frankentorch", &all).is_empty(),
        "fs-ad must not match fs-adjoint"
    );
    assert_eq!(
        coupled_golden_surfaces("frankentorch", &["fs-ad:tape-bridge"]),
        vec!["fs-ad:tape-bridge"]
    );
    // A pinned-unused sibling couples to nothing, and a malformed id is ignored
    // rather than matched by accident.
    assert!(coupled_golden_surfaces("frankenpandas", &all).is_empty());
    assert!(!asup.contains(&"malformed-no-colon"));
    assert!(coupled_golden_surfaces("not-a-sibling", &all).is_empty());

    // Declaring no golden surface while coupled goldens exist is refused.
    let mut attempt = attempt_with(fully_evidenced());
    attempt.coupled_goldens = asup.iter().map(|id| (*id).to_string()).collect();
    let BumpVerdict::Refused { reasons } = evaluate_bump(&attempt) else {
        panic!("an undeclared golden implication must refuse")
    };
    let refusal = reasons
        .iter()
        .find(|reason| matches!(reason, BumpRefusal::UndeclaredGoldenImplication { .. }))
        .expect("the golden implication is reported");
    assert!(refusal.to_string().contains("fs-exec:solver-resume"));
    assert!(
        refusal
            .to_string()
            .contains("pins and goldens move together")
    );

    // Declaring the implication admits it.
    attempt.golden = GoldenDisposition::Unaffected {
        justification: "re-ran both modes; the coupled goldens are byte-identical".to_string(),
    };
    assert!(evaluate_bump(&attempt).admitted());

    // And with no coupled goldens, NoGoldenSurface stays consistent.
    let clean = attempt_with(fully_evidenced());
    assert!(evaluate_bump(&clean).admitted());
}

/// Runtime-consumer data is present wherever the sibling is actually used, and
/// absent exactly where the trust assessment records no runtime consumer.
#[test]
fn runtime_consumers_match_the_trust_assessment() {
    assert_eq!(
        surface("asupersync").expect("registered").runtime_consumers,
        &["fs-exec", "fs-plan", "fs-surrogate"]
    );
    assert_eq!(
        surface("frankensqlite")
            .expect("registered")
            .runtime_consumers,
        &["fs-ledger", "fs-vskeleton"]
    );
    // frankenscipy is a DEV-only oracle and frankenpandas is pinned-unused, so
    // neither has a runtime consumer and neither can couple a golden.
    assert!(
        surface("frankenscipy")
            .expect("registered")
            .runtime_consumers
            .is_empty()
    );
    assert!(
        surface("frankenpandas")
            .expect("registered")
            .runtime_consumers
            .is_empty()
    );
}

/// A dev-only sibling is required only when it MOVES. The "required even when
/// unmoved" rule exists because one sibling's move can break another's
/// surface, and that can only propagate through the runtime graph — so a
/// sibling with no runtime consumer is outside it.
#[test]
fn dev_only_siblings_are_required_only_when_they_move() {
    let scipy = surface("frankenscipy").expect("registered");
    assert_eq!(scipy.priority, ReviewPriority::P2);
    assert!(scipy.priority.required_every_train());
    assert!(scipy.runtime_consumers.is_empty(), "dev-only oracle");
    assert!(!scipy.tests.is_empty(), "and it IS covered");

    // Unmoved: an asupersync-only bump does not demand frankenscipy evidence.
    let unmoved = attempt_with(fully_evidenced());
    assert!(evaluate_bump(&unmoved).admitted());

    // Moved: now it must report, because a drifting oracle invalidates every
    // casebook comparison built on it.
    let mut moved_scipy = attempt_with(fully_evidenced());
    moved_scipy.deltas.push(PinDelta {
        lib: "frankenscipy".to_string(),
        movement: PinMovement::Moved {
            from_version: "0.1.0".to_string(),
            from_head: "9e271fd7".to_string(),
            to_version: "0.1.0".to_string(),
            to_head: "a133c3c8".to_string(),
        },
    });
    let BumpVerdict::Refused { reasons } = evaluate_bump(&moved_scipy) else {
        panic!("a moved oracle must report evidence")
    };
    assert!(reasons.contains(&BumpRefusal::MissingResult {
        lib: "frankenscipy".to_string()
    }));
}

/// Exact-head release-owner record for the 2026-07-25 constellation train.
///
/// The registered compatibility selectors executed against these candidate
/// heads. Their whole-target totals were asupersync 25/25, franken_networkx
/// 8/8, franken_numpy 2/2, frankenscipy 4/4, frankensqlite 5/5, and
/// frankentorch 4/4. Frankenpandas has no registered claim or runtime consumer,
/// so moving it does not require a suite result.
///
/// The 24 coupled golden surfaces are listed in full below rather than sampled.
/// Their owner-crate identity batteries establish that sibling pin metadata is
/// outside those semantic identities, so this train records an `Unaffected`
/// disposition: no golden is re-frozen and no semantic identity is promoted by
/// the pin movement itself.
#[test]
fn train_2026_07_25_exact_heads_are_admitted_after_golden_disposition() {
    let movers = [
        (
            "asupersync",
            "0.3.8",
            "5973b0ff31f405ae90fa9e6e2ef5f61a75c5b78b",
            "0.3.9",
            "0b8f5ba6f37c07e9421fad86bb3de3b16c4de699",
        ),
        (
            "franken_networkx",
            "0.2.0",
            "4e72da0f0c98f32ee580c9bd62eb1745d400c4ea",
            "0.2.0",
            "8c450accefec6fe72cf9bbe3299418de738ce6fa",
        ),
        (
            "franken_numpy",
            "0.1.0",
            "7fca9f6006c9f4ecdb6c7432318a0893f3a7bea1",
            "0.2.0",
            "f4d70a5e908f4bbae7ff4fb6fa2ab24a8fe27758",
        ),
        (
            "frankenpandas",
            "0.1.2",
            "803efc1c6daed53e5305790f313133a26b41dd6b",
            "0.1.2",
            "4ce83aa2e929638bb8b4b9567c665a96ca4fd3e9",
        ),
        (
            "frankenscipy",
            "0.1.0",
            "9e271fd734465e2b2ff755aa73ea66a7217d619b",
            "0.1.0",
            "51acf2b0dd8e6df45ee967a7653ae0218bc190a1",
        ),
        (
            "frankensqlite",
            "unversioned-workspace",
            "987cfb97f86d3fca4d9b44e7871f427636b10126",
            "unversioned-workspace",
            "aed971b1251f9103b9b6af2c29b43f35dafb06c7",
        ),
        (
            "frankentorch",
            "0.1.0",
            "f00c3ce79737ffd0e7c7e2f2e81540907ce26562",
            "0.1.0",
            "b67573a3c975793506170aea0bdffe0d7441c863",
        ),
    ];
    let deltas: Vec<PinDelta> = movers
        .iter()
        .map(
            |(lib, from_version, from_head, to_version, to_head)| PinDelta {
                lib: (*lib).to_string(),
                movement: PinMovement::Moved {
                    from_version: (*from_version).to_string(),
                    from_head: (*from_head).to_string(),
                    to_version: (*to_version).to_string(),
                    to_head: (*to_head).to_string(),
                },
            },
        )
        .collect();

    // Registry rows and whole-target totals are different quantities. Keep
    // both executable so a supporting test added to a target cannot silently
    // rewrite the declared compatibility surface.
    for (lib, expected_rows) in [
        ("asupersync", 6),
        ("franken_networkx", 4),
        ("franken_numpy", 2),
        ("frankenscipy", 3),
        ("frankensqlite", 5),
        ("frankentorch", 4),
    ] {
        assert_eq!(
            surface(lib)
                .expect("moved sibling is registered")
                .tests
                .len(),
            expected_rows,
            "{lib} compatibility-row count drifted"
        );
    }

    // These are measured whole-target totals, not registry-row counts.
    let results = vec![
        SuiteResult::new(
            "asupersync",
            SuiteOutcome::Executed {
                passed: 25,
                failed: 0,
            },
        ),
        SuiteResult::new(
            "franken_networkx",
            SuiteOutcome::Executed {
                passed: 8,
                failed: 0,
            },
        ),
        SuiteResult::new(
            "franken_numpy",
            SuiteOutcome::Executed {
                passed: 2,
                failed: 0,
            },
        ),
        SuiteResult::new(
            "frankenscipy",
            SuiteOutcome::Executed {
                passed: 4,
                failed: 0,
            },
        ),
        SuiteResult::new(
            "frankensqlite",
            SuiteOutcome::Executed {
                passed: 5,
                failed: 0,
            },
        ),
        SuiteResult::new(
            "frankentorch",
            SuiteOutcome::Executed {
                passed: 4,
                failed: 0,
            },
        ),
    ];

    let coupled_ids = [
        "fs-exec:gemm-tune-key",
        "fs-exec:tilepool-placement",
        "fs-exec:tune-row",
        "fs-exec:tuning-decision",
        "fs-ledger:artifact-content",
        "fs-ledger:color-admission-policy",
        "fs-ledger:color-node",
        "fs-ledger:derived-color-waiver-subject",
        "fs-ledger:physical-instance",
        "fs-ledger:session-flush-batch",
        "fs-ledger:session-mutation-claim",
        "fs-ledger:session-terminal-events",
        "fs-ledger:solver-checkpoint-receipt",
        "fs-ledger:source-color-waiver-subject",
        "fs-ledger:source-origin-request",
        "fs-ledger:state-checkpoint-receipt",
        "fs-ledger:vcs-commit-envelope",
        "fs-ledger:vcs-commit-leaf",
        "fs-ledger:vcs-commit-root",
        "fs-ledger:vcs-ledger-lineage",
        "fs-plan:voi-audit-context",
        "fs-plan:voi-ranked-menu",
        "fs-plan:voi-ranked-source",
        "fs-vskeleton:artifact-content",
    ];
    assert_eq!(coupled_ids.len(), 24);

    // Prove that the complete list is the registry-derived union for these
    // movers; this catches both omitted IDs and accidental prefix coupling.
    let mut derived: Vec<&str> = movers
        .iter()
        .flat_map(|(lib, ..)| coupled_golden_surfaces(lib, &coupled_ids))
        .collect();
    derived.sort_unstable();
    derived.dedup();
    assert_eq!(derived.as_slice(), coupled_ids.as_slice());

    let real = BumpAttempt {
        kind: BumpKind::ReleaseTrain,
        deltas,
        results,
        golden: GoldenDisposition::Unaffected {
            justification: concat!(
                "Exact-head compatibility selectors are green; fs-exec, fs-ledger, ",
                "fs-plan, and fs-vskeleton identity mutation batteries establish that ",
                "sibling pin metadata is outside the 24 named semantic identities. ",
                "No golden bytes are re-frozen by this train."
            )
            .to_string(),
        },
        coupled_goldens: coupled_ids.iter().map(|id| (*id).to_string()).collect(),
    };
    assert!(
        evaluate_bump(&real).admitted(),
        "the exact-head train is admissible only after the full golden implication is declared"
    );
}

/// A unit-test surface must render its `--exact` names as libtest's FULL
/// path (`<module>::tests::<name>`): a bare unit-test name matches nothing
/// and the surface "passes" with zero tests. Executed on constellation
/// train 3 (2026-09-02): franken_networkx and franken_numpy reported
/// `0 passed; 47 filtered out` under the bare-name selector.
#[test]
fn unit_test_surfaces_render_module_qualified_exact_names() {
    for lib in ["franken_networkx", "franken_numpy", "frankentorch"] {
        let entry = surface(lib).expect("registered");
        let selectors = entry.selectors();
        assert!(!selectors.is_empty());
        for test in entry.tests {
            let qualified = format!("{}::tests::{}", test.test_target, test.test_name);
            assert!(
                selectors.iter().any(|selector| {
                    selector
                        .split(" -- --exact ")
                        .nth(1)
                        .is_some_and(|names| names.split(' ').any(|name| name == qualified))
                }),
                "{lib}: unit test {qualified} is not pinned by an exact selector: {selectors:?}"
            );
            assert!(
                !selectors.iter().any(|selector| {
                    selector
                        .split(" -- --exact ")
                        .nth(1)
                        .is_some_and(|names| names.split(' ').any(|name| name == test.test_name))
                }),
                "{lib}: bare unit-test name {} would match nothing under --exact",
                test.test_name
            );
        }
    }
    // Integration surfaces keep bare names: libtest's path for a `tests/`
    // target IS the bare function name.
    let asupersync = surface("asupersync").expect("registered");
    for selector in asupersync.selectors() {
        assert!(selector.contains(" --exact asupersync_links_and_budget_vocabulary_holds"));
    }
}

/// Exact-head release-owner record for the 2026-09-02 constellation train
/// (bead frankensim-rc-root-q61wp.39; owner decision rc-o3 = advance).
///
/// The candidate heads are the seven sibling heads the Mac checkouts had
/// fast-forwarded to, all clean and pushed at freeze time. The registered
/// compatibility selectors executed EXACTLY as `compatibility-report` prints
/// them on the yto verification host (x86-64, release) after its sibling
/// clones were moved forward to these heads: whole-target totals asupersync
/// 6/6, franken_networkx 4/4, franken_numpy 2/2, frankenscipy 3/3,
/// frankensqlite 5/5 (exact-selector totals; registry rows 6/4/2/3/5).
/// frankentorch did not move (see below). Frankenpandas has
/// no registered claim and no runtime consumer, so moving it requires no
/// suite result.
///
/// The 24 coupled golden surfaces are the same list train 2 named, checked
/// below against the registry-derived union. Their owner-crate identity
/// batteries executed green at the new heads (fs-exec, fs-ledger, fs-plan,
/// fs-vskeleton), so this train records `Unaffected`: no golden is re-frozen
/// and no semantic identity is promoted by the pin movement itself.
#[test]
fn train_2026_09_02_exact_heads_are_admitted_after_golden_disposition() {
    let movers = [
        (
            "asupersync",
            "0.4.9",
            "76c9363726b9730f10210b995250f08b44fbc62e",
            "0.4.10",
            "03a0a298d07f565c56b3d80ad85cf2bbc69ad3c2",
        ),
        (
            "franken_networkx",
            "0.2.0",
            "2f6b35990ba50a161a67597d9f7c220f208e1ddd",
            "0.2.0",
            "ab73033517f47250ac9477148fc055f148e838b0",
        ),
        (
            "franken_numpy",
            "0.2.0",
            "e815dd3dc0bf8ae6d1555cfb7f8d787f4132196b",
            "0.2.0",
            "9b6b5828317dbeda36a6a9e53c8fa754527f0d0c",
        ),
        (
            "frankenpandas",
            "0.2.0",
            "8464603d90d96168fd2fb331b0480a5962d04f16",
            "0.2.0",
            "38a4b26fe652d7a7783d7f8f5a0961cf19c9c1a0",
        ),
        (
            "frankenscipy",
            "0.1.0",
            "0599340ea778b7cfaaee197a8ea5f97fb1369efb",
            "0.1.0",
            "a75ad6ed2e9f72e72b8d393fd92805909958630b",
        ),
        (
            "frankensqlite",
            "unversioned-workspace",
            "06d4f90c2e5da698603a86f672b94aca0ec80123",
            "unversioned-workspace",
            "d5c68ea3ab4a938e4d6b38fdfbba86872c65e82f",
        ),
    ];
    // frankentorch is NOT moved: at the Mac head 74df606b its kernel-cpu
    // crate does not compile under the pinned nightly-2026-07-06 (portable-
    // SIMD `Mask::select`, bead frankensim-r55qa), so its surface could not
    // execute and the protocol refuses that mover. It stays at 9627f39c; as
    // a P3 sibling that did not move it needs no suite result on this train.
    let mut deltas: Vec<PinDelta> = movers
        .iter()
        .map(
            |(lib, from_version, from_head, to_version, to_head)| PinDelta {
                lib: (*lib).to_string(),
                movement: PinMovement::Moved {
                    from_version: (*from_version).to_string(),
                    from_head: (*from_head).to_string(),
                    to_version: (*to_version).to_string(),
                    to_head: (*to_head).to_string(),
                },
            },
        )
        .collect();
    deltas.push(PinDelta {
        lib: "frankentorch".to_string(),
        movement: PinMovement::Unchanged,
    });

    for (lib, expected_rows) in [
        ("asupersync", 6),
        ("franken_networkx", 4),
        ("franken_numpy", 2),
        ("frankenscipy", 3),
        ("frankensqlite", 5),
        ("frankentorch", 4),
    ] {
        assert_eq!(
            surface(lib)
                .expect("moved sibling is registered")
                .tests
                .len(),
            expected_rows,
            "{lib} compatibility-row count drifted"
        );
    }

    // Measured whole-target totals from the yto run (registry rows are a
    // different quantity; both stay executable).
    let results = vec![
        SuiteResult::new(
            "asupersync",
            SuiteOutcome::Executed {
                passed: 6,
                failed: 0,
            },
        ),
        SuiteResult::new(
            "franken_networkx",
            SuiteOutcome::Executed {
                passed: 4,
                failed: 0,
            },
        ),
        SuiteResult::new(
            "franken_numpy",
            SuiteOutcome::Executed {
                passed: 2,
                failed: 0,
            },
        ),
        SuiteResult::new(
            "frankenscipy",
            SuiteOutcome::Executed {
                passed: 3,
                failed: 0,
            },
        ),
        SuiteResult::new(
            "frankensqlite",
            SuiteOutcome::Executed {
                passed: 5,
                failed: 0,
            },
        ),
    ];

    let coupled_ids = [
        "fs-exec:gemm-tune-key",
        "fs-exec:tilepool-placement",
        "fs-exec:tune-row",
        "fs-exec:tuning-decision",
        "fs-ledger:artifact-content",
        "fs-ledger:color-admission-policy",
        "fs-ledger:color-node",
        "fs-ledger:derived-color-waiver-subject",
        "fs-ledger:physical-instance",
        "fs-ledger:session-flush-batch",
        "fs-ledger:session-mutation-claim",
        "fs-ledger:session-terminal-events",
        "fs-ledger:solver-checkpoint-receipt",
        "fs-ledger:source-color-waiver-subject",
        "fs-ledger:source-origin-request",
        "fs-ledger:state-checkpoint-receipt",
        "fs-ledger:vcs-commit-envelope",
        "fs-ledger:vcs-commit-leaf",
        "fs-ledger:vcs-commit-root",
        "fs-ledger:vcs-ledger-lineage",
        "fs-plan:voi-audit-context",
        "fs-plan:voi-ranked-menu",
        "fs-plan:voi-ranked-source",
        "fs-vskeleton:artifact-content",
    ];
    assert_eq!(coupled_ids.len(), 24);
    let mut derived: Vec<&str> = movers
        .iter()
        .flat_map(|(lib, ..)| coupled_golden_surfaces(lib, &coupled_ids))
        .collect();
    derived.sort_unstable();
    derived.dedup();
    assert_eq!(derived.as_slice(), coupled_ids.as_slice());

    let real = BumpAttempt {
        kind: BumpKind::ReleaseTrain,
        deltas,
        results,
        golden: GoldenDisposition::Unaffected {
            justification: concat!(
                "Exact-head compatibility selectors are green on the yto verification ",
                "host at the candidate heads; the fs-exec, fs-ledger, fs-plan, and ",
                "fs-vskeleton identity batteries executed green there, so sibling pin ",
                "metadata remains outside the 24 named semantic identities. No golden ",
                "bytes are re-frozen by this train."
            )
            .to_string(),
        },
        coupled_goldens: coupled_ids.iter().map(|id| (*id).to_string()).collect(),
    };
    assert!(
        evaluate_bump(&real).admitted(),
        "the 2026-09-02 train is admissible only with every surface executed green and the golden implication declared"
    );
}

/// Train 5: the pins catch up with the sources that `Cargo.lock` has named since
/// 2026-12-20. Measured on Linux at FrankenSim 0200f5d0be; each count is the
/// registered selector's own result.
#[test]
fn train_2026_12_29_exact_heads_are_admitted_after_golden_disposition() {
    let old = [
        (
            "asupersync",
            "0.7.0",
            "d6364ac476b51b5dea9abeb10d7897d96ac8fba3",
        ),
        (
            "franken_networkx",
            "0.2.0",
            "ab73033517f47250ac9477148fc055f148e838b0",
        ),
        (
            "franken_numpy",
            "0.2.0",
            "9b6b5828317dbeda36a6a9e53c8fa754527f0d0c",
        ),
        (
            "frankenpandas",
            "0.2.0",
            "38a4b26fe652d7a7783d7f8f5a0961cf19c9c1a0",
        ),
        (
            "frankenscipy",
            "0.4.0",
            "44c93c16bd84d52537acf47c56c698d46f344635",
        ),
        (
            "frankensqlite",
            "unversioned-workspace",
            "d5c68ea3ab4a938e4d6b38fdfbba86872c65e82f",
        ),
        (
            "frankentorch",
            "0.1.0",
            "74df606bd5f1440d109deea115a0ab1bdf4cfd1b",
        ),
    ]
    .map(|(lib, version, head)| PinRow::new(lib, version, head));
    let new = [
        (
            "asupersync",
            "0.7.0",
            "08e299202edeef4cbe4b8baf70116d265b4b0825",
        ),
        (
            "franken_networkx",
            "0.4.1",
            "d44946cc88fe76cfac18e0d1a1f48d0dc7a1b127",
        ),
        (
            "franken_numpy",
            "0.6.0",
            "aadb4b00984c444bb80f932011a463ba447fe553",
        ),
        (
            "frankenpandas",
            "0.2.0",
            "38a4b26fe652d7a7783d7f8f5a0961cf19c9c1a0",
        ),
        (
            "frankenscipy",
            "0.5.2",
            "fda9a55b3381848738ed2a5e9591355e9bc66273",
        ),
        (
            "frankensqlite",
            "unversioned-workspace",
            "cc14415eca53e100e6b66348020397706d486112",
        ),
        (
            "frankentorch",
            "0.1.0",
            "f8004dcebec920bce73c5e99342d7f1ba87cb30f",
        ),
    ]
    .map(|(lib, version, head)| PinRow::new(lib, version, head));
    let deltas = pin_delta(&old, &new);
    let movers = moved(&deltas);
    assert_eq!(
        movers.len(),
        6,
        "every sibling but frankenpandas moves: {movers:?}"
    );

    let measured = [
        ("asupersync", 6),
        ("franken_networkx", 4),
        ("franken_numpy", 2),
        ("frankenscipy", 3),
        ("frankensqlite", 5),
        ("frankentorch", 4),
    ];
    let results: Vec<SuiteResult> = measured
        .iter()
        .map(|&(lib, passed)| SuiteResult::new(lib, SuiteOutcome::Executed { passed, failed: 0 }))
        .collect();
    let couplings = include_str!("../../../golden-couplings.json");
    let ids: Vec<&str> = couplings
        .split('"')
        .filter(|word| word.contains(':'))
        .collect();
    let mut coupled: Vec<String> = measured
        .iter()
        .flat_map(|(lib, _)| coupled_golden_surfaces(lib, &ids))
        .map(str::to_string)
        .collect();
    coupled.sort_unstable();
    coupled.dedup();
    assert_eq!(coupled.len(), 24, "{coupled:?}");

    let attempt = |results: Vec<SuiteResult>| BumpAttempt {
        kind: BumpKind::ReleaseTrain,
        deltas: deltas.clone(),
        results,
        golden: GoldenDisposition::Unaffected {
            justification: "all tests of fs-exec, fs-ledger, fs-plan and fs-vskeleton, which own \
                            the 24 coupled identities, pass at these heads; no golden is re-frozen"
                .to_string(),
        },
        coupled_goldens: coupled.clone(),
    };
    assert!(evaluate_bump(&attempt(results.clone())).admitted());
    // Without the result of any one mover the same change is refused.
    for (missing, (lib, _)) in measured.iter().enumerate() {
        let mut fewer = results.clone();
        fewer.remove(missing);
        assert!(
            !evaluate_bump(&attempt(fewer)).admitted(),
            "admitted without {lib}"
        );
    }
}
