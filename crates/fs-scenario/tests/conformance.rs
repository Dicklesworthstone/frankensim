//! fs-scenario conformance suite (the tfz.1 bead). Acceptance: scenario
//! values round-trip IR ↔ memory ↔ ledger; compatibility checks catch
//! seeded violations with structured fixes; ensembles reproduce bitwise
//! from seed; Kanai–Tajimi realizations match the target spectrum
//! statistically; frame transforms obey G0 composition laws; unit
//! coherence holds through non-SI spellings (G3).

use fs_blake3::{ContentHash, hash_bytes};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ga::{Motor, Point, Quat, Vec3};
use fs_qty::{Dims, QtyAny};
use fs_scenario::{
    BcKind, BcValue, BoundaryCondition, ChebProfile, Combination, Compat, ContactLaw, ContactModel,
    Environment, Frame, FrameId, FrameMotion, FrameTree, Interp, IrSourceSpan, LoadCase, Physics,
    RealizationBudget, Scenario, ScenarioError, SpectrumModel, StochasticEnsemble, TimeSignal,
    ValidationBudget, ValidationError,
    ir::{
        FiveToSixRule, IrDecodeBudget, IrParseBudget, IrWriteBudget, LEGACY_SCENARIO_IR_VERSION,
        SCENARIO_IR_VERSION, SourceCanonicalizationRule, parse_ir, parse_ir_with_budget,
        parse_ir_with_resource_budget, plan_ir_decode, write_ir, write_ir_plan,
        write_ir_with_budget,
    },
    payload::{
        OrientationParity, Payload, PayloadId, PayloadMeta, QuantityContract, ReferenceSemantics,
        SampleSource, ScalarPayload,
    },
};
use std::time::Instant;

fn verdict(case: &str, detail: &str) {
    println!(
        "{{\"suite\":\"fs-scenario/conformance\",\"case\":\"{case}\",\"verdict\":\"pass\",\
         \"detail\":\"{detail}\"}}"
    );
}

const MASS_FLOW: Dims = Dims([0, 1, -1, 0, 0, 0]);
const PRESSURE: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const RATE: Dims = Dims([0, 0, -1, 0, 0, 0]);
const TIME: Dims = Dims([0, 0, 1, 0, 0, 0]);
const LEGACY_MINIMAL_IR: &str = concat!(
    "(scenario \"legacy-v1\" 7 (environment ",
    "(qty 0 1 0 -2 0 0) (qty 0 1 0 -2 0 0) (qty -9.80665 1 0 -2 0 0) ",
    "(qty 293.15 0 0 0 1 0) (qty 101325 -1 1 -2 0 0)) ",
    "(frames) (bcs) (cases) (combos) (ensembles) (contacts))"
);

fn with_validation_cx<R>(cancelled: bool, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    if cancelled {
        gate.request();
    }
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0x5C09,
                kernel_id: 9,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

/// The fixture's ensemble battery (all three model families).
fn fixture_ensembles() -> Vec<StochasticEnsemble> {
    vec![
        StochasticEnsemble {
            name: "gm".to_string(),
            seed: 42,
            members: 8,
            duration: QtyAny::new(20.48, TIME),
            dt: QtyAny::new(0.04, TIME),
            model: SpectrumModel::KanaiTajimi {
                s0: 0.011,
                omega_g: QtyAny::new(12.5, RATE),
                zeta_g: 0.6,
            },
        },
        StochasticEnsemble {
            name: "gusts".to_string(),
            seed: 42,
            members: 4,
            duration: QtyAny::new(10.0, TIME),
            dt: QtyAny::new(0.05, TIME),
            model: SpectrumModel::Dryden {
                sigma: QtyAny::new(1.8, Dims([1, 0, -1, 0, 0, 0])),
                length_scale: QtyAny::new(200.0, Dims([1, 0, 0, 0, 0, 0])),
                mean_speed: QtyAny::new(12.0, Dims([1, 0, -1, 0, 0, 0])),
            },
        },
        StochasticEnsemble {
            name: "rheology".to_string(),
            seed: 42,
            members: 16,
            duration: QtyAny::new(1.0, TIME),
            dt: QtyAny::new(1.0, TIME),
            model: SpectrumModel::CarreauBand {
                eta_zero: [
                    QtyAny::new(8.0, Dims([-1, 1, -1, 0, 0, 0])),
                    QtyAny::new(15.0, Dims([-1, 1, -1, 0, 0, 0])),
                ],
                eta_inf: [
                    QtyAny::new(0.08, Dims([-1, 1, -1, 0, 0, 0])),
                    QtyAny::new(0.15, Dims([-1, 1, -1, 0, 0, 0])),
                ],
                lambda: [QtyAny::new(0.5, TIME), QtyAny::new(2.0, TIME)],
                n: [0.3, 0.6],
            },
        },
    ]
}

/// The fixture's base boundary conditions (all value kinds).
fn fixture_base_bcs() -> Vec<BoundaryCondition> {
    let mut s = Scenario::new("tmp", 0, Environment::earth_lab());
    s.base_bcs.push(BoundaryCondition {
        region: "inlet".to_string(),
        physics: Physics::IncompressibleFlow,
        kind: BcKind::MassFlowInlet,
        value: Some(BcValue::Signal(TimeSignal::Table {
            times: vec![0.0, 1.0, 2.5],
            values: vec![0.0, 0.75, 0.75],
            dims: MASS_FLOW,
            interp: Interp::Linear,
        })),
        compatibility: Some(Compat::Incompressible),
        frame: 1,
    });
    s.base_bcs.push(BoundaryCondition {
        region: "spout".to_string(),
        physics: Physics::IncompressibleFlow,
        kind: BcKind::PressureOutlet,
        value: Some(BcValue::Uniform(QtyAny::new(101_325.0, PRESSURE))),
        compatibility: None,
        frame: 0,
    });
    s.base_bcs.push(BoundaryCondition {
        region: "walls".to_string(),
        physics: Physics::IncompressibleFlow,
        kind: BcKind::WallNoSlip,
        value: None,
        compatibility: None,
        frame: 0,
    });
    s.base_bcs.push(BoundaryCondition {
        region: "inlet".to_string(),
        physics: Physics::Thermal,
        kind: BcKind::Dirichlet,
        value: Some(BcValue::Profile(ChebProfile {
            cheb: fs_cheb::Cheb1::build(&|x: f64| 350.0 + 5.0 * x * x, 0.0, 1.0, 8),
            dims: Dims([0, 0, 0, 1, 0, 0]),
        })),
        compatibility: None,
        frame: 0,
    });
    s.base_bcs
}

/// The vessel-pour flavored fixture: every construct exercised at once.
fn rich_scenario() -> Scenario {
    let mut s = Scenario::new("spout-pour", 42, Environment::earth_lab());
    let tilt_end = fs_qty::parse::parse_qty("65deg").expect("fs-qty parses degrees");
    s.frames.add(Frame {
        id: FrameId(1),
        name: "vessel".to_string(),
        parent: FrameId(0),
        motion: FrameMotion::Tilt {
            axis: [0.0, 1.0, 0.0],
            center: Vec3::new(0.2, 0.0, 0.35),
            angle: TimeSignal::Ramp {
                t_start: 0.0,
                t_end: 3.0,
                from: QtyAny::dimensionless(0.0),
                to: tilt_end,
            },
        },
    });
    s.frames.add(Frame {
        id: FrameId(2),
        name: "stirrer".to_string(),
        parent: FrameId(1),
        motion: FrameMotion::Rotating {
            axis: [0.0, 0.0, 1.0],
            center: Vec3::new(0.0, 0.0, 0.0),
            rate: QtyAny::new(3.5, RATE),
        },
    });
    s.frames.add(Frame {
        id: FrameId(3),
        name: "gauge".to_string(),
        parent: FrameId(2),
        motion: FrameMotion::Fixed {
            orientation: Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), 0.25),
            translation: Vec3::new(0.0, 0.05, -0.125),
        },
    });
    s.base_bcs = fixture_base_bcs();
    s.cases.push(LoadCase {
        name: "dead".to_string(),
        bcs: vec![BoundaryCondition {
            region: "base".to_string(),
            physics: Physics::Elasticity,
            kind: BcKind::Traction,
            value: Some(BcValue::Uniform(QtyAny::new(-2.4e4, PRESSURE))),
            compatibility: None,
            frame: 0,
        }],
    });
    s.cases.push(LoadCase {
        name: "live".to_string(),
        bcs: vec![BoundaryCondition {
            region: "base".to_string(),
            physics: Physics::Elasticity,
            kind: BcKind::Traction,
            value: Some(BcValue::Uniform(QtyAny::new(-1.05e4, PRESSURE))),
            compatibility: None,
            frame: 0,
        }],
    });
    s.combinations.push(Combination {
        name: "1.2D+1.6L".to_string(),
        terms: vec![("dead".to_string(), 1.2), ("live".to_string(), 1.6)],
    });
    s.ensembles = fixture_ensembles();
    s.contacts.push(ContactLaw {
        region_a: "lid".to_string(),
        region_b: "rim".to_string(),
        model: ContactModel::Coulomb {
            mu_s: 0.5,
            mu_k: 0.38,
        },
    });
    s
}

#[test]
fn sc_001_ir_round_trip_memory_and_ledger() {
    let s = rich_scenario();
    assert_eq!(s.validate(), Vec::new(), "the fixture must be admissible");
    let text = write_ir(&s);
    assert!(
        text.starts_with("(scenario :version 2 "),
        "canonical scenario IR must carry its semantic version"
    );
    assert_eq!(text, write_ir(&s), "canonical IR must be byte-stable");
    let back = parse_ir(&text).expect("canonical IR parses");
    assert_eq!(back.source_version(), SCENARIO_IR_VERSION);
    assert_eq!(back.migration(), None);
    assert_eq!(back.scenario(), &s, "IR round trip must be lossless");
    // Ledger round trip (dev-dependency: the L6 integration exercised
    // from tests, keeping the L3 runtime dependency graph clean).
    let dir = std::env::temp_dir().join(format!("fs-scenario-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let db = dir.join("scenario.led");
    let ledger = fs_ledger::Ledger::open(db.to_str().expect("utf8 path")).expect("open ledger");
    let receipt = ledger
        .put_artifact("scenario-ir", text.as_bytes(), None)
        .expect("store scenario IR");
    let bytes = ledger
        .get_artifact(&receipt.hash)
        .expect("fetch")
        .expect("present");
    let from_ledger = parse_ir(std::str::from_utf8(&bytes).expect("utf8")).expect("parses");
    assert_eq!(
        from_ledger.scenario(),
        &s,
        "ledger round trip must be lossless"
    );
    let _ = std::fs::remove_dir_all(&dir);
    verdict(
        "sc-001",
        "scenario == parse(write(scenario)) in memory and through a ledger artifact",
    );
}

#[test]
fn sc_001a_legacy_five_base_ir_decodes_with_receipt() {
    let implicit = parse_ir(LEGACY_MINIMAL_IR).expect("implicit historical v1 parses");
    assert_eq!(implicit.source_version(), LEGACY_SCENARIO_IR_VERSION);
    let implicit_receipt = implicit
        .migration()
        .expect("legacy migration receipt is mandatory");
    assert_eq!(
        implicit_receipt.source_version(),
        LEGACY_SCENARIO_IR_VERSION
    );
    assert_eq!(implicit_receipt.target_version(), SCENARIO_IR_VERSION);
    assert_eq!(implicit_receipt.source_width(), 5);
    assert_eq!(implicit_receipt.target_width(), 6);
    assert_eq!(implicit_receipt.rule(), FiveToSixRule::AppendMoleZero);
    assert_eq!(
        implicit_receipt.old_hash(),
        ContentHash::from_hex("a9d2537cc4717dae81a760d18f11f5f4876b5f8fc77535156f29f44004f37a22")
            .expect("pinned implicit-v1 hash")
    );
    assert_eq!(
        implicit.scenario().environment.ambient_pressure.dims,
        Dims([-1, 1, -2, 0, 0, 0]),
        "the immutable crosswalk appends mol=0"
    );

    let explicit_text = LEGACY_MINIMAL_IR.replacen("(scenario ", "(scenario :version 1 ", 1);
    let explicit = parse_ir(&explicit_text).expect("explicit historical v1 parses");
    assert_eq!(explicit.source_version(), LEGACY_SCENARIO_IR_VERSION);
    let explicit_receipt = explicit
        .migration()
        .expect("explicit v1 also requires a receipt");
    assert_eq!(
        explicit_receipt.old_hash(),
        ContentHash::from_hex("1ca63b192cbac63086a4447cf9adfd5f87b081505aafb17107a0538e42428415")
            .expect("pinned explicit-v1 hash")
    );
    assert_ne!(explicit_receipt.old_hash(), implicit_receipt.old_hash());
    assert_eq!(explicit.scenario(), implicit.scenario());

    let canonical = write_ir(implicit.scenario());
    assert!(canonical.starts_with("(scenario :version 2 "));
    assert_ne!(
        canonical, LEGACY_MINIMAL_IR,
        "legacy bytes are never rewritten in place"
    );
    let pinned_canonical =
        ContentHash::from_hex("f74494d0152c0587c611cdab5dcc2f96baca05bfe50fa13a18f4a64ada15bffc")
            .expect("pinned canonical-v2 hash");
    assert_eq!(implicit_receipt.new_hash(), pinned_canonical);
    assert_eq!(explicit_receipt.new_hash(), pinned_canonical);
    assert!(implicit_receipt.verifies(LEGACY_MINIMAL_IR.as_bytes(), canonical.as_bytes()));
    assert!(explicit_receipt.verifies(explicit_text.as_bytes(), canonical.as_bytes()));
    assert!(!implicit_receipt.verifies(b"tampered", canonical.as_bytes()));
    let reparsed = parse_ir(&canonical).expect("migrated canonical v2 parses");
    assert_eq!(reparsed.source_version(), SCENARIO_IR_VERSION);
    assert_eq!(reparsed.migration(), None);
    assert_eq!(reparsed.scenario(), implicit.scenario());
}

#[test]
fn sc_001c_version_and_dimension_arity_fail_closed() {
    let explicit_v1 = LEGACY_MINIMAL_IR.replacen("(scenario ", "(scenario :version 1 ", 1);
    let v1_six = explicit_v1.replacen("(qty 0 1 0 -2 0 0)", "(qty 0 1 0 -2 0 0 0)", 1);
    assert_ne!(v1_six, explicit_v1, "the v1 fixture mutation must apply");
    let error = parse_ir(&v1_six).expect_err("v1 must reject six dimension exponents");
    assert!(
        error.to_string().contains("5 exponents"),
        "unexpected v1 arity diagnosis: {error}"
    );

    let legacy = parse_ir(LEGACY_MINIMAL_IR).expect("legacy fixture parses");
    let canonical = write_ir(legacy.scenario());
    let v2_five = canonical.replacen("(qty 0 1 0 -2 0 0 0)", "(qty 0 1 0 -2 0 0)", 1);
    assert_ne!(v2_five, canonical, "the v2 fixture mutation must apply");
    let error = parse_ir(&v2_five).expect_err("v2 must reject five dimension exponents");
    assert!(
        error.to_string().contains("6 exponents"),
        "unexpected v2 arity diagnosis: {error}"
    );

    let current_tag = format!(":version {SCENARIO_IR_VERSION}");
    for unsupported in [0, 3, u32::MAX] {
        let bad = canonical.replacen(&current_tag, &format!(":version {unsupported}"), 1);
        assert_ne!(bad, canonical, "the version mutation must apply");
        let error = parse_ir(&bad).expect_err("unsupported versions must fail closed");
        assert!(
            error
                .to_string()
                .contains("unsupported scenario IR version"),
            "unexpected version diagnosis for {unsupported}: {error}"
        );
    }
}

#[test]
fn sc_001d_legacy_crosswalk_reaches_nested_quantities_and_dims() {
    const LEGACY_NESTED: &str = concat!(
        "(scenario :version 1 \"nested-v1\" 7 ",
        "(environment ",
        "(qty 0 1 0 -2 0 0) (qty 0 1 0 -2 0 0) (qty -9.8 1 0 -2 0 0) ",
        "(qty 293 0 0 0 1 0) (qty 101325 -1 1 -2 0 0)) ",
        "(frames (frame 1 \"rotor\" 0 ",
        "(rotating (vec 0 0 1) (vec 0 0 0) (qty 2 0 0 -1 0 0)))) ",
        "(bcs (bc \"feed\" incompressible-flow mass-flow-inlet 1 ",
        "(signal (table linear (dims 0 1 -1 0 0) (times 0 1) (values 0 1))) ",
        "incompressible)) ",
        "(cases) (combos) ",
        "(ensembles (ensemble \"gust\" 9 2 ",
        "(qty 1 0 0 1 0 0) (qty 0.1 0 0 1 0 0) ",
        "(dryden (qty 1 1 0 -1 0 0) (qty 2 1 0 0 0 0) ",
        "(qty 3 1 0 -1 0 0)))) ",
        "(contacts))"
    );

    let decoded = parse_ir(LEGACY_NESTED).expect("nested explicit v1 parses");
    assert_eq!(decoded.source_version(), LEGACY_SCENARIO_IR_VERSION);
    let receipt = decoded
        .migration()
        .expect("nested legacy input requires a receipt");
    let scenario = decoded.scenario();

    let FrameMotion::Rotating { rate, .. } = &scenario.frames.frames[0].motion else {
        panic!("the nested fixture must retain its rotating frame");
    };
    assert_eq!(rate.dims.0[5], 0);

    let Some(BcValue::Signal(TimeSignal::Table { dims, .. })) = scenario.base_bcs[0].value.as_ref()
    else {
        panic!("the nested fixture must retain its table signal");
    };
    assert_eq!(dims.0[5], 0);

    let ensemble = &scenario.ensembles[0];
    let SpectrumModel::Dryden {
        sigma,
        length_scale,
        mean_speed,
    } = &ensemble.model
    else {
        panic!("the nested fixture must retain its Dryden model");
    };
    for quantity in [
        &ensemble.duration,
        &ensemble.dt,
        sigma,
        length_scale,
        mean_speed,
    ] {
        assert_eq!(quantity.dims.0[5], 0);
    }

    let canonical = write_ir(scenario);
    assert!(receipt.verifies(LEGACY_NESTED.as_bytes(), canonical.as_bytes()));
}

#[test]
fn sc_001e_v2_preserves_nonzero_mole_exponents_in_nested_paths() {
    let mut scenario = rich_scenario();

    let FrameMotion::Rotating { rate, .. } = &mut scenario.frames.frames[1].motion else {
        panic!("rich fixture must contain its rotating frame");
    };
    rate.dims.0[5] = 1;

    let Some(BcValue::Signal(TimeSignal::Table { dims, .. })) = scenario.base_bcs[0].value.as_mut()
    else {
        panic!("rich fixture must contain its table signal");
    };
    dims.0[5] = -1;

    let SpectrumModel::Dryden { sigma, .. } = &mut scenario.ensembles[1].model else {
        panic!("rich fixture must contain its Dryden ensemble");
    };
    sigma.dims.0[5] = 2;

    let text = write_ir(&scenario);
    let decoded = parse_ir(&text).expect("canonical v2 with mole exponents parses");
    assert_eq!(decoded.source_version(), SCENARIO_IR_VERSION);
    assert_eq!(decoded.migration(), None);
    assert_eq!(decoded.scenario(), &scenario);

    let FrameMotion::Rotating { rate, .. } = &decoded.scenario().frames.frames[1].motion else {
        panic!("decoded fixture must retain its rotating frame");
    };
    assert_eq!(rate.dims.0[5], 1);
    let Some(BcValue::Signal(TimeSignal::Table { dims, .. })) =
        decoded.scenario().base_bcs[0].value.as_ref()
    else {
        panic!("decoded fixture must retain its table signal");
    };
    assert_eq!(dims.0[5], -1);
    let SpectrumModel::Dryden { sigma, .. } = &decoded.scenario().ensembles[1].model else {
        panic!("decoded fixture must retain its Dryden ensemble");
    };
    assert_eq!(sigma.dims.0[5], 2);
}

#[test]
fn sc_002_compatibility_checks_catch_seeded_violations() {
    // (a) Incompressible inlets with no outlet and unbalanced flux.
    let mut s = Scenario::new("bad-flux", 1, Environment::earth_lab());
    s.base_bcs.push(BoundaryCondition {
        region: "in".to_string(),
        physics: Physics::IncompressibleFlow,
        kind: BcKind::MassFlowInlet,
        value: Some(BcValue::Uniform(QtyAny::new(0.9, MASS_FLOW))),
        compatibility: Some(Compat::Incompressible),
        frame: 0,
    });
    let violations = s.validate();
    let flux = violations
        .iter()
        .find(|v| v.code == "flux-imbalance")
        .expect("net-flux violation must be caught");
    assert!(
        flux.fix.contains("pressure outlet"),
        "fix must be actionable"
    );
    // Adding the outlet repairs it.
    s.base_bcs.push(BoundaryCondition {
        region: "out".to_string(),
        physics: Physics::IncompressibleFlow,
        kind: BcKind::PressureOutlet,
        value: Some(BcValue::Uniform(QtyAny::new(0.0, PRESSURE))),
        compatibility: None,
        frame: 0,
    });
    assert!(
        s.validate().iter().all(|v| v.code != "flux-imbalance"),
        "outlet must absorb the imbalance"
    );

    // (b) Inconsistent frame chains: a cycle and a dangling parent.
    let mut s2 = Scenario::new("bad-frames", 1, Environment::earth_lab());
    let spin = |id: u32, name: &str, parent: u32| Frame {
        id: FrameId(id),
        name: name.to_string(),
        parent: FrameId(parent),
        motion: FrameMotion::Rotating {
            axis: [0.0, 0.0, 1.0],
            center: Vec3::new(0.0, 0.0, 0.0),
            rate: QtyAny::new(1.0, RATE),
        },
    };
    s2.frames.add(spin(1, "a", 2));
    s2.frames.add(spin(2, "b", 1));
    s2.frames.add(spin(3, "c", 99));
    let v2 = s2.validate();
    assert!(v2.iter().any(|v| v.code == "frame-chain-cyclic"));
    assert!(v2.iter().any(|v| v.code == "frame-parent-missing"));

    // (c) Dimension violations + missing compatibility + bad combos.
    let mut s3 = Scenario::new("bad-dims", 1, Environment::earth_lab());
    s3.base_bcs.push(BoundaryCondition {
        region: "in".to_string(),
        physics: Physics::IncompressibleFlow,
        kind: BcKind::Dirichlet,
        value: Some(BcValue::Uniform(QtyAny::new(
            300.0,
            Dims([0, 0, 0, 1, 0, 0]),
        ))),
        compatibility: None,
        frame: 7, // undefined frame
    });
    s3.base_bcs.push(BoundaryCondition {
        region: "in2".to_string(),
        physics: Physics::IncompressibleFlow,
        kind: BcKind::MassFlowInlet,
        value: Some(BcValue::Uniform(QtyAny::new(0.1, MASS_FLOW))),
        compatibility: None, // flux inlet must declare a regime
        frame: 0,
    });
    s3.combinations.push(Combination {
        name: "c".to_string(),
        terms: vec![("ghost".to_string(), 1.4)],
    });
    s3.contacts.push(ContactLaw {
        region_a: "a".to_string(),
        region_b: "b".to_string(),
        model: ContactModel::Coulomb {
            mu_s: 0.2,
            mu_k: 0.5, // kinetic above static
        },
    });
    let v3 = s3.validate();
    for code in [
        "bc-dims",
        "bc-frame-missing",
        "bc-compat-missing",
        "combo-case-missing",
        "contact-coulomb-range",
    ] {
        let hit = v3.iter().find(|v| v.code == code);
        assert!(hit.is_some(), "expected violation {code}");
        assert!(
            !hit.expect("present").fix.is_empty(),
            "{code} must carry a fix"
        );
    }
    verdict(
        "sc-002",
        "flux imbalance, cyclic/dangling frames, dims, compat, combos, contacts all caught \
         with structured fixes",
    );
}

#[test]
fn sc_002a_ramp_and_table_from_zero_are_checked_after_t_zero() {
    let signals = [
        (
            "ramp",
            TimeSignal::Ramp {
                t_start: 0.0,
                t_end: 2.0,
                from: QtyAny::new(0.0, MASS_FLOW),
                to: QtyAny::new(0.75, MASS_FLOW),
            },
        ),
        (
            "table",
            TimeSignal::Table {
                times: vec![0.0, 1.0, 2.0],
                values: vec![0.0, 0.75, 0.75],
                dims: MASS_FLOW,
                interp: Interp::Linear,
            },
        ),
    ];
    for (name, signal) in signals {
        let mut scenario = Scenario::new(name, 1, Environment::earth_lab());
        scenario.base_bcs.push(BoundaryCondition {
            region: format!("{name}-inlet"),
            physics: Physics::IncompressibleFlow,
            kind: BcKind::MassFlowInlet,
            value: Some(BcValue::Signal(signal)),
            compatibility: Some(Compat::Incompressible),
            frame: 0,
        });
        let violations = scenario.validate();
        let flux = violations
            .iter()
            .find(|violation| violation.code == "flux-imbalance")
            .unwrap_or_else(|| panic!("{name} from zero must fail after t=0: {violations:#?}"));
        assert!(
            flux.what.contains("at t=") && !flux.what.contains("t=0.000000e0"),
            "the imbalance must be tied to a nonzero exact breakpoint: {flux:?}"
        );
    }
    verdict(
        "sc-002a",
        "ramp/table mass flows that vanish at t=0 are rejected at their deterministic nonzero breakpoints without a pressure outlet",
    );
}

#[test]
fn sc_002e_smooth_flux_grid_counterexample_is_deterministic() {
    let mut scenario = Scenario::new("mixed-flux-grid", 1, Environment::earth_lab());
    let signals = [
        (
            "ramp",
            TimeSignal::Ramp {
                t_start: 2.0,
                t_end: 6.0,
                from: QtyAny::new(0.0, MASS_FLOW),
                to: QtyAny::new(1.0, MASS_FLOW),
            },
        ),
        (
            "table",
            TimeSignal::Table {
                times: vec![2.0, 6.0],
                values: vec![0.0, -1.0],
                dims: MASS_FLOW,
                interp: Interp::Linear,
            },
        ),
        (
            "smooth",
            TimeSignal::Chebfun(ChebProfile {
                // On [2, 6], this is 1 - x_ref^2: zero at both exact
                // breakpoints and positive only inside the declared domain.
                // Cheb1 stores c0 unhalved, so 1 - x_ref^2 is
                // c0=1, c2=-1/2 under its 1/2*c0 convention.
                cheb: fs_cheb::Cheb1::from_coeffs(2.0, 6.0, vec![1.0, 0.0, -0.5]),
                dims: MASS_FLOW,
            }),
        ),
    ];
    for (name, signal) in signals {
        scenario.base_bcs.push(BoundaryCondition {
            region: format!("{name}-inlet"),
            physics: Physics::IncompressibleFlow,
            kind: BcKind::MassFlowInlet,
            value: Some(BcValue::Signal(signal)),
            compatibility: Some(Compat::Incompressible),
            frame: 0,
        });
    }

    let first = scenario.validate();
    let replay = scenario.validate();
    assert_eq!(
        first, replay,
        "mixed-signal checkpoint traversal must replay"
    );
    let flux: Vec<_> = first
        .iter()
        .filter(|violation| violation.code == "flux-imbalance")
        .collect();
    assert_eq!(
        flux.len(),
        1,
        "unexpected mixed-signal findings: {first:#?}"
    );
    assert!(
        flux[0].what.contains("at t=") && !flux[0].what.contains("t=0.000000e0"),
        "one sampled smooth imbalance is a valid counterexample: {:?}",
        flux[0]
    );
    assert!(
        first
            .iter()
            .all(|violation| violation.code != "flux-certification-unavailable"),
        "a concrete counterexample must take precedence over no-proof: {first:#?}"
    );
    verdict(
        "sc-002e",
        "the bounded Chebfun grid replays deterministically and may refute balance with a concrete counterexample without certifying a green grid",
    );
}

#[test]
fn sc_002f_hold_transition_cannot_hide_behind_green_endpoints() {
    let hold = TimeSignal::Table {
        times: vec![0.0, 1.0],
        values: vec![0.0, -1.0],
        dims: MASS_FLOW,
        interp: Interp::Hold,
    };
    let ramp = TimeSignal::Ramp {
        t_start: 0.0,
        t_end: 1.0,
        from: QtyAny::new(0.0, MASS_FLOW),
        to: QtyAny::new(1.0, MASS_FLOW),
    };
    for time in [0.0, 1.0] {
        let endpoint_net =
            hold.eval(time).expect("valid hold").value + ramp.eval(time).expect("valid ramp").value;
        assert_eq!(endpoint_net, 0.0, "fixture endpoint must be balanced");
    }

    let mut scenario = Scenario::new("hold-transition-flux", 1, Environment::earth_lab());
    for (region, signal) in [("hold", hold), ("ramp", ramp)] {
        scenario.base_bcs.push(BoundaryCondition {
            region: region.to_string(),
            physics: Physics::IncompressibleFlow,
            kind: BcKind::MassFlowInlet,
            value: Some(BcValue::Signal(signal)),
            compatibility: Some(Compat::Incompressible),
            frame: 0,
        });
    }
    let findings = scenario.validate();
    assert_eq!(
        findings
            .iter()
            .filter(|finding| finding.code == "flux-certification-unavailable")
            .count(),
        1,
        "green Hold endpoints must not certify the unchecked interior: {findings:#?}"
    );
    assert!(
        findings
            .iter()
            .all(|finding| finding.code != "flux-imbalance")
    );
    verdict(
        "sc-002f",
        "balanced Hold/Ramp sample instants refuse because finite checkpoints cannot certify every floating-point time",
    );
}

#[test]
fn sc_002g_relative_flux_interior_cannot_hide_behind_endpoints() {
    let mut scenario = Scenario::new("linear-zero-crossing-flux", 1, Environment::earth_lab());
    for (region, from, to) in [("first", 1.0, -1.0), ("second", -1.0 + 1e-9, 1.0 + 1e-9)] {
        scenario.base_bcs.push(BoundaryCondition {
            region: region.to_string(),
            physics: Physics::IncompressibleFlow,
            kind: BcKind::MassFlowInlet,
            value: Some(BcValue::Signal(TimeSignal::Ramp {
                t_start: 0.0,
                t_end: 1.0,
                from: QtyAny::new(from, MASS_FLOW),
                to: QtyAny::new(to, MASS_FLOW),
            })),
            compatibility: Some(Compat::Incompressible),
            frame: 0,
        });
    }
    let findings = scenario.validate();
    assert_eq!(
        findings
            .iter()
            .filter(|finding| finding.code == "flux-certification-unavailable")
            .count(),
        1,
        "endpoint-relative tolerance must not certify an unchecked gross-flow minimum: {findings:#?}"
    );
    assert!(
        findings
            .iter()
            .all(|finding| finding.code != "flux-imbalance")
    );
    verdict(
        "sc-002g",
        "time-varying relative balance refuses when endpoint screens cannot certify an interior gross-flow minimum",
    );
}

#[test]
fn sc_002h_constant_chebfun_has_an_all_time_algebraic_proof() {
    let mut scenario = Scenario::new("grid-balanced-smooth-flux", 1, Environment::earth_lab());
    let signals = [
        TimeSignal::Chebfun(ChebProfile {
            cheb: fs_cheb::Cheb1::from_coeffs(0.0, 1.0, vec![2.0]),
            dims: MASS_FLOW,
        }),
        TimeSignal::Constant(QtyAny::new(-1.0, MASS_FLOW)),
    ];
    for (index, signal) in signals.into_iter().enumerate() {
        scenario.base_bcs.push(BoundaryCondition {
            region: format!("balanced-{index}"),
            physics: Physics::IncompressibleFlow,
            kind: BcKind::MassFlowInlet,
            value: Some(BcValue::Signal(signal)),
            compatibility: Some(Compat::Incompressible),
            frame: 0,
        });
    }
    let findings = scenario.validate();
    assert!(
        findings.is_empty(),
        "the constant Chebfun reduces algebraically to its half-c0 value: {findings:#?}"
    );
    scenario.base_bcs.push(BoundaryCondition {
        region: "pressure-relief".to_string(),
        physics: Physics::IncompressibleFlow,
        kind: BcKind::PressureOutlet,
        value: Some(BcValue::Uniform(QtyAny::new(101_325.0, PRESSURE))),
        compatibility: None,
        frame: 0,
    });
    let outlet_findings = scenario.validate();
    assert!(
        outlet_findings.is_empty(),
        "the declared pressure outlet satisfies the compatibility alternative: {outlet_findings:#?}"
    );
    verdict(
        "sc-002h",
        "constant Chebfun totals carry an all-time algebraic proof; a pressure outlet remains an explicit compatibility alternative",
    );
}

#[test]
fn sc_002i_uniform_and_constant_totals_remain_certifiable() {
    let mut scenario = Scenario::new("certifiable-constant-flux", 1, Environment::earth_lab());
    let values = [
        BcValue::Uniform(QtyAny::new(1.0, MASS_FLOW)),
        BcValue::Signal(TimeSignal::Constant(QtyAny::new(-1.0, MASS_FLOW))),
    ];
    for (index, value) in values.into_iter().enumerate() {
        scenario.base_bcs.push(BoundaryCondition {
            region: format!("constant-{index}"),
            physics: Physics::IncompressibleFlow,
            kind: BcKind::MassFlowInlet,
            value: Some(value),
            compatibility: Some(Compat::Incompressible),
            frame: 0,
        });
    }

    let findings = scenario.validate();
    assert!(
        findings.is_empty(),
        "uniform and TimeSignal::Constant totals are exactly checkable: {findings:#?}"
    );
    verdict(
        "sc-002i",
        "uniform and TimeSignal::Constant mass-flow totals retain the certifiable all-time path",
    );
}

#[test]
fn sc_001b_non_ascii_names_round_trip() {
    // Regression: the IR string parser decoded bytes as Latin-1 (`push(byte as
    // char)`), splitting every multi-byte UTF-8 code point, so any non-ASCII
    // name (scenario/region/frame) silently corrupted on parse — violating the
    // round-trip losslessness invariant. The writer emits proper UTF-8.
    let mut s = Scenario::new("Kármán–pour café ✓", 7, Environment::earth_lab());
    s.frames.add(Frame {
        id: FrameId(1),
        name: "vase — 花瓶".to_string(),
        parent: FrameId(0),
        motion: FrameMotion::Fixed {
            orientation: Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), 0.0),
            translation: Vec3::new(0.0, 0.0, 0.0),
        },
    });
    s.base_bcs.push(BoundaryCondition {
        region: "über-inlet — 入口".to_string(),
        physics: Physics::IncompressibleFlow,
        kind: BcKind::WallNoSlip,
        value: None,
        compatibility: None,
        frame: 0,
    });
    assert_eq!(
        s.validate(),
        Vec::new(),
        "non-ASCII exact identities are admissible when nonempty and unique"
    );
    let text = write_ir(&s);
    let back = parse_ir(&text).expect("non-ASCII IR parses");
    assert_eq!(
        back.scenario(),
        &s,
        "non-ASCII names must round-trip losslessly"
    );
    verdict(
        "sc-001b",
        "scenario/frame/region names with non-ASCII (é, ü, –, ✓, CJK) round-trip losslessly",
    );
}

#[test]
fn sc_001c_string_escapes_are_canonical_and_unambiguous() {
    let mut scenario = Scenario::new(r#"quoted "name" and \ path"#, 7, Environment::earth_lab());
    scenario.frames.add(Frame {
        id: FrameId(1),
        name: r#"frame \ "one""#.to_string(),
        parent: FrameId(0),
        motion: FrameMotion::Fixed {
            orientation: Quat::identity(),
            translation: Vec3::new(0.0, 0.0, 0.0),
        },
    });
    let canonical = write_ir(&scenario);
    let decoded = parse_ir(&canonical).expect("writer escapes must parse");
    assert_eq!(decoded.scenario(), &scenario);
    assert_eq!(write_ir(decoded.scenario()), canonical);
    assert!(decoded.canonicalization().is_none());

    let unknown_escape = canonical.replacen("quoted", r"quo\qted", 1);
    assert_ne!(unknown_escape, canonical, "escape mutation must apply");
    let error = parse_ir(&unknown_escape).expect_err("unknown escapes are non-canonical");
    assert!(
        error.to_string().contains("unsupported string escape"),
        "unexpected diagnostic: {error}"
    );
    verdict(
        "sc-001c",
        "IR accepts exactly the writer's quote/backslash escapes and rejects alias encodings",
    );
}

#[test]
fn sc_001d_canonical_ir_normalizes_physically_irrelevant_signed_zero() {
    let positive_zero = Scenario::new("zero", 11, Environment::earth_lab());
    let mut negative_zero = positive_zero.clone();
    negative_zero.environment.gravity[0].value = -0.0;

    assert_eq!(
        positive_zero, negative_zero,
        "derived semantic equality aliases signed zero"
    );
    assert_eq!(
        write_ir(&positive_zero),
        write_ir(&negative_zero),
        "equal scenarios must have one canonical byte identity"
    );
    let canonical = write_ir(&negative_zero);
    let negative_zero_wire = canonical.replacen("(qty 0 1 0 -2 0 0 0)", "(qty -0 1 0 -2 0 0 0)", 1);
    assert_ne!(
        negative_zero_wire, canonical,
        "the v2 signed-zero wire mutation must apply"
    );
    let decoded_negative_zero =
        parse_ir(&negative_zero_wire).expect("finite v2 negative zero parses canonically");
    let source_receipt = decoded_negative_zero
        .canonicalization()
        .expect("noncanonical v2 signed zero retains exact source identity");
    assert_eq!(
        source_receipt.rule(),
        SourceCanonicalizationRule::CanonicalV2Reemission
    );
    assert!(source_receipt.verifies(negative_zero_wire.as_bytes(), canonical.as_bytes()));
    assert_eq!(
        decoded_negative_zero.scenario().environment.gravity[0]
            .value
            .to_bits(),
        0.0_f64.to_bits(),
        "parser admission must normalize signed zero in memory"
    );
    assert_eq!(decoded_negative_zero.scenario(), &positive_zero);
    assert_eq!(
        write_ir(decoded_negative_zero.scenario()),
        canonical,
        "noncanonical v2 signed zero must re-emit as the unique canonical bytes"
    );
    assert_eq!(
        hash_bytes(write_ir(decoded_negative_zero.scenario()).as_bytes()),
        hash_bytes(canonical.as_bytes()),
        "semantic equality must imply one canonical content hash"
    );
    assert_eq!(
        write_ir(
            parse_ir(&canonical)
                .expect("canonical signed-zero form parses")
                .scenario()
        ),
        canonical,
        "canonical writer must be idempotent"
    );

    let legacy_negative_zero =
        LEGACY_MINIMAL_IR.replacen("(qty 0 1 0 -2 0 0)", "(qty -0 1 0 -2 0 0)", 1);
    assert_ne!(
        legacy_negative_zero, LEGACY_MINIMAL_IR,
        "the legacy signed-zero wire mutation must apply"
    );
    let legacy_positive = parse_ir(LEGACY_MINIMAL_IR).expect("legacy positive zero parses");
    let legacy_negative =
        parse_ir(&legacy_negative_zero).expect("legacy negative zero parses canonically");
    assert!(legacy_positive.canonicalization().is_none());
    assert!(legacy_negative.canonicalization().is_none());
    assert_eq!(
        legacy_negative.scenario().environment.gravity[0]
            .value
            .to_bits(),
        0.0_f64.to_bits(),
        "legacy migration must also normalize signed zero in memory"
    );
    assert_eq!(legacy_negative.scenario(), legacy_positive.scenario());
    let legacy_canonical = write_ir(legacy_positive.scenario());
    assert_eq!(write_ir(legacy_negative.scenario()), legacy_canonical);
    let positive_receipt = legacy_positive
        .migration()
        .expect("legacy positive zero carries migration evidence");
    let negative_receipt = legacy_negative
        .migration()
        .expect("legacy negative zero carries migration evidence");
    assert_ne!(
        positive_receipt.old_hash(),
        negative_receipt.old_hash(),
        "distinct supplied authority bytes retain distinct source hashes"
    );
    assert_eq!(
        positive_receipt.new_hash(),
        negative_receipt.new_hash(),
        "semantically equal legacy zeros migrate to one canonical identity"
    );
    assert!(positive_receipt.verifies(LEGACY_MINIMAL_IR.as_bytes(), legacy_canonical.as_bytes()));
    assert!(
        negative_receipt.verifies(legacy_negative_zero.as_bytes(), legacy_canonical.as_bytes())
    );

    for value in [-1.0, f64::from_bits(0x8000_0000_0000_0001)] {
        let mut negative_nonzero = positive_zero.clone();
        negative_nonzero.environment.gravity[0].value = value;
        let negative_nonzero_ir = write_ir(&negative_nonzero);
        let reparsed = parse_ir(&negative_nonzero_ir)
            .expect("negative finite nonzero values remain representable");
        assert_eq!(
            reparsed.scenario().environment.gravity[0].value.to_bits(),
            value.to_bits(),
            "canonicalization must preserve representative negative nonzero bit patterns"
        );
        assert_eq!(write_ir(reparsed.scenario()), negative_nonzero_ir);
    }
    verdict(
        "sc-001d",
        "v2 and legacy parser admission normalize signed zero while retaining source receipts and negative normal/subnormal bits",
    );
}

#[test]
fn sc_001f_noncanonical_v2_sources_retain_tamper_checked_identity() {
    let scenario = Scenario::new("source-identity", 11, Environment::earth_lab());
    let canonical = write_ir(&scenario);
    let canonical_decoded = parse_ir(&canonical).expect("canonical v2 parses");
    assert!(canonical_decoded.migration().is_none());
    assert!(
        canonical_decoded.canonicalization().is_none(),
        "exact writer output needs no source-canonicalization receipt"
    );

    let aliases = [
        format!(" \n{canonical}\t"),
        canonical.replacen(":version 2", ":version 02", 1),
        canonical.replacen("\"source-identity\" 11 ", "\"source-identity\" 011 ", 1),
        canonical.replacen("(qty 0 ", "(qty 0.0 ", 1),
        canonical.replacen("(qty 0 ", "(qty -0 ", 1),
    ];
    let mut source_hashes = Vec::new();
    for alias in &aliases {
        assert_ne!(alias, &canonical, "source alias mutation must apply");
        let decoded = parse_ir(alias).expect("admitted v2 alias parses");
        assert_eq!(decoded.source_version(), SCENARIO_IR_VERSION);
        assert!(decoded.migration().is_none());
        assert_eq!(decoded.scenario(), &scenario);
        assert_eq!(write_ir(decoded.scenario()), canonical);

        let receipt = decoded
            .canonicalization()
            .expect("every admitted noncanonical v2 source retains a receipt");
        assert_eq!(receipt.source_version(), SCENARIO_IR_VERSION);
        assert_eq!(receipt.canonical_version(), SCENARIO_IR_VERSION);
        assert_eq!(
            receipt.rule(),
            SourceCanonicalizationRule::CanonicalV2Reemission
        );
        assert_eq!(receipt.source_hash(), hash_bytes(alias.as_bytes()));
        assert_eq!(receipt.canonical_hash(), hash_bytes(canonical.as_bytes()));
        assert_ne!(receipt.source_hash(), receipt.canonical_hash());
        assert!(receipt.verifies(alias.as_bytes(), canonical.as_bytes()));
        assert!(
            !receipt.verifies(format!("{alias} ").as_bytes(), canonical.as_bytes()),
            "source-byte tampering must invalidate the receipt"
        );
        assert!(
            !receipt.verifies(alias.as_bytes(), format!("{canonical} ").as_bytes()),
            "canonical-byte tampering must invalidate the receipt"
        );
        source_hashes.push(receipt.source_hash());
    }
    source_hashes.sort_unstable();
    source_hashes.dedup();
    assert_eq!(
        source_hashes.len(),
        aliases.len(),
        "distinct accepted authority spellings retain distinct source identities"
    );

    let explicit_v1 = LEGACY_MINIMAL_IR.replacen("(scenario ", "(scenario :version 1 ", 1);
    let legacy = parse_ir(&explicit_v1).expect("explicit v1 source parses");
    assert_eq!(legacy.source_version(), LEGACY_SCENARIO_IR_VERSION);
    assert!(legacy.migration().is_some());
    assert!(legacy.canonicalization().is_none());

    verdict(
        "sc-001f",
        "accepted v2 whitespace, version, integer, float, and signed-zero aliases retain exact tamper-checked source-to-canonical receipts",
    );
}

/// Replace the balanced sub-form beginning at `head` (e.g. `"(fixed"`) with
/// just its head token (`"(fixed)"`) — a truncated, under-arity form.
fn truncate_form(ir: &str, head: &str) -> String {
    let start = ir.find(head).expect("truncation target form present in IR");
    let mut depth = 0i32;
    let mut end = ir.len();
    for (i, ch) in ir[start..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    end = start + i + 1; // ')' is one byte
                    break;
                }
            }
            _ => {}
        }
    }
    let mut out = String::with_capacity(ir.len());
    out.push_str(&ir[..start]);
    out.push_str(head); // "(fixed"
    out.push(')'); // -> "(fixed)"
    out.push_str(&ir[end..]);
    out
}

#[test]
fn sc_001g_semantic_parse_refusals_retain_exact_nested_paths_and_spans() {
    let canonical = write_ir(&rich_scenario());

    let mut nonfinite = canonical.clone();
    let model_head = "(kanai-tajimi ";
    let number_start = nonfinite.find(model_head).expect("KT model is present") + model_head.len();
    let number_end = number_start
        + nonfinite[number_start..]
            .find(' ')
            .expect("KT s0 terminator");
    nonfinite.replace_range(number_start..number_end, "NaN");
    let error = parse_ir(&nonfinite).expect_err("non-finite nested model value must refuse");
    let ScenarioError::Parse { span, path, what } = error else {
        panic!("expected a located parse refusal");
    };
    assert_eq!(
        span,
        IrSourceSpan {
            start: number_start,
            end: number_start + 3,
        }
    );
    assert_eq!(path, "$.ensembles[0].model.s0");
    assert!(what.contains("finite number"));

    let truncated = truncate_form(&canonical, "(fixed");
    let fixed_start = truncated.find("(fixed)").expect("truncated fixed form");
    let error = parse_ir(&truncated).expect_err("truncated fixed motion must refuse");
    let ScenarioError::Parse { span, path, what } = error else {
        panic!("expected a located motion refusal");
    };
    assert_eq!(
        span,
        IrSourceSpan {
            start: fixed_start,
            end: fixed_start + "(fixed)".len(),
        }
    );
    assert_eq!(path, "$.frames[2].motion");
    assert!(what.contains("orientation and translation"));

    let mut reversed_profile = canonical.clone();
    let profile_start = reversed_profile
        .find("(profile ")
        .expect("profile is present");
    let domain_marker = ") 0 1 (coeffs";
    let domain_start = profile_start
        + reversed_profile[profile_start..]
            .find(domain_marker)
            .expect("profile domain is present")
        + 2;
    reversed_profile.replace_range(domain_start..domain_start + 3, "2 1");
    let error = parse_ir(&reversed_profile).expect_err("reversed profile domain must refuse");
    let ScenarioError::Parse { span, path, what } = error else {
        panic!("expected a located profile refusal");
    };
    assert_eq!(
        span,
        IrSourceSpan {
            start: domain_start,
            end: domain_start + 3,
        }
    );
    assert_eq!(path, "$.base_bcs[3].value.profile.domain");
    assert!(what.contains("finite a < b"));

    let mut wrong_contact_model = canonical.clone();
    let model_start = wrong_contact_model
        .find("(coulomb ")
        .expect("Coulomb contact model is present");
    let model_end = model_start
        + wrong_contact_model[model_start..]
            .find(')')
            .expect("Coulomb contact model terminator")
        + 1;
    wrong_contact_model.replace_range(model_start + 1..model_start + 8, "coulomx");
    let error = parse_ir(&wrong_contact_model).expect_err("unknown contact model must refuse");
    let ScenarioError::Parse { span, path, what } = error else {
        panic!("expected a located contact-model refusal");
    };
    assert_eq!(
        span,
        IrSourceSpan {
            start: model_start,
            end: model_end,
        }
    );
    assert_eq!(path, "$.contacts[0].model");
    assert!(what.contains("expected (coulomb ...) form"));

    verdict(
        "sc-001g",
        "nested model scalars, frame motions, profile domains, and contact models retain exact structural paths and source spans",
    );
}

#[test]
fn sc_002b_truncated_ir_forms_error_not_panic() {
    // Regression: several parser arms indexed `rest[0]`/`rest[0..2]` without an
    // arity check, so a truncated form panicked (index out of bounds) instead
    // of returning `ScenarioError::Parse`. `parse_ir` is public and documented
    // to return `Result` on malformed input. Truncate each sub-form in a valid
    // scenario's IR to just its head and confirm a clean error, not a panic.
    let ir = write_ir(&rich_scenario());
    for head in [
        "(fixed",
        "(rotating",
        "(tilt",
        "(dryden",
        "(kanai-tajimi",
        "(uniform",
    ] {
        let broken = truncate_form(&ir, head);
        assert!(
            parse_ir(&broken).is_err(),
            "truncated {head}) form must return an error, not panic"
        );
    }
    verdict(
        "sc-002b",
        "truncated frame/model/bc IR forms return Parse errors, never an index-OOB panic",
    );
}

#[test]
fn sc_002c_ensemble_rejects_nan_producing_spectra() {
    // Regression: KanaiTajimi `check` validated S0/zeta_g but NOT omega_g (the
    // psd divisor `r = ω/ω_g`), and Dryden had no positivity check at all
    // (`mean_speed` is the divisor `x = l·ω/v`). A zero divisor makes every
    // realization NaN/inf, yet `validate()` admitted the ensemble. Both now
    // fail closed.
    let mut s = Scenario::new("nan-ensembles", 1, Environment::earth_lab());
    s.ensembles.push(StochasticEnsemble {
        name: "kt-zero-omega".to_string(),
        seed: 1,
        members: 2,
        duration: QtyAny::new(1.0, TIME),
        dt: QtyAny::new(0.1, TIME),
        model: SpectrumModel::KanaiTajimi {
            s0: 0.02,
            omega_g: QtyAny::new(0.0, RATE),
            zeta_g: 0.5,
        },
    });
    s.ensembles.push(StochasticEnsemble {
        name: "dryden-zero-speed".to_string(),
        seed: 2,
        members: 2,
        duration: QtyAny::new(1.0, TIME),
        dt: QtyAny::new(0.1, TIME),
        model: SpectrumModel::Dryden {
            sigma: QtyAny::new(1.0, Dims([1, 0, -1, 0, 0, 0])),
            length_scale: QtyAny::new(10.0, Dims([1, 0, 0, 0, 0, 0])),
            mean_speed: QtyAny::new(0.0, Dims([1, 0, -1, 0, 0, 0])),
        },
    });
    let v = s.validate();
    assert!(
        v.iter().any(|x| x.code == "ensemble-kt-params"),
        "zero omega_g (KT psd divisor) must be rejected"
    );
    assert!(
        v.iter().any(|x| x.code == "ensemble-dryden-params"),
        "zero mean_speed (Dryden psd divisor) must be rejected"
    );
    verdict(
        "sc-002c",
        "ensembles whose PSD divisor (omega_g / mean_speed) is zero fail closed, not admitted as NaN",
    );
}

#[test]
fn sc_002d_signal_failure_is_not_misreported_as_a_frame_cycle() {
    // Regression: the cycle check was `world_pose(...).is_err()`, which returns
    // Err both for a real cycle AND for a `local_pose` evaluation failure. An
    // ACYCLIC frame whose Tilt angle is an (independently flagged) empty table
    // therefore got a SPURIOUS `frame-chain-cyclic` violation on top of the
    // real `signal-table-shape` one, misdirecting repair. The check is now
    // structural (no pose evaluation).
    let mut s = Scenario::new("acyclic-with-bad-signal", 1, Environment::earth_lab());
    s.frames.add(Frame {
        id: FrameId(1),
        name: "base".to_string(),
        parent: FrameId(0),
        motion: FrameMotion::Fixed {
            orientation: Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), 0.0),
            translation: Vec3::new(0.0, 0.0, 0.0),
        },
    });
    // Acyclic child of frame 1 whose Tilt angle is an empty table.
    s.frames.add(Frame {
        id: FrameId(2),
        name: "tilter".to_string(),
        parent: FrameId(1),
        motion: FrameMotion::Tilt {
            axis: [0.0, 1.0, 0.0],
            center: Vec3::new(0.0, 0.0, 0.0),
            angle: TimeSignal::Table {
                interp: Interp::Linear,
                dims: Dims([0, 0, 0, 0, 0, 0]),
                times: vec![],
                values: vec![],
            },
        },
    });
    let v = s.validate();
    assert!(
        v.iter().any(|x| x.code == "signal-table-shape"),
        "the genuine empty-table defect must still be reported"
    );
    assert!(
        !v.iter().any(|x| x.code == "frame-chain-cyclic"),
        "an acyclic chain must NOT be flagged cyclic just because a signal failed to evaluate"
    );
    verdict(
        "sc-002d",
        "a local-pose/signal evaluation failure is reported as itself, not misattributed to a cycle",
    );
}

#[test]
fn sc_003_ensembles_reproduce_bitwise_from_seed() {
    let s = rich_scenario();
    for e in &s.ensembles {
        for member in 0..e.members.min(4) {
            let a = e.realize(member).expect("realize");
            let b = e.realize(member).expect("realize again");
            assert_eq!(a.values.len(), b.values.len());
            for (x, y) in a.values.iter().zip(b.values.iter()) {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "{}: member must be bitwise",
                    e.name
                );
            }
            if member > 0 {
                let prev = e.realize(member - 1).expect("prev member");
                assert_ne!(
                    a.values, prev.values,
                    "{}: members must differ from each other",
                    e.name
                );
            }
        }
        // A different seed produces a different realization.
        let mut reseeded = e.clone();
        reseeded.seed ^= 0xDEAD_BEEF;
        assert_ne!(
            e.realize(0).expect("a").values,
            reseeded.realize(0).expect("b").values,
            "{}: seed must matter",
            e.name
        );
    }
    // Carreau draws stay inside their declared bands.
    let rheo = &s.ensembles[2];
    for member in 0..rheo.members {
        let r = rheo.realize(member).expect("carreau");
        assert!(r.values[0] >= 8.0 && r.values[0] <= 15.0, "eta0 in band");
        assert!(r.values[1] >= 0.08 && r.values[1] <= 0.15, "etainf in band");
        assert!(r.values[2] >= 0.5 && r.values[2] <= 2.0, "lambda in band");
        assert!(r.values[3] >= 0.3 && r.values[3] <= 0.6, "n in band");
    }
    verdict(
        "sc-003",
        "KT/Dryden/Carreau members replay bitwise from the complete retained ensemble spec; bands respected",
    );
}

#[test]
fn sc_004_kanai_tajimi_matches_target_spectrum() {
    let members = 48u32;
    let n = 512usize;
    let dt = 0.05f64;
    let ens = StochasticEnsemble {
        name: "kt".to_string(),
        seed: 2026,
        members,
        duration: QtyAny::new(n as f64 * dt, TIME),
        dt: QtyAny::new(dt, TIME),
        model: SpectrumModel::KanaiTajimi {
            s0: 0.02,
            omega_g: QtyAny::new(12.0, RATE),
            zeta_g: 0.55,
        },
    };
    let d_omega = 2.0 * std::f64::consts::PI / (n as f64 * dt);
    // Ensemble-averaged periodogram at a band of harmonics.
    let band: Vec<usize> = (4..40).collect();
    let mut est = vec![0.0f64; band.len()];
    for member in 0..members {
        let r = ens.realize(member).expect("realize");
        for (slot, &k) in est.iter_mut().zip(band.iter()) {
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (j, &x) in r.values.iter().enumerate() {
                let phase = 2.0 * std::f64::consts::PI * (k * j % n) as f64 / n as f64;
                re += x * phase.cos();
                im -= x * phase.sin();
            }
            *slot += 2.0 * (re * re + im * im) / (n as f64 * n as f64 * d_omega);
        }
    }
    let mut rel_sum = 0.0f64;
    let mut rel_max = 0.0f64;
    for (avg, &k) in est.iter().map(|e| e / f64::from(members)).zip(band.iter()) {
        let target = ens
            .model
            .try_psd(k as f64 * d_omega)
            .expect("validated fixture has a finite PSD");
        let rel = (avg - target).abs() / target;
        rel_sum += rel;
        rel_max = rel_max.max(rel);
        assert!(
            rel < 0.75,
            "periodogram bin k={k} off by {rel:.3} (est {avg:.4e} vs target {target:.4e})"
        );
    }
    let rel_mean = rel_sum / band.len() as f64;
    assert!(
        rel_mean < 0.15,
        "band-averaged spectral mismatch {rel_mean:.3} exceeds statistical tolerance"
    );
    println!(
        "{{\"suite\":\"fs-scenario/conformance\",\"metric\":\"kt_spectrum_match\",\
         \"members\":{members},\"rel_mean\":{rel_mean:.4},\"rel_max\":{rel_max:.4}}}"
    );
    verdict(
        "sc-004",
        "48-member KT ensemble periodogram matches the target PSD across the band",
    );
}

#[test]
fn sc_005_frame_g0_laws_and_moving_frames() {
    let s = rich_scenario();
    let t = 1.5f64;
    // G0 composition: world pose of a chain equals the manual composition
    // of the locals, top-down.
    let f1 = &s.frames.frames[0];
    let f2 = &s.frames.frames[1];
    let f3 = &s.frames.frames[2];
    let manual = fs_scenario::FrameTree::local_pose(f1, t)
        .expect("l1")
        .compose(&fs_scenario::FrameTree::local_pose(f2, t).expect("l2"))
        .compose(&fs_scenario::FrameTree::local_pose(f3, t).expect("l3"));
    let chained = s.frames.world_pose(FrameId(3), t).expect("chain");
    let p = Point::new(0.3, -0.2, 0.7);
    let a = manual.transform_point(p).expect("manual");
    let b = chained.transform_point(p).expect("chained");
    assert!(
        (Vec3::new(a.x - b.x, a.y - b.y, a.z - b.z)).norm() < 1e-12,
        "composition law"
    );
    // The tilt schedule clamps and matches a directly-built motor.
    let tilt_at = |time: f64| -> Motor {
        let angle = match &f1.motion {
            FrameMotion::Tilt { angle, .. } => angle.eval(time).expect("angle").value,
            _ => unreachable!(),
        };
        let c = Vec3::new(0.2, 0.0, 0.35);
        Motor::translator(c.x, c.y, c.z)
            .compose(&Motor::rotor([0.0, 1.0, 0.0], angle))
            .compose(&Motor::translator(-c.x, -c.y, -c.z))
    };
    for time in [0.0, 0.7, 1.5, 3.0, 5.0] {
        let via_tree = s.frames.world_pose(FrameId(1), time).expect("pose");
        let direct = tilt_at(time);
        let pa = via_tree.transform_point(p).expect("a");
        let pb = direct.transform_point(p).expect("b");
        assert!(
            (Vec3::new(pa.x - pb.x, pa.y - pb.y, pa.z - pb.z)).norm() < 1e-12,
            "tilt schedule pose at t={time}"
        );
    }
    // Clamp: past the ramp end the pose freezes at 65°.
    let end = s.frames.world_pose(FrameId(1), 3.0).expect("end");
    let later = s.frames.world_pose(FrameId(1), 30.0).expect("later");
    let pe = end.transform_point(p).expect("e");
    let pl = later.transform_point(p).expect("l");
    assert!(
        (Vec3::new(pe.x - pl.x, pe.y - pl.y, pe.z - pl.z)).norm() < 1e-12,
        "ramp must clamp"
    );
    // A rotating frame leaves its own axis fixed.
    let center_point = Point::new(0.0, 0.0, 0.9);
    let spin = s.frames.frames[1].clone();
    let local = fs_scenario::FrameTree::local_pose(&spin, 2.0).expect("spin");
    let moved = local.transform_point(center_point).expect("fixed axis");
    assert!(
        (Vec3::new(moved.x, moved.y, moved.z - 0.9)).norm() < 1e-12,
        "points on the rotation axis must not move"
    );
    verdict(
        "sc-005",
        "chain composition == manual motor product; tilt ramp matches, clamps; axis fixed",
    );
}

#[test]
fn sc_006_unit_rescaling_coherence() {
    // G3: the same physics expressed through different unit spellings
    // must land on the same SI values and identical canonical IR.
    let deg = fs_qty::parse::parse_qty("65deg").expect("deg");
    let rad = fs_qty::parse::parse_qty("1.1344640137963142rad").expect("rad");
    assert_eq!(deg.dims, rad.dims, "angles agree on dimensions");
    assert!((deg.value - rad.value).abs() < 1e-15, "same SI value");
    let mm = fs_qty::parse::parse_qty("350mm").expect("mm");
    let m = fs_qty::parse::parse_qty("0.35m").expect("m");
    assert_eq!(mm.dims, m.dims);
    assert!((mm.value - m.value).abs() < 1e-15);
    // A scenario whose inputs came through either spelling validates
    // identically (dimension checks see only SI exponents).
    let mut a = Scenario::new("g3", 9, Environment::earth_lab());
    a.base_bcs.push(BoundaryCondition {
        region: "in".to_string(),
        physics: Physics::Thermal,
        kind: BcKind::Dirichlet,
        value: Some(BcValue::Uniform(
            fs_qty::parse::parse_qty("350K").expect("kelvin"),
        )),
        compatibility: None,
        frame: 0,
    });
    assert_eq!(a.validate(), Vec::new());
    let mut b = a.clone();
    b.base_bcs[0].value = Some(BcValue::Uniform(QtyAny::new(
        350.0,
        Dims([0, 0, 0, 1, 0, 0]),
    )));
    assert_eq!(
        write_ir(&a),
        write_ir(&b),
        "spellings converge to one canonical IR"
    );
    verdict(
        "sc-006",
        "deg/rad and mm/m spellings converge; validation + canonical IR are spelling-blind",
    );
}

#[test]
fn sc_007_ir_budgets_and_chebyshev_inputs_fail_closed() {
    let minimal = Scenario::new("budget", 1, Environment::earth_lab());
    let canonical = write_ir(&minimal);
    let defaults = IrParseBudget::default();

    // Every configurable dimension has a demonstrated exact-pass / one-less
    // refusal boundary on this retained canonical fixture.
    let exact_bytes = IrParseBudget {
        max_bytes: canonical.len(),
        ..defaults
    };
    parse_ir_with_budget(&canonical, exact_bytes).expect("exact byte budget admits fixture");
    let error = parse_ir_with_budget(
        &canonical,
        IrParseBudget {
            max_bytes: canonical.len() - 1,
            ..defaults
        },
    )
    .expect_err("byte budget minus one must refuse");
    assert!(error.to_string().contains("byte budget"));

    for (dimension, exact, below) in [
        ("depth", 4usize, 3usize),
        ("atom", 11usize, 10usize),
        ("list", 12usize, 11usize),
    ] {
        let exact_budget = match dimension {
            "depth" => IrParseBudget {
                max_depth: exact,
                ..defaults
            },
            "atom" => IrParseBudget {
                max_atom_bytes: exact,
                ..defaults
            },
            "list" => IrParseBudget {
                max_list_items: exact,
                ..defaults
            },
            _ => unreachable!(),
        };
        parse_ir_with_budget(&canonical, exact_budget)
            .unwrap_or_else(|error| panic!("exact {dimension} budget must pass: {error}"));
        let below_budget = match dimension {
            "depth" => IrParseBudget {
                max_depth: below,
                ..defaults
            },
            "atom" => IrParseBudget {
                max_atom_bytes: below,
                ..defaults
            },
            "list" => IrParseBudget {
                max_list_items: below,
                ..defaults
            },
            _ => unreachable!(),
        };
        let error = parse_ir_with_budget(&canonical, below_budget)
            .expect_err("budget minus one must refuse");
        assert!(
            error.to_string().contains("budget"),
            "{dimension} refusal must identify its budget: {error}"
        );
    }

    let exact_nodes = (1usize..=256)
        .find(|&max_nodes| {
            parse_ir_with_budget(
                &canonical,
                IrParseBudget {
                    max_nodes,
                    ..defaults
                },
            )
            .is_ok()
        })
        .expect("minimal fixture has a small finite node count");
    assert_eq!(
        exact_nodes, 65,
        "wire-shape node count is retained evidence"
    );
    let error = parse_ir_with_budget(
        &canonical,
        IrParseBudget {
            max_nodes: exact_nodes - 1,
            ..defaults
        },
    )
    .expect_err("node budget minus one must refuse");
    assert!(error.to_string().contains("node budget"));
    let error = parse_ir_with_budget(
        &canonical,
        IrParseBudget {
            max_depth: fs_scenario::ir::MAX_IR_PARSE_DEPTH + 1,
            ..defaults
        },
    )
    .expect_err("callers cannot raise the recursive hard-safety ceiling");
    assert!(error.to_string().contains("hard safety limit"));

    // The public parser must never unwind through Cheb1's asserting
    // constructor. Exercise every constructor precondition using malformed
    // authority bytes derived from a valid retained fixture.
    let profile_ir = write_ir(&rich_scenario());
    let empty_coefficients = truncate_form(&profile_ir, "(coeffs");
    let reversed_domain = profile_ir.replacen(") 0 1 (coeffs", ") 1 0 (coeffs", 1);
    assert_ne!(reversed_domain, profile_ir, "domain mutation must apply");
    let nonfinite_coefficient = profile_ir.replacen("(coeffs ", "(coeffs NaN ", 1);
    assert_ne!(
        nonfinite_coefficient, profile_ir,
        "coefficient mutation must apply"
    );
    for (name, malformed) in [
        ("empty coefficients", empty_coefficients),
        ("reversed domain", reversed_domain),
        ("non-finite coefficient", nonfinite_coefficient),
    ] {
        let error = parse_ir(&malformed).expect_err("malformed profile must return Parse");
        assert!(
            matches!(&error, fs_scenario::ScenarioError::Parse { .. }),
            "{name} returned the wrong error family: {error}"
        );
    }
    verdict(
        "sc-007",
        "byte/depth/node/atom/list budgets enforce exact boundaries; malformed Chebyshev IR returns Parse without unwind",
    );
}

#[test]
fn sc_007a_ir_decode_encode_heap_admission_is_end_to_end() {
    let mut scenario = rich_scenario();
    scenario.name = "admission-\"quoted\"-\\path-δ".to_string();
    let electric_potential = Dims([2, 1, -3, 0, -1, 0]);
    let metadata = PayloadMeta::new(
        QuantityContract::Dimensions(electric_potential),
        PayloadId::new("basis/world").expect("canonical basis id"),
        FrameId(0),
        OrientationParity::Even,
        ReferenceSemantics::Continuous,
    )
    .expect("valid typed-payload metadata");
    let payload = Payload::Scalar(
        ScalarPayload::new(
            metadata,
            SampleSource::fixed(QtyAny::new(12.0, electric_potential)),
        )
        .expect("valid electric-potential scalar"),
    );
    scenario.base_bcs.push(BoundaryCondition {
        region: "typed-\"boundary\"-\\authority-測試".to_string(),
        physics: Physics::Electrics,
        kind: BcKind::ElectricPotential,
        value: Some(BcValue::Typed(payload)),
        compatibility: None,
        frame: 0,
    });

    let write_plan = write_ir_plan(&scenario).expect("exact writer plan");
    assert!(write_plan.output_bytes > 0);
    assert!(
        write_plan.payload_bytes > 0,
        "fixture must exercise payload scratch"
    );
    let exact_write = IrWriteBudget {
        max_output_bytes: write_plan.output_bytes,
        max_heap_bytes: write_plan.peak_heap_bytes,
        max_work: write_plan.planned_work,
    };
    let canonical = write_ir_with_budget(&scenario, exact_write)
        .expect("exact output/heap/work caps admit complete emission");
    assert_eq!(canonical.len(), write_plan.output_bytes);
    assert_eq!(canonical, write_ir(&scenario));
    assert_eq!(
        write_ir_with_budget(&scenario, exact_write).expect("deterministic replay"),
        canonical
    );
    assert!(canonical.contains(r#"admission-\"quoted\"-\\path-δ"#));
    assert!(canonical.contains(r#"typed-\"boundary\"-\\authority-測試"#));

    for (resource, requested, short) in [
        (
            "output_bytes",
            write_plan.output_bytes as u128,
            IrWriteBudget {
                max_output_bytes: write_plan.output_bytes - 1,
                ..exact_write
            },
        ),
        (
            "heap_bytes",
            write_plan.peak_heap_bytes as u128,
            IrWriteBudget {
                max_heap_bytes: write_plan.peak_heap_bytes - 1,
                ..exact_write
            },
        ),
        (
            "work",
            write_plan.planned_work,
            IrWriteBudget {
                max_work: write_plan.planned_work - 1,
                ..exact_write
            },
        ),
    ] {
        let error = write_ir_with_budget(&scenario, short)
            .expect_err("one-short writer authority must refuse before publication");
        assert!(matches!(
            error,
            ScenarioError::Resource {
                operation: "encode",
                phase: "preflight",
                resource: observed,
                requested: observed_request,
                limit,
                completed: 0,
                planned,
            } if observed == resource
                && observed_request == requested
                && limit == requested - 1
                && planned == write_plan.planned_work
        ));
    }

    let decode_plan = plan_ir_decode(&canonical).expect("conservative decode plan");
    let exact_decode = IrDecodeBudget {
        max_heap_bytes: decode_plan.peak_heap_bytes,
        max_output_bytes: decode_plan.canonical_output_bytes,
        max_work: decode_plan.planned_work,
    };
    let decoded = parse_ir_with_resource_budget(&canonical, IrParseBudget::default(), exact_decode)
        .expect("exact decode caps admit syntax, semantic values, and receipt re-emission");
    assert_eq!(decoded.scenario(), &scenario);
    assert!(decoded.migration().is_none());
    assert!(decoded.canonicalization().is_none());

    for (resource, requested, short) in [
        (
            "heap_bytes",
            decode_plan.peak_heap_bytes as u128,
            IrDecodeBudget {
                max_heap_bytes: decode_plan.peak_heap_bytes - 1,
                ..exact_decode
            },
        ),
        (
            "output_bytes",
            decode_plan.canonical_output_bytes as u128,
            IrDecodeBudget {
                max_output_bytes: decode_plan.canonical_output_bytes - 1,
                ..exact_decode
            },
        ),
        (
            "work",
            decode_plan.planned_work,
            IrDecodeBudget {
                max_work: decode_plan.planned_work - 1,
                ..exact_decode
            },
        ),
    ] {
        let error = parse_ir_with_resource_budget(&canonical, IrParseBudget::default(), short)
            .expect_err("one-short decode authority must refuse before syntax allocation");
        assert!(matches!(
            error,
            ScenarioError::Resource {
                operation: "decode",
                phase: "preflight",
                resource: observed,
                requested: observed_request,
                limit,
                completed: 0,
                planned,
            } if observed == resource
                && observed_request == requested
                && limit == requested - 1
                && planned == decode_plan.planned_work
        ));
    }

    let legacy_plan = plan_ir_decode(LEGACY_MINIMAL_IR).expect("legacy decode plan");
    let exact_legacy = IrDecodeBudget {
        max_heap_bytes: legacy_plan.peak_heap_bytes,
        max_output_bytes: legacy_plan.canonical_output_bytes,
        max_work: legacy_plan.planned_work,
    };
    assert!(
        parse_ir_with_resource_budget(LEGACY_MINIMAL_IR, IrParseBudget::default(), exact_legacy,)
            .expect("exact legacy allocation boundary admits migration")
            .migration()
            .is_some()
    );
    let legacy_error = parse_ir_with_resource_budget(
        LEGACY_MINIMAL_IR,
        IrParseBudget::default(),
        IrDecodeBudget {
            max_heap_bytes: legacy_plan.peak_heap_bytes - 1,
            ..exact_legacy
        },
    )
    .expect_err("legacy migration must not publish under a one-short heap cap");
    assert!(matches!(
        legacy_error,
        ScenarioError::Resource {
            operation: "decode",
            phase: "preflight",
            resource: "heap_bytes",
            requested,
            limit,
            completed: 0,
            planned,
        } if requested == legacy_plan.peak_heap_bytes as u128
            && limit + 1 == requested
            && planned == legacy_plan.planned_work
    ));

    verdict(
        "sc-007a",
        "exact encode/decode heap-output-work plans admit collections, UTF-8 escapes, typed payloads, and legacy migration; one-short caps refuse before publication",
    );
}

#[test]
fn sc_008_result_apis_and_validation_refuse_nonfinite_public_values() {
    let bad_signals = [
        TimeSignal::Constant(QtyAny::dimensionless(f64::NAN)),
        TimeSignal::Ramp {
            t_start: 0.0,
            t_end: 1.0,
            from: QtyAny::dimensionless(0.0),
            to: QtyAny::dimensionless(f64::INFINITY),
        },
        TimeSignal::Table {
            times: vec![0.0, f64::NAN],
            values: vec![0.0, 1.0],
            dims: Dims::NONE,
            interp: Interp::Linear,
        },
        TimeSignal::Table {
            times: vec![0.0, 1.0],
            values: vec![0.0, f64::NEG_INFINITY],
            dims: Dims::NONE,
            interp: Interp::Hold,
        },
    ];
    for signal in &bad_signals {
        assert!(
            signal.eval(0.5).is_err(),
            "direct signal evaluation must independently refuse {signal:?}"
        );
    }
    let overflowing_ramp = TimeSignal::Ramp {
        t_start: 0.0,
        t_end: 1.0,
        from: QtyAny::dimensionless(f64::MAX),
        to: QtyAny::dimensionless(-f64::MAX),
    };
    assert_eq!(
        overflowing_ramp
            .eval(-1.0)
            .expect("left clamp")
            .value
            .to_bits(),
        f64::MAX.to_bits(),
        "clamped endpoints must not evaluate the overflowing delta"
    );
    assert_eq!(
        overflowing_ramp
            .eval(2.0)
            .expect("right clamp")
            .value
            .to_bits(),
        (-f64::MAX).to_bits(),
        "clamped endpoints must be returned exactly"
    );
    assert_eq!(
        overflowing_ramp.eval(0.5).expect("stable midpoint").value,
        0.0,
        "interior convex interpolation must not overflow opposite-sign endpoints"
    );
    let huge_time_table = TimeSignal::Table {
        times: vec![-f64::MAX, f64::MAX],
        values: vec![f64::MAX, -f64::MAX],
        dims: Dims::NONE,
        interp: Interp::Linear,
    };
    assert_eq!(
        huge_time_table
            .eval(0.0)
            .expect("scaled affine ratio")
            .value,
        0.0,
        "table interpolation must remain finite when direct time/value deltas overflow"
    );
    let degenerate_ramp = TimeSignal::Ramp {
        t_start: 1.0,
        t_end: 1.0,
        from: QtyAny::dimensionless(0.0),
        to: QtyAny::dimensionless(1.0),
    };
    assert!(
        degenerate_ramp.eval(0.0).is_err(),
        "a linear ramp requires a strict nonempty time interval"
    );

    let fixed_bad_quaternion = Frame {
        id: FrameId(1),
        name: "bad-quaternion".to_string(),
        parent: FrameId(0),
        motion: FrameMotion::Fixed {
            orientation: Quat {
                w: 2.0,
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            translation: Vec3::new(0.0, 0.0, 0.0),
        },
    };
    assert!(
        fs_scenario::FrameTree::local_pose(&fixed_bad_quaternion, 0.0).is_err(),
        "non-unit fixed quaternions must not reach Motor::from_parts"
    );
    let rotating_bad_axis = Frame {
        id: FrameId(2),
        name: "bad-axis".to_string(),
        parent: FrameId(0),
        motion: FrameMotion::Rotating {
            axis: [f64::NAN, 0.0, 1.0],
            center: Vec3::new(0.0, f64::INFINITY, 0.0),
            rate: QtyAny::new(f64::INFINITY, RATE),
        },
    };
    assert!(
        fs_scenario::FrameTree::local_pose(&rotating_bad_axis, 1.0).is_err(),
        "invalid rotating geometry/rate must fail before motor construction"
    );
    let derived_overflow = Frame {
        id: FrameId(3),
        name: "derived-overflow".to_string(),
        parent: FrameId(0),
        motion: FrameMotion::Rotating {
            axis: [
                0.577_350_269_189_625_8,
                0.577_350_269_189_625_8,
                0.577_350_269_189_625_8,
            ],
            center: Vec3::new(f64::MAX, -f64::MAX, 0.0),
            rate: QtyAny::new(std::f64::consts::PI, RATE),
        },
    };
    assert!(
        fs_scenario::FrameTree::local_pose(&derived_overflow, 1.0).is_err(),
        "finite center/rate inputs that overflow motor coefficients must be refused"
    );
    let mut overflowing_chain = fs_scenario::FrameTree::new();
    for (id, parent) in [(1, 0), (2, 1), (3, 2)] {
        overflowing_chain.add(Frame {
            id: FrameId(id),
            name: format!("huge-translation-{id}"),
            parent: FrameId(parent),
            motion: FrameMotion::Fixed {
                orientation: Quat::identity(),
                translation: Vec3::new(f64::MAX, 0.0, 0.0),
            },
        });
    }
    assert!(
        overflowing_chain.world_pose(FrameId(3), 0.0).is_err(),
        "finite local motors whose parent composition overflows must be refused"
    );
    assert!(
        fs_scenario::FrameTree::new()
            .world_pose(FrameId(0), f64::NAN)
            .is_err(),
        "even the world-frame fast path must reject non-finite time"
    );
    let duplicate_frame = Frame {
        id: FrameId(9),
        name: "duplicate-a".to_string(),
        parent: FrameId(0),
        motion: FrameMotion::Fixed {
            orientation: Quat::identity(),
            translation: Vec3::new(0.0, 0.0, 0.0),
        },
    };
    let mut ambiguous_tree = fs_scenario::FrameTree::new();
    ambiguous_tree.add(duplicate_frame.clone());
    ambiguous_tree.add(Frame {
        name: "duplicate-b".to_string(),
        ..duplicate_frame
    });
    assert!(
        ambiguous_tree.world_pose(FrameId(9), 0.0).is_err(),
        "the direct pose API must not resolve duplicate ids by first match"
    );

    let mut scenario = Scenario::new("nonfinite", 9, Environment::earth_lab());
    scenario.environment.gravity[0].value = f64::INFINITY;
    scenario.environment.ambient_temperature.value = -1.0;
    scenario.environment.ambient_pressure.value = f64::NAN;
    scenario.frames.add(fixed_bad_quaternion);
    scenario.frames.add(rotating_bad_axis);
    scenario.base_bcs.push(BoundaryCondition {
        region: "hot".to_string(),
        physics: Physics::Thermal,
        kind: BcKind::Dirichlet,
        value: Some(BcValue::Uniform(QtyAny::new(
            f64::INFINITY,
            Dims([0, 0, 0, 1, 0, 0]),
        ))),
        compatibility: Some(Compat::Incompressible),
        frame: 0,
    });
    scenario.base_bcs.push(BoundaryCondition {
        region: "trace".to_string(),
        physics: Physics::Thermal,
        kind: BcKind::Dirichlet,
        value: Some(BcValue::Signal(TimeSignal::Table {
            times: vec![0.0, 1.0],
            values: vec![293.0, f64::NAN],
            dims: Dims([0, 0, 0, 1, 0, 0]),
            interp: Interp::Linear,
        })),
        compatibility: None,
        frame: 0,
    });
    scenario.contacts.push(ContactLaw {
        region_a: "a".to_string(),
        region_b: "b".to_string(),
        model: ContactModel::Coulomb {
            mu_s: 0.5,
            mu_k: f64::NAN,
        },
    });
    let violations = scenario.validate();
    for code in [
        "env-gravity-nonfinite",
        "env-temperature-range",
        "env-pressure-range",
        "frame-orientation-invalid",
        "frame-axis-not-unit",
        "frame-center-nonfinite",
        "frame-rate-nonfinite",
        "bc-value-nonfinite",
        "bc-compat-forbidden",
        "signal-value-nonfinite",
        "contact-coulomb-range",
    ] {
        assert!(
            violations.iter().any(|violation| violation.code == code),
            "missing fail-closed validation code {code}; got {violations:#?}"
        );
    }

    let mut overflowing_flux = Scenario::new("overflowing-flux", 1, Environment::earth_lab());
    for region in ["a", "b"] {
        overflowing_flux.base_bcs.push(BoundaryCondition {
            region: region.to_string(),
            physics: Physics::IncompressibleFlow,
            kind: BcKind::MassFlowInlet,
            value: Some(BcValue::Uniform(QtyAny::new(f64::MAX, MASS_FLOW))),
            compatibility: Some(Compat::Incompressible),
            frame: 0,
        });
    }
    assert!(
        overflowing_flux
            .validate()
            .iter()
            .any(|violation| violation.code == "flux-aggregation-nonfinite"),
        "finite mass-flow values whose sum overflows must not bypass compatibility admission"
    );

    let profile_flow = BoundaryCondition {
        region: "profile-inlet".to_string(),
        physics: Physics::IncompressibleFlow,
        kind: BcKind::MassFlowInlet,
        value: Some(BcValue::Profile(ChebProfile {
            cheb: fs_cheb::Cheb1::from_coeffs(0.0, 1.0, vec![2.0]),
            dims: MASS_FLOW,
        })),
        compatibility: Some(Compat::Incompressible),
        frame: 0,
    };
    let mut profile_violations = Vec::new();
    profile_flow.check(&mut profile_violations);
    assert!(
        profile_violations
            .iter()
            .any(|violation| violation.code == "bc-mass-flow-profile"),
        "a profile is not a certified total kg/s contribution: {profile_violations:#?}"
    );
    assert!(
        profile_flow.mass_flow_at(0.0).is_err(),
        "the direct compatibility API must not silently reinterpret a profile as zero flow"
    );
    let missing_flow = BoundaryCondition {
        region: "missing-total".to_string(),
        physics: Physics::IncompressibleFlow,
        kind: BcKind::MassFlowInlet,
        value: None,
        compatibility: Some(Compat::Incompressible),
        frame: 0,
    };
    assert!(
        missing_flow.mass_flow_at(0.0).is_err(),
        "a direct total-flow query must not conflate a missing value with an irrelevant BC"
    );
    let wrong_physics_flow = BoundaryCondition {
        physics: Physics::Thermal,
        value: Some(BcValue::Uniform(QtyAny::new(1.0, MASS_FLOW))),
        ..missing_flow
    };
    assert!(
        wrong_physics_flow.mass_flow_at(0.0).is_err(),
        "a MassFlowInlet attached to unsupported physics must not disappear from a direct query"
    );

    let unevaluable_flow = BoundaryCondition {
        region: "overflowing-signal".to_string(),
        physics: Physics::IncompressibleFlow,
        kind: BcKind::MassFlowInlet,
        value: Some(BcValue::Signal(TimeSignal::Chebfun(ChebProfile {
            cheb: fs_cheb::Cheb1::from_coeffs(-1.0, 1.0, vec![f64::MAX, 0.0, -f64::MAX]),
            dims: MASS_FLOW,
        }))),
        compatibility: Some(Compat::Incompressible),
        frame: 0,
    };
    assert!(
        unevaluable_flow.mass_flow_at(0.0).is_err(),
        "finite signal coefficients can still overflow during evaluation"
    );
    let mut unevaluable_flux = Scenario::new("unevaluable-flux", 1, Environment::earth_lab());
    unevaluable_flux.base_bcs.push(unevaluable_flow.clone());
    let unevaluable_violations = unevaluable_flux.validate();
    assert!(
        unevaluable_violations
            .iter()
            .any(|violation| violation.code == "flux-evaluation"),
        "signal evaluation failure must block compatibility admission: {unevaluable_violations:#?}"
    );
    unevaluable_flux.base_bcs.push(BoundaryCondition {
        region: "pressure-relief".to_string(),
        physics: Physics::IncompressibleFlow,
        kind: BcKind::PressureOutlet,
        value: Some(BcValue::Uniform(QtyAny::new(101_325.0, PRESSURE))),
        compatibility: None,
        frame: 0,
    });
    let outlet_violations = unevaluable_flux.validate();
    assert!(
        outlet_violations
            .iter()
            .any(|violation| violation.code == "flux-evaluation"),
        "a pressure outlet may absorb finite imbalance but must not hide an unevaluable inlet: {outlet_violations:#?}"
    );
    verdict(
        "sc-008",
        "direct signal/frame/flux APIs and whole-scenario validation reject non-finite/domain-invalid public values",
    );
}

#[test]
fn sc_008a_realization_budgets_and_carreau_domains_fail_closed() {
    let spectral = fixture_ensembles()[0].clone();
    let requested_samples = 512usize;
    let requested_work =
        requested_samples * (requested_samples / 2) + requested_samples + requested_samples / 2;
    let error = spectral
        .realize_with_budget(
            0,
            RealizationBudget {
                max_samples: requested_samples - 1,
                max_work: usize::MAX,
            },
        )
        .expect_err("sample cap minus one must refuse before allocation");
    assert!(error.to_string().contains("samples exceeds budget"));
    let error = spectral
        .realize_with_budget(
            0,
            RealizationBudget {
                max_samples: requested_samples,
                max_work: requested_work - 1,
            },
        )
        .expect_err("work cap minus one must refuse before allocation");
    assert!(error.to_string().contains("work"));
    let admitted = spectral
        .realize_with_budget(
            0,
            RealizationBudget {
                max_samples: requested_samples,
                max_work: requested_work,
            },
        )
        .expect("exact sample/work budgets admit the realization");
    assert_eq!(admitted.times.len(), requested_samples);
    assert!(admitted.values.iter().all(|value| value.is_finite()));

    let mut nonfinite_duration = spectral.clone();
    nonfinite_duration.duration.value = f64::NAN;
    assert!(nonfinite_duration.realize(0).is_err());
    let mut one_sample_spectrum = spectral.clone();
    one_sample_spectrum.duration.value = one_sample_spectrum.dt.value;
    let one_sample_error = one_sample_spectrum
        .realize(0)
        .expect_err("a one-sample spectral grid has no random harmonic and must refuse");
    assert!(one_sample_error.to_string().contains("spectral"));
    let mut one_sample_violations = Vec::new();
    one_sample_spectrum.check(&mut one_sample_violations);
    assert!(
        one_sample_violations
            .iter()
            .any(|violation| violation.code == "ensemble-spectral-grid"),
        "whole-scenario admission must catch the same degenerate grid"
    );
    let mut unrepresentable_ratio = spectral.clone();
    unrepresentable_ratio.duration.value = f64::MAX;
    unrepresentable_ratio.dt.value = f64::MIN_POSITIVE;
    assert!(
        unrepresentable_ratio.realize(0).is_err(),
        "infinite duration/dt ratio must refuse without a capacity attempt"
    );
    let mut unrepresentable_violations = Vec::new();
    unrepresentable_ratio.check(&mut unrepresentable_violations);
    assert!(
        unrepresentable_violations
            .iter()
            .any(|violation| violation.code == "ensemble-spectral-grid"),
        "structural admission must reject the same unrepresentable spectral grid"
    );
    let mut invalid_model = spectral.clone();
    let SpectrumModel::KanaiTajimi { omega_g, .. } = &mut invalid_model.model else {
        unreachable!();
    };
    omega_g.value = 0.0;
    assert!(
        invalid_model.realize(0).is_err(),
        "direct realize must not rely on Scenario::validate"
    );
    assert!(
        invalid_model.model.try_psd(1.0).is_err(),
        "the direct PSD API must independently refuse invalid public model values"
    );
    assert!(
        spectral.model.try_psd(f64::NAN).is_err(),
        "the direct PSD API must refuse non-finite frequencies"
    );
    assert!(
        spectral.model.try_psd(-1.0).is_err(),
        "a one-sided PSD must refuse negative angular frequencies"
    );

    let valid_carreau = fixture_ensembles()[2].clone();
    assert!(
        valid_carreau.model.try_psd(1.0).is_err(),
        "a parameter-band model must not masquerade as a zero spectral density"
    );
    for member in 0..valid_carreau.members {
        let realization = valid_carreau.realize(member).expect("valid Carreau member");
        assert!(realization.values.iter().all(|value| value.is_finite()));
        assert!(
            realization.values[0] >= realization.values[1],
            "every independently sampled member must preserve eta_zero >= eta_inf"
        );
    }
    let mut nonfinite_band_grid = valid_carreau.clone();
    nonfinite_band_grid.duration.value = f64::NAN;
    let mut grid_violations = Vec::new();
    nonfinite_band_grid.check(&mut grid_violations);
    assert!(
        grid_violations
            .iter()
            .any(|violation| violation.code == "ensemble-time-range"),
        "ignored band-grid placeholders still travel in canonical IR and must be finite"
    );
    assert!(nonfinite_band_grid.realize(0).is_err());
    let mut subnormal_duration = valid_carreau.clone();
    subnormal_duration.duration.value = f64::from_bits(1);
    let mut subnormal_dt = valid_carreau.clone();
    subnormal_dt.dt.value = f64::from_bits(1);
    let mut negative_duration = valid_carreau.clone();
    negative_duration.duration.value = -1.0;
    let mut negative_dt = valid_carreau.clone();
    negative_dt.dt.value = -1.0;
    // Both values are normal and preserve duration >= dt. This is the exact
    // Carreau bypass when admission checked `is_normal()` without positivity.
    let mut paired_negative = valid_carreau.clone();
    paired_negative.dt.value = -1.0;
    paired_negative.duration.value = -2.0;
    for (label, ensemble) in [
        ("subnormal duration", subnormal_duration),
        ("subnormal dt", subnormal_dt),
        ("negative normal duration", negative_duration),
        ("negative normal dt", negative_dt),
        ("paired negative Carreau time placeholders", paired_negative),
    ] {
        assert!(
            ensemble
                .realize_with_budget(0, RealizationBudget::default())
                .is_err(),
            "direct realization must refuse {label}"
        );
        let scenario = Scenario {
            ensembles: vec![ensemble],
            ..Scenario::new(&format!("bad-carreau-{label}"), 1, Environment::earth_lab())
        };
        assert!(
            scenario
                .validate()
                .iter()
                .any(|violation| violation.code == "ensemble-time-range"),
            "Scenario::validate must refuse {label}"
        );
    }
    let mut empty_members = valid_carreau.clone();
    empty_members.members = 0;
    assert!(
        empty_members
            .realize_with_budget(0, RealizationBudget::default())
            .is_err(),
        "direct realization must refuse a zero-member ensemble"
    );
    let empty_member_scenario = Scenario {
        ensembles: vec![empty_members],
        ..Scenario::new("zero-carreau-members", 1, Environment::earth_lab())
    };
    assert!(
        empty_member_scenario
            .validate()
            .iter()
            .any(|violation| violation.code == "ensemble-empty"),
        "Scenario::validate must refuse a zero-member ensemble"
    );
    assert!(
        parse_ir(&write_ir(&Scenario {
            ensembles: vec![nonfinite_band_grid],
            ..Scenario::new("bad-band-grid", 1, Environment::earth_lab())
        }))
        .is_err(),
        "the retained malformed fixture demonstrates why admission must reject non-finite band-grid fields"
    );

    let mut nonpositive = valid_carreau.clone();
    let SpectrumModel::CarreauBand { eta_zero, .. } = &mut nonpositive.model else {
        unreachable!();
    };
    eta_zero[0].value = 0.0;
    let mut invalid_n = valid_carreau.clone();
    let SpectrumModel::CarreauBand { n, .. } = &mut invalid_n.model else {
        unreachable!();
    };
    *n = [0.0, 1.2];
    let mut crossing_viscosities = valid_carreau.clone();
    let SpectrumModel::CarreauBand {
        eta_zero, eta_inf, ..
    } = &mut crossing_viscosities.model
    else {
        unreachable!();
    };
    eta_zero[0].value = 0.1;
    eta_zero[1].value = 0.2;
    eta_inf[0].value = 0.15;
    eta_inf[1].value = 0.25;

    for (ensemble, expected_code) in [
        (nonpositive, "ensemble-carreau-positive-finite"),
        (invalid_n, "ensemble-carreau-power-index"),
        (crossing_viscosities, "ensemble-carreau-viscosity-order"),
    ] {
        let mut violations = Vec::new();
        ensemble.check(&mut violations);
        assert!(
            violations
                .iter()
                .any(|violation| violation.code == expected_code),
            "missing {expected_code}: {violations:#?}"
        );
        assert!(
            ensemble.realize(0).is_err(),
            "direct realization must reject {expected_code}"
        );
    }
    verdict(
        "sc-008a",
        "sample/work exact boundaries, ratio overflow, direct model validation, and physical Carreau domains fail closed",
    );
}

#[test]
fn sc_009_identity_and_unordered_contact_integrity_fail_closed() {
    let fixed = || FrameMotion::Fixed {
        orientation: Quat::identity(),
        translation: Vec3::new(0.0, 0.0, 0.0),
    };
    let mut scenario = Scenario::new("", 17, Environment::earth_lab());
    scenario.frames.add(Frame {
        id: FrameId(1),
        name: String::new(),
        parent: FrameId(0),
        motion: fixed(),
    });
    scenario.frames.add(Frame {
        id: FrameId(2),
        name: "fixture-frame".to_string(),
        parent: FrameId(0),
        motion: fixed(),
    });
    scenario.frames.add(Frame {
        id: FrameId(3),
        name: "fixture-frame".to_string(),
        parent: FrameId(0),
        motion: fixed(),
    });
    scenario.base_bcs.push(BoundaryCondition {
        region: String::new(),
        physics: Physics::IncompressibleFlow,
        kind: BcKind::WallNoSlip,
        value: None,
        compatibility: None,
        frame: 0,
    });
    scenario.cases.extend([
        LoadCase {
            name: String::new(),
            bcs: Vec::new(),
        },
        LoadCase {
            name: "load".to_string(),
            bcs: Vec::new(),
        },
        LoadCase {
            name: "load".to_string(),
            bcs: Vec::new(),
        },
    ]);
    scenario.combinations.extend([
        Combination {
            name: String::new(),
            terms: vec![
                ("load".to_string(), 1.0),
                ("load".to_string(), 2.0),
                (String::new(), 1.0),
            ],
        },
        Combination {
            name: "combo".to_string(),
            terms: Vec::new(),
        },
        Combination {
            name: "combo".to_string(),
            terms: Vec::new(),
        },
    ]);
    let mut ensembles = fixture_ensembles();
    ensembles[0].name.clear();
    ensembles[1].name = "ensemble".to_string();
    ensembles[2].name = "ensemble".to_string();
    scenario.ensembles = ensembles;
    scenario.contacts.extend([
        ContactLaw {
            region_a: "a".to_string(),
            region_b: "b".to_string(),
            model: ContactModel::Frictionless,
        },
        ContactLaw {
            region_a: "b".to_string(),
            region_b: "a".to_string(),
            model: ContactModel::Tied,
        },
        ContactLaw {
            region_a: "a".to_string(),
            region_b: "b".to_string(),
            model: ContactModel::Frictionless,
        },
        ContactLaw {
            region_a: String::new(),
            region_b: "c".to_string(),
            model: ContactModel::Frictionless,
        },
        ContactLaw {
            region_a: "self".to_string(),
            region_b: "self".to_string(),
            model: ContactModel::Tied,
        },
        ContactLaw {
            region_a: "duplicate-a".to_string(),
            region_b: "duplicate-b".to_string(),
            model: ContactModel::Frictionless,
        },
        ContactLaw {
            region_a: "duplicate-b".to_string(),
            region_b: "duplicate-a".to_string(),
            model: ContactModel::Frictionless,
        },
    ]);

    let violations = scenario.validate();
    for code in [
        "scenario-name-empty",
        "frame-name-empty",
        "frame-name-duplicate",
        "bc-region-empty",
        "case-name-empty",
        "case-name-duplicate",
        "combo-name-empty",
        "combo-name-duplicate",
        "combo-case-empty",
        "combo-term-duplicate",
        "ensemble-name-empty",
        "ensemble-name-duplicate",
        "contact-region-empty",
        "contact-self-pair",
        "contact-pair-conflict",
        "contact-pair-duplicate",
    ] {
        assert!(
            violations.iter().any(|violation| violation.code == code),
            "missing {code}: {violations:#?}"
        );
    }
    let repeated_term = violations
        .iter()
        .find(|violation| violation.code == "combo-term-duplicate")
        .expect("repeated term diagnosis");
    assert!(repeated_term.what.contains("terms 0 and 1"));
    let conflicting_pair = violations
        .iter()
        .find(|violation| violation.code == "contact-pair-conflict")
        .expect("unordered conflict diagnosis");
    assert!(conflicting_pair.what.contains("row 0") && conflicting_pair.what.contains("row 1"));

    for models in [
        [
            ContactModel::Frictionless,
            ContactModel::Tied,
            ContactModel::Frictionless,
        ],
        [
            ContactModel::Tied,
            ContactModel::Frictionless,
            ContactModel::Frictionless,
        ],
        [
            ContactModel::Frictionless,
            ContactModel::Frictionless,
            ContactModel::Tied,
        ],
    ] {
        let mut permuted = Scenario::new("contact-permutation", 23, Environment::earth_lab());
        for (row, model) in models.into_iter().enumerate() {
            let (region_a, region_b) = if row % 2 == 0 { ("a", "b") } else { ("b", "a") };
            permuted.contacts.push(ContactLaw {
                region_a: region_a.to_string(),
                region_b: region_b.to_string(),
                model,
            });
        }
        let pair_codes = permuted
            .validate()
            .into_iter()
            .filter(|violation| violation.code.starts_with("contact-pair-"))
            .map(|violation| violation.code)
            .collect::<Vec<_>>();
        assert_eq!(
            pair_codes,
            ["contact-pair-conflict", "contact-pair-conflict"],
            "a mixed-model unordered pair is conflicting under every declaration permutation"
        );
    }
    verdict(
        "sc-009",
        "nonempty unique exact identities, duplicate combination terms, and permutation-stable unordered contact-pair semantics fail closed with declaration provenance",
    );
}

#[test]
fn sc_010_semantic_validation_plan_hits_every_exact_budget_boundary() {
    let scenario = rich_scenario();
    let plan = scenario
        .validation_plan(ValidationBudget::default())
        .expect("rich fixture fits the default semantic budget");
    assert_eq!(
        plan,
        scenario
            .validation_plan(ValidationBudget::default())
            .expect("work-plan replay"),
        "semantic work planning must replay exactly"
    );

    macro_rules! exact_and_one_short {
        ($field:ident, $requested:expr, $resource:literal) => {{
            let requested = $requested;
            assert!(requested > 0, "fixture must exercise {}", $resource);
            let mut exact = ValidationBudget::default();
            exact.$field = requested;
            scenario
                .validation_plan(exact)
                .unwrap_or_else(|error| panic!("exact {} boundary refused: {error}", $resource));

            let mut short = exact;
            short.$field = requested - 1;
            assert!(matches!(
                scenario.validation_plan(short),
                Err(ValidationError::LimitExceeded {
                    resource: $resource,
                    requested: observed,
                    limit,
                }) if observed == requested && limit == requested - 1
            ));
        }};
    }

    exact_and_one_short!(max_frames, plan.frames, "frames");
    exact_and_one_short!(max_base_bcs, plan.base_bcs, "base boundary conditions");
    exact_and_one_short!(max_cases, plan.cases, "load cases");
    exact_and_one_short!(max_case_bcs, plan.case_bcs, "case boundary conditions");
    exact_and_one_short!(max_combinations, plan.combinations, "combinations");
    exact_and_one_short!(
        max_combination_terms,
        plan.combination_terms,
        "combination terms"
    );
    exact_and_one_short!(max_ensembles, plan.ensembles, "ensembles");
    exact_and_one_short!(max_contacts, plan.contacts, "contacts");
    exact_and_one_short!(max_signal_scalars, plan.signal_scalars, "signal scalars");
    exact_and_one_short!(
        max_flux_checkpoints,
        plan.flux_checkpoints,
        "flux checkpoints"
    );
    exact_and_one_short!(max_identity_bytes, plan.identity_bytes, "identity bytes");
    exact_and_one_short!(
        max_identity_component_bytes,
        plan.identity_component_bytes,
        "identity component bytes"
    );
    exact_and_one_short!(max_findings, plan.finding_capacity, "validation findings");

    let mut exact_work = ValidationBudget::default();
    exact_work.max_work = plan.planned_work;
    with_validation_cx(false, |cx| {
        assert_eq!(
            scenario
                .validate_with_budget(exact_work, cx)
                .expect("exact work budget admits"),
            Vec::new()
        );
    });
    let mut short_work = exact_work;
    short_work.max_work = plan.planned_work - 1;
    assert!(matches!(
        scenario.validation_plan(short_work),
        Err(ValidationError::WorkExceeded {
            requested,
            limit,
        }) if requested == plan.planned_work && limit == plan.planned_work - 1
    ));
    with_validation_cx(true, |cx| {
        assert!(matches!(
            scenario.validate_with_budget(ValidationBudget::default(), cx),
            Err(ValidationError::Cancelled {
                phase: "initial",
                completed: 0,
                planned: 0,
            })
        ));
    });
    verdict(
        "sc-010",
        "every semantic collection/signal/checkpoint/identity/finding/work budget admits at the exact plan and refuses one unit short; pre-requested cancellation publishes no findings",
    );
}

fn fixed_validation_frame(id: u32, parent: u32) -> Frame {
    Frame {
        id: FrameId(id),
        name: format!("frame-{id}"),
        parent: FrameId(parent),
        motion: FrameMotion::Fixed {
            orientation: Quat::identity(),
            translation: Vec3::new(0.0, 0.0, 0.0),
        },
    }
}

fn oracle_parent_chain_is_cyclic(start: u32, parents: &[u32]) -> bool {
    let mut seen = vec![false; parents.len()];
    let mut current = start;
    while current != 0 {
        let Ok(index) = usize::try_from(current - 1) else {
            return false;
        };
        let Some(parent) = parents.get(index) else {
            return false;
        };
        if seen[index] {
            return true;
        }
        seen[index] = true;
        current = *parent;
    }
    false
}

#[test]
fn sc_011_frame_graph_matches_small_exhaustive_oracle() {
    const FRAME_COUNT: u32 = 4;
    let radix = usize::try_from(FRAME_COUNT + 2).expect("small radix");
    let configurations = radix.pow(FRAME_COUNT);

    for encoded in 0..configurations {
        let mut digits = encoded;
        let mut parents = Vec::new();
        for _ in 0..FRAME_COUNT {
            parents.push(u32::try_from(digits % radix).expect("small parent id"));
            digits /= radix;
        }
        let mut tree = FrameTree::new();
        for id in 1..=FRAME_COUNT {
            let index = usize::try_from(id - 1).expect("small frame index");
            tree.add(fixed_validation_frame(id, parents[index]));
        }

        let mut scenario = Scenario::new("frame-oracle", 0, Environment::earth_lab());
        scenario.frames = tree;
        let actual = with_validation_cx(false, |cx| {
            scenario
                .validate_with_budget(ValidationBudget::default(), cx)
                .expect("the small frame oracle is admitted")
        });
        let actual_codes = actual
            .iter()
            .map(|violation| violation.code)
            .collect::<Vec<_>>();
        let mut expected_codes = Vec::new();
        for id in 1..=FRAME_COUNT {
            let index = usize::try_from(id - 1).expect("small frame index");
            if parents[index] > FRAME_COUNT {
                expected_codes.push("frame-parent-missing");
            }
            if oracle_parent_chain_is_cyclic(id, &parents) {
                expected_codes.push("frame-chain-cyclic");
            }
        }
        assert_eq!(actual_codes, expected_codes, "parents={parents:?}");
    }

    verdict(
        "sc-011",
        "all 6^4 parent graphs, including world roots, dangling edges, self cycles, and multi-node cycles, match an independent exhaustive oracle",
    );
}

fn large_frame_scenario(frame_count: u32, mut parent_of: impl FnMut(u32) -> u32) -> Scenario {
    let mut scenario = Scenario::new("large-frame-graph", 31, Environment::earth_lab());
    scenario.frames.frames.reserve_exact(
        usize::try_from(frame_count).expect("the retained frame count fits this target"),
    );
    for id in 1..=frame_count {
        scenario
            .frames
            .add(fixed_validation_frame(id, parent_of(id)));
    }
    scenario
}

#[test]
fn sc_012_hundred_thousand_frame_adversaries_are_bounded() {
    const FRAME_COUNT: u32 = 100_000;
    let mut planned_work = Vec::new();
    let mut deep_millis = 0u128;

    for count in [25_000u32, 50_000, FRAME_COUNT] {
        let deep = large_frame_scenario(count, |id| if id == 1 { 0 } else { id - 1 });
        let plan = deep
            .validation_plan(ValidationBudget::default())
            .expect("deep chain semantic plan");
        planned_work.push(plan.planned_work);
        if count == FRAME_COUNT {
            let started = Instant::now();
            let findings = with_validation_cx(false, |cx| {
                deep.validate_with_budget(ValidationBudget::default(), cx)
                    .expect("100k deep chain admission")
            });
            deep_millis = started.elapsed().as_millis();
            assert!(findings.is_empty(), "deep chain findings: {findings:#?}");
        }
    }
    assert!(planned_work[1] < planned_work[0] * 3);
    assert!(planned_work[2] < planned_work[1] * 3);

    let wide = large_frame_scenario(FRAME_COUNT, |_| 0);
    let started = Instant::now();
    let findings = with_validation_cx(false, |cx| {
        wide.validate_with_budget(ValidationBudget::default(), cx)
            .expect("100k wide graph admission")
    });
    let wide_millis = started.elapsed().as_millis();
    assert!(findings.is_empty(), "wide graph findings: {findings:#?}");

    let cyclic = large_frame_scenario(FRAME_COUNT, |id| if id == 1 { FRAME_COUNT } else { id - 1 });
    let started = Instant::now();
    let findings = with_validation_cx(false, |cx| {
        cyclic
            .validate_with_budget(ValidationBudget::default(), cx)
            .expect("100k cyclic graph admission")
    });
    let cyclic_millis = started.elapsed().as_millis();
    assert_eq!(
        findings.len(),
        usize::try_from(FRAME_COUNT).expect("retained frame count")
    );
    assert!(
        findings
            .iter()
            .all(|finding| finding.code == "frame-chain-cyclic")
    );

    verdict(
        "sc-012",
        &format!(
            "25k/50k/100k logical work={planned_work:?}; 100k deep={deep_millis}ms wide={wide_millis}ms cyclic={cyclic_millis}ms; each doubling stays below 3x planned work"
        ),
    );
}

#[test]
fn sc_013_measured_tolerance_source_minor_bump_decodes_prior_with_receipt() {
    use fs_scenario::assembly::{
        AssemblyAttachmentRule, AssemblyDescription, AssemblyInput, DEFAULT_ASSEMBLY_BUDGET,
        ReferenceState,
    };
    use fs_scenario::entity::{
        EntityCatalog, EntityDeclaration, Tolerance, ToleranceKind, ToleranceSource,
    };
    let legacy = parse_ir(LEGACY_MINIMAL_IR).unwrap();
    let canonical = write_ir(legacy.scenario());
    let pinned =
        ContentHash::from_hex("f74494d0152c0587c611cdab5dcc2f96baca05bfe50fa13a18f4a64ada15bffc")
            .unwrap();
    assert_eq!(hash_bytes(canonical.as_bytes()), pinned);
    for authority in [
        ToleranceSource::Measured {
            ledger_row: "test-fixture:measured".into(),
            method: "test-fixture:calipers".into(),
        },
        ToleranceSource::Reconstructed {
            ledger_row: "test-fixture:scan".into(),
            route: "test-fixture:reconstruction".into(),
        },
    ] {
        for source in [LEGACY_MINIMAL_IR, canonical.as_str()] {
            let mut catalog = EntityCatalog::new();
            let root = catalog
                .declare(EntityDeclaration::assembly("test-fixture:authority"))
                .unwrap();
            let part = catalog
                .declare(EntityDeclaration::part(root, "test-fixture:part"))
                .unwrap();
            catalog
                .declare_tolerance(Tolerance::new(
                    part,
                    ToleranceKind::Flatness,
                    QtyAny::new(1e-4, Dims([1, 0, 0, 0, 0, 0])),
                    vec![],
                    authority.clone(),
                ))
                .unwrap();
            let input = AssemblyInput {
                root,
                catalog,
                parts: vec![],
                interfaces: vec![],
                configurations: vec![],
                observers: vec![],
                reference_state: Some(ReferenceState::Unloaded),
            };
            let (description, receipt) =
                AssemblyDescription::attach_to_ir(source, input, DEFAULT_ASSEMBLY_BUDGET).unwrap();
            let bytes = description.to_bytes(DEFAULT_ASSEMBLY_BUDGET).unwrap();
            assert_eq!(description.scenario_ir_hash(), pinned);
            assert!(
                receipt
                    .rules()
                    .contains(&AssemblyAttachmentRule::PreserveScenarioV2)
            );
            assert!(
                receipt
                    .rules()
                    .contains(&AssemblyAttachmentRule::AttachAssemblyV2)
            );
            assert!(receipt.verifies(source.as_bytes(), canonical.as_bytes(), &bytes));
            assert!(!receipt.verifies(
                format!("{source} ").as_bytes(),
                canonical.as_bytes(),
                &bytes
            ));
            if source == LEGACY_MINIMAL_IR {
                assert!(
                    receipt
                        .dimension_crosswalk()
                        .unwrap()
                        .verifies(source.as_bytes(), canonical.as_bytes())
                );
            } else {
                assert!(receipt.dimension_crosswalk().is_none());
            }
            let decoded =
                AssemblyDescription::from_bytes(&bytes, legacy.scenario(), DEFAULT_ASSEMBLY_BUDGET)
                    .unwrap();
            assert_eq!(decoded.input().catalog.tolerances()[0].source(), &authority);
            assert_eq!(decoded.to_bytes(DEFAULT_ASSEMBLY_BUDGET).unwrap(), bytes);
            assert_eq!(write_ir(legacy.scenario()), canonical);
        }
    }
    verdict(
        "sc-013",
        "additive measured/reconstructed authority sidecar preserves scenario v1/v2 and retains actual source/attachment receipts; no old tolerance IR grammar is claimed",
    );
}

#[test]
fn sc_014_rigid_body_contact_physics_and_environment_minor_bump() {
    use fs_scenario::bc::{BcKind, BcValue, BoundaryCondition, Physics};
    use fs_scenario::ir::{SCENARIO_IR_VERSION, parse_ir, write_ir};
    use fs_scenario::{Environment, Scenario};

    // Prior v1/v2 canonical bytes stay bit-identical when optional environment fields are None.
    let legacy = parse_ir(LEGACY_MINIMAL_IR).unwrap();
    let canonical = write_ir(legacy.scenario());
    let pinned =
        ContentHash::from_hex("f74494d0152c0587c611cdab5dcc2f96baca05bfe50fa13a18f4a64ada15bffc")
            .unwrap();
    assert_eq!(hash_bytes(canonical.as_bytes()), pinned);
    assert_eq!(SCENARIO_IR_VERSION, 2);

    // Minor bump adds Physics::{RigidBody, Contact} and optional Environment fields.
    let env = Environment::earth_lab()
        .with_relative_humidity(QtyAny::dimensionless(0.45))
        .with_fluid_medium("dry-air");
    let mut s = Scenario::new("rigid-contact-minor-bump", 42, env);
    s.base_bcs.push(BoundaryCondition {
        region: "pivot".into(),
        physics: Physics::RigidBody,
        kind: BcKind::Neumann,
        value: Some(BcValue::Uniform(QtyAny::new(12.5, Dims([1, 1, -2, 0, 0, 0])))),
        compatibility: None,
        frame: 0,
    });
    s.base_bcs.push(BoundaryCondition {
        region: "pad".into(),
        physics: Physics::Contact,
        kind: BcKind::Traction,
        value: Some(BcValue::Uniform(QtyAny::new(1.0e5, Dims([-1, 1, -2, 0, 0, 0])))),
        compatibility: None,
        frame: 0,
    });
    s.base_bcs.push(BoundaryCondition {
        region: "stop".into(),
        physics: Physics::Contact,
        kind: BcKind::WallNoSlip,
        value: None,
        compatibility: None,
        frame: 0,
    });
    assert!(s.validate().is_empty(), "violations: {:?}", s.validate());

    let ir = write_ir(&s);
    assert!(ir.contains("rigid-body"));
    assert!(ir.contains("contact"));
    assert!(ir.contains("(relative-humidity "));
    assert!(ir.contains("(fluid-medium \"dry-air\")"));
    let parsed = parse_ir(&ir).expect("parse extended v2 IR");
    assert_eq!(parsed.scenario(), &s);
    assert_eq!(write_ir(parsed.scenario()), ir);

    // Out-of-range humidity refuses validation.
    let bad_env = Environment::earth_lab().with_relative_humidity(QtyAny::dimensionless(1.5));
    let bad = Scenario::new("bad-rh", 1, bad_env);
    assert!(bad.validate().iter().any(|v| v.code == "env-humidity-range"));
}
