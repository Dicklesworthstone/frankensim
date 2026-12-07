//! Prescribed spatial loads use the existing rigid-body owners. Conservation
//! of total momentum supplies an oracle independent of their internal damping.

use super::*;
use fs_mbd::RigidBodyState;
use fs_mbd::component::relaxation::RelaxationState;
use fs_system::lowering::Observed;
use fs_system::lowering::owners::register_owner_defaults;

const TORQUE: Dims = Dims([2, 1, -2, 0, 0, 0]);
const MASS_KG: f64 = 8.0; // The fixture's 0.1 m cube at 8000 kg/m^3.
const INERTIA_KG_M2: f64 = MASS_KG * (0.1 * 0.1 + 0.1 * 0.1) / 12.0;

fn fixture(memory: bool) -> (DraftAssemblyInput, CardStore) {
    let mut cards = CardStore::new();
    let material = cards.insert_material(steel_card());
    let mut claims = ClaimSet::new();
    for (axis, dims) in [
        ("x", DAMPING),
        ("y", DAMPING),
        ("z", DAMPING),
        ("rx", TORSIONAL_DAMPING),
        ("ry", TORSIONAL_DAMPING),
        ("rz", TORSIONAL_DAMPING),
    ] {
        let value = if axis == "x" { 0.4 } else { 0.0 };
        claims
            .insert_claim(scalar_claim(
                &format!("damping_{axis}"),
                value,
                dims,
                "analytic spatial-load fixture",
            ))
            .unwrap();
    }
    let mut state = Vec::new();
    if memory {
        for (name, value, dims) in [
            ("stiffness_0_x", 1.69, STIFFNESS),
            ("relaxation_time_0", 0.2, TIME),
        ] {
            claims
                .insert_claim(scalar_claim(
                    name,
                    value,
                    dims,
                    "analytic spatial-load fixture",
                ))
                .unwrap();
        }
        state.push((
            ParameterKey::new("displacement_0_x", LENGTH),
            QtyAny::new(0.0, LENGTH),
        ));
    }
    let family = if memory {
        "relaxation-bushing"
    } else {
        "viscous-bushing"
    };
    let card = cards
        .insert_interface(family, interface_card(claims, "fixture"))
        .unwrap();
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("spatial_loads"))
        .unwrap();
    let mut parts = Vec::new();
    let mut faces = Vec::new();
    for name in ["a", "b"] {
        let entity = catalog
            .declare(EntityDeclaration::part(root, name))
            .unwrap();
        faces.push(
            catalog
                .declare(EntityDeclaration::surface(entity, "mount"))
                .unwrap(),
        );
        let mut part = box_part(
            name,
            entity,
            DraftPartKind::RigidBody,
            material,
            &[PhysicsDomain::Mechanics],
        );
        part.fidelity.error_budget.max_work_units = Some(1_000_000_000);
        part.initial = Some(DraftInitialState {
            position: [QtyAny::new(0.0, LENGTH); 3],
            orientation: [1.0, 0.0, 0.0, 0.0],
            linear_velocity: [QtyAny::new(0.0, Dims([1, 0, -1, 0, 0, 0])); 3],
            angular_velocity: [QtyAny::new(0.0, FREQUENCY); 3],
            temperature: None,
            fission_power: None,
        });
        parts.push(part);
    }
    let entity = catalog
        .declare(EntityDeclaration::interface(
            root,
            "mount",
            InterfacePair::ordered(faces[0], faces[1]),
        ))
        .unwrap();
    let mut input = empty_draft("spatial_loads", root, catalog, parts, Vec::new());
    input.time_plan = fixed_time_plan(1.0, 1.0);
    input.environment.base.gravity = [QtyAny::new(0.0, Dims([1, 0, -2, 0, 0, 0])); 3];
    input.interfaces.push(DraftInterfaceDecl {
        name: "mount".into(),
        entity,
        feature_a: faces[0],
        feature_b: faces[1],
        kind: DraftInterfaceKind::MechanicalContact {
            law_card: card,
            third_body: None,
            state,
        },
    });
    (input, cards)
}

fn registry() -> LoweringRegistry {
    let mut registry = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut registry);
    registry
}

fn lower(input: DraftAssemblyInput, cards: &CardStore) -> fs_system::LoweredSystem {
    let draft = DraftAssembly::admit(input, &base_scenario("spatial_loads")).unwrap();
    registry().lower(&draft, cards).unwrap()
}

fn motion(lowered: &fs_system::LoweredSystem, body: EntityId) -> ([f64; 3], [f64; 3]) {
    let Some(Observed::Body {
        velocity_m_s,
        angular_velocity_rad_s,
    }) = lowered.observers[&body](&lowered.system)
    else {
        panic!("spatial body has no motion observer")
    };
    (velocity_m_s, angular_velocity_rad_s)
}

#[test]
fn force_programs_deliver_the_analytic_impulse_and_resolve_all_knots() {
    let gate = CancelGate::new_clock_free();
    for memory in [false, true] {
        let (mut input, cards) = fixture(memory);
        let bodies = [input.parts[0].entity, input.parts[1].entity];
        let table = TimeHistory::PiecewiseLinear {
            knots: [(0.0, 0.0), (0.25, 2.0), (0.75, 1.0), (1.0, 0.0)]
                .map(|(t, f)| (QtyAny::new(t, TIME), QtyAny::new(f, FORCE)))
                .to_vec(),
        };
        let step = TimeHistory::Step {
            t_switch: QtyAny::new(0.5, TIME),
            before: QtyAny::new(0.0, FORCE),
            after: QtyAny::new(1.0, FORCE),
        };
        let sine = TimeHistory::Harmonic {
            amplitude: QtyAny::new(0.5, FORCE),
            frequency: QtyAny::new(0.5, FREQUENCY),
            phase: QtyAny::dimensionless(0.0),
            offset: QtyAny::new(0.0, FORCE),
        };
        for (n, (body, port, history)) in [
            (0, "force_x", table),
            (1, "force_x", TimeHistory::Constant(QtyAny::new(0.5, FORCE))),
            (
                0,
                "force_x",
                TimeHistory::Constant(QtyAny::new(0.25, FORCE)),
            ),
            (0, "force_y", step.clone()),
            (1, "force_y", step),
            (0, "force_z", sine.clone()),
            (1, "force_z", sine),
        ]
        .into_iter()
        .enumerate()
        {
            input.sources.push(port_src(
                &format!("external{n}"),
                bodies[body],
                port,
                history,
            ));
        }
        // An internal actuator has zero total impulse. Interleaving it also
        // exercises source-to-receipt order across the two kinds of source.
        if memory {
            input.sources.insert(
                2,
                port_src(
                    "internal",
                    input.interfaces[0].entity,
                    "drive_x",
                    TimeHistory::Constant(QtyAny::new(0.125, FORCE)),
                ),
            );
        }
        let names: Vec<_> = input.sources.iter().map(|s| s.name.clone()).collect();
        let mut lowered = lower(input, &cards);
        assert_eq!(
            lowered
                .receipt
                .sources
                .iter()
                .map(|s| s.source_name.clone())
                .collect::<Vec<_>>(),
            names
        );
        lowered.receipt.verify_completeness().unwrap();
        with_cx(&gate, |cx| {
            for end in [0.25_f64, 0.5, 0.75, 1.0] {
                let report = lowered
                    .system
                    .step(1.0 - lowered.system.time_s(), cx)
                    .unwrap();
                assert_eq!(
                    report.time_s, end,
                    "table and step knots must both be reached"
                );
                let u = end - 0.25;
                let ramp_impulse = if end <= 0.25 {
                    4.0 * end * end
                } else if end <= 0.75 {
                    0.25 + 2.0 * u - u * u
                } else {
                    let u = end - 0.75;
                    1.0 + u - 2.0 * u * u
                };
                let expected = [
                    ramp_impulse + 0.75 * end,
                    2.0 * (end - 0.5).max(0.0),
                    (1.0 - (std::f64::consts::PI * end).cos()) / std::f64::consts::PI,
                ];
                let [a, b] = bodies.map(|body| motion(&lowered, body).0);
                for axis in 0..3 {
                    let momentum = MASS_KG * (a[axis] + b[axis]);
                    assert!(
                        (momentum - expected[axis]).abs() < 2.0e-11,
                        "memory={memory}, t={end}, axis={axis}: {momentum} vs {}",
                        expected[axis]
                    );
                }
                assert!(lowered.system.ledger().energy_residual_j().abs() < 2.0e-11);
            }
        });
        assert!(lowered.system.ledger().total_dissipated_j() > 0.0);
    }
}

#[test]
fn torque_uses_body_axes_force_uses_world_axes_and_recovered_work_is_booked() {
    let gate = CancelGate::new_clock_free();
    for memory in [false, true] {
        let (mut input, cards) = fixture(memory);
        let bodies = [input.parts[0].entity, input.parts[1].entity];
        for part in &mut input.parts {
            let s = std::f64::consts::FRAC_1_SQRT_2;
            part.initial.as_mut().unwrap().orientation = [s, 0.0, 0.0, s];
        }
        input.sources = vec![
            port_src(
                "motor",
                bodies[1],
                "torque_x",
                TimeHistory::Step {
                    t_switch: QtyAny::new(0.25, TIME),
                    before: QtyAny::new(0.006, TORQUE),
                    after: QtyAny::new(-0.002, TORQUE),
                },
            ),
            port_src(
                "push",
                bodies[1],
                "force_x",
                TimeHistory::Constant(QtyAny::new(0.01, FORCE)),
            ),
        ];
        let mut lowered = lower(input, &cards);
        let mut peak_work = 0.0;
        with_cx(&gate, |cx| {
            for end in [0.25, 0.5] {
                let report = lowered
                    .system
                    .step(0.5 - lowered.system.time_s(), cx)
                    .unwrap();
                assert_eq!(report.time_s, end);
                let impulse = 0.006 * end - 0.008 * (end - 0.25).max(0.0);
                let (v, w) = motion(&lowered, bodies[1]);
                let expected_v = [0.01 * end / MASS_KG, 0.0, 0.0];
                let expected_w = [0.0, impulse / INERTIA_KG_M2, 0.0];
                for axis in 0..3 {
                    assert!((v[axis] - expected_v[axis]).abs() < 1.0e-12);
                    assert!((w[axis] - expected_w[axis]).abs() < 1.0e-12);
                }
                let (v0, w0) = motion(&lowered, bodies[0]);
                assert!(v0.into_iter().chain(w0).all(|value| value.abs() < 1.0e-12));
                let kinetic = impulse * impulse / (2.0 * INERTIA_KG_M2)
                    + (0.01 * end).powi(2) / (2.0 * MASS_KG);
                let work = lowered.system.ledger().boundary_energy_in_j();
                assert!((work - kinetic).abs() < 1.0e-12);
                assert!(lowered.system.ledger().energy_residual_j().abs() < 1.0e-12);
                if end == 0.25 {
                    peak_work = work;
                } else {
                    assert!(work < peak_work);
                }
            }
        });
    }
}

#[test]
fn zero_external_loads_preserve_the_unforced_native_motion() {
    let gate = CancelGate::new_clock_free();
    for memory in [false, true] {
        let (mut input, cards) = fixture(memory);
        for (part, speed) in input.parts.iter_mut().zip([1.0, -1.0]) {
            part.initial.as_mut().unwrap().linear_velocity[0].value = speed;
        }
        let mut unforced = lower(input.clone(), &cards);
        for part in &input.parts {
            for (port, dims) in [("force_x", FORCE), ("torque_z", TORQUE)] {
                input.sources.push(port_src(
                    &format!("{}.{}", part.name, port),
                    part.entity,
                    port,
                    TimeHistory::Constant(QtyAny::new(0.0, dims)),
                ));
            }
        }
        let mut zero = lower(input, &cards);
        let label = if memory {
            "relaxation-network"
        } else {
            "viscous-network"
        };
        with_cx(&gate, |cx| {
            for _ in 0..4 {
                unforced.system.step(0.025, cx).unwrap();
                zero.system.step(0.025, cx).unwrap();
                if memory {
                    assert_eq!(
                        unforced
                            .system
                            .state::<RelaxationState>(unforced.node_map[label]),
                        zero.system.state::<RelaxationState>(zero.node_map[label])
                    );
                } else {
                    assert_eq!(
                        unforced
                            .system
                            .state::<Vec<RigidBodyState>>(unforced.node_map[label]),
                        zero.system
                            .state::<Vec<RigidBodyState>>(zero.node_map[label])
                    );
                }
                assert_eq!(
                    unforced.system.ledger().stored_change_j().to_bits(),
                    zero.system.ledger().stored_change_j().to_bits()
                );
            }
        });
    }
}

#[test]
fn external_load_dimensions_refuse_by_source_and_port_name() {
    for (port, dims, required) in [
        ("force_y", TORQUE, "world-frame force [N]"),
        ("torque_z", FORCE, "body-frame torque [N m]"),
    ] {
        let (mut input, cards) = fixture(false);
        input.sources.push(port_src(
            "wrong_units",
            input.parts[0].entity,
            port,
            TimeHistory::Constant(QtyAny::new(1.0, dims)),
        ));
        let draft = DraftAssembly::admit(input, &base_scenario("spatial_loads")).unwrap();
        let why = registry().lower(&draft, &cards).err().unwrap().to_string();
        assert!(
            why.contains("wrong_units") && why.contains(port) && why.contains(required),
            "{why}"
        );
    }
}

#[test]
fn live_body_loads_keep_native_motion_and_deliver_updated_impulse() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    let gate = CancelGate::new_clock_free();
    for memory in [false, true] {
        let (mut input, cards) = fixture(memory);
        let bodies = [input.parts[0].entity, input.parts[1].entity];
        input.sources = vec![
            port_src(
                "push",
                bodies[1],
                "force_x",
                TimeHistory::Constant(QtyAny::new(2.0, FORCE)),
            ),
            port_src(
                "bias",
                bodies[1],
                "force_x",
                TimeHistory::Constant(QtyAny::new(0.5, FORCE)),
            ),
            port_src(
                "spin",
                bodies[1],
                "torque_z",
                TimeHistory::Constant(QtyAny::new(0.001, TORQUE)),
            ),
        ];
        let draft = DraftAssembly::admit(input, &base_scenario("spatial_loads")).unwrap();
        let mut static_run = registry().lower(&draft, &cards).unwrap();
        let mut live_registry = registry();
        let force = Arc::new(AtomicU64::new(2.0_f64.to_bits()));
        let torque = Arc::new(AtomicU64::new(0.001_f64.to_bits()));
        for (name, cell) in [("push", Arc::clone(&force)), ("spin", Arc::clone(&torque))] {
            live_registry
                .bind_constant_source(
                    name,
                    Arc::new(move || f64::from_bits(cell.load(Ordering::Relaxed))),
                )
                .unwrap();
        }
        let mut live = live_registry.lower(&draft, &cards).unwrap();
        assert_eq!(
            live.receipt.canonical_json(),
            static_run.receipt.canonical_json()
        );
        with_cx(&gate, |cx| {
            live.system.step(0.125, cx).unwrap();
            static_run.system.step(0.125, cx).unwrap();
        });
        for body in bodies {
            assert_eq!(motion(&live, body), motion(&static_run, body));
        }
        assert_eq!(
            live.system.ledger().boundary_energy_in_j().to_bits(),
            static_run.system.ledger().boundary_energy_in_j().to_bits()
        );

        force.store((-1.0_f64).to_bits(), Ordering::Relaxed);
        torque.store((-0.002_f64).to_bits(), Ordering::Relaxed);
        with_cx(&gate, |cx| live.system.step(0.125, cx).unwrap());
        let [a, b] = bodies.map(|body| motion(&live, body));
        // Native damping is internal; the two authored body loads alone set
        // total impulse. The unchanged bias adds beside the live force.
        assert!((MASS_KG * (a.0[0] + b.0[0]) - 0.25).abs() < 1.0e-11);
        assert!((INERTIA_KG_M2 * (a.1[2] + b.1[2]) + 0.000125).abs() < 1.0e-12);
        assert!(live.system.ledger().energy_residual_j().abs() < 1.0e-11);

        // A non-finite external value must not publish any native state or
        // advance the ledger. The caller can correct it and retry.
        let before = bodies.map(|body| motion(&live, body));
        let time = live.system.time_s();
        let work = live.system.ledger().boundary_energy_in_j();
        force.store(f64::NAN.to_bits(), Ordering::Relaxed);
        with_cx(&gate, |cx| assert!(live.system.step(0.125, cx).is_err()));
        assert_eq!(before, bodies.map(|body| motion(&live, body)));
        assert_eq!(time, live.system.time_s());
        assert_eq!(work, live.system.ledger().boundary_energy_in_j());
        force.store(0.0_f64.to_bits(), Ordering::Relaxed);
        with_cx(&gate, |cx| live.system.step(0.125, cx).unwrap());
    }
}

#[test]
fn live_constant_bindings_refuse_missing_nonconstant_and_unsupported_sources() {
    use std::sync::Arc;

    for case in ["missing", "nonconstant", "unsupported"] {
        let (mut input, cards) = fixture(true);
        let (target, port, history) = if case == "unsupported" {
            (
                input.interfaces[0].entity,
                "drive_x",
                TimeHistory::Constant(QtyAny::new(1.0, FORCE)),
            )
        } else {
            let history = if case == "nonconstant" {
                TimeHistory::Step {
                    t_switch: QtyAny::new(0.5, TIME),
                    before: QtyAny::new(1.0, FORCE),
                    after: QtyAny::new(2.0, FORCE),
                }
            } else {
                TimeHistory::Constant(QtyAny::new(1.0, FORCE))
            };
            (input.parts[0].entity, "force_x", history)
        };
        input
            .sources
            .push(port_src("command", target, port, history));
        let draft = DraftAssembly::admit(input, &base_scenario("spatial_loads")).unwrap();
        let mut registry = registry();
        let name = if case == "missing" {
            "absent"
        } else {
            "command"
        };
        registry
            .bind_constant_source(name, Arc::new(|| 1.0))
            .unwrap();
        let why = registry.lower(&draft, &cards).err().unwrap().to_string();
        assert!(why.contains(name), "{why}");
        let expected = if case == "unsupported" {
            "does not support"
        } else {
            "declared Constant"
        };
        assert!(why.contains(expected), "{why}");
    }
    let mut registry = registry();
    assert!(registry.bind_constant_source("", Arc::new(|| 0.0)).is_err());
    registry
        .bind_constant_source("once", Arc::new(|| 0.0))
        .unwrap();
    assert!(
        registry
            .bind_constant_source("once", Arc::new(|| 1.0))
            .is_err()
    );
}

#[test]
fn internal_actuator_programs_resolve_events_and_book_signed_impulse_and_work() {
    let gate = CancelGate::new_clock_free();
    for case in 0..3 {
        let (mut input, cards) = fixture(true);
        let bodies = [input.parts[0].entity, input.parts[1].entity];
        // Material y is world -x. The passive branch is on material x,
        // orthogonal to the imposed motion, so the impulse and kinetic work
        // are independent closed-form oracles for the internal actuator.
        for part in &mut input.parts {
            let s = std::f64::consts::FRAC_1_SQRT_2;
            part.initial.as_mut().unwrap().orientation = [s, 0.0, 0.0, s];
        }
        let (port, history, ends) = match case {
            0 => (
                "drive_y",
                TimeHistory::PiecewiseLinear {
                    knots: [(0.0, 0.0), (0.25, 2.0), (0.75, -2.0), (1.0, 0.0)]
                        .map(|(t, f)| (QtyAny::new(t, TIME), QtyAny::new(f, FORCE)))
                        .to_vec(),
                },
                vec![0.25, 0.75, 1.0],
            ),
            1 => (
                "couple_z",
                TimeHistory::Step {
                    t_switch: QtyAny::new(0.5, TIME),
                    before: QtyAny::new(0.002, TORQUE),
                    after: QtyAny::new(-0.002, TORQUE),
                },
                vec![0.5, 1.0],
            ),
            _ => (
                "drive_y",
                TimeHistory::Harmonic {
                    amplitude: QtyAny::new(1.5, FORCE),
                    frequency: QtyAny::new(0.5, FREQUENCY),
                    phase: QtyAny::dimensionless(0.0),
                    offset: QtyAny::new(-0.25, FORCE),
                },
                vec![0.25, 0.5, 0.75, 1.0],
            ),
        };
        input.sources.push(port_src(
            "actuator",
            input.interfaces[0].entity,
            port,
            history,
        ));
        let mut run = lower(input, &cards);
        let mut peak_work = 0.0_f64;
        with_cx(&gate, |cx| {
            for end in ends {
                let request = if case == 2 {
                    0.25
                } else {
                    1.0 - run.system.time_s()
                };
                let report = run.system.step(request, cx).unwrap();
                assert_eq!(report.time_s, end, "case={case}: scheduled boundary");
                let impulse = match case {
                    0 => {
                        if end == 1.0 {
                            0.0
                        } else {
                            0.25
                        }
                    }
                    1 => 0.002 * end - 0.004 * (end - 0.5).max(0.0),
                    _ => {
                        let pi = std::f64::consts::PI;
                        1.5 * (1.0 - (pi * end).cos()) / pi - 0.25 * end
                    }
                };
                let (want_v, want_w, inertia) = if case == 1 {
                    ([0.0; 3], [0.0, 0.0, impulse / INERTIA_KG_M2], INERTIA_KG_M2)
                } else {
                    ([-impulse / MASS_KG, 0.0, 0.0], [0.0; 3], MASS_KG)
                };
                let [a, b] = bodies.map(|body| motion(&run, body));
                for axis in 0..3 {
                    assert!(
                        (b.0[axis] - want_v[axis]).abs() < 2.0e-11,
                        "case={case}, t={end}"
                    );
                    assert!(
                        (a.0[axis] + want_v[axis]).abs() < 2.0e-11,
                        "case={case}, t={end}"
                    );
                    assert!(
                        (b.1[axis] - want_w[axis]).abs() < 2.0e-11,
                        "case={case}, t={end}"
                    );
                    assert!(
                        (a.1[axis] + want_w[axis]).abs() < 2.0e-11,
                        "case={case}, t={end}"
                    );
                }
                let work = run.system.ledger().boundary_energy_in_j();
                let kinetic = impulse * impulse / inertia;
                assert!(
                    (work - kinetic).abs() < 2.0e-11,
                    "case={case}, t={end}: {work} vs {kinetic}"
                );
                assert!(run.system.ledger().energy_residual_j().abs() < 2.0e-11);
                peak_work = peak_work.max(work);
            }
        });
        assert!(run.system.ledger().total_dissipated_j().abs() < 2.0e-11);
        if case != 2 {
            assert!(peak_work > 1.0e-6);
            assert!(run.system.ledger().boundary_energy_in_j().abs() < 2.0e-11);
        }
    }
}

#[test]
fn internal_actuator_programs_refuse_duplicate_axes_wrong_units_and_nonrelaxing_owners() {
    for case in ["duplicate", "units", "owner"] {
        let (mut input, cards) = fixture(case != "owner");
        let dims = if case == "units" { TORQUE } else { FORCE };
        let history = TimeHistory::Step {
            t_switch: QtyAny::new(0.5, TIME),
            before: QtyAny::new(0.0, dims),
            after: QtyAny::new(1.0, dims),
        };
        let target = input.interfaces[0].entity;
        input
            .sources
            .push(port_src("actuator", target, "drive_y", history.clone()));
        if case == "duplicate" {
            input
                .sources
                .push(port_src("second", target, "drive_y", history));
        }
        let draft = DraftAssembly::admit(input, &base_scenario("spatial_loads")).unwrap();
        let why = registry().lower(&draft, &cards).err().unwrap().to_string();
        let (source, detail) = match case {
            "duplicate" => ("second", "one source"),
            "units" => ("actuator", "force [N]"),
            _ => ("actuator", "relaxation-bushing"),
        };
        assert!(
            why.contains(source) && why.contains(detail),
            "{case}: {why}"
        );
    }
}
