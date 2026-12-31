//! Integration tests for bead `frankensim-rc-1109-root-3gc12.11.2`:
//! owner-extensible lowering registry, Slice-A graph equivalence, unseen-device
//! lowering with zero Rust changes, named refusals, receipt completeness, and
//! `AcousticAssembly` family registry entries.

#[path = "lowering_registry/acoustic_initial_state.rs"]
mod acoustic_initial_state;
#[path = "lowering_registry/heated_block.rs"]
mod heated_block;
#[path = "lowering_registry/slab.rs"]
mod slab;
#[path = "lowering_registry/thermal_contact.rs"]
mod thermal_contact;
#[cfg(feature = "slices")]
#[path = "lowering_registry/mbd_sources.rs"]
mod mbd_sources;

use std::collections::{BTreeMap, BTreeSet};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::{ContentHash, hash_bytes};
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    ClaimSet, InterfaceSystemCard, InterpolationPolicy, MaterialCard, MaterialStateId,
    PropertyClaim, PropertyKey, PropertyValue, Provenance, SurfaceSpec, SystemContext,
    UncertaintyModel,
};
use fs_ports::PortKind;
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::draft::{
    ControllerDecl, ControllerLaw, DraftAssembly, DraftAssemblyInput, DraftEnvironment,
    DraftGeometrySource, DraftInitialState, DraftInterfaceDecl, DraftInterfaceKind, DraftPartDecl,
    DraftPartKind, FidelityErrorBudget, FidelityPolicy, FidelityRung, GearGenerator, GearMeshDecl,
    JointDecl, JointKind, JointLimits, PhysicsDomain, PrimitiveShape, SourceDecl, SourceTarget,
    StepPolicy, ThirdBodyDecl, TimeHistory, TimePlan, TimeScheme,
};
use fs_scenario::assembly::{MaterialRef, ParameterKey, ReferenceState, UnknownProperty};
use fs_scenario::{
    EntityCatalog, EntityDeclaration, EntityId, Environment, FrameId, InterfacePair, Scenario,
};
use fs_system::elements::{
    Admittance, ControllerState, Damper, Force, HeatCapacity, Mass, Motion, Slider, SliderEnd,
    Slip, SourceAccount, Spring, Storage, Waveform,
};
use fs_system::{
    AcousticAssemblySpec, AcousticMemberSpec, AnalysisKind, BlockSolveMode, BlockSolverPolicy,
    CardStore, FidelityRungKind, FidelitySelectionPolicy, GroupLoweringContext, GroupSelection,
    InterfaceKindTag, InterfaceLoweringKey, LoweredAcousticMemberOutput, LoweredGroupOutput,
    LoweredInterfaceOutput, LoweredPartOutput, LoweringError, LoweringGraph, LoweringRegistry,
    MatDbQueryEnv, MonolithicConfig, ParameterProvenance, ParameterSource, PartLoweringKey,
    ProvenanceRecorder, RouteTemperature, SystemBuilder, geometry_generator_label,
    geometry_volume_m3, heat_sink, resolve_geometry_fingerprint,
};

const LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);
const TIME: Dims = Dims([0, 0, 1, 0, 0, 0]);
const FREQUENCY: Dims = Dims([0, 0, -1, 0, 0, 0]);
const FORCE: Dims = Dims([1, 1, -2, 0, 0, 0]);
const POWER: Dims = Dims([2, 1, -3, 0, 0, 0]);
const TEMPERATURE: Dims = Dims([0, 0, 0, 1, 0, 0]);
const DENSITY: Dims = Dims([-3, 1, 0, 0, 0, 0]);
const SPECIFIC_HEAT: Dims = Dims([2, 0, -2, -1, 0, 0]);
const MODULUS: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const THERMAL_COND: Dims = Dims([1, 1, -3, -1, 0, 0]);
const CONDUCTANCE: Dims = Dims([2, 1, -3, -1, 0, 0]);
const STIFFNESS: Dims = Dims([0, 1, -2, 0, 0, 0]);
const TORSIONAL_STIFFNESS: Dims = Dims([2, 1, -2, 0, 0, 0]);
const DAMPING: Dims = Dims([0, 1, -1, 0, 0, 0]);
const TORSIONAL_DAMPING: Dims = Dims([2, 1, -1, 0, 0, 0]);
const AREA: Dims = Dims([2, 0, 0, 0, 0, 0]);
const INDUCTANCE: Dims = Dims([2, 1, -2, 0, -2, 0]);
const CAPACITANCE: Dims = Dims([-2, -1, 4, 0, 2, 0]);
const ELEC_CONDUCTANCE: Dims = Dims([-2, -1, 3, 0, 2, 0]);

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let key = StreamKey {
            seed: 112,
            kernel_id: 1,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        f(&cx)
    })
}

fn prov(source: &str) -> Provenance {
    Provenance {
        source: source.to_owned(),
        license: "CC-BY-4.0".to_owned(),
        artifact: Some(hash_bytes(source.as_bytes())),
    }
}

fn scalar_claim(name: &str, value: f64, dims: Dims, source: &str) -> PropertyClaim {
    PropertyClaim {
        key: PropertyKey::new(name, dims),
        value: PropertyValue::Scalar { value, dims },
        validity: ValidityDomain::unconstrained().with("T", 200.0, 600.0),
        uncertainty: UncertaintyModel::HalfWidth {
            half_width: (value.abs() * 0.01).max(1.0e-6),
            confidence: 0.95,
        },
        interpolation: InterpolationPolicy::ConstantWithinValidity,
        observations: Vec::new(),
        provenance: prov(source),
    }
}

fn steel_card() -> MaterialCard {
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(scalar_claim("density", 8000.0, DENSITY, "ASM-304-density"))
        .unwrap();
    claims
        .insert_claim(scalar_claim(
            "specific_heat_capacity",
            500.0,
            SPECIFIC_HEAT,
            "ASM-304-cp",
        ))
        .unwrap();
    claims
        .insert_claim(scalar_claim("young_modulus", 193.0e9, MODULUS, "ASM-304-E"))
        .unwrap();
    MaterialCard::assemble(
        MaterialStateId {
            chemistry: "AISI-304".to_owned(),
            phase: "austenitic".to_owned(),
            process: "annealed".to_owned(),
            revision: 0,
        },
        claims,
        Vec::new(),
    )
    .unwrap()
}

fn aluminum_card() -> MaterialCard {
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(scalar_claim("density", 2700.0, DENSITY, "ASM-6061-density"))
        .unwrap();
    claims
        .insert_claim(scalar_claim(
            "specific_heat_capacity",
            896.0,
            SPECIFIC_HEAT,
            "ASM-6061-cp",
        ))
        .unwrap();
    MaterialCard::assemble(
        MaterialStateId {
            chemistry: "AA6061".to_owned(),
            phase: "wrought".to_owned(),
            process: "T6".to_owned(),
            revision: 0,
        },
        claims,
        Vec::new(),
    )
    .unwrap()
}

fn tim_paste_card() -> MaterialCard {
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(scalar_claim(
            "thermal_conductivity",
            4.0,
            THERMAL_COND,
            "TIM-silicone-k",
        ))
        .unwrap();
    MaterialCard::assemble(
        MaterialStateId {
            chemistry: "silicone-alumina".to_owned(),
            phase: "paste".to_owned(),
            process: "dispensed".to_owned(),
            revision: 0,
        },
        claims,
        Vec::new(),
    )
    .unwrap()
}

fn interface_card(claims: ClaimSet, medium: &str) -> InterfaceSystemCard {
    let surface_a = SurfaceSpec {
        material: MaterialStateId {
            chemistry: "AISI-304".to_owned(),
            phase: "austenitic".to_owned(),
            process: "annealed".to_owned(),
            revision: 0,
        },
        texture_frame: "ground-Ra0.4".to_owned(),
    };
    let surface_b = SurfaceSpec {
        material: MaterialStateId {
            chemistry: "AA6061".to_owned(),
            phase: "wrought".to_owned(),
            process: "T6".to_owned(),
            revision: 0,
        },
        texture_frame: "milled-Ra0.8".to_owned(),
    };
    InterfaceSystemCard::assemble(
        surface_a,
        surface_b,
        SystemContext {
            medium: medium.to_owned(),
            third_body: None,
            environment: "air".to_owned(),
            history: "run-in".to_owned(),
        },
        claims,
        Vec::new(),
    )
    .unwrap()
}

fn mat_ref(card: ContentHash) -> MaterialRef {
    MaterialRef {
        card,
        query_point: vec![(
            ParameterKey::new("T", TEMPERATURE),
            QtyAny::new(293.15, TEMPERATURE),
        )],
        frame: FrameId(0),
        layer: None,
        unknown: Vec::new(),
    }
}

fn policy_rungs(rungs: Vec<FidelityRung>) -> FidelityPolicy {
    FidelityPolicy {
        rungs,
        error_budget: FidelityErrorBudget {
            relative_tol: 1.0e-5,
            absolute_tol: QtyAny::dimensionless(1.0e-12),
            max_work_units: Some(1_000_000),
        },
    }
}

fn fixed_time_plan(horizon_s: f64, dt_s: f64) -> TimePlan {
    TimePlan {
        horizon: QtyAny::new(horizon_s, TIME),
        step_policy: StepPolicy::Fixed {
            dt: QtyAny::new(dt_s, TIME),
        },
        default_sample_rate: QtyAny::new(1.0 / dt_s, FREQUENCY),
        scheme: TimeScheme::Explicit,
    }
}

fn base_scenario(name: &str) -> Scenario {
    Scenario::new(name, 112, Environment::earth_lab())
}

#[test]
#[allow(clippy::too_many_lines)]
fn step_sources_keep_exact_jumps_and_integrated_force_and_heat() {
    let mut cards = CardStore::new();
    let steel_hash = cards.insert_material(steel_card());
    let adjacent = f64::from_bits(0.5_f64.to_bits() + 1);
    let gate = CancelGate::new_clock_free();

    // G0/G1: each interval uses the authored constant force and heating power.
    // A jump at zero is already active; distinct adjacent jumps stay distinct.
    for (force_switch, heat_switch, expected_times) in [
        (0.0, 0.0, vec![1.0]),
        (0.375, 0.625, vec![0.375, 0.625, 1.0]),
        (0.5, adjacent, vec![0.5, adjacent, 1.0]),
        (adjacent, 0.5, vec![0.5, adjacent, 1.0]),
    ] {
        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly("step_sources"))
            .unwrap();
        let body = catalog
            .declare(EntityDeclaration::part(root, "body"))
            .unwrap();
        let input = DraftAssemblyInput {
            name: "step_sources".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: fixed_time_plan(1.0, 1.0),
            parts: vec![DraftPartDecl {
                name: "body".to_owned(),
                entity: body,
                kind: DraftPartKind::RigidBody,
                geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                    lx: QtyAny::new(0.1, LENGTH),
                    ly: QtyAny::new(0.05, LENGTH),
                    lz: QtyAny::new(0.05, LENGTH),
                }),
                materials: vec![mat_ref(steel_hash)],
                physics: BTreeSet::from([PhysicsDomain::Mechanics, PhysicsDomain::Thermal]),
                fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                uncertainty: Vec::new(),
                initial: None,
                nuclear_data: None,
                gravcomp: None,
            }],
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            interfaces: Vec::new(),
            sources: vec![
                SourceDecl {
                    name: "force".to_owned(),
                    target: SourceTarget::Port {
                        entity: body,
                        port: "mechanics".to_owned(),
                    },
                    history: TimeHistory::Step {
                        t_switch: QtyAny::new(force_switch, TIME),
                        before: QtyAny::new(2.0, FORCE),
                        after: QtyAny::new(6.0, FORCE),
                    },
                },
                SourceDecl {
                    name: "heater".to_owned(),
                    target: SourceTarget::Port {
                        entity: body,
                        port: "thermal".to_owned(),
                    },
                    history: TimeHistory::Step {
                        t_switch: QtyAny::new(heat_switch, TIME),
                        before: QtyAny::new(100.0, POWER),
                        after: QtyAny::new(300.0, POWER),
                    },
                },
            ],
            controllers: Vec::new(),
            probes: Vec::new(),
        };
        let scenario = base_scenario("step_sources");
        let draft = DraftAssembly::admit(input, &scenario).unwrap();
        let initial_temperature = draft.input().environment.base.ambient_temperature.value;
        let mut lowered = LoweringRegistry::with_kernel_defaults()
            .lower(&draft, &cards)
            .unwrap();
        let mass = lowered.node_map["body.mechanics"];
        let capacity = lowered.node_map["body.thermal"];
        let force = lowered.node_map["source.force"];
        let heater = lowered.node_map["source.heater"];

        with_cx(&gate, |cx| {
            for end in expected_times {
                let report = lowered
                    .system
                    .step(1.0 - lowered.system.time_s(), cx)
                    .unwrap();
                assert_eq!(report.time_s, end, "no ramp or extra event before a jump");
                let since_force = (end - force_switch).max(0.0);
                let since_heat = (end - heat_switch).max(0.0);
                let velocity = (2.0 * end + 4.0 * since_force) / 2.0;
                let position = (end * end + 2.0 * since_force * since_force) / 2.0;
                let heat = 100.0 * end + 200.0 * since_heat;
                let motion = lowered.system.state::<Motion>(mass).unwrap();
                assert!((motion.velocity_m_s - velocity).abs() < 2.0e-14);
                assert!((motion.position_m - position).abs() < 2.0e-14);
                let temperature = *lowered.system.state::<f64>(capacity).unwrap();
                assert!((temperature - initial_temperature - heat / 1000.0).abs() < 2.0e-13);
                let force_account = lowered.system.state::<SourceAccount>(force).unwrap();
                let heat_account = lowered.system.state::<SourceAccount>(heater).unwrap();
                assert_eq!(force_account.time_s(), end);
                assert_eq!(heat_account.time_s(), end);
                assert!((force_account.energy_in_j + velocity * velocity).abs() < 1.0e-12);
                assert!((heat_account.energy_in_j + heat).abs() < 1.0e-12);
                assert!(lowered.system.ledger().energy_residual_j().abs() < 1.0e-11);
            }
        });
        assert_eq!(lowered.system.time_s(), 1.0);
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn slice_a_draft_lowers_to_exact_hand_built_graph_match() {
    let mut cards = CardStore::new();
    let steel_hash = cards.insert_material(steel_card());

    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("slice_a_rig"))
        .unwrap();
    let slider = catalog
        .declare(EntityDeclaration::part(root, "slider"))
        .unwrap();

    // Box 0.1 x 0.05 x 0.05 m => V = 2.5e-4 m^3.
    // With rho = 8000 kg/m^3 => m = 2.0 kg; cp = 500 J/(kg K) => C = 1000 J/K.
    let draft_input = DraftAssemblyInput {
        name: "slice_a_rigid_damper_heat".to_owned(),
        root,
        catalog,
        reference_state: Some(ReferenceState::Unloaded),
        environment: DraftEnvironment::earth_lab_air(),
        time_plan: fixed_time_plan(0.1, 1.0e-3),
        parts: vec![DraftPartDecl {
            name: "slider".to_owned(),
            entity: slider,
            kind: DraftPartKind::RigidBody,
            geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                lx: QtyAny::new(0.1, LENGTH),
                ly: QtyAny::new(0.05, LENGTH),
                lz: QtyAny::new(0.05, LENGTH),
            }),
            materials: vec![mat_ref(steel_hash)],
            physics: BTreeSet::from([PhysicsDomain::Mechanics, PhysicsDomain::Thermal]),
            fidelity: policy_rungs(vec![FidelityRung::Lumped]),
            uncertainty: Vec::new(),
            initial: None,
            nuclear_data: None,
            gravcomp: None,
        }],
        joints: vec![JointDecl {
            name: "suspension".to_owned(),
            parent: root,
            child: slider,
            frame: FrameId(0),
            kind: JointKind::Prismatic,
            axis: [1.0, 0.0, 0.0],
            pitch: None,
            limits: None,
            damping: Some(QtyAny::new(12.0, DAMPING)),
            stiffness: Some(QtyAny::new(400.0, STIFFNESS)),
            spring: None,
            rest: None,
            armature: None,
            frictionloss: None,
        }],
        gear_meshes: Vec::new(),
        interfaces: Vec::new(),
        sources: vec![SourceDecl {
            name: "drive_force".to_owned(),
            target: SourceTarget::Port {
                entity: slider,
                port: "mechanics".to_owned(),
            },
            history: TimeHistory::Harmonic {
                amplitude: QtyAny::new(15.0, FORCE),
                frequency: QtyAny::new(3.0, FREQUENCY),
                phase: QtyAny::dimensionless(0.25),
                offset: QtyAny::new(5.0, FORCE),
            },
        }],
        controllers: Vec::new(),
        probes: Vec::new(),
    };

    let scenario = base_scenario("slice_a_rig");
    let draft = DraftAssembly::admit(draft_input, &scenario).expect("slice A draft admits");

    let registry = LoweringRegistry::with_kernel_defaults();
    let mut lowered = registry
        .lower(&draft, &cards)
        .expect("slice A draft lowers cleanly");

    // Verify planner ran and receipt is complete and deterministic.
    assert!(lowered.plan.block_count >= 1);
    assert_eq!(lowered.receipt.components.len(), 1);
    assert_eq!(lowered.receipt.joints.len(), 1);
    assert_eq!(lowered.receipt.sources.len(), 1);
    assert_eq!(lowered.receipt.total_property_receipts(), 2); // density + cp
    lowered
        .receipt
        .verify_completeness()
        .expect("receipt complete");
    let lowered_again = registry.lower(&draft, &cards).unwrap();
    assert_eq!(
        lowered.receipt.receipt_hash,
        lowered_again.receipt.receipt_hash
    );

    // Hand-build the exact equivalent kernel graph for step-for-step comparison.
    let mut hb = SystemBuilder::new();
    let t0 = draft.input().environment.base.ambient_temperature.value;
    let m_node = hb
        .add_with_tangent(
            "slider.mechanics",
            Mass::new(2.0).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: 0.0,
            },
        )
        .unwrap();
    let c_node = hb
        .add_with_tangent("slider.thermal", HeatCapacity::new(1000.0).unwrap(), t0)
        .unwrap();
    let s_node = hb
        .add_with_tangent(
            "joint.suspension.spring",
            Spring::new(400.0, 0.0).unwrap(),
            0.0,
        )
        .unwrap();
    let d_node = hb
        .add_with_tangent("joint.suspension.damper", Damper::new(12.0).unwrap(), ())
        .unwrap();
    let f_node = hb
        .add_with_tangent(
            "source.drive_force",
            Force::new(Waveform::sine(15.0, 3.0, 0.25, 5.0).unwrap()),
            SourceAccount::default(),
        )
        .unwrap();

    let m_p = hb.port(m_node, "p").unwrap();
    let c_heat = hb.port(c_node, "heat").unwrap();
    let (sa, sb) = (hb.port(s_node, "a").unwrap(), hb.port(s_node, "b").unwrap());
    let (da, db, dh) = (
        hb.port(d_node, "a").unwrap(),
        hb.port(d_node, "b").unwrap(),
        hb.port(d_node, "heat").unwrap(),
    );
    let f_p = hb.port(f_node, "p").unwrap();
    hb.common_flow(m_p, &[sa, da, f_p]).unwrap();
    hb.common_effort(c_heat, &[dh]).unwrap();
    hb.boundary(sb, Box::new(|_, _, out| out[0] = 0.0)).unwrap();
    hb.boundary(db, Box::new(|_, _, out| out[0] = 0.0)).unwrap();
    let mut hand_built = hb.seal().expect("hand-built system seals");
    assert!(hand_built.guess(dh, &[t0]));

    let gate = CancelGate::new_clock_free();
    let low_m = lowered.node_map["slider.mechanics"];
    let low_c = lowered.node_map["slider.thermal"];
    with_cx(&gate, |cx| {
        for step_idx in 0..100 {
            let _ = lowered.system.step(1.0e-3, cx).expect("lowered step");
            let _ = hand_built.step(1.0e-3, cx).expect("hand-built step");
            let m_low: &Motion = lowered.system.state(low_m).unwrap();
            let m_hb: &Motion = hand_built.state(m_node).unwrap();
            assert!(
                (m_low.position_m - m_hb.position_m).abs() <= 1.0e-14,
                "step {step_idx} position mismatch"
            );
            assert!(
                (m_low.velocity_m_s - m_hb.velocity_m_s).abs() <= 1.0e-14,
                "step {step_idx} velocity mismatch"
            );
            let t_low: &f64 = lowered.system.state(low_c).unwrap();
            let t_hb: &f64 = hand_built.state(c_node).unwrap();
            assert!(
                (t_low - t_hb).abs() <= 1.0e-13,
                "step {step_idx} temperature mismatch"
            );
        }
        assert!(
            (lowered.system.ledger().total_dissipated_j()
                - hand_built.ledger().total_dissipated_j())
            .abs()
                <= 1.0e-13
        );
        assert!(
            (lowered.system.ledger().entropy_generated_j_per_k()
                - hand_built.ledger().entropy_generated_j_per_k())
            .abs()
                <= 1.0e-15
        );
        assert!(lowered.system.ledger().energy_residual_j().abs() <= 1.0e-11);
    });
    let t_final: &f64 = lowered.system.state(low_c).unwrap();
    assert!(
        *t_final > t0,
        "dissipated mechanical energy heated the slider"
    );

    // Every history must retain its units when it becomes a force or boundary.
    let kelvin = QtyAny::new(300.0, TEMPERATURE);
    for (port, history) in [
        ("mechanics", TimeHistory::Constant(kelvin)),
        (
            "mechanics",
            TimeHistory::Harmonic {
                amplitude: kelvin,
                frequency: QtyAny::new(3.0, FREQUENCY),
                phase: QtyAny::dimensionless(0.0),
                offset: kelvin,
            },
        ),
        (
            "mechanics",
            TimeHistory::PiecewiseLinear {
                knots: vec![
                    (QtyAny::new(0.0, TIME), kelvin),
                    (QtyAny::new(0.1, TIME), kelvin),
                ],
            },
        ),
        (
            "mechanics",
            TimeHistory::Step {
                t_switch: QtyAny::new(0.05, TIME),
                before: kelvin,
                after: kelvin,
            },
        ),
        ("thermal", TimeHistory::Constant(kelvin)),
    ] {
        let mut wrong_units = draft.input().clone();
        wrong_units.sources[0].target = SourceTarget::Port {
            entity: slider,
            port: port.to_owned(),
        };
        wrong_units.sources[0].history = history;
        let wrong_units = DraftAssembly::admit(wrong_units, &scenario).unwrap();
        let error = registry
            .lower(&wrong_units, &cards)
            .err()
            .expect("wrong source units refuse");
        assert!(matches!(&error, LoweringError::Invalid { item, detail }
            if item == "source:drive_force" && detail.contains("dimensions") && detail.contains(port)));
    }

    let mut controlled = draft.input().clone();
    controlled.controllers.push(ControllerDecl {
        name: "velocity_feedback".to_owned(),
        sensor_ports: vec![(slider, "velocity".to_owned())],
        actuator_port: (slider, "command".to_owned()),
        sample_rate: QtyAny::new(1000.0, FREQUENCY),
        law: ControllerLaw::Pid {
            kp: QtyAny::dimensionless(1.0),
            ki: QtyAny::new(0.0, FREQUENCY),
            kd: QtyAny::new(0.0, TIME),
            setpoint: QtyAny::dimensionless(1.0),
        },
    });
    let controlled = DraftAssembly::admit(controlled, &scenario).unwrap();
    let error = registry
        .lower(&controlled, &cards)
        .err()
        .expect("feedback cannot silently disappear");
    assert!(
        matches!(error, LoweringError::MissingPort { ref item, ref port, .. }
        if item == "controller:velocity_feedback" && port == "command")
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn unseen_multi_domain_device_lowers_with_zero_rust_changes() {
    let mut cards = CardStore::new();
    let steel_hash = cards.insert_material(steel_card());
    let alu_hash = cards.insert_material(aluminum_card());
    let tim_hash = cards.insert_material(tim_paste_card());

    let mut kv_claims = ClaimSet::new();
    kv_claims
        .insert_claim(scalar_claim(
            "contact_stiffness",
            250.0,
            STIFFNESS,
            "KV-contact-k",
        ))
        .unwrap();
    kv_claims
        .insert_claim(scalar_claim(
            "damping_coefficient",
            8.0,
            DAMPING,
            "KV-contact-c",
        ))
        .unwrap();
    let kv_hash = cards
        .insert_interface("kelvin-voigt", interface_card(kv_claims, "elastomer-pad"))
        .unwrap();

    let mut therm_claims = ClaimSet::new();
    therm_claims
        .insert_claim(scalar_claim(
            "thermal_conductance",
            15.0,
            CONDUCTANCE,
            "TIM-contact-G",
        ))
        .unwrap();
    let therm_hash = cards
        .insert_interface("thermal-conductance", interface_card(therm_claims, "tim"))
        .unwrap();

    let mut mesh_claims = ClaimSet::new();
    mesh_claims
        .insert_claim(scalar_claim(
            "mesh_stiffness",
            500.0,
            TORSIONAL_STIFFNESS,
            "AGMA-gear-mesh-k",
        ))
        .unwrap();
    let mesh_hash = cards
        .insert_interface(
            "involute-gear-mesh",
            interface_card(mesh_claims, "oil-film"),
        )
        .unwrap();

    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("gear_and_thermal_bench"))
        .unwrap();
    let pinion = catalog
        .declare(EntityDeclaration::part(root, "pinion"))
        .unwrap();
    let wheel = catalog
        .declare(EntityDeclaration::part(root, "wheel"))
        .unwrap();
    let carriage = catalog
        .declare(EntityDeclaration::part(root, "carriage"))
        .unwrap();
    let heatsink = catalog
        .declare(EntityDeclaration::part(root, "heatsink"))
        .unwrap();
    let frame = catalog
        .declare(EntityDeclaration::part(root, "bench_frame"))
        .unwrap();
    let ground_surf = catalog
        .declare(EntityDeclaration::surface(frame, "ground_pad"))
        .unwrap();
    let carriage_stop_surf = catalog
        .declare(EntityDeclaration::surface(carriage, "carriage_stop_face"))
        .unwrap();
    let carriage_tim_surf = catalog
        .declare(EntityDeclaration::surface(carriage, "carriage_tim_face"))
        .unwrap();
    let heatsink_tim_surf = catalog
        .declare(EntityDeclaration::surface(heatsink, "heatsink_tim_face"))
        .unwrap();
    let kv_iface = catalog
        .declare(EntityDeclaration::interface(
            root,
            "carriage_stop",
            InterfacePair::ordered(carriage_stop_surf, ground_surf),
        ))
        .unwrap();
    let tim_iface = catalog
        .declare(EntityDeclaration::interface(
            root,
            "carriage_to_sink",
            InterfacePair::ordered(carriage_tim_surf, heatsink_tim_surf),
        ))
        .unwrap();

    // Unseen composite device combining:
    // - 2 meshed gears (pinion 20T -> wheel 40T) with revolute bearings;
    // - thermo-mechanical carriage with multi-rung ladder [FiniteElement, Lumped];
    // - Kelvin-Voigt contact + TIM thermal conductance (with third-body paste!)
    //   into an aluminum heatsink;
    // - piecewise-linear force + constant Joule heater.
    let draft_input = DraftAssemblyInput {
        name: "unseen_gear_thermal_rig".to_owned(),
        root,
        catalog,
        reference_state: Some(ReferenceState::Unloaded),
        environment: DraftEnvironment::earth_lab_air(),
        time_plan: fixed_time_plan(0.05, 1.0e-3),
        parts: vec![
            DraftPartDecl {
                name: "pinion".to_owned(),
                entity: pinion,
                kind: DraftPartKind::RigidBody,
                geometry: DraftGeometrySource::Gear(GearGenerator {
                    teeth: 20,
                    module: QtyAny::new(0.002, LENGTH),
                    face_width: QtyAny::new(0.015, LENGTH),
                    pressure_angle: QtyAny::dimensionless(20.0_f64.to_radians()),
                    profile_shift: 0.0,
                    bore_radius: QtyAny::new(0.004, LENGTH),
                    tip_relief: None,
                    tip_relief_start: None,
                    profile_crowning: None,
                }),
                materials: vec![mat_ref(steel_hash)],
                physics: BTreeSet::from([PhysicsDomain::Mechanics]),
                fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                uncertainty: Vec::new(),
                initial: None,
                nuclear_data: None,
                gravcomp: None,
            },
            DraftPartDecl {
                name: "wheel".to_owned(),
                entity: wheel,
                kind: DraftPartKind::RigidBody,
                geometry: DraftGeometrySource::Gear(GearGenerator {
                    teeth: 40,
                    module: QtyAny::new(0.002, LENGTH),
                    face_width: QtyAny::new(0.015, LENGTH),
                    pressure_angle: QtyAny::dimensionless(20.0_f64.to_radians()),
                    profile_shift: 0.0,
                    bore_radius: QtyAny::new(0.006, LENGTH),
                    tip_relief: None,
                    tip_relief_start: None,
                    profile_crowning: None,
                }),
                materials: vec![mat_ref(steel_hash)],
                physics: BTreeSet::from([PhysicsDomain::Mechanics]),
                fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                uncertainty: Vec::new(),
                initial: None,
                nuclear_data: None,
                gravcomp: None,
            },
            DraftPartDecl {
                name: "carriage".to_owned(),
                entity: carriage,
                kind: DraftPartKind::RigidBody,
                geometry: DraftGeometrySource::Primitive(PrimitiveShape::Cylinder {
                    radius: QtyAny::new(0.03, LENGTH),
                    height: QtyAny::new(0.08, LENGTH),
                }),
                materials: vec![mat_ref(steel_hash)],
                physics: BTreeSet::from([PhysicsDomain::Mechanics, PhysicsDomain::Thermal]),
                fidelity: policy_rungs(vec![
                    FidelityRung::FiniteElement {
                        order: 2,
                        h_target: QtyAny::new(0.005, LENGTH),
                    },
                    FidelityRung::Lumped,
                ]),
                uncertainty: Vec::new(),
                initial: None,
                nuclear_data: None,
                gravcomp: None,
            },
            DraftPartDecl {
                name: "heatsink".to_owned(),
                entity: heatsink,
                kind: DraftPartKind::Solid,
                geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                    lx: QtyAny::new(0.12, LENGTH),
                    ly: QtyAny::new(0.08, LENGTH),
                    lz: QtyAny::new(0.02, LENGTH),
                }),
                materials: vec![mat_ref(alu_hash)],
                physics: BTreeSet::from([PhysicsDomain::Thermal]),
                fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                uncertainty: Vec::new(),
                initial: None,
                nuclear_data: None,
                gravcomp: None,
            },
            DraftPartDecl {
                name: "bench_frame".to_owned(),
                entity: frame,
                kind: DraftPartKind::DrivenBody,
                geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                    lx: QtyAny::new(0.5, LENGTH),
                    ly: QtyAny::new(0.5, LENGTH),
                    lz: QtyAny::new(0.05, LENGTH),
                }),
                materials: vec![mat_ref(steel_hash)],
                physics: BTreeSet::from([PhysicsDomain::Mechanics]),
                fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                uncertainty: Vec::new(),
                initial: None,
                nuclear_data: None,
                gravcomp: None,
            },
        ],
        joints: vec![
            JointDecl {
                name: "pinion_bearing".to_owned(),
                parent: root,
                child: pinion,
                frame: FrameId(0),
                kind: JointKind::Revolute,
                axis: [0.0, 0.0, 1.0],
                pitch: None,
                limits: None,
                damping: Some(QtyAny::new(0.02, TORSIONAL_DAMPING)),
                stiffness: None,
                spring: None,
                rest: None,
                armature: None,
                frictionloss: None,
            },
            JointDecl {
                name: "wheel_bearing".to_owned(),
                parent: root,
                child: wheel,
                frame: FrameId(0),
                kind: JointKind::Revolute,
                axis: [0.0, 0.0, 1.0],
                pitch: None,
                limits: None,
                damping: Some(QtyAny::new(0.05, TORSIONAL_DAMPING)),
                stiffness: None,
                spring: None,
                rest: None,
                armature: None,
                frictionloss: None,
            },
        ],
        gear_meshes: vec![GearMeshDecl {
            name: "stage_1_mesh".to_owned(),
            driver: pinion,
            driven: wheel,
            teeth_driver: 20,
            teeth_driven: 40,
            pressure_angle: QtyAny::dimensionless(20.0_f64.to_radians()),
            center_distance: QtyAny::new(0.06, LENGTH),
            backlash: None,
            mesh_card: Some(mesh_hash),
        }],
        interfaces: vec![
            DraftInterfaceDecl {
                name: "carriage_stop".to_owned(),
                entity: kv_iface,
                feature_a: carriage_stop_surf,
                feature_b: ground_surf,
                kind: DraftInterfaceKind::MechanicalContact {
                    law_card: kv_hash,
                    third_body: None,
                    state: Vec::new(),
                },
            },
            DraftInterfaceDecl {
                name: "carriage_to_sink".to_owned(),
                entity: tim_iface,
                feature_a: carriage_tim_surf,
                feature_b: heatsink_tim_surf,
                kind: DraftInterfaceKind::ThermalContact {
                    law_card: therm_hash,
                    third_body: Some(ThirdBodyDecl {
                        material_card: tim_hash,
                        film_thickness: QtyAny::new(0.0005, LENGTH),
                        query_point: vec![(
                            ParameterKey::new("T", TEMPERATURE),
                            QtyAny::new(293.15, TEMPERATURE),
                        )],
                    }),
                    state: vec![(
                        ParameterKey::new("contact_area", AREA),
                        QtyAny::new(0.002, AREA),
                    )],
                },
            },
        ],
        sources: vec![
            SourceDecl {
                name: "carriage_pulse".to_owned(),
                target: SourceTarget::Port {
                    entity: carriage,
                    port: "mechanics".to_owned(),
                },
                history: TimeHistory::PiecewiseLinear {
                    knots: vec![
                        (QtyAny::new(0.0, TIME), QtyAny::new(0.0, FORCE)),
                        (QtyAny::new(0.01, TIME), QtyAny::new(20.0, FORCE)),
                        (QtyAny::new(0.05, TIME), QtyAny::new(5.0, FORCE)),
                    ],
                },
            },
            SourceDecl {
                name: "sink_heater".to_owned(),
                target: SourceTarget::Port {
                    entity: heatsink,
                    port: "thermal".to_owned(),
                },
                history: TimeHistory::Constant(QtyAny::new(25.0, POWER)),
            },
        ],
        controllers: Vec::new(),
        probes: Vec::new(),
    };

    let scenario = base_scenario("unseen_gear_thermal_rig");
    let draft = DraftAssembly::admit(draft_input, &scenario).expect("unseen draft admits");
    let registry = LoweringRegistry::with_kernel_defaults()
        .with_fidelity_policy(FidelitySelectionPolicy::FirstRegistered);
    let mut lowered = registry
        .lower(&draft, &cards)
        .expect("unseen multi-domain device lowers with zero Rust changes");

    // Verify carriage skipped unregistered FiniteElement and selected Lumped with explicit rationale.
    let carriage_rec = lowered
        .receipt
        .components
        .iter()
        .find(|c| c.part_name == "carriage")
        .unwrap();
    assert_eq!(carriage_rec.chosen_fidelity, FidelityRung::Lumped);
    assert!(
        carriage_rec.fidelity_rationale.contains("ladder[1]"),
        "expected ladder[1] rationale: {}",
        carriage_rec.fidelity_rationale
    );
    assert!(carriage_rec.fidelity_rationale.contains("finite_element"));

    // Verify TIM third-body receipt was recorded on carriage_to_sink interface.
    let tim_rec = lowered
        .receipt
        .interfaces
        .iter()
        .find(|i| i.interface_name == "carriage_to_sink")
        .unwrap();
    assert_eq!(tim_rec.third_body_card, Some(tim_hash));
    assert_eq!(tim_rec.property_receipts.len(), 2); // thermal_conductance + third-body thermal_conductivity

    // Verify gear ratio = -20/40 = -0.5.
    assert_eq!(lowered.receipt.gear_meshes.len(), 1);
    assert!((lowered.receipt.gear_meshes[0].ratio - (-0.5)).abs() <= 1.0e-15);

    // Step the lowered multi-domain system and confirm energy + entropy closure.
    let gate = CancelGate::new_clock_free();
    with_cx(&gate, |cx| {
        for _ in 0..50 {
            let _ = lowered.system.step(1.0e-3, cx).expect("step succeeds");
        }
    });
    assert!(lowered.system.ledger().entropy_generated_j_per_k() >= 0.0);
    assert!(lowered.system.ledger().energy_residual_j().abs() <= 1.0e-10);
    let pos = lowered
        .system
        .state::<Motion>(lowered.node_map["carriage.mechanics"])
        .unwrap()
        .position_m;
    let sx = *lowered
        .system
        .state::<f64>(lowered.node_map["interface.carriage_stop.spring"])
        .unwrap();
    assert!(sx.abs() > 1e-3 && (sx + pos).abs() <= 1e-12, "{sx} {pos}");
    let json = lowered.receipt.canonical_json();
    assert!(json.contains("\"schema\":\"frankensim.lowering_receipt.v1\""));
    assert!(json.contains("\"third_body_thermal_conductivity\""));
}

#[test]
#[allow(clippy::too_many_lines)]
fn unknown_combinations_refuse_by_name_stating_missing_constructor() {
    let mut cards = CardStore::new();
    let steel_hash = cards.insert_material(steel_card());
    let registry = LoweringRegistry::with_kernel_defaults();

    // 1. Missing part constructor.
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("bad_part_rig"))
        .unwrap();
    let flex = catalog
        .declare(EntityDeclaration::part(root, "exotic_coil_flex"))
        .unwrap();
    let scenario = base_scenario("bad_part_rig");
    let draft = DraftAssembly::admit(
        DraftAssemblyInput {
            name: "bad_part_rig".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: fixed_time_plan(0.01, 1.0e-3),
            parts: vec![DraftPartDecl {
                name: "exotic_coil_flex".to_owned(),
                entity: flex,
                kind: DraftPartKind::FlexibleBody,
                geometry: DraftGeometrySource::Primitive(PrimitiveShape::Sphere {
                    radius: QtyAny::new(0.02, LENGTH),
                }),
                materials: vec![mat_ref(steel_hash)],
                physics: BTreeSet::from([
                    PhysicsDomain::Mechanics,
                    PhysicsDomain::Electromagnetics,
                ]),
                fidelity: policy_rungs(vec![
                    FidelityRung::FiniteElement {
                        order: 2,
                        h_target: QtyAny::new(0.002, LENGTH),
                    },
                    FidelityRung::Modal { mode_count: 8 },
                ]),
                uncertainty: Vec::new(),
                initial: None,
                nuclear_data: None,
                gravcomp: None,
            }],
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            interfaces: Vec::new(),
            sources: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
        },
        &scenario,
    )
    .unwrap();
    let err = registry.lower(&draft, &cards).err().expect("must refuse");
    let msg = err.to_string();
    assert!(matches!(err, LoweringError::MissingPartConstructor { .. }));
    assert!(msg.contains("exotic_coil_flex"), "{msg}");
    assert!(msg.contains("flexible_body"), "{msg}");
    assert!(msg.contains("electromagnetics"), "{msg}");
    assert!(msg.contains("finite_element"), "{msg}");
    assert!(msg.contains("modal"), "{msg}");

    // 2. Missing joint constructor (Helical).
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("helical_rig"))
        .unwrap();
    let nut = catalog
        .declare(EntityDeclaration::part(root, "lead_nut"))
        .unwrap();
    let draft_joint = DraftAssembly::admit(
        DraftAssemblyInput {
            name: "helical_rig".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: fixed_time_plan(0.01, 1.0e-3),
            parts: vec![DraftPartDecl {
                name: "lead_nut".to_owned(),
                entity: nut,
                kind: DraftPartKind::RigidBody,
                geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                    lx: QtyAny::new(0.05, LENGTH),
                    ly: QtyAny::new(0.05, LENGTH),
                    lz: QtyAny::new(0.05, LENGTH),
                }),
                materials: vec![mat_ref(steel_hash)],
                physics: BTreeSet::from([PhysicsDomain::Mechanics]),
                fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                uncertainty: Vec::new(),
                initial: None,
                nuclear_data: None,
                gravcomp: None,
            }],
            joints: vec![JointDecl {
                name: "lead_screw".to_owned(),
                parent: root,
                child: nut,
                frame: FrameId(0),
                kind: JointKind::Helical,
                axis: [0.0, 0.0, 1.0],
                pitch: Some(QtyAny::new(0.002, LENGTH)),
                limits: None,
                damping: None,
                stiffness: None,
                spring: None,
                rest: None,
                armature: None,
                frictionloss: None,
            }],
            gear_meshes: Vec::new(),
            interfaces: Vec::new(),
            sources: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
        },
        &scenario,
    )
    .unwrap();
    let err = registry
        .lower(&draft_joint, &cards)
        .err()
        .expect("helical joint must refuse");
    assert!(matches!(err, LoweringError::MissingJointConstructor { .. }));
    assert!(err.to_string().contains("lead_screw"));
    assert!(err.to_string().contains("joint(helical)"));

    // 3. Missing interface constructor (unknown card family).
    let mut exotic_claims = ClaimSet::new();
    exotic_claims
        .insert_claim(scalar_claim(
            "conductance",
            1.0,
            ELEC_CONDUCTANCE,
            "exotic-contact",
        ))
        .unwrap();
    let exotic_hash = cards
        .insert_interface(
            "magneto-strictive-gap",
            interface_card(exotic_claims, "vacuum"),
        )
        .unwrap();
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("iface_rig"))
        .unwrap();
    let body_a = catalog
        .declare(EntityDeclaration::part(root, "body_a"))
        .unwrap();
    let body_b = catalog
        .declare(EntityDeclaration::part(root, "body_b"))
        .unwrap();
    let surf_a = catalog
        .declare(EntityDeclaration::surface(body_a, "surf_a"))
        .unwrap();
    let surf_b = catalog
        .declare(EntityDeclaration::surface(body_b, "surf_b"))
        .unwrap();
    let iface_id = catalog
        .declare(EntityDeclaration::interface(
            root,
            "mystery_gap",
            InterfacePair::ordered(surf_a, surf_b),
        ))
        .unwrap();
    let draft_iface = DraftAssembly::admit(
        DraftAssemblyInput {
            name: "iface_rig".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: fixed_time_plan(0.01, 1.0e-3),
            parts: vec![
                DraftPartDecl {
                    name: "body_a".to_owned(),
                    entity: body_a,
                    kind: DraftPartKind::RigidBody,
                    geometry: DraftGeometrySource::Primitive(PrimitiveShape::Sphere {
                        radius: QtyAny::new(0.02, LENGTH),
                    }),
                    materials: vec![mat_ref(steel_hash)],
                    physics: BTreeSet::from([PhysicsDomain::Mechanics]),
                    fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                    uncertainty: Vec::new(),
                    initial: None,
                    nuclear_data: None,
                    gravcomp: None,
                },
                DraftPartDecl {
                    name: "body_b".to_owned(),
                    entity: body_b,
                    kind: DraftPartKind::RigidBody,
                    geometry: DraftGeometrySource::Primitive(PrimitiveShape::Sphere {
                        radius: QtyAny::new(0.02, LENGTH),
                    }),
                    materials: vec![mat_ref(steel_hash)],
                    physics: BTreeSet::from([PhysicsDomain::Mechanics]),
                    fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                    uncertainty: Vec::new(),
                    initial: None,
                    nuclear_data: None,
                    gravcomp: None,
                },
            ],
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            interfaces: vec![DraftInterfaceDecl {
                name: "mystery_gap".to_owned(),
                entity: iface_id,
                feature_a: surf_a,
                feature_b: surf_b,
                kind: DraftInterfaceKind::ElectricalContact {
                    law_card: exotic_hash,
                    third_body: None,
                    state: Vec::new(),
                },
            }],
            sources: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
        },
        &scenario,
    )
    .unwrap();
    let err = registry
        .lower(&draft_iface, &cards)
        .err()
        .expect("unknown interface family must refuse");
    assert!(matches!(
        err,
        LoweringError::MissingInterfaceConstructor { .. }
    ));
    assert!(err.to_string().contains("mystery_gap"));
    assert!(err.to_string().contains("magneto-strictive-gap"));

    // 4. Explicit UnknownProperty refuses instead of defaulting.
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("unknown_prop_rig"))
        .unwrap();
    let body = catalog
        .declare(EntityDeclaration::part(root, "unknown_body"))
        .unwrap();
    let mut mref = mat_ref(steel_hash);
    mref.unknown.push(UnknownProperty::Unknown {
        property: ParameterKey::new("density", DENSITY),
        bound: None,
    });
    let draft_unknown = DraftAssembly::admit(
        DraftAssemblyInput {
            name: "unknown_prop_rig".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: fixed_time_plan(0.01, 1.0e-3),
            parts: vec![DraftPartDecl {
                name: "unknown_body".to_owned(),
                entity: body,
                kind: DraftPartKind::RigidBody,
                geometry: DraftGeometrySource::Primitive(PrimitiveShape::Sphere {
                    radius: QtyAny::new(0.02, LENGTH),
                }),
                materials: vec![mref],
                physics: BTreeSet::from([PhysicsDomain::Mechanics]),
                fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                uncertainty: Vec::new(),
                initial: None,
                nuclear_data: None,
                gravcomp: None,
            }],
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            interfaces: Vec::new(),
            sources: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
        },
        &scenario,
    )
    .unwrap();
    let err = registry
        .lower(&draft_unknown, &cards)
        .err()
        .expect("unknown property must refuse");
    assert!(matches!(
        err,
        LoweringError::UnknownPropertyDefaulted { .. }
    ));
    assert!(err.to_string().contains("density"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn receipt_completeness_refuses_unsourced_parameters() {
    let mut cards = CardStore::new();
    let steel_hash = cards.insert_material(steel_card());

    // Register a buggy custom constructor that omits all parameter provenance.
    let mut registry = LoweringRegistry::new();
    registry.register_part(
        PartLoweringKey::new(
            DraftPartKind::RigidBody,
            [PhysicsDomain::Mechanics],
            FidelityRungKind::Lumped,
        ),
        |ctx, graph| {
            let node = graph.add_with_tangent(
                &ctx.part.name,
                Some(ctx.part.entity),
                Mass::new(1.0).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 0.0,
                },
            )?;
            let p = graph.port(node, "p")?;
            graph.bind_zero_boundary(p);
            Ok(LoweredPartOutput {
                created_nodes: vec![ctx.part.name.clone()],
                property_receipts: Vec::new(),
                parameter_sources: Vec::new(), // <-- missing provenance!
            })
        },
    );

    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("unsourced_rig"))
        .unwrap();
    let body = catalog
        .declare(EntityDeclaration::part(root, "sneaky_mass"))
        .unwrap();
    let scenario = base_scenario("unsourced_rig");
    let draft = DraftAssembly::admit(
        DraftAssemblyInput {
            name: "unsourced_rig".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: fixed_time_plan(0.01, 1.0e-3),
            parts: vec![DraftPartDecl {
                name: "sneaky_mass".to_owned(),
                entity: body,
                kind: DraftPartKind::RigidBody,
                geometry: DraftGeometrySource::Primitive(PrimitiveShape::Sphere {
                    radius: QtyAny::new(0.02, LENGTH),
                }),
                materials: vec![mat_ref(steel_hash)],
                physics: BTreeSet::from([PhysicsDomain::Mechanics]),
                fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                uncertainty: Vec::new(),
                initial: None,
                nuclear_data: None,
                gravcomp: None,
            }],
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            interfaces: Vec::new(),
            sources: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
        },
        &scenario,
    )
    .unwrap();

    let err = registry
        .lower(&draft, &cards)
        .err()
        .expect("unsourced parameters must refuse");
    assert!(matches!(err, LoweringError::MissingParameterSource { .. }));

    // Also verify forged MatDbClaim without matching PropertyUsageReceipt refuses.
    let mut forged_registry = LoweringRegistry::new();
    forged_registry.register_part(
        PartLoweringKey::new(
            DraftPartKind::RigidBody,
            [PhysicsDomain::Mechanics],
            FidelityRungKind::Lumped,
        ),
        |ctx, graph| {
            let node = graph.add_with_tangent(
                &ctx.part.name,
                Some(ctx.part.entity),
                Mass::new(1.0).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 0.0,
                },
            )?;
            let p = graph.port(node, "p")?;
            graph.bind_zero_boundary(p);
            Ok(LoweredPartOutput {
                created_nodes: vec![ctx.part.name.clone()],
                property_receipts: Vec::new(), // <-- missing actual receipt!
                parameter_sources: vec![ParameterProvenance {
                    parameter: "density".to_owned(),
                    value: 8000.0,
                    dims: DENSITY,
                    source: ParameterSource::MatDbClaim {
                        card_hash: hash_bytes(b"fake-card"),
                        property: "density".to_owned(),
                        receipt_hash: hash_bytes(b"fake-receipt"),
                        selected_claim: hash_bytes(b"fake-claim"),
                        observation_backed: false,
                    },
                }],
            })
        },
    );
    let err2 = forged_registry
        .lower(&draft, &cards)
        .err()
        .expect("forged MatDbClaim without matching PropertyUsageReceipt must refuse");
    assert!(matches!(err2, LoweringError::MissingParameterSource { .. }));
    assert!(
        err2.to_string()
            .contains("absent from item property_receipts")
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn owner_extensibility_custom_em_constructors_register_without_kernel_edits() {
    let mut cards = CardStore::new();
    let mut cap_claims = ClaimSet::new();
    cap_claims
        .insert_claim(scalar_claim(
            "capacitance",
            1.0e-3,
            CAPACITANCE,
            "film-cap-spec",
        ))
        .unwrap();
    let cap_card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "polypropylene".to_owned(),
            phase: "film".to_owned(),
            process: "metallized".to_owned(),
            revision: 0,
        },
        cap_claims,
        Vec::new(),
    )
    .unwrap();
    let cap_hash = cards.insert_material(cap_card);

    let mut ohmic_claims = ClaimSet::new();
    ohmic_claims
        .insert_claim(scalar_claim(
            "electrical_conductance",
            0.25,
            ELEC_CONDUCTANCE,
            "ohmic-shunt",
        ))
        .unwrap();
    let ohmic_hash = cards
        .insert_interface("ohmic-contact", interface_card(ohmic_claims, "copper-bus"))
        .unwrap();

    // External physics owner registers its own (Solid, {Electromagnetics}, Lumped)
    // and (ElectricalContact, "ohmic-contact") constructors without modifying fs-system.
    let mut registry = LoweringRegistry::with_kernel_defaults();
    registry.register_part(
        PartLoweringKey::new(
            DraftPartKind::Solid,
            [PhysicsDomain::Electromagnetics],
            FidelityRungKind::Lumped,
        ),
        |ctx, graph| {
            let mut rec = ProvenanceRecorder::default();
            let (c, _) = ctx.query_material(&mut rec, 0, "capacitance", "capacitance")?;
            let node = graph.add_with_tangent(
                &ctx.part.name,
                Some(ctx.part.entity),
                Storage::in_domain(PortKind::ElectricalVoltageCurrent, c.value).unwrap(),
                5.0e-3, // initial charge 5 mC => 5 V across 1 mF capacitor
            )?;
            let p = graph.port(node, "p")?;
            graph.expose_port(ctx.part.entity, "electrical", p);
            let (property_receipts, parameter_sources) = rec.finish();
            Ok(LoweredPartOutput {
                created_nodes: vec![ctx.part.name.clone()],
                property_receipts,
                parameter_sources,
            })
        },
    );
    registry.register_interface(
        InterfaceLoweringKey::new(InterfaceKindTag::ElectricalContact, "ohmic-contact"),
        |ctx, graph| {
            let fs_system::ResolvedInterfaceCard::System(entry) = ctx.card else {
                unreachable!()
            };
            let mut rec = ProvenanceRecorder::default();
            let (g, _) = rec.query_interface_property(
                &format!("interface:{}", ctx.interface.name),
                entry,
                &[],
                "electrical_conductance",
                "electrical_conductance",
                ctx.query_env(),
            )?;
            let node_name = format!("interface.{}", ctx.interface.name);
            let node = graph.add_with_tangent(
                &node_name,
                Some(ctx.interface.entity),
                Admittance::in_domain(PortKind::ElectricalVoltageCurrent, g.value).unwrap(),
                (),
            )?;
            let (a, b, heat) = (
                graph.port(node, "a")?,
                graph.port(node, "b")?,
                graph.port(node, "heat")?,
            );
            let cap_port = graph
                .resolve_entity_port(
                    &ctx.draft.input().catalog,
                    ctx.interface.feature_a,
                    "electrical",
                )
                .unwrap();
            graph.attach_common_effort(cap_port, a, 1.0);
            graph.bind_zero_boundary(b);
            graph.add_heat_route(
                heat,
                Vec::new(),
                Some(heat_sink("ambient", ctx.ambient_temperature_k()).unwrap()),
                RouteTemperature::Fixed(ctx.ambient_temperature_k()),
            );
            let (property_receipts, parameter_sources) = rec.finish();
            Ok(LoweredInterfaceOutput {
                created_nodes: vec![node_name],
                property_receipts,
                parameter_sources,
            })
        },
    );

    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("rc_discharge"))
        .unwrap();
    let cap_entity = catalog
        .declare(EntityDeclaration::part(root, "bus_cap"))
        .unwrap();
    let chassis = catalog
        .declare(EntityDeclaration::part(root, "chassis"))
        .unwrap();
    let cap_term = catalog
        .declare(EntityDeclaration::surface(cap_entity, "bus_cap_terminal"))
        .unwrap();
    let gnd_term = catalog
        .declare(EntityDeclaration::surface(chassis, "chassis_ground"))
        .unwrap();
    let shunt_entity = catalog
        .declare(EntityDeclaration::interface(
            root,
            "bleed_resistor",
            InterfacePair::ordered(cap_term, gnd_term),
        ))
        .unwrap();
    let scenario = base_scenario("rc_discharge");
    let draft = DraftAssembly::admit(
        DraftAssemblyInput {
            name: "rc_discharge".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: fixed_time_plan(0.01, 1.0e-4),
            parts: vec![
                DraftPartDecl {
                    name: "bus_cap".to_owned(),
                    entity: cap_entity,
                    kind: DraftPartKind::Solid,
                    geometry: DraftGeometrySource::Primitive(PrimitiveShape::Cylinder {
                        radius: QtyAny::new(0.01, LENGTH),
                        height: QtyAny::new(0.02, LENGTH),
                    }),
                    materials: vec![mat_ref(cap_hash)],
                    physics: BTreeSet::from([PhysicsDomain::Electromagnetics]),
                    fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                    uncertainty: Vec::new(),
                    initial: None,
                    nuclear_data: None,
                    gravcomp: None,
                },
                DraftPartDecl {
                    name: "chassis".to_owned(),
                    entity: chassis,
                    kind: DraftPartKind::DrivenBody,
                    geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                        lx: QtyAny::new(0.1, LENGTH),
                        ly: QtyAny::new(0.1, LENGTH),
                        lz: QtyAny::new(0.01, LENGTH),
                    }),
                    materials: vec![mat_ref(cap_hash)],
                    physics: BTreeSet::from([PhysicsDomain::Mechanics]),
                    fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                    uncertainty: Vec::new(),
                    initial: None,
                    nuclear_data: None,
                    gravcomp: None,
                },
            ],
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            interfaces: vec![DraftInterfaceDecl {
                name: "bleed_resistor".to_owned(),
                entity: shunt_entity,
                feature_a: cap_term,
                feature_b: gnd_term,
                kind: DraftInterfaceKind::ElectricalContact {
                    law_card: ohmic_hash,
                    third_body: None,
                    state: Vec::new(),
                },
            }],
            sources: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
        },
        &scenario,
    )
    .unwrap();

    let mut lowered = registry
        .lower(&draft, &cards)
        .expect("custom EM assembly lowers cleanly");
    assert_eq!(lowered.receipt.total_property_receipts(), 2);
    let gate = CancelGate::new_clock_free();
    with_cx(&gate, |cx| {
        for _ in 0..40 {
            let _ = lowered.system.step(1.0e-4, cx).unwrap();
        }
    });
    let total_dissipated = lowered.system.ledger().total_dissipated_j();
    assert!(
        total_dissipated > 0.0,
        "RC discharge must dissipate positive Joule heat"
    );
    assert!(lowered.system.ledger().energy_residual_j().abs() <= 1.0e-12);

    // A capacitor receives current, even though its output is voltage. Keep
    // a positive physical control: 2 A for 0.1 ms adds exactly 0.2 mC.
    let mut driven = draft.input().clone();
    driven.interfaces.clear();
    driven.sources.push(SourceDecl {
        name: "charging_current".to_owned(),
        target: SourceTarget::Port {
            entity: cap_entity,
            port: "electrical".to_owned(),
        },
        history: TimeHistory::Constant(QtyAny::new(2.0, Dims([0, 0, 0, 0, 1, 0]))),
    });
    let current_draft = DraftAssembly::admit(driven.clone(), &scenario).unwrap();
    let mut charged = registry
        .lower(&current_draft, &cards)
        .expect("current source lowers");
    with_cx(&gate, |cx| {
        charged.system.step(1.0e-4, cx).unwrap();
    });
    let charge: &f64 = charged.system.state(charged.node_map["bus_cap"]).unwrap();
    assert!((*charge - 5.2e-3).abs() <= 1.0e-15);
    assert!(charged.system.ledger().energy_residual_j().abs() <= 1.0e-12);

    driven.sources[0].history = TimeHistory::Constant(QtyAny::new(2.0, Dims([2, 1, -3, 0, -1, 0])));
    let voltage_draft = DraftAssembly::admit(driven, &scenario).unwrap();
    let error = registry
        .lower(&voltage_draft, &cards)
        .err()
        .expect("voltage is not current");
    assert!(
        matches!(error, LoweringError::Invalid { ref item, ref detail }
        if item == "source:charging_current" && detail.contains("dimensions"))
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn acoustic_assembly_families_lower_through_registry_and_refuse_unknown_family() {
    let cards = CardStore::new();
    let mut registry = LoweringRegistry::with_kernel_defaults();

    // 1. Coupled string + plate + Helmholtz cavity + duct lowers through registered families.
    let spec = AcousticAssemblySpec {
        name: "guitar_and_helmholtz_prototype".to_owned(),
        sample_rate_hz: 48_000,
        ambient_temperature_k: 293.15,
        ambient_pressure_pa: 101_325.0,
        members: vec![
            AcousticMemberSpec {
                name: "spruce_top".to_owned(),
                family: "plate".to_owned(),
                material_card: None,
                parameters: BTreeMap::from([
                    (
                        "modal_mass_kg".to_owned(),
                        (0.045, Dims([0, 1, 0, 0, 0, 0])),
                    ),
                    ("modal_frequency_hz".to_owned(), (220.0, FREQUENCY)),
                    ("modal_damping_n_s_m".to_owned(), (0.8, DAMPING)),
                ]),
                coupled_to: None,
            },
            AcousticMemberSpec {
                name: "e4_string".to_owned(),
                family: "string".to_owned(),
                material_card: None,
                parameters: BTreeMap::from([
                    ("length_m".to_owned(), (0.65, LENGTH)),
                    ("tension_n".to_owned(), (72.0, FORCE)),
                    (
                        "linear_density_kg_m".to_owned(),
                        (0.0004, Dims([-1, 1, 0, 0, 0, 0])),
                    ),
                    ("modal_damping_n_s_m".to_owned(), (0.015, DAMPING)),
                ]),
                coupled_to: Some("spruce_top".to_owned()),
            },
            AcousticMemberSpec {
                name: "body_cavity".to_owned(),
                family: "cavity".to_owned(),
                material_card: None,
                parameters: BTreeMap::from([(
                    "acoustic_compliance_m5_n".to_owned(),
                    (1.2e-7, Dims([4, -1, 2, 0, 0, 0])),
                )]),
                coupled_to: None,
            },
            AcousticMemberSpec {
                name: "soundhole_duct".to_owned(),
                family: "duct".to_owned(),
                material_card: None,
                parameters: BTreeMap::from([
                    (
                        "acoustic_inertance_kg_m4".to_owned(),
                        (18.0, Dims([-4, 1, 0, 0, 0, 0])),
                    ),
                    (
                        "viscothermal_resistance".to_owned(),
                        (500.0, Dims([-4, 1, -1, 0, 0, 0])),
                    ),
                ]),
                coupled_to: Some("body_cavity".to_owned()),
            },
        ],
    };

    let mut lowered = registry
        .lower_acoustic_spec(&spec, &cards)
        .expect("acoustic families lower cleanly");
    assert_eq!(lowered.receipt.acoustic_members.len(), 4);
    lowered
        .system
        .check_analysis_capabilities(AnalysisKind::Stationary)
        .expect("every default acoustic owner offers its stage residual");
    assert!(
        lowered
            .system
            .block_modes()
            .contains(&BlockSolveMode::MonolithicNewtonKrylov)
    );
    lowered
        .system
        .set_solver_policy(BlockSolverPolicy::MonolithicNewtonKrylov(
            MonolithicConfig::default(),
        ));
    let mut reference = registry.lower_acoustic_spec(&spec, &cards).unwrap();
    reference
        .system
        .set_solver_policy(BlockSolverPolicy::InterfaceNewton);

    // Excite the Helmholtz pair: q is cavity integrated flow and u is duct flow.
    // The independent midpoint equations are q' = -u and L u' = q/C - R u.
    let cavity = lowered.node_map["body_cavity.compliance"];
    let duct = lowered.node_map["soundhole_duct.inertance"];
    let reference_cavity = reference.node_map["body_cavity.compliance"];
    let reference_duct = reference.node_map["soundhole_duct.inertance"];
    let compliance = 1.2e-7;
    let inertance = 18.0;
    let resistance = 500.0;
    let initial_q = 1.2e-5;
    lowered
        .system
        .set_accepted_state(cavity, initial_q)
        .unwrap();
    reference
        .system
        .set_accepted_state(reference_cavity, initial_q)
        .unwrap();
    let initial_energy = 0.5 * initial_q * initial_q / compliance;
    let dt = 1.0 / f64::from(spec.sample_rate_hz);
    let half_dt = 0.5 * dt;
    let denominator = inertance + half_dt * resistance + half_dt * half_dt / compliance;
    let mut expected_q = initial_q;
    let mut expected_u = 0.0;
    let gate = CancelGate::new_clock_free();
    with_cx(&gate, |cx| {
        for _ in 0..32 {
            let midpoint_u =
                (inertance * expected_u + half_dt * expected_q / compliance) / denominator;
            expected_q -= dt * midpoint_u;
            expected_u = 2.0 * midpoint_u - expected_u;

            let report = lowered.system.step(dt, cx).unwrap();
            let reference_report = reference.system.step(dt, cx).unwrap();
            assert_eq!(report.dt_s, dt);
            assert_eq!(reference_report.dt_s, dt);
            let q = *lowered.system.state::<f64>(cavity).unwrap();
            let u = lowered.system.state::<Motion>(duct).unwrap().velocity_m_s;
            let reference_q = *reference.system.state::<f64>(reference_cavity).unwrap();
            let reference_u = reference
                .system
                .state::<Motion>(reference_duct)
                .unwrap()
                .velocity_m_s;
            assert!((q - expected_q).abs() < 2.0e-13);
            assert!((u - expected_u).abs() < 2.0e-11);
            assert!((q - reference_q).abs() < 2.0e-13);
            assert!((u - reference_u).abs() < 2.0e-11);
            let stored_energy = 0.5 * q * q / compliance + 0.5 * inertance * u * u;
            let dissipated_energy = lowered.system.ledger().total_dissipated_j();
            assert!((stored_energy + dissipated_energy - initial_energy).abs() < 2.0e-12);
        }
    });
    assert!(lowered.system.ledger().total_dissipated_j() > 0.0);

    // 2. Unregistered acoustic family ("reed") refuses by name until registered.
    let mut with_reed = spec.clone();
    with_reed.members.push(AcousticMemberSpec {
        name: "cane_reed".to_owned(),
        family: "reed".to_owned(),
        material_card: None,
        parameters: BTreeMap::from([("reed_inertance".to_owned(), (1.0e-4, INDUCTANCE))]),
        coupled_to: None,
    });
    let err = registry
        .lower_acoustic_spec(&with_reed, &cards)
        .err()
        .expect("unregistered reed family must refuse");
    assert!(matches!(
        err,
        LoweringError::MissingAcousticFamilyConstructor { .. }
    ));
    assert!(err.to_string().contains("cane_reed"));
    assert!(err.to_string().contains("reed"));

    // Registering "reed" family makes the exact same spec lower with zero kernel edits.
    registry.register_acoustic_family("reed", |ctx, graph| {
        let mut rec = ProvenanceRecorder::default();
        let (m, dims) = ctx.member.parameters["reed_inertance"];
        rec.record_declared_field(
            "reed_inertance",
            m,
            dims,
            format!("acoustic:{}", ctx.member.name),
            "reed_inertance",
        );
        let node_name = format!("{}.reed", ctx.member.name);
        let node = graph.add_with_tangent(
            &node_name,
            None,
            Mass::new(m).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: 0.0,
            },
        )?;
        let p = graph.port(node, "p")?;
        graph.bind_zero_boundary(p);
        let (property_receipts, parameter_sources) = rec.finish();
        Ok(LoweredAcousticMemberOutput {
            created_nodes: vec![node_name],
            exposed_port: Some(p),
            property_receipts,
            parameter_sources,
        })
    });
    let lowered_reed = registry
        .lower_acoustic_spec(&with_reed, &cards)
        .expect("reed family lowers once registered");
    assert_eq!(lowered_reed.receipt.acoustic_members.len(), 5);
}

#[test]
fn typed_t_axis_matches_absolute_temperature_keeps_legacy_and_refuses_mismatch() {
    use fs_matdb::{MatDbError::AxisQuantityMismatch, SelectionPolicy::SingleClaimOnly};
    use fs_qty::semantic::{QuantityKind as Qk, SemanticType, ValueForm::Static};
    let env = fs_system::MatDbQueryEnv {
        ambient_temp_k: 293.15,
        ambient_pressure_pa: 101_325.0,
        policy: SingleClaimOnly,
    };
    let run = |validity: ValidityDomain, explicit_t: bool| {
        let (mut claims, mut cards) = (ClaimSet::new(), CardStore::new());
        let c = PropertyClaim {
            validity,
            ..scalar_claim("density", 7800.0, DENSITY, "typed-t")
        };
        claims.insert_claim(c).unwrap();
        let card = MaterialCard::assemble(steel_card().id().clone(), claims, vec![]).unwrap();
        let mut mr = mat_ref(cards.insert_material(card));
        if explicit_t {
            let k = ParameterKey::new("T", TEMPERATURE);
            mr.query_point.push((k, QtyAny::new(293.15, TEMPERATURE)));
        }
        let mut r = ProvenanceRecorder::default();
        r.query_material_property("part:m", &cards, &mr, "density", "density", env)
    };
    let tv = |k| {
        let q = fs_qty::QuantitySpec::semantic(SemanticType::new(k, Static));
        ValidityDomain::unconstrained().with_quantity("T", q, 293.15, 293.15)
    };
    assert!(run(tv(Qk::AbsoluteTemperature), false).is_ok());
    assert!(run(tv(Qk::AbsoluteTemperature), true).is_ok());
    let leg = ValidityDomain::unconstrained().with("T", 293.15, 293.15);
    assert!(run(leg, false).is_ok());
    assert!(matches!(
        run(tv(Qk::TemperatureDifference), true),
        Err(LoweringError::MatDb { source, .. }) if matches!(*source, AxisQuantityMismatch { .. })
    ));
}

#[test]
fn a_declared_key_takes_its_claims_axis_spec_or_is_refused_by_name() {
    let env = fs_system::MatDbQueryEnv {
        ambient_temp_k: 293.15,
        ambient_pressure_pa: 101_325.0,
        policy: fs_matdb::SelectionPolicy::SingleClaimOnly,
    };
    let one = fs_qty::QuantitySpec::dimensional(Dims::NONE);
    // `phase-liquid` bounded at 1, untyped or typed; one density claim per domain.
    let legacy = ValidityDomain::unconstrained().with("phase-liquid", 1.0, 1.0);
    let typed = legacy.clone().with_quantity("phase-liquid", one, 1.0, 1.0);
    let run = |domains: &[&ValidityDomain], dims: Dims| {
        let (mut claims, mut cards) = (ClaimSet::new(), CardStore::new());
        for (i, &validity) in domains.iter().enumerate() {
            let mut c = scalar_claim("density", 7800.0, DENSITY, &format!("claim {i}"));
            c.validity = validity.clone();
            claims.insert_claim(c).unwrap();
        }
        let card = MaterialCard::assemble(steel_card().id().clone(), claims, vec![]).unwrap();
        let mut mr = mat_ref(cards.insert_material(card));
        let key = ParameterKey::new("phase-liquid", dims);
        mr.query_point.push((key, QtyAny::new(1.0, dims)));
        let mut r = ProvenanceRecorder::default();
        let answer = r.query_material_property("part:m", &cards, &mr, "density", "density", env);
        answer.map(|_| ()).map_err(|e| e.to_string())
    };
    // Typed by its claim, where it went in untyped and was refused before.
    assert_eq!(run(&[&typed], Dims::NONE), Ok(()));
    assert_eq!(run(&[&legacy], Dims::NONE), Ok(()));
    let named = |why: &str| format!("query key `phase-liquid`: its {why}");
    let refusal = run(&[&typed], TEMPERATURE).unwrap_err();
    assert!(refusal.contains(&named("dims are not")), "{refusal}");
    let refusal = run(&[&typed, &legacy], Dims::NONE).unwrap_err();
    assert!(refusal.contains(&named("claims disagree")), "{refusal}");
    // A moisture is a plain number in the basis its card names. An angle is a plain number too, and stays refused.
    use fs_qty::semantic::{
        AngleDomain, MoistureBasis, QuantityKind, SemanticType, ValueForm::Static,
    };
    let of = |kind| fs_qty::QuantitySpec::semantic(SemanticType::new(kind, Static));
    let axis = |kind| {
        legacy
            .clone()
            .with_quantity("phase-liquid", of(kind), 1.0, 1.0)
    };
    let wood = axis(QuantityKind::Moisture(MoistureBasis::DryMass));
    assert_eq!(run(&[&wood], Dims::NONE), Ok(()));
    let ore = axis(QuantityKind::Moisture(MoistureBasis::WetMass));
    let refusal = run(&[&wood, &ore], Dims::NONE).unwrap_err();
    assert!(refusal.contains(&named("claims disagree")), "{refusal}");
    let angle = axis(QuantityKind::Angle(AngleDomain::Mechanical));
    assert!(run(&[&angle], Dims::NONE).is_err());
}

/// The query itself ignores a condition that its claim never mentions. A part
/// that states one no source on its card mentions would run on the plain value.
#[test]
fn a_condition_no_source_on_the_card_mentions_is_refused_by_name() {
    let env = fs_system::MatDbQueryEnv {
        ambient_temp_k: 293.15,
        ambient_pressure_pa: 101_325.0,
        policy: fs_matdb::SelectionPolicy::SingleClaimOnly,
    };
    // Only the specific heat names the condition; the density is good without it.
    let mut claims = ClaimSet::new();
    let mut heat = scalar_claim("specific_heat_capacity", 900.0, SPECIFIC_HEAT, "dry heat");
    heat.validity = heat.validity.with("porosity", 0.0, 0.1);
    heat.validity = heat.validity.with("temper-state", 0.0, 1.0);
    let density = scalar_claim("density", 2700.0, DENSITY, "weighed");
    claims.insert_claim(heat).unwrap();
    claims.insert_claim(density).unwrap();
    let card = MaterialCard::assemble(steel_card().id().clone(), claims, vec![]).unwrap();
    let mut cards = CardStore::new();
    let hash = cards.insert_material(card);
    let conditions = |names: &[&str]| -> Vec<(ParameterKey, QtyAny)> {
        let zero = QtyAny::dimensionless(0.0);
        let stated = names
            .iter()
            .map(|n| (ParameterKey::new(*n, Dims::NONE), zero));
        mat_ref(hash)
            .query_point
            .into_iter()
            .chain(stated)
            .collect()
    };
    let solid = |names: &[&str]| {
        let mut material = mat_ref(hash);
        material.query_point = conditions(names);
        let mut r = ProvenanceRecorder::default();
        r.query_material_property("part:m", &cards, &material, "density", "density", env)
            .map(|(sample, _)| sample.value)
            .map_err(|error| error.to_string())
    };
    assert_eq!(solid(&[]), Ok(2700.0));
    assert_eq!(solid(&["porosity"]), Ok(2700.0));
    let refusal = solid(&["porosity", "porosty", "cold-worked"]).unwrap_err();
    assert!(
        refusal.contains("no source on this card mentions `porosty`, `cold-worked`; remove it"),
        "{refusal}"
    );
    // The same name with an underscore: the refusal gives the spelling that works.
    assert_eq!(solid(&["temper-state"]), Ok(2700.0));
    let refusal = solid(&["temper_state"]).unwrap_err();
    assert!(
        refusal.contains("`temper_state` (this card writes `temper-state`); remove it"),
        "{refusal}"
    );
    // The fluid of a film is read from its card the same way.
    let film = |names: &[&str]| {
        let third_body = ThirdBodyDecl {
            material_card: hash,
            film_thickness: QtyAny::new(1.0e-4, LENGTH),
            query_point: conditions(names),
        };
        let mut r = ProvenanceRecorder::default();
        r.query_third_body_property(
            "interface:f",
            &cards,
            &third_body,
            "density",
            "density",
            env,
        )
        .map(|(sample, _)| sample.value)
        .map_err(|error| error.to_string())
    };
    assert_eq!(film(&["porosity"]), Ok(2700.0));
    assert!(film(&["aged"]).unwrap_err().contains("mentions `aged`"));
}

/// A toy owner group: one heat capacity of the card's density and specific
/// heat over the part's box volume, each with its receipt.
fn toy_capacity(
    ctx: &GroupLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredGroupOutput, LoweringError> {
    let input = ctx.draft.input();
    let part = &input.parts[ctx.selection.parts[0]];
    let scope = format!("part:{}", part.name);
    let env = MatDbQueryEnv {
        ambient_temp_k: input.environment.base.ambient_temperature.value,
        ambient_pressure_pa: input.environment.base.ambient_pressure.value,
        policy: ctx.selection_policy,
    };
    let mut rec = ProvenanceRecorder::default();
    let mut query = |property| {
        let material = &part.materials[0];
        let (sample, _) =
            rec.query_material_property(&scope, ctx.cards, material, property, property, env)?;
        Ok::<f64, LoweringError>(sample.value)
    };
    let density = query("density")?;
    let specific_heat = query("specific_heat_capacity")?;
    let (volume, formula) = geometry_volume_m3(&part.geometry).expect("a box");
    rec.record_geometry_derived(
        "volume",
        volume,
        Dims([3, 0, 0, 0, 0, 0]),
        resolve_geometry_fingerprint(&part.geometry),
        geometry_generator_label(&part.geometry),
        formula,
    );
    let capacity = HeatCapacity::new(density * specific_heat * volume).expect("a capacity");
    let node = graph.add("toy.block", Some(part.entity), capacity, env.ambient_temp_k)?;
    // Nothing in the draft reaches the block: it is insulated.
    let heat = graph.port(node, "heat")?;
    graph.bind_zero_boundary(heat);
    let (property_receipts, parameter_sources) = rec.finish();
    Ok(LoweredGroupOutput {
        parts: vec![LoweredPartOutput {
            created_nodes: vec!["toy.block".to_owned()],
            property_receipts,
            parameter_sources,
        }],
        ..LoweredGroupOutput::default()
    })
}

#[test]
fn an_owner_group_lowers_its_part_whole_and_two_groups_cannot_share_one() {
    let mut cards = CardStore::new();
    let steel_hash = cards.insert_material(steel_card());
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("toy_group"))
        .unwrap();
    let block = catalog
        .declare(EntityDeclaration::part(root, "block"))
        .unwrap();
    let input = DraftAssemblyInput {
        name: "toy_group".to_owned(),
        root,
        catalog,
        reference_state: Some(ReferenceState::Unloaded),
        environment: DraftEnvironment::earth_lab_air(),
        time_plan: fixed_time_plan(1.0, 1.0),
        parts: vec![DraftPartDecl {
            name: "block".to_owned(),
            entity: block,
            kind: DraftPartKind::Solid,
            geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                lx: QtyAny::new(0.1, LENGTH),
                ly: QtyAny::new(0.05, LENGTH),
                lz: QtyAny::new(0.05, LENGTH),
            }),
            materials: vec![mat_ref(steel_hash)],
            physics: BTreeSet::from([PhysicsDomain::Thermal]),
            fidelity: policy_rungs(vec![FidelityRung::Lumped]),
            uncertainty: Vec::new(),
            initial: None,
            nuclear_data: None,
            gravcomp: None,
        }],
        joints: Vec::new(),
        gear_meshes: Vec::new(),
        interfaces: Vec::new(),
        sources: Vec::new(),
        controllers: Vec::new(),
        probes: Vec::new(),
    };
    let draft = DraftAssembly::admit(input, &base_scenario("toy_group")).unwrap();
    let first_part = |_: &DraftAssembly, _: &CardStore| {
        Ok(vec![GroupSelection {
            parts: vec![0],
            ..GroupSelection::default()
        }])
    };
    let mut registry = LoweringRegistry::with_kernel_defaults();
    registry.register_group("toy", first_part, toy_capacity);
    // Registering the name again replaces the group: two groups named `toy`
    // would both take the block, and the lowering would refuse.
    registry.register_group("toy", first_part, toy_capacity);

    let lowered = registry.lower(&draft, &cards).unwrap();
    // The group's node, and not the kernel default's (named after the part).
    assert!(lowered.node_map.contains_key("toy.block"));
    assert!(!lowered.node_map.contains_key("block"));
    let receipt = &lowered.receipt.components[0];
    assert_eq!(
        receipt.fidelity_rationale,
        "lowered whole by owner group 'toy'"
    );
    assert_eq!(receipt.created_nodes, ["toy.block"]);
    assert_eq!(receipt.property_receipts.len(), 2);
    assert_eq!(receipt.parameter_sources.len(), 3);

    // A second group takes the same part (and creates nothing).
    registry.register_group("other", first_part, |_, _| {
        Ok(LoweredGroupOutput {
            parts: vec![LoweredPartOutput::default()],
            ..LoweredGroupOutput::default()
        })
    });
    let Err(LoweringError::Invalid { item, detail }) = registry.lower(&draft, &cards) else {
        panic!("two groups took one part");
    };
    assert_eq!(item, "part:block");
    assert_eq!(detail, "selected by owner groups 'toy' and 'other'");
}

#[test]
fn one_d_field_thermal_conductance_lowers_observes_and_refuses_invalid() {
    let (mut cards, mut catalog) = (CardStore::new(), EntityCatalog::new());
    let ch = cards.insert_material(tim_paste_card());
    let root = catalog.declare(EntityDeclaration::assembly("s")).unwrap();
    let slab = catalog
        .declare(EntityDeclaration::part(root, "slab"))
        .unwrap();
    let sources = [("h", "a", 307.15), ("c", "b", 287.15)]
        .map(|(n, p, t)| {
            port_src(
                n,
                slab,
                p,
                TimeHistory::Constant(QtyAny::new(t, TEMPERATURE)),
            )
        })
        .into();
    let slab_part = DraftPartDecl {
        name: "slab".into(),
        entity: slab,
        kind: DraftPartKind::Solid,
        geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
            lx: QtyAny::new(0.02, LENGTH),
            ly: QtyAny::new(0.5, LENGTH),
            lz: QtyAny::new(0.5, LENGTH),
        }),
        materials: vec![mat_ref(ch)],
        physics: BTreeSet::from([PhysicsDomain::Thermal]),
        fidelity: policy_rungs(vec![FidelityRung::OneDField { cells: 1 }]),
        uncertainty: Vec::new(),
        initial: None,
        nuclear_data: None,
        gravcomp: None,
    };
    let mut input = empty_draft("s", root, catalog, vec![slab_part], sources);
    input.time_plan = fixed_time_plan(1.0, 0.1);
    let (reg, scen) = (LoweringRegistry::with_kernel_defaults(), base_scenario("s"));
    let mut lo = reg
        .lower(&DraftAssembly::admit(input.clone(), &scen).unwrap(), &cards)
        .unwrap();
    with_cx(&CancelGate::new(), |cx| lo.system.step(0.1, cx).unwrap());
    assert!(matches!(
        lo.observers[&slab](&lo.system),
        Some(fs_system::lowering::Observed::HeatRate(q)) if (q - 1000.0).abs() <= 1.0e-12
    ));
    let bad = |i| {
        reg.lower(&DraftAssembly::admit(i, &scen).unwrap(), &cards)
            .err()
            .unwrap()
            .to_string()
    };
    input.parts[0].fidelity = policy_rungs(vec![FidelityRung::OneDField { cells: 2 }]);
    assert!(bad(input.clone()).contains("cells: 2"));
    input.parts[0].fidelity = policy_rungs(vec![FidelityRung::OneDField { cells: 1 }]);
    input.parts[0].geometry = DraftGeometrySource::Primitive(PrimitiveShape::Cylinder {
        radius: QtyAny::new(0.1, LENGTH),
        height: QtyAny::new(0.02, LENGTH),
    });
    assert!(bad(input).contains("Cylinder"));
}

fn box_part(
    name: &str,
    entity: EntityId,
    kind: DraftPartKind,
    mat: ContentHash,
    phys: &[PhysicsDomain],
) -> DraftPartDecl {
    let q = QtyAny::new(0.1, LENGTH);
    DraftPartDecl {
        name: name.into(),
        entity,
        kind,
        geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
            lx: q,
            ly: q,
            lz: q,
        }),
        materials: vec![mat_ref(mat)],
        physics: phys.iter().copied().collect(),
        fidelity: policy_rungs(vec![FidelityRung::Lumped]),
        uncertainty: vec![],
        initial: None,
        nuclear_data: None,
        gravcomp: None,
    }
}

fn empty_draft(
    name: &str,
    root: EntityId,
    catalog: EntityCatalog,
    parts: Vec<DraftPartDecl>,
    sources: Vec<SourceDecl>,
) -> DraftAssemblyInput {
    DraftAssemblyInput {
        name: name.into(),
        root,
        catalog,
        reference_state: Some(ReferenceState::Assembled),
        environment: DraftEnvironment::earth_lab_air(),
        time_plan: fixed_time_plan(0.2, 0.01),
        parts,
        joints: vec![],
        gear_meshes: vec![],
        interfaces: vec![],
        sources,
        controllers: vec![],
        probes: vec![],
    }
}

fn port_src(n: &str, e: EntityId, p: &str, history: TimeHistory) -> SourceDecl {
    SourceDecl {
        name: n.into(),
        target: SourceTarget::Port {
            entity: e,
            port: p.into(),
        },
        history,
    }
}

fn one_joint_draft(kind: JointKind) -> (DraftAssemblyInput, CardStore) {
    let mut cards = CardStore::new();
    let material = cards.insert_material(steel_card());
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("joint"))
        .unwrap();
    let body = catalog
        .declare(EntityDeclaration::part(root, "body"))
        .unwrap();
    let mut part = box_part(
        "body",
        body,
        DraftPartKind::RigidBody,
        material,
        &[PhysicsDomain::Mechanics],
    );
    let mut initial = DraftInitialState {
        position: [QtyAny::new(0.0, LENGTH); 3],
        orientation: [1.0, 0.0, 0.0, 0.0],
        linear_velocity: [QtyAny::new(0.0, Dims([1, 0, -1, 0, 0, 0])); 3],
        angular_velocity: [QtyAny::new(0.0, FREQUENCY); 3],
        temperature: None,
        fission_power: None,
    };
    if kind == JointKind::Revolute {
        initial.angular_velocity[2].value = 1.0;
    } else {
        initial.position[0].value = 0.25;
        initial.linear_velocity[0].value = 1.0;
    }
    part.initial = Some(initial);
    let mut input = empty_draft("joint", root, catalog, vec![part], vec![]);
    input.environment.base.gravity = [QtyAny::new(0.0, Dims([1, 0, -2, 0, 0, 0])); 3];
    input.joints.push(JointDecl {
        name: "guide".to_owned(),
        parent: root,
        child: body,
        frame: FrameId(0),
        kind,
        axis: if kind == JointKind::Revolute {
            [0.0, 0.0, 3.0]
        } else {
            [1.0, 0.0, 0.0]
        },
        pitch: None,
        limits: None,
        damping: None,
        stiffness: (kind == JointKind::Fixed).then_some(QtyAny::new(80.0, STIFFNESS)),
        spring: None,
        rest: None,
        armature: None,
        frictionloss: None,
    });
    (input, cards)
}

#[test]
fn free_joints_coast_and_accelerate_from_declared_sources() {
    // G1: zero axial resistance means uniform motion, while a constant force
    // or torque produces the independent x = x0 + v0*t + a*t^2/2 solution.
    let registry = LoweringRegistry::with_kernel_defaults();
    let scenario = base_scenario("joint");
    for kind in [JointKind::Prismatic, JointKind::Revolute] {
        for acceleration in [0.0, 2.0] {
            let (mut input, cards) = one_joint_draft(kind);
            let (inertia, start, port, dims) = if kind == JointKind::Revolute {
                // Uniform 0.1 m cube, density 8000 kg/m^3, about its z axis.
                (
                    8.0 * (0.1_f64.powi(2) + 0.1_f64.powi(2)) / 12.0,
                    0.0,
                    "rotation",
                    TORSIONAL_STIFFNESS,
                )
            } else {
                (8.0, 0.25, "mechanics", FORCE)
            };
            if acceleration != 0.0 {
                input.sources.push(port_src(
                    "drive",
                    input.parts[0].entity,
                    port,
                    TimeHistory::Constant(QtyAny::new(inertia * acceleration, dims)),
                ));
            }
            let mut lowered = registry
                .lower(&DraftAssembly::admit(input, &scenario).unwrap(), &cards)
                .unwrap();
            let body = lowered.node_map["body"];
            let free = lowered.node_map["joint.guide.free"];
            with_cx(&CancelGate::new_clock_free(), |cx| {
                for _ in 0..10 {
                    let report = lowered.system.step(0.05, cx).unwrap();
                    let t = report.time_s;
                    let motion = lowered.system.state::<Motion>(body).unwrap();
                    assert!((motion.velocity_m_s - 1.0 - acceleration * t).abs() < 1e-12);
                    assert!(
                        (motion.position_m - start - t - 0.5 * acceleration * t * t).abs() < 1e-12
                    );
                }
            });
            assert_eq!(
                lowered
                    .system
                    .state::<SourceAccount>(free)
                    .unwrap()
                    .energy_in_j,
                0.0,
            );
            assert!(lowered.system.ledger().energy_residual_j().abs() < 1e-12);
        }
    }
}

#[test]
fn joint_units_limits_and_incompatible_prismatic_axes_refuse_by_name() {
    let scenario = base_scenario("joint");
    let registry = LoweringRegistry::with_kernel_defaults();
    let lower_error = |input, cards: &CardStore| {
        registry
            .lower(&DraftAssembly::admit(input, &scenario).unwrap(), cards)
            .err()
            .expect("unsupported joint declaration must refuse")
            .to_string()
    };
    for kind in [JointKind::Prismatic, JointKind::Revolute, JointKind::Fixed] {
        let (input, cards) = one_joint_draft(kind);
        for field in ["stiffness", "damping"] {
            for value in [0.0, 1.0] {
                // Fixed joints separately require a positive stiffness.
                if kind == JointKind::Fixed && field == "stiffness" && value == 0.0 {
                    continue;
                }
                let mut bad = input.clone();
                let quantity = Some(QtyAny::new(value, POWER));
                if field == "stiffness" {
                    bad.joints[0].stiffness = quantity;
                } else {
                    bad.joints[0].damping = quantity;
                }
                let error = lower_error(bad, &cards);
                assert!(
                    error.contains("joint:guide")
                        && error.contains(field)
                        && error.contains("dimensions"),
                    "{error}",
                );
            }
        }
        if kind != JointKind::Fixed {
            let mut limited = input;
            let dims = if kind == JointKind::Prismatic {
                LENGTH
            } else {
                Dims::NONE
            };
            limited.joints[0].limits = Some(JointLimits {
                lower: QtyAny::new(-1.0, dims),
                upper: QtyAny::new(1.0, dims),
            });
            let error = lower_error(limited, &cards);
            assert!(
                error.contains("joint:guide") && error.contains("travel limits"),
                "{error}",
            );
        }
    }

    let (mut input, cards) = one_joint_draft(JointKind::Prismatic);
    let mut second = input.joints[0].clone();
    second.name = "second".to_owned();
    input.joints.push(second);
    for axis in [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]] {
        // Gravity is zero: comparing only g . n would admit these two distinct
        // signed coordinates on the same scalar body.
        input.joints[1].axis = axis;
        let error = lower_error(input.clone(), &cards);
        assert!(
            error.contains("joint:guide") && error.contains("second") && error.contains("axis"),
            "{error}",
        );
    }
    input.joints[1].axis = [4.0, 0.0, 0.0];
    let mut lowered = registry
        .lower(&DraftAssembly::admit(input, &scenario).unwrap(), &cards)
        .unwrap();
    with_cx(&CancelGate::new_clock_free(), |cx| {
        lowered.system.step(0.1, cx).unwrap()
    });
    let motion = lowered
        .system
        .state::<Motion>(lowered.node_map["body"])
        .unwrap();
    assert!((motion.position_m - 0.35).abs() < 1e-14);
}

#[test]
fn fixed_joint_damping_acts_on_its_compliant_tie() {
    // G1: independent first-step solution of m v' + c v + k x = 0
    // under implicit midpoint, with the joint spring initially unstrained.
    let (mut input, cards) = one_joint_draft(JointKind::Fixed);
    input.joints[0].damping = Some(QtyAny::new(16.0, DAMPING));
    let scenario = base_scenario("joint");
    let mut lowered = LoweringRegistry::with_kernel_defaults()
        .lower(&DraftAssembly::admit(input, &scenario).unwrap(), &cards)
        .unwrap();
    let (dt, mass, k, c) = (0.01, 8.0, 80.0, 16.0);
    let mean = 1.0 / (1.0 + c * dt / (2.0 * mass) + k * dt * dt / (4.0 * mass));
    with_cx(&CancelGate::new_clock_free(), |cx| {
        lowered.system.step(dt, cx).unwrap()
    });
    let motion = lowered
        .system
        .state::<Motion>(lowered.node_map["body"])
        .unwrap();
    assert!((motion.velocity_m_s - (2.0 * mean - 1.0)).abs() < 1e-13);
    assert!((motion.position_m - (0.25 + dt * mean)).abs() < 1e-13);
    assert!(lowered.node_map.contains_key("joint.guide.tie"));
    assert!(lowered.node_map.contains_key("joint.guide.damper"));
    assert!(lowered.system.ledger().energy_residual_j().abs() < 1e-12);
}

#[test]
fn lumped_initial_state_propagates_and_refuses_off_axis() {
    use PhysicsDomain as P;
    let (vel, q) = (Dims([1, 0, -1, 0, 0, 0]), QtyAny::new);
    let (mut cards, mut cat) = (CardStore::new(), EntityCatalog::new());
    let steel = cards.insert_material(steel_card());
    let root = cat.declare(EntityDeclaration::assembly("init")).unwrap();
    let body = cat.declare(EntityDeclaration::part(root, "body")).unwrap();
    let solid = cat.declare(EntityDeclaration::part(root, "solid")).unwrap();
    let mut ib = DraftInitialState {
        position: [q(0.25, LENGTH), q(0.0, LENGTH), q(0.0, LENGTH)],
        orientation: [1.0, 0.0, 0.0, 0.0],
        linear_velocity: [q(1.5, vel), q(0.0, vel), q(0.0, vel)],
        angular_velocity: [q(0.0, FREQUENCY); 3],
        temperature: Some(q(340.0, TEMPERATURE)),
        fission_power: None,
    };
    let is = DraftInitialState {
        position: [q(0.0, LENGTH); 3],
        linear_velocity: [q(0.0, vel); 3],
        temperature: Some(q(365.0, TEMPERATURE)),
        ..ib.clone()
    };
    let mut bp = box_part(
        "body",
        body,
        DraftPartKind::RigidBody,
        steel,
        &[P::Mechanics, P::Thermal],
    );
    bp.initial = Some(ib.clone());
    let mut sp = box_part("solid", solid, DraftPartKind::Solid, steel, &[P::Thermal]);
    sp.initial = Some(is);
    let c0 = |d| TimeHistory::Constant(q(0.0, d));
    let srcs = vec![
        port_src("f0", body, "mechanics", c0(FORCE)),
        port_src("q0", body, "thermal", c0(POWER)),
        port_src("q1", solid, "thermal", c0(POWER)),
    ];
    let mut inp = empty_draft("init", root, cat, vec![bp, sp], srcs);
    let reg = LoweringRegistry::with_kernel_defaults();
    let scen = base_scenario("init");
    let go = |i| reg.lower(&DraftAssembly::admit(i, &scen).unwrap(), &cards);
    let tmp =
        |l: &fs_system::LoweredSystem, k: &str| *l.system.state::<f64>(l.node_map[k]).unwrap();
    let mut lo = go(inp.clone()).unwrap();
    let m0 = *lo
        .system
        .state::<Motion>(lo.node_map["body.mechanics"])
        .unwrap();
    assert!((m0.position_m - 0.25).abs() <= 1e-15 && (m0.velocity_m_s - 1.5).abs() <= 1e-15);
    assert!((tmp(&lo, "body.thermal") - 340.0).abs() <= 1e-15);
    assert!((tmp(&lo, "solid") - 365.0).abs() <= 1e-15);
    with_cx(&CancelGate::new(), |cx| lo.system.step(0.1, cx).unwrap());
    let m1 = *lo
        .system
        .state::<Motion>(lo.node_map["body.mechanics"])
        .unwrap();
    assert!((m1.position_m - 0.40).abs() <= 1e-14 && (m1.velocity_m_s - 1.5).abs() <= 1e-14);
    let mut check_bad = |ax: &str, val: &str, edit: fn(&mut DraftInitialState)| {
        let mut bi = ib.clone();
        edit(&mut bi);
        inp.parts[0].initial = Some(bi);
        let msg = go(inp.clone()).err().unwrap().to_string();
        assert!(msg.contains(ax) && msg.contains(val), "{msg}");
    };
    check_bad("initial.linear_velocity[1]", "0.75", |i| {
        i.linear_velocity[1].value = 0.75;
    });
    check_bad("initial.position[2]", "0.1", |i| i.position[2].value = 0.1);
    check_bad("initial.angular_velocity[0]", "2", |i| {
        i.angular_velocity[0].value = 2.0;
    });
    check_bad("initial.orientation", "0.707", |i| {
        let r = core::f64::consts::FRAC_1_SQRT_2;
        i.orientation = [r, r, 0.0, 0.0];
    });
    ib.temperature = None;
    inp.parts[0].initial = Some(ib);
    assert!((tmp(&go(inp).unwrap(), "body.thermal") - 293.15).abs() <= 1e-12);
}

/// The PID position servo of the two tests below: kp [N/m], ki [N/(m s)], kd [N s/m] and the
/// setpoint [m], sampled at 16 Hz, holding a free body against a constant push [N].
const SERVO: [f64; 4] = [72.0, 36.0, 38.4, 0.05];
const SERVO_PUSH_N: f64 = -12.0;

/// A free 8 kg steel box (a 0.1 m cube at 8000 kg/m^3) under the servo [`SERVO`], with a
/// thermal solid `warm` beside it; returns the warm solid's entity too.
fn servo_draft() -> (CardStore, DraftAssemblyInput, EntityId) {
    let ([kp, ki, kd, r], q) = (SERVO, QtyAny::new);
    let (mut cards, mut cat) = (CardStore::new(), EntityCatalog::new());
    let steel = cards.insert_material(steel_card());
    let root = cat.declare(EntityDeclaration::assembly("servo")).unwrap();
    let body = cat.declare(EntityDeclaration::part(root, "body")).unwrap();
    let warm = cat.declare(EntityDeclaration::part(root, "warm")).unwrap();
    let (mech, heat) = ([PhysicsDomain::Mechanics], [PhysicsDomain::Thermal]);
    let parts = vec![
        box_part("body", body, DraftPartKind::RigidBody, steel, &mech),
        box_part("warm", warm, DraftPartKind::Solid, steel, &heat),
    ];
    let (push, still) = (q(SERVO_PUSH_N, FORCE), q(0.0, POWER));
    let srcs = vec![
        port_src("push", body, "mechanics", TimeHistory::Constant(push)),
        port_src("q0", warm, "thermal", TimeHistory::Constant(still)),
    ];
    let mut inp = empty_draft("servo", root, cat, parts, srcs);
    inp.controllers.push(ControllerDecl {
        name: "servo".to_owned(),
        sensor_ports: vec![(body, "position".to_owned())],
        actuator_port: (body, "mechanics".to_owned()),
        sample_rate: q(16.0, FREQUENCY),
        law: ControllerLaw::Pid {
            kp: q(kp, STIFFNESS),
            ki: q(ki, Dims([0, 1, -3, 0, 0, 0])),
            kd: q(kd, DAMPING),
            setpoint: q(r, LENGTH),
        },
    });
    (cards, inp, warm)
}

#[test]
fn a_declared_pid_servo_holds_a_pushed_body_at_its_setpoint() {
    let ([kp, ki, kd, r], (m, t, dt)) = (SERVO, (8.0, 1.0 / 16.0, 1.0 / 64.0));
    let (cards, inp, _) = servo_draft();
    let draft = DraftAssembly::admit(inp, &base_scenario("servo")).unwrap();
    let mut lo = LoweringRegistry::with_kernel_defaults()
        .lower(&draft, &cards)
        .unwrap();
    let rows = &lo.receipt.sources;
    let row = rows.iter().find(|s| s.source_name == "controller:servo");
    let nodes = row.map(|s| s.created_nodes.clone()).unwrap_or_default();
    assert_eq!(nodes, ["controller.servo", "controller.servo.drive"]);

    // The same discrete loop written out: at each sample the error, its sum and its last
    // value give the command, held over four midpoint steps of the free body.
    let (gate, node) = (CancelGate::new(), lo.node_map["body"]);
    let (mut x, mut v, mut sum, mut e_prev, mut worst) = (0.0_f64, 0.0_f64, 0.0, 0.0, 0.0_f64);
    for _ in 0..192 {
        let e = r - x;
        sum += e;
        let u = kp * e + ki * t * sum + kd * (e - e_prev) / t;
        e_prev = e;
        for _ in 0..4 {
            let v1 = v + (u + SERVO_PUSH_N) * dt / m;
            x += 0.5 * (v + v1) * dt;
            v = v1;
            with_cx(&gate, |cx| lo.system.step(dt, cx).unwrap());
            let got = *lo.system.state::<Motion>(node).unwrap();
            worst = worst.max((got.position_m - x).abs().max((got.velocity_m_s - v).abs()));
        }
    }
    assert!(worst <= 1e-12, "{worst:e}");
    // 12 s on, the integral term holds the push: the body sits at its setpoint.
    assert!((x - r).abs() <= 1e-4 && v.abs() <= 1e-4, "{x} {v}");
}

#[test]
fn a_declared_lookup_controller_samples_a_nonlinear_force_law_and_replays() {
    let (cards, mut inp, _) = servo_draft();
    inp.controllers[0].law = ControllerLaw::LookupTable {
        breakpoints: [(-1.0, 36.0), (0.0, 20.0), (0.02, 16.0), (1.0, -32.0)]
            .into_iter()
            .map(|(x, y)| (QtyAny::new(x, LENGTH), QtyAny::new(y, FORCE)))
            .collect(),
    };
    let draft = DraftAssembly::admit(inp, &base_scenario("servo")).unwrap();
    let mut lo = LoweringRegistry::with_kernel_defaults()
        .lower(&draft, &cards)
        .unwrap();
    let row = lo
        .receipt
        .sources
        .iter()
        .find(|s| s.source_name == "controller:servo")
        .unwrap();
    assert_eq!(
        row.created_nodes,
        [
            "controller.servo",
            "controller.servo.lookup",
            "controller.servo.drive"
        ]
    );
    assert_eq!(row.parameter_sources.len(), 9);
    for side in ["input", "output"] {
        for index in 0..4 {
            assert!(
                row.parameter_sources
                    .iter()
                    .any(|p| p.parameter == format!("breakpoint_{index}_{side}"))
            );
        }
    }
    let (body, controller, drive) = (
        lo.node_map["body"],
        lo.node_map["controller.servo"],
        lo.node_map["controller.servo.drive"],
    );
    let start = lo.system.checkpoint().unwrap();
    let (dt, mut x, mut v, mut work, mut crossed) = (1.0 / 64.0, 0.0, 0.0, 0.0, false);
    for _ in 0..32 {
        // Independently stated force law, evaluated only every four physics steps.
        let force = if x < 0.0 {
            20.0 - 16.0 * x
        } else if x < 0.02 {
            20.0 - 200.0 * x
        } else {
            crossed = true;
            16.0 - 48.0 * (x - 0.02) / 0.98
        };
        for _ in 0..4 {
            let next_v = v + (force + SERVO_PUSH_N) * dt / 8.0;
            let dx = (v + next_v) * 0.5 * dt;
            x += dx;
            v = next_v;
            work -= force * dx;
            with_cx(&CancelGate::new_clock_free(), |cx| {
                lo.system.step(dt, cx).unwrap()
            });
            let got = lo.system.state::<Motion>(body).unwrap();
            assert!((got.position_m - x).abs() < 1.0e-11);
            assert!((got.velocity_m_s - v).abs() < 1.0e-11);
        }
    }
    assert!(
        crossed,
        "the trajectory must exercise both positive-position segments"
    );
    assert!((lo.system.state::<SourceAccount>(drive).unwrap().energy_in_j - work).abs() < 1.0e-10);
    assert_eq!(
        lo.system
            .state::<ControllerState>(controller)
            .unwrap()
            .samples(),
        32
    );
    let end = lo.system.checkpoint().unwrap();
    lo.system.restore(&start).unwrap();
    for _ in 0..128 {
        with_cx(&CancelGate::new_clock_free(), |cx| {
            lo.system.step(dt, cx).unwrap()
        });
    }
    assert_eq!(lo.system.state::<Motion>(body), end.state::<Motion>(body));
    assert_eq!(
        lo.system.state::<ControllerState>(controller),
        end.state::<ControllerState>(controller)
    );
    assert_eq!(
        lo.system.state::<SourceAccount>(drive),
        end.state::<SourceAccount>(drive)
    );
}

#[test]
fn a_lookup_controller_holds_heat_until_its_sample_and_clips_cooling() {
    let (cards, mut inp, warm) = servo_draft();
    let t0 = inp.environment.base.ambient_temperature.value;
    inp.controllers[0].sensor_ports = vec![(warm, "temperature".to_owned())];
    inp.controllers[0].actuator_port = (warm, "thermal".to_owned());
    inp.controllers[0].law = ControllerLaw::LookupTable {
        breakpoints: [
            (200.0, 100_000.0),
            (t0, 100_000.0),
            (t0 + 1.0, 0.0),
            (600.0, -200_000.0),
        ]
        .into_iter()
        .map(|(x, y)| (QtyAny::new(x, TEMPERATURE), QtyAny::new(y, POWER)))
        .collect(),
    };
    let draft = DraftAssembly::admit(inp, &base_scenario("servo")).unwrap();
    let mut lo = LoweringRegistry::with_kernel_defaults()
        .lower(&draft, &cards)
        .unwrap();
    let capacity = lo
        .receipt
        .components
        .iter()
        .find(|c| c.part_name == "warm")
        .unwrap()
        .parameter_sources
        .iter()
        .find(|p| p.parameter == "heat_capacity")
        .unwrap()
        .value;
    let (body, dt) = (lo.node_map["warm"], 1.0 / 64.0);
    let (mut temperature, mut work) = (t0, 0.0);
    for sample in 0..4 {
        // The first sample holds 100 kW for a whole period, overshooting by
        // 0.5625 K. Later samples request cooling; the heater's limiter holds 0 W.
        let power = if sample == 0 { 100_000.0 } else { 0.0 };
        for _ in 0..4 {
            temperature += power * dt / capacity;
            work += power * dt;
            with_cx(&CancelGate::new_clock_free(), |cx| {
                lo.system.step(dt, cx).unwrap()
            });
            assert!((lo.system.state::<f64>(body).unwrap() - temperature).abs() < 1.0e-10);
        }
    }
    assert!(temperature > t0 + 1.0);
    let source = lo
        .system
        .state::<SourceAccount>(lo.node_map["controller.servo.drive"])
        .unwrap();
    assert!((source.energy_in_j + work).abs() < 1.0e-9);
}

#[test]
fn a_lookup_domain_exit_refuses_only_at_sampling_and_preserves_all_state() {
    let (cards, mut inp, _) = servo_draft();
    inp.controllers[0].law = ControllerLaw::LookupTable {
        breakpoints: [(0.0, 16.0), (0.001, 16.0)]
            .into_iter()
            .map(|(x, y)| (QtyAny::new(x, LENGTH), QtyAny::new(y, FORCE)))
            .collect(),
    };
    let draft = DraftAssembly::admit(inp, &base_scenario("servo")).unwrap();
    let mut lo = LoweringRegistry::with_kernel_defaults()
        .lower(&draft, &cards)
        .unwrap();
    let dt = 1.0 / 64.0;
    for _ in 0..8 {
        with_cx(&CancelGate::new_clock_free(), |cx| {
            lo.system.step(dt, cx).unwrap()
        });
    }
    let body = lo.node_map["body"];
    assert!(lo.system.state::<Motion>(body).unwrap().position_m > 0.001);
    let before = lo.system.checkpoint().unwrap();
    let energy_before = lo.system.ledger().energy_residual_j();
    let error = with_cx(&CancelGate::new_clock_free(), |cx| lo.system.step(dt, cx)).unwrap_err();
    assert!(error.to_string().contains("lookup"), "{error}");
    assert!(
        error.to_string().contains("outside authored interval"),
        "{error}"
    );
    assert_eq!(lo.system.time_s(), 0.125);
    assert_eq!(lo.system.steps(), 8);
    assert_eq!(
        lo.system.state::<Motion>(body),
        before.state::<Motion>(body)
    );
    let controller = lo.node_map["controller.servo"];
    assert_eq!(
        lo.system.state::<ControllerState>(controller),
        before.state::<ControllerState>(controller)
    );
    let drive = lo.node_map["controller.servo.drive"];
    assert_eq!(
        lo.system.state::<SourceAccount>(drive),
        before.state::<SourceAccount>(drive)
    );
    assert_eq!(lo.system.ledger().energy_residual_j(), energy_before);
}

#[test]
fn a_controller_that_cannot_lower_refuses_by_name() {
    type Edit = fn(&mut DraftAssemblyInput);
    let (cards, inp, warm) = servo_draft();
    let (reg, scen) = (
        LoweringRegistry::with_kernel_defaults(),
        base_scenario("servo"),
    );
    let cases: [(&str, Edit); 6] = [
        ("breakpoint 0 input has dimensions", |i| {
            let (a, b) = (QtyAny::new(0.0, TIME), QtyAny::new(1.0, TIME));
            let (fa, fb) = (QtyAny::new(0.0, FORCE), QtyAny::new(1.0, FORCE));
            let breakpoints = vec![(a, fa), (b, fb)];
            i.controllers[0].law = ControllerLaw::LookupTable { breakpoints };
        }),
        ("breakpoint 0 output has dimensions", |i| {
            let breakpoints = [(0.0, 0.0), (1.0, 1.0)]
                .into_iter()
                .map(|(x, y)| (QtyAny::new(x, LENGTH), QtyAny::new(y, POWER)))
                .collect();
            i.controllers[0].law = ControllerLaw::LookupTable { breakpoints };
        }),
        ("card-backed", |i| {
            let (law_card, params) = (hash_bytes(b"servo law"), vec![]);
            i.controllers[0].law = ControllerLaw::CardBacked { law_card, params };
        }),
        ("one sensor, not 2", |i| {
            let s = i.controllers[0].sensor_ports[0].clone();
            i.controllers[0].sensor_ports.push(s);
        }),
        ("sensor 'acceleration'", |i| {
            i.controllers[0].sensor_ports[0].1 = "acceleration".to_owned();
        }),
        ("kp has dimensions [0, 1, -1, 0, 0, 0]", |i| {
            if let ControllerLaw::Pid { kp, .. } = &mut i.controllers[0].law {
                kp.dims = DAMPING;
            }
        }),
    ];
    let mut heat = inp.clone();
    heat.controllers[0].actuator_port = (warm, "thermal".to_owned());
    let mut refusals = vec![("need [1, 1, -3, 0, 0, 0]", heat)];
    for (want, edit) in cases {
        let mut i = inp.clone();
        edit(&mut i);
        refusals.push((want, i));
    }
    for (want, i) in refusals {
        let draft = DraftAssembly::admit(i, &scen).unwrap();
        let error = reg.lower(&draft, &cards).err();
        let named = matches!(&error, Some(LoweringError::Invalid { item, detail })
            if item == "controller:servo" && detail.contains(want));
        assert!(named, "{want}: {error:?}");
    }
}

/// A PI thermostat [W/K, W/(K s)] on the thermal solid `warm` of [`servo_draft`], which
/// loses no heat, raising it 5 K from ambient through a heater behind a limiter at 0.
/// The pushed body beside it shares no port with `warm`.
const THERMOSTAT: [f64; 3] = [8000.0, 16000.0, 5.0];

#[test]
fn a_declared_thermostat_heats_through_a_limiter_and_never_cools() {
    let ([kp, ki, rise], (t, dt), q) = (THERMOSTAT, (1.0 / 16.0, 1.0 / 64.0), QtyAny::new);
    let (cards, mut inp, warm) = servo_draft();
    let t0 = inp.environment.base.ambient_temperature.value;
    let r = t0 + rise;
    inp.controllers[0] = ControllerDecl {
        name: "thermostat".to_owned(),
        sensor_ports: vec![(warm, "temperature".to_owned())],
        actuator_port: (warm, "thermal".to_owned()),
        sample_rate: q(16.0, FREQUENCY),
        law: ControllerLaw::Pid {
            kp: q(kp, Dims([2, 1, -3, -1, 0, 0])),
            ki: q(ki, Dims([2, 1, -4, -1, 0, 0])),
            kd: q(0.0, Dims([2, 1, -2, -1, 0, 0])),
            setpoint: q(r, TEMPERATURE),
        },
    };
    let draft = DraftAssembly::admit(inp, &base_scenario("servo")).unwrap();
    let mut lo = LoweringRegistry::with_kernel_defaults()
        .lower(&draft, &cards)
        .unwrap();
    let row = lo
        .receipt
        .sources
        .iter()
        .find(|s| s.source_name == "controller:thermostat");
    let names = [
        "controller.thermostat",
        "controller.thermostat.limit",
        "controller.thermostat.drive",
    ];
    assert_eq!(row.unwrap().created_nodes, names);
    let part = lo
        .receipt
        .components
        .iter()
        .find(|c| c.part_name == "warm")
        .unwrap();
    let c = part
        .parameter_sources
        .iter()
        .find(|p| p.parameter == "heat_capacity")
        .unwrap()
        .value;

    // The loop written out: the heater takes max(u, 0) and the solid stores all of it.
    let (gate, node) = (CancelGate::new(), lo.node_map["warm"]);
    let (mut temp, mut sum, mut worst, mut work, mut cut) = (t0, 0.0, 0.0_f64, 0.0, 0);
    let mut last = t0;
    for _ in 0..96 {
        let e = r - temp;
        sum += e;
        let u: f64 = kp * e + ki * t * sum;
        cut += usize::from(u < 0.0);
        for _ in 0..4 {
            temp += u.max(0.0) * dt / c;
            work += u.max(0.0) * dt;
            with_cx(&gate, |cx| lo.system.step(dt, cx).unwrap());
            let got = *lo.system.state::<f64>(node).unwrap();
            assert!(got >= last, "the solid cooled: {last} K -> {got} K");
            (worst, last) = (worst.max((got - temp).abs()), got);
        }
    }
    assert!(worst <= 1e-10, "{worst:e} K");
    // It overshoots, the law then asks for cooling, and the heater rests at 0 W.
    assert!(cut > 0 && last > r + 0.1, "{cut} {last} {r}");
    assert!(
        (c * (last - t0) - work).abs() <= 1e-9 * work,
        "{} J {work} J",
        c * (last - t0)
    );
}

#[test]
fn moving_driven_body_and_load_line_graph_helpers() {
    let (vel, q) = (Dims([1, 0, -1, 0, 0, 0]), QtyAny::new);
    let (mut cards, mut cat) = (CardStore::new(), EntityCatalog::new());
    let steel = cards.insert_material(steel_card());
    let mut fc = ClaimSet::new();
    fc.insert_claim(scalar_claim("k", 1.0, Dims::NONE, "fixture"))
        .unwrap();
    let fcard = cards
        .insert_interface("toy-slider", interface_card(fc, "dry"))
        .unwrap();
    let root = cat.declare(EntityDeclaration::assembly("belt")).unwrap();
    let blk = cat.declare(EntityDeclaration::part(root, "block")).unwrap();
    let blt = cat.declare(EntityDeclaration::part(root, "belt")).unwrap();
    let sa = cat.declare(EntityDeclaration::surface(blk, "sa")).unwrap();
    let sb = cat.declare(EntityDeclaration::surface(blt, "sb")).unwrap();
    let pair = InterfacePair::ordered(sa, sb);
    let cid = cat
        .declare(EntityDeclaration::interface(root, "c", pair))
        .unwrap();
    let knots = vec![(q(0.0, TIME), q(0.0, vel)), (q(0.1, TIME), q(0.2, vel))];
    let src = port_src(
        "bv",
        blt,
        "mechanics",
        TimeHistory::PiecewiseLinear { knots },
    );
    let m = &[PhysicsDomain::Mechanics][..];
    let parts = vec![
        box_part("block", blk, DraftPartKind::RigidBody, steel, m),
        box_part("belt", blt, DraftPartKind::DrivenBody, steel, m),
    ];
    let mut inp = empty_draft("belt", root, cat, parts, vec![src]);
    inp.interfaces.push(DraftInterfaceDecl {
        name: "c".into(),
        entity: cid,
        feature_a: sa,
        feature_b: sb,
        kind: DraftInterfaceKind::MechanicalContact {
            law_card: fcard,
            third_body: None,
            state: vec![],
        },
    });
    let mut reg = LoweringRegistry::with_kernel_defaults();
    let key = InterfaceLoweringKey::new(InterfaceKindTag::MechanicalContact, "toy-slider");
    reg.register_interface(key, |ctx, g| {
        let sl = Slider::new(100.0, 0.5, 0.3).unwrap().told(SliderEnd::B);
        let n = g.add_on_line("s", Some(ctx.interface.entity), sl, Slip::stuck())?;
        let c = &ctx.draft.input().catalog;
        let (fa, fb) = (ctx.interface.feature_a, ctx.interface.feature_b);
        let pa = g.resolve_entity_port(c, fa, "mechanics").unwrap();
        let pb = g.resolve_entity_port(c, fb, "mechanics").unwrap();
        let sp = g.resolve_entity_port(c, fb, "span").unwrap();
        g.attach_common_flow(pa, g.port(n, "a")?, 1.0);
        g.attach_common_flow(pb, g.port(n, "b")?, 1.0);
        g.connect_signal(sp, g.port(n, "span_b")?)?;
        let hp = g.port(n, "heat")?;
        let amb = Some(heat_sink("amb", 300.0).unwrap());
        g.add_heat_route(hp, vec![], amb, RouteTemperature::Fixed(300.0));
        let mut r = ProvenanceRecorder::default();
        r.record_declared_field("normal_force", 10.0, FORCE, "toy", "n");
        let (property_receipts, parameter_sources) = r.finish();
        Ok(LoweredInterfaceOutput {
            created_nodes: vec!["s".into()],
            property_receipts,
            parameter_sources,
        })
    });
    let scen = base_scenario("belt");
    let go = |i| reg.lower(&DraftAssembly::admit(i, &scen).unwrap(), &cards);
    let err = |i| go(i).err().unwrap().to_string();
    let mut lo = go(inp.clone()).unwrap();
    assert!(lo.receipt.sources.len() == 1 && lo.part_ports.contains_key(&(blt, "span".into())));
    with_cx(&CancelGate::new(), |cx| lo.system.step(0.01, cx).unwrap());
    let bm = lo.system.state::<Motion>(lo.node_map["block"]).unwrap();
    assert!((bm.velocity_m_s - 0.02).abs() <= 1e-12, "stuck: {bm:?}");
    let mut bad = inp.clone();
    bad.sources[0].history = TimeHistory::Constant(q(5.0, FORCE));
    assert!(err(bad).contains("velocity source"));
    let mut dup = inp.sources[0].clone();
    dup.name = "bv2".into();
    inp.sources.push(dup);
    assert!(err(inp).contains("at most one"));
}

#[test]
fn part_surface_is_not_ground_and_non_thermal_contact_refuses() {
    use {DraftPartKind as K, EntityDeclaration as E, PhysicsDomain as P};
    let (mut cards, mut cat) = (CardStore::new(), EntityCatalog::new());
    let steel = cards.insert_material(steel_card());
    let mut tc = ClaimSet::new();
    let cl = scalar_claim("thermal_conductance", 5.0, CONDUCTANCE, "tc");
    tc.insert_claim(cl).unwrap();
    let card = interface_card(tc, "dry");
    let tcard = cards.insert_interface("thermal-conductance", card).unwrap();
    let root = cat.declare(E::assembly("g")).unwrap();
    let hot = cat.declare(E::part(root, "hot")).unwrap();
    let cold = cat.declare(E::part(root, "cold")).unwrap();
    let sh = cat.declare(E::surface(hot, "sh")).unwrap();
    let sc = cat.declare(E::surface(cold, "sc")).unwrap();
    let pair = InterfacePair::ordered(sh, sc);
    let cid = cat.declare(E::interface(root, "lk", pair)).unwrap();
    let parts = vec![
        box_part("hot", hot, K::Solid, steel, &[P::Thermal]),
        box_part("cold", cold, K::RigidBody, steel, &[P::Mechanics]),
    ];
    let mut inp = empty_draft("g", root, cat, parts, vec![]);
    let kind = DraftInterfaceKind::ThermalContact {
        law_card: tcard,
        third_body: None,
        state: vec![],
    };
    inp.interfaces.push(DraftInterfaceDecl {
        name: "lk".into(),
        entity: cid,
        feature_a: sh,
        feature_b: sc,
        kind,
    });
    let draft = DraftAssembly::admit(inp, &base_scenario("g")).unwrap();
    let err = LoweringRegistry::with_kernel_defaults()
        .lower(&draft, &cards)
        .err()
        .expect("must not ground");
    assert!(matches!(err, LoweringError::MissingPort { ref port, .. } if port == "thermal"));
}

/// A steel pinion and wheel (`z1`, `z2` teeth, module 2 mm, face 15 mm) on an
/// involute mesh whose card states `mesh_stiffness` in `mesh_dims`; the pinion
/// starts at `w0` about z and the wheel at rest.
fn two_gear_draft(z: [u32; 2], k: f64, mesh_dims: Dims, w0: f64) -> (DraftAssembly, CardStore) {
    let mut cards = CardStore::new();
    let steel = cards.insert_material(steel_card());
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(scalar_claim("mesh_stiffness", k, mesh_dims, "test-mesh-k"))
        .unwrap();
    let mesh_card = cards
        .insert_interface("involute-gear-mesh", interface_card(claims, "oil-film"))
        .unwrap();
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("gear_pair"))
        .unwrap();
    let ids =
        ["pinion", "wheel"].map(|n| catalog.declare(EntityDeclaration::part(root, n)).unwrap());
    let q = QtyAny::new;
    let vel = Dims([1, 0, -1, 0, 0, 0]);
    let part = |i: usize, bore: f64, w: f64| DraftPartDecl {
        name: ["pinion", "wheel"][i].to_owned(),
        entity: ids[i],
        kind: DraftPartKind::RigidBody,
        geometry: DraftGeometrySource::Gear(GearGenerator {
            teeth: z[i],
            module: q(0.002, LENGTH),
            face_width: q(0.015, LENGTH),
            pressure_angle: QtyAny::dimensionless(20.0_f64.to_radians()),
            profile_shift: 0.0,
            bore_radius: q(bore, LENGTH),
            tip_relief: None,
            tip_relief_start: None,
            profile_crowning: None,
        }),
        materials: vec![mat_ref(steel)],
        physics: BTreeSet::from([PhysicsDomain::Mechanics]),
        fidelity: policy_rungs(vec![FidelityRung::Lumped]),
        uncertainty: Vec::new(),
        initial: Some(DraftInitialState {
            position: [q(0.0, LENGTH); 3],
            orientation: [1.0, 0.0, 0.0, 0.0],
            linear_velocity: [q(0.0, vel); 3],
            angular_velocity: [q(0.0, FREQUENCY), q(0.0, FREQUENCY), q(w, FREQUENCY)],
            temperature: None,
            fission_power: None,
        }),
        nuclear_data: None,
        gravcomp: None,
    };
    let input = DraftAssemblyInput {
        name: "gear_pair".to_owned(),
        root,
        catalog,
        reference_state: Some(ReferenceState::Unloaded),
        environment: DraftEnvironment::earth_lab_air(),
        time_plan: fixed_time_plan(0.2, 1.0e-4),
        parts: vec![part(0, 0.004, w0), part(1, 0.006, 0.0)],
        joints: Vec::new(),
        gear_meshes: vec![GearMeshDecl {
            name: "m".to_owned(),
            driver: ids[0],
            driven: ids[1],
            teeth_driver: z[0],
            teeth_driven: z[1],
            pressure_angle: QtyAny::dimensionless(20.0_f64.to_radians()),
            center_distance: q(0.001 * f64::from(z[0] + z[1]), LENGTH),
            backlash: None,
            mesh_card: Some(mesh_card),
        }],
        interfaces: Vec::new(),
        sources: Vec::new(),
        controllers: Vec::new(),
        probes: Vec::new(),
    };
    let draft = DraftAssembly::admit(input, &base_scenario("gear_pair")).unwrap();
    (draft, cards)
}

/// Bead 3gc12.11.16: the wheel of an involute mesh turns at `-z1 / z2` of the
/// pinion's speed. A 20-tooth pinion at 10 rad/s drives a 40-tooth wheel at
/// rest through the mesh spring `k`, referred to the pinion's shaft. Oracle,
/// independent of the kernel: the implicit-midpoint recurrence of
/// `[w1, w2, e]` with `I1 w1' = k e`, `I2 w2' = (z2 / z1) k e` and
/// `e' = -w1 - (z2 / z1) w2`, `I = rho V (r_pitch^2 + r_bore^2) / 2` from each
/// gear's declared sides and the card's density; and the invariant
/// `(z2 / z1) I1 w1 - I2 w2` the teeth conserve, over 2000 steps of 0.1 ms.
/// While the wheel joined the spring at `ratio` instead of `1 / ratio`, it
/// took `z1 / z2` of the pinion's torque and the invariant was
/// `(z1 / z2) I1 w1 - I2 w2`.
#[test]
#[allow(clippy::needless_range_loop)]
fn an_involute_mesh_turns_the_wheel_at_the_tooth_ratio() {
    let (z, k, w0, dt, steps) = ([20_u32, 40], 500.0, 10.0, 1.0e-4, 2000_u32);
    let (draft, cards) = two_gear_draft(z, k, TORSIONAL_STIFFNESS, w0);
    let mut lowered = LoweringRegistry::with_kernel_defaults()
        .lower(&draft, &cards)
        .unwrap();
    assert!((lowered.receipt.gear_meshes[0].ratio + 0.5).abs() <= 1.0e-15);

    let rho = 8000.0;
    let inertia = |teeth: u32, bore: f64| {
        let r = 0.001 * f64::from(teeth);
        let vol = std::f64::consts::PI * (r * r - bore * bore) * 0.015;
        0.5 * rho * vol * (r * r + bore * bore)
    };
    let (i1, i2) = (inertia(z[0], 0.004), inertia(z[1], 0.006));
    let g = f64::from(z[1]) / f64::from(z[0]);
    let omega = (k * (1.0 / i1 + g * g / i2)).sqrt();
    // Midpoint: (1 - dt A / 2) x' = (1 + dt A / 2) x, solved by elimination.
    let a = [[0.0, 0.0, k / i1], [0.0, 0.0, g * k / i2], [-1.0, -g, 0.0]];
    let mut x = [w0, 0.0, 0.0];
    let (pinion, wheel) = (lowered.node_map["pinion"], lowered.node_map["wheel"]);
    let spring = lowered.node_map["gear_mesh.m.compliance"];
    let invariant = |w1: f64, w2: f64| g * i1 * w1 - i2 * w2;
    let (mut worst, mut drift) = (0.0_f64, 0.0_f64);
    let gate = CancelGate::new_clock_free();
    for n in 1..=steps {
        let mut m = [[0.0; 4]; 3];
        for (r, row) in m.iter_mut().enumerate() {
            for c in 0..3 {
                let eye = if r == c { 1.0 } else { 0.0 };
                row[c] = eye - 0.5 * dt * a[r][c];
                row[3] += (eye + 0.5 * dt * a[r][c]) * x[c];
            }
        }
        for p in 0..3 {
            let piv = (p..3)
                .max_by(|&i, &j| m[i][p].abs().total_cmp(&m[j][p].abs()))
                .unwrap();
            m.swap(p, piv);
            for r in p + 1..3 {
                let f = m[r][p] / m[p][p];
                for c in p..4 {
                    m[r][c] -= f * m[p][c];
                }
            }
        }
        for r in (0..3).rev() {
            x[r] = (m[r][3] - (r + 1..3).map(|c| m[r][c] * x[c]).sum::<f64>()) / m[r][r];
        }
        with_cx(&gate, |cx| {
            let _ = lowered.system.step(dt, cx).unwrap();
        });
        let w1 = lowered.system.state::<Motion>(pinion).unwrap().velocity_m_s;
        let w2 = lowered.system.state::<Motion>(wheel).unwrap().velocity_m_s;
        let e = *lowered.system.state::<f64>(spring).unwrap();
        let scale = 32.0 * f64::EPSILON * f64::from(n);
        let err = (w1 - x[0]).abs().max((w2 - x[1]).abs()) / w0;
        assert!(
            err <= scale,
            "step {n}: w {w1} {w2} oracle {} {}",
            x[0],
            x[1]
        );
        assert!(
            (e - x[2]).abs() <= scale * w0 / omega,
            "step {n}: e {e} {}",
            x[2]
        );
        let held = (invariant(w1, w2) - invariant(w0, 0.0)).abs() / (g * i1 * w0);
        assert!(held <= scale, "step {n}: invariant moved by {held}");
        (worst, drift) = (worst.max(err), drift.max(held));
    }
    // Over 140 turns of the mesh mode the wheel has turned back by half the
    // pinion's angle, to within the mesh's deflection over the pinion's turn.
    let turned = |node| lowered.system.state::<Motion>(node).unwrap().position_m;
    let r = turned(wheel) / turned(pinion);
    assert!(
        omega * dt * f64::from(steps) > 900.0 && (r + 0.5).abs() < 0.005,
        "{r}"
    );
    assert!(lowered.system.ledger().energy_residual_j().abs() <= 1.0e-12);
    eprintln!(
        "GM1 worst |w - oracle| / w0 {worst:.3e}; invariant drift {drift:.3e}; angle ratio {r}"
    );

    let (draft, cards) = two_gear_draft(z, k, STIFFNESS, w0);
    let err = LoweringRegistry::with_kernel_defaults()
        .lower(&draft, &cards)
        .err()
        .expect("a linear mesh_stiffness is refused");
    assert!(
        matches!(err, LoweringError::Invalid { ref item, ref detail, .. }
            if item == "gear_mesh:m" && detail.contains("must be torsional")),
        "{err:?}"
    );
}

/// Bead 3gc12.5.13: a 15-tooth pinion at 1 rad/s drives a 45-tooth wheel at
/// rest through meshes of 50 to 50 000 N m/rad, 500 steps of 0.1 ms each. The
/// mesh twists by micro- to milliradians. With only its size floored at one,
/// the spring's stage row passed Newton-Krylov's stop loose enough that the
/// audit's polish of the spring opened the wheel's interface row past its
/// allowance, and the step was refused: 37 of 90 such gear pairs, over teeth,
/// stiffness and start speed (chain Z71), these five at steps 3, 4, 11, 13 and
/// 459. Every step must be accepted and the ledger must balance.
#[test]
fn slow_meshes_of_every_stiffness_step_with_a_balanced_ledger() {
    let (z, w0, dt, steps) = ([15_u32, 45], 1.0, 1.0e-4, 500_u32);
    let gate = CancelGate::new_clock_free();
    for k in [50.0, 200.0, 1000.0, 5000.0, 50_000.0] {
        let (draft, cards) = two_gear_draft(z, k, TORSIONAL_STIFFNESS, w0);
        let mut lowered = LoweringRegistry::with_kernel_defaults()
            .lower(&draft, &cards)
            .unwrap();
        for n in 1..=steps {
            if let Err(err) = with_cx(&gate, |cx| lowered.system.step(dt, cx)) {
                panic!("k {k}: step {n} refused: {err:?}");
            }
        }
        let residual = lowered.system.ledger().energy_residual_j();
        assert!(
            residual.abs() <= 1.0e-12,
            "k {k}: energy residual {residual}"
        );
    }
}

fn two_gear_draft_opts(
    z: [u32; 2],
    center_distance_m: f64,
    backlash_m: Option<f64>,
    k: f64,
    damping: Option<(f64, Dims)>,
    thermal: [Option<f64>; 2],
    w0: f64,
) -> (DraftAssembly, CardStore) {
    let mut cards = CardStore::new();
    let steel = cards.insert_material(steel_card());
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(scalar_claim(
            "mesh_stiffness",
            k,
            TORSIONAL_STIFFNESS,
            "test-mesh-k",
        ))
        .unwrap();
    if let Some((c, c_dims)) = damping {
        claims
            .insert_claim(scalar_claim("mesh_damping", c, c_dims, "test-mesh-c"))
            .unwrap();
    }
    let mesh_card = cards
        .insert_interface("involute-gear-mesh", interface_card(claims, "oil-film"))
        .unwrap();
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("gear_pair_opts"))
        .unwrap();
    let ids =
        ["pinion", "wheel"].map(|n| catalog.declare(EntityDeclaration::part(root, n)).unwrap());
    let q = QtyAny::new;
    let vel = Dims([1, 0, -1, 0, 0, 0]);
    let part = |i: usize, bore: f64, w: f64| {
        let mut physics = BTreeSet::from([PhysicsDomain::Mechanics]);
        if thermal[i].is_some() {
            physics.insert(PhysicsDomain::Thermal);
        }
        DraftPartDecl {
            name: ["pinion", "wheel"][i].to_owned(),
            entity: ids[i],
            kind: DraftPartKind::RigidBody,
            geometry: DraftGeometrySource::Gear(GearGenerator {
                teeth: z[i],
                module: q(0.002, LENGTH),
                face_width: q(0.015, LENGTH),
                pressure_angle: QtyAny::dimensionless(20.0_f64.to_radians()),
                profile_shift: 0.0,
                bore_radius: q(bore, LENGTH),
                tip_relief: None,
                tip_relief_start: None,
                profile_crowning: None,
            }),
            materials: vec![mat_ref(steel)],
            physics,
            fidelity: policy_rungs(vec![FidelityRung::Lumped]),
            uncertainty: Vec::new(),
            initial: Some(DraftInitialState {
                position: [q(0.0, LENGTH); 3],
                orientation: [1.0, 0.0, 0.0, 0.0],
                linear_velocity: [q(0.0, vel); 3],
                angular_velocity: [q(0.0, FREQUENCY), q(0.0, FREQUENCY), q(w, FREQUENCY)],
                temperature: thermal[i].map(|t| q(t, TEMPERATURE)),
                fission_power: None,
            }),
            nuclear_data: None,
            gravcomp: None,
        }
    };
    let input = DraftAssemblyInput {
        name: "gear_pair_opts".to_owned(),
        root,
        catalog,
        reference_state: Some(ReferenceState::Unloaded),
        environment: DraftEnvironment::earth_lab_air(),
        time_plan: fixed_time_plan(0.01, 5.0e-5),
        parts: vec![part(0, 0.004, w0), part(1, 0.006, 0.0)],
        joints: Vec::new(),
        gear_meshes: vec![GearMeshDecl {
            name: "m".to_owned(),
            driver: ids[0],
            driven: ids[1],
            teeth_driver: z[0],
            teeth_driven: z[1],
            pressure_angle: QtyAny::dimensionless(20.0_f64.to_radians()),
            center_distance: q(center_distance_m, LENGTH),
            backlash: backlash_m.map(|b| q(b, LENGTH)),
            mesh_card: Some(mesh_card),
        }],
        interfaces: Vec::new(),
        sources: Vec::new(),
        controllers: Vec::new(),
        probes: Vec::new(),
    };
    let draft = DraftAssembly::admit(input, &base_scenario("gear_pair_opts")).unwrap();
    (draft, cards)
}

#[cfg(feature = "mbd-slices")]
#[test]
fn involute_gear_mesh_with_backlash_coasts_impacts_rebounds_and_heats_thermal_gears() {
    use fs_mbd::component::mechanisms::BacklashMeshState;

    let z = [20_u32, 40];
    let center_distance = 0.0605; // extended external center distance [m]
    let backlash_m = 0.0002; // circumferential clearance [m]
    let (k, c, w0, dt, t0) = (500.0, 0.05, 20.0, 5.0e-5, 300.0);
    let r_w1 = center_distance * (20.0 / 60.0);
    let half_gap = backlash_m / (2.0 * r_w1);
    let (draft, cards) = two_gear_draft_opts(
        z,
        center_distance,
        Some(backlash_m),
        k,
        Some((c, TORSIONAL_DAMPING)),
        [Some(t0), Some(t0)],
        w0,
    );
    let mut lowered = LoweringRegistry::with_kernel_defaults()
        .lower(&draft, &cards)
        .expect("backlash involute gear mesh with thermal gears must lower");
    let receipt = &lowered.receipt.gear_meshes[0];
    assert_eq!(receipt.created_nodes, vec!["gear_mesh.m.backlash"]);
    assert!((receipt.ratio + 0.5).abs() <= 1.0e-15);
    let param = |name: &str| {
        receipt
            .parameter_sources
            .iter()
            .find(|p| p.parameter == name)
            .map(|p| p.value)
            .unwrap_or_else(|| panic!("missing provenance parameter `{name}`"))
    };
    assert_eq!(param("backlash"), backlash_m);
    assert!((param("driver_operating_pitch_radius") - r_w1).abs() <= 1.0e-15);
    assert!((param("backlash_half_gap_rad") - half_gap).abs() <= 1.0e-15);
    assert_eq!(param("mesh_damping"), c);
    assert_eq!(param("heat_partition_a"), 0.5);

    let (rho, cp) = (8000.0, 500.0);
    let geom = |teeth: u32, bore: f64| {
        let r = 0.001 * f64::from(teeth);
        let vol = std::f64::consts::PI * (r * r - bore * bore) * 0.015;
        let m = rho * vol;
        (0.5 * m * (r * r + bore * bore), m * cp)
    };
    let ((i1, cap1), (i2, cap2)) = (geom(z[0], 0.004), geom(z[1], 0.006));
    let g = f64::from(z[1]) / f64::from(z[0]);
    let e0 = 0.5 * i1 * w0 * w0;
    let l0 = g * i1 * w0;

    let p_mech = lowered.node_map["pinion.mechanics"];
    let w_mech = lowered.node_map["wheel.mechanics"];
    let p_therm = lowered.node_map["pinion.thermal"];
    let w_therm = lowered.node_map["wheel.thermal"];
    let mesh_node = lowered.node_map["gear_mesh.m.backlash"];

    let gate = CancelGate::new_clock_free();
    let mut saw_positive_flank = false;
    let mut saw_elastic_unload = false;
    let mut saw_rebound_into_gap = false;
    let mut prev_t1 = t0;
    let mut prev_defl = 0.0;
    for step in 1..=60 {
        with_cx(&gate, |cx| lowered.system.step(dt, cx))
            .unwrap_or_else(|err| panic!("backlash step {step} refused: {err:?}"));
        let m1 = *lowered.system.state::<Motion>(p_mech).unwrap();
        let m2 = *lowered.system.state::<Motion>(w_mech).unwrap();
        let t1 = *lowered.system.state::<f64>(p_therm).unwrap();
        let t2 = *lowered.system.state::<f64>(w_therm).unwrap();
        let twist = lowered
            .system
            .state::<BacklashMeshState>(mesh_node)
            .unwrap()
            .twist_rad;
        // Under `attach_common_flow` (gain +1.0), `twist = -(theta_1 + g * theta_2)`,
        // matching `Spring`'s sign convention (`defl = -twist > 0` for forward drive).
        let defl = -twist;
        if step <= 4 {
            assert!(defl < half_gap, "step {step} should remain in deadband");
            assert_eq!(m1.velocity_m_s, w0, "free coasting pinion velocity");
            assert_eq!(m2.velocity_m_s, 0.0, "deadband must transmit zero torque");
            assert_eq!(t1, t0);
            assert_eq!(t2, t0);
        }
        if defl > half_gap + 1.0e-4 {
            saw_positive_flank = true;
            assert!(m2.velocity_m_s < 0.0, "external wheel must counter-rotate");
        }
        if saw_positive_flank && defl > half_gap && defl < prev_defl {
            saw_elastic_unload = true;
            assert!(
                (t1 - prev_t1).abs() <= 1.0e-14,
                "compression-only flank dashpot must unload elastically: dT={}",
                t1 - prev_t1
            );
        }
        if saw_positive_flank && defl < half_gap {
            saw_rebound_into_gap = true;
        }
        let l = g * i1 * m1.velocity_m_s - i2 * m2.velocity_m_s;
        assert!(
            (l - l0).abs() <= 1.0e-12 * l0,
            "step {step}: angular momentum drift {}",
            l - l0
        );
        let zp = (twist - half_gap).max(0.0);
        let zn = (-half_gap - twist).max(0.0);
        let u_el = 0.5 * k * (zp * zp + zn * zn);
        let q1 = cap1 * (t1 - t0);
        let q2 = cap2 * (t2 - t0);
        let heat_round = 4.0 * f64::EPSILON * t1.max(t2) * cap1.max(cap2);
        assert!(
            (q1 - q2).abs() <= heat_round,
            "50/50 thermal split between gears: q1={q1} q2={q2} (tol={heat_round:.3e})"
        );
        let e_tot = 0.5 * i1 * m1.velocity_m_s.powi(2)
            + 0.5 * i2 * m2.velocity_m_s.powi(2)
            + u_el
            + q1
            + q2;
        let energy_round = 8.0 * f64::EPSILON * t1.max(t2) * (cap1 + cap2);
        assert!(
            (e_tot - e0).abs() <= energy_round,
            "step {step}: energy mismatch {e_tot} vs {e0} (tol={energy_round:.3e})"
        );
        prev_t1 = t1;
        prev_defl = defl;
    }
    assert!(saw_positive_flank, "must enter positive flank");
    assert!(saw_elastic_unload, "must unload elastically inside flank");
    assert!(saw_rebound_into_gap, "must rebound back into deadband");
    assert!(*lowered.system.state::<f64>(p_therm).unwrap() > t0);
    assert!(lowered.system.ledger().energy_residual_j().abs() <= 1.0e-11);
    assert!(lowered.system.ledger().entropy_generated_j_per_k() > 0.0);

    // Single-step crossing straight across the gap into the flank also closes energy.
    let mut single = LoweringRegistry::with_kernel_defaults()
        .lower(&draft, &cards)
        .unwrap();
    with_cx(&gate, |cx| single.system.step(4.0e-4, cx)).expect("single-step gap crossing");
    assert!(single.system.ledger().energy_residual_j().abs() <= 1.0e-11);

    // Explicit `backlash: Some(0.0 m)` without damping stays 0-ULP identical to `Spring`.
    let (d_none, c_none) = two_gear_draft_opts(z, 0.06, None, k, None, [None, None], w0);
    let (d_zero, c_zero) = two_gear_draft_opts(z, 0.06, Some(0.0), k, None, [None, None], w0);
    let mut l_none = LoweringRegistry::with_kernel_defaults()
        .lower(&d_none, &c_none)
        .unwrap();
    let mut l_zero = LoweringRegistry::with_kernel_defaults()
        .lower(&d_zero, &c_zero)
        .unwrap();
    assert!(
        l_zero.receipt.gear_meshes[0]
            .parameter_sources
            .iter()
            .any(|p| p.parameter == "backlash" && p.value == 0.0)
    );
    with_cx(&gate, |cx| {
        l_none.system.step(dt, cx).unwrap();
        l_zero.system.step(dt, cx).unwrap();
    });
    assert_eq!(
        l_none
            .system
            .state::<f64>(l_none.node_map["gear_mesh.m.compliance"])
            .unwrap()
            .to_bits(),
        l_zero
            .system
            .state::<f64>(l_zero.node_map["gear_mesh.m.compliance"])
            .unwrap()
            .to_bits()
    );
}

#[cfg(feature = "mbd-slices")]
#[test]
#[allow(clippy::needless_range_loop)]
fn involute_gear_mesh_with_damping_lowers_compliant_gear_mesh_and_matches_exact_ode() {
    use fs_mbd::component::mechanisms::GearMeshState;

    let z = [20_u32, 40];
    let (k, c, w0, dt, steps, t0) = (500.0, 0.08, 20.0, 2.0e-5, 300_u32, 320.0);
    let (draft, cards) = two_gear_draft_opts(
        z,
        0.06,
        None,
        k,
        Some((c, TORSIONAL_DAMPING)),
        [Some(t0), None],
        w0,
    );
    let mut lowered = LoweringRegistry::with_kernel_defaults()
        .lower(&draft, &cards)
        .expect("damped compliant involute gear mesh must lower");
    assert_eq!(
        lowered.receipt.gear_meshes[0].created_nodes,
        vec!["gear_mesh.m.compliance"]
    );

    let (rho, cp) = (8000.0, 500.0);
    let geom = |teeth: u32, bore: f64| {
        let r = 0.001 * f64::from(teeth);
        let vol = std::f64::consts::PI * (r * r - bore * bore) * 0.015;
        let m = rho * vol;
        (0.5 * m * (r * r + bore * bore), m * cp)
    };
    let ((i1, cap1), (i2, _)) = (geom(z[0], 0.004), geom(z[1], 0.006));
    let g = f64::from(z[1]) / f64::from(z[0]);
    let a = [
        [-c / i1, -c * g / i1, k / i1],
        [-c * g / i2, -c * g * g / i2, k * g / i2],
        [-1.0, -g, 0.0],
    ];
    let mut x = [w0, 0.0, 0.0];
    let p_mech = lowered.node_map["pinion.mechanics"];
    let p_therm = lowered.node_map["pinion.thermal"];
    let w_mech = lowered.node_map["wheel"];
    let mesh_node = lowered.node_map["gear_mesh.m.compliance"];
    let gate = CancelGate::new_clock_free();

    for n in 1..=steps {
        let mut mat = [[0.0; 4]; 3];
        for r in 0..3 {
            for col in 0..3 {
                let eye = if r == col { 1.0 } else { 0.0 };
                mat[r][col] = eye - 0.5 * dt * a[r][col];
                mat[r][3] += (eye + 0.5 * dt * a[r][col]) * x[col];
            }
        }
        for p in 0..3 {
            let piv = (p..3)
                .max_by(|&i, &j| mat[i][p].abs().total_cmp(&mat[j][p].abs()))
                .unwrap();
            mat.swap(p, piv);
            for r in p + 1..3 {
                let f = mat[r][p] / mat[p][p];
                for col in p..4 {
                    mat[r][col] -= f * mat[p][col];
                }
            }
        }
        for r in (0..3).rev() {
            x[r] = (mat[r][3] - (r + 1..3).map(|col| mat[r][col] * x[col]).sum::<f64>()) / mat[r][r];
        }
        with_cx(&gate, |cx| lowered.system.step(dt, cx)).unwrap();
        let w1 = lowered.system.state::<Motion>(p_mech).unwrap().velocity_m_s;
        let w2 = lowered.system.state::<Motion>(w_mech).unwrap().velocity_m_s;
        let twist = lowered
            .system
            .state::<GearMeshState>(mesh_node)
            .unwrap()
            .twist_rad;
        let tol = 64.0 * f64::EPSILON * f64::from(n) * w0;
        assert!((w1 - x[0]).abs() <= tol, "step {n}: w1 {w1} vs {}", x[0]);
        assert!((w2 - x[1]).abs() <= tol, "step {n}: w2 {w2} vs {}", x[1]);
        assert!(
            (twist - x[2]).abs() <= tol,
            "step {n}: twist {twist} vs {}",
            x[2]
        );
    }

    // Asymptotic locked-ratio speeds and 100% dissipation absorbed by the single thermal pinion.
    let w1_inf = g * g * i1 * w0 / (g * g * i1 + i2);
    let w2_inf = -w1_inf / g;
    let q_inf = 0.5 * (i1 * i2 / (g * g * i1 + i2)) * w0 * w0;
    let w1_end = lowered.system.state::<Motion>(p_mech).unwrap().velocity_m_s;
    let w2_end = lowered.system.state::<Motion>(w_mech).unwrap().velocity_m_s;
    let t1_end = *lowered.system.state::<f64>(p_therm).unwrap();
    let q_pinion = cap1 * (t1_end - t0);
    assert!((w1_end - w1_inf).abs() <= 5.0e-3, "{w1_end} vs {w1_inf}");
    assert!((w2_end - w2_inf).abs() <= 5.0e-3, "{w2_end} vs {w2_inf}");
    assert!(
        (q_pinion - q_inf).abs() <= 1.0e-6,
        "pinion heat {q_pinion} vs asymptotic {q_inf}"
    );
    assert!(lowered.system.ledger().energy_residual_j().abs() <= 1.0e-11);
    assert!(lowered.system.ledger().entropy_generated_j_per_k() > 0.0);
}

#[test]
fn involute_gear_mesh_refuses_bad_damping_and_backlash_underflow() {
    let z = [20_u32, 40];
    let (d_dims, c_dims) =
        two_gear_draft_opts(z, 0.06, None, 500.0, Some((0.05, DAMPING)), [None, None], 10.0);
    let err = LoweringRegistry::with_kernel_defaults()
        .lower(&d_dims, &c_dims)
        .err()
        .expect("linear mesh_damping must be refused");
    assert!(
        matches!(err, LoweringError::Invalid { ref item, ref detail }
            if item == "gear_mesh:m" && detail.contains("must be torsional")),
        "{err:?}"
    );

    let (d_neg, c_neg) = two_gear_draft_opts(
        z,
        0.06,
        None,
        500.0,
        Some((-0.05, TORSIONAL_DAMPING)),
        [None, None],
        10.0,
    );
    let err = LoweringRegistry::with_kernel_defaults()
        .lower(&d_neg, &c_neg)
        .err()
        .expect("negative mesh_damping must be refused");
    assert!(
        matches!(err, LoweringError::Invalid { ref item, ref detail }
            if item == "gear_mesh:m" && detail.contains("non-negative")),
        "{err:?}"
    );

    // Large valid meshing gears (z=20/40, m=0.1m, a=3.0m -> r_w1=1.0m, 2*r_w1=2.0m > 1.0)
    // so `f64::from_bits(1) / (2 * r_w1)` genuinely underflows angular half-gap to 0.0
    // after passing involute meshing checks.
    let (mut d_uf_in, c_uf) = {
        let mut cards = CardStore::new();
        let steel = cards.insert_material(steel_card());
        let mut claims = ClaimSet::new();
        claims
            .insert_claim(scalar_claim("mesh_stiffness", 500.0, TORSIONAL_STIFFNESS, "test-mesh-k"))
            .unwrap();
        let mesh_card = cards
            .insert_interface("involute-gear-mesh", interface_card(claims, "oil-film"))
            .unwrap();
        let mut catalog = EntityCatalog::new();
        let root = catalog.declare(EntityDeclaration::assembly("gear_uf")).unwrap();
        let ids = ["pinion", "wheel"]
            .map(|n| catalog.declare(EntityDeclaration::part(root, n)).unwrap());
        let q = QtyAny::new;
        let vel = Dims([1, 0, -1, 0, 0, 0]);
        let part = |i: usize, bore: f64, w: f64| DraftPartDecl {
            name: ["pinion", "wheel"][i].to_owned(),
            entity: ids[i],
            kind: DraftPartKind::RigidBody,
            geometry: DraftGeometrySource::Gear(GearGenerator {
                teeth: z[i],
                module: q(0.1, LENGTH),
                face_width: q(0.015, LENGTH),
                pressure_angle: QtyAny::dimensionless(20.0_f64.to_radians()),
                profile_shift: 0.0,
                bore_radius: q(bore, LENGTH),
                tip_relief: None,
                tip_relief_start: None,
                profile_crowning: None,
            }),
            materials: vec![mat_ref(steel)],
            physics: BTreeSet::from([PhysicsDomain::Mechanics]),
            fidelity: policy_rungs(vec![FidelityRung::Lumped]),
            uncertainty: Vec::new(),
            initial: Some(DraftInitialState {
                position: [q(0.0, LENGTH); 3],
                orientation: [1.0, 0.0, 0.0, 0.0],
                linear_velocity: [q(0.0, vel); 3],
                angular_velocity: [q(0.0, FREQUENCY), q(0.0, FREQUENCY), q(w, FREQUENCY)],
                temperature: None,
                fission_power: None,
            }),
            nuclear_data: None,
            gravcomp: None,
        };
        let input = DraftAssemblyInput {
            name: "gear_uf".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: fixed_time_plan(0.2, 1.0e-4),
            parts: vec![part(0, 0.1, 10.0), part(1, 0.1, 0.0)],
            joints: Vec::new(),
            gear_meshes: vec![GearMeshDecl {
                name: "m".to_owned(),
                driver: ids[0],
                driven: ids[1],
                teeth_driver: z[0],
                teeth_driven: z[1],
                pressure_angle: QtyAny::dimensionless(20.0_f64.to_radians()),
                center_distance: q(3.0, LENGTH),
                backlash: Some(q(f64::from_bits(1), LENGTH)),
                mesh_card: Some(mesh_card),
            }],
            interfaces: Vec::new(),
            sources: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
        };
        (DraftAssembly::admit(input, &base_scenario("gear_uf")).unwrap(), cards)
    };
    let _ = &mut d_uf_in;
    let err = LoweringRegistry::with_kernel_defaults()
        .lower(&d_uf_in, &c_uf)
        .err()
        .expect("underflowing backlash half-gap must be refused");
    assert!(
        matches!(err, LoweringError::Invalid { ref item, ref detail }
            if item == "gear_mesh:m" && detail.contains("angular half-gap")),
        "{err:?}"
    );
}

/// Bead frankensim-rc-1109-root-3gc12.29.21:
/// - Wrong pressure angle (25 deg vs 20 deg), wrong module (3 mm vs 2 mm), and
///   shafts too far apart (70 mm vs 60 mm) are each refused with reason and numbers.
/// - A 41-tooth wheel at its valid center distance of 61 mm is refused when the
///   stiffness card declares 20/40 teeth.
/// - 15/45 teeth at 60 mm runs with an explicit undercut warning recorded.
/// - 15/45 teeth at 70 mm is refused because the teeth do not reach each other
///   (undercut does not short-circuit center-distance checks).
/// - A stiffness card without geometry fields lowers with `"not checked against these gears"`.
#[test]
fn involute_gear_mesh_refuses_non_meshing_pairs_and_card_mismatches_and_warns_on_undercut() {
    let build = |z: [u32; 2],
                 modules: [f64; 2],
                 angles_deg: [f64; 2],
                 face_widths: [f64; 2],
                 center_distance_m: f64,
                 with_card_geom: Option<[f64; 5]>|
     -> (DraftAssembly, CardStore) {
        let mut cards = CardStore::new();
        let steel = cards.insert_material(steel_card());
        let mut claims = ClaimSet::new();
        claims
            .insert_claim(scalar_claim(
                "mesh_stiffness",
                105_962.66658713869,
                TORSIONAL_STIFFNESS,
                "iso1996-k",
            ))
            .unwrap();
        if let Some([cz1, cz2, cm, ca_deg, cb]) = with_card_geom {
            claims
                .insert_claim(scalar_claim("gear_teeth_driver", cz1, Dims::NONE, "card-z1"))
                .unwrap();
            claims
                .insert_claim(scalar_claim("gear_teeth_driven", cz2, Dims::NONE, "card-z2"))
                .unwrap();
            claims
                .insert_claim(scalar_claim("gear_module", cm, LENGTH, "card-m"))
                .unwrap();
            claims
                .insert_claim(scalar_claim(
                    "gear_pressure_angle",
                    ca_deg.to_radians(),
                    Dims::NONE,
                    "card-a",
                ))
                .unwrap();
            claims
                .insert_claim(scalar_claim("gear_face_width", cb, LENGTH, "card-b"))
                .unwrap();
        }
        let mesh_card = cards
            .insert_interface("involute-gear-mesh", interface_card(claims, "oil-film"))
            .unwrap();
        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly("gear_29_21"))
            .unwrap();
        let ids = ["pinion", "wheel"]
            .map(|n| catalog.declare(EntityDeclaration::part(root, n)).unwrap());
        let q = QtyAny::new;
        let vel = Dims([1, 0, -1, 0, 0, 0]);
        let part = |i: usize, bore: f64, w: f64| DraftPartDecl {
            name: ["pinion", "wheel"][i].to_owned(),
            entity: ids[i],
            kind: DraftPartKind::RigidBody,
            geometry: DraftGeometrySource::Gear(GearGenerator {
                teeth: z[i],
                module: q(modules[i], LENGTH),
                face_width: q(face_widths[i], LENGTH),
                pressure_angle: QtyAny::dimensionless(angles_deg[i].to_radians()),
                profile_shift: 0.0,
                bore_radius: q(bore, LENGTH),
                tip_relief: None,
                tip_relief_start: None,
                profile_crowning: None,
            }),
            materials: vec![mat_ref(steel)],
            physics: BTreeSet::from([PhysicsDomain::Mechanics]),
            fidelity: policy_rungs(vec![FidelityRung::Lumped]),
            uncertainty: Vec::new(),
            initial: Some(DraftInitialState {
                position: [q(0.0, LENGTH); 3],
                orientation: [1.0, 0.0, 0.0, 0.0],
                linear_velocity: [q(0.0, vel); 3],
                angular_velocity: [q(0.0, FREQUENCY), q(0.0, FREQUENCY), q(w, FREQUENCY)],
                temperature: None,
                fission_power: None,
            }),
            nuclear_data: None,
            gravcomp: None,
        };
        let input = DraftAssemblyInput {
            name: "gear_29_21".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: fixed_time_plan(0.001, 2.0e-6),
            parts: vec![part(0, 0.004, 20.0), part(1, 0.006, 0.0)],
            joints: Vec::new(),
            gear_meshes: vec![GearMeshDecl {
                name: "mesh".to_owned(),
                driver: ids[0],
                driven: ids[1],
                teeth_driver: z[0],
                teeth_driven: z[1],
                pressure_angle: QtyAny::dimensionless(20.0_f64.to_radians()),
                center_distance: q(center_distance_m, LENGTH),
                backlash: None,
                mesh_card: Some(mesh_card),
            }],
            interfaces: Vec::new(),
            sources: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
        };
        let draft = DraftAssembly::admit(input, &base_scenario("gear_29_21")).unwrap();
        (draft, cards)
    };

    let card_20_40 = Some([20.0, 40.0, 0.002, 20.0, 0.015]);

    // 0. Good 20T/40T pair with matching 20/40 card lowers cleanly with named checks passed:
    let (d_ok, c_ok) = build([20, 40], [0.002, 0.002], [20.0, 20.0], [0.015, 0.015], 0.060, card_20_40);
    let lowered_ok = LoweringRegistry::with_kernel_defaults()
        .lower(&d_ok, &c_ok)
        .expect("valid 20/40 pair lowers");
    let gm_ok = &lowered_ok.receipt.gear_meshes[0];
    assert_eq!(
        gm_ok.geometry_checks_passed,
        vec!["equal_base_pitch", "contact_ratio_gt_1", "no_interference"]
    );
    assert_eq!(gm_ok.card_geometry_status, "checked against declared gear geometry");
    assert!(gm_ok.warnings.is_empty(), "{:?}", gm_ok.warnings);

    // 1. Wheel at 25 deg instead of 20 deg -> refused with base_pitch_mismatch + numbers:
    let (d_ang, c_ang) = build([20, 40], [0.002, 0.002], [20.0, 25.0], [0.015, 0.015], 0.060, card_20_40);
    let err_ang = LoweringRegistry::with_kernel_defaults()
        .lower(&d_ang, &c_ang)
        .err()
        .expect("25deg wheel must be refused");
    assert!(
        matches!(err_ang, LoweringError::Invalid { ref detail, .. }
            if detail.contains("base_pitch_mismatch") && detail.contains("25.000deg")),
        "expected base_pitch_mismatch for 25deg wheel, got {err_ang:?}"
    );

    // 2. Wheel at module 3 mm instead of 2 mm -> refused with base_pitch_mismatch + numbers:
    let (d_mod, c_mod) = build([20, 40], [0.002, 0.003], [20.0, 20.0], [0.015, 0.015], 0.060, card_20_40);
    let err_mod = LoweringRegistry::with_kernel_defaults()
        .lower(&d_mod, &c_mod)
        .err()
        .expect("3mm wheel must be refused");
    assert!(
        matches!(err_mod, LoweringError::Invalid { ref detail, .. }
            if detail.contains("base_pitch_mismatch") && detail.contains("0.003000m")),
        "expected base_pitch_mismatch for 3mm wheel, got {err_mod:?}"
    );

    // 3. Shafts 70 mm apart instead of 60 mm -> refused with "the teeth do not reach each other":
    let (d_far, c_far) = build([20, 40], [0.002, 0.002], [20.0, 20.0], [0.015, 0.015], 0.070, card_20_40);
    let err_far = LoweringRegistry::with_kernel_defaults()
        .lower(&d_far, &c_far)
        .err()
        .expect("70mm center distance must be refused");
    assert!(
        matches!(err_far, LoweringError::Invalid { ref detail, .. }
            if detail.contains("the teeth do not reach each other") && detail.contains("0.070000m")),
        "expected teeth-do-not-reach refusal at 70mm, got {err_far:?}"
    );

    // 4. 41-tooth wheel at its valid center distance of 61 mm -> refused because card is for 20/40:
    let (d_41, c_41) = build([20, 41], [0.002, 0.002], [20.0, 20.0], [0.015, 0.015], 0.061, card_20_40);
    let err_41 = LoweringRegistry::with_kernel_defaults()
        .lower(&d_41, &c_41)
        .err()
        .expect("41T wheel with 20/40 card must be refused");
    assert!(
        matches!(err_41, LoweringError::Invalid { ref detail, .. }
            if detail.contains("gear_teeth_driven=40") && detail.contains("41 teeth")),
        "expected stiffness card mismatch refusal for 41T wheel, got {err_41:?}"
    );

    // 5. 15/45 teeth at 60 mm (without card geometry fields) runs with undercut warning + unchecked card note:
    let (d_15, c_15) = build([15, 45], [0.002, 0.002], [20.0, 20.0], [0.015, 0.015], 0.060, None);
    let lowered_15 = LoweringRegistry::with_kernel_defaults()
        .lower(&d_15, &c_15)
        .expect("15/45 pair at 60mm must lower with undercut warning");
    let gm_15 = &lowered_15.receipt.gear_meshes[0];
    assert_eq!(gm_15.card_geometry_status, "not checked against these gears");
    assert!(
        gm_15.warnings.iter().any(|w| w.contains("undercut warning")),
        "expected undercut warning, got {:?}",
        gm_15.warnings
    );

    // 6. 15/45 teeth with shafts 70 mm apart -> undercut does NOT short-circuit; refused because teeth do not reach:
    let (d_15_far, c_15_far) = build([15, 45], [0.002, 0.002], [20.0, 20.0], [0.015, 0.015], 0.070, None);
    let err_15_far = LoweringRegistry::with_kernel_defaults()
        .lower(&d_15_far, &c_15_far)
        .err()
        .expect("15/45 at 70mm must be refused");
    assert!(
        matches!(err_15_far, LoweringError::Invalid { ref detail, .. }
            if detail.contains("the teeth do not reach each other")),
        "expected 15/45 at 70mm to refuse with teeth-do-not-reach, got {err_15_far:?}"
    );
}

#[cfg(not(feature = "mbd-slices"))]
#[test]
fn involute_gear_mesh_refuses_backlash_and_damping_without_mbd_slices() {
    let z = [20_u32, 40];
    let (d_bk, c_bk) =
        two_gear_draft_opts(z, 0.06, Some(0.0002), 500.0, None, [None, None], 10.0);
    let err = LoweringRegistry::with_kernel_defaults()
        .lower(&d_bk, &c_bk)
        .err()
        .expect("positive backlash must refuse without mbd-slices");
    assert!(
        matches!(err, LoweringError::Invalid { ref item, ref detail }
            if item == "gear_mesh:m" && detail.contains("mbd-slices")),
        "{err:?}"
    );

    let (d_dmp, c_dmp) = two_gear_draft_opts(
        z,
        0.06,
        None,
        500.0,
        Some((0.05, TORSIONAL_DAMPING)),
        [None, None],
        10.0,
    );
    let err = LoweringRegistry::with_kernel_defaults()
        .lower(&d_dmp, &c_dmp)
        .err()
        .expect("positive mesh_damping must refuse without mbd-slices");
    assert!(
        matches!(err, LoweringError::Invalid { ref item, ref detail }
            if item == "gear_mesh:m" && detail.contains("mbd-slices")),
        "{err:?}"
    );

    let (d_zero, c_zero) = two_gear_draft_opts(
        z,
        0.06,
        Some(0.0),
        500.0,
        Some((0.0, TORSIONAL_DAMPING)),
        [None, None],
        10.0,
    );
    LoweringRegistry::with_kernel_defaults()
        .lower(&d_zero, &c_zero)
        .expect("zero backlash and zero damping lower to Spring without mbd-slices");
}

#[test]
fn thermo_mechanical_revolute_body_heats_from_joint_damper() {
    let mut cards = CardStore::new();
    let steel = cards.insert_material(steel_card());
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("rev_therm"))
        .unwrap();
    let rotor = catalog
        .declare(EntityDeclaration::part(root, "rotor"))
        .unwrap();
    let q = QtyAny::new;
    let vel = Dims([1, 0, -1, 0, 0, 0]);
    let (radius, height, w0, t0, c_damp, dt, steps) = (0.05, 0.02, 15.0, 305.0, 0.01, 1.0e-3, 100);
    let input = DraftAssemblyInput {
        name: "rev_therm".to_owned(),
        root,
        catalog,
        reference_state: Some(ReferenceState::Unloaded),
        environment: DraftEnvironment::earth_lab_air(),
        time_plan: fixed_time_plan(0.1, dt),
        parts: vec![DraftPartDecl {
            name: "rotor".to_owned(),
            entity: rotor,
            kind: DraftPartKind::RigidBody,
            geometry: DraftGeometrySource::Primitive(PrimitiveShape::Cylinder {
                radius: q(radius, LENGTH),
                height: q(height, LENGTH),
            }),
            materials: vec![mat_ref(steel)],
            physics: BTreeSet::from([PhysicsDomain::Mechanics, PhysicsDomain::Thermal]),
            fidelity: policy_rungs(vec![FidelityRung::Lumped]),
            uncertainty: Vec::new(),
            initial: Some(DraftInitialState {
                position: [q(0.0, LENGTH); 3],
                orientation: [1.0, 0.0, 0.0, 0.0],
                linear_velocity: [q(0.0, vel); 3],
                angular_velocity: [q(0.0, FREQUENCY), q(0.0, FREQUENCY), q(w0, FREQUENCY)],
                temperature: Some(q(t0, TEMPERATURE)),
                fission_power: None,
            }),
            nuclear_data: None,
            gravcomp: None,
        }],
        joints: vec![JointDecl {
            name: "bearing".to_owned(),
            parent: root,
            child: rotor,
            frame: FrameId(0),
            kind: JointKind::Revolute,
            axis: [0.0, 0.0, 1.0],
            pitch: None,
            limits: None,
            damping: Some(q(c_damp, TORSIONAL_DAMPING)),
            stiffness: None,
            spring: None,
            rest: None,
            armature: None,
            frictionloss: None,
        }],
        gear_meshes: Vec::new(),
        interfaces: Vec::new(),
        sources: Vec::new(),
        controllers: Vec::new(),
        probes: Vec::new(),
    };
    let draft = DraftAssembly::admit(input, &base_scenario("rev_therm")).unwrap();
    let mut lowered = LoweringRegistry::with_kernel_defaults()
        .lower(&draft, &cards)
        .expect("thermo-mechanical revolute cylinder must lower");

    let vol = std::f64::consts::PI * radius * radius * height;
    let mass = 8000.0 * vol;
    let inertia = 0.5 * mass * radius * radius;
    let cap = mass * 500.0;
    let alpha = 0.5 * c_damp * dt / inertia;
    let factor = (1.0 - alpha) / (1.0 + alpha);

    let r_mech = lowered.node_map["rotor.mechanics"];
    let r_therm = lowered.node_map["rotor.thermal"];
    let gate = CancelGate::new_clock_free();
    let mut w_expected = w0;
    for _ in 0..steps {
        with_cx(&gate, |cx| lowered.system.step(dt, cx)).unwrap();
        w_expected *= factor;
    }
    let w_end = lowered.system.state::<Motion>(r_mech).unwrap().velocity_m_s;
    let t_end = *lowered.system.state::<f64>(r_therm).unwrap();
    assert!((w_end - w_expected).abs() <= 1.0e-12 * w0);
    let q_expected = 0.5 * inertia * (w0 * w0 - w_end * w_end);
    let q_actual = cap * (t_end - t0);
    assert!(q_actual > 0.0);
    let heat_round = 4.0 * f64::EPSILON * t_end * cap;
    assert!(
        (q_actual - q_expected).abs() <= heat_round,
        "q_actual={q_actual} vs q_expected={q_expected} (tol={heat_round:.3e})"
    );
    assert!(lowered.system.ledger().energy_residual_j().abs() <= 1.0e-12);
}

#[test]
fn declared_components_cover_modal_bank_and_enthalpy_body() {
    let reg = LoweringRegistry::with_kernel_defaults();
    for family in ["string", "plate", "duct", "cavity"] {
        let key = format!("acoustic_family:{family}");
        let list = reg
            .declared_components()
            .get(&key)
            .unwrap_or_else(|| panic!("missing `{key}` in declared_components"));
        assert!(
            list.iter()
                .any(|c| c == "fs_system::elements::modal_bank::ModalBank"),
            "`{key}` must declare ModalBank: {list:?}"
        );
    }
    #[cfg(feature = "conduction-slices")]
    {
        let mut reg = LoweringRegistry::with_kernel_defaults();
        fs_system::lowering::owners::register_owner_defaults(&mut reg);
        let list = reg
            .declared_components()
            .get("group:owners.conduction.bodies")
            .expect("missing group:owners.conduction.bodies");
        assert!(
            list.iter()
                .any(|c| c == "fs_conduction::component::enthalpy::EnthalpyBody"),
            "owners.conduction.bodies must declare EnthalpyBody: {list:?}"
        );
    }
}

#[test]
fn mechanical_glue_and_thermal_tim_interfaces_refuse_third_body_and_bad_dims() {
    let two_box_draft = |cards: &mut CardStore,
                         kind_part: DraftPartKind,
                         physics: &[PhysicsDomain],
                         iface_kind: DraftInterfaceKind|
     -> DraftAssembly {
        let steel = cards.insert_material(steel_card());
        let mut cat = EntityCatalog::new();
        let root = cat.declare(EntityDeclaration::assembly("iface_chk")).unwrap();
        let pa = cat.declare(EntityDeclaration::part(root, "a")).unwrap();
        let pb = cat.declare(EntityDeclaration::part(root, "b")).unwrap();
        let sa = cat.declare(EntityDeclaration::surface(pa, "sa")).unwrap();
        let sb = cat.declare(EntityDeclaration::surface(pb, "sb")).unwrap();
        let cid = cat
            .declare(EntityDeclaration::interface(
                root,
                "c",
                InterfacePair::ordered(sa, sb),
            ))
            .unwrap();
        let input = DraftAssemblyInput {
            name: "iface_chk".to_owned(),
            root,
            catalog: cat,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: fixed_time_plan(0.01, 1.0e-3),
            parts: vec![
                box_part("a", pa, kind_part, steel, physics),
                box_part("b", pb, kind_part, steel, physics),
            ],
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            interfaces: vec![DraftInterfaceDecl {
                name: "c".to_owned(),
                entity: cid,
                feature_a: sa,
                feature_b: sb,
                kind: iface_kind,
            }],
            sources: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
        };
        DraftAssembly::admit(input, &base_scenario("iface_chk")).unwrap()
    };

    let mech = [PhysicsDomain::Mechanics];
    let therm = [PhysicsDomain::Thermal];
    let reg = LoweringRegistry::with_kernel_defaults();

    // 1. viscous-damper refuses third_body and wrong damping_coefficient dims.
    let mut cards = CardStore::new();
    let tim = cards.insert_material(tim_paste_card());
    let mut vd_claims = ClaimSet::new();
    vd_claims
        .insert_claim(scalar_claim("damping_coefficient", 5.0, DAMPING, "vd-c"))
        .unwrap();
    let vd_ok = cards
        .insert_interface("viscous-damper", interface_card(vd_claims, "dashpot"))
        .unwrap();
    let d_tb = two_box_draft(
        &mut cards,
        DraftPartKind::RigidBody,
        &mech,
        DraftInterfaceKind::MechanicalContact {
            law_card: vd_ok,
            third_body: Some(ThirdBodyDecl {
                material_card: tim,
                film_thickness: QtyAny::new(1.0e-4, LENGTH),
                query_point: Vec::new(),
            }),
            state: Vec::new(),
        },
    );
    let err = reg.lower(&d_tb, &cards).err().expect("vd third_body");
    assert!(
        matches!(err, LoweringError::Invalid { ref detail, .. } if detail.contains("third-body")),
        "{err:?}"
    );

    let mut vd_bad = ClaimSet::new();
    vd_bad
        .insert_claim(scalar_claim(
            "damping_coefficient",
            5.0,
            TORSIONAL_DAMPING,
            "vd-bad",
        ))
        .unwrap();
    let vd_bad_h = cards
        .insert_interface("viscous-damper", interface_card(vd_bad, "dashpot"))
        .unwrap();
    let d_bad = two_box_draft(
        &mut cards,
        DraftPartKind::RigidBody,
        &mech,
        DraftInterfaceKind::MechanicalContact {
            law_card: vd_bad_h,
            third_body: None,
            state: Vec::new(),
        },
    );
    let err = reg.lower(&d_bad, &cards).err().expect("vd bad dims");
    assert!(
        matches!(err, LoweringError::Invalid { ref detail, .. } if detail.contains("must be translational")),
        "{err:?}"
    );

    // 2. kelvin-voigt refuses third_body, wrong stiffness dims, and wrong damping dims.
    let make_kv = |cards: &mut CardStore, k_dims: Dims, c_dims: Dims| {
        let mut claims = ClaimSet::new();
        claims
            .insert_claim(scalar_claim("contact_stiffness", 100.0, k_dims, "kv-k"))
            .unwrap();
        claims
            .insert_claim(scalar_claim("damping_coefficient", 2.0, c_dims, "kv-c"))
            .unwrap();
        cards
            .insert_interface("kelvin-voigt", interface_card(claims, "pad"))
            .unwrap()
    };
    let kv_ok = make_kv(&mut cards, STIFFNESS, DAMPING);
    let d_kv_tb = two_box_draft(
        &mut cards,
        DraftPartKind::RigidBody,
        &mech,
        DraftInterfaceKind::MechanicalContact {
            law_card: kv_ok,
            third_body: Some(ThirdBodyDecl {
                material_card: tim,
                film_thickness: QtyAny::new(1.0e-4, LENGTH),
                query_point: Vec::new(),
            }),
            state: Vec::new(),
        },
    );
    let err = reg.lower(&d_kv_tb, &cards).err().expect("kv third_body");
    assert!(
        matches!(err, LoweringError::Invalid { ref detail, .. } if detail.contains("third-body")),
        "{err:?}"
    );
    for (k_d, c_d) in [
        (TORSIONAL_STIFFNESS, DAMPING),
        (STIFFNESS, TORSIONAL_DAMPING),
    ] {
        let h = make_kv(&mut cards, k_d, c_d);
        let d = two_box_draft(
            &mut cards,
            DraftPartKind::RigidBody,
            &mech,
            DraftInterfaceKind::MechanicalContact {
                law_card: h,
                third_body: None,
                state: Vec::new(),
            },
        );
        let err = reg.lower(&d, &cards).err().expect("kv bad dims");
        assert!(
            matches!(err, LoweringError::Invalid { ref detail, .. } if detail.contains("must be translational")),
            "{err:?}"
        );
    }

    // 3. elastic-glue refuses wrong bond_stiffness dims.
    let mut glue_bad = ClaimSet::new();
    glue_bad
        .insert_claim(scalar_claim(
            "bond_stiffness",
            100.0,
            TORSIONAL_STIFFNESS,
            "glue-bad",
        ))
        .unwrap();
    let glue_h = cards
        .insert_interface("elastic-glue", interface_card(glue_bad, "epoxy"))
        .unwrap();
    let d_glue = two_box_draft(
        &mut cards,
        DraftPartKind::RigidBody,
        &mech,
        DraftInterfaceKind::Glue { law_card: glue_h },
    );
    let err = reg.lower(&d_glue, &cards).err().expect("glue bad dims");
    assert!(
        matches!(err, LoweringError::Invalid { ref detail, .. } if detail.contains("must be translational")),
        "{err:?}"
    );

    // 4. constant third-body TIM validates dims/positivity and avoids g_eff * g_tim overflow.
    let mut tc_huge = ClaimSet::new();
    tc_huge
        .insert_claim(scalar_claim(
            "thermal_conductance",
            1.0e200,
            CONDUCTANCE,
            "tc-huge",
        ))
        .unwrap();
    let tc_huge_h = cards
        .insert_interface("thermal-conductance", interface_card(tc_huge, "tim"))
        .unwrap();
    let make_tim_mat = |cards: &mut CardStore, val: f64, dims: Dims| {
        let mut c = ClaimSet::new();
        c.insert_claim(scalar_claim("thermal_conductivity", val, dims, "k-tim"))
            .unwrap();
        cards.insert_material(
            MaterialCard::assemble(
                MaterialStateId {
                    chemistry: "tim-test".to_owned(),
                    phase: "paste".to_owned(),
                    process: "synthetic".to_owned(),
                    revision: 0,
                },
                c,
                Vec::new(),
            )
            .unwrap(),
        )
    };
    let tim_bad_dims = make_tim_mat(&mut cards, 4.0, CONDUCTANCE);
    let tim_zero = make_tim_mat(&mut cards, 0.0, THERMAL_COND);
    let tim_huge = make_tim_mat(&mut cards, 1.0e200, THERMAL_COND);
    for bad_mat in [tim_bad_dims, tim_zero] {
        let d = two_box_draft(
            &mut cards,
            DraftPartKind::Solid,
            &therm,
            DraftInterfaceKind::ThermalContact {
                law_card: tc_huge_h,
                third_body: Some(ThirdBodyDecl {
                    material_card: bad_mat,
                    film_thickness: QtyAny::new(1.0, LENGTH),
                    query_point: Vec::new(),
                }),
                state: vec![(ParameterKey::new("contact_area", AREA), QtyAny::new(1.0, AREA))],
            },
        );
        assert!(matches!(
            reg.lower(&d, &cards),
            Err(LoweringError::Invalid { .. })
        ));
    }
    let d_bad_area = two_box_draft(
        &mut cards,
        DraftPartKind::Solid,
        &therm,
        DraftInterfaceKind::ThermalContact {
            law_card: tc_huge_h,
            third_body: Some(ThirdBodyDecl {
                material_card: tim,
                film_thickness: QtyAny::new(1.0, LENGTH),
                query_point: Vec::new(),
            }),
            state: vec![(
                ParameterKey::new("contact_area", LENGTH),
                QtyAny::new(1.0, LENGTH),
            )],
        },
    );
    assert!(matches!(
        reg.lower(&d_bad_area, &cards),
        Err(LoweringError::Invalid { ref detail, .. }) if detail.contains("contact_area")
    ));
    let d_huge = two_box_draft(
        &mut cards,
        DraftPartKind::Solid,
        &therm,
        DraftInterfaceKind::ThermalContact {
            law_card: tc_huge_h,
            third_body: Some(ThirdBodyDecl {
                material_card: tim_huge,
                film_thickness: QtyAny::new(1.0, LENGTH),
                query_point: Vec::new(),
            }),
            state: vec![(ParameterKey::new("contact_area", AREA), QtyAny::new(1.0, AREA))],
        },
    );
    let lowered = reg
        .lower(&d_huge, &cards)
        .expect("extreme series TIM conductance must not overflow to NaN");
    let g_eff = lowered.receipt.interfaces[0]
        .parameter_sources
        .iter()
        .find(|p| p.parameter == "effective_thermal_conductance")
        .expect("effective_thermal_conductance provenance")
        .value;
    assert_eq!(g_eff, 5.0e199);
}

#[cfg(feature = "slices")]
#[test]
fn mbd_bushing_refuses_third_body_film() {
    let mut cards = CardStore::new();
    let steel = cards.insert_material(steel_card());
    let tim = cards.insert_material(tim_paste_card());
    let mut claims = ClaimSet::new();
    for (name, dims) in [
        ("tx_damping", DAMPING),
        ("ty_damping", DAMPING),
        ("tz_damping", DAMPING),
        ("rx_damping", TORSIONAL_DAMPING),
        ("ry_damping", TORSIONAL_DAMPING),
        ("rz_damping", TORSIONAL_DAMPING),
    ] {
        claims
            .insert_claim(scalar_claim(name, 1.0, dims, "bush"))
            .unwrap();
    }
    let bush = cards
        .insert_interface(
            fs_system::lowering::owners::VISCOUS_BUSHING_FAMILY,
            interface_card(claims, "bushing"),
        )
        .unwrap();
    let mut cat = EntityCatalog::new();
    let root = cat.declare(EntityDeclaration::assembly("bush_tb")).unwrap();
    let pa = cat.declare(EntityDeclaration::part(root, "a")).unwrap();
    let pb = cat.declare(EntityDeclaration::part(root, "b")).unwrap();
    let sa = cat.declare(EntityDeclaration::surface(pa, "sa")).unwrap();
    let sb = cat.declare(EntityDeclaration::surface(pb, "sb")).unwrap();
    let cid = cat
        .declare(EntityDeclaration::interface(
            root,
            "b",
            InterfacePair::ordered(sa, sb),
        ))
        .unwrap();
    let mech = [PhysicsDomain::Mechanics];
    let q = QtyAny::new;
    let vel = Dims([1, 0, -1, 0, 0, 0]);
    let rest_part = |name: &str, id: EntityId, x: f64| {
        let mut p = box_part(name, id, DraftPartKind::RigidBody, steel, &mech);
        p.initial = Some(DraftInitialState {
            position: [q(x, LENGTH), q(0.0, LENGTH), q(0.0, LENGTH)],
            orientation: [1.0, 0.0, 0.0, 0.0],
            linear_velocity: [q(0.0, vel); 3],
            angular_velocity: [q(0.0, FREQUENCY); 3],
            temperature: None,
            fission_power: None,
        });
        p
    };
    let input = DraftAssemblyInput {
        name: "bush_tb".to_owned(),
        root,
        catalog: cat,
        reference_state: Some(ReferenceState::Unloaded),
        environment: DraftEnvironment::earth_lab_air(),
        time_plan: fixed_time_plan(0.01, 1.0e-3),
        parts: vec![rest_part("a", pa, 0.0), rest_part("b", pb, 0.2)],
        joints: Vec::new(),
        gear_meshes: Vec::new(),
        interfaces: vec![DraftInterfaceDecl {
            name: "b".to_owned(),
            entity: cid,
            feature_a: sa,
            feature_b: sb,
            kind: DraftInterfaceKind::MechanicalContact {
                law_card: bush,
                third_body: Some(ThirdBodyDecl {
                    material_card: tim,
                    film_thickness: QtyAny::new(1.0e-4, LENGTH),
                    query_point: Vec::new(),
                }),
                state: Vec::new(),
            },
        }],
        sources: Vec::new(),
        controllers: Vec::new(),
        probes: Vec::new(),
    };
    let draft = DraftAssembly::admit(input, &base_scenario("bush_tb")).unwrap();
    let mut reg = LoweringRegistry::with_kernel_defaults();
    fs_system::lowering::owners::register_owner_defaults(&mut reg);
    let err = reg
        .lower(&draft, &cards)
        .err()
        .expect("viscous-bushing must refuse third_body");
    assert!(
        matches!(err, LoweringError::Invalid { ref detail, .. } if detail.contains("third-body")),
        "{err:?}"
    );
}

#[cfg(feature = "conduction-slices")]
fn nonmatching_fe_thermal_pair() -> (DraftAssembly, CardStore, [EntityId; 2]) {
    use fs_conduction::{
        AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS, AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY,
    };

    let mut cards = CardStore::new();
    let mut claims = ClaimSet::new();
    // Synthetic constant properties: each 20 mm cube has exactly 8 J/K.
    for (name, value, dims) in [
        ("density", 1000.0, DENSITY),
        ("specific_heat_capacity", 1000.0, SPECIFIC_HEAT),
        ("thermal_conductivity", 10.0, THERMAL_COND),
    ] {
        claims
            .insert_claim(scalar_claim(
                name,
                value,
                dims,
                "synthetic FE thermal fixture",
            ))
            .unwrap();
    }
    let material = cards.insert_material(
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: "synthetic-thermal-solid".into(),
                phase: "solid".into(),
                process: "declared".into(),
                revision: 0,
            },
            claims,
            Vec::new(),
        )
        .unwrap(),
    );
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(scalar_claim(
            AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY,
            1.0e-3,
            AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS,
            "synthetic area-specific resistance",
        ))
        .unwrap();
    let contact = cards
        .insert_interface(
            "thermal-contact-resistance",
            interface_card(claims, "synthetic thermal contact"),
        )
        .unwrap();

    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("fe_thermal_pair"))
        .unwrap();
    let mut parts = Vec::new();
    let mut entities = Vec::new();
    let mut faces = Vec::new();
    for (name, center_x, temperature_k, h_m) in
        [("hot", 0.01, 360.0, 0.02), ("cold", 0.03, 300.0, 0.01)]
    {
        let entity = catalog
            .declare(EntityDeclaration::part(root, name))
            .unwrap();
        let face = catalog
            .declare(EntityDeclaration::surface(entity, "contact_face"))
            .unwrap();
        let mut part = box_part(
            name,
            entity,
            DraftPartKind::Solid,
            material,
            &[PhysicsDomain::Thermal],
        );
        let side = QtyAny::new(0.02, LENGTH);
        part.geometry = DraftGeometrySource::Primitive(PrimitiveShape::Box {
            lx: side,
            ly: side,
            lz: side,
        });
        part.fidelity = policy_rungs(vec![FidelityRung::FiniteElement {
            order: 1,
            h_target: QtyAny::new(h_m, LENGTH),
        }]);
        part.initial = Some(DraftInitialState {
            position: [center_x, 0.01, 0.01].map(|value| QtyAny::new(value, LENGTH)),
            orientation: [1.0, 0.0, 0.0, 0.0],
            linear_velocity: [QtyAny::new(0.0, Dims([1, 0, -1, 0, 0, 0])); 3],
            angular_velocity: [QtyAny::new(0.0, FREQUENCY); 3],
            temperature: Some(QtyAny::new(temperature_k, TEMPERATURE)),
            fission_power: None,
        });
        parts.push(part);
        entities.push(entity);
        faces.push(face);
    }
    let interface = catalog
        .declare(EntityDeclaration::interface(
            root,
            "joint",
            InterfacePair::ordered(faces[0], faces[1]),
        ))
        .unwrap();
    let mut input = empty_draft("fe_thermal_pair", root, catalog, parts, Vec::new());
    input.time_plan = fixed_time_plan(32.0, 2.0);
    input.interfaces.push(DraftInterfaceDecl {
        name: "joint".into(),
        entity: interface,
        feature_a: faces[0],
        feature_b: faces[1],
        kind: DraftInterfaceKind::ThermalContact {
            law_card: contact,
            third_body: None,
            state: vec![(
                ParameterKey::new("area", AREA),
                QtyAny::new(0.02 * 0.02, AREA),
            )],
        },
    });
    (
        DraftAssembly::admit(input, &base_scenario("fe_thermal_pair")).unwrap(),
        cards,
        [entities[0], entities[1]],
    )
}

/// A described pair of FE solids keeps both owners' residual tiers. The
/// common face has four vertices on the hot side and nine on the cold side;
/// the monolithic solve must retain that mapped coupling and close its heat
/// account while reproducing the partitioned owner's nodal temperature field.
#[cfg(feature = "conduction-slices")]
#[test]
fn nonmatching_fe_assembly_solves_monolithically_and_conserves_heat() {
    let (draft, cards, entities) = nonmatching_fe_thermal_pair();
    let mut registry = LoweringRegistry::with_kernel_defaults();
    fs_system::lowering::owners::register_owner_defaults(&mut registry);
    let mut monolithic = registry.lower(&draft, &cards).unwrap();
    let mut interface = registry.lower(&draft, &cards).unwrap();
    assert_eq!(
        monolithic.system.block_modes(),
        [BlockSolveMode::MonolithicNewtonKrylov]
    );
    monolithic
        .system
        .set_solver_policy(BlockSolverPolicy::MonolithicNewtonKrylov(
            MonolithicConfig::default(),
        ));
    interface
        .system
        .set_solver_policy(BlockSolverPolicy::InterfaceNewton);
    let names = ["fe_conduction.hot", "fe_conduction.cold"];
    for (name, vertices) in names.into_iter().zip([8, 27]) {
        assert_eq!(
            monolithic
                .system
                .state::<Vec<f64>>(monolithic.node_map[name])
                .unwrap()
                .len(),
            vertices
        );
    }

    let gate = CancelGate::new_clock_free();
    with_cx(&gate, |cx| {
        for step in 1..=16 {
            let report = monolithic.system.step(2.0, cx).unwrap();
            let reference = interface.system.step(2.0, cx).unwrap();
            assert_eq!(report.dt_s, 2.0);
            assert_eq!(reference.dt_s, 2.0);
            let mut heat = [0.0; 2];
            for (side, name) in names.iter().enumerate() {
                let node = monolithic.node_map[*name];
                let reference_node = interface.node_map[*name];
                let field = monolithic.system.state::<Vec<f64>>(node).unwrap();
                let reference_field = interface.system.state::<Vec<f64>>(reference_node).unwrap();
                for (vertex, (actual, expected)) in field.iter().zip(reference_field).enumerate() {
                    assert!(
                        (actual - expected).abs() <= 1.0e-8,
                        "step {step}, {name} vertex {vertex}: {actual} vs {expected} K"
                    );
                }
                heat[side] = monolithic.system.ledger().nodes[node.index()]
                    .port_energy_in_j
                    .value();
                let reference_heat = interface.system.ledger().nodes[reference_node.index()]
                    .port_energy_in_j
                    .value();
                assert!((heat[side] - reference_heat).abs() <= 1.0e-7);
                let Some(fs_system::lowering::Observed::Cell(mean_k)) =
                    monolithic.observers[&entities[side]](&monolithic.system)
                else {
                    panic!("missing mean temperature of {name}");
                };
                let initial_k = [360.0, 300.0][side];
                // Independent capacity from rho * cp * geometry, not the
                // mesh's assembled matrix or the solver's energy receipt.
                let gained_j = 1000.0 * 1000.0 * 0.02_f64.powi(3) * (mean_k - initial_k);
                assert!((gained_j - heat[side]).abs() <= 1.0e-7);
            }
            assert!(heat[0] < 0.0 && heat[1] > 0.0, "{heat:?}");
            assert!((heat[0] + heat[1]).abs() <= 1.0e-7);
            assert!(monolithic.system.ledger().energy_residual_j().abs() <= 1.0e-7);
        }
    });
}

fn curve_claim(
    name: &str,
    axis: &str,
    knots: Vec<(f64, f64)>,
    dims: Dims,
    source: &str,
) -> PropertyClaim {
    let lo = knots.first().unwrap().0;
    let hi = knots.last().unwrap().0;
    PropertyClaim {
        key: PropertyKey::new(name, dims),
        value: PropertyValue::Curve {
            abscissa: axis.to_owned(),
            abscissa_dims: TEMPERATURE,
            knots,
            dims,
        },
        validity: ValidityDomain::unconstrained().with(axis, lo, hi),
        uncertainty: UncertaintyModel::Unstated,
        interpolation: InterpolationPolicy::LinearInside,
        observations: Vec::new(),
        provenance: prov(source),
    }
}

/// Bead `frankensim-rc-1109-root-3gc12.13.2`: `young-modulus` (v3 canonical)
/// and finite `linear-expansion-relative-to-293k` scaling on `SpiralSpring`
/// (`lambda^3`), axial `SpringBeam` (`lambda^1`), `Gear` and revolute `Box`
/// (`lambda^2` at conserved mass), plus named refusals.
#[test]
#[allow(clippy::too_many_lines)]
fn thermal_expansion_and_young_modulus_scaling_and_refusals() {
    let eps_293 = 7.5e-7_f64;
    let eps_275 = -2.75e-4_f64;
    let lambda_want = (1.0 + eps_275) / (1.0 + eps_293);
    let e_275 = 201.0e9_f64;
    let rho_0 = 8250.0_f64;

    let mut sp_claims = ClaimSet::new();
    sp_claims
        .insert_claim(curve_claim(
            "young-modulus",
            "temperature",
            vec![(275.0, e_275), (293.0, 199.5e9)],
            MODULUS,
            "synth-v3-E",
        ))
        .unwrap();
    sp_claims
        .insert_claim(curve_claim(
            "linear-expansion-relative-to-293k",
            "temperature",
            vec![(275.0, eps_275), (293.0, eps_293)],
            Dims::NONE,
            "synth-v3-eps",
        ))
        .unwrap();
    let sp_card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "synth-spring".to_owned(),
            phase: "solid".to_owned(),
            process: "test".to_owned(),
            revision: 0,
        },
        sp_claims,
        Vec::new(),
    )
    .unwrap();

    let mut rho_claims = ClaimSet::new();
    rho_claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("density", DENSITY),
            value: PropertyValue::Scalar {
                value: rho_0,
                dims: DENSITY,
            },
            validity: ValidityDomain::unconstrained().with("temperature", 293.15, 293.15),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: Vec::new(),
            provenance: prov("synth-rho-293k"),
        })
        .unwrap();
    let rho_card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "synth-rho".to_owned(),
            phase: "solid".to_owned(),
            process: "test".to_owned(),
            revision: 0,
        },
        rho_claims,
        Vec::new(),
    )
    .unwrap();

    let mut cards = CardStore::new();
    let sp_hash = cards.insert_material(sp_card);
    let rho_hash = cards.insert_material(rho_card);
    let steel_hash = cards.insert_material(steel_card());

    let query_at_t = |card: ContentHash, t: f64, layer: Option<u32>| MaterialRef {
        card,
        query_point: vec![(
            ParameterKey::new("temperature", TEMPERATURE),
            QtyAny::new(t, TEMPERATURE),
        )],
        frame: FrameId(0),
        layer,
        unknown: Vec::new(),
    };

    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("thermal_scaling"))
        .unwrap();
    let balance = catalog
        .declare(EntityDeclaration::part(root, "balance"))
        .unwrap();
    let hairspring = catalog
        .declare(EntityDeclaration::part(root, "hairspring"))
        .unwrap();
    let rod = catalog
        .declare(EntityDeclaration::part(root, "axial_rod"))
        .unwrap();
    let slider = catalog
        .declare(EntityDeclaration::part(root, "slider"))
        .unwrap();
    let gear = catalog
        .declare(EntityDeclaration::part(root, "gear"))
        .unwrap();

    let scenario = base_scenario("thermal_scaling");
    let draft = DraftAssembly::admit(
        DraftAssemblyInput {
            name: "thermal_scaling".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: fixed_time_plan(0.01, 1.0e-3),
            parts: vec![
                DraftPartDecl {
                    name: "balance".to_owned(),
                    entity: balance,
                    kind: DraftPartKind::RigidBody,
                    geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                        lx: QtyAny::new(0.01, LENGTH),
                        ly: QtyAny::new(0.01, LENGTH),
                        lz: QtyAny::new(0.001, LENGTH),
                    }),
                    materials: vec![
                        query_at_t(rho_hash, 293.15, None),
                        query_at_t(sp_hash, 275.0, Some(1)),
                    ],
                    physics: BTreeSet::from([PhysicsDomain::Mechanics]),
                    fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                    uncertainty: Vec::new(),
                    initial: None,
                    nuclear_data: None,
                    gravcomp: None,
                },
                DraftPartDecl {
                    name: "hairspring".to_owned(),
                    entity: hairspring,
                    kind: DraftPartKind::SpringBeam,
                    geometry: DraftGeometrySource::SpiralSpring(
                        fs_scenario::assembly::draft::SpiralSpringGenerator {
                            inner_radius: QtyAny::new(0.0005, LENGTH),
                            outer_radius: QtyAny::new(0.0025, LENGTH),
                            turns: 12.0,
                            blade_thickness: QtyAny::new(5.0e-5, LENGTH),
                            blade_height: QtyAny::new(3.0e-4, LENGTH),
                        },
                    ),
                    materials: vec![query_at_t(sp_hash, 275.0, None)],
                    physics: BTreeSet::from([PhysicsDomain::Mechanics]),
                    fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                    uncertainty: Vec::new(),
                    initial: None,
                    nuclear_data: None,
                    gravcomp: None,
                },
                DraftPartDecl {
                    name: "axial_rod".to_owned(),
                    entity: rod,
                    kind: DraftPartKind::SpringBeam,
                    geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                        lx: QtyAny::new(0.1, LENGTH),
                        ly: QtyAny::new(0.01, LENGTH),
                        lz: QtyAny::new(0.01, LENGTH),
                    }),
                    materials: vec![query_at_t(sp_hash, 275.0, None)],
                    physics: BTreeSet::from([PhysicsDomain::Mechanics]),
                    fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                    uncertainty: Vec::new(),
                    initial: None,
                    nuclear_data: None,
                    gravcomp: None,
                },
                DraftPartDecl {
                    name: "slider".to_owned(),
                    entity: slider,
                    kind: DraftPartKind::RigidBody,
                    geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                        lx: QtyAny::new(0.02, LENGTH),
                        ly: QtyAny::new(0.02, LENGTH),
                        lz: QtyAny::new(0.02, LENGTH),
                    }),
                    materials: vec![query_at_t(rho_hash, 293.15, None)],
                    physics: BTreeSet::from([PhysicsDomain::Mechanics]),
                    fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                    uncertainty: Vec::new(),
                    initial: None,
                    nuclear_data: None,
                    gravcomp: None,
                },
                DraftPartDecl {
                    name: "gear".to_owned(),
                    entity: gear,
                    kind: DraftPartKind::RigidBody,
                    geometry: DraftGeometrySource::Gear(GearGenerator {
                        teeth: 20,
                        module: QtyAny::new(0.001, LENGTH),
                        face_width: QtyAny::new(0.002, LENGTH),
                        pressure_angle: QtyAny::dimensionless(20.0_f64.to_radians()),
                        profile_shift: 0.0,
                        bore_radius: QtyAny::new(0.002, LENGTH),
                        tip_relief: None,
                        tip_relief_start: None,
                        profile_crowning: None,
                    }),
                    materials: vec![
                        query_at_t(rho_hash, 293.15, None),
                        query_at_t(sp_hash, 275.0, Some(1)),
                    ],
                    physics: BTreeSet::from([PhysicsDomain::Mechanics]),
                    fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                    uncertainty: Vec::new(),
                    initial: None,
                    nuclear_data: None,
                    gravcomp: None,
                },
            ],
            joints: vec![
                JointDecl {
                    name: "staff".to_owned(),
                    parent: root,
                    child: balance,
                    frame: FrameId(0),
                    kind: JointKind::Revolute,
                    axis: [0.0, 0.0, 1.0],
                    pitch: None,
                    limits: None,
                    damping: None,
                    stiffness: None,
                    spring: Some(hairspring),
                    rest: None,
                    armature: None,
                    frictionloss: None,
                },
                JointDecl {
                    name: "slide".to_owned(),
                    parent: root,
                    child: slider,
                    frame: FrameId(0),
                    kind: JointKind::Prismatic,
                    axis: [1.0, 0.0, 0.0],
                    pitch: None,
                    limits: None,
                    damping: None,
                    stiffness: None,
                    spring: Some(rod),
                    rest: None,
                    armature: None,
                    frictionloss: None,
                },
            ],
            gear_meshes: Vec::new(),
            interfaces: Vec::new(),
            sources: vec![SourceDecl {
                name: "gear_drive".to_owned(),
                target: SourceTarget::Port {
                    entity: gear,
                    port: "rotation".to_owned(),
                },
                history: TimeHistory::Constant(QtyAny::new(0.0, Dims([2, 1, -2, 0, 0, 0]))),
            }],
            controllers: Vec::new(),
            probes: Vec::new(),
        },
        &scenario,
    )
    .unwrap();

    let lowered = LoweringRegistry::with_kernel_defaults()
        .lower(&draft, &cards)
        .expect("thermal expansion lowering succeeds");
    lowered
        .receipt
        .verify_completeness()
        .expect("all thermal expansion parameters have provenance");

    let param = |part: &str, name: &str| -> f64 {
        lowered
            .receipt
            .components
            .iter()
            .find(|c| c.part_name == part)
            .unwrap()
            .parameter_sources
            .iter()
            .find(|p| p.parameter == name)
            .unwrap()
            .value
    };
    let pi = std::f64::consts::PI;
    let k_theta_want = e_275
        * (3.0e-4 * 5.0e-5_f64.powi(3) / (12.0 * 2.0 * pi * 0.0015 * 12.0))
        * lambda_want.powi(3);
    let k_axial_want = e_275 * ((0.01 * 0.01) / 0.1) * lambda_want;
    let m_bal_want = rho_0 * (0.01 * 0.01 * 0.001);
    let i_bal_want = m_bal_want * (0.01 * 0.01 + 0.01 * 0.01) / 12.0 * lambda_want.powi(2);
    let r_pitch = 20.0_f64 * 0.001 / 2.0;
    let r_bore = 0.002_f64;
    let i_gear_want =
        rho_0 * 0.5 * pi * 0.002 * (r_pitch.powi(4) - r_bore.powi(4)) * lambda_want.powi(2);

    assert!((param("hairspring", "thermal_expansion_scale") - lambda_want).abs() <= 1.0e-15);
    assert!(
        (param("hairspring", "torsional_stiffness") - k_theta_want).abs() <= 1.0e-14 * k_theta_want
    );
    assert!((param("axial_rod", "stiffness") - k_axial_want).abs() <= 1.0e-14 * k_axial_want);
    assert!((param("balance", "mass") - m_bal_want).abs() <= 1.0e-15 * m_bal_want);
    assert!((param("balance", "moment_of_inertia") - i_bal_want).abs() <= 1.0e-14 * i_bal_want);
    assert!((param("gear", "moment_of_inertia") - i_gear_want).abs() <= 1.0e-14 * i_gear_want);

    // Refusal 1: explicit layer-1 expansion card lacking `linear-expansion-relative-to-293k`.
    let mut bad_input = draft.input().clone();
    bad_input.parts = vec![bad_input.parts[0].clone()];
    bad_input.parts[0].materials[1] = MaterialRef {
        card: steel_hash,
        query_point: vec![(
            ParameterKey::new("T", TEMPERATURE),
            QtyAny::new(275.0, TEMPERATURE),
        )],
        frame: FrameId(0),
        layer: Some(1),
        unknown: Vec::new(),
    };
    bad_input.joints.clear();
    bad_input.sources.clear();
    let bad_draft = DraftAssembly::admit(bad_input, &scenario).unwrap();
    let err = LoweringRegistry::with_kernel_defaults()
        .lower(&bad_draft, &cards)
        .err()
        .expect("explicit expansion card without relative-expansion claim must refuse");
    assert!(
        format!("{err}").contains("linear-expansion-relative-to-293k"),
        "unexpected error: {err}"
    );

    // Refusal 2: non-positive thermal length ratio (1 + eps <= 0).
    let mut nonpos_claims = ClaimSet::new();
    nonpos_claims
        .insert_claim(curve_claim(
            "young-modulus",
            "temperature",
            vec![(275.0, 200.0e9), (293.0, 200.0e9)],
            MODULUS,
            "nonpos-E",
        ))
        .unwrap();
    nonpos_claims
        .insert_claim(curve_claim(
            "linear-expansion-relative-to-293k",
            "temperature",
            vec![(275.0, -1.0), (293.0, 0.0)],
            Dims::NONE,
            "nonpos-eps",
        ))
        .unwrap();
    let nonpos_hash = cards.insert_material(
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: "nonpos".to_owned(),
                phase: "solid".to_owned(),
                process: "test".to_owned(),
                revision: 0,
            },
            nonpos_claims,
            Vec::new(),
        )
        .unwrap(),
    );
    let mut nonpos_input = draft.input().clone();
    nonpos_input.parts = vec![nonpos_input.parts[2].clone()];
    nonpos_input.parts[0].materials = vec![query_at_t(nonpos_hash, 275.0, None)];
    nonpos_input.joints.clear();
    nonpos_input.sources.clear();
    let nonpos_draft = DraftAssembly::admit(nonpos_input, &scenario).unwrap();
    let err = LoweringRegistry::with_kernel_defaults()
        .lower(&nonpos_draft, &cards)
        .err()
        .expect("non-positive length ratio must refuse");
    assert!(
        format!("{err}").contains("non-positive length ratio"),
        "unexpected error: {err}"
    );
}

/// Bead `frankensim-rc-1109-root-3gc12.13.2`: lumped `ShearFilm` lowers
/// rotational (`mu J / h`) and translational (`mu A / h`) dampers from both
/// direct `dynamic_viscosity` and matched `(density, kinematic_viscosity)` oil
/// cards, while refusing two ground endpoints, mixed domains, and missing density.
#[test]
#[allow(clippy::too_many_lines)]
fn lumped_shear_film_lowers_rotational_and_translational_and_refuses_invalid() {
    let rho_oil = 876.0_f64;
    let nu_oil = 2.23e-4_f64;
    let mu_want = rho_oil * nu_oil;
    let kin_dims = Dims([2, 0, -1, 0, 0, 0]);
    let mut oil_claims = ClaimSet::new();
    oil_claims
        .insert_claim(scalar_claim("density", rho_oil, DENSITY, "oil-rho"))
        .unwrap();
    oil_claims
        .insert_claim(scalar_claim(
            "kinematic_viscosity",
            nu_oil,
            kin_dims,
            "oil-nu",
        ))
        .unwrap();
    let oil_card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "synth-oil".to_owned(),
            phase: "liquid".to_owned(),
            process: "test".to_owned(),
            revision: 0,
        },
        oil_claims,
        Vec::new(),
    )
    .unwrap();

    let mut nu_only_claims = ClaimSet::new();
    nu_only_claims
        .insert_claim(scalar_claim(
            "kinematic_viscosity",
            nu_oil,
            kin_dims,
            "nu-only",
        ))
        .unwrap();
    let nu_only_card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "nu-only".to_owned(),
            phase: "liquid".to_owned(),
            process: "test".to_owned(),
            revision: 0,
        },
        nu_only_claims,
        Vec::new(),
    )
    .unwrap();

    let mut cards = CardStore::new();
    let steel_hash = cards.insert_material(steel_card());
    let oil_hash = cards.insert_material(oil_card);
    let nu_only_hash = cards.insert_material(nu_only_card);

    let area = 1.2e-5_f64;
    let gap = 5.0e-6_f64;
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("lumped_oil"))
        .unwrap();
    let rotor = catalog
        .declare(EntityDeclaration::part(root, "rotor"))
        .unwrap();
    let slider = catalog
        .declare(EntityDeclaration::part(root, "slider"))
        .unwrap();
    let plate = catalog
        .declare(EntityDeclaration::part(root, "plate"))
        .unwrap();
    let r_a = catalog
        .declare(EntityDeclaration::surface(rotor, "r_a"))
        .unwrap();
    let p_r = catalog
        .declare(EntityDeclaration::surface(plate, "p_r"))
        .unwrap();
    let s_a = catalog
        .declare(EntityDeclaration::surface(slider, "s_a"))
        .unwrap();
    let p_s = catalog
        .declare(EntityDeclaration::surface(plate, "p_s"))
        .unwrap();
    let if_rot = catalog
        .declare(EntityDeclaration::interface(
            root,
            "pivot_oil",
            InterfacePair::ordered(r_a, p_r),
        ))
        .unwrap();
    let if_lin = catalog
        .declare(EntityDeclaration::interface(
            root,
            "slide_oil",
            InterfacePair::ordered(s_a, p_s),
        ))
        .unwrap();

    let film = |card: ContentHash| DraftInterfaceKind::ShearFilm {
        third_body: ThirdBodyDecl {
            material_card: card,
            film_thickness: QtyAny::new(gap, LENGTH),
            query_point: vec![(
                ParameterKey::new("T", TEMPERATURE),
                QtyAny::new(273.15, TEMPERATURE),
            )],
        },
        state: vec![(ParameterKey::new("area", AREA), QtyAny::new(area, AREA))],
    };

    let scenario = base_scenario("lumped_oil");
    let draft = DraftAssembly::admit(
        DraftAssemblyInput {
            name: "lumped_oil".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: fixed_time_plan(0.01, 1.0e-3),
            parts: vec![
                DraftPartDecl {
                    name: "rotor".to_owned(),
                    entity: rotor,
                    kind: DraftPartKind::RigidBody,
                    geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                        lx: QtyAny::new(0.01, LENGTH),
                        ly: QtyAny::new(0.01, LENGTH),
                        lz: QtyAny::new(0.001, LENGTH),
                    }),
                    materials: vec![mat_ref(steel_hash)],
                    physics: BTreeSet::from([PhysicsDomain::Mechanics]),
                    fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                    uncertainty: Vec::new(),
                    initial: None,
                    nuclear_data: None,
                    gravcomp: None,
                },
                DraftPartDecl {
                    name: "slider".to_owned(),
                    entity: slider,
                    kind: DraftPartKind::RigidBody,
                    geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                        lx: QtyAny::new(0.02, LENGTH),
                        ly: QtyAny::new(0.02, LENGTH),
                        lz: QtyAny::new(0.02, LENGTH),
                    }),
                    materials: vec![mat_ref(steel_hash)],
                    physics: BTreeSet::from([PhysicsDomain::Mechanics]),
                    fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                    uncertainty: Vec::new(),
                    initial: None,
                    nuclear_data: None,
                    gravcomp: None,
                },
                DraftPartDecl {
                    name: "plate".to_owned(),
                    entity: plate,
                    kind: DraftPartKind::DrivenBody,
                    geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                        lx: QtyAny::new(0.05, LENGTH),
                        ly: QtyAny::new(0.05, LENGTH),
                        lz: QtyAny::new(0.002, LENGTH),
                    }),
                    materials: Vec::new(),
                    physics: BTreeSet::from([PhysicsDomain::Mechanics]),
                    fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                    uncertainty: Vec::new(),
                    initial: None,
                    nuclear_data: None,
                    gravcomp: None,
                },
            ],
            joints: vec![
                JointDecl {
                    name: "staff".to_owned(),
                    parent: root,
                    child: rotor,
                    frame: FrameId(0),
                    kind: JointKind::Revolute,
                    axis: [0.0, 0.0, 1.0],
                    pitch: None,
                    limits: None,
                    damping: None,
                    stiffness: None,
                    spring: None,
                    rest: None,
                    armature: None,
                    frictionloss: None,
                },
                JointDecl {
                    name: "rail".to_owned(),
                    parent: root,
                    child: slider,
                    frame: FrameId(0),
                    kind: JointKind::Prismatic,
                    axis: [1.0, 0.0, 0.0],
                    pitch: None,
                    limits: None,
                    damping: None,
                    stiffness: None,
                    spring: None,
                    rest: None,
                    armature: None,
                    frictionloss: None,
                },
            ],
            gear_meshes: Vec::new(),
            interfaces: vec![
                DraftInterfaceDecl {
                    name: "pivot_oil".to_owned(),
                    entity: if_rot,
                    feature_a: r_a,
                    feature_b: p_r,
                    kind: film(oil_hash),
                },
                DraftInterfaceDecl {
                    name: "slide_oil".to_owned(),
                    entity: if_lin,
                    feature_a: s_a,
                    feature_b: p_s,
                    kind: film(oil_hash),
                },
            ],
            sources: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
        },
        &scenario,
    )
    .unwrap();

    let lowered = LoweringRegistry::with_kernel_defaults()
        .lower(&draft, &cards)
        .expect("lumped rotational and translational shear films lower");
    lowered.receipt.verify_completeness().unwrap();

    let if_param = |iface: &str, name: &str| -> f64 {
        lowered
            .receipt
            .interfaces
            .iter()
            .find(|i| i.interface_name == iface)
            .unwrap()
            .parameter_sources
            .iter()
            .find(|p| p.parameter == name)
            .unwrap()
            .value
    };
    let j_want = area * area / (2.0 * std::f64::consts::PI);
    let c_theta_want = mu_want * j_want / gap;
    let c_lin_want = mu_want * area / gap;
    assert!((if_param("pivot_oil", "dynamic_viscosity") - mu_want).abs() <= 1.0e-15);
    assert!((if_param("pivot_oil", "torsional_damping") - c_theta_want).abs() <= 1.0e-15);
    assert!((if_param("slide_oil", "damping") - c_lin_want).abs() <= 1.0e-15);

    // Refusal 1: kinematic_viscosity card without density.
    let mut bad1 = draft.input().clone();
    bad1.interfaces[0].kind = film(nu_only_hash);
    let err = LoweringRegistry::with_kernel_defaults()
        .lower(&DraftAssembly::admit(bad1, &scenario).unwrap(), &cards)
        .err()
        .expect("kinematic_viscosity without density must refuse");
    assert!(format!("{err}").contains("without `density`"), "{err}");

    // Refusal 2: mixing rotational and translational moving bodies.
    let mut bad2 = draft.input().clone();
    let if_mix = bad2
        .catalog
        .declare(EntityDeclaration::interface(
            root,
            "mixed_oil",
            InterfacePair::ordered(r_a, s_a),
        ))
        .unwrap();
    bad2.interfaces = vec![DraftInterfaceDecl {
        name: "mixed_oil".to_owned(),
        entity: if_mix,
        feature_a: r_a,
        feature_b: s_a,
        kind: film(oil_hash),
    }];
    let err = LoweringRegistry::with_kernel_defaults()
        .lower(&DraftAssembly::admit(bad2, &scenario).unwrap(), &cards)
        .err()
        .expect("mixed rotational/translational shear-film must refuse");
    assert!(
        format!("{err}").contains("cannot mix a turning body with a translating body"),
        "{err}"
    );
}

#[test]
fn acoustic_string_multi_mode_fuses_to_modal_bank() {
    let cards = CardStore::new();
    let registry = LoweringRegistry::with_kernel_defaults();
    let spec = AcousticAssemblySpec {
        name: "multimode_string_bank".to_owned(),
        sample_rate_hz: 48_000,
        ambient_temperature_k: 293.15,
        ambient_pressure_pa: 101_325.0,
        members: vec![AcousticMemberSpec {
            name: "a4_string".to_owned(),
            family: "string".to_owned(),
            material_card: None,
            parameters: BTreeMap::from([
                ("length_m".to_owned(), (0.65, LENGTH)),
                ("tension_n".to_owned(), (72.0, FORCE)),
                (
                    "linear_density_kg_m".to_owned(),
                    (0.0004, Dims([-1, 1, 0, 0, 0, 0])),
                ),
                ("modal_damping_n_s_m".to_owned(), (0.012, DAMPING)),
                ("mode_count".to_owned(), (8.0, Dims([0, 0, 0, 0, 0, 0]))),
                ("pluck_fraction".to_owned(), (0.25, Dims([0, 0, 0, 0, 0, 0]))),
            ]),
            coupled_to: None,
        }],
    };
    let mut lowered = registry
        .lower_acoustic_spec(&spec, &cards)
        .expect("8-mode acoustic string fuses to ModalBank");
    assert_eq!(
        lowered.receipt.acoustic_members[0].created_nodes,
        vec!["a4_string.modal_bank"]
    );
    let bank_id = lowered.node_map["a4_string.modal_bank"];
    let state = lowered
        .system
        .state::<fs_system::elements::ModalBankState>(bank_id)
        .expect("ModalBankState present");
    assert_eq!(state.mode_count(), 8);
    let gate = CancelGate::new();
    let dt = 1.0 / 48_000.0;
    for _ in 0..16 {
        with_cx(&gate, |cx| lowered.system.step(dt, cx).unwrap());
    }
    assert!(lowered.system.ledger().energy_residual_j().abs() <= 1.0e-12);

    // Planted invalid mode_count must refuse cleanly.
    let mut bad = spec.clone();
    bad.members[0]
        .parameters
        .insert("mode_count".to_owned(), (1.5, Dims([0, 0, 0, 0, 0, 0])));
    assert!(registry.lower_acoustic_spec(&bad, &cards).is_err());
}

#[test]
fn acoustic_coupled_multimode_string_to_plate_and_cavity_fuse_to_modal_banks() {
    let cards = CardStore::new();
    let registry = LoweringRegistry::with_kernel_defaults();
    let dimensionless = Dims([0, 0, 0, 0, 0, 0]);
    let spec = AcousticAssemblySpec {
        name: "coupled_string_soundboard_cavity".to_owned(),
        sample_rate_hz: 48_000,
        ambient_temperature_k: 293.15,
        ambient_pressure_pa: 101_325.0,
        members: vec![
            AcousticMemberSpec {
                name: "soundboard".to_owned(),
                family: "plate".to_owned(),
                material_card: None,
                parameters: BTreeMap::from([
                    ("modal_mass_kg".to_owned(), (0.18, Dims([0, 1, 0, 0, 0, 0]))),
                    ("modal_frequency_hz".to_owned(), (196.0, FREQUENCY)),
                    ("modal_damping_n_s_m".to_owned(), (0.35, DAMPING)),
                    ("mode_count".to_owned(), (6.0, dimensionless)),
                    ("aspect_ratio".to_owned(), (1.3, dimensionless)),
                    ("strike_x_fraction".to_owned(), (0.37, dimensionless)),
                    ("strike_y_fraction".to_owned(), (0.29, dimensionless)),
                ]),
                coupled_to: None,
            },
            AcousticMemberSpec {
                name: "e2_string".to_owned(),
                family: "string".to_owned(),
                material_card: None,
                parameters: BTreeMap::from([
                    ("length_m".to_owned(), (0.65, LENGTH)),
                    ("tension_n".to_owned(), (72.0, FORCE)),
                    (
                        "linear_density_kg_m".to_owned(),
                        (0.0004, Dims([-1, 1, 0, 0, 0, 0])),
                    ),
                    ("modal_damping_n_s_m".to_owned(), (0.012, DAMPING)),
                    ("mode_count".to_owned(), (8.0, dimensionless)),
                    ("pluck_fraction".to_owned(), (0.25, dimensionless)),
                    ("bridge_fraction".to_owned(), (0.12, dimensionless)),
                    ("bridge_stiffness_n_m".to_owned(), (5_000.0, STIFFNESS)),
                ]),
                coupled_to: Some("soundboard".to_owned()),
            },
            AcousticMemberSpec {
                name: "air_box".to_owned(),
                family: "cavity".to_owned(),
                material_card: None,
                parameters: BTreeMap::from([
                    (
                        "acoustic_compliance_m5_n".to_owned(),
                        (1.2e-7, Dims([4, -1, 2, 0, 0, 0])),
                    ),
                    ("fundamental_frequency_hz".to_owned(), (110.0, FREQUENCY)),
                    ("modal_damping".to_owned(), (1.5, dimensionless)),
                    ("mode_count".to_owned(), (4.0, dimensionless)),
                ]),
                coupled_to: None,
            },
        ],
    };
    let mut lowered = registry
        .lower_acoustic_spec(&spec, &cards)
        .expect("coupled multi-mode string + plate + multi-mode cavity fuse cleanly");
    assert_eq!(
        lowered.receipt.acoustic_members[0].created_nodes,
        vec!["soundboard.modal_bank"]
    );
    assert_eq!(
        lowered.receipt.acoustic_members[1].created_nodes,
        vec!["e2_string.modal_bank", "e2_string.bridge_spring"]
    );
    assert_eq!(
        lowered.receipt.acoustic_members[2].created_nodes,
        vec!["air_box.modal_bank"]
    );

    let board_id = lowered.node_map["soundboard.modal_bank"];
    let string_id = lowered.node_map["e2_string.modal_bank"];
    let cavity_id = lowered.node_map["air_box.modal_bank"];
    assert_eq!(
        lowered
            .system
            .state::<fs_system::elements::ModalBankState>(board_id)
            .unwrap()
            .mode_count(),
        6
    );
    assert_eq!(
        lowered
            .system
            .state::<fs_system::elements::ModalBankState>(string_id)
            .unwrap()
            .mode_count(),
        8
    );
    assert_eq!(
        lowered
            .system
            .state::<fs_system::elements::ModalBankState>(cavity_id)
            .unwrap()
            .mode_count(),
        4
    );

    // Step through transient with exact conservation.
    let gate = CancelGate::new();
    let dt = 1.0 / 48_000.0;
    for _ in 0..24 {
        with_cx(&gate, |cx| lowered.system.step(dt, cx).unwrap());
    }
    assert!(lowered.system.ledger().energy_residual_j().abs() <= 1.0e-12);

    // Planted invalid bridge_fraction (outside (0, 1)) refuses cleanly.
    let mut bad_bridge = spec.clone();
    bad_bridge.members[1]
        .parameters
        .insert("bridge_fraction".to_owned(), (1.0, dimensionless));
    assert!(registry.lower_acoustic_spec(&bad_bridge, &cards).is_err());

    // Planted invalid plate aspect_ratio (<= 0) refuses cleanly.
    let mut bad_aspect = spec.clone();
    bad_aspect.members[0]
        .parameters
        .insert("aspect_ratio".to_owned(), (-0.5, dimensionless));
    assert!(registry.lower_acoustic_spec(&bad_aspect, &cards).is_err());

    // Planted invalid cavity fundamental_frequency_hz (<= 0) refuses cleanly.
    let mut bad_cavity = spec.clone();
    bad_cavity.members[2]
        .parameters
        .insert("fundamental_frequency_hz".to_owned(), (0.0, FREQUENCY));
    assert!(registry.lower_acoustic_spec(&bad_cavity, &cards).is_err());
}

#[test]
fn acoustic_stiff_string_dispersion_and_multi_mode_duct_oracles() {
    let cards = CardStore::new();
    let registry = LoweringRegistry::with_kernel_defaults();
    let dimensionless = Dims([0, 0, 0, 0, 0, 0]);
    let time_dims = Dims([0, 0, 1, 0, 0, 0]);
    let ei_dims = Dims([3, 1, -2, 0, 0, 0]);
    let inertance_dims = Dims([-4, 1, 0, 0, 0, 0]);
    let compliance_dims = Dims([4, -1, 2, 0, 0, 0]);
    let pi = std::f64::consts::PI;

    // Steinway Model D A3 (MIDI 57) from Chabassier & Durufle (2012) RT-0425:
    // L = 0.773 m, d = 1.027 mm, E = 2.02e11 Pa, rho = 7850 kg/m^3, T = 755 N.
    let length_m = 0.773_f64;
    let diameter_m = 1.027e-3_f64;
    let young_pa = 2.02e11_f64;
    let rho = 7850.0_f64;
    let tension_n = 755.0_f64;
    let area = 0.25 * pi * diameter_m * diameter_m;
    let linear_density = rho * area;
    let moment_i = pi * diameter_m.powi(4) / 64.0;
    let ei = young_pa * moment_i;
    let expected_b = pi * pi * ei / (tension_n * length_m * length_m);
    let f1_ideal = 0.5 / length_m * (tension_n / linear_density).sqrt();
    let beta_kv = 5.0e-7_f64;

    let stiff_spec = AcousticAssemblySpec {
        name: "steinway_a3_stiff_string".to_owned(),
        sample_rate_hz: 96_000,
        ambient_temperature_k: 293.15,
        ambient_pressure_pa: 101_325.0,
        members: vec![AcousticMemberSpec {
            name: "a3".to_owned(),
            family: "string".to_owned(),
            material_card: None,
            parameters: BTreeMap::from([
                ("length_m".to_owned(), (length_m, LENGTH)),
                ("tension_n".to_owned(), (tension_n, FORCE)),
                (
                    "linear_density_kg_m".to_owned(),
                    (linear_density, Dims([-1, 1, 0, 0, 0, 0])),
                ),
                ("modal_damping_n_s_m".to_owned(), (0.0, DAMPING)),
                ("bending_stiffness_n_m2".to_owned(), (ei, ei_dims)),
                ("stiffness_damping_s".to_owned(), (beta_kv, time_dims)),
                ("mode_count".to_owned(), (16.0, dimensionless)),
                ("pluck_fraction".to_owned(), (0.093 / length_m, dimensionless)),
            ]),
            coupled_to: None,
        }],
    };
    let mut lowered_string = registry
        .lower_acoustic_spec(&stiff_spec, &cards)
        .expect("stiff A3 string lowers cleanly");
    let receipt_b = lowered_string.receipt.acoustic_members[0]
        .parameter_sources
        .iter()
        .find(|r| r.parameter == "inharmonicity_b")
        .expect("derived inharmonicity_b recorded in provenance receipt")
        .value;
    assert!((receipt_b - expected_b).abs() <= 1.0e-15);

    // Measure emergent mode-16 oscillation against exact implicit-midpoint dispersion
    // by displacing mode 1 and mode 16 and stepping with undamped stiffness check first.
    let mut undamped_spec = stiff_spec.clone();
    undamped_spec.members[0]
        .parameters
        .remove("stiffness_damping_s");
    let mut undamped = registry
        .lower_acoustic_spec(&undamped_spec, &cards)
        .expect("undamped stiff A3 lowers cleanly");
    let sid = undamped.node_map["a3.modal_bank"];
    {
        let mut st = fs_system::elements::ModalBankState::zeros(16);
        st.displacement[0] = 1.0e-4;
        st.displacement[15] = 1.0e-4;
        undamped.system.set_accepted_state(sid, st).unwrap();
    }
    let gate = CancelGate::new();
    let dt = 1.0 / 192_000.0;
    let steps = 60_usize;
    for _ in 0..steps {
        with_cx(&gate, |cx| undamped.system.step(dt, cx).unwrap());
    }
    let st_after = undamped
        .system
        .state::<fs_system::elements::ModalBankState>(sid)
        .unwrap();
    let t_total = steps as f64 * dt;
    let w1_exact = 2.0 * pi * f1_ideal * (1.0 + expected_b).sqrt();
    let w16_exact = 2.0 * pi * 16.0 * f1_ideal * (1.0 + 256.0 * expected_b).sqrt();
    let w1_mid = (2.0 / dt) * (0.5 * w1_exact * dt).atan();
    let w16_mid = (2.0 / dt) * (0.5 * w16_exact * dt).atan();
    assert!(
        (st_after.displacement[0] - 1.0e-4 * (w1_mid * t_total).cos()).abs() <= 1.0e-15,
        "mode 1 must track stiff Euler-Bernoulli midpoint solution"
    );
    assert!(
        (st_after.displacement[15] - 1.0e-4 * (w16_mid * t_total).cos()).abs() <= 1.0e-14,
        "mode 16 must reflect +53 cents inharmonic stretch (B={expected_b:.6e})"
    );
    assert!(undamped.system.ledger().energy_residual_j().abs() <= 1.0e-13);

    // With Kelvin-Voigt stiffness damping, mode 16 must decay strictly faster than mode 1.
    let did = lowered_string.node_map["a3.modal_bank"];
    {
        let mut st = fs_system::elements::ModalBankState::zeros(16);
        st.displacement[0] = 1.0e-4;
        st.displacement[15] = 1.0e-4;
        lowered_string.system.set_accepted_state(did, st).unwrap();
    }
    for _ in 0..200 {
        with_cx(&gate, |cx| lowered_string.system.step(dt, cx).unwrap());
    }
    let st_d = lowered_string
        .system
        .state::<fs_system::elements::ModalBankState>(did)
        .unwrap();
    let m_mode = 0.5 * linear_density * length_m;
    let e1_ratio = (0.5 * m_mode * st_d.velocity[0].powi(2)
        + 0.5 * m_mode * w1_exact.powi(2) * st_d.displacement[0].powi(2))
        / (0.5 * m_mode * w1_exact.powi(2) * 1.0e-8);
    let e16_ratio = (0.5 * m_mode * st_d.velocity[15].powi(2)
        + 0.5 * m_mode * w16_exact.powi(2) * st_d.displacement[15].powi(2))
        / (0.5 * m_mode * w16_exact.powi(2) * 1.0e-8);
    assert!(
        e16_ratio < e1_ratio * 0.9,
        "Kelvin-Voigt damping must attenuate mode 16 ({e16_ratio}) faster than mode 1 ({e1_ratio})"
    );
    assert!(lowered_string.system.ledger().energy_residual_j().abs() <= 1.0e-13);

    // Over-specifying both bending_stiffness_n_m2 and inharmonicity_b must refuse cleanly.
    let mut over_spec = stiff_spec.clone();
    over_spec.members[0]
        .parameters
        .insert("inharmonicity_b".to_owned(), (expected_b, dimensionless));
    assert!(registry.lower_acoustic_spec(&over_spec, &cards).is_err());

    // Multi-mode closed-open clarinet bore duct (odd harmonics 1, 3, 5, 7 + Pierce sqrt(f) loss)
    // coupled to a lumped mouthpiece compliance cavity.
    let f1_clarinet = 146.83_f64; // D3 concert
    let l_duct = 4_500.0_f64;
    let r_duct = 250.0_f64;
    let duct_spec = AcousticAssemblySpec {
        name: "clarinet_bore_multimode".to_owned(),
        sample_rate_hz: 96_000,
        ambient_temperature_k: 300.15,
        ambient_pressure_pa: 101_325.0,
        members: vec![
            AcousticMemberSpec {
                name: "mouthpiece".to_owned(),
                family: "cavity".to_owned(),
                material_card: None,
                parameters: BTreeMap::from([(
                    "acoustic_compliance_m5_n".to_owned(),
                    (8.0e-11, compliance_dims),
                )]),
                coupled_to: None,
            },
            AcousticMemberSpec {
                name: "bore".to_owned(),
                family: "duct".to_owned(),
                material_card: None,
                parameters: BTreeMap::from([
                    ("acoustic_inertance_kg_m4".to_owned(), (l_duct, inertance_dims)),
                    ("viscothermal_resistance".to_owned(), (r_duct, dimensionless)),
                    ("fundamental_frequency_hz".to_owned(), (f1_clarinet, FREQUENCY)),
                    ("end_condition".to_owned(), (1.0, dimensionless)), // closed-open
                    ("viscothermal_sqrt_scaling".to_owned(), (1.0, dimensionless)),
                    ("mode_count".to_owned(), (4.0, dimensionless)),
                ]),
                coupled_to: Some("mouthpiece".to_owned()),
            },
        ],
    };
    let mut lowered_duct = registry
        .lower_acoustic_spec(&duct_spec, &cards)
        .expect("multi-mode closed-open duct coupled to cavity lowers cleanly");
    assert_eq!(
        lowered_duct.receipt.acoustic_members[1].created_nodes,
        vec!["bore.modal_bank"]
    );
    let bore_id = lowered_duct.node_map["bore.modal_bank"];
    assert_eq!(
        lowered_duct
            .system
            .state::<fs_system::elements::ModalBankState>(bore_id)
            .unwrap()
            .mode_count(),
        4
    );
    for _ in 0..32 {
        with_cx(&gate, |cx| lowered_duct.system.step(dt, cx).unwrap());
    }
    assert!(lowered_duct.system.ledger().energy_residual_j().abs() <= 1.0e-12);

    // Uncoupled undamped closed-open duct must verify exact odd-harmonic ratio f_2 / f_1 = 3.
    let free_clarinet = AcousticAssemblySpec {
        name: "clarinet_bore_free".to_owned(),
        sample_rate_hz: 192_000,
        ambient_temperature_k: 300.15,
        ambient_pressure_pa: 101_325.0,
        members: vec![AcousticMemberSpec {
            name: "bore".to_owned(),
            family: "duct".to_owned(),
            material_card: None,
            parameters: BTreeMap::from([
                ("acoustic_inertance_kg_m4".to_owned(), (l_duct, inertance_dims)),
                ("viscothermal_resistance".to_owned(), (0.0, dimensionless)),
                ("fundamental_frequency_hz".to_owned(), (f1_clarinet, FREQUENCY)),
                ("end_condition".to_owned(), (1.0, dimensionless)),
                ("mode_count".to_owned(), (4.0, dimensionless)),
            ]),
            coupled_to: None,
        }],
    };
    let mut free_low = registry.lower_acoustic_spec(&free_clarinet, &cards).unwrap();
    let fbid = free_low.node_map["bore.modal_bank"];
    {
        let mut st = fs_system::elements::ModalBankState::zeros(4);
        st.displacement[0] = 1.0e-6;
        st.displacement[1] = 1.0e-6; // 3 * f1
        st.displacement[2] = 1.0e-6; // 5 * f1
        free_low.system.set_accepted_state(fbid, st).unwrap();
    }
    for _ in 0..80 {
        with_cx(&gate, |cx| free_low.system.step(dt, cx).unwrap());
    }
    let st_b = free_low
        .system
        .state::<fs_system::elements::ModalBankState>(fbid)
        .unwrap();
    let t_b = 80.0 * dt;
    for (idx, odd) in [(0usize, 1.0_f64), (1, 3.0), (2, 5.0)] {
        let w = 2.0 * pi * odd * f1_clarinet;
        let w_mid = (2.0 / dt) * (0.5 * w * dt).atan();
        assert!(
            (st_b.displacement[idx] - 1.0e-6 * (w_mid * t_b).cos()).abs() <= 1.0e-16,
            "closed-open mode {idx} must oscillate at harmonic {odd}*f1"
        );
    }

    // Damped closed-open duct with Pierce sqrt(f) scaling: mode 3 (5*f1) must decay
    // faster than mode 1 (1*f1) at rate ratio sqrt(5).
    let mut damped_clarinet = free_clarinet.clone();
    damped_clarinet.members[0]
        .parameters
        .insert("viscothermal_resistance".to_owned(), (1.5e6, dimensionless));
    let mut damped_low = registry
        .lower_acoustic_spec(&damped_clarinet, &cards)
        .unwrap();
    let dbid = damped_low.node_map["bore.modal_bank"];
    {
        let mut st = fs_system::elements::ModalBankState::zeros(4);
        st.displacement[0] = 1.0e-6;
        st.displacement[2] = 1.0e-6;
        damped_low.system.set_accepted_state(dbid, st).unwrap();
    }
    for _ in 0..160 {
        with_cx(&gate, |cx| damped_low.system.step(dt, cx).unwrap());
    }
    let st_db = damped_low
        .system
        .state::<fs_system::elements::ModalBankState>(dbid)
        .unwrap();
    let wd0 = 2.0 * pi * f1_clarinet;
    let wd2 = 2.0 * pi * 5.0 * f1_clarinet;
    let ed0_ratio = (0.5 * l_duct * st_db.velocity[0].powi(2)
        + 0.5 * l_duct * wd0.powi(2) * st_db.displacement[0].powi(2))
        / (0.5 * l_duct * wd0.powi(2) * 1.0e-12);
    let ed2_ratio = (0.5 * l_duct * st_db.velocity[2].powi(2)
        + 0.5 * l_duct * wd2.powi(2) * st_db.displacement[2].powi(2))
        / (0.5 * l_duct * wd2.powi(2) * 1.0e-12);
    assert!(
        ed2_ratio < ed0_ratio * 0.9,
        "Pierce sqrt(f) loss must attenuate 5*f1 ({ed2_ratio}) faster than f1 ({ed0_ratio})"
    );
    assert!(damped_low.system.ledger().energy_residual_j().abs() <= 1.0e-12);

    // Invalid duct end_condition and viscothermal_sqrt_scaling must refuse cleanly.
    let mut bad_end = free_clarinet.clone();
    bad_end.members[0]
        .parameters
        .insert("end_condition".to_owned(), (2.0, dimensionless));
    assert!(registry.lower_acoustic_spec(&bad_end, &cards).is_err());

    let mut bad_loss = free_clarinet.clone();
    bad_loss.members[0]
        .parameters
        .insert("viscothermal_sqrt_scaling".to_owned(), (0.5, dimensionless));
    assert!(registry.lower_acoustic_spec(&bad_loss, &cards).is_err());
}

#[test]
fn dry_clutch_interface_lowers_conserves_momentum_routes_heat_and_refuses_bad_inputs() {
    let torque = Dims([2, 1, -2, 0, 0, 0]);
    let vel = Dims([1, 0, -1, 0, 0, 0]);
    let q = QtyAny::new;

    let build_draft = |clamp_nm: f64,
                       clamp_dims: Dims,
                       slip_rad_s: f64,
                       ratio: Option<f64>,
                       third_body: Option<ContentHash>,
                       ground_both: bool,
                       translational_b: bool|
     -> (DraftAssembly, CardStore, f64, f64) {
        let mut cards = CardStore::new();
        let steel = cards.insert_material(steel_card());
        let mut claims = ClaimSet::new();
        claims
            .insert_claim(scalar_claim("clamp_torque", clamp_nm, clamp_dims, "test-clamp"))
            .unwrap();
        claims
            .insert_claim(scalar_claim("slip_scale", slip_rad_s, FREQUENCY, "test-slip"))
            .unwrap();
        if let Some(r) = ratio {
            claims
                .insert_claim(scalar_claim("shaft_ratio", r, Dims::NONE, "test-ratio"))
                .unwrap();
        }
        let clutch_card = cards
            .insert_interface("dry-clutch", interface_card(claims, "sintered-bronze"))
            .unwrap();
        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly("clutch_pair"))
            .unwrap();
        let a_id = catalog
            .declare(EntityDeclaration::part(root, "driver"))
            .unwrap();
        let b_id = catalog
            .declare(EntityDeclaration::part(root, "load"))
            .unwrap();
        let face_a = catalog
            .declare(EntityDeclaration::surface(a_id, "clutch_face_a"))
            .unwrap();
        let face_b = catalog
            .declare(EntityDeclaration::surface(b_id, "clutch_face_b"))
            .unwrap();
        let frame = catalog
            .declare(EntityDeclaration::part(root, "housing"))
            .unwrap();
        let ga_surf = catalog
            .declare(EntityDeclaration::surface(frame, "ground_a"))
            .unwrap();
        let gb_surf = catalog
            .declare(EntityDeclaration::surface(frame, "ground_b"))
            .unwrap();
        let (fa, fb) = if ground_both {
            (ga_surf, gb_surf)
        } else {
            (face_a, face_b)
        };
        let c_id = catalog
            .declare(EntityDeclaration::interface(
                root,
                "clutch",
                InterfacePair::ordered(fa, fb),
            ))
            .unwrap();

        let cyl = |r: f64, h: f64| {
            DraftGeometrySource::Primitive(PrimitiveShape::Cylinder {
                radius: q(r, LENGTH),
                height: q(h, LENGTH),
            })
        };
        let (ra, ha, rb, hb): (f64, f64, f64, f64) = (0.04, 0.02, 0.06, 0.02);
        let rho = 8000.0;
        let ia = 0.5 * rho * std::f64::consts::PI * ra.powi(4) * ha;
        let ib = 0.5 * rho * std::f64::consts::PI * rb.powi(4) * hb;

        let part_a = DraftPartDecl {
            name: "driver".to_owned(),
            entity: a_id,
            kind: DraftPartKind::RigidBody,
            geometry: cyl(ra, ha),
            materials: vec![mat_ref(steel)],
            physics: BTreeSet::from([PhysicsDomain::Mechanics]),
            fidelity: policy_rungs(vec![FidelityRung::Lumped]),
            uncertainty: Vec::new(),
            initial: Some(DraftInitialState {
                position: [q(0.0, LENGTH); 3],
                orientation: [1.0, 0.0, 0.0, 0.0],
                linear_velocity: [q(0.0, vel); 3],
                angular_velocity: [q(0.0, FREQUENCY), q(0.0, FREQUENCY), q(20.0, FREQUENCY)],
                temperature: None,
                fission_power: None,
            }),
            nuclear_data: None,
            gravcomp: None,
        };
        let part_b = DraftPartDecl {
            name: "load".to_owned(),
            entity: b_id,
            kind: DraftPartKind::RigidBody,
            geometry: cyl(rb, hb),
            materials: vec![mat_ref(steel)],
            physics: BTreeSet::from([PhysicsDomain::Mechanics]),
            fidelity: policy_rungs(vec![FidelityRung::Lumped]),
            uncertainty: Vec::new(),
            initial: Some(DraftInitialState {
                position: [q(0.0, LENGTH); 3],
                orientation: [1.0, 0.0, 0.0, 0.0],
                linear_velocity: [q(0.0, vel); 3],
                angular_velocity: [q(0.0, FREQUENCY); 3],
                temperature: None,
                fission_power: None,
            }),
            nuclear_data: None,
            gravcomp: None,
        };
        let mut joints = vec![JointDecl {
            name: "ja".to_owned(),
            kind: JointKind::Revolute,
            parent: root,
            child: a_id,
            frame: FrameId(0),
            axis: [0.0, 0.0, 1.0],
            pitch: None,
            limits: None,
            stiffness: None,
            damping: None,
            rest: None,
            spring: None,
            armature: None,
            frictionloss: None,
        }];
        if !translational_b {
            joints.push(JointDecl {
                name: "jb".to_owned(),
                kind: JointKind::Revolute,
                parent: root,
                child: b_id,
                frame: FrameId(0),
                axis: [0.0, 0.0, 1.0],
                pitch: None,
                limits: None,
                stiffness: None,
                damping: None,
                rest: None,
                spring: None,
                armature: None,
                frictionloss: None,
            });
        }
        let input = DraftAssemblyInput {
            name: "clutch_pair".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: fixed_time_plan(0.05, 1.0e-3),
            parts: vec![part_a, part_b],
            joints,
            gear_meshes: Vec::new(),
            interfaces: vec![DraftInterfaceDecl {
                name: "clutch".to_owned(),
                entity: c_id,
                feature_a: fa,
                feature_b: fb,
                kind: DraftInterfaceKind::MechanicalContact {
                    law_card: clutch_card,
                    third_body: third_body.map(|material_card| ThirdBodyDecl {
                        material_card,
                        film_thickness: q(1.0e-4, LENGTH),
                        query_point: Vec::new(),
                    }),
                    state: Vec::new(),
                },
            }],
            sources: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
        };
        let draft = DraftAssembly::admit(input, &base_scenario("clutch_pair")).unwrap();
        (draft, cards, ia, ib)
    };

    let registry = LoweringRegistry::with_kernel_defaults();
    let ratio = 1.5;
    let (draft, cards, ia, ib) = build_draft(0.02, torque, 0.25, Some(ratio), None, false, false);

    #[cfg(feature = "mbd-slices")]
    {
        let mut lowered = registry.lower(&draft, &cards).expect("lower dry-clutch");
        let na = lowered.node_map["driver"];
        let nb = lowered.node_map["load"];
        assert!(lowered.node_map.contains_key("interface.clutch"));
        let l0 = ratio * ia * 20.0;
        let ke0 = 0.5 * ia * 20.0 * 20.0;
        let gate = CancelGate::new();
        for _ in 0..50 {
            with_cx(&gate, |cx| lowered.system.step(1.0e-3, cx).unwrap());
        }
        let wa = lowered.system.state::<Motion>(na).unwrap().velocity_m_s;
        let wb = lowered.system.state::<Motion>(nb).unwrap().velocity_m_s;
        assert!(wa < 20.0 && wb > 0.0, "expected slip transfer: wa={wa}, wb={wb}");
        let l1 = ratio * ia * wa + ib * wb;
        assert!((l1 - l0).abs() <= 1e-12, "angular momentum drift: {l0} vs {l1}");
        let ke1 = 0.5 * ia * wa * wa + 0.5 * ib * wb * wb;
        let q_diss = lowered.system.ledger().total_dissipated_j();
        assert!((ke0 - ke1 - q_diss).abs() <= 1e-10, "KE drop vs dissipated_j mismatch");
        assert!(lowered.system.ledger().energy_residual_j().abs() <= 1e-10);
        assert!(lowered.system.ledger().entropy_generated_j_per_k() > 0.0);

        // Omitting shaft_ratio defaults cleanly to 1:1 coaxial coupling.
        let (coax_draft, coax_cards, ia_c, ib_c) =
            build_draft(0.02, torque, 0.25, None, None, false, false);
        let mut coax = registry.lower(&coax_draft, &coax_cards).expect("lower coaxial dry-clutch");
        with_cx(&gate, |cx| coax.system.step(1.0e-3, cx).unwrap());
        let wac = coax.system.state::<Motion>(coax.node_map["driver"]).unwrap().velocity_m_s;
        let wbc = coax.system.state::<Motion>(coax.node_map["load"]).unwrap().velocity_m_s;
        assert!((ia_c * wac + ib_c * wbc - ia_c * 20.0).abs() <= 1e-12);
    }
    #[cfg(not(feature = "mbd-slices"))]
    {
        let err = registry
            .lower(&draft, &cards)
            .err()
            .expect("must refuse dry-clutch without mbd-slices");
        assert!(err.to_string().contains("mbd-slices"), "unexpected error: {err}");
        let _ = (ia, ib);
    }

    // Invalid cards and endpoints refuse across all feature configurations.
    let fake_lub = hash_bytes(b"fake-lub");
    for bad in [
        build_draft(0.02, torque, 0.25, Some(1.0), Some(fake_lub), false, false),
        build_draft(0.02, LENGTH, 0.25, Some(1.0), None, false, false),
        build_draft(-0.1, torque, 0.25, Some(1.0), None, false, false),
        build_draft(0.02, torque, 0.0, Some(1.0), None, false, false),
        build_draft(0.02, torque, 0.25, Some(0.0), None, false, false),
        build_draft(0.02, torque, 0.25, Some(1.0), None, true, false),
        build_draft(0.02, torque, 0.25, Some(1.0), None, false, true),
    ] {
        assert!(registry.lower(&bad.0, &bad.1).is_err());
    }
}

#[cfg(feature = "slices")]
#[test]
fn piezo_solid_part_lowers_matches_ieee176_and_refuses_bad_inputs() {
    use fs_material::piezoelectric::component::PiezoState;
    use fs_material::piezoelectric::{
        COMPLIANCE_33_E_PROPERTY, COMPLIANCE_DIMS, PERMITTIVITY_33_T_PROPERTY,
        STRAIN_CHARGE_33_PROPERTY, STRAIN_CHARGE_DIMS,
    };
    use fs_system::lowering::owners::try_register_owner_defaults;

    let perm_dims = Dims([-3, -1, 4, 0, 2, 0]);
    let vel_dims = Dims([1, 0, -1, 0, 0, 0]);
    let current_dims = Dims([0, 0, 0, 0, 1, 0]);
    let (rho, s_e, d33, eps_t) = (7500.0_f64, 2.0e-11_f64, 4.0e-10_f64, 1.6e-8_f64);
    let q = QtyAny::new;

    let make_card = |include_d33: bool, eps_val: f64| -> MaterialCard {
        let mut claims = ClaimSet::new();
        claims
            .insert_claim(scalar_claim("density", rho, DENSITY, "piezo-rho"))
            .unwrap();
        claims
            .insert_claim(scalar_claim(
                COMPLIANCE_33_E_PROPERTY,
                s_e,
                COMPLIANCE_DIMS,
                "piezo-s33e",
            ))
            .unwrap();
        if include_d33 {
            claims
                .insert_claim(scalar_claim(
                    STRAIN_CHARGE_33_PROPERTY,
                    d33,
                    STRAIN_CHARGE_DIMS,
                    "piezo-d33",
                ))
                .unwrap();
        }
        claims
            .insert_claim(scalar_claim(
                PERMITTIVITY_33_T_PROPERTY,
                eps_val,
                perm_dims,
                "piezo-eps33t",
            ))
            .unwrap();
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: "PZT-synthetic".to_owned(),
                phase: "poled-ceramic".to_owned(),
                process: "sintered".to_owned(),
                revision: 0,
            },
            claims,
            Vec::new(),
        )
        .unwrap()
    };

    let build_draft = |shape: PrimitiveShape,
                       card: MaterialCard,
                       dup_mat: bool,
                       pos: [f64; 3],
                       vel: [f64; 3],
                       omega: [f64; 3],
                       current_ports: &[(&str, f64)]| {
        let mut cards = CardStore::new();
        let mat = cards.insert_material(card);
        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly("piezo_asm"))
            .unwrap();
        let bar = catalog
            .declare(EntityDeclaration::part(root, "bar"))
            .unwrap();
        let materials = if dup_mat {
            vec![mat_ref(mat), mat_ref(mat)]
        } else {
            vec![mat_ref(mat)]
        };
        let sources = current_ports
            .iter()
            .enumerate()
            .map(|(idx, (port, amps))| SourceDecl {
                name: format!("drive_{idx}"),
                target: SourceTarget::Port {
                    entity: bar,
                    port: (*port).to_owned(),
                },
                history: TimeHistory::Constant(q(*amps, current_dims)),
            })
            .collect();
        let input = DraftAssemblyInput {
            name: "piezo_asm".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: fixed_time_plan(1.2e-5, 1.0e-7),
            parts: vec![DraftPartDecl {
                name: "bar".to_owned(),
                entity: bar,
                kind: DraftPartKind::Solid,
                geometry: DraftGeometrySource::Primitive(shape),
                materials,
                physics: BTreeSet::from([PhysicsDomain::Mechanics, PhysicsDomain::Electromagnetics]),
                fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                uncertainty: Vec::new(),
                initial: Some(DraftInitialState {
                    position: pos.map(|v| q(v, LENGTH)),
                    orientation: [1.0, 0.0, 0.0, 0.0],
                    linear_velocity: vel.map(|v| q(v, vel_dims)),
                    angular_velocity: omega.map(|v| q(v, FREQUENCY)),
                    temperature: None,
                    fission_power: None,
                }),
                nuclear_data: None,
                gravcomp: None,
            }],
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            interfaces: Vec::new(),
            sources,
            controllers: Vec::new(),
            probes: Vec::new(),
        };
        (
            DraftAssembly::admit(input, &base_scenario("piezo_asm")).unwrap(),
            cards,
        )
    };

    let mut registry = LoweringRegistry::with_kernel_defaults();
    try_register_owner_defaults(&mut registry).expect("owner defaults must include piezo");
    let slot_components = registry
        .declared_components()
        .get("part:(solid, {mechanics, electromagnetics}, lumped)")
        .expect("piezo part slot must be registered");
    assert_eq!(
        slot_components,
        &vec![
            "fs_material::piezoelectric::component::PiezoTransducer".to_owned(),
            "fs_system::elements::Mass".to_owned(),
        ]
    );

    let (lx, ly, lz) = (0.02, 0.01, 0.01);
    let area = ly * lz;
    let mass_kg = rho * lx * area;
    let eps_axial = eps_t - d33 * d33 / s_e;
    let k_e = area / (s_e * lx);
    let c_s = eps_axial * area / lx;
    let alpha = (d33 / s_e) * (area / lx);
    let h = alpha / c_s;
    let k_d = k_e + alpha * alpha / c_s;
    let omega_p = (k_d / mass_kg).sqrt();
    let omega_s = (k_e / mass_kg).sqrt();
    let dt = 1.0e-7;
    let steps = 120usize;
    let theta = 2.0 * (0.5 * omega_p * dt).atan();
    let box_shape = PrimitiveShape::Box {
        lx: q(lx, LENGTH),
        ly: q(ly, LENGTH),
        lz: q(lz, LENGTH),
    };
    let gate = CancelGate::new_clock_free();

    // 1. Velocity-excited open-circuit bar (default 0 A fallback) hits exact
    //    IEEE Std 176 stiffened anti-resonance omega_p and direct voltage V = h * x_mass.
    let v0 = 0.02;
    let (draft_v, cards_v) = build_draft(
        box_shape.clone(),
        make_card(true, eps_t),
        false,
        [0.0; 3],
        [v0, 0.0, 0.0],
        [0.0; 3],
        &[],
    );
    let mut lowered_v = registry.lower(&draft_v, &cards_v).expect("lower piezo box");
    assert_eq!(lowered_v.receipt.total_property_receipts(), 4);
    let m_id = lowered_v.node_map["bar.mass"];
    let p_id = lowered_v.node_map["bar.piezo"];
    for _ in 0..steps {
        with_cx(&gate, |cx| lowered_v.system.step(dt, cx)).unwrap();
    }
    let x_end = lowered_v.system.state::<Motion>(m_id).unwrap().position_m;
    let pz_end = *lowered_v.system.state::<PiezoState>(p_id).unwrap();
    let amp = v0 / omega_p;
    let x_expected = amp * (steps as f64 * theta).sin();
    let x_short = (v0 / omega_s) * (steps as f64 * dt * omega_s).sin();
    assert!((x_end - x_expected).abs() <= 1.0e-11 * amp);
    assert!((x_end - x_short).abs() > 0.2 * amp);
    assert!((pz_end.extension_m + x_end).abs() <= 1.0e-14 * amp);
    assert!((pz_end.free_charge_c + alpha * pz_end.extension_m).abs() <= 1.0e-15);
    assert!((pz_end.free_charge_c / c_s - h * x_end).abs() <= 1.0e-11 * (h * amp));
    assert!(lowered_v.system.ledger().energy_residual_j().abs() <= 1.0e-12);
    assert_eq!(lowered_v.system.ledger().total_dissipated_j(), 0.0);

    // 2. Cylinder released from rest at nonzero x0 preserves electrically neutral
    //    Q(0) = 0 and oscillates symmetrically around x = 0 at omega_p (no sign bug).
    let x0 = 1.0e-6;
    let cyl_shape = PrimitiveShape::Cylinder {
        radius: q((area / std::f64::consts::PI).sqrt(), LENGTH),
        height: q(lx, LENGTH),
    };
    let (draft_x, cards_x) = build_draft(
        cyl_shape,
        make_card(true, eps_t),
        false,
        [x0, 0.0, 0.0],
        [0.0; 3],
        [0.0; 3],
        &[],
    );
    let mut lowered_x = registry
        .lower(&draft_x, &cards_x)
        .expect("lower piezo cylinder");
    let mx_id = lowered_x.node_map["bar.mass"];
    for _ in 0..steps {
        with_cx(&gate, |cx| lowered_x.system.step(dt, cx)).unwrap();
    }
    let xx_end = lowered_x.system.state::<Motion>(mx_id).unwrap().position_m;
    let xx_expected = x0 * (steps as f64 * theta).cos();
    assert!((xx_end - xx_expected).abs() <= 1.0e-11 * x0);
    assert!(lowered_x.system.ledger().energy_residual_j().abs() <= 1.0e-12);

    // 3. Converse actuation: constant current source overrides the 0 A fallback
    //    and extends the rod according to m x'' + k_D x = -h I_0 t.
    let i_drive = 1.0e-3;
    let (draft_i, cards_i) = build_draft(
        box_shape.clone(),
        make_card(true, eps_t),
        false,
        [0.0; 3],
        [0.0; 3],
        [0.0; 3],
        &[("current", i_drive)],
    );
    let mut lowered_i = registry
        .lower(&draft_i, &cards_i)
        .expect("lower current-driven piezo");
    let mi_id = lowered_i.node_map["bar.mass"];
    let pi_id = lowered_i.node_map["bar.piezo"];
    for _ in 0..100 {
        with_cx(&gate, |cx| lowered_i.system.step(dt, cx)).unwrap();
    }
    let t_end = 100.0 * dt;
    let xi_end = lowered_i.system.state::<Motion>(mi_id).unwrap().position_m;
    let pzi_end = *lowered_i.system.state::<PiezoState>(pi_id).unwrap();
    let xi_expected = -(h * i_drive / k_d) * (t_end - (omega_p * t_end).sin() / omega_p);
    assert!(
        (xi_end - xi_expected).abs() <= 1.0e-3 * xi_expected.abs(),
        "xi_end={xi_end:.6e} vs xi_expected={xi_expected:.6e}"
    );
    let q_total = pzi_end.free_charge_c + alpha * pzi_end.extension_m;
    assert!((q_total - i_drive * t_end).abs() <= 1.0e-11 * (i_drive * t_end));

    // 4. Explicit refusals: missing property, unstable k_33^2 = 1, Sphere,
    //    duplicate material cards, off-axis displacement, angular velocity,
    //    and duplicate electrical drive across port alias ("electrical" + "current").
    let unstable_eps = d33 * d33 / s_e;
    for bad in [
        build_draft(box_shape.clone(), make_card(false, eps_t), false, [0.0; 3], [0.0; 3], [0.0; 3], &[]),
        build_draft(box_shape.clone(), make_card(true, unstable_eps), false, [0.0; 3], [0.0; 3], [0.0; 3], &[]),
        build_draft(
            PrimitiveShape::Sphere { radius: q(0.01, LENGTH) },
            make_card(true, eps_t),
            false,
            [0.0; 3],
            [0.0; 3],
            [0.0; 3],
            &[],
        ),
        build_draft(box_shape.clone(), make_card(true, eps_t), true, [0.0; 3], [0.0; 3], [0.0; 3], &[]),
        build_draft(box_shape.clone(), make_card(true, eps_t), false, [0.0, 1.0e-6, 0.0], [0.0; 3], [0.0; 3], &[]),
        build_draft(box_shape.clone(), make_card(true, eps_t), false, [0.0; 3], [0.0; 3], [0.0, 0.0, 1.0], &[]),
        build_draft(
            box_shape,
            make_card(true, eps_t),
            false,
            [0.0; 3],
            [0.0; 3],
            [0.0; 3],
            &[("electrical", 1.0e-3), ("current", 1.0e-3)],
        ),
    ] {
        assert!(registry.lower(&bad.0, &bad.1).is_err());
    }
}

#[cfg(feature = "slices")]
#[test]
fn adsorption_bed_lowers_hits_langmuir_equilibrium_and_refuses_bad_inputs() {
    use fs_porous::adsorption_bed::AdsorptionBedState;
    use fs_system::lowering::owners::try_register_owner_defaults;

    let r_univ = 8.314_462_618_153_24_f64;
    const MASS: Dims = Dims([0, 1, 0, 0, 0, 0]);
    let molar_mass_dims = Dims([0, 1, 0, 0, 0, -1]);
    let inv_p_dims = Dims([1, -1, 2, 0, 0, 0]);
    let spec_energy_dims = Dims([2, 0, -2, 0, 0, 0]);
    let q = QtyAny::new;

    let make_sorbent = |porosity: f64, bounded_temp: bool| -> MaterialCard {
        let mut claims = ClaimSet::new();
        let mut rho_claim = scalar_claim("density", 40.0, DENSITY, "zeolite-rho");
        let mut cp_claim =
            scalar_claim("specific_heat_capacity", 900.0, SPECIFIC_HEAT, "zeolite-cp");
        if !bounded_temp {
            rho_claim.validity = ValidityDomain::unconstrained();
            cp_claim.validity = ValidityDomain::unconstrained();
        }
        claims
            .insert_claim(scalar_claim("porosity", porosity, Dims::NONE, "zeolite-eps"))
            .unwrap();
        claims.insert_claim(rho_claim).unwrap();
        claims.insert_claim(cp_claim).unwrap();
        claims
            .insert_claim(scalar_claim(
                "reference_temperature",
                300.0,
                TEMPERATURE,
                "zeolite-tref",
            ))
            .unwrap();
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: "Zeolite-13X-synthetic".to_owned(),
                phase: "pellet".to_owned(),
                process: "activated".to_owned(),
                revision: 0,
            },
            claims,
            Vec::new(),
        )
        .unwrap()
    };

    let make_species = |chem: &str,
                        m_kg_mol: f64,
                        m_dims: Dims,
                        cv: f64,
                        q_max: f64,
                        b0: f64,
                        dh_ads: f64,
                        k_ldf: f64|
     -> MaterialCard {
        let mut claims = ClaimSet::new();
        claims
            .insert_claim(scalar_claim("molar_mass", m_kg_mol, m_dims, "sp-m"))
            .unwrap();
        claims
            .insert_claim(scalar_claim(
                "specific_heat_capacity_v",
                cv,
                SPECIFIC_HEAT,
                "sp-cv",
            ))
            .unwrap();
        claims
            .insert_claim(scalar_claim(
                "langmuir_max_capacity",
                q_max,
                Dims::NONE,
                "sp-qmax",
            ))
            .unwrap();
        claims
            .insert_claim(scalar_claim(
                "langmuir_affinity_ref",
                b0,
                inv_p_dims,
                "sp-b0",
            ))
            .unwrap();
        claims
            .insert_claim(scalar_claim(
                "isosteric_heat_of_adsorption",
                dh_ads,
                spec_energy_dims,
                "sp-dh",
            ))
            .unwrap();
        claims
            .insert_claim(scalar_claim("ldf_rate_constant", k_ldf, FREQUENCY, "sp-k"))
            .unwrap();
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: chem.to_owned(),
                phase: "gas".to_owned(),
                process: "pure".to_owned(),
                revision: 0,
            },
            claims,
            Vec::new(),
        )
        .unwrap()
    };

    let co2_card = || {
        make_species(
            "CO2",
            0.044_01,
            molar_mass_dims,
            657.0,
            0.12,
            2.0e-5,
            6.0e5,
            1.5,
        )
    };
    let n2_card = || make_species("N2", 0.028_014, molar_mass_dims, 743.0, 0.0, 0.0, 0.0, 0.0);

    let sp_ref = |card_id: ContentHash, qp: Vec<(&str, QtyAny)>| {
        let mut r = mat_ref(card_id);
        r.query_point = qp
            .into_iter()
            .map(|(k, v)| (ParameterKey::new(k, v.dims), v))
            .collect();
        r
    };

    let build_bed = |shape: PrimitiveShape,
                     sorbent: MaterialCard,
                     species_specs: Vec<(MaterialCard, Vec<(&str, QtyAny)>)>,
                     t0: f64,
                     heater_w: Option<f64>| {
        let mut cards = CardStore::new();
        let s_id = cards.insert_material(sorbent);
        let mut materials = vec![mat_ref(s_id)];
        for (card, qp) in species_specs {
            let id = cards.insert_material(card);
            materials.push(sp_ref(id, qp));
        }
        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly("ads_asm"))
            .unwrap();
        let bed = catalog
            .declare(EntityDeclaration::part(root, "bed"))
            .unwrap();
        let sources = heater_w
            .into_iter()
            .map(|w| SourceDecl {
                name: "jacket_heater".to_owned(),
                target: SourceTarget::Port {
                    entity: bed,
                    port: "thermal".to_owned(),
                },
                history: TimeHistory::Constant(q(w, POWER)),
            })
            .collect();
        let input = DraftAssemblyInput {
            name: "ads_asm".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: fixed_time_plan(8.0, 0.05),
            parts: vec![DraftPartDecl {
                name: "bed".to_owned(),
                entity: bed,
                kind: DraftPartKind::Solid,
                geometry: DraftGeometrySource::Primitive(shape),
                materials,
                physics: BTreeSet::from([PhysicsDomain::Thermal, PhysicsDomain::Fluid]),
                fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                uncertainty: Vec::new(),
                initial: Some(DraftInitialState {
                    position: [q(0.0, LENGTH); 3],
                    orientation: [1.0, 0.0, 0.0, 0.0],
                    linear_velocity: [q(0.0, Dims([1, 0, -1, 0, 0, 0])); 3],
                    angular_velocity: [q(0.0, FREQUENCY); 3],
                    temperature: Some(q(t0, TEMPERATURE)),
                    fission_power: None,
                }),
                nuclear_data: None,
                gravcomp: None,
            }],
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            interfaces: Vec::new(),
            sources,
            controllers: Vec::new(),
            probes: Vec::new(),
        };
        DraftAssembly::admit(input, &base_scenario("ads_asm")).map(|d| (d, cards))
    };

    let mut registry = LoweringRegistry::with_kernel_defaults();
    try_register_owner_defaults(&mut registry).expect("owner defaults must include adsorption");
    assert_eq!(
        registry
            .declared_components()
            .get("part:(solid, {thermal, fluid}, lumped)"),
        Some(&vec!["fs_porous::adsorption_bed::AdsorptionBed".to_owned()])
    );

    let v_total = 0.10_f64;
    let cyl = PrimitiveShape::Cylinder {
        radius: q((v_total / (std::f64::consts::PI * 0.5)).sqrt(), LENGTH),
        height: q(0.5, LENGTH),
    };
    let gate = CancelGate::new_clock_free();

    // 1. Sealed adiabatic CO2/N2 bed converges to exothermic van 't Hoff Langmuir
    //    equilibrium while conserving CO2, inert N2, and total energy to ~1e-12.
    let (draft_ad, cards_ad) = build_bed(
        cyl.clone(),
        make_sorbent(0.5, true),
        vec![
            (co2_card(), vec![("initial_gas_mass", q(0.12, MASS))]),
            (n2_card(), vec![("initial_gas_mass", q(0.08, MASS))]),
        ],
        300.0,
        None,
    )
    .expect("admit adiabatic adsorption bed");
    let mut lowered = registry
        .lower(&draft_ad, &cards_ad)
        .expect("lower adiabatic adsorption bed");
    assert_eq!(lowered.receipt.total_property_receipts(), 16);
    let node = lowered.node_map["bed"];
    for _ in 0..160 {
        with_cx(&gate, |cx| lowered.system.step(0.05, cx)).unwrap();
    }
    let st = *lowered.system.state::<AdsorptionBedState>(node).unwrap();
    assert!((st.gas_mass_kg[0] + st.adsorbed_mass_kg[0] - 0.12).abs() <= 1.0e-13);
    assert!((st.gas_mass_kg[1] - 0.08).abs() <= 1.0e-14);
    assert!(st.adsorbed_mass_kg[1].abs() <= 1.0e-15);
    assert!(st.adsorbed_mass_kg[0] > 0.05);
    assert!(st.total_energy_j.abs() <= 1.0e-9);
    let c_tot = 1800.0 + 0.12 * 657.0 + 0.08 * 743.0;
    let t_end = 300.0 + (st.total_energy_j + st.adsorbed_mass_kg[0] * 6.0e5) / c_tot;
    assert!(t_end > 315.0, "expected exothermic heating, got {t_end} K");
    let b_end = 2.0e-5 * ((6.0e5 * 0.044_01 / r_univ) * (1.0 / t_end - 1.0 / 300.0)).exp();
    let p_co2 = st.gas_mass_kg[0] * (r_univ / 0.044_01) * t_end / 0.05;
    let ma_eq = 2.0 * 0.12 * b_end * p_co2 / (1.0 + b_end * p_co2);
    assert!(
        (st.adsorbed_mass_kg[0] - ma_eq).abs() <= 1.0e-4 * ma_eq,
        "adsorbed={:.6} vs Langmuir eq={ma_eq:.6}",
        st.adsorbed_mass_kg[0]
    );
    assert!(lowered.system.ledger().energy_residual_j().abs() <= 1.0e-9);

    // 2. External heater on `:port "thermal"` overrides the adiabatic fallback.
    let box_shape = PrimitiveShape::Box {
        lx: q(0.5, LENGTH),
        ly: q(0.5, LENGTH),
        lz: q(0.4, LENGTH),
    };
    let (draft_h, cards_h) = build_bed(
        box_shape,
        make_sorbent(0.5, true),
        vec![
            (
                co2_card(),
                vec![
                    ("initial_gas_mass", q(0.10, MASS)),
                    ("initial_adsorbed_mass", q(0.02, MASS)),
                ],
            ),
            (n2_card(), vec![("initial_gas_mass", q(0.08, MASS))]),
        ],
        300.0,
        Some(500.0),
    )
    .expect("admit heated adsorption bed");
    let mut lowered_h = registry
        .lower(&draft_h, &cards_h)
        .expect("lower heated adsorption bed");
    let node_h = lowered_h.node_map["bed"];
    let e0 = lowered_h
        .system
        .state::<AdsorptionBedState>(node_h)
        .unwrap()
        .total_energy_j;
    for _ in 0..40 {
        with_cx(&gate, |cx| lowered_h.system.step(0.05, cx)).unwrap();
    }
    let e1 = lowered_h
        .system
        .state::<AdsorptionBedState>(node_h)
        .unwrap()
        .total_energy_j;
    assert!(((e1 - e0) - 1000.0).abs() <= 1.0e-8, "dE={}", e1 - e0);

    // 3. Explicit refusals: too few species, invalid porosity (0 / 1), wrong molar_mass
    //    dims, missing/duplicate/negative species masses, zero total gas mass, initial
    //    temperature outside sorbent validity, and unbounded sorbent temperature validity.
    let ok_sp = || {
        vec![
            (co2_card(), vec![("initial_gas_mass", q(0.12, MASS))]),
            (n2_card(), vec![("initial_gas_mass", q(0.08, MASS))]),
        ]
    };
    // Duplicate species query_point key is rejected at draft admission.
    assert!(
        build_bed(
            cyl.clone(),
            make_sorbent(0.5, true),
            vec![
                (
                    co2_card(),
                    vec![
                        ("initial_gas_mass", q(0.12, MASS)),
                        ("initial_gas_mass", q(0.01, MASS)),
                    ],
                ),
                (n2_card(), vec![("initial_gas_mass", q(0.08, MASS))]),
            ],
            300.0,
            None,
        )
        .is_err()
    );
    for bad in [
        build_bed(
            cyl.clone(),
            make_sorbent(0.5, true),
            vec![(co2_card(), vec![("initial_gas_mass", q(0.12, MASS))])],
            300.0,
            None,
        ),
        build_bed(cyl.clone(), make_sorbent(0.0, true), ok_sp(), 300.0, None),
        build_bed(cyl.clone(), make_sorbent(1.0, true), ok_sp(), 300.0, None),
        build_bed(
            cyl.clone(),
            make_sorbent(0.5, true),
            vec![
                (
                    make_species("CO2-bad", 0.044_01, LENGTH, 657.0, 0.12, 2.0e-5, 6.0e5, 1.5),
                    vec![("initial_gas_mass", q(0.12, MASS))],
                ),
                (n2_card(), vec![("initial_gas_mass", q(0.08, MASS))]),
            ],
            300.0,
            None,
        ),
        build_bed(
            cyl.clone(),
            make_sorbent(0.5, true),
            vec![
                (co2_card(), vec![]),
                (n2_card(), vec![("initial_gas_mass", q(0.08, MASS))]),
            ],
            300.0,
            None,
        ),
        build_bed(
            cyl.clone(),
            make_sorbent(0.5, true),
            vec![
                (co2_card(), vec![("initial_gas_mass", q(0.12, LENGTH))]),
                (n2_card(), vec![("initial_gas_mass", q(0.08, MASS))]),
            ],
            300.0,
            None,
        ),
        build_bed(
            cyl.clone(),
            make_sorbent(0.5, true),
            vec![
                (
                    co2_card(),
                    vec![
                        ("initial_gas_mass", q(0.12, MASS)),
                        ("initial_adsorbed_mass", q(-0.01, MASS)),
                    ],
                ),
                (n2_card(), vec![("initial_gas_mass", q(0.08, MASS))]),
            ],
            300.0,
            None,
        ),
        build_bed(
            cyl.clone(),
            make_sorbent(0.5, true),
            vec![
                (co2_card(), vec![("initial_gas_mass", q(0.0, MASS))]),
                (n2_card(), vec![("initial_gas_mass", q(0.0, MASS))]),
            ],
            300.0,
            None,
        ),
        build_bed(cyl.clone(), make_sorbent(0.5, true), ok_sp(), 700.0, None),
        build_bed(cyl, make_sorbent(0.5, false), ok_sp(), 300.0, None),
    ] {
        let (draft_bad, cards_bad) = bad.expect("refusal case must admit before lower check");
        assert!(registry.lower(&draft_bad, &cards_bad).is_err());
    }
}

#[cfg(feature = "slices")]
#[test]
fn reaction_volume_and_membrane_couple_with_adsorption_bed_and_refuse_bad_inputs() {
    use fs_gas::process_components::ReactionVolumeState;
    use fs_porous::adsorption_bed::AdsorptionBedState;
    use fs_system::lowering::owners::try_register_owner_defaults;

    const MASS: Dims = Dims([0, 1, 0, 0, 0, 0]);
    const MOLAR_MASS: Dims = Dims([0, 1, 0, 0, 0, -1]);
    const SPEC_ENERGY: Dims = Dims([2, 0, -2, 0, 0, 0]);
    const INV_P: Dims = Dims([1, -1, 2, 0, 0, 0]);
    const PERMEANCE: Dims = Dims([1, 0, 1, 0, 0, 0]);
    let q = QtyAny::new;

    let mat = |chem: &str, claims: ClaimSet| {
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: chem.to_owned(),
                phase: "gas".to_owned(),
                process: "pure".to_owned(),
                revision: 0,
            },
            claims,
            Vec::new(),
        )
        .unwrap()
    };
    let rx_meta = |n_sp: f64, n_rx: f64| {
        let mut c = ClaimSet::new();
        c.insert_claim(scalar_claim("species_count", n_sp, Dims::NONE, "rx-n"))
            .unwrap();
        c.insert_claim(scalar_claim("reaction_count", n_rx, Dims::NONE, "rx-r"))
            .unwrap();
        c.insert_claim(scalar_claim(
            "reference_temperature",
            300.0,
            TEMPERATURE,
            "rx-tref",
        ))
        .unwrap();
        mat("isomer-reactor", c)
    };
    let rx_species = |chem: &str, u_form: f64, atoms_0: Option<f64>| {
        let mut c = ClaimSet::new();
        c.insert_claim(scalar_claim("molar_mass", 0.04, MOLAR_MASS, "sp-m"))
            .unwrap();
        c.insert_claim(scalar_claim(
            "specific_heat_capacity_v",
            700.0,
            SPECIFIC_HEAT,
            "sp-cv",
        ))
        .unwrap();
        c.insert_claim(scalar_claim(
            "formation_internal_energy",
            u_form,
            SPEC_ENERGY,
            "sp-u",
        ))
        .unwrap();
        if let Some(a0) = atoms_0 {
            c.insert_claim(scalar_claim("element_atoms_0", a0, Dims::NONE, "sp-a0"))
                .unwrap();
        }
        mat(chem, c)
    };
    let rx_step = |nu1: f64,
                   af_dims: Dims,
                   dangling_rev_ta: bool,
                   extra_nu2: bool| {
        let mut c = ClaimSet::new();
        c.insert_claim(scalar_claim("stoich_nu_0", -1.0, Dims::NONE, "r-nu0"))
            .unwrap();
        c.insert_claim(scalar_claim("stoich_nu_1", nu1, Dims::NONE, "r-nu1"))
            .unwrap();
        c.insert_claim(scalar_claim("forward_order_0", 1.0, Dims::NONE, "r-fo0"))
            .unwrap();
        c.insert_claim(scalar_claim("arrhenius_a_f", 2.0, af_dims, "r-af"))
            .unwrap();
        c.insert_claim(scalar_claim(
            "activation_temp_f",
            0.0,
            TEMPERATURE,
            "r-taf",
        ))
        .unwrap();
        if dangling_rev_ta {
            c.insert_claim(scalar_claim(
                "activation_temp_r",
                500.0,
                TEMPERATURE,
                "r-tar",
            ))
            .unwrap();
        }
        if extra_nu2 {
            c.insert_claim(scalar_claim("stoich_nu_2", 0.0, Dims::NONE, "r-nu2"))
                .unwrap();
        }
        mat("A-to-B", c)
    };
    let with_qp = |id: ContentHash, key: &str, mass: f64| {
        let mut r = mat_ref(id);
        r.query_point = vec![(ParameterKey::new(key, MASS), q(mass, MASS))];
        r
    };
    let init_at = |t0: f64| {
        Some(DraftInitialState {
            position: [q(0.0, LENGTH); 3],
            orientation: [1.0, 0.0, 0.0, 0.0],
            linear_velocity: [q(0.0, Dims([1, 0, -1, 0, 0, 0])); 3],
            angular_velocity: [q(0.0, FREQUENCY); 3],
            temperature: Some(q(t0, TEMPERATURE)),
            fission_power: None,
        })
    };
    let box_vol = |vol: f64| {
        DraftGeometrySource::Primitive(PrimitiveShape::Box {
            lx: q(1.0, LENGTH),
            ly: q(1.0, LENGTH),
            lz: q(vol, LENGTH),
        })
    };

    let mut registry = LoweringRegistry::with_kernel_defaults();
    try_register_owner_defaults(&mut registry).expect("owner defaults must include process owners");
    assert_eq!(
        registry
            .declared_components()
            .get("part:(cavity, {thermal, fluid, chemistry}, lumped)"),
        Some(&vec!["fs_gas::process_components::ReactionVolume".to_owned()])
    );
    assert_eq!(
        registry
            .declared_components()
            .get("interface:(thermal_contact, family=\"membrane-separator\")"),
        Some(&vec![
            "fs_gas::process_components::MembraneSeparator".to_owned()
        ])
    );

    let build_batch = |meta: MaterialCard,
                       sp_a: MaterialCard,
                       sp_b: MaterialCard,
                       rxn: MaterialCard| {
        let mut cards = CardStore::new();
        let m_id = cards.insert_material(meta);
        let a_id = cards.insert_material(sp_a);
        let b_id = cards.insert_material(sp_b);
        let r_id = cards.insert_material(rxn);
        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly("rx_batch"))
            .unwrap();
        let rx = catalog
            .declare(EntityDeclaration::part(root, "rx"))
            .unwrap();
        let input = DraftAssemblyInput {
            name: "rx_batch".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: fixed_time_plan(1.0, 0.01),
            parts: vec![DraftPartDecl {
                name: "rx".to_owned(),
                entity: rx,
                kind: DraftPartKind::Cavity,
                geometry: box_vol(0.20),
                materials: vec![
                    mat_ref(m_id),
                    with_qp(a_id, "initial_mass", 0.16),
                    with_qp(b_id, "initial_mass", 0.04),
                    mat_ref(r_id),
                ],
                physics: BTreeSet::from([
                    PhysicsDomain::Thermal,
                    PhysicsDomain::Fluid,
                    PhysicsDomain::Chemistry,
                ]),
                fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                uncertainty: Vec::new(),
                initial: init_at(300.0),
                nuclear_data: None,
                gravcomp: None,
            }],
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            interfaces: Vec::new(),
            sources: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
        };
        (
            DraftAssembly::admit(input, &base_scenario("rx_batch")).unwrap(),
            cards,
        )
    };

    // 1. Adiabatic first-order exothermic batch reactor A -> B hits exact implicit
    //    midpoint decay, mass conservation, and adiabatic temperature rise.
    let gate = CancelGate::new_clock_free();
    let (batch_d, batch_c) = build_batch(
        rx_meta(2.0, 1.0),
        rx_species("A", 1.4e5, Some(1.0)),
        rx_species("B", 0.0, Some(1.0)),
        rx_step(1.0, FREQUENCY, false, false),
    );
    let mut batch = registry
        .lower(&batch_d, &batch_c)
        .expect("lower batch ReactionVolume");
    let rx_node = batch.node_map["rx"];
    let u0 = batch
        .system
        .state::<ReactionVolumeState>(rx_node)
        .unwrap()
        .internal_energy_j;
    let dt = 0.01;
    let factor = (1.0 - 0.5 * 2.0 * dt) / (1.0 + 0.5 * 2.0 * dt);
    let mut ma_expected = 0.16_f64;
    for _ in 0..100 {
        with_cx(&gate, |cx| batch.system.step(dt, cx)).unwrap();
        ma_expected *= factor;
    }
    let st = *batch.system.state::<ReactionVolumeState>(rx_node).unwrap();
    assert!((st.species_mass_kg[0] - ma_expected).abs() <= 1.0e-12);
    assert!((st.species_mass_kg[0] + st.species_mass_kg[1] - 0.20).abs() <= 1.0e-13);
    assert!((st.internal_energy_j - u0).abs() <= 1.0e-9);
    let t_end = 300.0 + (0.16 - st.species_mass_kg[0]) * 1.4e5 / (0.20 * 700.0);
    assert!(t_end > 430.0);
    assert!(batch.system.ledger().energy_residual_j().abs() <= 1.0e-9);

    // 2. End-to-end declarative train: ReactionVolume <-> MembraneSeparator <-> AdsorptionBed.
    let build_train = |mem_n: f64,
                       perm_dims: Dims,
                       extra_perm2: bool,
                       with_third_body: bool,
                       self_loop: bool,
                       non_stream_b: bool| {
        let mut cards = CardStore::new();
        let meta_id = cards.insert_material(rx_meta(2.0, 1.0));
        let ra_id = cards.insert_material(rx_species("A", 8.0e4, Some(1.0)));
        let rb_id = cards.insert_material(rx_species("B", 0.0, Some(1.0)));
        let rxn_id = cards.insert_material(rx_step(1.0, FREQUENCY, false, false));

        let mut sorb_c = ClaimSet::new();
        sorb_c
            .insert_claim(scalar_claim("porosity", 0.5, Dims::NONE, "s-eps"))
            .unwrap();
        sorb_c
            .insert_claim(scalar_claim("density", 40.0, DENSITY, "s-rho"))
            .unwrap();
        sorb_c
            .insert_claim(scalar_claim(
                "specific_heat_capacity",
                900.0,
                SPECIFIC_HEAT,
                "s-cp",
            ))
            .unwrap();
        sorb_c
            .insert_claim(scalar_claim(
                "reference_temperature",
                300.0,
                TEMPERATURE,
                "s-tref",
            ))
            .unwrap();
        let sorb_id = cards.insert_material(mat("zeolite", sorb_c));
        let ads_sp = |name: &str, qmax: f64, b0: f64, k_ldf: f64| {
            let mut c = ClaimSet::new();
            c.insert_claim(scalar_claim("molar_mass", 0.04, MOLAR_MASS, "a-m"))
                .unwrap();
            c.insert_claim(scalar_claim(
                "specific_heat_capacity_v",
                700.0,
                SPECIFIC_HEAT,
                "a-cv",
            ))
            .unwrap();
            c.insert_claim(scalar_claim("langmuir_max_capacity", qmax, Dims::NONE, "a-q"))
                .unwrap();
            c.insert_claim(scalar_claim("langmuir_affinity_ref", b0, INV_P, "a-b"))
                .unwrap();
            c.insert_claim(scalar_claim(
                "isosteric_heat_of_adsorption",
                0.0,
                SPEC_ENERGY,
                "a-dh",
            ))
            .unwrap();
            c.insert_claim(scalar_claim("ldf_rate_constant", k_ldf, FREQUENCY, "a-k"))
                .unwrap();
            mat(name, c)
        };
        let aa_id = cards.insert_material(ads_sp("A-ads", 0.12, 2.0e-5, 2.0));
        let ab_id = cards.insert_material(ads_sp("B-inert", 0.0, 0.0, 0.0));
        let steel_id = cards.insert_material(steel_card());

        let mut mc = ClaimSet::new();
        mc.insert_claim(scalar_claim("species_count", mem_n, Dims::NONE, "m-n"))
            .unwrap();
        for k in 0..(mem_n as usize) {
            mc.insert_claim(scalar_claim(
                &format!("molar_mass_{k}"),
                0.04,
                MOLAR_MASS,
                "m-m",
            ))
            .unwrap();
            let p_val = if k == 0 { 2.0e-7 } else { 0.0 };
            let dims = if k == 0 { perm_dims } else { PERMEANCE };
            mc.insert_claim(scalar_claim(&format!("permeance_{k}"), p_val, dims, "m-p"))
                .unwrap();
        }
        if extra_perm2 {
            mc.insert_claim(scalar_claim("permeance_2", 0.0, PERMEANCE, "m-p2"))
                .unwrap();
        }
        let mem_card = cards
            .insert_interface("membrane-separator", interface_card(mc, "selective-film"))
            .unwrap();

        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly("proc_train"))
            .unwrap();
        let rx_e = catalog
            .declare(EntityDeclaration::part(root, "rx"))
            .unwrap();
        let rx_port_a = catalog
            .declare(EntityDeclaration::surface(rx_e, "out_a"))
            .unwrap();
        let rx_port_b = catalog
            .declare(EntityDeclaration::surface(rx_e, "out_b"))
            .unwrap();
        let bed_e = catalog
            .declare(EntityDeclaration::part(root, "bed"))
            .unwrap();
        let bed_port = catalog
            .declare(EntityDeclaration::surface(bed_e, "inlet"))
            .unwrap();
        let block_e = catalog
            .declare(EntityDeclaration::part(root, "block"))
            .unwrap();
        let block_face = catalog
            .declare(EntityDeclaration::surface(block_e, "face"))
            .unwrap();
        let fb = if self_loop {
            rx_port_b
        } else if non_stream_b {
            block_face
        } else {
            bed_port
        };
        let mem_e = catalog
            .declare(EntityDeclaration::interface(
                root,
                "mem",
                InterfacePair::ordered(rx_port_a, fb),
            ))
            .unwrap();

        let mut parts = vec![
            DraftPartDecl {
                name: "rx".to_owned(),
                entity: rx_e,
                kind: DraftPartKind::Cavity,
                geometry: box_vol(0.15),
                materials: vec![
                    mat_ref(meta_id),
                    with_qp(ra_id, "initial_mass", 0.18),
                    with_qp(rb_id, "initial_mass", 0.06),
                    mat_ref(rxn_id),
                ],
                physics: BTreeSet::from([
                    PhysicsDomain::Thermal,
                    PhysicsDomain::Fluid,
                    PhysicsDomain::Chemistry,
                ]),
                fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                uncertainty: Vec::new(),
                initial: init_at(310.0),
                nuclear_data: None,
                gravcomp: None,
            },
            DraftPartDecl {
                name: "bed".to_owned(),
                entity: bed_e,
                kind: DraftPartKind::Solid,
                geometry: box_vol(0.10),
                materials: vec![
                    mat_ref(sorb_id),
                    with_qp(aa_id, "initial_gas_mass", 0.04),
                    with_qp(ab_id, "initial_gas_mass", 0.08),
                ],
                physics: BTreeSet::from([PhysicsDomain::Thermal, PhysicsDomain::Fluid]),
                fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                uncertainty: Vec::new(),
                initial: init_at(300.0),
                nuclear_data: None,
                gravcomp: None,
            },
        ];
        if non_stream_b {
            parts.push(DraftPartDecl {
                name: "block".to_owned(),
                entity: block_e,
                kind: DraftPartKind::Solid,
                geometry: box_vol(0.05),
                materials: vec![mat_ref(steel_id)],
                physics: BTreeSet::from([PhysicsDomain::Thermal]),
                fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                uncertainty: Vec::new(),
                initial: init_at(300.0),
                nuclear_data: None,
                gravcomp: None,
            });
        }
        let input = DraftAssemblyInput {
            name: "proc_train".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: fixed_time_plan(2.0, 0.05),
            parts,
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            interfaces: vec![DraftInterfaceDecl {
                name: "mem".to_owned(),
                entity: mem_e,
                feature_a: rx_port_a,
                feature_b: fb,
                kind: DraftInterfaceKind::ThermalContact {
                    law_card: mem_card,
                    third_body: with_third_body.then(|| ThirdBodyDecl {
                        material_card: steel_id,
                        film_thickness: q(1.0e-4, LENGTH),
                        query_point: Vec::new(),
                    }),
                    state: Vec::new(),
                },
            }],
            sources: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
        };
        (
            DraftAssembly::admit(input, &base_scenario("proc_train")).unwrap(),
            cards,
        )
    };

    let (train_d, train_c) = build_train(2.0, PERMEANCE, false, false, false, false);
    let mut train = registry
        .lower(&train_d, &train_c)
        .expect("lower coupled ReactionVolume + MembraneSeparator + AdsorptionBed train");
    let t_rx = train.node_map["rx"];
    let t_bed = train.node_map["bed"];
    for _ in 0..40 {
        with_cx(&gate, |cx| train.system.step(0.05, cx)).unwrap();
    }
    let rx_end = *train.system.state::<ReactionVolumeState>(t_rx).unwrap();
    let bed_end = *train.system.state::<AdsorptionBedState>(t_bed).unwrap();
    assert!((bed_end.gas_mass_kg[1] - 0.08).abs() <= 1.0e-14);
    assert!(bed_end.adsorbed_mass_kg[1].abs() <= 1.0e-15);
    let bed_a_tot = bed_end.gas_mass_kg[0] + bed_end.adsorbed_mass_kg[0];
    assert!(bed_a_tot > 0.04, "species A must permeate into bed: {bed_a_tot}");
    assert!(bed_end.adsorbed_mass_kg[0] > 0.005);
    let total_mass = rx_end.total_mass_kg(2) + bed_end.total_mass_kg(2);
    assert!((total_mass - 0.36).abs() <= 1.0e-13, "mass drift: {total_mass}");
    assert!(train.system.ledger().entropy_generated_j_per_k() > 0.0);
    assert!(train.system.ledger().energy_residual_j().abs() <= 1.0e-8);

    // 3. Explicit ReactionVolume and MembraneSeparator lowering refusals.
    for bad in [
        build_batch(rx_meta(3.0, 1.0), rx_species("A", 0.0, Some(1.0)), rx_species("B", 0.0, Some(1.0)), rx_step(1.0, FREQUENCY, false, false)),
        build_batch(rx_meta(2.5, 1.0), rx_species("A", 0.0, Some(1.0)), rx_species("B", 0.0, Some(1.0)), rx_step(1.0, FREQUENCY, false, false)),
        build_batch(rx_meta(2.0, 1.0), rx_species("A", 0.0, None), rx_species("B", 0.0, Some(1.0)), rx_step(1.0, FREQUENCY, false, false)),
        build_batch(rx_meta(2.0, 1.0), rx_species("A", 0.0, Some(1.0)), rx_species("B", 0.0, Some(1.0)), rx_step(0.0, FREQUENCY, false, false)),
        build_batch(rx_meta(2.0, 1.0), rx_species("A", 0.0, Some(1.0)), rx_species("B", 0.0, Some(1.0)), rx_step(1.0, Dims::NONE, false, false)),
        build_batch(rx_meta(2.0, 1.0), rx_species("A", 0.0, Some(1.0)), rx_species("B", 0.0, Some(1.0)), rx_step(1.0, FREQUENCY, true, false)),
        build_batch(rx_meta(2.0, 1.0), rx_species("A", 0.0, Some(1.0)), rx_species("B", 0.0, Some(1.0)), rx_step(1.0, FREQUENCY, false, true)),
        build_train(2.0, PERMEANCE, false, true, false, false),
        build_train(2.0, LENGTH, false, false, false, false),
        build_train(2.0, PERMEANCE, true, false, false, false),
        build_train(2.0, PERMEANCE, false, false, true, false),
        build_train(2.0, PERMEANCE, false, false, false, true),
        build_train(3.0, PERMEANCE, false, false, false, false),
    ] {
        assert!(registry.lower(&bad.0, &bad.1).is_err());
    }
}

#[test]
fn electrical_admittance_shunts_piezo_and_refuses_bad_inputs() {
    let q = QtyAny::new;
    let registry_k = LoweringRegistry::with_kernel_defaults();
    assert_eq!(
        registry_k
            .declared_components()
            .get("interface:(electrical_contact, family=\"electrical-admittance\")"),
        Some(&vec!["fs_system::elements::Admittance".to_owned()])
    );

    let adm_card = |cards: &mut CardStore, g_val: f64, g_dims: Dims| {
        let mut c = ClaimSet::new();
        c.insert_claim(scalar_claim("conductance", g_val, g_dims, "shunt-g"))
            .unwrap();
        cards
            .insert_interface("electrical-admittance", interface_card(c, "ohmic-shunt"))
            .unwrap()
    };

    // Unconditional kernel-level refusal checks (no feature gates needed).
    for (g_val, g_dims, third, use_thermal_a) in [
        (0.01, LENGTH, false, false),
        (0.0, ELEC_CONDUCTANCE, false, false),
        (-0.5, ELEC_CONDUCTANCE, false, false),
        (0.01, ELEC_CONDUCTANCE, true, false),
        (0.01, ELEC_CONDUCTANCE, false, false), // ground-to-ground
        (0.01, ELEC_CONDUCTANCE, false, true),  // thermal part lacks "electrical" port
    ] {
        let mut cards = CardStore::new();
        let steel = cards.insert_material(steel_card());
        let ic = adm_card(&mut cards, g_val, g_dims);
        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly("adm_bad"))
            .unwrap();
        let gnd = catalog
            .declare(EntityDeclaration::part(root, "gnd"))
            .unwrap();
        let ga = catalog
            .declare(EntityDeclaration::surface(gnd, "ga"))
            .unwrap();
        let gb = catalog
            .declare(EntityDeclaration::surface(gnd, "gb"))
            .unwrap();
        let blk = catalog
            .declare(EntityDeclaration::part(root, "blk"))
            .unwrap();
        let bf = catalog
            .declare(EntityDeclaration::surface(blk, "bf"))
            .unwrap();
        let fa = if use_thermal_a { bf } else { ga };
        let ie = catalog
            .declare(EntityDeclaration::interface(
                root,
                "shunt",
                InterfacePair::ordered(fa, gb),
            ))
            .unwrap();
        let parts = vec![
            DraftPartDecl {
                name: "gnd".to_owned(),
                entity: gnd,
                kind: DraftPartKind::DrivenBody,
                geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                    lx: q(0.1, LENGTH),
                    ly: q(0.1, LENGTH),
                    lz: q(0.1, LENGTH),
                }),
                materials: Vec::new(),
                physics: BTreeSet::from([PhysicsDomain::Mechanics]),
                fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                uncertainty: Vec::new(),
                initial: None,
                nuclear_data: None,
                gravcomp: None,
            },
            DraftPartDecl {
                name: "blk".to_owned(),
            entity: blk,
            kind: DraftPartKind::Solid,
            geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                lx: q(0.1, LENGTH),
                ly: q(0.1, LENGTH),
                lz: q(0.1, LENGTH),
            }),
            materials: vec![mat_ref(steel)],
            physics: BTreeSet::from([PhysicsDomain::Thermal]),
            fidelity: policy_rungs(vec![FidelityRung::Lumped]),
            uncertainty: Vec::new(),
            initial: None,
            nuclear_data: None,
            gravcomp: None,
        }];
        let input = DraftAssemblyInput {
            name: "adm_bad".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: fixed_time_plan(1.0e-5, 1.0e-7),
            parts,
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            interfaces: vec![DraftInterfaceDecl {
                name: "shunt".to_owned(),
                entity: ie,
                feature_a: fa,
                feature_b: gb,
                kind: DraftInterfaceKind::ElectricalContact {
                    law_card: ic,
                    third_body: third.then(|| ThirdBodyDecl {
                        material_card: steel,
                        film_thickness: q(1.0e-4, LENGTH),
                        query_point: Vec::new(),
                    }),
                    state: Vec::new(),
                },
            }],
            sources: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
        };
        let draft = DraftAssembly::admit(input, &base_scenario("adm_bad")).unwrap();
        assert!(registry_k.lower(&draft, &cards).is_err());
    }

    #[cfg(feature = "slices")]
    {
        use fs_material::piezoelectric::component::PiezoState;
        use fs_material::piezoelectric::{
            COMPLIANCE_33_E_PROPERTY, COMPLIANCE_DIMS, PERMITTIVITY_33_T_PROPERTY,
            STRAIN_CHARGE_33_PROPERTY, STRAIN_CHARGE_DIMS,
        };
        use fs_system::lowering::owners::try_register_owner_defaults;

        let vel_dims = Dims([1, 0, -1, 0, 0, 0]);
        let mut registry = LoweringRegistry::with_kernel_defaults();
        try_register_owner_defaults(&mut registry).unwrap();

        let perm_dims = Dims([-3, -1, 4, 0, 2, 0]);
        let (rho, s_e, d33, eps_t) = (7500.0_f64, 2.0e-11_f64, 4.0e-10_f64, 1.6e-8_f64);
        let (lx, ly, lz) = (0.02, 0.01, 0.01);
        let area = ly * lz;
        let mass_kg = rho * lx * area;
        let eps_axial = eps_t - d33 * d33 / s_e;
        let k_e = area / (s_e * lx);
        let c_s = eps_axial * area / lx;
        let alpha = (d33 / s_e) * (area / lx);
        let k_d = k_e + alpha * alpha / c_s;
        let omega_s = (k_e / mass_kg).sqrt();
        let omega_p = (k_d / mass_kg).sqrt();

        let pzt_card = || {
            let mut claims = ClaimSet::new();
            claims
                .insert_claim(scalar_claim("density", rho, DENSITY, "pzt-rho"))
                .unwrap();
            claims
                .insert_claim(scalar_claim(
                    COMPLIANCE_33_E_PROPERTY,
                    s_e,
                    COMPLIANCE_DIMS,
                    "pzt-s",
                ))
                .unwrap();
            claims
                .insert_claim(scalar_claim(
                    STRAIN_CHARGE_33_PROPERTY,
                    d33,
                    STRAIN_CHARGE_DIMS,
                    "pzt-d",
                ))
                .unwrap();
            claims
                .insert_claim(scalar_claim(
                    PERMITTIVITY_33_T_PROPERTY,
                    eps_t,
                    perm_dims,
                    "pzt-e",
                ))
                .unwrap();
            MaterialCard::assemble(
                MaterialStateId {
                    chemistry: "PZT-shunt".to_owned(),
                    phase: "poled".to_owned(),
                    process: "sintered".to_owned(),
                    revision: 0,
                },
                claims,
                Vec::new(),
            )
            .unwrap()
        };

        let build_piezo = |g_siemens: f64, two_bars: bool, self_loop: bool, v0: f64| {
            let mut cards = CardStore::new();
            let pzt = cards.insert_material(pzt_card());
            let ic = adm_card(&mut cards, g_siemens, ELEC_CONDUCTANCE);
            let mut catalog = EntityCatalog::new();
            let root = catalog
                .declare(EntityDeclaration::assembly("piezo_shunt"))
                .unwrap();
            let bar_a = catalog
                .declare(EntityDeclaration::part(root, "bar_a"))
                .unwrap();
            let ea1 = catalog
                .declare(EntityDeclaration::surface(bar_a, "e1"))
                .unwrap();
            let ea2 = catalog
                .declare(EntityDeclaration::surface(bar_a, "e2"))
                .unwrap();
            let bar_b = catalog
                .declare(EntityDeclaration::part(root, "bar_b"))
                .unwrap();
            let eb = catalog
                .declare(EntityDeclaration::surface(bar_b, "e"))
                .unwrap();
            let gnd = catalog
                .declare(EntityDeclaration::part(root, "gnd"))
                .unwrap();
            let gf = catalog
                .declare(EntityDeclaration::surface(gnd, "gf"))
                .unwrap();
            let fb = if self_loop {
                ea2
            } else if two_bars {
                eb
            } else {
                gf
            };
            let ie = catalog
                .declare(EntityDeclaration::interface(
                    root,
                    "shunt",
                    InterfacePair::ordered(ea1, fb),
                ))
                .unwrap();
            let make_bar = |name: &str, entity, vx: f64| DraftPartDecl {
                name: name.to_owned(),
                entity,
                kind: DraftPartKind::Solid,
                geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                    lx: q(lx, LENGTH),
                    ly: q(ly, LENGTH),
                    lz: q(lz, LENGTH),
                }),
                materials: vec![mat_ref(pzt)],
                physics: BTreeSet::from([PhysicsDomain::Mechanics, PhysicsDomain::Electromagnetics]),
                fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                uncertainty: Vec::new(),
                initial: Some(DraftInitialState {
                    position: [q(0.0, LENGTH); 3],
                    orientation: [1.0, 0.0, 0.0, 0.0],
                    linear_velocity: [q(vx, vel_dims), q(0.0, vel_dims), q(0.0, vel_dims)],
                    angular_velocity: [q(0.0, FREQUENCY); 3],
                    temperature: None,
                    fission_power: None,
                }),
                nuclear_data: None,
                gravcomp: None,
            };
            let mut parts = vec![
                make_bar("bar_a", bar_a, v0),
                DraftPartDecl {
                    name: "gnd".to_owned(),
                    entity: gnd,
                    kind: DraftPartKind::DrivenBody,
                    geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                        lx: q(0.1, LENGTH),
                        ly: q(0.1, LENGTH),
                        lz: q(0.1, LENGTH),
                    }),
                    materials: Vec::new(),
                    physics: BTreeSet::from([PhysicsDomain::Mechanics]),
                    fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                    uncertainty: Vec::new(),
                    initial: None,
                    nuclear_data: None,
                    gravcomp: None,
                },
            ];
            if two_bars {
                parts.push(make_bar("bar_b", bar_b, 0.0));
            }
            let input = DraftAssemblyInput {
                name: "piezo_shunt".to_owned(),
                root,
                catalog,
                reference_state: Some(ReferenceState::Unloaded),
                environment: DraftEnvironment::earth_lab_air(),
                time_plan: fixed_time_plan(1.2e-5, 1.0e-7),
                parts,
                joints: Vec::new(),
                gear_meshes: Vec::new(),
                interfaces: vec![DraftInterfaceDecl {
                    name: "shunt".to_owned(),
                    entity: ie,
                    feature_a: ea1,
                    feature_b: fb,
                    kind: DraftInterfaceKind::ElectricalContact {
                        law_card: ic,
                        third_body: None,
                        state: Vec::new(),
                    },
                }],
                sources: Vec::new(),
                controllers: Vec::new(),
                probes: Vec::new(),
            };
            (
                DraftAssembly::admit(input, &base_scenario("piezo_shunt")).unwrap(),
                cards,
            )
        };

        let gate = CancelGate::new_clock_free();
        let (dt, steps, v0) = (1.0e-7, 120usize, 0.02);

        // 1. Low-impedance grounded shunt (G = 0.01 S) pulls piezo resonance from
        //    open-circuit omega_p down to IEEE Std 176 short-circuit omega_s.
        let (ds, cs) = build_piezo(0.01, false, false, v0);
        let mut short_sys = registry.lower(&ds, &cs).expect("lower shunted piezo");
        let ma = short_sys.node_map["bar_a.mass"];
        for _ in 0..steps {
            with_cx(&gate, |cx| short_sys.system.step(dt, cx)).unwrap();
        }
        let x_short = short_sys.system.state::<Motion>(ma).unwrap().position_m;
        let amp_s = v0 / omega_s;
        let theta_s = 2.0 * (0.5 * omega_s * dt).atan();
        let x_exact_s = amp_s * (steps as f64 * theta_s).sin();
        assert!(
            (x_short - x_exact_s).abs() <= 1.0e-3 * amp_s,
            "x_short={x_short:.6e} vs short-circuit exact {x_exact_s:.6e}"
        );
        assert!(short_sys.system.ledger().energy_residual_j().abs() <= 1.0e-12);

        // 2. Matched shunt (G = omega_p * C_S) harvests Joule heat matching exact stored energy drop.
        let (dm, cm) = build_piezo(omega_p * c_s, false, false, v0);
        let mut match_sys = registry.lower(&dm, &cm).expect("lower matched piezo shunt");
        let mm = match_sys.node_map["bar_a.mass"];
        let pm = match_sys.node_map["bar_a.piezo"];
        let e0 = 0.5 * mass_kg * v0 * v0;
        for _ in 0..steps {
            with_cx(&gate, |cx| match_sys.system.step(dt, cx)).unwrap();
        }
        let st_m = *match_sys.system.state::<Motion>(mm).unwrap();
        let st_p = *match_sys.system.state::<PiezoState>(pm).unwrap();
        let e1 = 0.5 * mass_kg * st_m.velocity_m_s * st_m.velocity_m_s
            + 0.5 * k_e * st_p.extension_m * st_p.extension_m
            + 0.5 * st_p.free_charge_c * st_p.free_charge_c / c_s;
        let q_diss = match_sys.system.ledger().total_dissipated_j();
        assert!(q_diss > 0.2 * e0, "expected substantial harvesting: {q_diss} vs {e0}");
        assert!((e0 - e1 - q_diss).abs() <= 1.0e-12);
        assert!(match_sys.system.ledger().entropy_generated_j_per_k() > 0.0);
        assert!(match_sys.system.ledger().energy_residual_j().abs() <= 1.0e-12);

        // 3. Differential bar-to-bar admittance transfers electromechanical motion to bar_b.
        let (d2, c2) = build_piezo(omega_p * c_s, true, false, v0);
        let mut pair_sys = registry.lower(&d2, &c2).expect("lower differential piezo pair");
        let mb = pair_sys.node_map["bar_b.mass"];
        for _ in 0..steps {
            with_cx(&gate, |cx| pair_sys.system.step(dt, cx)).unwrap();
        }
        assert!(pair_sys.system.state::<Motion>(mb).unwrap().position_m.abs() > 1.0e-9);
        assert!(pair_sys.system.ledger().total_dissipated_j() > 0.0);
        assert!(pair_sys.system.ledger().energy_residual_j().abs() <= 1.0e-12);

        // 4. Self-loop across two surfaces of the same piezo bar refuses cleanly.
        let (d_self, c_self) = build_piezo(0.01, false, true, v0);
        assert!(registry.lower(&d_self, &c_self).is_err());
    }
}

#[test]
fn stream_gas_volume_and_restriction_lower_and_refuse_bad_inputs() {
    use fs_system::elements::GasContents;

    const PRESSURE: Dims = Dims([-1, 1, -2, 0, 0, 0]);
    const STREAM_COND: Dims = Dims([1, 0, 1, 0, 0, 0]);
    let q = QtyAny::new;
    let reg_k = LoweringRegistry::with_kernel_defaults();
    assert_eq!(
        reg_k
            .declared_components()
            .get("part:(cavity, {fluid, chemistry}, lumped)"),
        Some(&vec!["fs_system::elements::stream::GasVolume".to_owned()])
    );
    assert_eq!(
        reg_k
            .declared_components()
            .get("interface:(thermal_contact, family=\"stream-restriction\")"),
        Some(&vec!["fs_system::elements::stream::Restriction".to_owned()])
    );

    let gas_card = |name: &str, r_dims: Dims, gamma: f64, carried: Option<f64>| {
        let mut c = ClaimSet::new();
        c.insert_claim(scalar_claim("specific_gas_constant", 207.86, r_dims, "g-r"))
            .unwrap();
        c.insert_claim(scalar_claim("heat_capacity_ratio", gamma, Dims::NONE, "g-g"))
            .unwrap();
        if let Some(n) = carried {
            c.insert_claim(scalar_claim("carried_count", n, Dims::NONE, "g-c"))
                .unwrap();
        }
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: name.to_owned(),
                phase: "gas".to_owned(),
                process: "ideal".to_owned(),
                revision: 0,
            },
            c,
            Vec::new(),
        )
        .unwrap()
    };
    let qp = |entries: &[(&str, QtyAny)]| -> Vec<(ParameterKey, QtyAny)> {
        entries
            .iter()
            .map(|(k, v)| (ParameterKey::new(*k, v.dims), *v))
            .collect()
    };
    let init_t = |t0: f64| {
        Some(DraftInitialState {
            position: [q(0.0, LENGTH); 3],
            orientation: [1.0, 0.0, 0.0, 0.0],
            linear_velocity: [q(0.0, Dims([1, 0, -1, 0, 0, 0])); 3],
            angular_velocity: [q(0.0, FREQUENCY); 3],
            temperature: Some(q(t0, TEMPERATURE)),
            fission_power: None,
        })
    };
    let box_vol = |vol: f64| {
        DraftGeometrySource::Primitive(PrimitiveShape::Box {
            lx: q(1.0, LENGTH),
            ly: q(1.0, LENGTH),
            lz: q(vol, LENGTH),
        })
    };

    let build_pair = |card_a: MaterialCard,
                      qp_a: &[(&str, QtyAny)],
                      card_b: MaterialCard,
                      qp_b: &[(&str, QtyAny)],
                      g_val: f64,
                      g_dims: Dims,
                      third_body: bool,
                      self_loop: bool,
                      non_stream_b: bool,
                      opening_cmd: Option<f64>| {
        let mut cards = CardStore::new();
        let ma = cards.insert_material(card_a);
        let mb = cards.insert_material(card_b);
        let steel = cards.insert_material(steel_card());
        let mut rc = ClaimSet::new();
        rc.insert_claim(scalar_claim("conductance", g_val, g_dims, "r-g"))
            .unwrap();
        let restr_card = cards
            .insert_interface("stream-restriction", interface_card(rc, "orifice-plate"))
            .unwrap();
        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly("gv_pair"))
            .unwrap();
        let ta = catalog
            .declare(EntityDeclaration::part(root, "tank_a"))
            .unwrap();
        let fa1 = catalog
            .declare(EntityDeclaration::surface(ta, "p1"))
            .unwrap();
        let fa2 = catalog
            .declare(EntityDeclaration::surface(ta, "p2"))
            .unwrap();
        let tb = catalog
            .declare(EntityDeclaration::part(root, "tank_b"))
            .unwrap();
        let fb_s = catalog
            .declare(EntityDeclaration::surface(tb, "p"))
            .unwrap();
        let blk = catalog
            .declare(EntityDeclaration::part(root, "blk"))
            .unwrap();
        let f_blk = catalog
            .declare(EntityDeclaration::surface(blk, "f"))
            .unwrap();
        let fb = if self_loop {
            fa2
        } else if non_stream_b {
            f_blk
        } else {
            fb_s
        };
        let ie = catalog
            .declare(EntityDeclaration::interface(
                root,
                "valve",
                InterfacePair::ordered(fa1, fb),
            ))
            .unwrap();
        let mut ra = mat_ref(ma);
        ra.query_point = qp(qp_a);
        let mut rb = mat_ref(mb);
        rb.query_point = qp(qp_b);
        let mut parts = vec![
            DraftPartDecl {
                name: "tank_a".to_owned(),
                entity: ta,
                kind: DraftPartKind::Cavity,
                geometry: box_vol(0.10),
                materials: vec![ra],
                physics: BTreeSet::from([PhysicsDomain::Fluid, PhysicsDomain::Chemistry]),
                fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                uncertainty: Vec::new(),
                initial: init_t(300.0),
                nuclear_data: None,
                gravcomp: None,
            },
            DraftPartDecl {
                name: "tank_b".to_owned(),
                entity: tb,
                kind: DraftPartKind::Cavity,
                geometry: box_vol(0.10),
                materials: vec![rb],
                physics: BTreeSet::from([PhysicsDomain::Fluid, PhysicsDomain::Chemistry]),
                fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                uncertainty: Vec::new(),
                initial: init_t(300.0),
                nuclear_data: None,
                gravcomp: None,
            },
        ];
        if non_stream_b {
            parts.push(DraftPartDecl {
                name: "blk".to_owned(),
                entity: blk,
                kind: DraftPartKind::Solid,
                geometry: box_vol(0.05),
                materials: vec![mat_ref(steel)],
                physics: BTreeSet::from([PhysicsDomain::Thermal]),
                fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                uncertainty: Vec::new(),
                initial: init_t(300.0),
                nuclear_data: None,
                gravcomp: None,
            });
        }
        let sources = opening_cmd
            .into_iter()
            .map(|val| SourceDecl {
                name: "valve_cmd".to_owned(),
                target: SourceTarget::Port {
                    entity: ie,
                    port: "opening".to_owned(),
                },
                history: TimeHistory::Constant(q(val, Dims::NONE)),
            })
            .collect();
        let input = DraftAssemblyInput {
            name: "gv_pair".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: fixed_time_plan(2.0, 0.05),
            parts,
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            interfaces: vec![DraftInterfaceDecl {
                name: "valve".to_owned(),
                entity: ie,
                feature_a: fa1,
                feature_b: fb,
                kind: DraftInterfaceKind::ThermalContact {
                    law_card: restr_card,
                    third_body: third_body.then(|| ThirdBodyDecl {
                        material_card: steel,
                        film_thickness: q(1.0e-4, LENGTH),
                        query_point: Vec::new(),
                    }),
                    state: Vec::new(),
                },
            }],
            sources,
            controllers: Vec::new(),
            probes: Vec::new(),
        };
        (
            DraftAssembly::admit(input, &base_scenario("gv_pair")).unwrap(),
            cards,
        )
    };

    let gate = CancelGate::new_clock_free();
    let ok_card = |n| gas_card(n, SPECIFIC_HEAT, 1.3, Some(1.0));
    let qpa = [
        ("initial_pressure", q(2.0e5, PRESSURE)),
        ("carried_fraction_0", q(0.8, Dims::NONE)),
    ];
    let qpb = [
        ("initial_pressure", q(1.0e5, PRESSURE)),
        ("carried_fraction_0", q(0.2, Dims::NONE)),
    ];

    // 1. Fully open default (`opening = 1.0`) equalizes tanks while conserving total mass,
    //    carried species mass, and internal energy.
    let (d_open, c_open) = build_pair(
        ok_card("ga"),
        &qpa,
        ok_card("gb"),
        &qpb,
        1.0e-6,
        STREAM_COND,
        false,
        false,
        false,
        None,
    );
    let mut open_sys = reg_k.lower(&d_open, &c_open).expect("lower open gas pair");
    let na = open_sys.node_map["tank_a"];
    let nb = open_sys.node_map["tank_b"];
    let a0 = open_sys.system.state::<GasContents>(na).unwrap().clone();
    let b0 = open_sys.system.state::<GasContents>(nb).unwrap().clone();
    for _ in 0..40 {
        with_cx(&gate, |cx| open_sys.system.step(0.05, cx)).unwrap();
    }
    let a1 = open_sys.system.state::<GasContents>(na).unwrap().clone();
    let b1 = open_sys.system.state::<GasContents>(nb).unwrap().clone();
    assert!(a1.mass_kg < a0.mass_kg - 0.05);
    assert!((a1.mass_kg + b1.mass_kg - (a0.mass_kg + b0.mass_kg)).abs() <= 1.0e-13);
    assert!(
        (a1.carried_kg[0] + b1.carried_kg[0] - (a0.carried_kg[0] + b0.carried_kg[0])).abs()
            <= 1.0e-13
    );
    assert!((a1.energy_j + b1.energy_j - (a0.energy_j + b0.energy_j)).abs() <= 1.0e-8);
    assert!(open_sys.system.ledger().energy_residual_j().abs() <= 1.0e-8);

    // 2. Closed valve command (`opening = 0.0`) overrides fallback and blocks all flow.
    let (d_shut, c_shut) = build_pair(
        ok_card("ga"),
        &qpa,
        ok_card("gb"),
        &qpb,
        1.0e-6,
        STREAM_COND,
        false,
        false,
        false,
        Some(0.0),
    );
    let mut shut_sys = reg_k.lower(&d_shut, &c_shut).expect("lower shut valve");
    let sna = shut_sys.node_map["tank_a"];
    for _ in 0..10 {
        with_cx(&gate, |cx| shut_sys.system.step(0.05, cx)).unwrap();
    }
    assert!((shut_sys.system.state::<GasContents>(sna).unwrap().mass_kg - a0.mass_kg).abs() <= 1e-15);

    // 3. Explicit GasVolume and Restriction lowering refusals.
    for bad in [
        build_pair(gas_card("bad-c", SPECIFIC_HEAT, 1.3, Some(1.5)), &qpa, ok_card("gb"), &qpb, 1e-6, STREAM_COND, false, false, false, None),
        build_pair(ok_card("ga"), &[("initial_pressure", q(2e5, PRESSURE))], ok_card("gb"), &qpb, 1e-6, STREAM_COND, false, false, false, None),
        build_pair(ok_card("ga"), &[("carried_fraction_0", q(0.5, Dims::NONE)), ("carried_fraction_1", q(0.2, Dims::NONE))], ok_card("gb"), &qpb, 1e-6, STREAM_COND, false, false, false, None),
        build_pair(ok_card("ga"), &[("carried_fraction_foo", q(0.5, Dims::NONE))], ok_card("gb"), &qpb, 1e-6, STREAM_COND, false, false, false, None),
        build_pair(gas_card("c2", SPECIFIC_HEAT, 1.3, Some(2.0)), &[("carried_fraction_0", q(0.6, Dims::NONE)), ("carried_fraction_1", q(0.6, Dims::NONE))], gas_card("c2b", SPECIFIC_HEAT, 1.3, Some(2.0)), &[("carried_fraction_0", q(0.3, Dims::NONE)), ("carried_fraction_1", q(0.3, Dims::NONE))], 1e-6, STREAM_COND, false, false, false, None),
        build_pair(ok_card("ga"), &[("initial_pressure", q(0.0, PRESSURE)), ("carried_fraction_0", q(0.5, Dims::NONE))], ok_card("gb"), &qpb, 1e-6, STREAM_COND, false, false, false, None),
        build_pair(gas_card("bad-g", SPECIFIC_HEAT, 1.0, Some(1.0)), &qpa, ok_card("gb"), &qpb, 1e-6, STREAM_COND, false, false, false, None),
        build_pair(gas_card("bad-r", LENGTH, 1.3, Some(1.0)), &qpa, ok_card("gb"), &qpb, 1e-6, STREAM_COND, false, false, false, None),
        build_pair(ok_card("ga"), &qpa, ok_card("gb"), &qpb, 1e-6, STREAM_COND, true, false, false, None),
        build_pair(ok_card("ga"), &qpa, ok_card("gb"), &qpb, 1e-6, LENGTH, false, false, false, None),
        build_pair(ok_card("ga"), &qpa, ok_card("gb"), &qpb, 0.0, STREAM_COND, false, false, false, None),
        build_pair(ok_card("ga"), &qpa, ok_card("gb"), &qpb, 1e-6, STREAM_COND, false, true, false, None),
        build_pair(gas_card("c0", SPECIFIC_HEAT, 1.3, None), &[], ok_card("gb"), &qpb, 1e-6, STREAM_COND, false, false, false, None),
        build_pair(ok_card("ga"), &qpa, ok_card("gb"), &qpb, 1e-6, STREAM_COND, false, false, true, None),
    ] {
        assert!(reg_k.lower(&bad.0, &bad.1).is_err());
    }

    // 4. Full 5-unit declarative process train under `slices`:
    //    GasVolume (feed) -> MembraneSeparator -> ReactionVolume -> Restriction -> AdsorptionBed.
    #[cfg(feature = "slices")]
    {
        use fs_gas::process_components::ReactionVolumeState;
        use fs_porous::adsorption_bed::AdsorptionBedState;
        use fs_system::lowering::owners::try_register_owner_defaults;

        const MASS: Dims = Dims([0, 1, 0, 0, 0, 0]);
        const MOLAR_MASS: Dims = Dims([0, 1, 0, 0, 0, -1]);
        const SPEC_ENERGY: Dims = Dims([2, 0, -2, 0, 0, 0]);
        const INV_P: Dims = Dims([1, -1, 2, 0, 0, 0]);
        let mut reg = LoweringRegistry::with_kernel_defaults();
        try_register_owner_defaults(&mut reg).unwrap();
        let mk = |chem: &str, claims: ClaimSet| {
            MaterialCard::assemble(
                MaterialStateId {
                    chemistry: chem.to_owned(),
                    phase: "gas".to_owned(),
                    process: "pure".to_owned(),
                    revision: 0,
                },
                claims,
                Vec::new(),
            )
            .unwrap()
        };
        let mut cards = CardStore::new();
        let feed_mat = cards.insert_material(ok_card("feed-gas"));
        let mut meta_c = ClaimSet::new();
        meta_c.insert_claim(scalar_claim("species_count", 2.0, Dims::NONE, "n")).unwrap();
        meta_c.insert_claim(scalar_claim("reaction_count", 1.0, Dims::NONE, "r")).unwrap();
        meta_c.insert_claim(scalar_claim("reference_temperature", 300.0, TEMPERATURE, "t")).unwrap();
        let meta_id = cards.insert_material(mk("rx-meta", meta_c));
        let rsp = |nm: &str, u: f64| {
            let mut c = ClaimSet::new();
            c.insert_claim(scalar_claim("molar_mass", 0.04, MOLAR_MASS, "m")).unwrap();
            c.insert_claim(scalar_claim("specific_heat_capacity_v", 700.0, SPECIFIC_HEAT, "cv")).unwrap();
            c.insert_claim(scalar_claim("formation_internal_energy", u, SPEC_ENERGY, "u")).unwrap();
            c.insert_claim(scalar_claim("element_atoms_0", 1.0, Dims::NONE, "a")).unwrap();
            mk(nm, c)
        };
        let ra_id = cards.insert_material(rsp("sp-A", 5.0e4));
        let rb_id = cards.insert_material(rsp("sp-B", 0.0));
        let mut rxc = ClaimSet::new();
        rxc.insert_claim(scalar_claim("stoich_nu_0", -1.0, Dims::NONE, "n0")).unwrap();
        rxc.insert_claim(scalar_claim("stoich_nu_1", 1.0, Dims::NONE, "n1")).unwrap();
        rxc.insert_claim(scalar_claim("forward_order_0", 1.0, Dims::NONE, "f0")).unwrap();
        rxc.insert_claim(scalar_claim("arrhenius_a_f", 1.0, FREQUENCY, "af")).unwrap();
        rxc.insert_claim(scalar_claim("activation_temp_f", 0.0, TEMPERATURE, "ta")).unwrap();
        let rxn_id = cards.insert_material(mk("rxn-AB", rxc));
        let mut sc = ClaimSet::new();
        sc.insert_claim(scalar_claim("porosity", 0.5, Dims::NONE, "e")).unwrap();
        sc.insert_claim(scalar_claim("density", 40.0, DENSITY, "d")).unwrap();
        sc.insert_claim(scalar_claim("specific_heat_capacity", 900.0, SPECIFIC_HEAT, "cp")).unwrap();
        sc.insert_claim(scalar_claim("reference_temperature", 300.0, TEMPERATURE, "tr")).unwrap();
        let sorb_id = cards.insert_material(mk("zeolite-5u", sc));
        let asp = |nm: &str, qm: f64, b0: f64, kl: f64| {
            let mut c = ClaimSet::new();
            c.insert_claim(scalar_claim("molar_mass", 0.04, MOLAR_MASS, "m")).unwrap();
            c.insert_claim(scalar_claim("specific_heat_capacity_v", 700.0, SPECIFIC_HEAT, "cv")).unwrap();
            c.insert_claim(scalar_claim("langmuir_max_capacity", qm, Dims::NONE, "q")).unwrap();
            c.insert_claim(scalar_claim("langmuir_affinity_ref", b0, INV_P, "b")).unwrap();
            c.insert_claim(scalar_claim("isosteric_heat_of_adsorption", 0.0, SPEC_ENERGY, "h")).unwrap();
            c.insert_claim(scalar_claim("ldf_rate_constant", kl, FREQUENCY, "k")).unwrap();
            mk(nm, c)
        };
        let aa_id = cards.insert_material(asp("ads-A", 0.12, 2.0e-5, 2.0));
        let ab_id = cards.insert_material(asp("ads-B", 0.0, 0.0, 0.0));
        let mut mc = ClaimSet::new();
        mc.insert_claim(scalar_claim("species_count", 2.0, Dims::NONE, "n")).unwrap();
        mc.insert_claim(scalar_claim("molar_mass_0", 0.04, MOLAR_MASS, "m0")).unwrap();
        mc.insert_claim(scalar_claim("permeance_0", 2.0e-8, STREAM_COND, "p0")).unwrap();
        mc.insert_claim(scalar_claim("molar_mass_1", 0.04, MOLAR_MASS, "m1")).unwrap();
        mc.insert_claim(scalar_claim("permeance_1", 0.0, STREAM_COND, "p1")).unwrap();
        let mem_card = cards.insert_interface("membrane-separator", interface_card(mc, "mem")).unwrap();
        let mut oc = ClaimSet::new();
        oc.insert_claim(scalar_claim("conductance", 1.0e-7, STREAM_COND, "g")).unwrap();
        let orif_card = cards.insert_interface("stream-restriction", interface_card(oc, "orif")).unwrap();

        let mut catalog = EntityCatalog::new();
        let root = catalog.declare(EntityDeclaration::assembly("train5")).unwrap();
        let e_feed = catalog.declare(EntityDeclaration::part(root, "feed")).unwrap();
        let s_feed = catalog.declare(EntityDeclaration::surface(e_feed, "out")).unwrap();
        let e_rx = catalog.declare(EntityDeclaration::part(root, "rx")).unwrap();
        let s_rx_in = catalog.declare(EntityDeclaration::surface(e_rx, "in")).unwrap();
        let s_rx_out = catalog.declare(EntityDeclaration::surface(e_rx, "out")).unwrap();
        let e_bed = catalog.declare(EntityDeclaration::part(root, "bed")).unwrap();
        let s_bed = catalog.declare(EntityDeclaration::surface(e_bed, "in")).unwrap();
        let e_mem = catalog.declare(EntityDeclaration::interface(root, "mem", InterfacePair::ordered(s_feed, s_rx_in))).unwrap();
        let e_orif = catalog.declare(EntityDeclaration::interface(root, "orif", InterfacePair::ordered(s_rx_out, s_bed))).unwrap();

        let mref = |id, pairs: &[(&str, QtyAny)]| {
            let mut r = mat_ref(id);
            r.query_point = qp(pairs);
            r
        };
        let input = DraftAssemblyInput {
            name: "train5".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: fixed_time_plan(2.0, 0.05),
            parts: vec![
                DraftPartDecl {
                    name: "feed".to_owned(),
                    entity: e_feed,
                    kind: DraftPartKind::Cavity,
                    geometry: box_vol(0.10),
                    materials: vec![mref(feed_mat, &[("initial_pressure", q(2.5e5, PRESSURE)), ("carried_fraction_0", q(0.8, Dims::NONE))])],
                    physics: BTreeSet::from([PhysicsDomain::Fluid, PhysicsDomain::Chemistry]),
                    fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                    uncertainty: Vec::new(),
                    initial: init_t(320.0),
                    nuclear_data: None,
                    gravcomp: None,
                },
                DraftPartDecl {
                    name: "rx".to_owned(),
                    entity: e_rx,
                    kind: DraftPartKind::Cavity,
                    geometry: box_vol(0.10),
                    materials: vec![
                        mat_ref(meta_id),
                        mref(ra_id, &[("initial_mass", q(0.08, MASS))]),
                        mref(rb_id, &[("initial_mass", q(0.08, MASS))]),
                        mat_ref(rxn_id),
                    ],
                    physics: BTreeSet::from([PhysicsDomain::Thermal, PhysicsDomain::Fluid, PhysicsDomain::Chemistry]),
                    fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                    uncertainty: Vec::new(),
                    initial: init_t(310.0),
                    nuclear_data: None,
                    gravcomp: None,
                },
                DraftPartDecl {
                    name: "bed".to_owned(),
                    entity: e_bed,
                    kind: DraftPartKind::Solid,
                    geometry: box_vol(0.20),
                    materials: vec![
                        mat_ref(sorb_id),
                        mref(aa_id, &[("initial_gas_mass", q(0.04, MASS))]),
                        mref(ab_id, &[("initial_gas_mass", q(0.08, MASS))]),
                    ],
                    physics: BTreeSet::from([PhysicsDomain::Thermal, PhysicsDomain::Fluid]),
                    fidelity: policy_rungs(vec![FidelityRung::Lumped]),
                    uncertainty: Vec::new(),
                    initial: init_t(300.0),
                    nuclear_data: None,
                    gravcomp: None,
                },
            ],
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            interfaces: vec![
                DraftInterfaceDecl {
                    name: "mem".to_owned(),
                    entity: e_mem,
                    feature_a: s_feed,
                    feature_b: s_rx_in,
                    kind: DraftInterfaceKind::ThermalContact { law_card: mem_card, third_body: None, state: Vec::new() },
                },
                DraftInterfaceDecl {
                    name: "orif".to_owned(),
                    entity: e_orif,
                    feature_a: s_rx_out,
                    feature_b: s_bed,
                    kind: DraftInterfaceKind::ThermalContact { law_card: orif_card, third_body: None, state: Vec::new() },
                },
            ],
            sources: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
        };
        let draft = DraftAssembly::admit(input, &base_scenario("train5")).unwrap();
        let mut sys = reg.lower(&draft, &cards).expect("lower 5-unit declarative process train");
        let nf = sys.node_map["feed"];
        let nr = sys.node_map["rx"];
        let nb = sys.node_map["bed"];
        let f0 = sys.system.state::<GasContents>(nf).unwrap().clone();
        let m_tot0 = f0.mass_kg + 0.16 + 0.12;
        for _ in 0..40 {
            with_cx(&gate, |cx| sys.system.step(0.05, cx)).unwrap();
        }
        let f1 = sys.system.state::<GasContents>(nf).unwrap().clone();
        let r1 = *sys.system.state::<ReactionVolumeState>(nr).unwrap();
        let b1 = *sys.system.state::<AdsorptionBedState>(nb).unwrap();
        assert!(f1.mass_kg < f0.mass_kg);
        assert!(((f1.mass_kg - f1.carried_kg[0]) - (f0.mass_kg - f0.carried_kg[0])).abs() <= 1.0e-14);
        assert!(b1.adsorbed_mass_kg[0] > 0.005);
        assert!((f1.mass_kg + r1.total_mass_kg(2) + b1.total_mass_kg(2) - m_tot0).abs() <= 1.0e-13);
        assert!(sys.system.ledger().energy_residual_j().abs() <= 1.0e-8);

        // 5. Regression for cross-branch stream scale mismatch (10x membrane permeance +
        //    pressure-reversal zero crossing across `rx <-> orif <-> bed`, previously tripping
        //    `SystemError::InterfaceCarried` when Stream FlowIn shared block-wide group_scale).
        let mut rev_cards = cards;
        let mut mc_fast = ClaimSet::new();
        mc_fast.insert_claim(scalar_claim("species_count", 2.0, Dims::NONE, "n")).unwrap();
        mc_fast.insert_claim(scalar_claim("molar_mass_0", 0.04, MOLAR_MASS, "m0")).unwrap();
        mc_fast.insert_claim(scalar_claim("permeance_0", 2.0e-7, STREAM_COND, "p0")).unwrap();
        mc_fast.insert_claim(scalar_claim("molar_mass_1", 0.04, MOLAR_MASS, "m1")).unwrap();
        mc_fast.insert_claim(scalar_claim("permeance_1", 0.0, STREAM_COND, "p1")).unwrap();
        let mem_fast = rev_cards
            .insert_interface("membrane-separator", interface_card(mc_fast, "mem-fast"))
            .unwrap();
        let mut rev_input = draft.input().clone();
        rev_input.name = "train5_reversal".to_owned();
        rev_input.parts[1].geometry = box_vol(0.15);
        rev_input.parts[2].geometry = box_vol(0.10);
        if let DraftInterfaceKind::ThermalContact { law_card, .. } = &mut rev_input.interfaces[0].kind {
            *law_card = mem_fast;
        }
        let rev_draft = DraftAssembly::admit(rev_input, &base_scenario("train5_reversal")).unwrap();
        let mut rev_sys = reg
            .lower(&rev_draft, &rev_cards)
            .expect("lower mismatched-flux reversal train");
        let rnf = rev_sys.node_map["feed"];
        let rnr = rev_sys.node_map["rx"];
        let rnb = rev_sys.node_map["bed"];
        for _ in 0..40 {
            with_cx(&gate, |cx| rev_sys.system.step(0.05, cx))
                .expect("mismatched-flux zero-crossing step must not trip InterfaceCarried");
        }
        let rf1 = rev_sys.system.state::<GasContents>(rnf).unwrap().clone();
        let rr1 = *rev_sys.system.state::<ReactionVolumeState>(rnr).unwrap();
        let rb1 = *rev_sys.system.state::<AdsorptionBedState>(rnb).unwrap();
        assert!((rf1.mass_kg + rr1.total_mass_kg(2) + rb1.total_mass_kg(2) - m_tot0).abs() <= 1.0e-13);
        assert!(rev_sys.system.ledger().energy_residual_j().abs() <= 1.0e-8);
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn typed_acoustic_assembly_lowers_through_registry_with_oracles_and_refusals() {
    use fs_scenario::{
        AcousticAssembly, AmbientGas, BeatingReed, BowStroke, CylinderSegment, HelmholtzCavity,
        Listener, NeckEnd, Pluck, PrestressedString, RadiatingPlate, RayleighParams, ThinPlate,
        ToneHole, UnilateralObstacle, ViscothermalDuct, VolumeVelocityPulse, WaveguideEnd,
    };

    let cards = CardStore::new();
    let registry = LoweringRegistry::with_kernel_defaults();

    // 1. Stiff steel string + simply-supported isotropic Kirchhoff plate +
    //    Helmholtz cavity lowered directly from typed fs_scenario::AcousticAssembly.
    let e_iso = 10.0e9;
    let nu_iso = 0.30;
    let g_iso = e_iso / (2.0 * (1.0 + nu_iso));
    let guitar = AcousticAssembly {
        ambient: AmbientGas::sea_level(),
        string: Some(PrestressedString {
            length_m: 0.65,
            tension_n: 72.0,
            lin_density_kg_m: 4.0e-4,
            axial_stiffness_n: 0.0,
            width_m: 0.0005,
            n_modes: 8,
            damping_ratio: 0.002,
            rayleigh: None,
            bending_stiffness_n_m2: 1.2e-4,
            kelvin_voigt_bending: None,
            relaxation_bending: None,
            polarization_detune: 0.0,
            moving_end: false,
            tension_loss_factor: None,
            bending_loss_factor: None,
        }),
        duct: None,
        pluck: Some(Pluck {
            station_frac: 0.2,
            height_m: 0.002,
        }),
        bow: None,
        blow: None,
        reed: None,
        soundboard: None,
        body_modes: Vec::new(),
        plate: Some(ThinPlate {
            length_m: 0.48,
            width_m: 0.36,
            thickness_m: 0.003,
            density_kg_m3: 450.0,
            e1_pa: e_iso,
            e2_pa: e_iso,
            nu12: nu_iso,
            g12_pa: g_iso,
            material_angle_rad: 0.0,
            damping_ratio: 0.015,
            thermoelastic: None,
            kelvin_voigt_bending: None,
            n_modes: 6,
            geometric_nonlinearity: false,
            pretension_n_m: 0.0,
            clamped: false,
        }),
        cavity: Some(HelmholtzCavity {
            volume_m3: 0.016,
            neck_radius_m: 0.045,
            neck_length_m: 0.003,
            inner_end: NeckEnd::Flanged,
            outer_end: NeckEnd::Flanged,
        }),
        obstacles: Vec::new(),
        contact_texture: None,
        listener: Listener { distance_m: 1.0 },
        sample_rate_hz: 48_000,
        duration_s: 0.01,
    };

    let spec = AcousticAssemblySpec::from_acoustic_assembly("typed_guitar", &guitar)
        .expect("typed guitar AcousticAssembly translates cleanly");
    assert_eq!(spec.members.len(), 4);
    assert_eq!(spec.members[0].name, "plate");
    assert_eq!(spec.members[1].name, "string");
    assert_eq!(spec.members[1].coupled_to.as_deref(), Some("plate"));
    assert_eq!(spec.members[2].name, "cavity");
    assert_eq!(spec.members[3].name, "cavity_neck");
    assert_eq!(spec.members[3].coupled_to.as_deref(), Some("cavity"));

    assert_eq!(spec.members[1].parameters["pluck_fraction"].0, 0.2);
    assert_eq!(spec.members[1].parameters["pluck_displacement_m"].0, 0.002);

    // Verify exact Helmholtz resonance frequency from lowered compliance & neck inertance.
    let c_air = (1.4 * 287.058 * 288.15_f64).sqrt();
    let a = 0.045_f64;
    let l_eff = 0.003 + 2.0 * (8.0 / (3.0 * std::f64::consts::PI)) * a;
    let f_helmholtz_exact =
        (c_air / (2.0 * std::f64::consts::PI)) * ((std::f64::consts::PI * a * a) / (0.016 * l_eff)).sqrt();
    let comp = spec.members[2].parameters["acoustic_compliance_m5_n"].0;
    let inert = spec.members[3].parameters["acoustic_inertance_kg_m4"].0;
    let f_helmholtz_lowered = 1.0 / (2.0 * std::f64::consts::PI * (comp * inert).sqrt());
    assert!(
        (f_helmholtz_lowered - f_helmholtz_exact).abs() <= 1.0e-12 * f_helmholtz_exact,
        "Helmholtz resonance mismatch: lowered={f_helmholtz_lowered} exact={f_helmholtz_exact}"
    );

    let mut lowered = registry
        .lower_acoustic_assembly("typed_guitar", &guitar, None, &cards)
        .expect("typed guitar AcousticAssembly lowers into kernel System");
    assert!(lowered.node_map.contains_key("plate.modal_bank"));
    assert!(lowered.node_map.contains_key("string.modal_bank"));
    assert!(lowered.node_map.contains_key("string.bridge_spring"));
    assert!(lowered.node_map.contains_key("cavity.compliance"));
    assert!(lowered.node_map.contains_key("cavity_neck.inertance"));

    // Non-input emergence check: the plucked string carries the exact Fourier
    // sine projection of the triangular pluck, transfers energy into the
    // coupled Kirchhoff plate across the bridge spring during stepping,
    // dissipates positive heat to the ambient sink, and closes the energy
    // ledger to machine precision.
    let string_node = lowered.node_map["string.modal_bank"];
    let plate_node = lowered.node_map["plate.modal_bank"];
    let p_frac = 0.2_f64;
    let h_pluck = 0.002_f64;
    let init_string = lowered
        .system
        .state::<fs_system::elements::ModalBankState>(string_node)
        .expect("string.modal_bank exposes ModalBankState");
    for n in 1..=8_usize {
        let nf = n as f64;
        let expected_q = (2.0 * h_pluck
            / (std::f64::consts::PI * std::f64::consts::PI * nf * nf * p_frac * (1.0 - p_frac)))
            * (nf * std::f64::consts::PI * p_frac).sin();
        assert!(
            (init_string.displacement[n - 1] - expected_q).abs() <= 1.0e-14,
            "mode {n} pluck projection mismatch: got={} expected={expected_q}",
            init_string.displacement[n - 1]
        );
    }
    let gate = CancelGate::new_clock_free();
    let dt = 1.0 / 48_000.0;
    with_cx(&gate, |cx| {
        for _ in 0..20 {
            let _ = lowered.system.step(dt, cx).unwrap();
        }
    });
    let after_plate = lowered
        .system
        .state::<fs_system::elements::ModalBankState>(plate_node)
        .expect("plate.modal_bank exposes ModalBankState");
    assert!(
        after_plate.displacement.iter().any(|&q| q.abs() > 0.0),
        "bridge-coupled Kirchhoff plate must be excited by the plucked string"
    );
    assert!(lowered.system.ledger().energy_residual_j().abs() <= 1.0e-12);
    assert!(
        lowered.system.ledger().sink_heat_j() > 0.0,
        "damped plucked guitar must dissipate positive heat to ambient sink"
    );
    assert!(
        lowered.system.ledger().stored_change_j() < 0.0,
        "damped plucked guitar must draw down its initial elastic stored energy"
    );

    // 2. Closed-open cylindrical clarinet bore with explicit multi-mode duct count + Rayleigh string.
    let clarinet = AcousticAssembly {
        ambient: AmbientGas::sea_level(),
        string: None,
        duct: Some(ViscothermalDuct {
            segments: vec![CylinderSegment::cylinder(0.0075, 0.58)],
            tone_holes: Vec::new(),
            termination: WaveguideEnd::Closed,
            wall: None,
        }),
        pluck: None,
        bow: None,
        blow: None,
        reed: None,
        soundboard: None,
        body_modes: Vec::new(),
        plate: None,
        cavity: None,
        obstacles: Vec::new(),
        contact_texture: None,
        listener: Listener { distance_m: 1.0 },
        sample_rate_hz: 48_000,
        duration_s: 0.01,
    };
    let clarinet_spec =
        AcousticAssemblySpec::from_acoustic_assembly_with_duct_modes("clarinet", &clarinet, Some(6))
            .expect("uniform cylindrical clarinet bore translates");
    let f1_declared = clarinet_spec.members[0].parameters["fundamental_frequency_hz"].0;
    let f1_exact = c_air / (4.0 * 0.58);
    assert!((f1_declared - f1_exact).abs() <= 1.0e-12 * f1_exact);
    assert_eq!(clarinet_spec.members[0].parameters["end_condition"].0, 1.0);
    assert!(clarinet_spec.members[0].parameters["viscothermal_resistance"].0 > 0.0);

    let mut lowered_clarinet = registry
        .lower_acoustic_assembly("clarinet", &clarinet, Some(6), &cards)
        .expect("multi-mode clarinet bore lowers");
    assert!(lowered_clarinet.node_map.contains_key("duct.modal_bank"));
    with_cx(&gate, |cx| {
        for _ in 0..10 {
            let _ = lowered_clarinet.system.step(dt, cx).unwrap();
        }
    });
    assert!(lowered_clarinet.system.ledger().energy_residual_j().abs() <= 1.0e-12);

    // 3. Rayleigh-damped string + named-Hertz soundboard lowers cleanly.
    let mut rayleigh_guitar = guitar.clone();
    rayleigh_guitar.plate = None;
    rayleigh_guitar.cavity = None;
    rayleigh_guitar.soundboard = Some(RadiatingPlate {
        area_m2: 0.14,
        mass_kg: 0.05,
        frequency_hz: 195.0,
        damping_ratio: 0.02,
    });
    if let Some(s) = rayleigh_guitar.string.as_mut() {
        s.damping_ratio = 0.0;
        s.rayleigh = Some(RayleighParams {
            alpha_per_s: 1.5,
            beta_s: 2.0e-6,
        });
    }
    let lowered_rayleigh = registry
        .lower_acoustic_assembly("rayleigh_guitar", &rayleigh_guitar, None, &cards)
        .expect("Rayleigh string + RadiatingPlate soundboard lowers");
    assert!(lowered_rayleigh.node_map.contains_key("soundboard.modal_mass"));
    assert!(lowered_rayleigh.node_map.contains_key("string.bridge_spring"));

    // 3b. Unrotated orthotropic Sitka-spruce Kirchhoff ThinPlate lowers cleanly
    //     and matches exact Navier orthotropic eigenfrequencies (and single-mode
    //     plucked string preserves both pluck_fraction and pluck_displacement_m).
    let mut spruce_guitar = guitar.clone();
    {
        let p = spruce_guitar.plate.as_mut().unwrap();
        p.e1_pa = 11.0e9;
        p.e2_pa = 0.85e9;
        p.nu12 = 0.37;
        p.g12_pa = 0.75e9;
        p.n_modes = 8;
    }
    let spruce_spec = AcousticAssemblySpec::from_acoustic_assembly("spruce_guitar", &spruce_guitar)
        .expect("unrotated orthotropic Sitka-spruce plate translates cleanly");
    let p_params = &spruce_spec.members[0].parameters;
    let nu21 = 0.37 * (0.85e9 / 11.0e9);
    let h = 0.003_f64;
    let denom = 12.0 * (1.0 - 0.37 * nu21);
    let d_x = 11.0e9 * h * h * h / denom;
    let d_y = 0.85e9 * h * h * h / denom;
    let d_xy = 0.75e9 * h * h * h / 12.0;
    let h_eff = nu21 * d_x + 2.0 * d_xy;
    let areal = 450.0 * h;
    let a2 = 0.48_f64 * 0.48_f64;
    let b2 = 0.36_f64 * 0.36_f64;
    let f11_exact = 0.5
        * std::f64::consts::PI
        * ((d_x / (a2 * a2) + 2.0 * h_eff / (a2 * b2) + d_y / (b2 * b2)) / areal).sqrt();
    assert!((p_params["modal_frequency_hz"].0 - f11_exact).abs() <= 1.0e-12 * f11_exact);
    assert!((p_params["orthotropic_dy_dx_ratio"].0 - d_y / d_x).abs() <= 1.0e-12);
    assert!((p_params["orthotropic_h_dx_ratio"].0 - h_eff / d_x).abs() <= 1.0e-12);
    let mut lowered_spruce = registry
        .lower_acoustic_assembly("spruce_guitar", &spruce_guitar, None, &cards)
        .expect("unrotated orthotropic Sitka-spruce guitar lowers into kernel System");
    with_cx(&gate, |cx| {
        for _ in 0..10 {
            let _ = lowered_spruce.system.step(dt, cx).unwrap();
        }
    });
    assert!(lowered_spruce.system.ledger().energy_residual_j().abs() <= 1.0e-12);
    assert!(lowered_spruce.system.ledger().sink_heat_j() > 0.0);

    // Single-mode plucked string keeps both pluck_fraction and pluck_displacement_m.
    let mut mono_string = rayleigh_guitar.clone();
    mono_string.soundboard = None;
    {
        let s = mono_string.string.as_mut().unwrap();
        s.n_modes = 1;
        s.bending_stiffness_n_m2 = 0.0;
    }
    let mono_spec = AcousticAssemblySpec::from_acoustic_assembly("mono_string", &mono_string)
        .expect("single-mode plucked string translates");
    assert_eq!(mono_spec.members[0].parameters["pluck_fraction"].0, 0.2);
    assert_eq!(
        mono_spec.members[0].parameters["pluck_displacement_m"].0,
        0.002
    );
    let mut lowered_mono = registry
        .lower_acoustic_assembly("mono_string", &mono_string, None, &cards)
        .expect("single-mode plucked string lowers with nonzero pluck energy");
    let mono_mass = lowered_mono.node_map["string.mass"];
    let expected_q1 = (2.0 * h_pluck
        / (std::f64::consts::PI * std::f64::consts::PI * p_frac * (1.0 - p_frac)))
        * (std::f64::consts::PI * p_frac).sin();
    let mono_init = lowered_mono
        .system
        .state::<Motion>(mono_mass)
        .expect("string.mass exposes Motion");
    assert!((mono_init.position_m - expected_q1).abs() <= 1.0e-14);
    with_cx(&gate, |cx| {
        for _ in 0..10 {
            let _ = lowered_mono.system.step(dt, cx).unwrap();
        }
    });
    assert!(lowered_mono.system.ledger().energy_residual_j().abs() <= 1.0e-12);
    assert!(lowered_mono.system.ledger().sink_heat_j() > 0.0);

    // 4. Fail-closed refusals: never silently drop unsupported physics or fields.
    let mut humid = guitar.clone();
    humid.ambient.relative_humidity = 0.5;
    assert!(AcousticAssemblySpec::from_acoustic_assembly("humid", &humid).is_err());

    let mut kc_string = guitar.clone();
    kc_string.string.as_mut().unwrap().axial_stiffness_n = 1.0e4;
    assert!(AcousticAssemblySpec::from_acoustic_assembly("kc", &kc_string).is_err());

    let mut clamped_plate = guitar.clone();
    clamped_plate.plate.as_mut().unwrap().clamped = true;
    assert!(AcousticAssemblySpec::from_acoustic_assembly("clamped", &clamped_plate).is_err());

    let mut rotated_ortho_plate = spruce_guitar.clone();
    rotated_ortho_plate.plate.as_mut().unwrap().material_angle_rad = 0.35;
    assert!(AcousticAssemblySpec::from_acoustic_assembly("rot_ortho", &rotated_ortho_plate).is_err());

    let mut with_bow = guitar.clone();
    with_bow.bow = Some(BowStroke {
        station_frac: 0.12,
        normal_force_n: 0.5,
        velocity_m_s: 0.2,
        mu_static: 0.8,
        mu_dynamic: 0.3,
        stribeck_m_s: 0.05,
    });
    assert!(AcousticAssemblySpec::from_acoustic_assembly("bow", &with_bow).is_err());

    let mut with_reed = clarinet.clone();
    with_reed.reed = Some(BeatingReed {
        rest_opening_m: 1.0e-3,
        width_m: 0.013,
        closing_pressure_pa: 3500.0,
        blowing_pressure_pa: 2500.0,
        attack_s: 0.02,
        mass_kg: 0.0,
        stiffness_n_m: 0.0,
        damping_ratio: 0.0,
    });
    assert!(AcousticAssemblySpec::from_acoustic_assembly("reed", &with_reed).is_err());

    let mut with_blow = clarinet.clone();
    with_blow.blow = Some(VolumeVelocityPulse {
        peak_m3_s: 1.0e-4,
        duration_s: 0.002,
    });
    assert!(AcousticAssemblySpec::from_acoustic_assembly("blow", &with_blow).is_err());

    let mut with_obs = guitar.clone();
    with_obs.obstacles.push(UnilateralObstacle {
        stations: vec![0.5],
        gaps_m: vec![0.001],
        measures_m: vec![0.01],
        stiffness: 1.0e6,
        alpha: 1.5,
        mu_kinetic: 0.0,
        mu_static: 0.0,
        friction_regularization_m_s: None,
        internal_loss: 0.0,
        provenance: "test".to_owned(),
    });
    assert!(AcousticAssemblySpec::from_acoustic_assembly("obs", &with_obs).is_err());

    let mut tapered = clarinet.clone();
    tapered.duct.as_mut().unwrap().segments = vec![CylinderSegment::taper(0.006, 0.012, 0.5)];
    assert!(AcousticAssemblySpec::from_acoustic_assembly("taper", &tapered).is_err());

    let mut with_hole = clarinet.clone();
    with_hole.duct.as_mut().unwrap().tone_holes.push(ToneHole {
        after_segment: 0,
        radius_m: 0.004,
        chimney_m: 0.005,
        open_fraction: 1.0,
    });
    assert!(AcousticAssemblySpec::from_acoustic_assembly("hole", &with_hole).is_err());

    let mut both_plates = guitar.clone();
    both_plates.soundboard = Some(RadiatingPlate {
        area_m2: 0.14,
        mass_kg: 0.05,
        frequency_hz: 195.0,
        damping_ratio: 0.02,
    });
    assert!(AcousticAssemblySpec::from_acoustic_assembly("both", &both_plates).is_err());

    let empty = AcousticAssembly {
        ambient: AmbientGas::sea_level(),
        string: None,
        duct: None,
        pluck: None,
        bow: None,
        blow: None,
        reed: None,
        soundboard: None,
        body_modes: Vec::new(),
        plate: None,
        cavity: None,
        obstacles: Vec::new(),
        contact_texture: None,
        listener: Listener { distance_m: 1.0 },
        sample_rate_hz: 48_000,
        duration_s: 0.01,
    };
    assert!(AcousticAssemblySpec::from_acoustic_assembly("empty", &empty).is_err());
}
