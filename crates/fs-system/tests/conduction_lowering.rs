//! Named face heating reaches the finite-element owner through an assembly.
//! Material values below are declared analytic fixtures, not measurements.

#![cfg(feature = "conduction-slices")]

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::hash_bytes;
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    ClaimSet, InterfaceSystemCard, InterpolationPolicy, MaterialCard, MaterialStateId,
    PropertyClaim, PropertyKey, PropertyValue, Provenance, SurfaceSpec, SystemContext,
    UncertaintyModel,
};
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::draft::{
    DraftAssembly, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource, DraftInitialState,
    DraftInterfaceDecl, DraftInterfaceKind, DraftPartDecl, DraftPartKind, FidelityErrorBudget,
    FidelityPolicy, FidelityRung, PhysicsDomain, PrimitiveShape, SourceDecl, SourceTarget,
    StepPolicy, TimeHistory, TimePlan, TimeScheme,
};
use fs_scenario::assembly::{MaterialRef, ParameterKey, ReferenceState};
use fs_scenario::{EntityCatalog, EntityDeclaration, FrameId, InterfacePair, Scenario};
use fs_system::lowering::Observed;
use fs_system::lowering::owners::register_owner_defaults;
use fs_system::{CardStore, LoweredSystem, LoweringError, LoweringRegistry};

const LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);
const TIME: Dims = Dims([0, 0, 1, 0, 0, 0]);
const TEMPERATURE: Dims = Dims([0, 0, 0, 1, 0, 0]);
const POWER: Dims = Dims([2, 1, -3, 0, 0, 0]);
const CAPACITANCE: f64 = 100.0; // rho * c_p * V = 2 * 50 * 1 J/K.

fn claims(values: &[(&str, f64, Dims)]) -> ClaimSet {
    let mut result = ClaimSet::new();
    for &(name, value, dims) in values {
        result
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(name, dims),
                value: PropertyValue::Scalar { value, dims },
                validity: ValidityDomain::unconstrained(),
                uncertainty: UncertaintyModel::Unstated,
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: Vec::new(),
                provenance: Provenance {
                    source: "declared finite-element face-heating fixture, not measured".into(),
                    license: "CC0-1.0".into(),
                    artifact: Some(hash_bytes(b"finite-element face-heating fixture v1")),
                },
            })
            .unwrap();
    }
    result
}

fn fixture(contact: bool) -> (DraftAssemblyInput, CardStore) {
    let state = MaterialStateId {
        chemistry: "synthetic-conductor".into(),
        phase: "solid".into(),
        process: "analytic-fixture".into(),
        revision: 0,
    };
    let material = MaterialCard::assemble(
        state.clone(),
        claims(&[
            ("density", 2.0, Dims([-3, 1, 0, 0, 0, 0])),
            ("specific_heat_capacity", 50.0, Dims([2, 0, -2, -1, 0, 0])),
            ("thermal_conductivity", 10.0, Dims([1, 1, -3, -1, 0, 0])),
        ]),
        Vec::new(),
    )
    .unwrap();
    let mut cards = CardStore::new();
    let card = cards.insert_material(material);
    let mut catalog = EntityCatalog::new();
    let root = catalog.declare(EntityDeclaration::assembly("heated-box")).unwrap();
    let mut parts = Vec::new();
    for index in 0..if contact { 2 } else { 1 } {
        let name = if index == 0 { "sample" } else { "neighbour" };
        let entity = catalog.declare(EntityDeclaration::part(root, name)).unwrap();
        parts.push(DraftPartDecl {
            name: name.into(),
            entity,
            kind: DraftPartKind::Solid,
            geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                lx: QtyAny::new(1.0, LENGTH),
                ly: QtyAny::new(1.0, LENGTH),
                lz: QtyAny::new(1.0, LENGTH),
            }),
            materials: vec![MaterialRef {
                card,
                query_point: Vec::new(),
                frame: FrameId(0),
                layer: None,
                unknown: Vec::new(),
            }],
            physics: [PhysicsDomain::Thermal].into(),
            fidelity: FidelityPolicy {
                rungs: vec![FidelityRung::FiniteElement {
                    order: 1,
                    h_target: QtyAny::new(if index == 0 { 0.5 } else { 1.0 }, LENGTH),
                }],
                error_budget: FidelityErrorBudget {
                    relative_tol: 1e-8,
                    absolute_tol: QtyAny::dimensionless(1e-10),
                    max_work_units: Some(10_000),
                },
            },
            uncertainty: Vec::new(),
            initial: Some(DraftInitialState {
                position: [0.5 + f64::from(index), 0.5, 0.5].map(|v| QtyAny::new(v, LENGTH)),
                orientation: [1.0, 0.0, 0.0, 0.0],
                linear_velocity: [QtyAny::new(0.0, Dims([1, 0, -1, 0, 0, 0])); 3],
                angular_velocity: [QtyAny::new(0.0, Dims([0, 0, -1, 0, 0, 0])); 3],
                temperature: Some(QtyAny::new(300.0, TEMPERATURE)),
            }),
        });
    }
    let mut interfaces = Vec::new();
    if contact {
        let surface = SurfaceSpec { material: state, texture_frame: "analytic".into() };
        let resistance_dims = Dims([0, -1, 3, 1, 0, 0]);
        let interface = InterfaceSystemCard::assemble(
            surface.clone(),
            surface,
            SystemContext {
                medium: "declared contact".into(),
                third_body: None,
                environment: "analytic fixture".into(),
                history: "constant".into(),
            },
            claims(&[("area-specific-thermal-contact-resistance", 0.5, resistance_dims)]),
            Vec::new(),
        )
        .unwrap();
        let law_card = cards.insert_interface("thermal-contact-resistance", interface).unwrap();
        let a = catalog
            .declare(EntityDeclaration::surface(parts[0].entity, "contact"))
            .unwrap();
        let b = catalog
            .declare(EntityDeclaration::surface(parts[1].entity, "contact"))
            .unwrap();
        let entity = catalog
            .declare(EntityDeclaration::interface(root, "contact", InterfacePair::ordered(a, b)))
            .unwrap();
        let area = Dims([2, 0, 0, 0, 0, 0]);
        interfaces.push(DraftInterfaceDecl {
            name: "contact".into(), entity, feature_a: a, feature_b: b,
            kind: DraftInterfaceKind::ThermalContact {
                law_card,
                third_body: None,
                state: vec![(ParameterKey::new("area", area), QtyAny::new(1.0, area))],
            },
        });
    }
    let mut environment = DraftEnvironment::earth_lab_air();
    environment.base.ambient_temperature = QtyAny::new(300.0, TEMPERATURE);
    (
        DraftAssemblyInput {
            name: "heated-box".into(), root, catalog,
            reference_state: Some(ReferenceState::Assembled), environment,
            time_plan: TimePlan {
                horizon: QtyAny::new(2.0, TIME),
                step_policy: StepPolicy::Fixed { dt: QtyAny::new(0.2, TIME) },
                default_sample_rate: QtyAny::new(5.0, Dims([0, 0, -1, 0, 0, 0])),
                scheme: TimeScheme::BackwardEuler,
            },
            parts, interfaces,
            sources: Vec::new(), joints: Vec::new(), gear_meshes: Vec::new(),
            controllers: Vec::new(), probes: Vec::new(),
        },
        cards,
    )
}

fn source(input: &mut DraftAssemblyInput, face: &str, history: TimeHistory) {
    input.sources.push(SourceDecl {
        name: format!("heater_{}", input.sources.len()),
        target: SourceTarget::Port { entity: input.parts[0].entity, port: face.into() },
        history,
    });
}

fn constant(power_w: f64) -> TimeHistory {
    TimeHistory::Constant(QtyAny::new(power_w, POWER))
}

fn lower(input: DraftAssemblyInput, cards: &CardStore) -> Result<LoweredSystem, LoweringError> {
    let scenario = Scenario::new(&input.name, 113, input.environment.base.clone());
    let draft = DraftAssembly::admit(input, &scenario).unwrap();
    let mut registry = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut registry);
    registry.lower(&draft, cards)
}

fn advance(run: &mut LoweredSystem, end: f64) -> Vec<f64> {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey { seed: 113, kernel_id: 1, tile: 0, iteration: 0 };
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        let mut times = Vec::new();
        while run.system.time_s() < end {
            assert!(times.len() < 100, "unexpected repeated step shortening");
            run.system.step_toward(end, 0.2, &cx).unwrap();
            times.push(run.system.time_s());
        }
        times
    })
}

fn mean(run: &LoweredSystem, part: usize) -> f64 {
    let entity = run.receipt.components[part].entity;
    match run.observers[&entity](&run.system).unwrap() {
        Observed::Cell(kelvin) => kelvin,
        other => panic!("expected capacitance-weighted temperature, got {other:?}"),
    }
}

#[test]
fn an_isolated_fe_body_stays_insulated_until_a_named_face_is_heated() {
    let (mut input, cards) = fixture(false);
    let mut insulated = lower(input.clone(), &cards).unwrap();
    advance(&mut insulated, 1.0);
    assert!((mean(&insulated, 0) - 300.0).abs() < 1e-10);
    source(&mut input, "x_min", constant(10.0));
    let mut run = lower(input, &cards).unwrap();
    advance(&mut run, 1.0);
    assert!((mean(&run, 0) - (300.0 + 10.0 / CAPACITANCE)).abs() < 1e-9);
    let field = run.system.state::<Vec<f64>>(run.node_map["fe_conduction.sample"]).unwrap();
    let (_, positions) = fs_conduction::fixtures::box_grid([2; 3], [1.0; 3]);
    let face_mean = |x: f64| {
        let values: Vec<_> = positions.iter().zip(field).filter(|(p, _)| p[0] == x).map(|(_, t)| *t).collect();
        values.iter().sum::<f64>() / values.len() as f64
    };
    assert!(face_mean(0.0) > face_mean(1.0) + 0.01, "heating must produce a spatial gradient");
    assert!(run.system.ledger().energy_residual_j().abs() < 1e-7);
    assert_eq!(run.receipt.sources.len(), 1);
}

#[test]
fn face_sources_sum_and_step_events_deliver_only_the_integrated_power() {
    let (mut input, cards) = fixture(false);
    for (face, power) in [("x_min", 4.0), ("x_min", 6.0), ("y_max", 3.0)] {
        source(&mut input, face, constant(power));
    }
    let mut run = lower(input, &cards).unwrap();
    advance(&mut run, 1.0);
    assert!((mean(&run, 0) - (300.0 + 13.0 / CAPACITANCE)).abs() < 1e-9);
    assert_eq!(run.receipt.sources.len(), 3);
    assert!(run.system.ledger().energy_residual_j().abs() < 1e-7);

    let (mut input, cards) = fixture(false);
    source(&mut input, "z_max", TimeHistory::Step {
        t_switch: QtyAny::new(0.35, TIME),
        before: QtyAny::new(10.0, POWER),
        after: QtyAny::new(0.0, POWER),
    });
    let mut pulse = lower(input, &cards).unwrap();
    let times = advance(&mut pulse, 1.0);
    assert!(times.contains(&0.35), "the heater event must split a nominal step");
    assert!((mean(&pulse, 0) - (300.0 + 3.5 / CAPACITANCE)).abs() < 1e-9);
    assert!(pulse.system.ledger().energy_residual_j().abs() < 1e-7);
}

#[test]
fn an_external_heater_composes_with_a_nonmatching_trace_contact() {
    let (mut input, cards) = fixture(true);
    source(&mut input, "x_min", constant(10.0));
    let mut run = lower(input, &cards).unwrap();
    advance(&mut run, 2.0);
    let (hot, cold) = (mean(&run, 0), mean(&run, 1));
    assert!(hot > cold && cold > 300.0 + 1e-6, "hot={hot}, cold={cold}");
    assert!((CAPACITANCE * (hot + cold - 600.0) - 20.0).abs() < 1e-6);
    assert!(run.system.ledger().energy_residual_j().abs() < 1e-7);
}

#[test]
fn face_sources_refuse_wrong_units_unknown_faces_and_occupied_traces() {
    for (contact, face, history, message) in [
        (false, "x_min", TimeHistory::Constant(QtyAny::new(300.0, TEMPERATURE)), "dimensions"),
        (false, "missing_face", constant(10.0), "missing_face"),
        (true, "x_max", constant(10.0), "scalar source"),
    ] {
        let (mut input, cards) = fixture(contact);
        source(&mut input, face, history);
        let error = lower(input, &cards).err().expect("invalid face source admitted").to_string();
        assert!(error.contains(message), "{error}");
        assert!(error.contains("heater_0"), "refusal must name the source: {error}");
    }
}
