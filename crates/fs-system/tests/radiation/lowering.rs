//! G1/G2: the declared assembly reaches the same law as the kernel component.
//! All material values here are authored analytic fixtures, not measurements.

use fs_blake3::hash_bytes;
use fs_evidence::ValidityDomain;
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
use fs_system::lowering::THERMAL_RADIATION_FAMILY;
use fs_system::{CardStore, LoweringRegistry, ParameterSource};

use super::{StationaryConfig, TemperatureState, coefficient, with_cx};

const LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);
const TIME: Dims = Dims([0, 0, 1, 0, 0, 0]);
const TEMPERATURE: Dims = Dims([0, 0, 0, 1, 0, 0]);
const AREA: Dims = Dims([2, 0, 0, 0, 0, 0]);

fn claims(values: &[(&str, f64, Dims)]) -> ClaimSet {
    let mut claims = ClaimSet::new();
    for &(name, value, dims) in values {
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(name, dims),
                value: PropertyValue::Scalar { value, dims },
                validity: ValidityDomain::unconstrained(),
                uncertainty: UncertaintyModel::Unstated,
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: Vec::new(),
                provenance: Provenance {
                    source: "authored diffuse-gray assembly fixture, not measured".into(),
                    license: "CC0-1.0".into(),
                    artifact: Some(hash_bytes(b"diffuse-gray assembly fixture v1")),
                },
            })
            .unwrap();
    }
    claims
}

fn fixture(bath: bool, emissivities: ClaimSet) -> (DraftAssemblyInput, CardStore) {
    let state = MaterialStateId {
        chemistry: "synthetic-radiating-body".into(),
        phase: "solid".into(),
        process: "analytic-fixture".into(),
        revision: 0,
    };
    let material = MaterialCard::assemble(
        state.clone(),
        claims(&[
            ("density", 1.0, Dims([-3, 1, 0, 0, 0, 0])),
            ("specific_heat_capacity", 1000.0, Dims([2, 0, -2, -1, 0, 0])),
        ]),
        Vec::new(),
    )
    .unwrap();
    let surface = SurfaceSpec {
        material: state,
        texture_frame: "diffuse-gray".into(),
    };
    let interface = InterfaceSystemCard::assemble(
        surface.clone(),
        surface,
        SystemContext {
            medium: "vacuum".into(),
            third_body: None,
            environment: "equal-area full-view surfaces".into(),
            history: "constant emissivities".into(),
        },
        emissivities,
        Vec::new(),
    )
    .unwrap();
    let mut cards = CardStore::new();
    let card = cards.insert_material(material);
    let law_card = cards
        .insert_interface(THERMAL_RADIATION_FAMILY, interface)
        .unwrap();
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("radiator"))
        .unwrap();
    let mut parts = Vec::new();
    let mut features = Vec::new();
    for (name, length, temperature) in [("hot", 1.0, 600.0), ("cold", 2.0, 300.0)] {
        let entity = catalog
            .declare(EntityDeclaration::part(root, name))
            .unwrap();
        features.push(
            catalog
                .declare(EntityDeclaration::surface(entity, "face"))
                .unwrap(),
        );
        let ground = bath && name == "cold";
        parts.push(DraftPartDecl {
            name: name.into(),
            entity,
            kind: if ground {
                DraftPartKind::DrivenBody
            } else {
                DraftPartKind::Solid
            },
            geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                lx: QtyAny::new(length, LENGTH),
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
            physics: [if ground {
                PhysicsDomain::Mechanics
            } else {
                PhysicsDomain::Thermal
            }]
            .into(),
            fidelity: FidelityPolicy {
                rungs: vec![FidelityRung::Lumped],
                error_budget: FidelityErrorBudget {
                    relative_tol: 1.0e-8,
                    absolute_tol: QtyAny::dimensionless(1.0e-10),
                    max_work_units: Some(10_000),
                },
            },
            uncertainty: Vec::new(),
            initial: (!ground).then_some(DraftInitialState {
                position: [QtyAny::new(0.0, LENGTH); 3],
                orientation: [1.0, 0.0, 0.0, 0.0],
                linear_velocity: [QtyAny::new(0.0, Dims([1, 0, -1, 0, 0, 0])); 3],
                angular_velocity: [QtyAny::new(0.0, Dims([0, 0, -1, 0, 0, 0])); 3],
                temperature: Some(QtyAny::new(temperature, TEMPERATURE)),
            }),
        });
    }
    let pair = InterfacePair::ordered(features[0], features[1]);
    let entity = catalog
        .declare(EntityDeclaration::interface(root, "exchange", pair))
        .unwrap();
    let mut environment = DraftEnvironment::earth_lab_air();
    environment.base.ambient_temperature = QtyAny::new(300.0, TEMPERATURE);
    (
        DraftAssemblyInput {
            name: "radiator".into(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Assembled),
            environment,
            time_plan: TimePlan {
                horizon: QtyAny::new(10.0, TIME),
                step_policy: StepPolicy::Fixed {
                    dt: QtyAny::new(0.1, TIME),
                },
                default_sample_rate: QtyAny::new(10.0, Dims([0, 0, -1, 0, 0, 0])),
                scheme: TimeScheme::Explicit,
            },
            parts,
            interfaces: vec![DraftInterfaceDecl {
                name: "exchange".into(),
                entity,
                feature_a: features[0],
                feature_b: features[1],
                kind: DraftInterfaceKind::ThermalContact {
                    law_card,
                    third_body: None,
                    state: vec![(ParameterKey::new("area", AREA), QtyAny::new(0.2, AREA))],
                },
            }],
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            sources: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
        },
        cards,
    )
}

fn emissivities() -> ClaimSet {
    claims(&[
        ("emissivity_a", 0.8, Dims::NONE),
        ("emissivity_b", 0.6, Dims::NONE),
    ])
}

fn admit(input: DraftAssemblyInput) -> DraftAssembly {
    let scenario = Scenario::new("radiator", 112, input.environment.base.clone());
    DraftAssembly::admit(input, &scenario).unwrap()
}

#[test]
fn card_bound_exchange_closes_energy_and_matches_independent_midpoint_heat() {
    let (input, cards) = fixture(false, emissivities());
    let mut lowered = LoweringRegistry::with_kernel_defaults()
        .lower(&admit(input), &cards)
        .unwrap();
    lowered.receipt.verify_completeness().unwrap();
    let receipt = &lowered.receipt.interfaces[0];
    assert_eq!(receipt.property_receipts.len(), 2);
    for name in ["emissivity_a.held", "emissivity_b.held"] {
        assert!(receipt.parameter_sources.iter().any(|p| {
            p.parameter == name && matches!(p.source, ParameterSource::MatDbClaim { .. })
        }));
    }
    let nodes = [lowered.node_map["hot"], lowered.node_map["cold"]];
    let capacity = [1000.0, 2000.0];
    let mut expected = [600.0_f64, 300.0];
    let initial_energy = capacity[0] * expected[0] + capacity[1] * expected[1];
    with_cx(|cx| {
        for _ in 0..20 {
            let c = coefficient(0.2, [0.8, 0.6]);
            let (mut lo, mut hi) = (0.0, c * (expected[0].powi(4) - expected[1].powi(4)));
            for _ in 0..64 {
                let q = 0.5 * (lo + hi);
                let a = expected[0] - 0.05 * q / capacity[0];
                let b = expected[1] + 0.05 * q / capacity[1];
                if q > c * (a.powi(4) - b.powi(4)) {
                    hi = q;
                } else {
                    lo = q;
                }
            }
            let heat = 0.05 * (lo + hi);
            expected[0] -= heat / capacity[0];
            expected[1] += heat / capacity[1];
            lowered.system.step(0.1, cx).unwrap();
            for (node, value) in nodes.into_iter().zip(expected) {
                assert!((lowered.system.state::<f64>(node).unwrap() - value).abs() < 1.0e-8);
            }
        }
    });
    let energy: f64 = nodes
        .into_iter()
        .zip(capacity)
        .map(|(node, c)| c * lowered.system.state::<f64>(node).unwrap())
        .sum();
    assert!((energy - initial_energy).abs() < 1.0e-8);
    assert!(lowered.system.ledger().energy_residual_j().abs() < 1.0e-8);
    assert!(lowered.system.ledger().entropy_generated_j_per_k() > 0.0);
}

#[test]
fn declared_heated_body_has_the_fourth_power_equilibrium_against_ambient() {
    let (mut input, cards) = fixture(true, emissivities());
    input.sources.push(SourceDecl {
        name: "heater".into(),
        target: SourceTarget::Port {
            entity: input.parts[0].entity,
            port: "thermal".into(),
        },
        history: TimeHistory::Constant(QtyAny::new(75.0, Dims([2, 1, -3, 0, 0, 0]))),
    });
    let mut lowered = LoweringRegistry::with_kernel_defaults()
        .lower(&admit(input), &cards)
        .unwrap();
    let hot = lowered.node_map["hot"];
    let expected = (300.0_f64.powi(4) + 75.0 / coefficient(0.2, [0.8, 0.6]))
        .sqrt()
        .sqrt();
    with_cx(|cx| {
        let result = lowered
            .system
            .solve_stationary(&TemperatureState(hot), StationaryConfig::default(), cx)
            .unwrap();
        assert!((result.state[0] - expected).abs() < 1.0e-7);
    });
    assert_eq!(*lowered.system.state::<f64>(hot).unwrap(), 600.0);
    assert_eq!(lowered.system.time_s(), 0.0);
}

#[test]
fn missing_area_and_invalid_emissivities_refuse_by_name() {
    for (a, dims, name) in [
        (0.0, Dims::NONE, "emissivity_a"),
        (1.01, Dims::NONE, "emissivity_a"),
        (0.8, TEMPERATURE, "dimensionless"),
    ] {
        let values = claims(&[("emissivity_a", a, dims), ("emissivity_b", 0.6, Dims::NONE)]);
        let (input, cards) = fixture(false, values);
        let error = LoweringRegistry::with_kernel_defaults()
            .lower(&admit(input), &cards)
            .err()
            .unwrap();
        assert!(error.to_string().contains(name), "{error}");
    }
    let (mut input, cards) = fixture(false, emissivities());
    let DraftInterfaceKind::ThermalContact { state, .. } = &mut input.interfaces[0].kind else {
        unreachable!()
    };
    state.clear();
    let error = LoweringRegistry::with_kernel_defaults()
        .lower(&admit(input), &cards)
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("positive :area [m^2]"),
        "{error}"
    );
}
