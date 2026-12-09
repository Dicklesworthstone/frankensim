//! G1/G2/G4: card-defined sensible and latent energy through the assembly runner.
//! All numbers describe a synthetic calorimeter, not a measured material.

#![cfg(feature = "slices")]

#[path = "enthalpy_lowering/shared_contacts.rs"]
mod shared_contacts;

use std::collections::BTreeMap;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::hash_bytes;
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    ClaimSet, ConstitutiveModelCard, InitialStatePolicy, InterfaceSystemCard, InterpolationPolicy,
    LawId, LawParameter, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey, PropertyValue,
    Provenance, SurfaceSpec, SystemContext, UncertaintyModel,
};
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::draft::{
    ControllerDecl, ControllerLaw, DraftAssembly, DraftAssemblyInput, DraftEnvironment,
    DraftGeometrySource, DraftInitialState, DraftInterfaceDecl, DraftInterfaceKind, DraftPartDecl,
    DraftPartKind, FidelityErrorBudget, FidelityPolicy, FidelityRung, PhysicsDomain,
    PrimitiveShape, SourceDecl, SourceTarget, StepPolicy, TimeHistory, TimePlan, TimeScheme,
};
use fs_scenario::assembly::{MaterialRef, ParameterKey, ReferenceState};
use fs_scenario::{EntityCatalog, EntityDeclaration, FrameId, InterfacePair, Scenario};
use fs_system::elements::SourceAccount;
use fs_system::lowering::THERMAL_RADIATION_FAMILY;
use fs_system::lowering::owners::{THERMAL_BOUNDARY_FAMILY, register_owner_defaults};
use fs_system::{CardStore, LoweredSystem, LoweringError, LoweringRegistry};
use fs_thermal::component::TimelineState;
use fs_thermal::enthalpy::{CellId, StepConfig};

const LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);
const TIME: Dims = Dims([0, 0, 1, 0, 0, 0]);
const TEMPERATURE: Dims = Dims([0, 0, 0, 1, 0, 0]);
const SPECIFIC_ENERGY: Dims = Dims([2, 0, -2, 0, 0, 0]);
const POWER: Dims = Dims([2, 1, -3, 0, 0, 0]);
const CONDUCTIVITY: Dims = Dims([1, 1, -3, -1, 0, 0]);
const SPECIFIC_HEAT: Dims = Dims([2, 0, -2, -1, 0, 0]);

fn provenance() -> Provenance {
    Provenance {
        source: "declared synthetic calorimeter; not measured material data".to_owned(),
        license: "CC0-1.0".to_owned(),
        artifact: Some(hash_bytes(b"equilibrium-enthalpy calorimeter fixture v1")),
    }
}

fn model() -> ConstitutiveModelCard {
    let mut parameters = BTreeMap::new();
    for (i, (h, t, fraction)) in [
        (0.0, 300.0, 0.0),
        (10_000.0, 310.0, 0.0),
        (30_000.0, 310.0, 1.0),
        (50_000.0, 320.0, 1.0),
    ]
    .into_iter()
    .enumerate()
    {
        for (name, value, dims) in [
            ("specific_enthalpy", h, SPECIFIC_ENERGY),
            ("temperature", t, TEMPERATURE),
            ("liquid_mass_fraction", fraction, Dims::NONE),
        ] {
            parameters.insert(format!("{name}_{i}"), LawParameter { value, dims });
        }
    }
    ConstitutiveModelCard {
        law: LawId("equilibrium-enthalpy".to_owned()),
        law_version: 1,
        parameters,
        state_schema_version: 1,
        initial_state: InitialStatePolicy::ZeroInternalState,
        validity: ValidityDomain::unconstrained().with("T", 300.0, 320.0),
        sources: Vec::new(),
        provenance: provenance(),
    }
}

fn lower(
    model: ConstitutiveModelCard,
    initial_k: f64,
    power_w: f64,
    scheme: TimeScheme,
) -> Result<LoweredSystem, LoweringError> {
    lower_case(model, initial_k, power_w, scheme, Case::Isolated)
}

enum Case {
    Isolated,
    Bath {
        reservoir_area_m2: f64,
        reservoir_conductance_w_k: f64,
    },
    ExternalCooling,
    Contact,
    RadiationWithLoss,
}

fn scalar_claims(values: &[(&str, f64, Dims)]) -> ClaimSet {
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
                provenance: provenance(),
            })
            .unwrap();
    }
    claims
}

fn lower_case(
    model: ConstitutiveModelCard,
    initial_k: f64,
    power_w: f64,
    scheme: TimeScheme,
    case: Case,
) -> Result<LoweredSystem, LoweringError> {
    lower_calorimeter(model, initial_k, power_w, scheme, case, |_| {})
}

fn lower_calorimeter(
    model: ConstitutiveModelCard,
    initial_k: f64,
    power_w: f64,
    scheme: TimeScheme,
    case: Case,
    edit: impl FnOnce(&mut DraftAssemblyInput),
) -> Result<LoweredSystem, LoweringError> {
    let claims = scalar_claims(&[
        ("density", 1.0, Dims([-3, 1, 0, 0, 0, 0])),
        ("thermal_conductivity", 2.0, CONDUCTIVITY),
    ]);
    lower_calorimeter_claims(model, initial_k, power_w, scheme, case, claims, edit)
}

fn lower_calorimeter_claims(
    model: ConstitutiveModelCard,
    initial_k: f64,
    power_w: f64,
    scheme: TimeScheme,
    case: Case,
    claims: ClaimSet,
    edit: impl FnOnce(&mut DraftAssemblyInput),
) -> Result<LoweredSystem, LoweringError> {
    let (horizon, dt, ambient) = match case {
        Case::Isolated => (45.0, 1.0, 300.0),
        Case::Bath { .. } => (400.0, 100.0, 320.0),
        Case::ExternalCooling => (45.0, 1.0, 300.0),
        Case::Contact => (2000.0, 1000.0, 300.0),
        Case::RadiationWithLoss => (1.0, 0.1, 300.0),
    };
    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "synthetic-calorimeter".to_owned(),
            phase: "declared-equilibrium-solid-liquid".to_owned(),
            process: "analytic-fixture".to_owned(),
            revision: 0,
        },
        claims,
        vec![model],
    )
    .unwrap();
    let mut cards = CardStore::new();
    let card = cards.insert_material(card);
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("calorimeter"))
        .unwrap();
    let part = catalog
        .declare(EntityDeclaration::part(root, "sample"))
        .unwrap();
    let mut environment = DraftEnvironment::earth_lab_air();
    environment.base.ambient_temperature = QtyAny::new(ambient, TEMPERATURE);
    if matches!(case, Case::RadiationWithLoss) {
        environment.base.gravity = [QtyAny::new(0.0, Dims([1, 0, -2, 0, 0, 0])); 3];
    }
    let scenario = Scenario::new("calorimeter", 114, environment.base.clone());
    let mut input = DraftAssemblyInput {
        name: "calorimeter".to_owned(),
        root,
        catalog,
        reference_state: Some(ReferenceState::Unloaded),
        environment,
        time_plan: TimePlan {
            horizon: QtyAny::new(horizon, TIME),
            step_policy: StepPolicy::Fixed {
                dt: QtyAny::new(dt, TIME),
            },
            default_sample_rate: QtyAny::new(1.0, Dims([0, 0, -1, 0, 0, 0])),
            scheme,
        },
        parts: vec![DraftPartDecl {
            name: "sample".to_owned(),
            entity: part,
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
                rungs: vec![FidelityRung::Lumped],
                error_budget: FidelityErrorBudget {
                    relative_tol: 1e-8,
                    absolute_tol: QtyAny::dimensionless(1e-7),
                    max_work_units: Some(10_000),
                },
            },
            uncertainty: Vec::new(),
            initial: Some(DraftInitialState {
                position: [QtyAny::new(0.0, LENGTH); 3],
                orientation: [1.0, 0.0, 0.0, 0.0],
                linear_velocity: [QtyAny::new(0.0, Dims([1, 0, -1, 0, 0, 0])); 3],
                angular_velocity: [QtyAny::new(0.0, Dims([0, 0, -1, 0, 0, 0])); 3],
                temperature: Some(QtyAny::new(initial_k, TEMPERATURE)),
                fission_power: None,
            }),
            nuclear_data: None,
            gravcomp: None,
        }],
        sources: vec![SourceDecl {
            name: "power".to_owned(),
            target: SourceTarget::Port {
                entity: part,
                port: "heat_source".to_owned(),
            },
            history: TimeHistory::Constant(QtyAny::new(power_w, POWER)),
        }],
        joints: Vec::new(),
        gear_meshes: Vec::new(),
        interfaces: Vec::new(),
        controllers: Vec::new(),
        probes: Vec::new(),
    };
    if !matches!(case, Case::Isolated) {
        let bath = matches!(case, Case::Bath { .. } | Case::ExternalCooling);
        let external = matches!(case, Case::ExternalCooling);
        let radiation = matches!(case, Case::RadiationWithLoss);
        let name = if bath {
            "bath"
        } else if radiation {
            "radiation"
        } else {
            "contact"
        };
        let other = input
            .catalog
            .declare(EntityDeclaration::part(root, "neighbour"))
            .unwrap();
        let sample_face = input
            .catalog
            .declare(EntityDeclaration::surface(part, "face"))
            .unwrap();
        let other_face = input
            .catalog
            .declare(EntityDeclaration::surface(other, "face"))
            .unwrap();
        let pair = InterfacePair::ordered(sample_face, other_face);
        let entity = input
            .catalog
            .declare(EntityDeclaration::interface(root, name, pair))
            .unwrap();
        let mut neighbour = input.parts[0].clone();
        neighbour.name = "neighbour".to_owned();
        neighbour.entity = other;
        if bath {
            neighbour.kind = DraftPartKind::DrivenBody;
            neighbour.physics = [PhysicsDomain::Mechanics].into();
            neighbour.initial = None;
        } else {
            let initial = neighbour.initial.as_mut().unwrap();
            initial.position[0] = QtyAny::new(1.0, LENGTH);
            initial.temperature = Some(QtyAny::new(315.0, TEMPERATURE));
        }
        input.parts.push(neighbour);
        let surface = |name: &str| SurfaceSpec {
            material: MaterialStateId {
                chemistry: name.to_owned(),
                phase: "fixture".to_owned(),
                process: "fixture".to_owned(),
                revision: 0,
            },
            texture_frame: name.to_owned(),
        };
        let interface_claims = if external {
            scalar_claims(&[("thermal_conductance", 100.0, Dims([2, 1, -3, -1, 0, 0]))])
        } else if let Case::Bath {
            reservoir_area_m2,
            reservoir_conductance_w_k,
        } = case
        {
            scalar_claims(&[
                (
                    "convection_coefficient",
                    10.0 / 6.0,
                    Dims([0, 1, -3, -1, 0, 0]),
                ),
                (
                    "reservoir_area",
                    reservoir_area_m2,
                    Dims([2, 0, 0, 0, 0, 0]),
                ),
                (
                    "reservoir_conductance",
                    reservoir_conductance_w_k,
                    Dims([2, 1, -3, -1, 0, 0]),
                ),
            ])
        } else if radiation {
            scalar_claims(&[
                ("emissivity_a", 0.8, Dims::NONE),
                ("emissivity_b", 0.6, Dims::NONE),
            ])
        } else {
            scalar_claims(&[(
                "area-specific-thermal-contact-resistance",
                0.5,
                Dims([0, -1, 3, 1, 0, 0]),
            )])
        };
        let boundary = InterfaceSystemCard::assemble(
            surface("sample"),
            surface("neighbour"),
            SystemContext {
                medium: format!("synthetic-{name}"),
                third_body: None,
                environment: "declared fixture".to_owned(),
                history: "constant".to_owned(),
            },
            interface_claims,
            Vec::new(),
        )
        .unwrap();
        let law_card = cards
            .insert_interface(
                if external {
                    "thermal-conductance"
                } else if bath {
                    THERMAL_BOUNDARY_FAMILY
                } else if radiation {
                    THERMAL_RADIATION_FAMILY
                } else {
                    "thermal-contact-resistance"
                },
                boundary,
            )
            .unwrap();
        input.interfaces.push(DraftInterfaceDecl {
            name: name.to_owned(),
            entity,
            feature_a: sample_face,
            feature_b: other_face,
            kind: DraftInterfaceKind::ThermalContact {
                law_card,
                third_body: None,
                state: if bath {
                    Vec::new()
                } else {
                    let area = Dims([2, 0, 0, 0, 0, 0]);
                    vec![(ParameterKey::new("area", area), QtyAny::new(1.0, area))]
                },
            },
        });
        if radiation {
            shared_contacts::add_bushing_heat_route(&mut input, &mut cards, sample_face);
        }
    }
    edit(&mut input);
    let draft = DraftAssembly::admit(input, &scenario).unwrap();
    let mut registry = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut registry);
    registry.lower(&draft, &cards)
}

fn with_cx(f: impl FnOnce(&Cx<'_>)) {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let key = StreamKey {
            seed: 114,
            kernel_id: 1,
            tile: 0,
            iteration: 0,
        };
        f(&Cx::new(
            &gate,
            arena,
            key,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ));
    });
}

fn temperature(h: f64) -> f64 {
    if h < 10_000.0 {
        300.0 + h / 1000.0
    } else if h <= 30_000.0 {
        310.0
    } else {
        310.0 + (h - 30_000.0) / 2000.0
    }
}

fn heat_capacity_model(liquid_mass_fraction: f64) -> ConstitutiveModelCard {
    ConstitutiveModelCard {
        law: LawId("heat-capacity".to_owned()),
        parameters: BTreeMap::from([
            (
                "datum_temperature".to_owned(),
                LawParameter {
                    value: 310.0,
                    dims: TEMPERATURE,
                },
            ),
            (
                "liquid_mass_fraction".to_owned(),
                LawParameter {
                    value: liquid_mass_fraction,
                    dims: Dims::NONE,
                },
            ),
        ]),
        ..model()
    }
}

fn heat_capacity_claims() -> ClaimSet {
    let mut claims = scalar_claims(&[
        ("density", 1.0, Dims([-3, 1, 0, 0, 0, 0])),
        ("thermal_conductivity", 2.0, CONDUCTIVITY),
    ]);
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("specific_heat_capacity", SPECIFIC_HEAT),
            value: PropertyValue::Curve {
                abscissa: "T".to_owned(),
                abscissa_dims: TEMPERATURE,
                knots: vec![(300.0, 1000.0), (310.0, 2000.0), (320.0, 2000.0)],
                dims: SPECIFIC_HEAT,
            },
            validity: ValidityDomain::unconstrained().with("T", 300.0, 320.0),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::LinearInside,
            observations: Vec::new(),
            provenance: provenance(),
        })
        .unwrap();
    claims
}

#[test]
fn source_heat_capacity_integrates_and_inverts_original_curve_in_both_pure_phases() {
    // Integrating Cp = 1000 + 100*(T-300) gives h = 1000*x + 50*x² - 15000
    // below 310 K; above it, h = 2000*(T-310). The h/T endpoint chord would
    // give -7500 J/kg at 305 K, so it cannot satisfy this independent oracle.
    let inverse = |h: f64| {
        if h < 0.0 {
            300.0 + ((1_000_000.0 + 200.0 * (h + 15_000.0)).sqrt() - 1000.0) / 100.0
        } else {
            310.0 + h / 2000.0
        }
    };
    for phase in [0.0, 1.0] {
        for scheme in [
            TimeScheme::Explicit,
            TimeScheme::BackwardEuler,
            TimeScheme::Sdirk2,
        ] {
            let mut run = lower_calorimeter_claims(
                heat_capacity_model(phase),
                305.0,
                1000.0,
                scheme,
                Case::Isolated,
                heat_capacity_claims(),
                |input| {
                    input.sources[0].history = TimeHistory::PiecewiseLinear {
                        knots: vec![
                            (QtyAny::new(0.0, TIME), QtyAny::new(1000.0, POWER)),
                            (QtyAny::new(10.0, TIME), QtyAny::new(1000.0, POWER)),
                        ],
                    };
                },
            )
            .unwrap();
            run.receipt.verify_completeness().unwrap();
            let receipts: Vec<_> = run
                .receipt
                .components
                .iter()
                .flat_map(|part| &part.property_receipts)
                .filter(|receipt| receipt.property == "specific_heat_capacity")
                .collect();
            assert!(receipts.len() >= 3);
            assert!(
                receipts
                    .iter()
                    .all(|receipt| receipt.selected == receipts[0].selected)
            );
            for temperature in [300.0, 310.0, 320.0] {
                assert!(receipts.iter().any(|receipt| {
                    receipt
                        .query_point
                        .iter()
                        .any(|(axis, value)| axis == "T" && *value == temperature)
                }));
            }
            let node = run.node_map["thermal-timeline"];
            let heater = run.node_map["source.power"];
            with_cx(|cx| {
                for step in 0..=10 {
                    if step != 0 {
                        run.system.step(1.0, cx).unwrap();
                    }
                    let work = 1000.0 * f64::from(step);
                    let expected_h = -8750.0 + work;
                    let sim = run
                        .system
                        .state::<TimelineState<'static>>(node)
                        .unwrap()
                        .simulation();
                    assert!(
                        (sim.cells()[&CellId(0)].specific_h_j_kg - expected_h).abs() < 1e-7,
                        "phase={phase}, {scheme:?}, step={step}",
                    );
                    assert!(
                        (sim.temperature_k(CellId(0)).unwrap() - inverse(expected_h)).abs() < 1e-9
                    );
                    assert!((sim.energy_j() - expected_h).abs() < 1e-7);
                    let source = run.system.state::<SourceAccount>(heater).unwrap();
                    assert_eq!(source.time_s(), f64::from(step));
                    assert!((source.energy_in_j + work).abs() < 1e-7);
                    assert!(run.system.ledger().boundary_energy_in_j().abs() < 1e-7);
                    assert!(run.system.ledger().sink_heat_j().abs() < 1e-7);
                    assert!(run.system.ledger().stored_change_j().abs() < 1e-7);
                    assert!(run.system.ledger().energy_residual_j().abs() < 1e-7);
                }
            });
            let sim = run
                .system
                .state::<TimelineState<'static>>(node)
                .unwrap()
                .simulation();
            assert!((sim.temperature_k(CellId(0)).unwrap() - 310.625).abs() < 1e-9);
        }
    }
}

#[test]
fn source_heat_capacity_requires_a_supported_datum_and_an_explicit_pure_phase() {
    for invalid in 0..4 {
        let mut law = heat_capacity_model(0.0);
        match invalid {
            0 => law.parameters.get_mut("datum_temperature").unwrap().value = 299.0,
            1 => {
                law.parameters.remove("liquid_mass_fraction");
            }
            2 => {
                law.parameters
                    .get_mut("liquid_mass_fraction")
                    .unwrap()
                    .value = 0.5
            }
            _ => law.parameters.get_mut("liquid_mass_fraction").unwrap().dims = TEMPERATURE,
        }
        match lower_calorimeter_claims(
            law,
            305.0,
            1000.0,
            TimeScheme::Explicit,
            Case::Isolated,
            heat_capacity_claims(),
            |_| {},
        ) {
            Err(LoweringError::Invalid { item, detail }) => {
                assert_eq!(item, "part:sample");
                assert!(!detail.is_empty());
            }
            Err(error) => panic!("unexpected heat-capacity refusal: {error:?}"),
            Ok(_) => panic!("unsupported heat-capacity model {invalid} was accepted"),
        }
    }
}

#[test]
fn source_heat_capacity_domain_exit_rolls_back_material_source_and_clock_then_retries() {
    for scheme in [
        TimeScheme::Explicit,
        TimeScheme::BackwardEuler,
        TimeScheme::Sdirk2,
    ] {
        let mut run = lower_calorimeter_claims(
            heat_capacity_model(0.0),
            319.0,
            1000.0,
            scheme,
            Case::Isolated,
            heat_capacity_claims(),
            |input| {
                input.time_plan.step_policy = StepPolicy::Fixed {
                    dt: QtyAny::new(2.0, TIME),
                };
                input.sources[0].history = TimeHistory::PiecewiseLinear {
                    knots: vec![
                        (QtyAny::new(0.0, TIME), QtyAny::new(1000.0, POWER)),
                        (QtyAny::new(10.0, TIME), QtyAny::new(1000.0, POWER)),
                    ],
                };
            },
        )
        .unwrap();
        let node = run.node_map["thermal-timeline"];
        let heater = run.node_map["source.power"];
        with_cx(|cx| {
            run.system.step(1.0, cx).unwrap();
            let material = run
                .system
                .state::<TimelineState<'static>>(node)
                .unwrap()
                .clone();
            let source = *run.system.state::<SourceAccount>(heater).unwrap();
            let ledger = run.system.ledger().clone();
            // The attempted 320.5 K exceeds the pinned Cp chart's support:
            // Explicit refuses outright (and retries at 0.5 s -> 319.75 K);
            // implicit timelines may shorten `dt` to stay inside [300, 320] K,
            // and must refuse with full rollback once at the 320 K bound.
            match scheme {
                TimeScheme::Explicit => {
                    assert!(run.system.step(2.0, cx).is_err());
                    assert_eq!(
                        run.system.state::<TimelineState<'static>>(node),
                        Some(&material)
                    );
                    assert_eq!(run.system.state::<SourceAccount>(heater), Some(&source));
                    assert_eq!(run.system.time_s(), 1.0);
                    assert_eq!(run.system.ledger(), &ledger);

                    run.system.step(0.5, cx).unwrap();
                    let sim = run
                        .system
                        .state::<TimelineState<'static>>(node)
                        .unwrap()
                        .simulation();
                    assert!((sim.energy_j() - 19_500.0).abs() < 1e-7);
                    assert!((sim.temperature_k(CellId(0)).unwrap() - 319.75).abs() < 1e-9);
                    let source = run.system.state::<SourceAccount>(heater).unwrap();
                    assert_eq!(source.time_s(), 1.5);
                    assert!((source.energy_in_j + 1500.0).abs() < 1e-7);
                    assert_eq!(run.system.time_s(), 1.5);
                    assert!(run.system.ledger().boundary_energy_in_j().abs() < 1e-7);
                    assert!(run.system.ledger().stored_change_j().abs() < 1e-7);
                    assert!(run.system.ledger().energy_residual_j().abs() < 1e-7);
                }
                TimeScheme::BackwardEuler | TimeScheme::Sdirk2 => {
                    let shortened = run.system.step(2.0, cx).unwrap();
                    assert!((shortened.dt_s - 1.0).abs() < 1e-12, "{shortened:?}");
                    let at_bound = run
                        .system
                        .state::<TimelineState<'static>>(node)
                        .unwrap()
                        .clone();
                    assert!(
                        (at_bound.simulation().temperature_k(CellId(0)).unwrap() - 320.0).abs()
                            < 1e-9
                    );
                    let source_at_bound = *run.system.state::<SourceAccount>(heater).unwrap();
                    assert!((source_at_bound.energy_in_j + 2000.0).abs() < 1e-7);
                    let ledger_at_bound = run.system.ledger().clone();
                    assert!(run.system.step(1.0, cx).is_err());
                    assert_eq!(
                        run.system.state::<TimelineState<'static>>(node),
                        Some(&at_bound)
                    );
                    assert_eq!(
                        run.system.state::<SourceAccount>(heater),
                        Some(&source_at_bound)
                    );
                    assert_eq!(run.system.time_s(), 2.0);
                    assert_eq!(run.system.ledger(), &ledger_at_bound);
                    assert!(run.system.ledger().energy_residual_j().abs() < 1e-7);
                }
            }
        });
    }
}

#[test]
fn a_caloric_cell_integrates_a_heating_program_and_resolves_every_table_knot() {
    // The pulse holds 1 kW, ramps to 2 kW, ramps to zero, and stays off.
    // These are independent integrals of those three elementary segments.
    let delivered = |t: f64| {
        if t <= 10.25 {
            1000.0 * t
        } else if t <= 20.25 {
            let u = t - 10.25;
            10_250.0 + 1000.0 * u + 50.0 * u * u
        } else if t <= 30.25 {
            let u = t - 20.25;
            25_250.0 + 2000.0 * u - 100.0 * u * u
        } else {
            35_250.0
        }
    };
    for scheme in [
        TimeScheme::Explicit,
        TimeScheme::BackwardEuler,
        TimeScheme::Sdirk2,
    ] {
        let mut run = lower_calorimeter(model(), 305.0, 100.0, scheme, Case::Isolated, |input| {
            let mut pulse = input.sources[0].clone();
            pulse.name = "pulse".to_owned();
            pulse.history = TimeHistory::PiecewiseLinear {
                knots: [
                    (0.0, 1000.0),
                    (10.25, 1000.0),
                    (20.25, 2000.0),
                    (30.25, 0.0),
                ]
                .into_iter()
                .map(|(t, p)| (QtyAny::new(t, TIME), QtyAny::new(p, POWER)))
                .collect(),
            };
            input.sources.push(pulse);
        })
        .unwrap();
        run.receipt.verify_completeness().unwrap();
        let node = run.node_map["thermal-timeline"];
        let heater = run.node_map["source.pulse"];
        let mut knots_seen = [false; 3];
        let mut plateau_steps = 0;
        with_cx(|cx| {
            for _ in 0..128 {
                let before = run.system.time_s();
                if before >= 35.0 {
                    break;
                }
                let report = run.system.step(0.7_f64.min(35.0 - before), cx).unwrap();
                for (seen, knot) in knots_seen.iter_mut().zip([10.25, 20.25, 30.25]) {
                    assert!(
                        !(before < knot && report.time_s > knot),
                        "a source knot was crossed: {before} -> {} past {knot}",
                        report.time_s,
                    );
                    *seen |= report.time_s == knot;
                }
                let work = delivered(report.time_s);
                let expected_h = 5000.0 + 100.0 * report.time_s + work;
                let state = run.system.state::<TimelineState<'static>>(node).unwrap();
                let sim = state.simulation();
                assert!(
                    (sim.cells()[&CellId(0)].specific_h_j_kg - expected_h).abs() < 1e-6,
                    "{scheme:?} at {}",
                    report.time_s,
                );
                assert!(
                    (sim.temperature_k(CellId(0)).unwrap() - temperature(expected_h)).abs() < 1e-9
                );
                let account = run.system.state::<SourceAccount>(heater).unwrap();
                assert_eq!(account.time_s().to_bits(), report.time_s.to_bits());
                assert!((account.energy_in_j + work).abs() < 1e-6);
                assert!(run.system.ledger().energy_residual_j().abs() < 1e-6);
                plateau_steps += usize::from((10_000.0..30_000.0).contains(&expected_h));
            }
        });
        assert_eq!(run.system.time_s(), 35.0);
        assert!(knots_seen.into_iter().all(|seen| seen));
        assert!(plateau_steps > 8, "the pulse traversed the latent plateau");
    }
}

#[test]
fn harmonic_caloric_heating_uses_interval_energy_and_shares_external_cooling() {
    let (amplitude, frequency, phase): (f64, f64, f64) = (200.0, 0.1, 0.37);
    let omega = std::f64::consts::TAU * frequency;
    for scheme in [
        TimeScheme::Explicit,
        TimeScheme::BackwardEuler,
        TimeScheme::Sdirk2,
    ] {
        for cooling in [false, true] {
            let offset = if cooling { 1800.0 } else { 750.0 };
            let work =
                |t: f64| offset * t + amplitude * (phase.cos() - (phase + omega * t).cos()) / omega;
            let mut run = lower_calorimeter(
                model(),
                305.0,
                0.0,
                scheme,
                if cooling {
                    Case::ExternalCooling
                } else {
                    Case::Isolated
                },
                |input| {
                    input.sources[0].history = TimeHistory::Harmonic {
                        amplitude: QtyAny::new(amplitude, POWER),
                        frequency: QtyAny::new(frequency, Dims([0, 0, -1, 0, 0, 0])),
                        phase: QtyAny::dimensionless(phase),
                        offset: QtyAny::new(offset, POWER),
                    };
                },
            )
            .unwrap();
            let node = run.node_map["thermal-timeline"];
            let heater = run.node_map["source.power"];
            let mut expected_h = 5000.0;
            with_cx(|cx| {
                for k in 1..=40 {
                    let time = f64::from(k);
                    let energy = work(time) - work(time - 1.0);
                    expected_h = if cooling {
                        controlled_cooling_stage(expected_h, energy, 1.0)
                    } else {
                        5000.0 + work(time)
                    };
                    run.system.step(1.0, cx).unwrap();
                    let state = run.system.state::<TimelineState<'static>>(node).unwrap();
                    let sim = state.simulation();
                    assert!(
                        (sim.cells()[&CellId(0)].specific_h_j_kg - expected_h).abs() < 1e-5,
                        "{scheme:?}, cooling={cooling}, time={time}",
                    );
                    assert!(
                        (sim.temperature_k(CellId(0)).unwrap() - temperature(expected_h)).abs()
                            < 1e-8
                    );
                    let account = run.system.state::<SourceAccount>(heater).unwrap();
                    assert!((account.energy_in_j + work(time)).abs() < 1e-6);
                    assert!(run.system.ledger().energy_residual_j().abs() < 1e-6);
                }
            });
            assert!(
                expected_h > 30_000.0,
                "the heated cell passed the latent plateau"
            );
        }
    }
}

#[test]
fn caloric_heating_programs_refuse_negative_power_and_wrong_units() {
    for (history, expected) in [
        (
            TimeHistory::PiecewiseLinear {
                knots: vec![
                    (QtyAny::new(0.0, TIME), QtyAny::new(1000.0, POWER)),
                    (QtyAny::new(1.0, TIME), QtyAny::new(-1.0, POWER)),
                ],
            },
            "power_w",
        ),
        (
            TimeHistory::Harmonic {
                amplitude: QtyAny::new(1000.0, POWER),
                frequency: QtyAny::new(1.0, Dims([0, 0, -1, 0, 0, 0])),
                phase: QtyAny::dimensionless(0.0),
                offset: QtyAny::new(999.0, POWER),
            },
            "power_w",
        ),
        (
            TimeHistory::PiecewiseLinear {
                knots: vec![
                    (QtyAny::new(0.0, TIME), QtyAny::new(300.0, TEMPERATURE)),
                    (QtyAny::new(1.0, TIME), QtyAny::new(310.0, TEMPERATURE)),
                ],
            },
            "dimensions",
        ),
    ] {
        let result = lower_calorimeter(
            model(),
            305.0,
            0.0,
            TimeScheme::Explicit,
            Case::Isolated,
            |input| input.sources[0].history = history,
        );
        let Err(error) = result else {
            panic!("unsupported heating program was accepted");
        };
        let message = error.to_string();
        assert!(
            message.contains("source:power") && message.contains(expected),
            "{message}"
        );
    }
}

#[test]
fn a_refused_heating_program_keeps_the_heater_and_material_clocks_together() {
    for scheme in [
        TimeScheme::Explicit,
        TimeScheme::BackwardEuler,
        TimeScheme::Sdirk2,
    ] {
        let mut run = lower_calorimeter(model(), 320.0, 0.0, scheme, Case::Isolated, |input| {
            input.sources[0].history = TimeHistory::PiecewiseLinear {
                knots: vec![
                    (QtyAny::new(0.0, TIME), QtyAny::new(1000.0, POWER)),
                    (QtyAny::new(1.0, TIME), QtyAny::new(2000.0, POWER)),
                ],
            };
        })
        .unwrap();
        let node = run.node_map["thermal-timeline"];
        let heater = run.node_map["source.power"];
        let material = run
            .system
            .state::<TimelineState<'static>>(node)
            .unwrap()
            .clone();
        let source = *run.system.state::<SourceAccount>(heater).unwrap();
        let ledger = run.system.ledger().clone();
        with_cx(|cx| assert!(run.system.step(1.0, cx).is_err()));
        assert_eq!(
            run.system.state::<TimelineState<'static>>(node),
            Some(&material)
        );
        assert_eq!(run.system.state::<SourceAccount>(heater), Some(&source));
        assert_eq!(run.system.time_s(), 0.0);
        assert_eq!(run.system.ledger(), &ledger);
    }
}

fn thermostat(entity: fs_scenario::EntityId, gain_w_k: f64, lookup: bool) -> ControllerDecl {
    let q = QtyAny::new;
    let law = if lookup {
        ControllerLaw::LookupTable {
            breakpoints: [300.0, 315.0, 320.0]
                .into_iter()
                .map(|t| (q(t, TEMPERATURE), q(gain_w_k * (315.0 - t), POWER)))
                .collect(),
        }
    } else {
        ControllerLaw::Pid {
            kp: q(gain_w_k, Dims([2, 1, -3, -1, 0, 0])),
            ki: q(0.0, Dims([2, 1, -4, -1, 0, 0])),
            kd: q(0.0, Dims([2, 1, -2, -1, 0, 0])),
            setpoint: q(315.0, TEMPERATURE),
        }
    };
    ControllerDecl {
        name: if lookup { "lookup" } else { "pid" }.to_owned(),
        sensor_ports: vec![(entity, "temperature".to_owned())],
        actuator_port: (entity, "heat".to_owned()),
        sample_rate: q(1.0, Dims([0, 0, -1, 0, 0, 0])),
        law,
    }
}

#[test]
fn controllers_read_the_named_caloric_cell_and_hold_heat_through_its_latent_plateau() {
    for scheme in [
        TimeScheme::Explicit,
        TimeScheme::BackwardEuler,
        TimeScheme::Sdirk2,
    ] {
        let mut run = lower_calorimeter(model(), 315.0, 0.0, scheme, Case::Isolated, |input| {
            let entity = input
                .catalog
                .declare(EntityDeclaration::part(input.root, "controlled"))
                .unwrap();
            let mut cell = input.parts[0].clone();
            cell.name = "controlled".to_owned();
            cell.entity = entity;
            let initial = cell.initial.as_mut().unwrap();
            initial.position[0] = QtyAny::new(2.0, LENGTH);
            initial.temperature = Some(QtyAny::new(305.0, TEMPERATURE));
            input.parts.push(cell);
            // Both laws read the second cell. The single published signal fans out,
            // and both heaters add to the same cell's heat without claiming it twice.
            input.controllers = vec![
                thermostat(entity, 250.0, false),
                thermostat(entity, 250.0, true),
            ];
        })
        .unwrap();
        run.receipt.verify_completeness().unwrap();
        let node = run.node_map["thermal-timeline"];
        let (mut expected_h, mut work, mut plateau_steps) = (5000.0, 0.0, 0);
        with_cx(|cx| {
            for _ in 0..40 {
                // A one-second sample, held across four quarter-second physical
                // steps. On the plateau, heat increases phase fraction, not T.
                let power = 500.0 * (315.0 - temperature(expected_h));
                for _ in 0..4 {
                    expected_h += 0.25 * power;
                    work += 0.25 * power;
                    run.system.step(0.25, cx).unwrap();
                    let state = run.system.state::<TimelineState<'static>>(node).unwrap();
                    let sim = state.simulation();
                    let actual_h = sim.cells()[&CellId(1)].specific_h_j_kg;
                    assert!((actual_h - expected_h).abs() < 1e-6, "{scheme:?}");
                    assert_eq!(sim.cells()[&CellId(0)].specific_h_j_kg, 40_000.0);
                    assert!(
                        (sim.temperature_k(CellId(1)).unwrap() - temperature(expected_h)).abs()
                            < 1e-9
                    );
                    assert!((sim.energy_j() - 45_000.0 - work).abs() < 1e-6);
                    assert!(run.system.ledger().energy_residual_j().abs() < 1e-6);
                    plateau_steps += usize::from((10_000.0..30_000.0).contains(&expected_h));
                }
            }
        });
        assert!(plateau_steps > 8 && expected_h > 30_000.0);
        assert!(temperature(expected_h) < 315.0);
    }
}

/// Independent piecewise solution for a 1 kg cell exchanging with 300 K through
/// G = 100 W/K at the mean endpoint temperature, with constant applied power.
fn controlled_cooling_stage(h: f64, power: f64, dt: f64) -> f64 {
    let a = 0.5 * dt * 100.0;
    let rhs = h + dt * (power + 100.0 * 300.0) - a * temperature(h);
    let solid = (rhs - a * 300.0) / (1.0 + a / 1000.0);
    if solid <= 10_000.0 {
        return solid;
    }
    let latent = rhs - a * 310.0;
    if latent <= 30_000.0 {
        return latent;
    }
    (rhs - a * 295.0) / (1.0 + a / 2000.0)
}

#[test]
fn a_caloric_thermostat_shares_heat_with_external_cooling() {
    for scheme in [
        TimeScheme::Explicit,
        TimeScheme::BackwardEuler,
        TimeScheme::Sdirk2,
    ] {
        let mut run = lower_calorimeter(
            model(),
            305.0,
            0.0,
            scheme,
            Case::ExternalCooling,
            |input| {
                input
                    .controllers
                    .push(thermostat(input.parts[0].entity, 500.0, false))
            },
        )
        .unwrap();
        let node = run.node_map["thermal-timeline"];
        let mut expected_h = 5000.0;
        with_cx(|cx| {
            for _ in 0..40 {
                let power = 500.0 * (315.0 - temperature(expected_h));
                for _ in 0..4 {
                    expected_h = controlled_cooling_stage(expected_h, power, 0.25);
                    run.system.step(0.25, cx).unwrap();
                    let state = run.system.state::<TimelineState<'static>>(node).unwrap();
                    let sim = state.simulation();
                    let actual_h = sim.cells()[&CellId(0)].specific_h_j_kg;
                    assert!((actual_h - expected_h).abs() < 1e-5, "{scheme:?}");
                    assert!(
                        (sim.temperature_k(CellId(0)).unwrap() - temperature(expected_h)).abs()
                            < 1e-8
                    );
                    assert!(run.system.ledger().energy_residual_j().abs() < 1e-6);
                }
            }
        });
        assert!(
            expected_h > 30_000.0,
            "the controlled cell passed the latent plateau"
        );
        // Steady heat balance: 500*(315-T) = 100*(T-300) => T = 312.5 K.
        assert!((temperature(expected_h) - 312.5).abs() < 0.01);
    }
}

#[test]
fn card_enthalpy_heats_and_cools_across_a_latent_plateau_in_every_scheme() {
    for scheme in [
        TimeScheme::Explicit,
        TimeScheme::BackwardEuler,
        TimeScheme::Sdirk2,
    ] {
        for (initial_k, initial_h, power, steps) in
            [(305.0, 5000.0, 1000.0, 40), (315.0, 40_000.0, -1000.0, 35)]
        {
            let mut run = lower(model(), initial_k, power, scheme).unwrap();
            let node = run.node_map["thermal-timeline"];
            with_cx(|cx| {
                for k in 1..=steps {
                    run.system.step(1.0, cx).unwrap();
                    let expected_h = initial_h + power * f64::from(k);
                    let state = run.system.state::<TimelineState<'static>>(node).unwrap();
                    let sim = state.simulation();
                    assert!((sim.cells()[&CellId(0)].specific_h_j_kg - expected_h).abs() < 1e-7);
                    assert!(
                        (sim.temperature_k(CellId(0)).unwrap() - temperature(expected_h)).abs()
                            < 1e-9
                    );
                    assert!((sim.energy_j() - initial_h - power * f64::from(k)).abs() < 1e-7);
                    assert!(run.system.ledger().energy_residual_j().abs() < 1e-7);
                }
            });
        }
    }
}

#[test]
fn lowered_caloric_law_retains_latent_entropy() {
    let run = lower(model(), 305.0, 1000.0, TimeScheme::Explicit).unwrap();
    let state = run
        .system
        .state::<TimelineState<'static>>(run.node_map["thermal-timeline"])
        .unwrap();
    let (_, energy, entropy) = state
        .simulation()
        .advance_to_with_entropy(
            40.0,
            StepConfig {
                max_dt_s: 1.0,
                energy_tolerance_j: 1e-7,
            },
            || Ok(()),
        )
        .unwrap();
    let expected =
        1000.0 * (310.0_f64 / 305.0).ln() + 20_000.0 / 310.0 + 2000.0 * (317.5_f64 / 310.0).ln();
    assert!((entropy.thermal_storage_change_j_k - expected).abs() < 1e-10);
    assert!((energy.stored_energy_change_j - 40_000.0).abs() < 1e-7);
}

#[test]
fn an_explicit_single_phase_card_uses_its_declared_enthalpy_slopes() {
    let mut law = model();
    law.parameters.get_mut("temperature_1").unwrap().value = 305.0;
    law.parameters
        .get_mut("liquid_mass_fraction_2")
        .unwrap()
        .value = 0.0;
    law.parameters
        .get_mut("liquid_mass_fraction_3")
        .unwrap()
        .value = 0.0;
    let mut run = lower(law, 305.0, 1000.0, TimeScheme::Explicit).unwrap();
    with_cx(|cx| {
        run.system.step(1.0, cx).unwrap();
    });
    let state = run
        .system
        .state::<TimelineState<'static>>(run.node_map["thermal-timeline"])
        .unwrap();
    // The second interval holds 20 kJ/kg over 5 K: cp = 4000 J/(kg K).
    assert!((state.simulation().temperature_k(CellId(0)).unwrap() - 305.25).abs() < 1e-12);
}

/// Closed-form root of h = rhs + alpha * G * (320 - T(h)).
fn bath_stage(rhs: f64, alpha: f64, conductance_w_k: f64) -> f64 {
    let scale = alpha * conductance_w_k;
    let solid = (rhs + scale * 20.0) / (1.0 + scale / 1000.0);
    if solid <= 10_000.0 {
        return solid;
    }
    let latent = rhs + scale * 10.0;
    if latent <= 30_000.0 {
        return latent;
    }
    (rhs + scale * 25.0) / (1.0 + scale / 2000.0)
}

#[test]
fn implicit_bath_exchange_follows_the_original_piecewise_enthalpy_law() {
    for scheme in [TimeScheme::BackwardEuler, TimeScheme::Sdirk2] {
        // Empty, mixed, insulating-covered and fully reservoir-covered baths.
        // The zero-G reservoir must still remove its area from convection.
        for (area, reservoir_g) in [(0.0, 0.0), (1.5, 2.5), (1.5, 0.0), (6.0, 10.0)] {
            let case = Case::Bath {
                reservoir_area_m2: area,
                reservoir_conductance_w_k: reservoir_g,
            };
            let mut run = lower_case(model(), 305.0, 0.0, scheme, case).unwrap();
            run.receipt.verify_completeness().unwrap();
            let node = run.node_map["thermal-timeline"];
            let conductance = (10.0 / 6.0) * (6.0 - area) + reservoir_g;
            let mut expected_h = 5000.0;
            with_cx(|cx| {
                for _ in 0..4 {
                    expected_h = match scheme {
                        TimeScheme::BackwardEuler => bath_stage(expected_h, 100.0, conductance),
                        TimeScheme::Sdirk2 => {
                            let gamma = 1.0 - 1.0 / 2.0_f64.sqrt();
                            let first = bath_stage(expected_h, gamma * 100.0, conductance);
                            let rhs = expected_h
                                + 100.0
                                    * (1.0 - gamma)
                                    * conductance
                                    * (320.0 - temperature(first));
                            bath_stage(rhs, gamma * 100.0, conductance)
                        }
                        TimeScheme::Explicit => unreachable!(),
                    };
                    run.system.step(100.0, cx).unwrap();
                    let state = run.system.state::<TimelineState<'static>>(node).unwrap();
                    let sim = state.simulation();
                    let boundary = sim.cells()[&CellId(0)].boundary;
                    let reservoir = boundary
                        .reservoir
                        .expect("the authored reservoir is retained");
                    assert_eq!(reservoir.area_m2, area);
                    assert_eq!(reservoir.conductance_w_k, reservoir_g);
                    assert_eq!(reservoir.temperature_k, 320.0);
                    assert_eq!(boundary.htc_w_m2_k, 10.0 / 6.0);
                    assert!(
                        (sim.cells()[&CellId(0)].specific_h_j_kg - expected_h).abs() < 1e-6,
                        "scheme={scheme:?}, area={area}, G={reservoir_g}: actual={}, expected={expected_h}",
                        sim.energy_j()
                    );
                    assert!(
                        (sim.temperature_k(CellId(0)).unwrap() - temperature(expected_h)).abs()
                            < 1e-9
                    );
                    assert!(run.system.ledger().energy_residual_j().abs() < 1e-6);
                }
            });
            assert!(
                expected_h > 30_000.0,
                "the sample has traversed the latent plateau"
            );
        }
    }
}

#[test]
fn implicit_contact_combines_card_conductivity_with_latent_storage() {
    let mut run = lower_case(
        model(),
        305.0,
        0.0,
        TimeScheme::BackwardEuler,
        Case::Contact,
    )
    .unwrap();
    let node = run.node_map["thermal-timeline"];
    // Two 1 kg cubes: G = 1 / (0.5/2 + 0.5/2 + 0.5) = 1 W/K.
    // Backward Euler at dt = 1000 s first transfers 4000 J, then 2000 J:
    // x = 1000*(10 - x/1000 - x/2000), then x = 1000*(3 - x/2000).
    // The cold cell enters the latent plateau during the second step.
    with_cx(|cx| {
        for expected in [[9000.0, 36_000.0], [11_000.0, 34_000.0]] {
            run.system.step(1000.0, cx).unwrap();
            let state = run.system.state::<TimelineState<'static>>(node).unwrap();
            let sim = state.simulation();
            for (cell, h) in [CellId(0), CellId(1)].into_iter().zip(expected) {
                assert!((sim.cells()[&cell].specific_h_j_kg - h).abs() < 1e-6);
                assert!((sim.temperature_k(cell).unwrap() - temperature(h)).abs() < 1e-9);
            }
            assert!((sim.energy_j() - 45_000.0).abs() < 1e-6);
            assert!(run.system.ledger().boundary_energy_in_j().abs() < 1e-7);
            assert!(run.system.ledger().stored_change_j().abs() < 1e-7);
            assert!(run.system.ledger().energy_residual_j().abs() < 1e-7);
        }
    });
}

fn conductivity_claims(value: PropertyValue, validity: ValidityDomain) -> ClaimSet {
    let mut claims = scalar_claims(&[
        ("density", 1.0, Dims([-3, 1, 0, 0, 0, 0])),
        ("specific_heat_capacity", 1000.0, Dims([2, 0, -2, -1, 0, 0])),
    ]);
    let interpolation = match &value {
        PropertyValue::Curve { .. } => InterpolationPolicy::LinearInside,
        _ => InterpolationPolicy::ConstantWithinValidity,
    };
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("thermal_conductivity", CONDUCTIVITY),
            value,
            validity,
            uncertainty: UncertaintyModel::Unstated,
            interpolation,
            observations: Vec::new(),
            provenance: provenance(),
        })
        .unwrap();
    claims
}

fn linear_conductivity(upper_k: f64) -> PropertyValue {
    PropertyValue::Curve {
        abscissa: "T".to_owned(),
        abscissa_dims: TEMPERATURE,
        knots: vec![(300.0, 1.0), (upper_k, 1.0 + 0.2 * (upper_k - 300.0))],
        dims: CONDUCTIVITY,
    }
}

/// Independent scalar stage solve: both cells have mass 1 kg, so conservation
/// eliminates the hot cell's enthalpy. No production conductivity or integrator
/// implementation participates in this reference calculation.
fn live_contact_step(
    cold_h: f64,
    total_h: f64,
    dt: f64,
    scheme: TimeScheme,
    temperature: fn(f64) -> f64,
) -> f64 {
    let power = |h| {
        let (cold, hot) = (temperature(h), temperature(total_h - h));
        let k = |t| {
            if t <= 310.0 {
                1.0 + 0.2 * (t - 300.0)
            } else {
                3.0 + 0.1 * (t - 310.0)
            }
        };
        // The authored interface and the two half-cell distances stay fixed.
        (hot - cold) / (0.5 / k(cold) + 0.5 / k(hot) + 0.5)
    };
    let solve = |rhs, diagonal_dt| {
        let residual = |h| h - rhs - diagonal_dt * power(h);
        let (mut lo, mut hi) = (0.0, total_h);
        assert!(residual(lo) <= 0.0 && residual(hi) >= 0.0);
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            if residual(mid) > 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        0.5 * (lo + hi)
    };
    match scheme {
        TimeScheme::BackwardEuler => solve(cold_h, dt),
        TimeScheme::Sdirk2 => {
            let gamma = 1.0 - 1.0 / 2.0_f64.sqrt();
            let first = solve(cold_h, gamma * dt);
            solve(cold_h + (1.0 - gamma) * dt * power(first), gamma * dt)
        }
        _ => panic!("the reference covers the two implicit schemes"),
    }
}

#[test]
fn implicit_contact_uses_live_bulk_conductivity_across_the_latent_plateau() {
    let sensible = ConstitutiveModelCard {
        law: LawId("sensible-heat".to_owned()),
        parameters: BTreeMap::from([(
            "datum_temperature".to_owned(),
            LawParameter {
                value: 300.0,
                dims: TEMPERATURE,
            },
        )]),
        ..model()
    };
    for (caloric, total_h, chart) in [
        (model(), 45_000.0, temperature as fn(f64) -> f64),
        (
            sensible,
            20_000.0,
            (|h| 300.0 + h / 1000.0) as fn(f64) -> f64,
        ),
    ] {
        let has_latent_heat = caloric.law.0 == "equilibrium-enthalpy";
        for scheme in [TimeScheme::BackwardEuler, TimeScheme::Sdirk2] {
            let mut run = lower_calorimeter_claims(
                caloric.clone(),
                305.0,
                0.0,
                scheme,
                Case::Contact,
                conductivity_claims(
                    PropertyValue::Curve {
                        abscissa: "T".to_owned(),
                        abscissa_dims: TEMPERATURE,
                        // The slope changes here: retaining just the two
                        // endpoints would change the physical contact rate.
                        knots: vec![(300.0, 1.0), (310.0, 3.0), (320.0, 4.0)],
                        dims: CONDUCTIVITY,
                    },
                    ValidityDomain::unconstrained().with("T", 300.0, 320.0),
                ),
                |_| {},
            )
            .unwrap();
            run.receipt.verify_completeness().unwrap();
            let node = run.node_map["thermal-timeline"];
            let mut expected = 5000.0;
            with_cx(|cx| {
                for _ in 0..2 {
                    expected = live_contact_step(expected, total_h, 1000.0, scheme, chart);
                    run.system.step(1000.0, cx).unwrap();
                    let sim = run
                        .system
                        .state::<TimelineState<'static>>(node)
                        .unwrap()
                        .simulation();
                    for (cell, h) in [CellId(0), CellId(1)]
                        .into_iter()
                        .zip([expected, total_h - expected])
                    {
                        let actual = sim.cells()[&cell].specific_h_j_kg;
                        assert!(
                            (actual - h).abs() < 1e-5,
                            "{} {scheme:?}: {actual} J/kg, expected {h}",
                            caloric.law.0,
                        );
                        assert!((sim.temperature_k(cell).unwrap() - chart(h)).abs() < 1e-8);
                    }
                    assert!((sim.energy_j() - total_h).abs() < 1e-7);
                    assert!(run.system.ledger().boundary_energy_in_j().abs() < 1e-7);
                    assert!(run.system.ledger().stored_change_j().abs() < 1e-7);
                    assert!(run.system.ledger().energy_residual_j().abs() < 1e-7);
                }
            });
            if has_latent_heat {
                assert!(expected > 10_000.0 && expected < 30_000.0);
            }
        }
    }
}

#[test]
fn conductivity_domain_exit_preserves_accepted_state_clock_and_source_debit() {
    for scheme in [TimeScheme::BackwardEuler, TimeScheme::Sdirk2] {
        // The reference query at ambient 300 K is admitted, but the cell's
        // initial 317 K lies outside the selected conductivity claim.
        assert!(
            lower_calorimeter_claims(
                model(),
                317.0,
                1000.0,
                scheme,
                Case::Isolated,
                conductivity_claims(
                    linear_conductivity(320.0),
                    ValidityDomain::unconstrained().with("T", 300.0, 316.0),
                ),
                |_| {},
            )
            .is_err()
        );
        // Claim bounds and tabulation bounds independently constrain a live
        // curve. A scalar with a nonzero-width band has the same live gate.
        for (value, validity_hi) in [
            (linear_conductivity(320.0), 316.0),
            (linear_conductivity(316.0), 320.0),
            (
                PropertyValue::Scalar {
                    value: 2.0,
                    dims: CONDUCTIVITY,
                },
                316.0,
            ),
        ] {
            let mut claims = conductivity_claims(
                value,
                ValidityDomain::unconstrained().with("T", 300.0, validity_hi),
            );
            if validity_hi == 316.0 {
                // This other claim could serve the attempted endpoint, but
                // the run must retain the claim selected at its reference.
                claims
                    .insert_claim(PropertyClaim {
                        key: PropertyKey::new("thermal_conductivity", CONDUCTIVITY),
                        value: PropertyValue::Scalar {
                            value: 20.0,
                            dims: CONDUCTIVITY,
                        },
                        validity: ValidityDomain::unconstrained().with("T", 316.1, 320.0),
                        uncertainty: UncertaintyModel::Unstated,
                        interpolation: InterpolationPolicy::ConstantWithinValidity,
                        observations: Vec::new(),
                        provenance: provenance(),
                    })
                    .unwrap();
            }
            let mut run = lower_calorimeter_claims(
                model(),
                315.0,
                1000.0,
                scheme,
                Case::Isolated,
                claims,
                |input| {
                    input.time_plan.step_policy = StepPolicy::Fixed {
                        dt: QtyAny::new(2.0, TIME),
                    };
                },
            )
            .unwrap();
            let node = run.node_map["thermal-timeline"];
            with_cx(|cx| {
                run.system.step(1.0, cx).unwrap();
                // 2.0 s would reach 316.5 K (outside k(T) support, still inside
                // the caloric chart). The implicit timeline halves the step to
                // 1.0 s (landing right on 316.0 K) instead of crossing the bound,
                // and then refuses stepping past 316.0 K with full rollback.
                let shortened = run.system.step(2.0, cx).unwrap();
                assert!((shortened.dt_s - 1.0).abs() < 1e-12, "{shortened:?}");
                let at_bound = run
                    .system
                    .state::<TimelineState<'static>>(node)
                    .unwrap()
                    .clone();
                assert!(
                    (at_bound.simulation().temperature_k(CellId(0)).unwrap() - 316.0).abs() < 1e-9
                );
                assert!((at_bound.simulation().energy_j() - 42_000.0).abs() < 1e-7);
                let ledger_at_bound = run.system.ledger().clone();
                assert!(run.system.step(1.0, cx).is_err());
                assert_eq!(
                    run.system.state::<TimelineState<'static>>(node),
                    Some(&at_bound)
                );
                assert_eq!(run.system.time_s(), 2.0);
                assert_eq!(run.system.ledger(), &ledger_at_bound);
                assert!((run.system.ledger().stored_change_j() - 2000.0).abs() < 1e-7);
                assert!((run.system.ledger().sink_heat_j() + 2000.0).abs() < 1e-7);
                assert!(run.system.ledger().energy_residual_j().abs() < 1e-7);
            });
        }
    }
}

#[test]
fn named_temperature_conductivity_requires_absolute_temperature_semantics() {
    for typed in [false, true] {
        let validity = if typed {
            ValidityDomain::unconstrained().with_quantity(
                "temperature",
                fs_qty::QuantitySpec::semantic(SemanticType::new(
                    QuantityKind::AbsoluteTemperature,
                    ValueForm::Static,
                )),
                300.0,
                316.0,
            )
        } else {
            ValidityDomain::unconstrained().with("temperature", 300.0, 316.0)
        };
        let result = lower_calorimeter_claims(
            model(),
            315.0,
            1000.0,
            TimeScheme::BackwardEuler,
            Case::Isolated,
            conductivity_claims(
                PropertyValue::Scalar {
                    value: 2.0,
                    dims: CONDUCTIVITY,
                },
                validity,
            ),
            |input| {
                input.time_plan.step_policy = StepPolicy::Fixed {
                    dt: QtyAny::new(2.0, TIME),
                };
                input.parts[0].materials[0].query_point = vec![(
                    ParameterKey::new("temperature", TEMPERATURE),
                    QtyAny::new(300.0, TEMPERATURE),
                )];
            },
        );
        if !typed {
            let error = result
                .err()
                .expect("untyped named temperature was accepted");
            assert!(
                error.to_string().contains("absolute temperature"),
                "{error}"
            );
            continue;
        }
        let mut run = result.unwrap();
        with_cx(|cx| {
            run.system.step(1.0, cx).unwrap();
            let node = run.node_map["thermal-timeline"];
            let shortened = run.system.step(2.0, cx).unwrap();
            assert!((shortened.dt_s - 1.0).abs() < 1e-12, "{shortened:?}");
            let at_bound = run
                .system
                .state::<TimelineState<'static>>(node)
                .unwrap()
                .clone();
            assert!((at_bound.simulation().temperature_k(CellId(0)).unwrap() - 316.0).abs() < 1e-9);
            let ledger_at_bound = run.system.ledger().clone();
            assert!(run.system.step(1.0, cx).is_err());
            assert_eq!(
                run.system.state::<TimelineState<'static>>(node),
                Some(&at_bound)
            );
            assert_eq!(run.system.time_s(), 2.0);
            assert_eq!(run.system.ledger(), &ledger_at_bound);
        });
    }
}

#[test]
fn a_point_only_scalar_conductivity_remains_an_explicitly_held_value() {
    for scheme in [TimeScheme::BackwardEuler, TimeScheme::Sdirk2] {
        let mut run = lower_calorimeter_claims(
            model(),
            315.0,
            1000.0,
            scheme,
            Case::Isolated,
            conductivity_claims(
                PropertyValue::Scalar {
                    value: 2.0,
                    dims: CONDUCTIVITY,
                },
                ValidityDomain::unconstrained().with("T", 300.0, 300.0),
            ),
            |input| {
                input.time_plan.step_policy = StepPolicy::Fixed {
                    dt: QtyAny::new(2.0, TIME),
                };
            },
        )
        .unwrap();
        let node = run.node_map["thermal-timeline"];
        with_cx(|cx| {
            let report = run.system.step(2.0, cx).unwrap();
            assert_eq!(report.dt_s, 2.0);
        });
        let sim = run
            .system
            .state::<TimelineState<'static>>(node)
            .unwrap()
            .simulation();
        assert!((sim.temperature_k(CellId(0)).unwrap() - 316.0).abs() < 1e-9);
        assert!((run.system.ledger().stored_change_j() - 2000.0).abs() < 1e-7);
        assert!((run.system.ledger().sink_heat_j() + 2000.0).abs() < 1e-7);
        assert!(run.system.ledger().energy_residual_j().abs() < 1e-7);
    }
}

#[test]
fn phase_domain_exit_keeps_the_accepted_state_and_clock() {
    for scheme in [
        TimeScheme::Explicit,
        TimeScheme::BackwardEuler,
        TimeScheme::Sdirk2,
    ] {
        let mut run = lower(model(), 320.0, 1000.0, scheme).unwrap();
        let node = run.node_map["thermal-timeline"];
        let before = run
            .system
            .state::<TimelineState<'static>>(node)
            .unwrap()
            .clone();
        let ledger = run.system.ledger().clone();
        with_cx(|cx| assert!(run.system.step(1.0, cx).is_err()));
        assert_eq!(
            run.system.state::<TimelineState<'static>>(node),
            Some(&before)
        );
        assert_eq!(run.system.time_s(), 0.0);
        assert_eq!(run.system.ledger(), &ledger);
    }
}

#[test]
fn lowering_refuses_an_ambiguous_initial_phase_and_malformed_knots() {
    let refusal = |law, initial| match lower(law, initial, 1000.0, TimeScheme::Explicit) {
        Err(LoweringError::Invalid { item, detail }) => {
            assert_eq!(item, "part:sample");
            assert!(!detail.is_empty());
        }
        Err(error) => panic!("unexpected refusal: {error:?}"),
        Ok(_) => panic!("unsupported caloric data were accepted"),
    };
    refusal(model(), 310.0);
    let mut bad = model();
    bad.parameters.get_mut("specific_enthalpy_2").unwrap().dims = POWER;
    refusal(bad, 305.0);
    let mut bad = model();
    bad.parameters.remove("liquid_mass_fraction_2");
    refusal(bad, 305.0);
    let mut bad = model();
    bad.parameters.get_mut("specific_enthalpy_2").unwrap().value = 9000.0;
    refusal(bad, 305.0);
}
