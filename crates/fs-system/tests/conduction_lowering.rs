//! Named face and volume heating reach the FE owner through an assembly.
//! Material values below are declared analytic fixtures, not measurements.

#![cfg(feature = "conduction-slices")]

#[path = "support/conduction_oracle.rs"]
mod conduction_oracle;

use std::collections::BTreeMap;
use std::sync::OnceLock;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::hash_bytes;
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    ClaimSet, ConstitutiveModelCard, InitialStatePolicy, InterfaceSystemCard, InterpolationPolicy,
    LawId, LawParameter, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey, PropertyValue,
    Provenance, SurfaceSpec, SystemContext, UncertaintyModel,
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
use fs_system::{
    BlockSolverPolicy, CardStore, ComponentOracleTable, LoweredSystem, LoweringError,
    LoweringRegistry, MonolithicConfig,
};

const LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);
const TIME: Dims = Dims([0, 0, 1, 0, 0, 0]);
const TEMPERATURE: Dims = Dims([0, 0, 0, 1, 0, 0]);
const POWER: Dims = Dims([2, 1, -3, 0, 0, 0]);
const SPECIFIC_HEAT: Dims = Dims([2, 0, -2, -1, 0, 0]);
const SPECIFIC_ENERGY: Dims = Dims([2, 0, -2, 0, 0, 0]);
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
    fixture_contact(contact, None)
}

fn fixture_contact(
    contact: bool,
    resistance_claim: Option<PropertyClaim>,
) -> (DraftAssemblyInput, CardStore) {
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
    let root = catalog
        .declare(EntityDeclaration::assembly("heated-box"))
        .unwrap();
    let mut parts = Vec::new();
    for index in 0..if contact { 2 } else { 1 } {
        let name = if index == 0 { "sample" } else { "neighbour" };
        let entity = catalog
            .declare(EntityDeclaration::part(root, name))
            .unwrap();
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
                fission_power: None,
            }),
            nuclear_data: None,
            gravcomp: None,
        });
    }
    let mut interfaces = Vec::new();
    if contact {
        let surface = SurfaceSpec {
            material: state,
            texture_frame: "analytic".into(),
        };
        let resistance_dims = Dims([0, -1, 3, 1, 0, 0]);
        let interface_claims = if let Some(claim) = resistance_claim {
            let mut selected = ClaimSet::new();
            selected.insert_claim(claim).unwrap();
            selected
        } else {
            claims(&[(
                "area-specific-thermal-contact-resistance",
                0.5,
                resistance_dims,
            )])
        };
        let interface = InterfaceSystemCard::assemble(
            surface.clone(),
            surface,
            SystemContext {
                medium: "declared contact".into(),
                third_body: None,
                environment: "analytic fixture".into(),
                history: "constant".into(),
            },
            interface_claims,
            Vec::new(),
        )
        .unwrap();
        let law_card = cards
            .insert_interface("thermal-contact-resistance", interface)
            .unwrap();
        let a = catalog
            .declare(EntityDeclaration::surface(parts[0].entity, "contact"))
            .unwrap();
        let b = catalog
            .declare(EntityDeclaration::surface(parts[1].entity, "contact"))
            .unwrap();
        let entity = catalog
            .declare(EntityDeclaration::interface(
                root,
                "contact",
                InterfacePair::ordered(a, b),
            ))
            .unwrap();
        let area = Dims([2, 0, 0, 0, 0, 0]);
        interfaces.push(DraftInterfaceDecl {
            name: "contact".into(),
            entity,
            feature_a: a,
            feature_b: b,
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
            name: "heated-box".into(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Assembled),
            environment,
            time_plan: TimePlan {
                horizon: QtyAny::new(2.0, TIME),
                step_policy: StepPolicy::Fixed {
                    dt: QtyAny::new(0.2, TIME),
                },
                default_sample_rate: QtyAny::new(5.0, Dims([0, 0, -1, 0, 0, 0])),
                scheme: TimeScheme::BackwardEuler,
            },
            parts,
            interfaces,
            sources: Vec::new(),
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
        },
        cards,
    )
}

fn source(input: &mut DraftAssemblyInput, face: &str, history: TimeHistory) {
    input.sources.push(SourceDecl {
        name: format!("heater_{}", input.sources.len()),
        target: SourceTarget::Port {
            entity: input.parts[0].entity,
            port: face.into(),
        },
        history,
    });
}

fn constant(power_w: f64) -> TimeHistory {
    TimeHistory::Constant(QtyAny::new(power_w, POWER))
}

fn lower(input: DraftAssemblyInput, cards: &CardStore) -> Result<LoweredSystem, LoweringError> {
    lower_using(input, cards, LoweringRegistry::with_kernel_defaults())
}

fn lower_using(
    input: DraftAssemblyInput,
    cards: &CardStore,
    mut registry: LoweringRegistry,
) -> Result<LoweredSystem, LoweringError> {
    let scenario = Scenario::new(&input.name, 113, input.environment.base.clone());
    let draft = DraftAssembly::admit(input, &scenario).unwrap();
    register_owner_defaults(&mut registry);
    registry.lower(&draft, cards)
}

fn lower_caloric(
    input: DraftAssemblyInput,
    cards: &CardStore,
) -> Result<LoweredSystem, LoweringError> {
    // Verify once per process that the live-measured diffusion oracle matches
    // the tracked default row, then lower through the unmodified default registry.
    static CHECKED: OnceLock<()> = OnceLock::new();
    CHECKED.get_or_init(|| {
        let measured = conduction_oracle::enthalpy_body_diffusion().0;
        let defaults = ComponentOracleTable::tracked_defaults();
        let tracked = defaults
            .get(&measured.component)
            .expect("tracked defaults must include measured EnthalpyBody oracle row");
        assert_eq!(tracked.oracle_kind, measured.oracle_kind);
        assert!(tracked.counts_as_validation);
        assert_eq!(tracked.test_path, measured.test_path);
        assert!(
            (tracked.observed_order - measured.observed_order).abs() <= 1.0e-6,
            "tracked EnthalpyBody observed_order={} drifted from live measurement={}",
            tracked.observed_order,
            measured.observed_order
        );
    });
    lower(input, cards)
}

fn advance(run: &mut LoweredSystem, end: f64) -> Vec<f64> {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed: 113,
            kernel_id: 1,
            tile: 0,
            iteration: 0,
        };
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

fn caloric_material(
    input: &mut DraftAssemblyInput,
    cards: &mut CardStore,
    part: usize,
    latent: bool,
    cp_property: &str,
) {
    let provenance = Provenance {
        source: "declared analytic spatial calorimeter, not measured".into(),
        license: "CC0-1.0".into(),
        artifact: None,
    };
    let mut parameters = BTreeMap::new();
    if latent {
        for (i, (h, t, fraction)) in [
            (0.0, 280.0, 0.0),
            (1500.0, 310.0, 0.0),
            (2500.0, 310.0, 1.0),
            (7500.0, 360.0, 1.0),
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
    } else {
        parameters.insert(
            "datum_temperature".into(),
            LawParameter {
                value: 305.0,
                dims: TEMPERATURE,
            },
        );
        parameters.insert(
            "liquid_mass_fraction".into(),
            LawParameter {
                value: 0.0,
                dims: Dims::NONE,
            },
        );
    }
    let model = ConstitutiveModelCard {
        law: LawId(
            if latent {
                "equilibrium-enthalpy"
            } else {
                "heat-capacity"
            }
            .into(),
        ),
        law_version: 1,
        parameters,
        state_schema_version: 1,
        initial_state: InitialStatePolicy::ZeroInternalState,
        validity: ValidityDomain::unconstrained().with("T", 280.0, 360.0),
        sources: Vec::new(),
        provenance: provenance.clone(),
    };
    let mut properties = claims(&[
        ("density", 2.0, Dims([-3, 1, 0, 0, 0, 0])),
        ("thermal_conductivity", 10.0, Dims([1, 1, -3, -1, 0, 0])),
    ]);
    if !latent {
        properties
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(cp_property, SPECIFIC_HEAT),
                value: PropertyValue::Curve {
                    abscissa: "T".into(),
                    abscissa_dims: TEMPERATURE,
                    knots: vec![(280.0, 50.0), (300.0, 50.0), (310.0, 100.0), (360.0, 100.0)],
                    dims: SPECIFIC_HEAT,
                },
                validity: ValidityDomain::unconstrained().with("T", 280.0, 360.0),
                uncertainty: UncertaintyModel::Unstated,
                interpolation: InterpolationPolicy::LinearInside,
                observations: Vec::new(),
                provenance,
            })
            .unwrap();
    }
    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "synthetic-conductor".into(),
            phase: "solid".into(),
            process: "analytic-fixture".into(),
            revision: 0,
        },
        properties,
        vec![model],
    )
    .unwrap();
    input.parts[part].materials[0].card = cards.insert_material(card);
}

fn caloric_h(temperature: f64) -> f64 {
    let x = temperature - 300.0;
    if temperature <= 310.0 {
        50.0 * x + 2.5 * x * x - 312.5
    } else {
        437.5 + 100.0 * (temperature - 310.0)
    }
}

fn caloric_temperature(h: f64) -> f64 {
    if h <= 437.5 {
        300.0 + ((2500.0 + 10.0 * (h + 312.5)).sqrt() - 50.0) / 5.0
    } else {
        310.0 + (h - 437.5) / 100.0
    }
}

fn field_volume_mean(run: &LoweredSystem, part: usize, transform: impl Fn(f64) -> f64) -> f64 {
    let name = if part == 0 {
        "fe_conduction.sample"
    } else {
        "fe_conduction.neighbour"
    };
    let field = run.system.state::<Vec<f64>>(run.node_map[name]).unwrap();
    let (complex, positions) =
        fs_conduction::fixtures::box_grid(if part == 0 { [2; 3] } else { [1; 3] }, [1.0; 3]);
    let mesh = fs_conduction::ConductionMesh::new(complex, positions).unwrap();
    mesh.complex()
        .tets
        .iter()
        .enumerate()
        .map(|(e, tet)| {
            mesh.element_volume(e)
                * tet
                    .iter()
                    .map(|v| transform(field[*v as usize]))
                    .sum::<f64>()
                / 4.0
        })
        .sum::<f64>()
        / mesh.total_volume()
}

#[test]
fn authored_fe_heat_capacity_uses_original_cp_knots_and_enthalpy_datum() {
    for property in ["specific_heat_capacity", "specific-heat-capacity"] {
        let (mut input, mut cards) = fixture(false);
        caloric_material(&mut input, &mut cards, 0, false, property);
        source(&mut input, "heat_source", constant(2000.0));
        let mut run = lower_caloric(input, &cards).unwrap();
        let initial_h = field_volume_mean(&run, 0, |h| h);
        assert!((initial_h - caloric_h(300.0)).abs() < 1e-9);
        advance(&mut run, 1.0);
        // Exact integral: 750 J/kg reaches 310 K, then 250 J/kg reaches 312.5 K.
        assert!((mean(&run, 0) - 312.5).abs() < 1e-8);
        let final_h = field_volume_mean(&run, 0, |h| h);
        assert!((2.0 * (final_h - initial_h) - 2000.0).abs() < 1e-6);
        assert!(run.system.ledger().energy_residual_j().abs() < 1e-6);
        assert!(
            (mean(&run, 0) - 320.0).abs() > 1.0,
            "Cp must not be held at 300 K"
        );
    }
}

#[test]
fn authored_fe_latent_storage_evolves_through_its_plateau_without_a_cp_claim() {
    let (mut input, mut cards) = fixture(false);
    caloric_material(&mut input, &mut cards, 0, true, "unused");
    let mut ambiguous = input.clone();
    ambiguous.parts[0].initial.as_mut().unwrap().temperature =
        Some(QtyAny::new(310.0, TEMPERATURE));
    assert!(
        lower(ambiguous, &cards)
            .err()
            .unwrap()
            .to_string()
            .contains("latent plateau")
    );
    source(&mut input, "heat_source", constant(2000.0));
    let mut run = lower_caloric(input, &cards).unwrap();
    advance(&mut run, 1.0);
    assert!((field_volume_mean(&run, 0, |h| h) - 2000.0).abs() < 1e-6);
    assert!((mean(&run, 0) - 310.0).abs() < 1e-8);
    advance(&mut run, 2.0);
    assert!((field_volume_mean(&run, 0, |h| h) - 3000.0).abs() < 1e-6);
    assert!((mean(&run, 0) - 315.0).abs() < 1e-8);
    assert!(run.system.ledger().energy_residual_j().abs() < 1e-6);
}

#[test]
fn fe_enthalpy_contacts_share_heat_with_both_storage_types_and_solver_tiers() {
    for neighbour_enthalpy in [false, true] {
        let mut results = Vec::new();
        for policy in [
            BlockSolverPolicy::InterfaceNewton,
            BlockSolverPolicy::MonolithicNewtonKrylov(MonolithicConfig::default()),
        ] {
            let (mut input, mut cards) = fixture(true);
            caloric_material(&mut input, &mut cards, 0, false, "specific_heat_capacity");
            if neighbour_enthalpy {
                caloric_material(&mut input, &mut cards, 1, false, "specific_heat_capacity");
            }
            input.parts[0].initial.as_mut().unwrap().temperature =
                Some(QtyAny::new(320.0, TEMPERATURE));
            source(&mut input, "heat_source", constant(200.0));
            let mut run = lower_caloric(input, &cards).unwrap();
            run.system.set_solver_policy(policy);
            advance(&mut run, 1.0);
            let stored_a = 2.0 * (field_volume_mean(&run, 0, |h| h) - caloric_h(320.0));
            let stored_b = if neighbour_enthalpy {
                2.0 * (field_volume_mean(&run, 1, |h| h) - caloric_h(300.0))
            } else {
                CAPACITANCE * (mean(&run, 1) - 300.0)
            };
            assert!((stored_a + stored_b - 200.0).abs() < 1e-6);
            assert!(mean(&run, 1) > 300.0 + 1e-5);
            assert!((mean(&run, 0) - field_volume_mean(&run, 0, caloric_temperature)).abs() < 1e-9);
            assert!(run.system.ledger().energy_residual_j().abs() < 1e-6);
            let fields: Vec<f64> = ["fe_conduction.sample", "fe_conduction.neighbour"]
                .iter()
                .flat_map(|name| {
                    run.system
                        .state::<Vec<f64>>(run.node_map[*name])
                        .unwrap()
                        .iter()
                        .copied()
                })
                .collect();
            results.push(fields);
        }
        assert!(
            results[0]
                .iter()
                .zip(&results[1])
                .all(|(a, b)| (a - b).abs() < 1e-6)
        );
    }
}

#[test]
fn fe_caloric_selection_refuses_conflicting_models_and_untyped_temperature_bounds() {
    for untyped_axis in [false, true] {
        let (mut input, mut cards) = fixture(false);
        caloric_material(&mut input, &mut cards, 0, false, "specific_heat_capacity");
        let original = cards.material(&input.parts[0].materials[0].card).unwrap();
        let mut models = original.models().to_vec();
        let properties = if untyped_axis {
            let mut properties = ClaimSet::new();
            for name in ["density", "specific_heat_capacity", "thermal_conductivity"] {
                let mut claim = original.claims().claims_for(name)[0].1.clone();
                if name == "thermal_conductivity" {
                    claim.validity =
                        ValidityDomain::unconstrained().with("temperature", 300.0, 316.0);
                }
                properties.insert_claim(claim).unwrap();
            }
            input.parts[0].materials[0].query_point.push((
                ParameterKey::new("temperature", TEMPERATURE),
                QtyAny::new(300.0, TEMPERATURE),
            ));
            properties
        } else {
            let mut sensible = models[0].clone();
            sensible.law = LawId("sensible-heat".into());
            models.insert(0, sensible);
            original.claims().clone()
        };
        let card = MaterialCard::assemble(original.id().clone(), properties, models).unwrap();
        input.parts[0].materials[0].card = cards.insert_material(card);
        let error = lower(input, &cards)
            .err()
            .expect("ambiguous source semantics admitted");
        let reason = if untyped_axis {
            "absolute temperature"
        } else {
            "unambiguous caloric model"
        };
        assert!(error.to_string().contains(reason), "{error}");
    }
}

#[test]
fn fe_caloric_domain_escape_leaves_accepted_state_source_and_clock_unchanged() {
    let (mut input, mut cards) = fixture(false);
    caloric_material(&mut input, &mut cards, 0, false, "specific_heat_capacity");
    source(&mut input, "heat_source", constant(1.0e6));
    let mut run = lower_caloric(input, &cards).unwrap();
    let before = run.system.checkpoint().unwrap();
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed: 113,
            kernel_id: 1,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        assert!(run.system.step_toward(0.2, 0.2, &cx).is_err());
    });
    assert_eq!(run.system.steps(), before.steps());
    assert_eq!(run.system.time_s(), before.time_s());
    assert_eq!(run.system.ledger(), before.ledger());
    let node = run.node_map["fe_conduction.sample"];
    assert_eq!(
        run.system.state::<Vec<f64>>(node),
        before.state::<Vec<f64>>(node)
    );
    let heater = run.node_map["source.heater_0"];
    assert_eq!(
        run.system
            .state::<fs_system::elements::SourceAccount>(heater),
        before.state::<fs_system::elements::SourceAccount>(heater),
    );
}

#[test]
fn fe_caloric_selection_requires_its_own_oracle_without_blocking_temperature_bodies() {
    let component = "fs_conduction::component::enthalpy::EnthalpyBody";
    for caloric in [false, true] {
        let (mut input, mut cards) = fixture(false);
        if caloric {
            caloric_material(&mut input, &mut cards, 0, false, "specific_heat_capacity");
        }
        let mut table = ComponentOracleTable::tracked_defaults();
        table.remove(component);
        let registry = LoweringRegistry::with_kernel_defaults().with_oracle_table(table);
        let result = lower_using(input, &cards, registry);
        if caloric {
            assert!(matches!(
                result,
                Err(LoweringError::MissingOracleRow { component: name, .. }) if name == component
            ));
        } else {
            assert!(
                result.is_ok(),
                "temperature body refused: {:?}",
                result.err()
            );
        }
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
    let field = run
        .system
        .state::<Vec<f64>>(run.node_map["fe_conduction.sample"])
        .unwrap();
    let (_, positions) = fs_conduction::fixtures::box_grid([2; 3], [1.0; 3]);
    let face_mean = |x: f64| {
        let values: Vec<_> = positions
            .iter()
            .zip(field)
            .filter(|(p, _)| p[0] == x)
            .map(|(_, t)| *t)
            .collect();
        values.iter().sum::<f64>() / values.len() as f64
    };
    assert!(
        face_mean(0.0) > face_mean(1.0) + 0.01,
        "heating must produce a spatial gradient"
    );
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
    source(
        &mut input,
        "z_max",
        TimeHistory::Step {
            t_switch: QtyAny::new(0.35, TIME),
            before: QtyAny::new(10.0, POWER),
            after: QtyAny::new(0.0, POWER),
        },
    );
    let mut pulse = lower(input, &cards).unwrap();
    let times = advance(&mut pulse, 1.0);
    assert!(
        times.contains(&0.35),
        "the heater event must split a nominal step"
    );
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
fn volume_heating_is_total_power_independent_of_body_size_and_mesh() {
    for (length, spacing) in [(1.0, 1.0), (2.0, 0.5), (1.0, 0.25)] {
        let (mut input, cards) = fixture(false);
        input.parts[0].geometry = DraftGeometrySource::Primitive(PrimitiveShape::Box {
            lx: QtyAny::new(length, LENGTH),
            ly: QtyAny::new(1.0, LENGTH),
            lz: QtyAny::new(1.0, LENGTH),
        });
        input.parts[0].fidelity.rungs = vec![FidelityRung::FiniteElement {
            order: 1,
            h_target: QtyAny::new(spacing, LENGTH),
        }];
        source(&mut input, "heat_source", constant(10.0));
        if length == 2.0 {
            let child = input
                .catalog
                .declare(EntityDeclaration::surface(
                    input.parts[0].entity,
                    "heater_mount",
                ))
                .unwrap();
            input.sources[0].target = SourceTarget::Port {
                entity: child,
                port: "heat_source".into(),
            };
        }
        let mut run = lower(input, &cards).unwrap();
        advance(&mut run, 1.0);
        let expected = 300.0 + 10.0 / (CAPACITANCE * length);
        let field = run
            .system
            .state::<Vec<f64>>(run.node_map["fe_conduction.sample"])
            .unwrap();
        assert!(
            field.iter().all(|t| (t - expected).abs() < 1e-9),
            "uniform volumetric heating must preserve a uniform field: {field:?}"
        );
        assert!((mean(&run, 0) - expected).abs() < 1e-9);
        assert_eq!(run.receipt.sources.len(), 1);
        assert!(run.system.ledger().energy_residual_j().abs() < 1e-7);
    }
}

#[test]
fn volume_sources_sum_with_face_heating_and_preserve_pulse_events() {
    let (mut input, cards) = fixture(false);
    for (port, power) in [("heat_source", 4.0), ("heat_source", 6.0), ("y_max", 3.0)] {
        source(&mut input, port, constant(power));
    }
    let mut run = lower(input, &cards).unwrap();
    advance(&mut run, 1.0);
    assert!((mean(&run, 0) - (300.0 + 13.0 / CAPACITANCE)).abs() < 1e-9);
    assert_eq!(run.receipt.sources.len(), 3);
    assert!(run.system.ledger().energy_residual_j().abs() < 1e-7);
    let field = run
        .system
        .state::<Vec<f64>>(run.node_map["fe_conduction.sample"])
        .unwrap();
    let lowest = field.iter().copied().fold(f64::INFINITY, f64::min);
    let highest = field.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        highest - lowest > 0.001,
        "face heating must retain its gradient"
    );

    let (mut input, cards) = fixture(false);
    source(
        &mut input,
        "heat_source",
        TimeHistory::Step {
            t_switch: QtyAny::new(0.35, TIME),
            before: QtyAny::new(10.0, POWER),
            after: QtyAny::new(0.0, POWER),
        },
    );
    let mut pulse = lower(input, &cards).unwrap();
    let times = advance(&mut pulse, 1.0);
    assert!(
        times.contains(&0.35),
        "the volume source must split at its event"
    );
    assert!((mean(&pulse, 0) - (300.0 + 3.5 / CAPACITANCE)).abs() < 1e-9);
    assert!(pulse.system.ledger().energy_residual_j().abs() < 1e-7);
}

#[test]
fn volume_heating_composes_with_nonmatching_contact_in_both_solver_tiers() {
    let mut results = Vec::new();
    for policy in [
        BlockSolverPolicy::InterfaceNewton,
        BlockSolverPolicy::MonolithicNewtonKrylov(MonolithicConfig::default()),
    ] {
        let (mut input, cards) = fixture(true);
        source(&mut input, "heat_source", constant(10.0));
        let mut run = lower(input, &cards).unwrap();
        run.system.set_solver_policy(policy);
        advance(&mut run, 2.0);
        let (hot, cold) = (mean(&run, 0), mean(&run, 1));
        assert!(hot > cold && cold > 300.0 + 1e-6, "hot={hot}, cold={cold}");
        assert!((CAPACITANCE * (hot + cold - 600.0) - 20.0).abs() < 1e-6);
        assert!(run.system.ledger().energy_residual_j().abs() < 1e-7);
        let fields: Vec<f64> = ["fe_conduction.sample", "fe_conduction.neighbour"]
            .iter()
            .flat_map(|name| {
                run.system
                    .state::<Vec<f64>>(run.node_map[*name])
                    .unwrap()
                    .iter()
                    .copied()
            })
            .collect();
        results.push(fields);
    }
    assert!(
        results[0]
            .iter()
            .zip(&results[1])
            .all(|(a, b)| (a - b).abs() < 1e-7),
        "interface and monolithic solves must agree"
    );
}

#[test]
fn face_sources_refuse_wrong_units_unknown_faces_and_occupied_traces() {
    for (contact, face, history, message) in [
        (
            false,
            "x_min",
            TimeHistory::Constant(QtyAny::new(300.0, TEMPERATURE)),
            "dimensions",
        ),
        (
            false,
            "heat_source",
            TimeHistory::Constant(QtyAny::new(300.0, TEMPERATURE)),
            "dimensions",
        ),
        (false, "missing_face", constant(10.0), "missing_face"),
        (true, "x_max", constant(10.0), "scalar source"),
    ] {
        let (mut input, cards) = fixture(contact);
        source(&mut input, face, history);
        let error = lower(input, &cards)
            .err()
            .expect("invalid face source admitted")
            .to_string();
        assert!(error.contains(message), "{error}");
        assert!(
            error.contains("heater_0"),
            "refusal must name the source: {error}"
        );
    }
}

fn resistance_claim(
    value: PropertyValue,
    interpolation: InterpolationPolicy,
    validity: ValidityDomain,
) -> PropertyClaim {
    PropertyClaim {
        key: PropertyKey::new(
            "area-specific-thermal-contact-resistance",
            Dims([0, -1, 3, 1, 0, 0]),
        ),
        value,
        validity,
        uncertainty: UncertaintyModel::Unstated,
        interpolation,
        observations: Vec::new(),
        provenance: Provenance {
            source: "declared temperature-dependent contact fixture, not measured".into(),
            license: "CC0-1.0".into(),
            artifact: None,
        },
    }
}

fn contact_reference(input: &mut DraftAssemblyInput, temperature: QtyAny) {
    let DraftInterfaceKind::ThermalContact { state, .. } = &mut input.interfaces[0].kind else {
        panic!("expected thermal contact fixture");
    };
    state.push((ParameterKey::new("T", temperature.dims), temperature));
}

fn scalar_face_exchange(
    input: &mut DraftAssemblyInput,
    cards: &mut CardStore,
    face: &str,
    bath: bool,
    conductance_dims: Dims,
) {
    let name = if bath { "bath" } else { "lumped" };
    let mut other = input.parts[0].clone();
    other.name = name.into();
    other.entity = input
        .catalog
        .declare(EntityDeclaration::part(input.root, name))
        .unwrap();
    other.fidelity.rungs = vec![FidelityRung::Lumped];
    if bath {
        other.kind = DraftPartKind::DrivenBody;
        other.physics = [PhysicsDomain::Mechanics].into();
        other.initial = None;
    } else {
        let initial = other.initial.as_mut().unwrap();
        initial.position[0] = QtyAny::new(1.5, LENGTH);
        initial.temperature = Some(QtyAny::new(300.0, TEMPERATURE));
    }
    let a = input
        .catalog
        .declare(EntityDeclaration::surface(input.parts[0].entity, face))
        .unwrap();
    let b = input
        .catalog
        .declare(EntityDeclaration::surface(other.entity, "face"))
        .unwrap();
    let entity = input
        .catalog
        .declare(EntityDeclaration::interface(
            input.root,
            "face_exchange",
            InterfacePair::ordered(a, b),
        ))
        .unwrap();
    let surface = SurfaceSpec {
        material: MaterialStateId {
            chemistry: "synthetic-conductor".into(),
            phase: "solid".into(),
            process: "analytic-fixture".into(),
            revision: 0,
        },
        texture_frame: "declared face-mean exchange".into(),
    };
    let interface = InterfaceSystemCard::assemble(
        surface.clone(),
        surface,
        SystemContext {
            medium: "declared scalar thermal link".into(),
            third_body: None,
            environment: "analytic fixture".into(),
            history: "constant".into(),
        },
        claims(&[("thermal_conductance", 5.0, conductance_dims)]),
        Vec::new(),
    )
    .unwrap();
    let law_card = cards
        .insert_interface("thermal-conductance", interface)
        .unwrap();
    input.parts.push(other);
    input.interfaces.push(DraftInterfaceDecl {
        name: "face_exchange".into(),
        entity,
        feature_a: a,
        feature_b: b,
        kind: DraftInterfaceKind::ThermalContact {
            law_card,
            third_body: None,
            state: Vec::new(),
        },
    });
}

#[test]
fn a_named_fe_surface_cools_to_ambient_while_sharing_its_face_with_a_heater() {
    let (mut input, mut cards) = fixture(false);
    scalar_face_exchange(
        &mut input,
        &mut cards,
        "x_min",
        true,
        Dims([2, 1, -3, -1, 0, 0]),
    );
    input.parts[0].initial.as_mut().unwrap().temperature = Some(QtyAny::new(340.0, TEMPERATURE));
    source(&mut input, "x_min", constant(10.0));
    let mut run = lower(input, &cards).unwrap();
    advance(&mut run, 2.0);
    let temperature = mean(&run, 0);
    assert!(
        temperature > 300.0 && temperature < 340.0,
        "{temperature} K"
    );
    let rejected_j = run.system.ledger().sink_heat_j();
    let lost_j = CAPACITANCE * (340.0 - temperature);
    assert!((rejected_j - lost_j - 20.0).abs() < 1e-6);
    assert!(run.system.ledger().energy_residual_j().abs() < 1e-7);
}

#[test]
fn a_named_fe_surface_exchanges_heat_with_a_lumped_body() {
    let (mut input, mut cards) = fixture(false);
    scalar_face_exchange(
        &mut input,
        &mut cards,
        "x_max",
        false,
        Dims([2, 1, -3, -1, 0, 0]),
    );
    input.parts[0].initial.as_mut().unwrap().temperature = Some(QtyAny::new(340.0, TEMPERATURE));
    let mut run = lower(input, &cards).unwrap();
    advance(&mut run, 2.0);
    let hot = mean(&run, 0);
    let cold = *run.system.state::<f64>(run.node_map["lumped"]).unwrap();
    assert!(
        300.0 < cold && cold < hot && hot < 340.0,
        "hot={hot}, cold={cold}"
    );
    assert!((CAPACITANCE * (hot + cold - 640.0)).abs() < 1e-6);
    assert!(run.system.ledger().energy_residual_j().abs() < 1e-7);
}

#[test]
fn scalar_face_interfaces_refuse_wrong_conductance_units_and_occupied_traces() {
    for (contact, face, dims, reason) in [
        (false, "x_min", TEMPERATURE, "W/K"),
        (true, "x_max", Dims([2, 1, -3, -1, 0, 0]), "thermal"),
    ] {
        let (mut input, mut cards) = fixture(contact);
        scalar_face_exchange(&mut input, &mut cards, face, true, dims);
        let error = lower(input, &cards)
            .err()
            .expect("invalid scalar face interface admitted")
            .to_string();
        assert!(
            error.contains("face_exchange") && error.contains(reason),
            "{error}"
        );
    }
}

#[test]
fn contact_resistance_follows_the_heated_traces_independently_of_its_reference() {
    let resistance_dims = Dims([0, -1, 3, 1, 0, 0]);
    let validity = ValidityDomain::unconstrained().with("T", 280.0, 580.0);
    let varying = resistance_claim(
        PropertyValue::Curve {
            abscissa: "T".into(),
            abscissa_dims: TEMPERATURE,
            knots: vec![(280.0, 0.5), (580.0, 3.5)],
            dims: resistance_dims,
        },
        InterpolationPolicy::LinearInside,
        validity.clone(),
    );
    // At the initial local mean of 330 K the curve gives R'' = 1 m^2 K/W.
    let frozen = resistance_claim(
        PropertyValue::Scalar {
            value: 1.0,
            dims: resistance_dims,
        },
        InterpolationPolicy::ConstantWithinValidity,
        validity,
    );
    let initial_step_s = 1e-4;
    let mut runs = Vec::new();
    for (claim, reference_k) in [(varying.clone(), 300.0), (varying, 360.0), (frozen, 300.0)] {
        let (mut input, cards) = fixture_contact(true, Some(claim));
        input.parts[0].initial.as_mut().unwrap().temperature =
            Some(QtyAny::new(360.0, TEMPERATURE));
        contact_reference(&mut input, QtyAny::new(reference_k, TEMPERATURE));
        source(
            &mut input,
            "y_max",
            TimeHistory::Step {
                t_switch: QtyAny::new(initial_step_s, TIME),
                before: QtyAny::new(0.0, POWER),
                after: QtyAny::new(500.0, POWER),
            },
        );
        let mut run = lower(input, &cards).unwrap();
        advance(&mut run, initial_step_s);
        let wall_a = run
            .system
            .port(run.node_map["fe_contact.contact"], "a")
            .unwrap();
        let rate_w: f64 = run.system.last_output(wall_a).iter().sum();
        // Uniform initial traces: Q0 = A (360 - 300) / R''(330) = 60 W.
        // This short implicit step approximates the initial rate to 0.05 W.
        assert!((rate_w - 60.0).abs() < 0.05, "initial heat rate {rate_w} W");
        advance(&mut run, 1.0);
        let supplied_j = 500.0 * (1.0 - initial_step_s);
        let stored_j = CAPACITANCE * (mean(&run, 0) + mean(&run, 1) - 660.0);
        assert!((stored_j - supplied_j).abs() < 1e-6);
        assert!(run.system.ledger().energy_residual_j().abs() < 1e-7);
        runs.push(run);
    }
    for name in ["fe_conduction.sample", "fe_conduction.neighbour"] {
        let a = runs[0]
            .system
            .state::<Vec<f64>>(runs[0].node_map[name])
            .unwrap();
        let b = runs[1]
            .system
            .state::<Vec<f64>>(runs[1].node_map[name])
            .unwrap();
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() < 1e-7, "reference changed {name}: {a} vs {b}");
        }
    }
    let cold_difference = mean(&runs[2], 1) - mean(&runs[0], 1);
    assert!(
        cold_difference > 1e-4,
        "rising resistance must change heat transfer from its initial frozen value: {cold_difference} K"
    );
}

#[test]
fn a_scalar_contact_checks_its_runtime_domain_and_rolls_back_a_refused_step() {
    let claim = resistance_claim(
        PropertyValue::Scalar {
            value: 0.5,
            dims: Dims([0, -1, 3, 1, 0, 0]),
        },
        InterpolationPolicy::ConstantWithinValidity,
        ValidityDomain::unconstrained().with("T", 299.0, 300.001),
    );
    let (mut input, cards) = fixture_contact(true, Some(claim));
    contact_reference(&mut input, QtyAny::new(300.0, TEMPERATURE));
    source(
        &mut input,
        "y_max",
        TimeHistory::Step {
            t_switch: QtyAny::new(0.2, TIME),
            before: QtyAny::new(0.01, POWER),
            after: QtyAny::new(100.0, POWER),
        },
    );
    let mut run = lower(input, &cards).unwrap();
    advance(&mut run, 0.2);
    let before = run.system.checkpoint().unwrap();
    let gate = CancelGate::new_clock_free();
    let error = ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed: 113,
            kernel_id: 1,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        run.system
            .step_toward(0.4, 0.2, &cx)
            .expect_err("heating must leave the scalar card's supported temperature range")
    });
    let text = error.to_string();
    assert!(
        text.contains("contact") && text.contains("fs-matdb"),
        "{text}"
    );
    assert_eq!(run.system.time_s().to_bits(), before.time_s().to_bits());
    assert_eq!(run.system.steps(), before.steps());
    assert_eq!(run.system.ledger(), before.ledger());
    for name in ["fe_conduction.sample", "fe_conduction.neighbour"] {
        let node = run.node_map[name];
        assert_eq!(
            run.system.state::<Vec<f64>>(node).unwrap(),
            before.state::<Vec<f64>>(node).unwrap(),
        );
    }
    let heater = run.node_map["source.heater_0"];
    assert_eq!(
        run.system
            .state::<fs_system::elements::SourceAccount>(heater)
            .unwrap(),
        before
            .state::<fs_system::elements::SourceAccount>(heater)
            .unwrap(),
    );
}

#[test]
fn contact_reference_units_and_actual_initial_temperatures_are_checked() {
    // An unconstrained scalar card must not let state.T discard authored units.
    let (mut input, cards) = fixture(true);
    contact_reference(&mut input, QtyAny::new(300.0, POWER));
    let error = lower(input, &cards)
        .err()
        .expect("non-temperature T admitted")
        .to_string();
    assert!(
        error.contains("contact") && error.contains("temperature"),
        "{error}"
    );

    let claim = resistance_claim(
        PropertyValue::Scalar {
            value: 0.5,
            dims: Dims([0, -1, 3, 1, 0, 0]),
        },
        InterpolationPolicy::ConstantWithinValidity,
        ValidityDomain::unconstrained().with("T", 290.0, 310.0),
    );
    let (mut input, cards) = fixture_contact(true, Some(claim));
    contact_reference(&mut input, QtyAny::new(300.0, TEMPERATURE));
    input.parts[0].initial.as_mut().unwrap().temperature = Some(QtyAny::new(350.0, TEMPERATURE));
    // The reference is supported, but the actual initial mean is 325 K.
    let error = lower(input, &cards)
        .err()
        .expect("unsupported initial mean admitted")
        .to_string();
    assert!(
        error.contains("contact") && error.contains("initial"),
        "{error}"
    );
    assert!(error.contains("fs-matdb"), "{error}");
}

fn conductivity_curve(
    input: &mut DraftAssemblyInput,
    cards: &mut CardStore,
    reference_k: f64,
    span: (f64, f64),
) {
    let dims = Dims([1, 1, -3, -1, 0, 0]);
    let mut material = claims(&[
        ("density", 2.0, Dims([-3, 1, 0, 0, 0, 0])),
        ("specific_heat_capacity", 50.0, Dims([2, 0, -2, -1, 0, 0])),
    ]);
    material
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("thermal_conductivity", dims),
            value: PropertyValue::Curve {
                abscissa: "T".into(),
                abscissa_dims: TEMPERATURE,
                knots: vec![(290.0, 2.0), (310.0, 18.0), (360.0, 140.0)],
                dims,
            },
            validity: ValidityDomain::unconstrained().with("T", span.0, span.1),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::LinearInside,
            observations: Vec::new(),
            provenance: Provenance {
                source: "analytic conductivity fixture".into(),
                license: "CC0-1.0".into(),
                artifact: None,
            },
        })
        .unwrap();
    let part = &mut input.parts[0];
    let state = cards
        .material(&part.materials[0].card)
        .unwrap()
        .id()
        .clone();
    let card = MaterialCard::assemble(state, material, Vec::new()).unwrap();
    part.materials[0].card = cards.insert_material(card);
    part.materials[0].query_point = vec![(
        ParameterKey::new("T", TEMPERATURE),
        QtyAny::new(reference_k, TEMPERATURE),
    )];
}

#[test]
fn conductivity_follows_the_field_at_fixed_card_identity_and_conserved_heat() {
    let mut fields = Vec::new();
    // Both curves have k(300 K) = 10 W/(m K), matching the scalar fixture.
    // The declared reference only selects the claim. Higher conductivity in
    // the heated region should spread the same deposited energy farther.
    for reference in [Some(300.0), Some(320.0), None] {
        let (mut input, mut cards) = fixture(false);
        if let Some(t) = reference {
            conductivity_curve(&mut input, &mut cards, t, (290.0, 360.0));
        }
        source(&mut input, "x_min", constant(120.0));
        let mut run = lower(input, &cards).unwrap();
        advance(&mut run, 1.0);
        assert!((CAPACITANCE * (mean(&run, 0) - 300.0) - 120.0).abs() < 1e-6);
        fields.push(
            run.system
                .state::<Vec<f64>>(run.node_map["fe_conduction.sample"])
                .unwrap()
                .clone(),
        );
    }
    assert_eq!(
        fields[0], fields[1],
        "a reference point changed the physical field"
    );
    let peak = |field: &[f64]| field.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        peak(&fields[2]) - peak(&fields[0]) > 0.005,
        "live k(T) must reduce the hot-side peak"
    );
}

#[test]
fn conductivity_enforces_card_validity_at_admission_and_after_heating() {
    let (mut input, mut cards) = fixture(false);
    conductivity_curve(&mut input, &mut cards, 300.0, (299.0, 300.01));
    let mut unsupported = input.clone();
    unsupported.parts[0].initial.as_mut().unwrap().temperature =
        Some(QtyAny::new(301.0, TEMPERATURE));
    let err = lower(unsupported, &cards)
        .err()
        .expect("unsupported initial state admitted");
    assert!(
        err.to_string()
            .contains("initial temperature outside thermal_conductivity support")
    );
    source(&mut input, "x_min", constant(120.0));
    let mut run = lower(input, &cards).unwrap();
    let before = run.system.checkpoint().unwrap();
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed: 113,
            kernel_id: 1,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        let err = run
            .system
            .step_toward(0.2, 0.2, &cx)
            .expect_err("an out-of-domain field was committed");
        assert!(err.to_string().contains("fe_conduction.sample"), "{err}");
    });
    assert_eq!(run.system.steps(), before.steps());
    assert_eq!(run.system.time_s(), before.time_s());
    assert_eq!(run.system.ledger(), before.ledger());
    let node = run.node_map["fe_conduction.sample"];
    assert_eq!(
        run.system.state::<Vec<f64>>(node),
        before.state::<Vec<f64>>(node)
    );
}

#[test]
fn normalized_steel_claims_keep_source_coordinates_and_explicit_unknowns() {
    let bytes = include_bytes!("../../../examples/system/steel316/stainless-316-nasa.fsmcdpk");
    let pack = fs_matdb::NormalizedMaterialCardPack::from_bytes(bytes).unwrap();
    let (mut input, mut cards) = fixture(false);
    let material = &mut input.parts[0].materials[0];
    material.card = cards.insert_material(pack.card().clone());
    material.query_point = vec![(
        ParameterKey::new("temperature", TEMPERATURE),
        QtyAny::new(300.0, TEMPERATURE),
    )];
    for (name, value) in [
        ("source-generic-316-identity", 1.0),
        ("source-uns-designation-known", 0.0),
        ("source-heat-treatment-known", 0.0),
        ("source-product-form-known", 0.0),
        ("source-pressure-known", 0.0),
    ] {
        material.query_point.push((
            ParameterKey::new(name, Dims::NONE),
            QtyAny::dimensionless(value),
        ));
    }

    let bar = &mut input.parts[0];
    bar.geometry = DraftGeometrySource::Primitive(PrimitiveShape::Box {
        lx: QtyAny::new(0.04, LENGTH),
        ly: QtyAny::new(0.02, LENGTH),
        lz: QtyAny::new(0.02, LENGTH),
    });
    bar.fidelity.rungs = vec![FidelityRung::FiniteElement {
        order: 1,
        h_target: QtyAny::new(0.01, LENGTH),
    }];
    bar.initial.as_mut().unwrap().temperature = Some(QtyAny::new(290.0, TEMPERATURE));
    source(&mut input, "x_min", constant(20.0));
    let mut run = lower(input.clone(), &cards).unwrap();
    let receipt = &run.receipt.components[0];
    let conductivity = receipt
        .property_receipts
        .iter()
        .find(|r| r.property == "thermal-conductivity")
        .unwrap();
    assert!(
        conductivity
            .query_point
            .contains(&("temperature".to_owned(), 300.0))
    );
    assert!(
        conductivity
            .query_point
            .contains(&("source-pressure-known".to_owned(), 0.0))
    );
    assert!(conductivity.axis_quantities.contains_key("temperature"));
    let reference = receipt
        .parameter_sources
        .iter()
        .find(|p| p.parameter == "thermal_conductivity.reference")
        .unwrap();
    assert!((reference.value - 13.46).abs() < 1e-12);
    advance(&mut run, 1.0);
    let field = run
        .system
        .state::<Vec<f64>>(run.node_map["fe_conduction.sample"])
        .unwrap();
    let peak = field.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    // Independent 45-node dense Picard solve, five dt = 0.2 s steps. Each
    // Kuhn tet adds rho*cp*V/4 per vertex and k(mean T)*V/h² on its three
    // orthogonal edges. All nodes stay on the first affine source segment.
    // Using the reference k = 13.46 throughout gives 294.846466682 K.
    assert!((peak - 294.851_315_104).abs() < 2e-5, "bar peak {peak} K");
    for name in ["thermal_conductivity", "thermal-conductivity"] {
        let mut marked = input.clone();
        marked.parts[0].materials[0].unknown.push(
            fs_scenario::assembly::UnknownProperty::Unknown {
                property: ParameterKey::new(name, Dims([1, 1, -3, -1, 0, 0])),
                bound: None,
            },
        );
        assert!(matches!(
            lower(marked, &cards),
            Err(LoweringError::UnknownPropertyDefaulted { property, .. }) if property == name
        ));
    }
}

#[test]
fn nbs_reference_point_conductivity_retains_the_aluminum_gallerys_held_coefficient() {
    let bytes =
        include_bytes!("../../../examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk");
    let pack = fs_matdb::NormalizedMaterialCardPack::from_bytes(bytes).unwrap();
    let (mut input, mut cards) = fixture(false);
    let material = &mut input.parts[0].materials[0];
    material.card = cards.insert_material(pack.card().clone());
    material.query_point = vec![(
        ParameterKey::new("T", TEMPERATURE),
        QtyAny::new(293.15, TEMPERATURE),
    )];
    for initial in [290.0, 305.0] {
        input.parts[0].initial.as_mut().unwrap().temperature =
            Some(QtyAny::new(initial, TEMPERATURE));
        let mut run = lower(input.clone(), &cards).unwrap();
        let receipt = &run.receipt.components[0];
        let held = receipt
            .parameter_sources
            .iter()
            .find(|p| p.parameter == "thermal_conductivity.held")
            .unwrap();
        assert_eq!(held.value, 218.0);
        let claim = receipt
            .property_receipts
            .iter()
            .find(|r| r.property == "thermal_conductivity")
            .unwrap();
        assert!(claim.query_point.contains(&("T".to_owned(), 293.15)));
        advance(&mut run, 0.2);
        assert!((mean(&run, 0) - initial).abs() < 1e-9);
    }

    // Extracting a held value still requires a supported material query.
    input.parts[0].materials[0].query_point[0].1 = QtyAny::new(300.0, TEMPERATURE);
    assert!(lower(input, &cards).is_err());
}
