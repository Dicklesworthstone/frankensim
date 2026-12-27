//! Integration test for `fs-system --features solid-slices` `Frame2d` part lowering
//! (`frankensim-rc-1109-root-3gc12.29.67`, shared with `.29.14`).

#![cfg(feature = "solid-slices")]
#![deny(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::NormalizedMaterialCardPack;
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::draft::{
    DraftAssembly, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource, DraftPartDecl,
    DraftPartKind, FidelityErrorBudget, FidelityPolicy, FidelityRung, Frame2dGenerator,
    Frame2dKinematics, Frame2dLoadDecl, Frame2dMemberDecl, Frame2dModeDecl, Frame2dSupportDecl,
    PhysicsDomain, StepPolicy, TimePlan, TimeScheme,
};
use fs_scenario::assembly::{MaterialRef, ParameterKey, ReferenceState};
use fs_scenario::{EntityCatalog, EntityDeclaration, Environment, FrameId, Scenario};
use fs_system::SolveConfig;
use fs_system::lowering::owners::register_owner_defaults;
use fs_system::lowering::{CardStore, LoweringRegistry, Observed};

const LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);
const AREA: Dims = Dims([2, 0, 0, 0, 0, 0]);
const INERTIA_L4: Dims = Dims([4, 0, 0, 0, 0, 0]);
const FORCE: Dims = Dims([1, 1, -2, 0, 0, 0]);
const TORQUE: Dims = Dims([2, 1, -2, 0, 0, 0]);
const PRESSURE: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const TIME: Dims = Dims([0, 0, 1, 0, 0, 0]);
const FREQ: Dims = Dims([0, 0, -1, 0, 0, 0]);

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn frame2d_two_bar_truss_lowers_with_real_steel_card_and_matches_analytic_stress() {
    let pack_path = repo_root().join("examples/assemblies/packs/steel-a36-onlinemetals-reference.fsmcdpk");
    let bytes = fs::read(&pack_path).expect("read steel-a36 pack");
    let pack = NormalizedMaterialCardPack::from_bytes(&bytes).expect("decode steel-a36 pack");
    let mut cards = CardStore::new();
    let steel_hash = pack.card().content_hash();
    cards.insert_material(pack.card().clone());

    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("two-bar-truss"))
        .expect("assembly entity");
    let truss_entity = catalog
        .declare(EntityDeclaration::part(root, "truss"))
        .expect("part entity");

    // Symmetric two-bar truss: supports at (0, 0) and (0, 1m), loaded node at (1m, 0.5m).
    // Both bars have length L = sqrt(1^2 + 0.5^2) = sqrt(1.25) m, sin(theta) = 0.5 / L.
    // Under downward load Fy = -100 kN, exact pin-truss bar axial force is |N| = P / (2 sin theta) = P * L.
    let area_m2 = 1.0e-3;
    // Tiny flexural inertia so rigid-joint secondary bending is negligible vs primary axial load.
    let inertia_m4 = 1.0e-9;
    let load_y_n = -100_000.0;
    let allow_pa = 250.0e6;

    let query_point = vec![
        (ParameterKey::new("engineering_reference_model", Dims::NONE), QtyAny::dimensionless(1.0)),
        (ParameterKey::new("source_specimens_matched", Dims::NONE), QtyAny::dimensionless(0.0)),
        (ParameterKey::new("source_hot_rolled", Dims::NONE), QtyAny::dimensionless(1.0)),
        (ParameterKey::new("source_test_temperature_known", Dims::NONE), QtyAny::dimensionless(0.0)),
        (ParameterKey::new("source_test_method_known", Dims::NONE), QtyAny::dimensionless(0.0)),
    ];

    let part = DraftPartDecl {
        name: "truss".to_owned(),
        entity: truss_entity,
        kind: DraftPartKind::Frame2d,
        geometry: DraftGeometrySource::Frame2d(Frame2dGenerator {
            nodes: vec![
                [QtyAny::new(0.0, LENGTH), QtyAny::new(0.0, LENGTH)],
                [QtyAny::new(0.0, LENGTH), QtyAny::new(1.0, LENGTH)],
                [QtyAny::new(1.0, LENGTH), QtyAny::new(0.5, LENGTH)],
            ],
            members: vec![
                Frame2dMemberDecl {
                    node_i: 0,
                    node_j: 2,
                    area: QtyAny::new(area_m2, AREA),
                    inertia: QtyAny::new(inertia_m4, INERTIA_L4),
                    outer_fiber: QtyAny::new(0.0, LENGTH),
                },
                Frame2dMemberDecl {
                    node_i: 1,
                    node_j: 2,
                    area: QtyAny::new(area_m2, AREA),
                    inertia: QtyAny::new(inertia_m4, INERTIA_L4),
                    outer_fiber: QtyAny::new(0.0, LENGTH),
                },
            ],
            supports: vec![
                Frame2dSupportDecl {
                    node: 0,
                    fixed: [true, true, false],
                },
                Frame2dSupportDecl {
                    node: 1,
                    fixed: [true, true, false],
                },
            ],
            loads: vec![Frame2dLoadDecl {
                node: 2,
                fx: QtyAny::new(0.0, FORCE),
                fy: QtyAny::new(load_y_n, FORCE),
                mz: QtyAny::new(0.0, TORQUE),
            }],
            nodal_masses: Vec::new(),
            allowable_stress: Some(QtyAny::new(allow_pa, PRESSURE)),
            kinematics: Frame2dKinematics::Linear,
            mode: Frame2dModeDecl::Static { load_steps: 1 },
        }),
        materials: vec![MaterialRef {
            card: steel_hash,
            query_point,
            frame: FrameId(0),
            layer: None,
            unknown: Vec::new(),
        }],
        physics: BTreeSet::from([PhysicsDomain::Mechanics]),
        fidelity: FidelityPolicy {
            rungs: vec![FidelityRung::FiniteElement {
                order: 1,
                h_target: QtyAny::new(1.0, LENGTH),
            }],
            error_budget: FidelityErrorBudget {
                relative_tol: 1.0e-3,
                absolute_tol: QtyAny::dimensionless(1.0e-6),
                max_work_units: Some(1_000_000),
            },
        },
        uncertainty: Vec::new(),
        initial: None,
        nuclear_data: None,
        gravcomp: None,
    };

    let scenario = Scenario::new("two-bar-truss", 2967, Environment::earth_lab());
    let draft = DraftAssembly::admit(
        DraftAssemblyInput {
            name: "two-bar-truss".to_owned(),
            catalog,
            root,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            parts: vec![part],
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            interfaces: Vec::new(),
            sources: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
            time_plan: TimePlan {
                horizon: QtyAny::new(1.0, TIME),
                step_policy: StepPolicy::Fixed {
                    dt: QtyAny::new(1.0, TIME),
                },
                default_sample_rate: QtyAny::new(1.0, FREQ),
                scheme: TimeScheme::Implicit,
            },
        },
        &scenario,
    )
    .expect("admit Frame2d draft");

    let mut reg = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut reg);
    let mut lowered = reg.lower(&draft, &cards).expect("lower Frame2d draft");
    lowered.system.set_config(SolveConfig::default());

    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 2967,
                kernel_id: 2967,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        lowered
            .system
            .step(1.0, &cx)
            .expect("step lowered Frame2d system");
    });

    let obs = (lowered.observers.get(&truss_entity).expect("observer"))(&lowered.system)
        .expect("Observed::Frame2d");
    let Observed::Frame2d {
        max_axial_stress_pa,
        max_stress_ratio,
        max_displacement_m,
        strain_energy_j,
        ..
    } = obs
    else {
        panic!("expected Observed::Frame2d, got {obs:?}");
    };

    let len = 1.0_f64.hypot(0.5);
    let expected_force = load_y_n.abs() * len;
    let expected_stress = expected_force / area_m2;
    assert!(
        (max_axial_stress_pa - expected_stress).abs() <= 1.0e-3 * expected_stress,
        "axial stress {max_axial_stress_pa:.3e} Pa vs analytic {expected_stress:.3e} Pa"
    );
    assert!(
        (max_stress_ratio - expected_stress / allow_pa).abs() <= 1.0e-3,
        "stress ratio {max_stress_ratio:.6} vs expected {:.6}",
        expected_stress / allow_pa
    );
    assert!(max_displacement_m > 0.0 && strain_energy_j > 0.0);
}
