//! End-to-end lowering, stepping, `Observed::Body` readout, legacy-assembly
//! preservation, and `System::snapshot` / `resume` bitwise continuation tests
//! for `owners.mbd.articulated-tree` (`ArticulatedTreeComponent`).

#![cfg(feature = "slices")]
#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::f64::consts::PI;
use std::path::Path;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::ContentHash;
use fs_blake3::identity::CanonicalLimits;
use fs_exec::solver::SolverStateV2;
use fs_exec::solver::snapshot_v2::{
    ExpectedResumeContextV2, PausedSnapshotBoundaryV2, SnapshotAlgorithmIdV2,
    SnapshotBudgetStateIdV2, SnapshotDeterminismV2, SnapshotExecutionFingerprintIdV2,
    SnapshotLimitsV2, SnapshotPauseRequestIdV2, SnapshotProvenanceIdV2, SnapshotRngCounterIdV2,
};
use fs_exec::{Budget, CancelGate, Cx, DrainTracker, ExecMode, RunId, StreamKey};
use fs_matdb::NormalizedMaterialCardPack;
use fs_mbd::component::articulated::ArticulatedTreeState;
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::draft::{
    DraftAssembly, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource, DraftInitialState,
    DraftPartDecl, DraftPartKind, FidelityErrorBudget, FidelityPolicy, FidelityRung, JointDecl,
    JointKind, JointLimits, PhysicsDomain, PrimitiveShape, SourceDecl, SourceTarget, StepPolicy,
    TimeHistory, TimePlan, TimeScheme,
};
use fs_scenario::assembly::{MaterialRef, ParameterKey, ReferenceState};
use fs_scenario::{EntityCatalog, EntityDeclaration, EntityId, FrameId, Scenario};
use fs_system::lowering::owners::{mbd, register_owner_defaults};
use fs_system::lowering::{CardStore, LoweredSystem, LoweringRegistry, Observed};
use fs_system::{System, SystemImage};

const LEN: Dims = Dims([1, 0, 0, 0, 0, 0]);
const VEL: Dims = Dims([1, 0, -1, 0, 0, 0]);
const OMG: Dims = Dims([0, 0, -1, 0, 0, 0]);
const SEC: Dims = Dims([0, 0, 1, 0, 0, 0]);
const TEMP: Dims = Dims([0, 0, 0, 1, 0, 0]);
const TORQUE: Dims = Dims([2, 1, -2, 0, 0, 0]);
const TORSIONAL_DAMP: Dims = Dims([2, 1, -1, 0, 0, 0]);
const LIN_STIFF: Dims = Dims([0, 1, -2, 0, 0, 0]);

fn load_steel_card() -> (CardStore, ContentHash) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk");
    let bytes = std::fs::read(&path).expect("read steel material pack");
    let pack = NormalizedMaterialCardPack::from_bytes(&bytes).expect("parse steel pack");
    let mut cards = CardStore::new();
    let hash = cards.insert_material(pack.card().clone());
    (cards, hash)
}

fn with_cx<T>(seed: u64, f: impl FnOnce(&Cx<'_>) -> T) -> T {
    let pool = ArenaPool::new(ArenaConfig::default());
    let gate = CancelGate::new_clock_free();
    let key = StreamKey {
        seed,
        kernel_id: 17,
        tile: 0,
        iteration: 0,
    };
    pool.scope(|arena| {
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        f(&cx)
    })
}

fn ry_quat(theta: f64) -> [f64; 4] {
    let half = 0.5 * theta;
    [half.cos(), 0.0, half.sin(), 0.0]
}

fn make_link_part(
    name: &str,
    entity: EntityId,
    shape: PrimitiveShape,
    steel: ContentHash,
    pos: [f64; 3],
    quat: [f64; 4],
) -> DraftPartDecl {
    let q = QtyAny::new;
    DraftPartDecl {
        name: name.to_owned(),
        entity,
        kind: DraftPartKind::RigidBody,
        geometry: DraftGeometrySource::Primitive(shape),
        materials: vec![MaterialRef {
            card: steel,
            query_point: vec![(ParameterKey::new("T", TEMP), q(293.15, TEMP))],
            frame: FrameId(0),
            layer: None,
            unknown: vec![],
        }],
        physics: BTreeSet::from([PhysicsDomain::Mechanics]),
        fidelity: FidelityPolicy {
            rungs: vec![FidelityRung::Lumped],
            error_budget: FidelityErrorBudget {
                relative_tol: 1.0e-6,
                absolute_tol: QtyAny::dimensionless(1.0e-12),
                max_work_units: Some(1_000_000),
            },
        },
        uncertainty: vec![],
        initial: Some(DraftInitialState {
            position: pos.map(|v| q(v, LEN)),
            orientation: quat,
            linear_velocity: [0.0; 3].map(|v| q(v, VEL)),
            angular_velocity: [0.0; 3].map(|v| q(v, OMG)),
            temperature: None,
            fission_power: None,
        }),
        nuclear_data: None,
    }
}

fn lower_double_pendulum(with_shoulder_torque: Option<f64>) -> (LoweredSystem, EntityId, EntityId) {
    let (cards, steel) = load_steel_card();
    let mut cat = EntityCatalog::new();
    let root = cat.declare(EntityDeclaration::assembly("dp")).unwrap();
    let e1 = cat
        .declare(EntityDeclaration::part(root, "link_1"))
        .unwrap();
    let e2 = cat
        .declare(EntityDeclaration::part(root, "link_2"))
        .unwrap();

    let (q1, q2) = (0.6_f64, -0.4_f64);
    let q12 = q1 + q2;
    let (l1, l2) = (0.50_f64, 0.40_f64);
    let p1 = [-0.5 * l1 * q1.sin(), 0.0, -0.5 * l1 * q1.cos()];
    let p2 = [
        -l1 * q1.sin() - 0.5 * l2 * q12.sin(),
        0.0,
        -l1 * q1.cos() - 0.5 * l2 * q12.cos(),
    ];
    let q = QtyAny::new;
    let parts = vec![
        make_link_part(
            "link_1",
            e1,
            PrimitiveShape::Box {
                lx: q(0.02, LEN),
                ly: q(0.02, LEN),
                lz: q(l1, LEN),
            },
            steel,
            p1,
            ry_quat(q1),
        ),
        make_link_part(
            "link_2",
            e2,
            PrimitiveShape::Box {
                lx: q(0.02, LEN),
                ly: q(0.02, LEN),
                lz: q(l2, LEN),
            },
            steel,
            p2,
            ry_quat(q12),
        ),
    ];
    let joints = vec![
        JointDecl {
            name: "shoulder".to_owned(),
            parent: root,
            child: e1,
            frame: FrameId(0),
            kind: JointKind::Revolute,
            axis: [0.0, 1.0, 0.0],
            pitch: None,
            limits: None,
            damping: None,
            stiffness: None,
            spring: None,
            rest: None,
        },
        JointDecl {
            name: "elbow".to_owned(),
            parent: e1,
            child: e2,
            frame: FrameId(0),
            kind: JointKind::Revolute,
            axis: [0.0, 1.0, 0.0],
            pitch: None,
            limits: None,
            damping: None,
            stiffness: None,
            spring: None,
            rest: None,
        },
    ];
    let sources = with_shoulder_torque
        .map(|tau| SourceDecl {
            name: "drive".to_owned(),
            target: SourceTarget::Port {
                entity: e1,
                port: "torque".to_owned(),
            },
            history: TimeHistory::Constant(q(tau, TORQUE)),
        })
        .into_iter()
        .collect();

    let env = DraftEnvironment::earth_lab_air();
    let scenario = Scenario::new("dp", 0x1701, env.base.clone());
    let inp = DraftAssemblyInput {
        name: "double_pendulum".to_owned(),
        root,
        catalog: cat,
        reference_state: Some(ReferenceState::Assembled),
        environment: env,
        time_plan: TimePlan {
            horizon: q(0.1, SEC),
            step_policy: StepPolicy::Fixed { dt: q(5.0e-4, SEC) },
            default_sample_rate: q(200.0, OMG),
            scheme: TimeScheme::Explicit,
        },
        parts,
        joints,
        gear_meshes: vec![],
        interfaces: vec![],
        sources,
        controllers: vec![],
        probes: vec![],
    };
    let draft = DraftAssembly::admit(inp, &scenario).expect("double_pendulum draft admits");
    let mut reg = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut reg);
    let lowered = reg.lower(&draft, &cards).expect("double_pendulum lowers");
    (lowered, e1, e2)
}

fn snapshot_limits() -> SnapshotLimitsV2 {
    SnapshotLimitsV2::new(
        1 << 22,
        4096,
        CanonicalLimits::new(16_384, 4096, 32, 32, 64),
        1 << 16,
        1 << 22,
        4096,
    )
}

fn seal_system(
    system: &System,
    limits: SnapshotLimitsV2,
) -> fs_exec::solver::snapshot_v2::SealedSnapshotV2 {
    let gate = CancelGate::new_clock_free();
    let tracker = DrainTracker::new(RunId(17), &gate);
    let worker = tracker.register_worker().unwrap();
    gate.request();
    drop(worker);
    let paused = PausedSnapshotBoundaryV2::from_drain_report(
        tracker.finalize().unwrap(),
        SnapshotPauseRequestIdV2::from_bytes([0x17; 32]),
        1,
    );
    let context = ExpectedResumeContextV2::for_paused_state::<SystemImage>(
        SnapshotAlgorithmIdV2::from_bytes([0x27; 32]),
        1,
        system.problem_id(),
        SnapshotRngCounterIdV2::from_bytes([0; 32]),
        SnapshotDeterminismV2::Deterministic,
        SnapshotExecutionFingerprintIdV2::from_bytes([0x37; 32]),
        SnapshotBudgetStateIdV2::from_bytes([0x47; 32]),
        SnapshotProvenanceIdV2::from_bytes([0x57; 32]),
        paused,
    );
    system
        .snapshot(&context, limits, || false)
        .expect("snapshot")
}

#[test]
fn double_pendulum_lowers_steps_observes_and_resumes_bitwise() {
    let (mut lowered, e1, e2) = lower_double_pendulum(None);
    assert!(
        lowered
            .receipt
            .components
            .iter()
            .all(|c| c.fidelity_rationale.contains(mbd::ARTICULATED_TREE_GROUP)),
        "both pendulum links must be lowered by owners.mbd.articulated-tree"
    );
    assert_eq!(lowered.receipt.joints.len(), 2);
    let node = *lowered
        .node_map
        .get("articulated-tree.link_1")
        .expect("single ArticulatedTreeComponent node");

    let init = lowered
        .system
        .state::<ArticulatedTreeState>(node)
        .expect("state type matches");
    assert!((init.qpos[0] - 0.6).abs() <= 1.0e-14);
    assert!((init.qpos[1] - (-0.4)).abs() <= 1.0e-14);

    // Advance 40 steps, snapshot, continue 40 more, and compare against a fresh resumed system.
    let limits = snapshot_limits();
    let dt = 5.0e-4;
    let (sealed, final_qpos_bits, final_qvel_bits) = with_cx(1701, |cx| {
        for _ in 0..40 {
            lowered.system.step(dt, cx).expect("pre-snapshot step");
        }
        // Observer returns real nonzero emergent angular velocity under gravity (-Z).
        let obs1 = (lowered.observers.get(&e1).expect("link_1 observer"))(&lowered.system)
            .expect("Observed::Body");
        let obs2 = (lowered.observers.get(&e2).expect("link_2 observer"))(&lowered.system)
            .expect("Observed::Body");
        match (obs1, obs2) {
            (
                Observed::Body {
                    angular_velocity_rad_s: w1,
                    ..
                },
                Observed::Body {
                    velocity_m_s: v2, ..
                },
            ) => {
                assert!(
                    w1[1].abs() > 1.0e-2,
                    "gravity must accelerate link_1: {w1:?}"
                );
                assert!(v2[0].abs() > 1.0e-3, "gravity must swing link_2: {v2:?}");
            }
            other => panic!("expected Observed::Body, got {other:?}"),
        }

        let sealed = seal_system(&lowered.system, limits);
        for _ in 0..40 {
            lowered.system.step(dt, cx).expect("post-snapshot step");
        }
        let end = lowered
            .system
            .state::<ArticulatedTreeState>(node)
            .expect("end state");
        (
            sealed,
            end.qpos
                .iter()
                .copied()
                .map(f64::to_bits)
                .collect::<Vec<_>>(),
            end.qvel
                .iter()
                .copied()
                .map(f64::to_bits)
                .collect::<Vec<_>>(),
        )
    });

    let opened =
        SystemImage::unseal_v2_expected(sealed.bytes(), &sealed.expectation(), limits, || false)
            .expect("unseal snapshot");

    let (mut resumed, _, _) = lower_double_pendulum(None);
    let resumed_node = *resumed
        .node_map
        .get("articulated-tree.link_1")
        .expect("resumed node");
    resumed.system.resume(&opened).expect("resume succeeds");
    assert_eq!(seal_system(&resumed.system, limits).bytes(), sealed.bytes());

    with_cx(1702, |cx| {
        for _ in 0..40 {
            resumed.system.step(dt, cx).expect("resumed step");
        }
    });
    let r_end = resumed
        .system
        .state::<ArticulatedTreeState>(resumed_node)
        .expect("resumed end state");
    assert_eq!(
        r_end
            .qpos
            .iter()
            .copied()
            .map(f64::to_bits)
            .collect::<Vec<_>>(),
        final_qpos_bits,
        "snapshot/resume qpos continuation must be bitwise identical"
    );
    assert_eq!(
        r_end
            .qvel
            .iter()
            .copied()
            .map(f64::to_bits)
            .collect::<Vec<_>>(),
        final_qvel_bits,
        "snapshot/resume qvel continuation must be bitwise identical"
    );

    // Driven shoulder torque source (15.0 N*m > 6.10 N*m gravitational pull)
    // lowers and drives positive angular acceleration.
    let (mut driven, _, _) = lower_double_pendulum(Some(15.0));
    let d_node = *driven.node_map.get("articulated-tree.link_1").unwrap();
    with_cx(1703, |cx| {
        for _ in 0..20 {
            driven.system.step(dt, cx).expect("driven step");
        }
    });
    let d_st = driven.system.state::<ArticulatedTreeState>(d_node).unwrap();
    assert!(
        d_st.qvel[0] > 0.0,
        "positive shoulder torque must drive +q1"
    );
}

#[test]
fn articulated_arm_7dof_with_damping_and_limits_lowers_and_enforces_stop() {
    let (cards, steel) = load_steel_card();
    let mut cat = EntityCatalog::new();
    let root = cat.declare(EntityDeclaration::assembly("arm7")).unwrap();
    let specs = [
        (
            "base_yaw",
            0.045,
            0.16,
            [0.0, 0.0, 1.0],
            0.0,
            (-2.8, 2.8),
            0.8,
        ),
        (
            "shoulder_pitch",
            0.040,
            0.22,
            [0.0, 1.0, 0.0],
            0.4,
            (-0.45, 0.45),
            1.2,
        ),
        (
            "upper_roll",
            0.036,
            0.24,
            [0.0, 0.0, 1.0],
            0.0,
            (-2.8, 2.8),
            0.6,
        ),
        (
            "elbow_pitch",
            0.032,
            0.22,
            [0.0, 1.0, 0.0],
            0.5,
            (-2.1, 2.1),
            0.8,
        ),
        (
            "forearm_roll",
            0.028,
            0.20,
            [0.0, 0.0, 1.0],
            0.0,
            (-2.8, 2.8),
            0.4,
        ),
        (
            "wrist_pitch",
            0.024,
            0.14,
            [0.0, 1.0, 0.0],
            0.0,
            (-1.8, 1.8),
            0.3,
        ),
        (
            "wrist_yaw",
            0.020,
            0.10,
            [0.0, 0.0, 1.0],
            0.0,
            (-3.0, 3.0),
            0.2,
        ),
    ];
    let q = QtyAny::new;
    let mut parts = Vec::with_capacity(7);
    let mut joints = Vec::with_capacity(7);
    let mut parent = root;
    let (mut px, mut pz, mut theta) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (idx, (name, radius, height, axis, q_init, (lo, hi), damp)) in specs.into_iter().enumerate()
    {
        let ent = cat.declare(EntityDeclaration::part(root, name)).unwrap();
        if axis[1] != 0.0 {
            theta += q_init;
        }
        let cx = px + 0.5 * height * theta.sin();
        let cz = pz + 0.5 * height * theta.cos();
        parts.push(make_link_part(
            name,
            ent,
            PrimitiveShape::Cylinder {
                radius: q(radius, LEN),
                height: q(height, LEN),
            },
            steel,
            [cx, 0.0, cz],
            ry_quat(theta),
        ));
        joints.push(JointDecl {
            name: format!("j{idx}_{name}"),
            parent,
            child: ent,
            frame: FrameId(0),
            kind: JointKind::Revolute,
            axis,
            pitch: None,
            limits: Some(JointLimits {
                lower: QtyAny::dimensionless(lo),
                upper: QtyAny::dimensionless(hi),
            }),
            damping: Some(q(damp, TORSIONAL_DAMP)),
            stiffness: None,
            spring: None,
            rest: None,
        });
        px += height * theta.sin();
        pz += height * theta.cos();
        parent = ent;
    }

    let env = DraftEnvironment::earth_lab_air();
    let scenario = Scenario::new("arm7", 0x1707, env.base.clone());
    let inp = DraftAssemblyInput {
        name: "articulated_arm_7dof".to_owned(),
        root,
        catalog: cat,
        reference_state: Some(ReferenceState::Assembled),
        environment: env,
        time_plan: TimePlan {
            horizon: q(0.15, SEC),
            step_policy: StepPolicy::Fixed { dt: q(5.0e-4, SEC) },
            default_sample_rate: q(200.0, OMG),
            scheme: TimeScheme::Explicit,
        },
        parts,
        joints,
        gear_meshes: vec![],
        interfaces: vec![],
        sources: vec![],
        controllers: vec![],
        probes: vec![],
    };
    let draft = DraftAssembly::admit(inp, &scenario).expect("arm7 draft admits");
    let mut reg = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut reg);
    let mut lowered = reg.lower(&draft, &cards).expect("arm7 lowers");
    assert_eq!(lowered.receipt.components.len(), 7);
    assert_eq!(lowered.receipt.joints.len(), 7);
    let node = *lowered
        .node_map
        .get("articulated-tree.base_yaw")
        .expect("single 7-DOF articulated node");

    with_cx(1707, |cx| {
        for _ in 0..200 {
            lowered.system.step(5.0e-4, cx).expect("arm7 step");
        }
    });
    let st = lowered.system.state::<ArticulatedTreeState>(node).unwrap();
    assert_eq!(st.qpos.len(), 7);
    assert_eq!(st.qvel.len(), 7);
    // Shoulder pitch started at 0.4 rad with tight unilateral stop at +0.45 rad;
    // elastic stop cushion (`k_lim = 10_000 N*m/rad`) keeps peak dynamic bounce
    // well below free-fall droop (`~0.481 rad` peak vs `> 0.65 rad` unstopped).
    assert!(
        st.qpos[1] < 0.52,
        "shoulder_pitch limit stop should restrain droop: q2 = {}",
        st.qpos[1]
    );
    // All 7 links remain finite with well-defined steel density (> 0).
    let mass_0 = lowered.receipt.components[0]
        .parameter_sources
        .iter()
        .find(|p| p.parameter == "mass")
        .expect("mass provenance")
        .value;
    let expected_vol_0 = PI * 0.045 * 0.045 * 0.16;
    assert!((mass_0 / expected_vol_0 - 7800.0).abs() <= 50.0);
}

#[test]
fn legacy_prismatic_chain_is_not_hijacked_by_articulated_tree() {
    let (cards, steel) = load_steel_card();
    let mut cat = EntityCatalog::new();
    let root = cat.declare(EntityDeclaration::assembly("chain")).unwrap();
    let inner = cat.declare(EntityDeclaration::part(root, "inner")).unwrap();
    let outer = cat.declare(EntityDeclaration::part(root, "outer")).unwrap();
    let q = QtyAny::new;
    let bx = PrimitiveShape::Box {
        lx: q(0.05, LEN),
        ly: q(0.05, LEN),
        lz: q(0.05, LEN),
    };
    let parts = vec![
        make_link_part(
            "inner",
            inner,
            bx.clone(),
            steel,
            [0.1, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ),
        make_link_part(
            "outer",
            outer,
            bx,
            steel,
            [0.2, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ),
    ];
    let joints = vec![
        JointDecl {
            name: "ground_link".to_owned(),
            parent: root,
            child: inner,
            frame: FrameId(0),
            kind: JointKind::Prismatic,
            axis: [1.0, 0.0, 0.0],
            pitch: None,
            limits: None,
            damping: None,
            stiffness: Some(q(100.0, LIN_STIFF)),
            spring: None,
            rest: None,
        },
        JointDecl {
            name: "middle_link".to_owned(),
            parent: inner,
            child: outer,
            frame: FrameId(0),
            kind: JointKind::Prismatic,
            axis: [1.0, 0.0, 0.0],
            pitch: None,
            limits: None,
            damping: None,
            stiffness: Some(q(100.0, LIN_STIFF)),
            spring: None,
            rest: None,
        },
    ];
    let env = DraftEnvironment::earth_lab_air();
    let scenario = Scenario::new("chain", 1, env.base.clone());
    let inp = DraftAssemblyInput {
        name: "two_mass_chain_guard".to_owned(),
        root,
        catalog: cat,
        reference_state: Some(ReferenceState::Assembled),
        environment: env,
        time_plan: TimePlan {
            horizon: q(0.05, SEC),
            step_policy: StepPolicy::Fixed { dt: q(1.0e-3, SEC) },
            default_sample_rate: q(100.0, OMG),
            scheme: TimeScheme::Explicit,
        },
        parts,
        joints,
        gear_meshes: vec![],
        interfaces: vec![],
        sources: vec![],
        controllers: vec![],
        probes: vec![],
    };
    let draft = DraftAssembly::admit(inp, &scenario).expect("chain admits");
    let mut reg = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut reg);
    let lowered = reg
        .lower(&draft, &cards)
        .expect("chain lowers via legacy path");
    assert!(
        !lowered
            .node_map
            .keys()
            .any(|k| k.starts_with("articulated-tree.")),
        "pure prismatic chain must stay on legacy lumped owner, got {:?}",
        lowered.node_map.keys().collect::<Vec<_>>()
    );
}

/// Coincident cube centroids make the rotational two-body oracle independent
/// of parallel-axis terms. Both bodies share a rotated frame and a world boost.
fn free_tree_input(
    appendage: bool,
    gravity: [f64; 3],
) -> (DraftAssemblyInput, CardStore, EntityId, Option<EntityId>) {
    let (cards, steel) = load_steel_card();
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("floating"))
        .unwrap();
    let body = catalog
        .declare(EntityDeclaration::part(root, "body"))
        .unwrap();
    let child = appendage.then(|| {
        catalog
            .declare(EntityDeclaration::part(root, "wheel"))
            .unwrap()
    });
    let q = QtyAny::new;
    let mut parts = Vec::new();
    let mut joints = Vec::new();
    for (entity, name, side, parent, kind, axis) in
        std::iter::once((body, "body", 0.2, root, JointKind::Free, [0.0; 3])).chain(child.map(
            |entity| {
                (
                    entity,
                    "wheel",
                    0.1,
                    body,
                    JointKind::Revolute,
                    [1.0, 0.0, 0.0],
                )
            },
        ))
    {
        let mut part = make_link_part(
            name,
            entity,
            PrimitiveShape::Box {
                lx: q(side, LEN),
                ly: q(side, LEN),
                lz: q(side, LEN),
            },
            steel,
            [0.5, -0.3, 1.2],
            ry_quat(0.5 * PI),
        );
        part.initial.as_mut().unwrap().linear_velocity = [0.4, -0.2, 0.1].map(|v| q(v, VEL));
        parts.push(part);
        joints.push(JointDecl {
            name: format!("{name}_joint"),
            parent,
            child: entity,
            frame: FrameId(0),
            kind,
            axis,
            pitch: None,
            limits: None,
            damping: None,
            stiffness: None,
            spring: None,
            rest: None,
        });
    }
    let mut environment = DraftEnvironment::earth_lab_air();
    environment.base.gravity = gravity.map(|g| q(g, Dims([1, 0, -2, 0, 0, 0])));
    (
        DraftAssemblyInput {
            name: "floating".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Assembled),
            environment,
            time_plan: TimePlan {
                horizon: q(0.2, SEC),
                step_policy: StepPolicy::Fixed { dt: q(1.0e-3, SEC) },
                default_sample_rate: q(100.0, OMG),
                scheme: TimeScheme::Explicit,
            },
            parts,
            joints,
            gear_meshes: vec![],
            interfaces: vec![],
            sources: vec![],
            controllers: vec![],
            probes: vec![],
        },
        cards,
        body,
        child,
    )
}

fn lower_free_tree(input: DraftAssemblyInput, cards: &CardStore) -> LoweredSystem {
    let scenario = Scenario::new("floating", 1720, input.environment.base.clone());
    let draft = DraftAssembly::admit(input, &scenario).expect("free tree admits");
    let mut registry = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut registry);
    registry.lower(&draft, cards).expect("free tree lowers")
}

fn lowered_mass(lowered: &LoweredSystem, part: &str) -> f64 {
    lowered
        .receipt
        .components
        .iter()
        .find(|c| c.part_name == part)
        .unwrap()
        .parameter_sources
        .iter()
        .find(|p| p.parameter == "mass")
        .unwrap()
        .value
}

fn observed_body(lowered: &LoweredSystem, entity: EntityId) -> ([f64; 3], [f64; 3]) {
    match (lowered.observers.get(&entity).unwrap())(&lowered.system).unwrap() {
        Observed::Body {
            velocity_m_s,
            angular_velocity_rad_s,
        } => (velocity_m_s, angular_velocity_rad_s),
        other => panic!("expected body, got {other:?}"),
    }
}

#[test]
fn free_root_follows_gravity_and_body_frame_force() {
    let gravity = [0.0, 0.0, -9.80665];
    let (mut input, cards, body, _) = free_tree_input(false, gravity);
    // Both declared histories act in the co-rotating body x direction, which
    // the initial +90-degree y rotation maps to world -z. They must add.
    for (name, value) in [("first_force", 1.25), ("second_force", 0.75)] {
        input.sources.push(SourceDecl {
            name: name.to_owned(),
            target: SourceTarget::Port {
                entity: body,
                port: "body_force_x".to_owned(),
            },
            history: TimeHistory::Constant(QtyAny::new(value, Dims([1, 1, -2, 0, 0, 0]))),
        });
    }
    let mut lowered = lower_free_tree(input, &cards);
    let node = lowered.node_map["articulated-tree.body"];
    assert_eq!(lowered.receipt.components.len(), 1);
    assert_eq!(lowered.receipt.joints.len(), 1);
    assert_eq!(lowered.receipt.sources.len(), 2);
    assert!(
        lowered
            .part_ports
            .contains_key(&(body, "body_force".to_owned()))
    );
    assert!(
        lowered
            .part_ports
            .contains_key(&(body, "body_torque".to_owned()))
    );
    assert!(
        !lowered
            .part_ports
            .contains_key(&(body, "effort".to_owned()))
    );
    let acceleration = [0.0, 0.0, gravity[2] - 2.0 / lowered_mass(&lowered, "body")];
    with_cx(1720, |cx| {
        for _ in 0..40 {
            lowered.system.step(1.0e-3, cx).expect("free body step");
        }
    });
    let t = lowered.system.time_s();
    let st = lowered.system.state::<ArticulatedTreeState>(node).unwrap();
    assert_eq!((st.qpos.len(), st.qvel.len()), (7, 6));
    let (velocity, angular) = observed_body(&lowered, body);
    for axis in 0..3 {
        let v0 = [0.4, -0.2, 0.1][axis];
        let x0 = [0.5, -0.3, 1.2][axis];
        assert!((velocity[axis] - (v0 + acceleration[axis] * t)).abs() < 2.0e-10);
        assert!((st.qpos[axis] - (x0 + v0 * t + 0.5 * acceleration[axis] * t * t)).abs() < 2.0e-10);
        assert!(angular[axis].abs() < 2.0e-12);
    }
    // A source force is genuine boundary work, while gravity is stored
    // potential energy in the existing owner. There is no invented source.
    let dz = st.qpos[2] - 1.2;
    assert!((lowered.system.ledger().boundary_energy_in_j() + 2.0 * dz).abs() < 2.0e-9);
    assert!(lowered.system.ledger().energy_residual_j().abs() < 2.0e-9);
}

#[test]
fn free_root_reacts_to_internal_joint_torque_and_resumes() {
    let make = || {
        let (mut input, cards, body, child) = free_tree_input(true, [0.0; 3]);
        let child = child.unwrap();
        input.sources.push(SourceDecl {
            name: "internal_motor".to_owned(),
            target: SourceTarget::Port {
                entity: child,
                port: "torque".to_owned(),
            },
            history: TimeHistory::Constant(QtyAny::new(0.4, TORQUE)),
        });
        (lower_free_tree(input, &cards), body, child)
    };
    let (mut lowered, body, child) = make();
    let node = lowered.node_map["articulated-tree.body"];
    let i0 = lowered_mass(&lowered, "body") * 0.2 * 0.2 / 6.0;
    let i1 = lowered_mass(&lowered, "wheel") * 0.1 * 0.1 / 6.0;
    assert_eq!(lowered.entity_nodes[&body], lowered.entity_nodes[&child]);
    assert!(
        lowered
            .part_ports
            .contains_key(&(child, "effort".to_owned()))
    );
    assert!(
        lowered
            .part_ports
            .contains_key(&(child, "body_torque".to_owned()))
    );
    with_cx(1721, |cx| {
        for _ in 0..50 {
            lowered
                .system
                .step(1.0e-3, cx)
                .expect("internal torque step");
        }
    });
    let t = lowered.system.time_s();
    let (v0, w0) = observed_body(&lowered, body);
    let (v1, w1) = observed_body(&lowered, child);
    let st = lowered.system.state::<ArticulatedTreeState>(node).unwrap();
    assert_eq!((st.qpos.len(), st.qvel.len()), (8, 7));
    // R_y(pi/2) maps the common body z joint axis to world +x.
    assert!((w0[0] + 0.4 * t / i0).abs() < 2.0e-9);
    assert!((w1[0] - 0.4 * t / i1).abs() < 2.0e-9);
    assert!((i0 * w0[0] + i1 * w1[0]).abs() < 2.0e-10);
    for axis in 0..3 {
        let boost = [0.4, -0.2, 0.1][axis];
        assert!((v0[axis] - boost).abs() < 2.0e-10);
        assert!((v1[axis] - boost).abs() < 2.0e-10);
        if axis != 0 {
            assert!(w0[axis].abs() < 2.0e-10);
            assert!(w1[axis].abs() < 2.0e-10);
        }
    }
    let relative_rate = 0.4 * t * (1.0 / i0 + 1.0 / i1);
    assert!((st.qvel[6] - relative_rate).abs() < 2.0e-9);
    assert!((st.qpos[7] - 0.5 * relative_rate * t).abs() < 2.0e-10);
    let work = 0.4 * st.qpos[7];
    assert!((lowered.system.ledger().boundary_energy_in_j() - work).abs() < 2.0e-10);
    assert!((lowered.system.ledger().stored_change_j() - work).abs() < 2.0e-10);

    let limits = snapshot_limits();
    let sealed = seal_system(&lowered.system, limits);
    let image =
        SystemImage::unseal_v2_expected(sealed.bytes(), &sealed.expectation(), limits, || false)
            .unwrap();
    let (mut resumed, _, _) = make();
    resumed.system.resume(&image).unwrap();
    with_cx(1722, |cx| {
        for _ in 0..10 {
            lowered.system.step(1.0e-3, cx).unwrap();
            resumed.system.step(1.0e-3, cx).unwrap();
        }
    });
    assert_eq!(
        seal_system(&lowered.system, limits).bytes(),
        seal_system(&resumed.system, limits).bytes()
    );
}

#[test]
fn free_root_does_not_guess_a_scalar_force_axis() {
    let (mut input, cards, body, _) = free_tree_input(false, [0.0; 3]);
    input.sources.push(SourceDecl {
        name: "ambiguous_force".to_owned(),
        target: SourceTarget::Port {
            entity: body,
            port: "force".to_owned(),
        },
        history: TimeHistory::Constant(QtyAny::new(1.0, Dims([1, 1, -2, 0, 0, 0]))),
    });
    let scenario = Scenario::new("floating", 1723, input.environment.base.clone());
    let draft = DraftAssembly::admit(input, &scenario).unwrap();
    let mut registry = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut registry);
    let err = registry
        .lower(&draft, &cards)
        .err()
        .expect("scalar free-root force refuses");
    assert!(err.to_string().contains("body_force_x/y/z"), "{err}");
}
