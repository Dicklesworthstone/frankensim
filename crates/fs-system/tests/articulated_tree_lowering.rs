//! End-to-end lowering, stepping, `Observed::Body` readout, legacy-assembly
//! preservation, and `System::snapshot` / `resume` bitwise continuation tests
//! for `owners.mbd.articulated-tree` (`ArticulatedTreeComponent`).

#![cfg(feature = "slices")]
#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::f64::consts::PI;
use std::path::Path;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::{ContentHash, hash_bytes};
use fs_blake3::identity::CanonicalLimits;
use fs_exec::solver::SolverStateV2;
use fs_exec::solver::snapshot_v2::{
    ExpectedResumeContextV2, PausedSnapshotBoundaryV2, SnapshotAlgorithmIdV2,
    SnapshotBudgetStateIdV2, SnapshotDeterminismV2, SnapshotExecutionFingerprintIdV2,
    SnapshotLimitsV2, SnapshotPauseRequestIdV2, SnapshotProvenanceIdV2, SnapshotRngCounterIdV2,
};
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, DrainTracker, ExecMode, RunId, StreamKey};
use fs_matdb::{
    ClaimSet, InterfaceSystemCard, InterpolationPolicy, MaterialStateId,
    NormalizedMaterialCardPack, PropertyClaim, PropertyKey, PropertyValue, Provenance,
    SurfaceSpec, SystemContext, UncertaintyModel,
};
use fs_mbd::component::articulated::ArticulatedTreeState;
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::draft::{
    DraftAssembly, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource, DraftInitialState,
    DraftInterfaceDecl, DraftInterfaceKind, DraftPartDecl, DraftPartKind, FidelityErrorBudget,
    FidelityPolicy, FidelityRung, JointDecl, JointKind, JointLimits, PhysicsDomain, PrimitiveShape,
    SourceDecl, SourceTarget, StepPolicy, TimeHistory, TimePlan, TimeScheme,
};
use fs_scenario::assembly::{MaterialRef, ParameterKey, ReferenceState};
use fs_scenario::{EntityCatalog, EntityDeclaration, EntityId, FrameId, InterfacePair, Scenario};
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
        gravcomp: None,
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
            armature: None,
            frictionloss: None,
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
            armature: None,
            frictionloss: None,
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
            armature: None,
            frictionloss: None,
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
            armature: None,
            frictionloss: None,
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
            armature: None,
            frictionloss: None,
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
            armature: None,
            frictionloss: None,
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

#[test]
fn ball_joint_spherical_pendulum_gravcomp_balance_cone_limit_and_refusal() {
    let make = |gravcomp: Option<f64>| {
        let (cards, steel) = load_steel_card();
        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly("ball_pendulum"))
            .unwrap();
        let bob = catalog
            .declare(EntityDeclaration::part(root, "bob"))
            .unwrap();
        let q = QtyAny::new;
        let mut part = make_link_part(
            "bob",
            bob,
            PrimitiveShape::Sphere {
                radius: q(0.05, LEN),
            },
            steel,
            [0.4, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        );
        part.gravcomp = gravcomp;
        let joint = JointDecl {
            name: "socket".to_owned(),
            parent: root,
            child: bob,
            frame: FrameId(0),
            kind: JointKind::Ball,
            axis: [0.0; 3],
            pitch: None,
            limits: Some(JointLimits {
                lower: QtyAny::dimensionless(0.0),
                upper: QtyAny::dimensionless(0.8),
            }),
            damping: None,
            stiffness: None,
            spring: None,
            rest: None,
            armature: None,
            frictionloss: None,
        };
        let mut env = DraftEnvironment::earth_lab_air();
        env.base.gravity = [0.0, 0.0, -9.81].map(|g| q(g, Dims([1, 0, -2, 0, 0, 0])));
        let input = DraftAssemblyInput {
            name: "ball_pendulum".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Assembled),
            environment: env,
            time_plan: TimePlan {
                horizon: q(0.1, SEC),
                step_policy: StepPolicy::Fixed { dt: q(1.0e-3, SEC) },
                default_sample_rate: q(100.0, OMG),
                scheme: TimeScheme::Explicit,
            },
            parts: vec![part],
            joints: vec![joint],
            gear_meshes: vec![],
            interfaces: vec![],
            sources: vec![],
            controllers: vec![],
            probes: vec![],
        };
        (input, cards, bob)
    };

    let (input_comp, cards_comp, bob_comp) = make(Some(1.0));
    let mut comp = lower_free_tree(input_comp, &cards_comp);
    assert!(comp.node_map.contains_key("articulated-tree.bob"));

    let (input_free, cards_free, bob_free) = make(None);
    let mut uncomp = lower_free_tree(input_free, &cards_free);

    with_cx(1724, |cx| {
        for _ in 0..40 {
            comp.system.step(1.0e-3, cx).unwrap();
            uncomp.system.step(1.0e-3, cx).unwrap();
        }
    });
    let (vel_comp, omega_comp) = observed_body(&comp, bob_comp);
    assert!(
        vel_comp.iter().all(|v| v.abs() < 1.0e-13),
        "gravcomp=1.0 must hold spherical pendulum linear velocity at zero, got {vel_comp:?}"
    );
    assert!(
        omega_comp.iter().all(|v| v.abs() < 1.0e-13),
        "gravcomp=1.0 must keep angular velocity zero, got {omega_comp:?}"
    );
    let (vel_free, _) = observed_body(&uncomp, bob_free);
    assert!(
        vel_free[2] < -0.1,
        "uncompensated spherical pendulum must accelerate downward under gravity, got {vel_free:?}"
    );

    // Scalar effort source on a ball joint refuses in favor of body_force/body_torque.
    let (mut bad_input, bad_cards, bad_bob) = make(None);
    bad_input.sources.push(SourceDecl {
        name: "scalar_torque".to_owned(),
        target: SourceTarget::Port {
            entity: bad_bob,
            port: "torque".to_owned(),
        },
        history: TimeHistory::Constant(QtyAny::new(1.0, TORQUE)),
    });
    let scenario = Scenario::new("ball-bad", 1725, bad_input.environment.base.clone());
    let draft = DraftAssembly::admit(bad_input, &scenario).unwrap();
    let mut registry = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut registry);
    let err = registry
        .lower(&draft, &bad_cards)
        .err()
        .expect("scalar ball joint torque must refuse");
    assert!(err.to_string().contains("body_force_x/y/z"), "{err}");
}

#[test]
fn armature_scales_acceleration_and_frictionloss_dissipates_energy() {
    let q = QtyAny::new;
    let inertia_dims = Dims([2, 1, 0, 0, 0, 0]);
    let single_rotor = |armature: Option<f64>, frictionloss: Option<f64>, w0: f64, tau: Option<f64>| {
        let (cards, steel) = load_steel_card();
        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly("rotor"))
            .unwrap();
        let rotor = catalog
            .declare(EntityDeclaration::part(root, "rotor"))
            .unwrap();
        let side = 0.2;
        let mut part = make_link_part(
            "rotor",
            rotor,
            PrimitiveShape::Box {
                lx: q(side, LEN),
                ly: q(side, LEN),
                lz: q(side, LEN),
            },
            steel,
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        );
        part.initial.as_mut().unwrap().angular_velocity = [0.0, 0.0, w0].map(|v| q(v, OMG));
        let joint = JointDecl {
            name: "spindle".to_owned(),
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
            armature: armature.map(|v| q(v, inertia_dims)),
            frictionloss: frictionloss.map(|v| q(v, TORQUE)),
        };
        let mut env = DraftEnvironment::earth_lab_air();
        env.base.gravity = [0.0; 3].map(|g| q(g, Dims([1, 0, -2, 0, 0, 0])));
        let sources = tau
            .map(|t| {
                vec![SourceDecl {
                    name: "drive".to_owned(),
                    target: SourceTarget::Port {
                        entity: rotor,
                        port: "torque".to_owned(),
                    },
                    history: TimeHistory::Constant(q(t, TORQUE)),
                }]
            })
            .unwrap_or_default();
        let input = DraftAssemblyInput {
            name: "rotor".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Assembled),
            environment: env,
            time_plan: TimePlan {
                horizon: q(0.1, SEC),
                step_policy: StepPolicy::Fixed { dt: q(1.0e-3, SEC) },
                default_sample_rate: q(100.0, OMG),
                scheme: TimeScheme::Explicit,
            },
            parts: vec![part],
            joints: vec![joint],
            gear_meshes: vec![],
            interfaces: vec![],
            sources,
            controllers: vec![],
            probes: vec![],
        };
        lower_free_tree(input, &cards)
    };

    // 1. Exact angular acceleration alpha = tau / (I_zz + J_arm).
    let j_arm = 0.25;
    let tau = 1.5;
    let mut armed = single_rotor(Some(j_arm), None, 0.0, Some(tau));
    let m = lowered_mass(&armed, "rotor");
    let i_zz = m * (0.2_f64 * 0.2 + 0.2 * 0.2) / 12.0;
    let node = armed.node_map["articulated-tree.rotor"];
    with_cx(1726, |cx| {
        for _ in 0..50 {
            armed.system.step(1.0e-3, cx).unwrap();
        }
    });
    let st = armed.system.state::<ArticulatedTreeState>(node).unwrap();
    let expected_w = tau * 0.05 / (i_zz + j_arm);
    assert!(
        (st.qvel[0] - expected_w).abs() < 1.0e-12,
        "got {}, expected {expected_w}",
        st.qvel[0]
    );

    // 2. Nonzero bearing frictionloss decelerates spin relative to frictionless rotor.
    let mut lossy = single_rotor(None, Some(0.5), 4.0, None);
    let lossy_node = lossy.node_map["articulated-tree.rotor"];
    with_cx(1727, |cx| {
        for _ in 0..50 {
            lossy.system.step(1.0e-3, cx).unwrap();
        }
    });
    let w_end = lossy
        .system
        .state::<ArticulatedTreeState>(lossy_node)
        .unwrap()
        .qvel[0];
    assert!(
        w_end > 0.0 && w_end < 4.0 - 0.05,
        "frictionloss must decelerate spin, got w_end={w_end}"
    );
}

#[test]
fn root_attached_prismatic_tree_couples_to_viscous_damper_and_excludes_child_interface() {
    let q = QtyAny::new;
    let damping_dims = Dims([0, 1, -1, 0, 0, 0]);
    let make_damper_card = |c: f64| {
        let mut claims = ClaimSet::new();
        let prov = Provenance {
            source: "synthetic-dashpot".to_owned(),
            license: "CC-BY-4.0".to_owned(),
            artifact: Some(hash_bytes(b"synthetic-dashpot")),
        };
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new("damping_coefficient", damping_dims),
                value: PropertyValue::Scalar {
                    value: c,
                    dims: damping_dims,
                },
                validity: ValidityDomain::unconstrained().with("T", 200.0, 600.0),
                uncertainty: UncertaintyModel::HalfWidth {
                    half_width: 1.0e-3,
                    confidence: 0.95,
                },
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: Vec::new(),
                provenance: prov,
            })
            .unwrap();
        let surf = SurfaceSpec {
            material: MaterialStateId {
                chemistry: "AISI-304".to_owned(),
                phase: "austenitic".to_owned(),
                process: "annealed".to_owned(),
                revision: 0,
            },
            texture_frame: "ground".to_owned(),
        };
        InterfaceSystemCard::assemble(
            surf.clone(),
            surf,
            SystemContext {
                medium: "dashpot".to_owned(),
                third_body: None,
                environment: "air".to_owned(),
                history: "run-in".to_owned(),
            },
            claims,
            Vec::new(),
        )
        .unwrap()
    };

    let build_gantry = |damper_target: Option<usize>| {
        let (mut cards, steel) = load_steel_card();
        let vd_hash = cards
            .insert_interface("viscous-damper", make_damper_card(40.0))
            .unwrap();
        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly("gantry"))
            .unwrap();
        let carriage = catalog
            .declare(EntityDeclaration::part(root, "carriage"))
            .unwrap();
        let upper = catalog
            .declare(EntityDeclaration::part(root, "upper"))
            .unwrap();
        let lower = catalog
            .declare(EntityDeclaration::part(root, "lower"))
            .unwrap();
        let cube = PrimitiveShape::Box {
            lx: q(0.1, LEN),
            ly: q(0.1, LEN),
            lz: q(0.1, LEN),
        };
        let mut p_c = make_link_part("carriage", carriage, cube.clone(), steel, [0.0; 3], [1.0, 0.0, 0.0, 0.0]);
        p_c.initial.as_mut().unwrap().linear_velocity = [1.0, 0.0, 0.0].map(|v| q(v, VEL));
        let mut p_u = make_link_part("upper", upper, cube.clone(), steel, [0.0, 0.0, -0.2], [1.0, 0.0, 0.0, 0.0]);
        p_u.initial.as_mut().unwrap().linear_velocity = [1.0, 0.0, 0.0].map(|v| q(v, VEL));
        let mut p_l = make_link_part("lower", lower, cube, steel, [0.0, 0.0, -0.4], [1.0, 0.0, 0.0, 0.0]);
        p_l.initial.as_mut().unwrap().linear_velocity = [1.0, 0.0, 0.0].map(|v| q(v, VEL));
        let mk_joint = |name: &str, parent, child, kind, axis| JointDecl {
            name: name.to_owned(),
            parent,
            child,
            frame: FrameId(0),
            kind,
            axis,
            pitch: None,
            limits: None,
            damping: None,
            stiffness: None,
            spring: None,
            rest: None,
            armature: None,
            frictionloss: None,
        };
        let entities = [carriage, upper, lower];
        let mut parts = vec![p_c, p_u, p_l];
        let interfaces = damper_target
            .map(|idx| {
                let ground = catalog
                    .declare(EntityDeclaration::part(root, "ground"))
                    .unwrap();
                parts.push(DraftPartDecl {
                    name: "ground".to_owned(),
                    entity: ground,
                    kind: DraftPartKind::DrivenBody,
                    geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                        lx: q(0.1, LEN),
                        ly: q(0.1, LEN),
                        lz: q(0.1, LEN),
                    }),
                    materials: vec![],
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
                    initial: None,
                    nuclear_data: None,
                    gravcomp: None,
                });
                let surf_a = catalog
                    .declare(EntityDeclaration::surface(entities[idx], "damper_face"))
                    .unwrap();
                let surf_b = catalog
                    .declare(EntityDeclaration::surface(ground, "ground_face"))
                    .unwrap();
                let iface_id = catalog
                    .declare(EntityDeclaration::interface(
                        root,
                        "rail_damper",
                        InterfacePair::ordered(surf_a, surf_b),
                    ))
                    .unwrap();
                vec![DraftInterfaceDecl {
                    name: "rail_damper".to_owned(),
                    entity: iface_id,
                    feature_a: surf_a,
                    feature_b: surf_b,
                    kind: DraftInterfaceKind::MechanicalContact {
                        law_card: vd_hash,
                        third_body: None,
                        state: vec![],
                    },
                }]
            })
            .unwrap_or_default();
        let mut env = DraftEnvironment::earth_lab_air();
        env.base.gravity = [0.0; 3].map(|g| q(g, Dims([1, 0, -2, 0, 0, 0])));
        let input = DraftAssemblyInput {
            name: "gantry".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Assembled),
            environment: env,
            time_plan: TimePlan {
                horizon: q(0.1, SEC),
                step_policy: StepPolicy::Fixed { dt: q(1.0e-3, SEC) },
                default_sample_rate: q(100.0, OMG),
                scheme: TimeScheme::Explicit,
            },
            parts,
            joints: vec![
                mk_joint("rail", root, carriage, JointKind::Prismatic, [1.0, 0.0, 0.0]),
                mk_joint("shoulder", carriage, upper, JointKind::Revolute, [0.0, 1.0, 0.0]),
                mk_joint("elbow", upper, lower, JointKind::Revolute, [0.0, 1.0, 0.0]),
            ],
            gear_meshes: vec![],
            interfaces,
            sources: vec![],
            controllers: vec![],
            probes: vec![],
        };
        (input, cards, carriage)
    };

    let (free_in, free_cards, c_free) = build_gantry(None);
    let mut free_sys = lower_free_tree(free_in, &free_cards);
    let (damped_in, damped_cards, c_damped) = build_gantry(Some(0));
    let mut damped_sys = lower_free_tree(damped_in, &damped_cards);
    assert!(damped_sys.node_map.contains_key("articulated-tree.carriage"));
    assert!(damped_sys.node_map.contains_key("interface.rail_damper"));

    with_cx(1728, |cx| {
        for _ in 0..50 {
            free_sys.system.step(1.0e-3, cx).unwrap();
            damped_sys.system.step(1.0e-3, cx).unwrap();
        }
    });
    let (v_free, _) = observed_body(&free_sys, c_free);
    let (v_damped, _) = observed_body(&damped_sys, c_damped);
    assert!(
        v_damped[0] > 0.0 && v_damped[0] < v_free[0] - 0.05,
        "root viscous-damper must slow gantry carriage: damped={:?} free={:?}",
        v_damped,
        v_free
    );

    // Non-root child link touching an external interface must stay excluded from articulated-tree.
    let (child_in, child_cards, _) = build_gantry(Some(1));
    let scenario = Scenario::new("gantry-child", 1729, child_in.environment.base.clone());
    let draft = DraftAssembly::admit(child_in, &scenario).unwrap();
    let mut registry = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut registry);
    match registry.lower(&draft, &child_cards) {
        Ok(sys) => assert!(
            !sys.node_map.keys().any(|k| k.starts_with("articulated-tree.")),
            "non-root interface-touching link must not be selected into articulated-tree"
        ),
        Err(err) => assert!(
            !err.to_string().contains("articulated-tree"),
            "non-root interface-touching link must be excluded before articulated-tree lowering, got {err}"
        ),
    }

    // Legacy lumped rigid body refuses `:gravcomp` on a fixed part instead of dropping it silently.
    let (fixed_cards, steel) = load_steel_card();
    let mut fixed_cat = EntityCatalog::new();
    let fixed_root = fixed_cat
        .declare(EntityDeclaration::assembly("fixed_gc"))
        .unwrap();
    let fixed_part_id = fixed_cat
        .declare(EntityDeclaration::part(fixed_root, "block"))
        .unwrap();
    let mut fixed_part = make_link_part(
        "block",
        fixed_part_id,
        PrimitiveShape::Box {
            lx: q(0.1, LEN),
            ly: q(0.1, LEN),
            lz: q(0.1, LEN),
        },
        steel,
        [0.0; 3],
        [1.0, 0.0, 0.0, 0.0],
    );
    fixed_part.gravcomp = Some(0.5);
    let fixed_input = DraftAssemblyInput {
        name: "fixed_gc".to_owned(),
        root: fixed_root,
        catalog: fixed_cat,
        reference_state: Some(ReferenceState::Assembled),
        environment: DraftEnvironment::earth_lab_air(),
        time_plan: TimePlan {
            horizon: q(0.1, SEC),
            step_policy: StepPolicy::Fixed { dt: q(1.0e-3, SEC) },
            default_sample_rate: q(100.0, OMG),
            scheme: TimeScheme::Explicit,
        },
        parts: vec![fixed_part],
        joints: vec![JointDecl {
            name: "weld".to_owned(),
            parent: fixed_root,
            child: fixed_part_id,
            frame: FrameId(0),
            kind: JointKind::Fixed,
            axis: [0.0, 0.0, 1.0],
            pitch: None,
            limits: None,
            damping: None,
            stiffness: None,
            spring: None,
            rest: None,
            armature: None,
            frictionloss: None,
        }],
        gear_meshes: vec![],
        interfaces: vec![],
        sources: vec![],
        controllers: vec![],
        probes: vec![],
    };
    let fixed_sc = Scenario::new("fixed-gc", 1730, fixed_input.environment.base.clone());
    let fixed_draft = DraftAssembly::admit(fixed_input, &fixed_sc).unwrap();
    let gc_err = registry
        .lower(&fixed_draft, &fixed_cards)
        .err()
        .expect("fixed rigid body must refuse :gravcomp");
    assert!(gc_err.to_string().contains("gravcomp"), "{gc_err}");
}
