//! Cross-owner integration test verifying `fs-system::lowering::owners::impact_fracture`
//! composing `fs-solid::brittle::impact_split` with `fs-mbd::assembly::{RigidAssembly, ejection}`
//! while keeping `fs-solid` and `fs-mbd` strictly decoupled (`frankensim-physika-uplift-root-0vyf4.10`).

use std::collections::BTreeSet;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_geom::Point3;
use fs_material::brittle::BrittleCrackBandParameters;
use fs_math::det::{sin_cos as det_sin_cos, sqrt as det_sqrt};
use fs_mbd::{UnitQuaternion, Vec3};
use fs_rep_mesh::voronoi_cut::TaggedMesh;
use fs_solid::brittle::impact_split::{
    ChildRole, EnergyBudgetPolicy, IMPACT_CONSERVATION_REL_TOL, IMPACT_VOLUME_REL_TOL,
    ImpactMaterialCard, ImpactSplitBudget, ImpactSplitConfig, ImpactSplitError,
};
use fs_system::lowering::owners::impact_fracture::{
    ImpactFractureBody, ImpactFractureError, ImpactFractureOutcome, ImpactFractureWorld,
    WorldImpactContact, execute_impact_fracture_event,
};

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    with_gate_cx(&gate, f)
}

fn with_gate_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 0x1055_2026_1218,
                kernel_id: 11,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn make_box_mesh(lo: [f64; 3], hi: [f64; 3]) -> TaggedMesh {
    let positions = vec![
        Point3::new(lo[0], lo[1], lo[2]),
        Point3::new(hi[0], lo[1], lo[2]),
        Point3::new(hi[0], hi[1], lo[2]),
        Point3::new(lo[0], hi[1], lo[2]),
        Point3::new(lo[0], lo[1], hi[2]),
        Point3::new(hi[0], lo[1], hi[2]),
        Point3::new(hi[0], hi[1], hi[2]),
        Point3::new(lo[0], hi[1], hi[2]),
    ];
    let triangles = vec![
        [0, 3, 2],
        [0, 2, 1],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 7, 6],
        [3, 6, 2],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    let source_face = (0..triangles.len()).map(|i| Some(i as u32)).collect();
    TaggedMesh {
        positions,
        triangles,
        source_face,
    }
}

fn concrete_card() -> ImpactMaterialCard {
    ImpactMaterialCard::from_compressive_crush(
        "concrete-normalweight-cfast-sp1041",
        2200.0,
        BrittleCrackBandParameters {
            tensile_strength_pa: 3.5e6,
            shear_strength_pa: 5.5e6,
            mode_i_fracture_energy_j_m2: 120.0,
            mode_ii_fracture_energy_j_m2: 300.0,
            bk_exponent: 2.0,
        },
        35.0e6,
        0.003,
        0.15,
        0.04,
        0.35,
    )
    .expect("valid concrete card")
}

fn quat_from_axis_angle(axis: [f64; 3], angle_rad: f64) -> UnitQuaternion {
    let inv = 1.0 / det_sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
    let (s, c) = det_sin_cos(0.5 * angle_rad);
    UnitQuaternion::new(c, axis[0] * inv * s, axis[1] * inv * s, axis[2] * inv * s)
        .expect("valid unit quaternion")
}

#[test]
fn coupled_solid_mbd_impact_fracture_preserves_world_momentum_and_first_law() {
    let mesh = make_box_mesh([-0.4, -0.4, -0.4], [0.4, 0.4, 0.4]);
    let rot = quat_from_axis_angle([0.3, -0.7, 0.6], 0.85);
    let pos0 = Vec3::new(3.2, -1.7, 5.4);
    let v0 = Vec3::new(2.0, -1.5, 0.8);
    let w0 = Vec3::new(0.4, -0.6, 0.3);

    let parent = ImpactFractureBody::new_intact(1, &mesh, concrete_card(), pos0, rot, v0, w0)
        .expect("intact body");

    // Strike the rotated (+0.4, +0.4, +0.4) corner in world coordinates!
    let hit_local = Vec3::new(0.4, 0.4, 0.4);
    let dir_local = Vec3::new(-1.0, -1.0, -1.0);
    let hit_world = parent
        .state
        .pose()
        .position_world()
        .add(rot.rotate_body_to_world(hit_local));
    let dir_world = rot.rotate_body_to_world(dir_local);

    let contact = WorldImpactContact {
        target_body_id: 1,
        striker_body_id: 99,
        hit_point_world_m: hit_world,
        inward_normal_world: dir_world,
        normal_impulse_ns: 4500.0,
        approach_speed_m_s: 20.0,
        effective_restitution: 0.1,
        striker_width_m: 0.12,
        contact_duration_s: 2.0e-3,
        exact_inelastic_work_j: Some(1800.0),
    };

    let cfg = ImpactSplitConfig {
        seed: 0xF501,
        max_core_fragments: 10,
        energy_policy: EnergyBudgetPolicy::StrictEnergy,
        budget: ImpactSplitBudget::default(),
    };

    with_cx(|cx| {
        let outcome = execute_impact_fracture_event(&parent, &[contact], &cfg, 100, cx).unwrap();
        let ImpactFractureOutcome::Fractured {
            spawns, receipt, ..
        } = outcome
        else {
            panic!("expected Fractured outcome");
        };

        assert!(spawns.len() >= 3);
        assert!(spawns.iter().any(|s| s.role == ChildRole::ConcaveRemainder));
        assert!(spawns.iter().any(|s| s.role == ChildRole::ExcavatedShard));
        assert!(receipt.solid_receipt.volume_rel_error <= IMPACT_VOLUME_REL_TOL);
        assert!(receipt.coupled_first_law_rel_error <= IMPACT_CONSERVATION_REL_TOL);
        assert!(
            det_sqrt(receipt.mbd_balance.linear_momentum_residual_world_ns.norm_squared())
                <= 1.0e-8
        );
        assert!(
            det_sqrt(receipt.mbd_balance.angular_momentum_residual_world_nms.norm_squared())
                <= 1.0e-8
        );
        assert!(receipt.mbd_balance.energy_residual_j.abs() <= 1.0e-8);

        // Independently sum child world linear momentum & angular momentum about world origin!
        let p_parent = parent.state.linear_momentum_world();
        let l_parent_origin = rot
            .rotate_body_to_world(parent.state.angular_momentum_body())
            .add(parent.state.pose().position_world().cross(p_parent));

        let mut p_children = Vec3::ZERO;
        let mut l_children_origin = Vec3::ZERO;
        let mut total_mass = 0.0;
        for s in &spawns {
            total_mass += s.body.mass_properties.mass();
            let pj = s.body.state.linear_momentum_world();
            let rj = s.body.state.pose().position_world();
            let qj = s.body.state.pose().orientation();
            let lj_spin = qj.rotate_body_to_world(s.body.state.angular_momentum_body());
            p_children = p_children.add(pj);
            l_children_origin = l_children_origin.add(lj_spin).add(rj.cross(pj));
        }

        assert!(
            (total_mass - parent.mass_properties.mass()).abs()
                <= 1.0e-11 * parent.mass_properties.mass()
        );
        let p_err = det_sqrt(p_children.sub(p_parent).norm_squared())
            / det_sqrt(p_parent.norm_squared()).max(1.0);
        let l_err = det_sqrt(l_children_origin.sub(l_parent_origin).norm_squared())
            / det_sqrt(l_parent_origin.norm_squared()).max(1.0);
        assert!(p_err <= 1.0e-10, "world linear momentum error={p_err:.3e}");
        assert!(l_err <= 1.0e-10, "world angular momentum error={l_err:.3e}");
    });
}

#[test]
fn multi_generation_impact_fracture_world_and_cancel_rollback() {
    let mesh = make_box_mesh([-0.4, -0.4, -0.4], [0.4, 0.4, 0.4]);
    let body0 = ImpactFractureBody::new_intact(
        1,
        &mesh,
        concrete_card(),
        Vec3::ZERO,
        UnitQuaternion::IDENTITY,
        Vec3::ZERO,
        Vec3::ZERO,
    )
    .unwrap();
    let orig_faces: BTreeSet<u32> = body0
        .mesh
        .source_face
        .iter()
        .filter_map(|&f| f)
        .collect();

    let mut world = ImpactFractureWorld::new(10);
    world.insert_body(body0);

    let cfg = ImpactSplitConfig {
        seed: 0xF502,
        max_core_fragments: 8,
        energy_policy: EnergyBudgetPolicy::StrictEnergy,
        budget: ImpactSplitBudget::default(),
    };

    let hit1 = WorldImpactContact {
        target_body_id: 1,
        striker_body_id: 90,
        hit_point_world_m: Vec3::new(0.4, 0.4, 0.4),
        inward_normal_world: Vec3::new(-1.0, -1.0, -1.0),
        normal_impulse_ns: 4500.0,
        approach_speed_m_s: 20.0,
        effective_restitution: 0.1,
        striker_width_m: 0.12,
        contact_duration_s: 2.0e-3,
        exact_inelastic_work_j: Some(1800.0),
    };

    // 1. Pre-cancelled Cx must leave world completely unmodified!
    let gate = CancelGate::new();
    gate.request();
    with_gate_cx(&gate, |cx| {
        let err = world.apply_impacts_step(&[hit1], &cfg, cx).unwrap_err();
        assert!(matches!(
            err,
            ImpactFractureError::Solid(ImpactSplitError::Cancelled)
        ));
    });
    assert_eq!(world.bodies().len(), 1);
    assert!(world.bodies().contains_key(&1));

    // 2. Step 1: generation 0 -> generation 1.
    with_cx(|cx| {
        let receipts1 = world.apply_impacts_step(&[hit1], &cfg, cx).unwrap();
        assert_eq!(receipts1.len(), 1);
        assert!(!world.bodies().contains_key(&1));
        assert!(world.bodies().len() >= 3);

        // Pick the largest generation-1 body (the open concave remainder) for secondary impact!
        let (rem_id, rem_pos) = world
            .bodies()
            .values()
            .max_by(|a, b| a.mass_properties.mass().total_cmp(&b.mass_properties.mass()))
            .map(|b| (b.body_id, b.state.pose().position_world()))
            .unwrap();
        assert_eq!(world.bodies()[&rem_id].generation, 1);

        // Strike the opposite intact corner `(-0.4, -0.4, -0.4)` in world coordinates!
        let hit2 = WorldImpactContact {
            target_body_id: rem_id,
            striker_body_id: 91,
            hit_point_world_m: Vec3::new(-0.4, -0.4, -0.4),
            inward_normal_world: Vec3::new(1.0, 1.0, 1.0),
            normal_impulse_ns: 4500.0,
            approach_speed_m_s: 20.0,
            effective_restitution: 0.1,
            striker_width_m: 0.12,
            contact_duration_s: 2.0e-3,
            exact_inelastic_work_j: Some(1800.0),
        };
        let _ = rem_pos;
        let receipts2 = world.apply_impacts_step(&[hit2], &cfg, cx).unwrap();
        assert_eq!(receipts2.len(), 1);
        assert!(!world.bodies().contains_key(&rem_id));
        assert!(world.bodies().values().any(|b| b.generation == 2));
        assert_eq!(world.receipts().len(), 2);

        // Original generation-0 exterior faces remain intact across all active gen-1 + gen-2 bodies!
        let active_faces: BTreeSet<u32> = world
            .bodies()
            .values()
            .flat_map(|b| b.mesh.source_face.iter().filter_map(|&f| f))
            .collect();
        assert_eq!(active_faces, orig_faces);
    });
}
