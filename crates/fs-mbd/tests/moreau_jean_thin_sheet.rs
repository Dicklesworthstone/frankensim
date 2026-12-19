//! Integration tests for `step_rigid_moreau_jean_with_thin_sheets_cx`
//! (`frankensim-physika-uplift-root-0vyf4.5`):
//! - Post-`SplitImpulse` anti-tunneling containment above a zero-thickness
//!   dual-winding triangulated floor sheet with exact kinetic/potential energy
//!   booking (`|combined_energy_residual_j| <= 1e-12`).
//! - Moving kinematic thin gate waking a sleeping rigid body and clamping cleanly
//!   against a static back wall without crushing it through the wall.
//! - Zero-overhead fast path when no thin sheets or moving panels are present.
//! - Cooperative `Cx` cancellation atomicity and bitwise determinism.

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_contact::frictional_multicontact::FrictionalContactWorkspace;
use fs_contact::frictional_multicontact::warmstart::WarmstartState;
use fs_contact::manifold_cache::{ContactManifoldCache, FrictionBound, ManifoldKey};
use fs_contact::multiccd::{ConvexCollider, PosedConvexCollider};
use fs_contact::thin_sheet_recovery::{
    DegeneratePolicy, DualWindingMeshBvh, MovingThinPanel, SahBuildBudget, Soup, StaticObstacle,
    StaticThinSheet, ThinSheetBodyLeaf, ThinSheetRecoveryConfig, ThinSheetRecoveryWorkspace,
};
use fs_evidence::NumericalKind;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_geom::Point3;
use fs_mbd::moreau_jean::{
    MoreauJeanConfig, MoreauJeanError, PenetrationStabilization, PersistentRigidContact,
    RigidCounterpart, ThinSheetRecoveryScene, step_rigid_moreau_jean_cx,
    step_rigid_moreau_jean_with_thin_sheets_cx,
};
use fs_mbd::{Gravity, MassProperties, Pose, RigidBodyState, UnitQuaternion, Vec3, Wrench};
use fs_query::gjk_epa::ConvexGeom;
use fs_query::primitives::{ColliderPose, ColliderShape};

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
                seed: 0x0505_0045,
                kernel_id: 45,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn build_horizontal_floor_sheet(half_extent_m: f64, z_m: f64, cx: &Cx<'_>) -> DualWindingMeshBvh {
    let soup = Soup {
        positions: vec![
            Point3::new(-half_extent_m, -half_extent_m, z_m),
            Point3::new(half_extent_m, -half_extent_m, z_m),
            Point3::new(half_extent_m, half_extent_m, z_m),
            Point3::new(-half_extent_m, half_extent_m, z_m),
        ],
        triangles: vec![[0, 1, 2], [0, 2, 3]],
    };
    DualWindingMeshBvh::new(&soup, DegeneratePolicy::Refuse, SahBuildBudget::default(), cx)
        .expect("horizontal floor sheet BVH")
}

fn build_vertical_x_panel_sheet(half_y_m: f64, half_z_m: f64, cx: &Cx<'_>) -> DualWindingMeshBvh {
    let soup = Soup {
        positions: vec![
            Point3::new(0.0, -half_y_m, -half_z_m),
            Point3::new(0.0, half_y_m, -half_z_m),
            Point3::new(0.0, half_y_m, half_z_m),
            Point3::new(0.0, -half_y_m, half_z_m),
        ],
        triangles: vec![[0, 1, 2], [0, 2, 3]],
    };
    DualWindingMeshBvh::new(&soup, DegeneratePolicy::Refuse, SahBuildBudget::default(), cx)
        .expect("vertical x-panel sheet BVH")
}

fn sphere_body(
    pos: [f64; 3],
    vel: [f64; 3],
    mass_kg: f64,
    radius_m: f64,
) -> (RigidBodyState, MassProperties) {
    let inertia = 0.4 * mass_kg * radius_m * radius_m;
    let props = MassProperties::new(mass_kg, Vec3::ZERO, Vec3::new(inertia, inertia, inertia))
        .expect("sphere props");
    let pose = Pose::new(Vec3::new(pos[0], pos[1], pos[2]), UnitQuaternion::IDENTITY)
        .expect("sphere pose");
    let state = RigidBodyState::new(
        pose,
        Vec3::new(vel[0] * mass_kg, vel[1] * mass_kg, vel[2] * mass_kg),
        Vec3::ZERO,
    )
    .expect("sphere state");
    (state, props)
}

#[test]
fn split_impulse_shove_recovers_above_thin_sheet_and_closes_energy_ledger() {
    // Two stacked spheres above a 0-thickness floor sheet at z = 0.0:
    // - Body 0 (radius 0.10 m, m = 1 kg) starts at z = 0.12 m moving downward at -18 m/s
    //   and is ALSO deeply overlapped by a heavy upper body (body 1, m = 20 kg) so
    //   SplitImpulse shoves body 0 downward across z = 0.0 during the coarse substep!
    let r = 0.10_f64;
    let dt_s = 0.02_f64;
    let (b0, p0) = sphere_body([0.0, 0.0, 0.12], [0.0, 0.0, -18.0], 1.0, r);
    let (b1, p1) = sphere_body([0.0, 0.0, 0.28], [0.0, 0.0, -10.0], 20.0, r);
    let bodies = [b0, b1];
    let props = [p0, p1];
    let wrenches = [Wrench::ZERO, Wrench::ZERO];
    let gravity = Gravity::new(Vec3::new(0.0, 0.0, -9.81)).expect("gravity");

    let cfg = MoreauJeanConfig {
        stabilization: PenetrationStabilization::SplitImpulse {
            erp: 0.8,
            slop_m: 1.0e-4,
            max_correction_mps: 20.0,
            max_penetration_m: 0.15,
        },
        ..MoreauJeanConfig::default()
    };

    // Only inter-body contact is passed to the Moreau-Jean detector (simulating a
    // missed discrete floor contact under high speed + SplitImpulse shove).
    let detect_stack_contact = |poses: &[Pose]| -> Result<Vec<PersistentRigidContact>, ()> {
        let p_a = poses[0].position_world();
        let p_b = poses[1].position_world();
        let dz = p_b.z - p_a.z;
        let gap = dz - 2.0 * r;
        if gap < 0.02 {
            Ok(vec![PersistentRigidContact {
                id: 1,
                key: ManifoldKey::new(0, 1, 0),
                body_a: 0,
                arm_body_a: Vec3::new(0.0, 0.0, r),
                counterpart: RigidCounterpart::Body {
                    body_b: 1,
                    arm_body_b: Vec3::new(0.0, 0.0, -r),
                },
                normal_world: Vec3::new(0.0, 0.0, -1.0),
                tangent1_world: Vec3::new(1.0, 0.0, 0.0),
                signed_gap_m: gap.max(-0.14),
                activation_tolerance_m: 0.02,
                friction: FrictionBound::Circular { mu: 0.3 },
                restitution: 0.0,
            }])
        } else {
            Ok(Vec::new())
        }
    };

    let cache = ContactManifoldCache::default();
    let warm = WarmstartState::default();
    let mut fc_ws = FrictionalContactWorkspace::default();

    // Baseline WITHOUT thin-sheet recovery: body 0 escapes below z = 0.0!
    let baseline = with_cx(|cx| {
        step_rigid_moreau_jean_cx(
            &bodies,
            &props,
            &wrenches,
            gravity,
            dt_s,
            cfg,
            &cache,
            &warm,
            &mut fc_ws,
            detect_stack_contact,
            cx,
        )
        .expect("baseline step")
    });
    assert!(
        baseline.bodies_after[0].pose().position_world().z < 0.0,
        "expected baseline without thin-sheet recovery to tunnel below z=0, got z={}",
        baseline.bodies_after[0].pose().position_world().z
    );

    // WITH thin-sheet recovery: body 0 stays strictly above z = +r, closing normal
    // velocity is stripped, kinetic & potential deltas are booked, and First-Law
    // energy residual closes to <= 1e-12 J!
    let floor_bvh = with_cx(|cx| build_horizontal_floor_sheet(5.0, 0.0, cx));
    let floor_sheet = StaticThinSheet::new(100, &floor_bvh).expect("floor sheet");
    let leaf0 = ThinSheetBodyLeaf::from_centered_geom(0, ConvexGeom::Sphere { radius: r }, 0.0)
        .expect("leaf0");
    let leaf1 = ThinSheetBodyLeaf::from_centered_geom(1, ConvexGeom::Sphere { radius: r }, 0.0)
        .expect("leaf1");
    let leaves = [leaf0, leaf1];
    let sheets = [floor_sheet];
    let scene = ThinSheetRecoveryScene {
        leaves: &leaves,
        static_sheets: &sheets,
        moving_panels: &[],
        static_obstacles: &[],
        sleeping_flags: &[false, false],
        config: ThinSheetRecoveryConfig::default(),
    };

    let mut rec_ws = ThinSheetRecoveryWorkspace::with_capacity(4, 2, 0);
    let out = with_cx(|cx| {
        step_rigid_moreau_jean_with_thin_sheets_cx(
            &bodies,
            &props,
            &wrenches,
            gravity,
            dt_s,
            cfg,
            &cache,
            &warm,
            &mut fc_ws,
            scene,
            &mut rec_ws,
            detect_stack_contact,
            cx,
        )
        .expect("thin-sheet step")
    });

    let z_after = out.base.bodies_after[0].pose().position_world().z;
    let v_after = out.base.bodies_after[0]
        .center_of_mass_velocity_world(props[0])
        .expect("v_after");
    assert!(
        z_after >= r - 1.0e-6,
        "recovered sphere must lie on incident side z >= r ({r}), got {z_after}"
    );
    assert!(
        v_after.z >= -1.0e-12,
        "closing normal velocity must be stripped, got vz={}",
        v_after.z
    );
    assert_eq!(out.thin_sheet.authority, NumericalKind::Estimate);
    assert!(out.thin_sheet.recoveries >= 1);
    assert!(
        out.thin_sheet.total_kinetic_delta_j <= 1.0e-12,
        "static thin-sheet recovery must not create kinetic energy: {}",
        out.thin_sheet.total_kinetic_delta_j
    );
    assert!(
        out.thin_sheet.total_potential_delta_j > 0.0,
        "lifting sphere upward against -z gravity must book positive potential delta: {}",
        out.thin_sheet.total_potential_delta_j
    );
    let pe_diff = out.base.receipt.potential_energy_after_j
        - baseline.receipt.potential_energy_after_j
        - out.thin_sheet.total_potential_delta_j;
    assert!(
        pe_diff.abs() <= 1.0e-11,
        "booked potential delta must match actual PE shift: diff={pe_diff:e}"
    );
    assert!(
        out.combined_energy_residual_j.abs() <= 1.0e-12,
        "combined First-Law energy residual must be <= 1e-12 J, got {:e}",
        out.combined_energy_residual_j
    );
    assert_eq!(out.base.receipt.energy_residual_j, out.combined_energy_residual_j);
}

#[test]
fn moving_thin_gate_wakes_sleeping_body_clamps_at_back_wall_and_fast_path_is_bit_identical() {
    // Sleeping box at x = 0.30 (half-extent 0.10, so x in [0.20, 0.40]),
    // static back wall at x = 0.50 (box half-extent 0.05 centered at x = 0.55 => front face x = 0.50),
    // moving kinematic thin gate sweeps from x = 0.00 to x = 0.60 in dt = 0.02 s (v_x = 30 m/s).
    let dt_s = 0.02_f64;
    let half_box = [0.10, 0.10, 0.10];
    let (body, props) = sphere_body([0.30, 0.0, 0.10], [0.0, 0.0, 0.0], 2.0, 0.10);
    let bodies = [body];
    let properties = [props];
    let wrenches = [Wrench::ZERO];
    let gravity = Gravity::new(Vec3::ZERO).expect("zero gravity");
    let cfg = MoreauJeanConfig::default();
    let cache = ContactManifoldCache::default();
    let warm = WarmstartState::default();
    let mut fc_ws = FrictionalContactWorkspace::default();

    // 1. Zero-thin-sheet fast path must match step_rigid_moreau_jean_cx bit-identically.
    let no_contacts = |_: &[Pose]| -> Result<Vec<PersistentRigidContact>, ()> { Ok(Vec::new()) };
    let plain = with_cx(|cx| {
        step_rigid_moreau_jean_cx(
            &bodies,
            &properties,
            &wrenches,
            gravity,
            dt_s,
            cfg,
            &cache,
            &warm,
            &mut fc_ws,
            no_contacts,
            cx,
        )
        .expect("plain step")
    });
    let mut rec_ws = ThinSheetRecoveryWorkspace::with_capacity(2, 1, 1);
    let empty_scene = ThinSheetRecoveryScene {
        leaves: &[],
        static_sheets: &[],
        moving_panels: &[],
        static_obstacles: &[],
        sleeping_flags: &[true],
        config: ThinSheetRecoveryConfig::default(),
    };
    let fast = with_cx(|cx| {
        step_rigid_moreau_jean_with_thin_sheets_cx(
            &bodies,
            &properties,
            &wrenches,
            gravity,
            dt_s,
            cfg,
            &cache,
            &warm,
            &mut fc_ws,
            empty_scene,
            &mut rec_ws,
            no_contacts,
            cx,
        )
        .expect("fast path step")
    });
    assert_eq!(fast.base, plain);
    assert_eq!(fast.thin_sheet.recoveries, 0);
    assert_eq!(fast.sleeping_after, vec![true]);

    // 2. Moving thin panel wakes sleeping body and clamps cleanly against the static back wall!
    let panel_bvh = with_cx(|cx| build_vertical_x_panel_sheet(1.0, 1.0, cx));
    let panel = MovingThinPanel::new(
        7,
        &panel_bvh,
        ColliderPose::from_translation([0.0, 0.0, 0.10]),
        ColliderPose::from_translation([0.60, 0.0, 0.10]),
        [30.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        dt_s,
    )
    .expect("moving panel");
    let back_wall = StaticObstacle::new(
        99,
        PosedConvexCollider {
            collider: ConvexCollider::Primitive(ColliderShape::Box {
                half_extents: [0.05, 2.0, 2.0],
            }),
            pose: ColliderPose::from_translation([0.55, 0.0, 0.10]),
            margin: 0.0,
        },
    )
    .expect("back wall obstacle");
    let leaf = ThinSheetBodyLeaf::from_centered_geom(
        0,
        ConvexGeom::Box {
            half_extents: half_box,
        },
        0.0,
    )
    .expect("box leaf");

    let leaves = [leaf];
    let panels = [panel];
    let obstacles = [back_wall];
    let scene = ThinSheetRecoveryScene {
        leaves: &leaves,
        static_sheets: &[],
        moving_panels: &panels,
        static_obstacles: &obstacles,
        sleeping_flags: &[true],
        config: ThinSheetRecoveryConfig::default(),
    };

    let run_a = with_cx(|cx| {
        step_rigid_moreau_jean_with_thin_sheets_cx(
            &bodies,
            &properties,
            &wrenches,
            gravity,
            dt_s,
            cfg,
            &cache,
            &warm,
            &mut fc_ws,
            scene,
            &mut rec_ws,
            no_contacts,
            cx,
        )
        .expect("moving panel step A")
    });
    let run_b = with_cx(|cx| {
        step_rigid_moreau_jean_with_thin_sheets_cx(
            &bodies,
            &properties,
            &wrenches,
            gravity,
            dt_s,
            cfg,
            &cache,
            &warm,
            &mut fc_ws,
            scene,
            &mut rec_ws,
            no_contacts,
            cx,
        )
        .expect("moving panel step B")
    });
    assert_eq!(run_a, run_b, "must be bitwise deterministic across retries");

    let x_after = run_a.base.bodies_after[0].pose().position_world().x;
    assert_eq!(
        run_a.sleeping_after,
        vec![false],
        "moving thin panel must wake the sleeping dynamic body"
    );
    assert_eq!(run_a.thin_sheet.bodies_woken, 1);
    assert_eq!(run_a.thin_sheet.panel_pushes, 1);
    assert_eq!(run_a.thin_sheet.obstacle_clamps, 1);
    assert!(
        x_after > 0.30 && x_after <= 0.40 + 1.0e-5,
        "box center must advance from 0.30 but stop before back wall front face 0.50 (center <= 0.40), got x={x_after}"
    );
    assert!(
        run_a.combined_energy_residual_j.abs() <= 1.0e-12,
        "combined First-Law energy residual must be <= 1e-12 J, got {:e}",
        run_a.combined_energy_residual_j
    );

    // 3. Cooperative Cx cancellation fails closed cleanly.
    let cancelled = CancelGate::new();
    cancelled.request();
    let err = with_gate_cx(&cancelled, |cx| {
        step_rigid_moreau_jean_with_thin_sheets_cx(
            &bodies,
            &properties,
            &wrenches,
            gravity,
            dt_s,
            cfg,
            &cache,
            &warm,
            &mut fc_ws,
            scene,
            &mut rec_ws,
            no_contacts,
            cx,
        )
        .unwrap_err()
    });
    assert!(matches!(err, MoreauJeanError::Cancelled));
}
