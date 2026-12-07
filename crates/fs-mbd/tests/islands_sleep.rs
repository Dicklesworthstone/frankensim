//! Gauntlet G0/G2/G3/G5 conformance tests for canonical DSU islands, zero-copy
//! single-island aliasing, circular-linked-list sleeping, `StateMask::SLEEP`
//! checkpoint parity, and SAP `AwakeBodyMask` integration
//! (bead `frankensim-mujoco-robotics-k6d9k.31`).

#![forbid(unsafe_code)]

use std::sync::Arc;

use fs_contact::broad_phase::awake::{
    AwakeAdapterError, AwakeBodyMask, AwakeSyncCounts, should_skip_sleeping_pair,
    sync_filter_sleep_states,
};
use fs_contact::broad_phase::{
    BodyFilterState, CanonicalPair, CollisionFilter, SapBodyInput, SapBroadPhase, SapGeomInput,
    SapGeomShape, SleepState as BroadPhaseSleepState,
};
use fs_contact::primitives::ColliderPose;
use fs_ga::{Mat3, Quat, Se3, So3, Vec3};
use fs_mbd::articulated::islands::{
    ConstraintCoupling, CouplingKind, IslandError, IslandSlice, IslandSliceMut, IslandWorkspace,
    NO_ISLAND, STATIC_TREE, TreeDofRange, dsu_assign, dsu_merge,
};
use fs_mbd::articulated::sleep::{
    BodySleepStatus, STATIC_BODY_TREE, SleepConfig, SleepError, SleepPolicy, SleepState,
    SleepTopology, TreeSleepDesc, decode_sleep_word, encode_sleep_word, sleep_cycle_canonical_id,
    validate_sleep_cycles, wake_island_cycle, weighted_velocity_below_tol,
};
use fs_mbd::articulated::{ArticulatedModel, JointModel, Link, SpatialInertia};
use fs_mbd::model_data::ArticulatedData;
use fs_mbd::state_mask::{StateLayout, StateMask};

/// Deterministic xorshift64 PRNG (no nested `&mut` calls needed).
struct Xorshift64(u64);

impl Xorshift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n < 2 {
            return;
        }
        for i in (1..n).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

fn identity_se3() -> Se3 {
    Se3::from_parts(
        So3::try_from_quat(Quat {
            w: 1.0,
            x: 0.0,
            y: 0.0,
            z: 0.0,
        })
        .expect("id quat"),
        Vec3::new(0.0, 0.0, 0.0),
    )
    .expect("id se3")
}

fn two_link_model() -> ArticulatedModel {
    let i0 = SpatialInertia::new(
        1.2,
        Vec3::new(0.2, 0.0, 0.0),
        Mat3 {
            m: [0.03, 0.0, 0.0, 0.0, 0.07, 0.0, 0.0, 0.0, 0.08],
        },
    )
    .expect("i0");
    let i1 = SpatialInertia::new(
        0.8,
        Vec3::new(0.15, 0.0, 0.0),
        Mat3 {
            m: [0.02, 0.0, 0.0, 0.0, 0.04, 0.0, 0.0, 0.0, 0.05],
        },
    )
    .expect("i1");
    let l0 = Link::new(
        "link0".to_owned(),
        None,
        identity_se3(),
        JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("j0"),
        i0,
    );
    let offset = Se3::from_parts(
        So3::try_from_quat(Quat {
            w: 1.0,
            x: 0.0,
            y: 0.0,
            z: 0.0,
        })
        .expect("q1"),
        Vec3::new(0.4, 0.0, 0.0),
    )
    .expect("p1");
    let l1 = Link::new(
        "link1".to_owned(),
        Some(0),
        offset,
        JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("j1"),
        i1,
    );
    ArticulatedModel::new(vec![l0, l1]).expect("model")
}

// ---------------------------------------------------------------------------
// 5-box stacked pallet harness (planar x, z, pitch theta_y per box + mocap pusher)
// ---------------------------------------------------------------------------

struct PalletRollout {
    qpos: Vec<f64>,
    qvel: Vec<f64>,
    sleep_step: Option<usize>,
    wake_step: Option<usize>,
    woke_count_on_impact: usize,
    sleeping_sap_pairs_min: usize,
    tree_asleep_when_slept: Vec<i32>,
    ptrs_invariant: bool,
}

fn build_pallet_topology(nbox: usize) -> (SleepTopology, Vec<TreeDofRange>) {
    // Bodies: 0 = static world floor, 1..=nbox = dynamic boxes, nbox+1 = mocap pusher.
    let nbody = nbox + 2;
    let mut trees = Vec::with_capacity(nbox);
    let mut dof_ranges = Vec::with_capacity(nbox);
    let mut body_tree_id = vec![STATIC_BODY_TREE; nbody];
    let body_parent_id = vec![0usize; nbody];
    let mut body_root_id = vec![0usize; nbody];
    let mut body_is_mocap = vec![false; nbody];
    let mut dof_body_id = Vec::with_capacity(3 * nbox);
    let mut dof_length_m = Vec::with_capacity(3 * nbox);

    for t in 0..nbox {
        let b = t + 1;
        body_tree_id[b] = t as i32;
        body_root_id[b] = b;
        trees.push(TreeSleepDesc {
            body_start: b,
            body_count: 1,
            qpos_start: 3 * t,
            qpos_count: 3,
            dof_start: 3 * t,
            dof_count: 3,
            policy: SleepPolicy::Auto,
        });
        dof_ranges.push(TreeDofRange::new(3 * t, 3));
        // DOFs: [vx (slide), vz (slide), omega_y (rotational, char radius = half_extent * sqrt(2))].
        dof_body_id.extend([b, b, b]);
        dof_length_m.extend([1.0, 1.0, 0.25 * 2.0_f64.sqrt()]);
    }
    let mocap_body = nbox + 1;
    body_tree_id[mocap_body] = STATIC_BODY_TREE;
    body_root_id[mocap_body] = mocap_body;
    body_is_mocap[mocap_body] = true;

    let topo = SleepTopology::new(
        trees,
        body_tree_id,
        body_parent_id,
        body_root_id,
        body_is_mocap,
        dof_body_id,
        dof_length_m,
        Vec::new(),
        3 * nbox,
    )
    .expect("pallet topology");
    (topo, dof_ranges)
}

fn simulate_five_box_pallet(sleep_enabled: bool, total_steps: usize) -> PalletRollout {
    const NBOX: usize = 5;
    const HALF: f64 = 0.25;
    const MASS: f64 = 1.0;
    const INERTIA_Y: f64 = MASS * (4.0 * HALF * HALF + 4.0 * HALF * HALF) / 12.0;
    const INV_M: f64 = 1.0 / MASS;
    const INV_I: f64 = 1.0 / INERTIA_Y;
    const DT: f64 = 0.005;
    const GRAVITY: f64 = 9.81;
    const MU: f64 = 0.55;
    const PUSHER_HALF_X: f64 = 0.15;
    const PUSHER_HALF_Z: f64 = 0.20;
    const PUSHER_VX: f64 = 1.6;
    const PUSHER_Z: f64 = 0.20; // Strikes lower half of bottom box, inducing topple torque!
    const PUSHER_START_X: f64 = -0.80;

    let (topo, dof_ranges) = build_pallet_topology(NBOX);
    let sleep_cfg = SleepConfig {
        enabled: sleep_enabled,
        sleep_tol_mps: 1.0e-3,
        min_awake_steps: 8,
        actuator_change_tol: 0.0,
        force_zero_tol: 0.0,
    };
    let mut sleep = SleepState::new(&topo, sleep_cfg).expect("sleep init");
    let mut islands = IslandWorkspace::with_capacity(NBOX, 3 * NBOX, 64);

    let mut qpos = vec![0.0; 3 * NBOX];
    let mut qvel = vec![0.0; 3 * NBOX];
    for t in 0..NBOX {
        qpos[3 * t] = 0.0; // x
        qpos[3 * t + 1] = HALF + (t as f64) * (2.0 * HALF); // z resting flush on stack
        qpos[3 * t + 2] = 0.0; // theta_y
    }
    let qfrc = vec![0.0; 3 * NBOX];
    let xfrc = vec![0.0; 6 * (NBOX + 2)];
    let ctrl: [f64; 0] = [];

    let mut sap = SapBroadPhase::default();
    sap.preallocate(NBOX + 2, 64, NBOX + 2, 16);
    let filter = CollisionFilter::new(true, sleep_enabled);
    let mut sap_pairs: Vec<CanonicalPair> = Vec::with_capacity(64);
    let mut contact_body_pairs: Vec<(usize, usize)> = Vec::with_capacity(32);
    let mut couplings: Vec<ConstraintCoupling<'_>> = Vec::with_capacity(32);

    // Pre-allocated single-geom slices per body for zero-alloc SAP submission.
    let floor_geom = [SapGeomInput {
        geom_id: 0,
        shape: SapGeomShape::Plane,
        pose: ColliderPose::IDENTITY,
        contype: 1,
        conaffinity: 1,
        margin: 0.002,
        gap: 0.0,
    }];
    let mut box_geoms = [[SapGeomInput {
        geom_id: 1,
        shape: SapGeomShape::Box {
            half_extents: [HALF, HALF, HALF],
        },
        pose: ColliderPose::IDENTITY,
        contype: 1,
        conaffinity: 1,
        margin: 0.002,
        gap: 0.0,
    }; 1]; NBOX];
    let mut pusher_geom = [SapGeomInput {
        geom_id: (NBOX + 1) as u32,
        shape: SapGeomShape::Box {
            half_extents: [PUSHER_HALF_X, HALF, PUSHER_HALF_Z],
        },
        pose: ColliderPose::IDENTITY,
        contype: 1,
        conaffinity: 1,
        margin: 0.002,
        gap: 0.0,
    }];

    // Warm up workspace once with empty discover so snapshot captures post-warm addresses.
    let _ = islands
        .discover(&dof_ranges, 3 * NBOX, 0, &[])
        .expect("warm");
    let sleep_snap = sleep.snapshot_ptrs();
    let island_snap = islands.snapshot();
    let mut ptrs_invariant = true;

    let mut sleep_step = None;
    let mut wake_step = None;
    let mut woke_count_on_impact = 0usize;
    let mut sleeping_sap_pairs_min = usize::MAX;
    let mut tree_asleep_when_slept = Vec::new();

    for step in 0..total_steps {
        let pusher_x = PUSHER_START_X + (step as f64) * DT * PUSHER_VX;
        let _ = sleep
            .wake_from_user_and_forces(&topo, sleep_cfg, &qpos, &qvel, &ctrl, &qfrc, &xfrc)
            .expect("pre wake");

        // Update world poses of box & mocap geoms.
        for t in 0..NBOX {
            box_geoms[t][0].geom_id = (t + 1) as u32;
            box_geoms[t][0].pose = ColliderPose::from_axis_angle(
                [qpos[3 * t], 0.0, qpos[3 * t + 1]],
                [0.0, 1.0, 0.0],
                qpos[3 * t + 2],
            )
            .expect("box pose");
        }
        pusher_geom[0].pose = ColliderPose::from_translation([pusher_x, 0.0, PUSHER_Z]);

        // Build SAP inputs and sync sleep bits via AwakeBodyMask (zero heap alloc!).
        let mut sap_bodies = [
            SapBodyInput {
                filter: BodyFilterState::static_world(0, 1, 1),
                geoms: &floor_geom,
                always_colliding: false,
            },
            SapBodyInput {
                filter: BodyFilterState::dynamic(1, 1, 1),
                geoms: &box_geoms[0],
                always_colliding: false,
            },
            SapBodyInput {
                filter: BodyFilterState::dynamic(2, 1, 1),
                geoms: &box_geoms[1],
                always_colliding: false,
            },
            SapBodyInput {
                filter: BodyFilterState::dynamic(3, 1, 1),
                geoms: &box_geoms[2],
                always_colliding: false,
            },
            SapBodyInput {
                filter: BodyFilterState::dynamic(4, 1, 1),
                geoms: &box_geoms[3],
                always_colliding: false,
            },
            SapBodyInput {
                filter: BodyFilterState::dynamic(5, 1, 1),
                geoms: &box_geoms[4],
                always_colliding: false,
            },
            SapBodyInput {
                filter: BodyFilterState::mocap((NBOX + 1) as u32, 1, 1),
                geoms: &pusher_geom,
                always_colliding: false,
            },
        ];
        let mask = AwakeBodyMask::new(sleep.tree_asleep(), topo.body_tree_id()).expect("mask");
        let _ = mask.apply_to_sap_bodies(&mut sap_bodies).expect("sync sap");

        sap.detect_body_pairs(&sap_bodies, &filter, &mut sap_pairs)
            .expect("sap detect");

        let all_asleep_before = sleep.awake_lists().ntree_awake == 0;
        if all_asleep_before && sap_pairs.len() < sleeping_sap_pairs_min {
            sleeping_sap_pairs_min = sap_pairs.len();
        }

        // Evaluate active narrowphase contacts from SAP candidate pairs.
        contact_body_pairs.clear();
        for pair in &sap_pairs {
            let b1 = pair.hi as usize;
            let b2 = pair.lo as usize;
            if b1 == 0 && (1..=NBOX).contains(&b2) {
                let t = b2 - 1;
                if qpos[3 * t + 1] - HALF <= 1.0e-4 {
                    contact_body_pairs.push((0, b2));
                }
            } else if (1..=NBOX).contains(&b1) && (1..=NBOX).contains(&b2) {
                let ta = b1 - 1;
                let tb = b2 - 1;
                let dx = (qpos[3 * tb] - qpos[3 * ta]).abs();
                let dz = (qpos[3 * tb + 1] - qpos[3 * ta + 1]).abs();
                if dx < 2.0 * HALF && dz <= 2.0 * HALF + 1.0e-4 {
                    contact_body_pairs.push((b1, b2));
                }
            } else if (1..=NBOX).contains(&b1) && b2 == NBOX + 1 {
                let t = b1 - 1;
                let gap_x = (qpos[3 * t] - HALF) - (pusher_x + PUSHER_HALF_X);
                let dz = (qpos[3 * t + 1] - PUSHER_Z).abs();
                if gap_x <= 0.0 && dz < HALF + PUSHER_HALF_Z {
                    contact_body_pairs.push((b1, b2));
                }
            }
        }

        // Atomic O(|cycle|) wake cascade on collision with awake/mocap body!
        let woke = sleep
            .wake_from_contacts(&topo, sleep_cfg, &contact_body_pairs)
            .expect("wake collision");
        if woke > 0 {
            if wake_step.is_none() {
                wake_step = Some(step);
                woke_count_on_impact = woke;
            }
            // After waking a sleeping stack mid-step, re-collect full internal resting
            // contacts so the PGS solver has every active support constraint immediately!
            let mask_after =
                AwakeBodyMask::new(sleep.tree_asleep(), topo.body_tree_id()).expect("mask2");
            let _ = mask_after
                .apply_to_sap_bodies(&mut sap_bodies)
                .expect("sync sap2");
            sap.detect_body_pairs(&sap_bodies, &filter, &mut sap_pairs)
                .expect("sap detect2");
            contact_body_pairs.clear();
            for pair in &sap_pairs {
                let b1 = pair.hi as usize;
                let b2 = pair.lo as usize;
                if b1 == 0 && (1..=NBOX).contains(&b2) {
                    let t = b2 - 1;
                    if qpos[3 * t + 1] - HALF <= 1.0e-4 {
                        contact_body_pairs.push((0, b2));
                    }
                } else if (1..=NBOX).contains(&b1) && (1..=NBOX).contains(&b2) {
                    let ta = b1 - 1;
                    let tb = b2 - 1;
                    let dx = (qpos[3 * tb] - qpos[3 * ta]).abs();
                    let dz = (qpos[3 * tb + 1] - qpos[3 * ta + 1]).abs();
                    if dx < 2.0 * HALF && dz <= 2.0 * HALF + 1.0e-4 {
                        contact_body_pairs.push((b1, b2));
                    }
                } else if (1..=NBOX).contains(&b1) && b2 == NBOX + 1 {
                    let t = b1 - 1;
                    let gap_x = (qpos[3 * t] - HALF) - (pusher_x + PUSHER_HALF_X);
                    let dz = (qpos[3 * t + 1] - PUSHER_Z).abs();
                    if gap_x <= 0.0 && dz < HALF + PUSHER_HALF_Z {
                        contact_body_pairs.push((b1, b2));
                    }
                }
            }
        }

        // Discover canonical DSU islands over active contacts (2 rows: normal + tangent).
        couplings.clear();
        for (ci, &(b1, b2)) in contact_body_pairs.iter().enumerate() {
            let t1 = topo.body_tree_id()[b1];
            let t2 = topo.body_tree_id()[b2];
            couplings.push(ConstraintCoupling::contact(t1, t2, 2 * ci, 2));
        }
        let total_efc = 2 * contact_body_pairs.len();
        let _ = islands
            .discover(&dof_ranges, 3 * NBOX, total_efc, &couplings)
            .expect("discover");

        // Semi-implicit Euler gravity kick on AWAKE trees only (skipping sleeping trees!).
        for t in 0..NBOX {
            if sleep.is_tree_awake(t) {
                qvel[3 * t + 1] -= GRAVITY * DT;
            }
        }

        // Projected Gauss-Seidel normal + Coulomb friction impulse solver (accumulated impulses).
        if !contact_body_pairs.is_empty() {
            let mut jn_acc = [0.0f64; 32];
            let mut jt_acc = [0.0f64; 32];
            for _iter in 0..120 {
                for (ci, &(b1, b2)) in contact_body_pairs.iter().enumerate() {
                    if b1 == 0 && (1..=NBOX).contains(&b2) {
                        // Box on static floor (normal +z, tangent +x, arm r_z = -HALF).
                        let t = b2 - 1;
                        let pen = (HALF - qpos[3 * t + 1]).max(0.0);
                        let vn = qvel[3 * t + 1] - 0.2 * pen / DT;
                        let old_n = jn_acc[ci];
                        jn_acc[ci] = (old_n - vn / INV_M).max(0.0);
                        let djn = jn_acc[ci] - old_n;
                        qvel[3 * t + 1] += djn * INV_M;

                        // Tangent friction at bottom face contact point (r_z = -HALF).
                        let vt = qvel[3 * t] - HALF * qvel[3 * t + 2];
                        let k_t = INV_M + HALF * HALF * INV_I;
                        let old_t = jt_acc[ci];
                        let lim = MU * jn_acc[ci];
                        jt_acc[ci] = (old_t - vt / k_t).clamp(-lim, lim);
                        let djt = jt_acc[ci] - old_t;
                        qvel[3 * t] += djt * INV_M;
                        qvel[3 * t + 2] -= HALF * djt * INV_I;
                    } else if (1..=NBOX).contains(&b1) && (1..=NBOX).contains(&b2) {
                        // Stacked box b1 (below) and b2 (above).
                        let (lo, hi) = if qpos[3 * (b1 - 1) + 1] <= qpos[3 * (b2 - 1) + 1] {
                            (b1 - 1, b2 - 1)
                        } else {
                            (b2 - 1, b1 - 1)
                        };
                        let pen = (2.0 * HALF - (qpos[3 * hi + 1] - qpos[3 * lo + 1])).max(0.0);
                        let vn = (qvel[3 * hi + 1] - qvel[3 * lo + 1]) - 0.2 * pen / DT;
                        let old_n = jn_acc[ci];
                        jn_acc[ci] = (old_n - vn / (2.0 * INV_M)).max(0.0);
                        let djn = jn_acc[ci] - old_n;
                        qvel[3 * lo + 1] -= djn * INV_M;
                        qvel[3 * hi + 1] += djn * INV_M;

                        // Frictional shear transfer between top of `lo` (+HALF) and bottom of `hi` (-HALF).
                        let v_lo = qvel[3 * lo] + HALF * qvel[3 * lo + 2];
                        let v_hi = qvel[3 * hi] - HALF * qvel[3 * hi + 2];
                        let vt = v_hi - v_lo;
                        let k_t = 2.0 * (INV_M + HALF * HALF * INV_I);
                        let old_t = jt_acc[ci];
                        let lim = MU * jn_acc[ci];
                        jt_acc[ci] = (old_t - vt / k_t).clamp(-lim, lim);
                        let djt = jt_acc[ci] - old_t;
                        qvel[3 * lo] -= djt * INV_M;
                        qvel[3 * lo + 2] -= HALF * djt * INV_I;
                        qvel[3 * hi] += djt * INV_M;
                        qvel[3 * hi + 2] -= HALF * djt * INV_I;
                    } else if (1..=NBOX).contains(&b1) && b2 == NBOX + 1 {
                        // Mocap pusher striking left face of box b1 at z = PUSHER_Z.
                        let t = b1 - 1;
                        let rz = PUSHER_Z - qpos[3 * t + 1];
                        let pen = ((pusher_x + PUSHER_HALF_X) - (qpos[3 * t] - HALF)).max(0.0);
                        let v_box_x = qvel[3 * t] + rz * qvel[3 * t + 2];
                        let vn = (v_box_x - PUSHER_VX) - 0.2 * pen / DT;
                        let k_n = INV_M + rz * rz * INV_I;
                        let old_n = jn_acc[ci];
                        jn_acc[ci] = (old_n - vn / k_n).max(0.0);
                        let djn = jn_acc[ci] - old_n;
                        qvel[3 * t] += djn * INV_M;
                        qvel[3 * t + 2] += rz * djn * INV_I;
                    }
                }
            }
        }

        // Integrate only awake DOFs!
        for &dof in &sleep.awake_lists().dof_awake_ind {
            qpos[dof] += qvel[dof] * DT;
        }

        // Tick sleep hysteresis and link settled island into a single circular cycle.
        let nslept = sleep
            .step_sleep(
                &topo, sleep_cfg, &islands, &qpos, &mut qvel, None, &qfrc, &xfrc,
            )
            .expect("step_sleep");
        if nslept > 0 && sleep_step.is_none() {
            sleep_step = Some(step);
            tree_asleep_when_slept = sleep.tree_asleep().to_vec();
        }

        if sleep.snapshot_ptrs() != sleep_snap || islands.snapshot() != island_snap {
            ptrs_invariant = false;
        }
    }

    PalletRollout {
        qpos,
        qvel,
        sleep_step,
        wake_step,
        woke_count_on_impact,
        sleeping_sap_pairs_min,
        tree_asleep_when_slept,
        ptrs_invariant,
    }
}

#[test]
fn g2_five_box_stacked_pallet_wake_cascade_matches_always_awake_reference() {
    // Pusher starts at x = -0.80 (front edge -0.65), box left face at -0.25 ->
    // 0.40 m travel at 1.6 m/s => impact at t = 0.25 s = step 50.
    // Run 80 steps (0.40 s) so stack sleeps around step 8, sleeps quietly with 0 SAP
    // pairs through step 49, wakes atomically at step 50, and topples for 30 steps!
    let with_sleep = simulate_five_box_pallet(true, 80);
    let always_awake = simulate_five_box_pallet(false, 80);

    // 1. All 5 boxes entered a single circular sleeping cycle [1, 2, 3, 4, 0] well before impact.
    let s_step = with_sleep.sleep_step.expect("pallet should fall asleep");
    assert!(s_step < 20, "expected early settle, slept at step {s_step}");
    assert_eq!(with_sleep.tree_asleep_when_slept, vec![1, 2, 3, 4, 0]);
    assert_eq!(
        sleep_cycle_canonical_id(&with_sleep.tree_asleep_when_slept, 3).expect("cycle"),
        0
    );

    // 2. While asleep (before pusher reaches AABB), SAP emitted ZERO pairs!
    assert_eq!(
        with_sleep.sleeping_sap_pairs_min, 0,
        "SAP should skip all sleeping-vs-sleeping and sleeping-vs-floor pairs"
    );

    // 3. Exact collision step (~50) woke ALL 5 boxes in one atomic cycle cascade!
    let w_step = with_sleep.wake_step.expect("pallet should wake on impact");
    assert!(
        (48..=52).contains(&w_step),
        "expected wake on exact collision step ~50, got {w_step}"
    );
    assert_eq!(with_sleep.woke_count_on_impact, 5);

    // 4. Stack genuinely accelerated and acquired pitch topple velocity from impact!
    assert!(
        with_sleep.qpos[0] > 0.15,
        "bottom box did not displace: x={}",
        with_sleep.qpos[0]
    );
    assert!(
        with_sleep.qvel[2].abs() > 0.1,
        "bottom box did not receive topple angular velocity: w={}",
        with_sleep.qvel[2]
    );
    // Upper boxes also received shear impulse through the awake stack!
    assert!(with_sleep.qpos[3 * 4].abs() > 1.0e-4 || with_sleep.qvel[3 * 4].abs() > 1.0e-3);

    // 5. Parity against always-awake reference within sleep_tol (1e-3)!
    let mut max_q_diff = 0.0f64;
    let mut max_v_diff = 0.0f64;
    for (a, b) in with_sleep.qpos.iter().zip(always_awake.qpos.iter()) {
        max_q_diff = max_q_diff.max((a - b).abs());
    }
    for (a, b) in with_sleep.qvel.iter().zip(always_awake.qvel.iter()) {
        max_v_diff = max_v_diff.max((a - b).abs());
    }
    assert!(
        max_q_diff < 1.0e-3,
        "pallet qpos diverged from always-awake reference: max_diff={max_q_diff:.3e}"
    );
    assert!(
        max_v_diff < 1.0e-3,
        "pallet qvel diverged from always-awake reference: max_diff={max_v_diff:.3e}"
    );

    // 6. Zero heap allocations across the entire settle -> sleep -> wake -> topple rollout!
    assert!(
        with_sleep.ptrs_invariant,
        "SleepState or IslandWorkspace reallocated during warm rollout"
    );
}

#[test]
fn g0_dimension_safe_spinning_light_rod_threshold() {
    // Rod radius r = 2.0 m, sleep_tol_mps = 0.01 m/s.
    let topo = SleepTopology::new(
        vec![TreeSleepDesc {
            body_start: 0,
            body_count: 1,
            qpos_start: 0,
            qpos_count: 1,
            dof_start: 0,
            dof_count: 1,
            policy: SleepPolicy::Auto,
        }],
        vec![0],
        vec![0],
        vec![0],
        vec![false],
        vec![0],
        vec![2.0], // characteristic radius r = 2.0 m
        Vec::new(),
        1,
    )
    .expect("rod topo");
    let cfg = SleepConfig {
        enabled: true,
        sleep_tol_mps: 0.01,
        min_awake_steps: 5,
        ..SleepConfig::default()
    };
    let mut sleep = SleepState::new(&topo, cfg).expect("sleep");
    let mut islands = IslandWorkspace::default();
    let ranges = [TreeDofRange::new(0, 1)];
    let _ = islands.discover(&ranges, 1, 0, &[]).expect("disc");

    let qpos = [0.0];
    let qfrc = [0.0];
    let xfrc = [0.0; 6];

    // Exact spec case: omega = 0.01 rad/s -> v_tip = 2.0 * 0.01 = 0.02 m/s > 0.01 m/s -> AWAKE.
    assert!(!weighted_velocity_below_tol(&[0.01], &[2.0], 0.01).expect("check"));
    let mut qvel = [0.01];
    for _ in 0..15 {
        let slept = sleep
            .step_sleep(&topo, cfg, &islands, &qpos, &mut qvel, None, &qfrc, &xfrc)
            .expect("step");
        assert_eq!(slept, 0);
        assert!(sleep.is_tree_awake(0));
        assert_eq!(sleep.tree_asleep()[0], cfg.fully_awake_value());
    }

    // Sub-raw-tol case: omega = 0.006 rad/s (< 0.01 raw!), yet v_tip = 0.012 m/s > 0.01 m/s!
    // A naive raw |qvel| check would FALSELY sleep this rod.
    qvel[0] = 0.006;
    for _ in 0..15 {
        let slept = sleep
            .step_sleep(&topo, cfg, &islands, &qpos, &mut qvel, None, &qfrc, &xfrc)
            .expect("step");
        assert_eq!(slept, 0);
        assert!(sleep.is_tree_awake(0));
    }

    // Damped below linear threshold: omega = 0.004 rad/s -> v_tip = 0.008 m/s < 0.01 m/s -> SLEEPS!
    qvel[0] = 0.004;
    let mut total_slept = 0usize;
    for _ in 0..cfg.min_awake_steps {
        total_slept += sleep
            .step_sleep(&topo, cfg, &islands, &qpos, &mut qvel, None, &qfrc, &xfrc)
            .expect("settle");
    }
    assert_eq!(total_slept, 1);
    assert_eq!(sleep.tree_asleep(), &[0]); // 1-tree self-cycle
    assert_eq!(qvel[0], 0.0); // zeroed on sleep entry

    // NaN velocity must fail closed (never falsely return true!).
    assert_eq!(
        weighted_velocity_below_tol(&[f64::NAN], &[2.0], 0.01).unwrap_err(),
        SleepError::NonFiniteInput {
            field: "qvel",
            index: 0,
        }
    );
}

#[test]
fn g0_island_determinism_under_shuffled_edges_and_single_island_zero_copy() {
    // 9 dynamic trees with varied DOF counts (total 27 DOFs).
    let dof_counts = [3, 2, 6, 1, 4, 3, 2, 5, 1];
    let mut ranges = Vec::with_capacity(dof_counts.len());
    let mut acc = 0usize;
    for &c in &dof_counts {
        ranges.push(TreeDofRange::new(acc, c));
        acc += c;
    }
    let total_dofs = acc;
    let tendon_trees = [7i32, 2, 5]; // hyperedge merging {2, 5, 7}
    let flex_trees = [STATIC_TREE, 6, 4]; // hyperedge merging {4, 6}, ignoring -1

    let base_couplings = vec![
        // Component A: {0, 3}
        ConstraintCoupling::contact(3, 0, 0, 3),
        ConstraintCoupling::contact(STATIC_TREE, 0, 3, 2),
        // Component B: {1} (singleton against static floor — must NOT merge with {0, 3}!)
        ConstraintCoupling::contact(1, STATIC_TREE, 5, 2),
        // Component C: {2, 5, 7} via multi-tree tendon + contact
        ConstraintCoupling::multi(CouplingKind::Tendon, &tendon_trees, true, 7, 1),
        ConstraintCoupling::equality(5, 7, true, 8, 3),
        // Component D: {4, 6} via flex hyperedge
        ConstraintCoupling::multi(CouplingKind::Flex, &flex_trees, true, 11, 2),
        // Inactive equality between tree 1 and tree 8: MUST NOT merge or activate tree 8!
        ConstraintCoupling::equality(1, 8, false, 13, 2),
        // Static-only edge (-1, -1): ignored safely.
        ConstraintCoupling::contact(STATIC_TREE, STATIC_TREE, 15, 1),
    ];
    let total_efc = 16;

    let mut ws_ref = IslandWorkspace::with_capacity(9, total_dofs, total_efc);
    let summary_ref = ws_ref
        .discover(&ranges, total_dofs, total_efc, &base_couplings)
        .expect("ref discover");

    assert_eq!(summary_ref.nisland, 4);
    assert_eq!(ws_ref.tree_island(), &[0, 1, 2, 0, 3, 2, 3, 2, NO_ISLAND]);
    assert_eq!(ws_ref.island_trees(0), &[0, 3]);
    assert_eq!(ws_ref.island_trees(1), &[1]);
    assert_eq!(ws_ref.island_trees(2), &[2, 5, 7]);
    assert_eq!(ws_ref.island_trees(3), &[4, 6]);
    assert_eq!(ws_ref.unconstrained_trees(), &[8]);
    assert!(!summary_ref.efc_aliased);
    assert!(!summary_ref.dof_aliased);

    // Shuffle edge arrival order & flip pair endpoints across 24 permutations.
    let mut rng = Xorshift64(0x9E37_79B9_7F4A_7C15);
    let mut ws_perm = IslandWorkspace::with_capacity(9, total_dofs, total_efc);
    let _ = ws_perm
        .discover(&ranges, total_dofs, total_efc, &base_couplings)
        .expect("warm perm");
    let snap = ws_perm.snapshot();

    for _ in 0..24 {
        let mut perm = base_couplings.clone();
        rng.shuffle(&mut perm);
        for c in &mut perm {
            if let fs_mbd::articulated::islands::CouplingTrees::Pair([a, b]) = c.trees {
                let flip = (rng.next_u64() & 1) == 1;
                if flip {
                    c.trees = fs_mbd::articulated::islands::CouplingTrees::Pair([b, a]);
                }
            }
        }
        let s = ws_perm
            .discover(&ranges, total_dofs, total_efc, &perm)
            .expect("perm discover");
        assert_eq!(s, summary_ref);
        assert_eq!(ws_perm.tree_island(), ws_ref.tree_island());
        assert_eq!(ws_perm.map_itree2tree(), ws_ref.map_itree2tree());
        assert_eq!(ws_perm.map_idof2dof(), ws_ref.map_idof2dof());
        assert_eq!(ws_perm.map_dof2idof(), ws_ref.map_dof2idof());
        assert_eq!(ws_perm.map_iefc2efc(), ws_ref.map_iefc2efc());
        assert_eq!(ws_perm.map_efc2iefc(), ws_ref.map_efc2iefc());
        assert_eq!(ws_perm.island_ntree(), ws_ref.island_ntree());
        assert_eq!(ws_perm.island_nv(), ws_ref.island_nv());
        assert_eq!(ws_perm.island_nefc(), ws_ref.island_nefc());
        assert_eq!(
            ws_perm.snapshot(),
            snap,
            "workspace reallocated on warm perm"
        );
    }

    // Verify gathered read + scatter round-trip when nisland > 1.
    let mut global_efc: Vec<f64> = (0..total_efc).map(|i| (i as f64) * 10.0).collect();
    let mut scratch: Vec<f64> = Vec::new();
    let view = ws_ref
        .borrow_or_gather_efc(&global_efc, 2, &mut scratch)
        .expect("gather efc");
    assert!(!view.is_aliased());
    assert_eq!(view.as_slice(), &[70.0, 80.0, 90.0, 100.0]);
    ws_ref
        .scatter_efc(2, &[700.0, 800.0, 900.0, 1000.0], &mut global_efc)
        .expect("scatter");
    assert_eq!(&global_efc[7..11], &[700.0, 800.0, 900.0, 1000.0]);

    // Single-island ZERO-COPY aliasing check (even when edges arrive in reverse order!).
    let single_ranges = [TreeDofRange::new(0, 6), TreeDofRange::new(6, 4)];
    let single_edges = [
        ConstraintCoupling::contact(1, 0, 3, 3),
        ConstraintCoupling::contact(0, STATIC_TREE, 0, 3),
    ];
    let mut ws_single = IslandWorkspace::default();
    let s1 = ws_single
        .discover(&single_ranges, 10, 6, &single_edges)
        .expect("single");
    assert_eq!(s1.nisland, 1);
    assert!(s1.efc_aliased);
    assert!(s1.dof_aliased);

    let mut efc_buf = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let dof_buf = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0];
    let mut untouched_scratch: Vec<f64> = Vec::new();

    let efc_view = ws_single
        .borrow_or_gather_efc(&efc_buf, 0, &mut untouched_scratch)
        .expect("alias efc");
    assert!(matches!(efc_view, IslandSlice::Aliased(_)));
    assert!(core::ptr::eq(efc_view.as_ptr(), efc_buf.as_ptr()));
    assert_eq!(untouched_scratch.capacity(), 0);

    let dof_view = ws_single
        .borrow_or_gather_dof(&dof_buf, 0, &mut untouched_scratch)
        .expect("alias dof");
    assert!(matches!(dof_view, IslandSlice::Aliased(_)));
    assert!(core::ptr::eq(dof_view.as_ptr(), dof_buf.as_ptr()));
    assert_eq!(untouched_scratch.capacity(), 0);

    let efc_base = efc_buf.as_ptr();
    let mut efc_mut = ws_single
        .borrow_or_gather_efc_mut(&mut efc_buf, 0, &mut untouched_scratch)
        .expect("alias efc mut");
    assert!(matches!(efc_mut, IslandSliceMut::Aliased(_)));
    assert!(core::ptr::eq(efc_mut.as_ptr(), efc_base));
    efc_mut.as_mut_slice()[2] = 99.0;
    assert_eq!(efc_buf[2], 99.0);
    assert_eq!(untouched_scratch.capacity(), 0);

    // Standalone DSU helper sanity & error refusal.
    let mut parent = [NO_ISLAND; 3];
    let mut isl = [NO_ISLAND; 3];
    assert!(dsu_merge(&mut parent, 2, 0).expect("merge"));
    assert_eq!(parent[2], 0);
    assert!(!dsu_merge(&mut parent, STATIC_TREE, STATIC_TREE).expect("static"));
    assert_eq!(
        dsu_assign(&mut isl, &mut parent, &[3, 3, 3]).expect("assign"),
        (1, 6)
    );
    assert_eq!(isl, [0, NO_ISLAND, 0]);
    assert!(matches!(
        dsu_merge(&mut parent, 9, 0),
        Err(IslandError::TreeIndexOutOfBounds {
            tree: 9,
            tree_count: 3
        })
    ));
}

#[test]
fn g0_corrupted_sleep_cycle_fails_closed_without_infinite_loop() {
    // 1. Out-of-bounds positive link.
    let mut oob = [1, 99, 0];
    assert_eq!(
        validate_sleep_cycles(&oob).unwrap_err(),
        SleepError::CorruptedCycleLink {
            tree: 1,
            next: 99,
            tree_count: 3,
        }
    );
    assert!(wake_island_cycle(&mut oob, 0, -11).is_err());
    assert_eq!(oob, [1, 99, 0], "must not partially mutate on error");

    // 2. Dangling link into an awake tree (-5).
    let mut dangling = [1, -5, 0];
    assert_eq!(
        sleep_cycle_canonical_id(&dangling, 0).unwrap_err(),
        SleepError::CorruptedCycleLink {
            tree: 1,
            next: -5,
            tree_count: 3,
        }
    );
    assert!(wake_island_cycle(&mut dangling, 0, -11).is_err());
    assert_eq!(dangling, [1, -5, 0]);

    // 3. Rho / lasso shape: 0 -> 1 -> 2 -> 1 (infinite loop without step bound!).
    let mut lasso = [1, 2, 1];
    assert_eq!(
        sleep_cycle_canonical_id(&lasso, 0).unwrap_err(),
        SleepError::CycleLengthExceeded {
            start_tree: 0,
            tree_count: 3,
        }
    );
    assert_eq!(
        validate_sleep_cycles(&lasso).unwrap_err(),
        SleepError::CycleLengthExceeded {
            start_tree: 0,
            tree_count: 3,
        }
    );
    assert!(wake_island_cycle(&mut lasso, 0, -11).is_err());
    assert_eq!(lasso, [1, 2, 1], "atomic fail-closed preserved slice");

    // 4. Snapshot decoder refuses NaN, inf, fractional, out-of-range, and lasso words.
    assert!(decode_sleep_word(0, f64::NAN).is_err());
    assert!(decode_sleep_word(0, f64::INFINITY).is_err());
    assert!(decode_sleep_word(0, 1.5).is_err());
    assert!(decode_sleep_word(0, 1.0e12).is_err());
    assert_eq!(
        decode_sleep_word(0, encode_sleep_word(-11)).expect("ok"),
        -11
    );
    assert_eq!(decode_sleep_word(0, -0.0).expect("-0 ok"), 0);

    let (topo, _) = build_pallet_topology(3);
    let mut state = SleepState::new(&topo, SleepConfig::default()).expect("state");
    let before = state.tree_asleep().to_vec();
    assert_eq!(
        state
            .unpack_sleep_words(&topo, &[1.0, 2.0, 1.0], &[0.0; 9], &[])
            .unwrap_err(),
        SleepError::CycleLengthExceeded {
            start_tree: 0,
            tree_count: 3,
        }
    );
    assert_eq!(state.tree_asleep(), before.as_slice());
}

#[test]
fn g0_wake_triggers_policy_forces_actuator_qpos_equality_tendon_and_sensors() {
    // 3 dynamic 1-DOF trees (bodies 1, 2, 3), static floor (0), mocap (4), 1 actuator on tree 0.
    let mut topo = SleepTopology::new(
        vec![
            TreeSleepDesc {
                body_start: 1,
                body_count: 1,
                qpos_start: 0,
                qpos_count: 1,
                dof_start: 0,
                dof_count: 1,
                policy: SleepPolicy::Allowed,
            },
            TreeSleepDesc {
                body_start: 2,
                body_count: 1,
                qpos_start: 1,
                qpos_count: 1,
                dof_start: 1,
                dof_count: 1,
                policy: SleepPolicy::Auto,
            },
            TreeSleepDesc {
                body_start: 3,
                body_count: 1,
                qpos_start: 2,
                qpos_count: 1,
                dof_start: 2,
                dof_count: 1,
                policy: SleepPolicy::Never,
            },
        ],
        vec![-1, 0, 1, 2, -1],
        vec![0, 0, 0, 0, 0],
        vec![0, 1, 2, 3, 4],
        vec![false, false, false, false, true],
        vec![1, 2, 3],
        vec![1.0, 1.0, 1.0],
        vec![0], // actuator 0 acts on tree 0
        3,
    )
    .expect("topo");
    let cfg = SleepConfig {
        enabled: true,
        sleep_tol_mps: 1.0e-3,
        min_awake_steps: 2,
        actuator_change_tol: 1.0e-6,
        force_zero_tol: 0.0,
    };
    let mut st = SleepState::new(&topo, cfg).expect("st");
    let mut isl = IslandWorkspace::default();
    let ranges = [
        TreeDofRange::new(0, 1),
        TreeDofRange::new(1, 1),
        TreeDofRange::new(2, 1),
    ];
    let mut qpos = [0.0; 3];
    let mut qvel = [0.0; 3];
    let mut ctrl = [0.0];
    let mut qfrc = [0.0; 3];
    let mut xfrc = [0.0; 30];

    // Couple trees 0 & 1 into a 2-tree island; tree 2 has SleepPolicy::Never.
    // min_awake_steps == 2 ticks -3 -> -2 -> -1 -> sleep in exact 2 calls.
    let _ = isl
        .discover(&ranges, 3, 1, &[ConstraintCoupling::contact(0, 1, 0, 1)])
        .expect("disc");
    for _ in 0..cfg.min_awake_steps {
        let _ = st
            .step_sleep(&topo, cfg, &isl, &qpos, &mut qvel, None, &qfrc, &xfrc)
            .expect("sleep");
    }
    assert_eq!(st.tree_asleep()[0], 1);
    assert_eq!(st.tree_asleep()[1], 0);
    assert!(st.is_tree_awake(2), "SleepPolicy::Never must stay awake");

    // Sensor skipping: body 1 & 2 asleep -> skipped; body 1 & mocap 4 -> evaluated!
    assert!(!st.awake_lists().should_eval_sensor(Some(1), None));
    assert!(!st.awake_lists().should_eval_sensor(Some(1), Some(0)));
    assert!(st.awake_lists().should_eval_sensor(Some(1), Some(4)));
    assert!(st.awake_lists().should_eval_sensor(Some(3), None));
    assert_eq!(st.awake_lists().body_status[4], BodySleepStatus::Awake);
    assert_eq!(st.awake_lists().body_status[0], BodySleepStatus::Static);

    // 1. Actuator ctrl change wakes ENTIRE cycle {0, 1}.
    ctrl[0] = 0.05;
    assert_eq!(
        st.wake_from_user_and_forces(&topo, cfg, &qpos, &qvel, &ctrl, &qfrc, &xfrc)
            .expect("act wake"),
        2
    );
    assert!(st.is_tree_awake(0) && st.is_tree_awake(1));

    // Re-sleep {0, 1} as cycle [1, 0, -3].
    st.set_tree_asleep(&topo, &[1, 0, -3], &qpos, &ctrl)
        .expect("resleep");

    // 2. Manual qpos mutation on tree 1 wakes ENTIRE cycle {0, 1}.
    qpos[1] = 1.0e-4;
    assert_eq!(
        st.wake_from_user_and_forces(&topo, cfg, &qpos, &qvel, &ctrl, &qfrc, &xfrc)
            .expect("qpos wake"),
        2
    );

    // 3. External xfrc_applied on tree 0 wakes cycle {0, 1}.
    st.set_tree_asleep(&topo, &[1, 0, -3], &qpos, &ctrl)
        .expect("resleep");
    xfrc[6 + 3] = 0.25;
    assert_eq!(
        st.wake_from_user_and_forces(&topo, cfg, &qpos, &qvel, &ctrl, &qfrc, &xfrc)
            .expect("xfrc wake"),
        2
    );
    xfrc[6 + 3] = 0.0;

    // 4. Applied qfrc wakes cycle {0, 1}.
    st.set_tree_asleep(&topo, &[1, 0, -3], &qpos, &ctrl)
        .expect("resleep");
    qfrc[1] = -0.1;
    assert_eq!(
        st.wake_from_user_and_forces(&topo, cfg, &qpos, &qvel, &ctrl, &qfrc, &xfrc)
            .expect("qfrc wake"),
        2
    );
    qfrc[1] = 0.0;

    // 5. Inactive equality does NOT wake; active equality to awake tree 2 DOES wake {0, 1}.
    st.set_tree_asleep(&topo, &[1, 0, -3], &qpos, &ctrl)
        .expect("resleep");
    assert_eq!(
        st.wake_from_equalities(&topo, cfg, &[(1, 3, false)])
            .expect("inact eq"),
        0
    );
    assert_eq!(
        st.wake_from_equalities(&topo, cfg, &[(1, 3, true)])
            .expect("act eq"),
        2
    );

    // 6. Active tendon between distinct sleeping cycles {0->0} and {1->1} wakes BOTH.
    st.set_tree_asleep(&topo, &[0, 1, -3], &qpos, &ctrl)
        .expect("resleep distinct");
    assert_eq!(
        st.wake_from_tendons(&topo, cfg, &[(&[0, 1], true)])
            .expect("tendon"),
        2
    );

    // 7. AutoNever policy triggers wake on sweep.
    st.set_tree_asleep(&topo, &[1, 0, -3], &qpos, &ctrl)
        .expect("resleep policy");
    topo.set_tree_policy(0, SleepPolicy::AutoNever)
        .expect("set policy");
    assert_eq!(
        st.wake_from_user_and_forces(&topo, cfg, &qpos, &qvel, &ctrl, &qfrc, &xfrc)
            .expect("policy wake"),
        2
    );
}

#[test]
fn g5_statemask_sleep_checkpoint_resume_bit_exact() {
    let model = Arc::new(two_link_model());
    let layout = StateLayout::for_articulated_model(&model, false).with_sleep(1);
    let topo = SleepTopology::for_articulated_model(
        &model,
        false,
        vec![0.4, 0.25],
        layout.nu,
        SleepPolicy::Auto,
    )
    .expect("model sleep topo");
    let cfg = SleepConfig {
        enabled: true,
        sleep_tol_mps: 0.02,
        min_awake_steps: 6,
        ..SleepConfig::default()
    };
    let ranges = [TreeDofRange::new(0, 2)];

    let mut data_a = ArticulatedData::with_layout(Arc::clone(&model), layout, false).expect("da");
    let mut sleep_a = SleepState::new(&topo, cfg).expect("sa");
    let mut isl_a = IslandWorkspace::default();

    // Advance 3 quiet steps so tree 0 is MID-SETTLE (tree_asleep = -4, neither -7 nor asleep!).
    data_a.qpos.copy_from_slice(&[0.25, -0.40]);
    data_a.qvel.copy_from_slice(&[0.005, -0.004]);
    let _ = isl_a.discover(&ranges, 2, 0, &[]).expect("d");
    for _ in 0..3 {
        data_a.time += 0.01;
        let _ = sleep_a
            .step_sleep(
                &topo,
                cfg,
                &isl_a,
                &data_a.qpos,
                &mut data_a.qvel,
                None,
                &data_a.qfrc_applied,
                &data_a.xfrc_applied,
            )
            .expect("step");
    }
    assert_eq!(sleep_a.tree_asleep(), &[-4]);

    // Sync into ArticulatedData::sleep and snapshot via StateMask::INTEGRATION!
    sleep_a.sync_to_data(&mut data_a).expect("sync");
    let mut snap_buf = vec![0.0; data_a.state_size(StateMask::INTEGRATION)];
    data_a
        .get_state(StateMask::INTEGRATION, &mut snap_buf)
        .expect("get_state");

    // Extract StateMask::SLEEP slice independently using StateLayout::extract_state.
    let mut sleep_only = [0.0; 1];
    layout
        .extract_state(
            &snap_buf,
            StateMask::INTEGRATION,
            &mut sleep_only,
            StateMask::SLEEP,
        )
        .expect("extract sleep");
    assert_eq!(sleep_only[0].to_bits(), (-4.0_f64).to_bits());

    // Restore into a scrambled second world `data_b` + `sleep_b`.
    let mut data_b = ArticulatedData::with_layout(Arc::clone(&model), layout, false).expect("db");
    data_b.time = 999.0;
    data_b.qpos.copy_from_slice(&[3.0, -2.0]);
    data_b.qvel.copy_from_slice(&[9.0, 9.0]);
    data_b.sleep[0] = 0.0;
    let mut sleep_b = SleepState::new(&topo, cfg).expect("sb");

    data_b
        .set_state(StateMask::INTEGRATION, &snap_buf)
        .expect("set_state");
    sleep_b.restore_from_data(&topo, &data_b).expect("restore");
    assert_eq!(sleep_b.tree_asleep(), sleep_a.tree_asleep());
    assert_eq!(sleep_b.awake_lists(), sleep_a.awake_lists());

    // Continue both worlds across: finish settling -> sleep entry -> actuator wake -> re-settle!
    let mut isl_b = IslandWorkspace::default();
    let _ = isl_b.discover(&ranges, 2, 0, &[]).expect("db");
    for step in 0..16 {
        if step == 6 {
            // Wake both via identical actuator step while asleep.
            assert!(sleep_a.is_tree_asleep(0) && sleep_b.is_tree_asleep(0));
            data_a.ctrl[0] = 0.125;
            data_b.ctrl[0] = 0.125;
        }
        data_a.time += 0.01;
        data_b.time += 0.01;
        let wa = sleep_a
            .wake_from_user_and_forces(
                &topo,
                cfg,
                &data_a.qpos,
                &data_a.qvel,
                &data_a.ctrl,
                &data_a.qfrc_applied,
                &data_a.xfrc_applied,
            )
            .expect("wa");
        let wb = sleep_b
            .wake_from_user_and_forces(
                &topo,
                cfg,
                &data_b.qpos,
                &data_b.qvel,
                &data_b.ctrl,
                &data_b.qfrc_applied,
                &data_b.xfrc_applied,
            )
            .expect("wb");
        assert_eq!(wa, wb);

        for &d in &sleep_a.awake_lists().dof_awake_ind {
            data_a.qvel[d] *= 0.9;
            data_a.qpos[d] += data_a.qvel[d] * 0.01;
        }
        for &d in &sleep_b.awake_lists().dof_awake_ind {
            data_b.qvel[d] *= 0.9;
            data_b.qpos[d] += data_b.qvel[d] * 0.01;
        }
        let sa = sleep_a
            .step_sleep(
                &topo,
                cfg,
                &isl_a,
                &data_a.qpos,
                &mut data_a.qvel,
                None,
                &data_a.qfrc_applied,
                &data_a.xfrc_applied,
            )
            .expect("sa");
        let sb = sleep_b
            .step_sleep(
                &topo,
                cfg,
                &isl_b,
                &data_b.qpos,
                &mut data_b.qvel,
                None,
                &data_b.qfrc_applied,
                &data_b.xfrc_applied,
            )
            .expect("sb");
        assert_eq!(sa, sb);
        assert_eq!(sleep_a.tree_asleep(), sleep_b.tree_asleep());
        assert_eq!(sleep_a.awake_lists(), sleep_b.awake_lists());
        sleep_a.sync_to_data(&mut data_a).expect("sync a");
        sleep_b.sync_to_data(&mut data_b).expect("sync b");
        assert_eq!(data_a.time.to_bits(), data_b.time.to_bits());
        assert_eq!(data_a.sleep[0].to_bits(), data_b.sleep[0].to_bits());
        for k in 0..2 {
            assert_eq!(data_a.qpos[k].to_bits(), data_b.qpos[k].to_bits());
            assert_eq!(data_a.qvel[k].to_bits(), data_b.qvel[k].to_bits());
        }
    }
}

#[test]
fn g0_broad_phase_awake_adapter_skips_sleeping_and_keeps_mocap() {
    // Bodies: 0 = static floor, 1 = sleeping box A (tree 0), 2 = sleeping box B (tree 1),
    // 3 = awake box C (tree 2), 4 = mocap pusher (-1, is_mocap = true).
    let tree_asleep = [1i32, 0, -11];
    let body_tree_id = [-1i32, 0, 1, 2, -1];

    let mut filters = [
        BodyFilterState::static_world(0, 1, 1),
        BodyFilterState::dynamic(1, 1, 1),
        BodyFilterState::dynamic(2, 1, 1),
        BodyFilterState::dynamic(3, 1, 1),
        BodyFilterState::mocap(4, 1, 1),
    ];
    let counts = sync_filter_sleep_states(&tree_asleep, &body_tree_id, &mut filters).expect("sync");
    assert_eq!(
        counts,
        AwakeSyncCounts {
            awake: 1,
            asleep: 2,
            static_world: 1,
            mocap: 1,
        }
    );
    assert_eq!(filters[0].sleep_state, BroadPhaseSleepState::Static);
    assert_eq!(filters[1].sleep_state, BroadPhaseSleepState::Asleep);
    assert_eq!(filters[2].sleep_state, BroadPhaseSleepState::Asleep);
    assert_eq!(filters[3].sleep_state, BroadPhaseSleepState::Awake);
    assert_eq!(filters[4].sleep_state, BroadPhaseSleepState::Static);
    assert!(filters[4].is_active_mocap());

    assert!(should_skip_sleeping_pair(&filters[1], &filters[2])); // asleep-asleep -> skip
    assert!(should_skip_sleeping_pair(&filters[1], &filters[0])); // asleep-static -> skip
    assert!(!should_skip_sleeping_pair(&filters[1], &filters[3])); // asleep-awake -> keep
    assert!(!should_skip_sleeping_pair(&filters[1], &filters[4])); // asleep-mocap -> KEEP!

    // End-to-end SAP check with all 5 bodies overlapping at the origin.
    let g_box = |id| {
        [SapGeomInput {
            geom_id: id,
            shape: SapGeomShape::Sphere { radius: 0.5 },
            pose: ColliderPose::IDENTITY,
            contype: 1,
            conaffinity: 1,
            margin: 0.0,
            gap: 0.0,
        }]
    };
    let g0 = g_box(0);
    let g1 = g_box(1);
    let g2 = g_box(2);
    let g3 = g_box(3);
    let g4 = g_box(4);
    let sap_bodies = [
        SapBodyInput {
            filter: filters[0],
            geoms: &g0,
            always_colliding: false,
        },
        SapBodyInput {
            filter: filters[1],
            geoms: &g1,
            always_colliding: false,
        },
        SapBodyInput {
            filter: filters[2],
            geoms: &g2,
            always_colliding: false,
        },
        SapBodyInput {
            filter: filters[3],
            geoms: &g3,
            always_colliding: false,
        },
        SapBodyInput {
            filter: filters[4],
            geoms: &g4,
            always_colliding: false,
        },
    ];
    let mut sap = SapBroadPhase::default();
    let mut pairs = Vec::new();
    sap.detect_body_pairs(&sap_bodies, &CollisionFilter::new(true, true), &mut pairs)
        .expect("sap");

    assert!(
        !pairs.contains(&CanonicalPair::new(1, 2)),
        "asleep-asleep leaked"
    );
    assert!(
        !pairs.contains(&CanonicalPair::new(0, 1)),
        "asleep-static leaked"
    );
    assert!(
        !pairs.contains(&CanonicalPair::new(0, 2)),
        "asleep-static leaked"
    );
    assert!(
        pairs.contains(&CanonicalPair::new(1, 4)),
        "asleep-mocap dropped!"
    );
    assert!(
        pairs.contains(&CanonicalPair::new(2, 4)),
        "asleep-mocap dropped!"
    );
    assert!(
        pairs.contains(&CanonicalPair::new(1, 3)),
        "asleep-awake dropped!"
    );
    assert!(
        pairs.contains(&CanonicalPair::new(0, 3)),
        "awake-static dropped!"
    );
    assert!(
        pairs.contains(&CanonicalPair::new(3, 4)),
        "awake-mocap dropped!"
    );

    // Error refusals.
    assert_eq!(
        AwakeBodyMask::new(&tree_asleep, &[0, 5]).unwrap_err(),
        AwakeAdapterError::TreeIndexOutOfBounds {
            body_index: 1,
            tree_id: 5,
            tree_count: 3,
        }
    );
    let mask = AwakeBodyMask::new(&tree_asleep, &body_tree_id).expect("ok");
    assert!(matches!(
        mask.sleep_state_for_body(9),
        Err(AwakeAdapterError::BodyIndexOutOfBounds {
            body_index: 9,
            body_count: 5
        })
    ));
    let mut short = [BodyFilterState::dynamic(1, 1, 1)];
    assert!(matches!(
        mask.apply_to_filter_states(&mut short),
        Err(AwakeAdapterError::LengthMismatch {
            expected: 5,
            actual: 1,
            ..
        })
    ));
}
