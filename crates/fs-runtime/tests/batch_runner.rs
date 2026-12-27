#![forbid(unsafe_code)]
//! Gauntlet G0 / G4 / G5 & throughput receipt suite for `fs_runtime::batch::BatchRunner`
//! (`frankensim-mujoco-robotics-k6d9k.32`).

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, RunId, StreamKey};
use fs_runtime::batch::{
    ActuatorSpec, BATCH_RNG_KERNEL_ID, BatchAssets, BatchConfig, BatchError, BatchJointKind,
    BatchKeyframe, BatchModelSpec, BatchRecordSpec, BatchRolloutControls, BatchRunner,
    BatchSleepConfig, BatchSleepPolicy, BatchStage, BatchStateMask, BatchWorldModel, BodySpec,
    BvhNodeAsset, DEFAULT_MAX_THREADS_CAP, DivergenceGuard, ElevatedThreadBudget, GeomSpec,
    GlobalContactPoolConfig, HeightFieldAsset, JointSpec, MeshAsset, ModelField, OctreeNodeAsset,
    ResetKey, SetConstGroup, SetConstGroupMask, WorldFailure, WorldRngStream, WorldStatus,
    f64_slice_bits_eq, philox4x32_10,
};

fn make_shared_assets() -> BatchAssets {
    let hf = HeightFieldAsset {
        rows: 5,
        cols: 5,
        origin_x: -4.0,
        origin_y: -4.0,
        size_x: 8.0,
        size_y: 8.0,
        base_z: 0.0,
        elevations: (0..25)
            .map(|i| {
                let r = (i / 5) as f64;
                let c = (i % 5) as f64;
                0.005 * ((r - 2.0) * 0.5 + (c - 2.0) * 0.25)
            })
            .collect(),
    };
    BatchAssets {
        meshes: Arc::from([MeshAsset {
            name: "foot_pad".to_owned(),
            vertices: vec![0.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0, 0.03, 0.0],
            indices: vec![0, 1, 2],
        }]),
        hfields: Arc::from([hf]),
        bvhs: Arc::from([BvhNodeAsset {
            aabb: [0.0, 0.0, 0.2, 0.5, 0.4, 0.4],
            left: -1,
            right: -1,
            leaf_id: 0,
        }]),
        octrees: Arc::from([OctreeNodeAsset {
            center: [0.0, 0.0, 0.0],
            half_size: 1.0,
            children: [-1; 8],
            sdf: 0.1,
        }]),
    }
}

/// 14-DOF free-floating quadruped `Q` (trunk + 4 x 2-hinge legs, 8 PD actuators, 5 geoms).
fn quadruped_spec(trunk_z: f64, use_hfield: bool, assets: BatchAssets) -> BatchModelSpec {
    let mut bodies = vec![BodySpec {
        parent: None,
        pos: [0.0, 0.0, trunk_z],
        quat: [1.0, 0.0, 0.0, 0.0],
        ipos: [0.01, -0.005, 0.015],
        mass: 6.5,
        inertia: [0.08, 0.14, 0.16],
        gravcomp: 0.0,
        sleep_policy: BatchSleepPolicy::Auto,
    }];
    let mut joints = vec![JointSpec {
        body: 0,
        kind: BatchJointKind::Free,
        axis: [0.0, 0.0, 1.0],
        armature: 0.0,
        damping: 0.0,
        stiffness: 0.0,
        spring_ref: 0.0,
        frictionloss: 0.0,
        qpos0: vec![0.0, 0.0, trunk_z, 1.0, 0.0, 0.0, 0.0],
        qpos_spring: Vec::new(),
    }];
    let mut actuators = Vec::new();
    let mut geoms = vec![GeomSpec {
        body: 0,
        pos: [0.0, 0.0, 0.0],
        radius: 0.06,
        friction: 0.7,
        stiffness: 8_000.0,
        damping: 120.0,
    }];

    let hip_offsets = [(0.22, 0.12), (0.22, -0.12), (-0.22, 0.12), (-0.22, -0.12)];
    let mut next_dof = 6usize;
    for (lx, ly) in hip_offsets {
        let hip_b = bodies.len();
        bodies.push(BodySpec {
            parent: Some(0),
            pos: [lx, ly, -0.04],
            quat: [1.0, 0.0, 0.0, 0.0],
            ipos: [0.0, 0.0, -0.10],
            mass: 0.85,
            inertia: [0.004, 0.004, 0.001],
            gravcomp: 0.0,
            sleep_policy: BatchSleepPolicy::Auto,
        });
        joints.push(JointSpec {
            body: hip_b,
            kind: BatchJointKind::Hinge,
            axis: [0.0, 1.0, 0.0],
            armature: 0.015,
            damping: 0.25,
            stiffness: 4.0,
            spring_ref: 0.0,
            frictionloss: 0.02,
            qpos0: vec![0.0],
            qpos_spring: Vec::new(),
        });
        actuators.push(ActuatorSpec {
            dof: next_dof,
            gear: 2.0,
            kp: 40.0,
            dampratio: 0.7,
            armature: 0.002,
            ctrl_range: [-2.0, 2.0],
            force_range: [-35.0, 35.0],
        });
        next_dof += 1;

        let knee_b = bodies.len();
        bodies.push(BodySpec {
            parent: Some(hip_b),
            pos: [0.0, 0.0, -0.20],
            quat: [1.0, 0.0, 0.0, 0.0],
            ipos: [0.0, 0.0, -0.09],
            mass: 0.45,
            inertia: [0.002, 0.002, 0.0005],
            gravcomp: 0.0,
            sleep_policy: BatchSleepPolicy::Auto,
        });
        joints.push(JointSpec {
            body: knee_b,
            kind: BatchJointKind::Hinge,
            axis: [0.0, 1.0, 0.0],
            armature: 0.01,
            damping: 0.18,
            stiffness: 2.5,
            spring_ref: 0.0,
            frictionloss: 0.01,
            qpos0: vec![0.0],
            qpos_spring: Vec::new(),
        });
        actuators.push(ActuatorSpec {
            dof: next_dof,
            gear: 1.5,
            kp: 32.0,
            dampratio: 0.65,
            armature: 0.001,
            ctrl_range: [-2.0, 2.0],
            force_range: [-25.0, 25.0],
        });
        next_dof += 1;

        // Foot contact sphere at bottom of shin (`z = trunk_z - 0.04 - 0.20 - 0.18 - 0.03 = trunk_z - 0.45`).
        geoms.push(GeomSpec {
            body: knee_b,
            pos: [0.0, 0.0, -0.18],
            radius: 0.03,
            friction: 0.9,
            stiffness: 6_000.0,
            damping: 90.0,
        });
    }

    let crouch_qpos = vec![
        0.0,
        0.0,
        trunk_z - 0.05,
        1.0,
        0.0,
        0.0,
        0.0,
        0.35,
        -0.7,
        0.35,
        -0.7,
        0.35,
        -0.7,
        0.35,
        -0.7,
    ];
    let stand_qpos = vec![
        0.0, 0.0, trunk_z, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];

    BatchModelSpec {
        name: "quadruped_q".to_owned(),
        timestep: 0.002,
        gravity: [0.0, 0.0, -9.81],
        ground_z: 0.0,
        ground_hfield: use_hfield.then(|| 0),
        bodies,
        joints,
        actuators,
        geoms,
        keyframes: vec![
            BatchKeyframe {
                name: "stand".to_owned(),
                time: 0.0,
                qpos: stand_qpos,
                qvel: vec![0.0; 14],
                act: Vec::new(),
                ctrl: vec![0.0; 8],
            },
            BatchKeyframe {
                name: "crouch".to_owned(),
                time: 0.5,
                qpos: crouch_qpos,
                qvel: vec![0.0; 14],
                act: Vec::new(),
                ctrl: vec![0.1; 8],
            },
        ],
        assets,
        sleep: BatchSleepConfig::default(),
        divergence: DivergenceGuard::default(),
        contact_cap: None,
        extra_state_dims: [0; 6],
    }
}

/// 17-DOF free-floating humanoid `H` (pelvis + torso + 2x3-DOF legs + 2x2-DOF arms).
fn humanoid_spec(assets: BatchAssets) -> BatchModelSpec {
    let mut bodies = vec![BodySpec {
        parent: None,
        pos: [0.0, 0.0, 0.90],
        quat: [1.0, 0.0, 0.0, 0.0],
        ipos: [0.0, 0.0, 0.02],
        mass: 10.0,
        inertia: [0.12, 0.10, 0.09],
        gravcomp: 0.0,
        sleep_policy: BatchSleepPolicy::Auto,
    }];
    let mut joints = vec![JointSpec {
        body: 0,
        kind: BatchJointKind::Free,
        axis: [0.0, 0.0, 1.0],
        armature: 0.0,
        damping: 0.0,
        stiffness: 0.0,
        spring_ref: 0.0,
        frictionloss: 0.0,
        qpos0: vec![0.0, 0.0, 0.90, 1.0, 0.0, 0.0, 0.0],
        qpos_spring: Vec::new(),
    }];
    let mut actuators = Vec::new();
    let mut geoms = vec![GeomSpec {
        body: 0,
        pos: [0.0, 0.0, 0.0],
        radius: 0.09,
        friction: 0.6,
        stiffness: 10_000.0,
        damping: 150.0,
    }];
    let mut next_dof = 6usize;

    // Torso (1 pitch hinge)
    let torso_b = bodies.len();
    bodies.push(BodySpec {
        parent: Some(0),
        pos: [0.0, 0.0, 0.14],
        quat: [1.0, 0.0, 0.0, 0.0],
        ipos: [0.0, 0.0, 0.22],
        mass: 18.0,
        inertia: [0.25, 0.22, 0.15],
        gravcomp: 0.0,
        sleep_policy: BatchSleepPolicy::Auto,
    });
    joints.push(JointSpec {
        body: torso_b,
        kind: BatchJointKind::Hinge,
        axis: [0.0, 1.0, 0.0],
        armature: 0.03,
        damping: 0.8,
        stiffness: 12.0,
        spring_ref: 0.0,
        frictionloss: 0.05,
        qpos0: vec![0.0],
        qpos_spring: Vec::new(),
    });
    actuators.push(ActuatorSpec {
        dof: next_dof,
        gear: 2.0,
        kp: 80.0,
        dampratio: 0.75,
        armature: 0.004,
        ctrl_range: [-1.5, 1.5],
        force_range: [-80.0, 80.0],
    });
    next_dof += 1;

    // 2 legs (hip pitch + hip roll + knee pitch = 3 DOFs each)
    for side in [-1.0_f64, 1.0] {
        let thigh_b = bodies.len();
        bodies.push(BodySpec {
            parent: Some(0),
            pos: [0.0, side * 0.11, -0.05],
            quat: [1.0, 0.0, 0.0, 0.0],
            ipos: [0.0, 0.0, -0.20],
            mass: 4.5,
            inertia: [0.04, 0.04, 0.012],
            gravcomp: 0.0,
            sleep_policy: BatchSleepPolicy::Auto,
        });
        for axis in [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]] {
            joints.push(JointSpec {
                body: thigh_b,
                kind: BatchJointKind::Hinge,
                axis,
                armature: 0.02,
                damping: 0.4,
                stiffness: 6.0,
                spring_ref: 0.0,
                frictionloss: 0.02,
                qpos0: vec![0.0],
                qpos_spring: Vec::new(),
            });
            actuators.push(ActuatorSpec {
                dof: next_dof,
                gear: 2.0,
                kp: 60.0,
                dampratio: 0.7,
                armature: 0.002,
                ctrl_range: [-2.0, 2.0],
                force_range: [-60.0, 60.0],
            });
            next_dof += 1;
        }
        let shin_b = bodies.len();
        bodies.push(BodySpec {
            parent: Some(thigh_b),
            pos: [0.0, 0.0, -0.40],
            quat: [1.0, 0.0, 0.0, 0.0],
            ipos: [0.0, 0.0, -0.19],
            mass: 3.0,
            inertia: [0.025, 0.025, 0.008],
            gravcomp: 0.0,
            sleep_policy: BatchSleepPolicy::Auto,
        });
        joints.push(JointSpec {
            body: shin_b,
            kind: BatchJointKind::Hinge,
            axis: [0.0, 1.0, 0.0],
            armature: 0.015,
            damping: 0.3,
            stiffness: 4.0,
            spring_ref: 0.0,
            frictionloss: 0.02,
            qpos0: vec![0.0],
            qpos_spring: Vec::new(),
        });
        actuators.push(ActuatorSpec {
            dof: next_dof,
            gear: 1.5,
            kp: 50.0,
            dampratio: 0.7,
            armature: 0.002,
            ctrl_range: [-2.0, 2.0],
            force_range: [-50.0, 50.0],
        });
        next_dof += 1;
        geoms.push(GeomSpec {
            body: shin_b,
            pos: [0.0, 0.0, -0.39],
            radius: 0.06,
            friction: 0.95,
            stiffness: 12_000.0,
            damping: 180.0,
        });
    }

    // 2 arms (shoulder pitch + elbow pitch = 2 DOFs each)
    for side in [-1.0_f64, 1.0] {
        let upper_b = bodies.len();
        bodies.push(BodySpec {
            parent: Some(torso_b),
            pos: [0.0, side * 0.21, 0.36],
            quat: [1.0, 0.0, 0.0, 0.0],
            ipos: [0.0, 0.0, -0.14],
            mass: 2.0,
            inertia: [0.012, 0.012, 0.004],
            gravcomp: 0.0,
            sleep_policy: BatchSleepPolicy::Auto,
        });
        joints.push(JointSpec {
            body: upper_b,
            kind: BatchJointKind::Hinge,
            axis: [0.0, 1.0, 0.0],
            armature: 0.01,
            damping: 0.2,
            stiffness: 2.0,
            spring_ref: 0.0,
            frictionloss: 0.01,
            qpos0: vec![0.0],
            qpos_spring: Vec::new(),
        });
        actuators.push(ActuatorSpec {
            dof: next_dof,
            gear: 1.0,
            kp: 25.0,
            dampratio: 0.65,
            armature: 0.001,
            ctrl_range: [-2.0, 2.0],
            force_range: [-25.0, 25.0],
        });
        next_dof += 1;

        let fore_b = bodies.len();
        bodies.push(BodySpec {
            parent: Some(upper_b),
            pos: [0.0, 0.0, -0.28],
            quat: [1.0, 0.0, 0.0, 0.0],
            ipos: [0.0, 0.0, -0.12],
            mass: 1.2,
            inertia: [0.006, 0.006, 0.002],
            gravcomp: 0.0,
            sleep_policy: BatchSleepPolicy::Auto,
        });
        joints.push(JointSpec {
            body: fore_b,
            kind: BatchJointKind::Hinge,
            axis: [0.0, 1.0, 0.0],
            armature: 0.008,
            damping: 0.15,
            stiffness: 1.5,
            spring_ref: 0.0,
            frictionloss: 0.01,
            qpos0: vec![0.0],
            qpos_spring: Vec::new(),
        });
        actuators.push(ActuatorSpec {
            dof: next_dof,
            gear: 1.0,
            kp: 18.0,
            dampratio: 0.6,
            armature: 0.001,
            ctrl_range: [-2.0, 2.0],
            force_range: [-18.0, 18.0],
        });
        next_dof += 1;
        geoms.push(GeomSpec {
            body: fore_b,
            pos: [0.0, 0.0, -0.24],
            radius: 0.04,
            friction: 0.5,
            stiffness: 4_000.0,
            damping: 60.0,
        });
    }

    BatchModelSpec {
        name: "humanoid_h".to_owned(),
        timestep: 0.002,
        gravity: [0.0, 0.0, -9.81],
        ground_z: 0.0,
        ground_hfield: None,
        bodies,
        joints,
        actuators,
        geoms,
        keyframes: Vec::new(),
        assets,
        sleep: BatchSleepConfig::default(),
        divergence: DivergenceGuard::default(),
        contact_cap: None,
        extra_state_dims: [0; 6],
    }
}

/// 6-DOF fixed-base articulated manipulator arm `A` (3rd body plan for `Mixed-3`).
fn arm6_spec(assets: BatchAssets) -> BatchModelSpec {
    let axes = [
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let mut bodies = Vec::with_capacity(6);
    let mut joints = Vec::with_capacity(6);
    let mut actuators = Vec::with_capacity(6);
    for (i, &axis) in axes.iter().enumerate() {
        let len = 0.28 - 0.025 * (i as f64);
        bodies.push(BodySpec {
            parent: (i > 0).then(|| i - 1),
            pos: if i == 0 {
                [0.0, 0.0, 0.5]
            } else {
                [0.0, 0.0, len]
            },
            quat: [1.0, 0.0, 0.0, 0.0],
            ipos: [0.02, -0.01, 0.5 * len],
            mass: 2.2 - 0.25 * (i as f64),
            inertia: [0.015, 0.018, 0.009],
            gravcomp: 0.5,
            sleep_policy: BatchSleepPolicy::Never,
        });
        joints.push(JointSpec {
            body: i,
            kind: if i == 2 {
                BatchJointKind::Slide
            } else {
                BatchJointKind::Hinge
            },
            axis,
            armature: 0.02,
            damping: 0.3,
            stiffness: 5.0,
            spring_ref: 0.0,
            frictionloss: 0.02,
            qpos0: vec![0.05 * (i as f64)],
            qpos_spring: Vec::new(),
        });
        actuators.push(ActuatorSpec {
            dof: i,
            gear: 1.0,
            kp: 30.0,
            dampratio: 0.8,
            armature: 0.003,
            ctrl_range: [-3.0, 3.0],
            force_range: [-40.0, 40.0],
        });
    }
    let geoms = vec![GeomSpec {
        body: 5,
        pos: [0.0, 0.0, 0.12],
        radius: 0.04,
        friction: 0.6,
        stiffness: 5_000.0,
        damping: 70.0,
    }];
    BatchModelSpec {
        name: "arm6_a".to_owned(),
        timestep: 0.002,
        gravity: [0.0, 0.0, -9.81],
        ground_z: 0.0,
        ground_hfield: None,
        bodies,
        joints,
        actuators,
        geoms,
        keyframes: Vec::new(),
        assets,
        sleep: BatchSleepConfig::default(),
        divergence: DivergenceGuard::default(),
        contact_cap: None,
        extra_state_dims: [0; 6],
    }
}

/// Two independent gravity-compensated damped oscillators for circular-list sleep tests.
fn two_tree_sleep_spec() -> BatchModelSpec {
    let bodies = vec![
        BodySpec {
            parent: None,
            pos: [-1.0, 0.0, 1.0],
            quat: [1.0, 0.0, 0.0, 0.0],
            ipos: [0.0, 0.0, -0.2],
            mass: 1.5,
            inertia: [0.02, 0.02, 0.02],
            gravcomp: 1.0,
            sleep_policy: BatchSleepPolicy::Allowed,
        },
        BodySpec {
            parent: None,
            pos: [1.0, 0.0, 1.0],
            quat: [1.0, 0.0, 0.0, 0.0],
            ipos: [0.0, 0.0, -0.2],
            mass: 1.5,
            inertia: [0.02, 0.02, 0.02],
            gravcomp: 1.0,
            sleep_policy: BatchSleepPolicy::Allowed,
        },
    ];
    let joints = vec![
        JointSpec {
            body: 0,
            kind: BatchJointKind::Hinge,
            axis: [0.0, 1.0, 0.0],
            armature: 0.01,
            damping: 4.0,
            stiffness: 2.0,
            spring_ref: 0.0,
            frictionloss: 0.0,
            qpos0: vec![0.0],
            qpos_spring: Vec::new(),
        },
        JointSpec {
            body: 1,
            kind: BatchJointKind::Hinge,
            axis: [0.0, 1.0, 0.0],
            armature: 0.01,
            damping: 4.0,
            stiffness: 2.0,
            spring_ref: 0.0,
            frictionloss: 0.0,
            qpos0: vec![0.0],
            qpos_spring: Vec::new(),
        },
    ];
    let actuators = vec![
        ActuatorSpec {
            dof: 0,
            gear: 1.0,
            kp: 0.0,
            dampratio: 0.0,
            armature: 0.0,
            ctrl_range: [-10.0, 10.0],
            force_range: [-10.0, 10.0],
        },
        ActuatorSpec {
            dof: 1,
            gear: 1.0,
            kp: 0.0,
            dampratio: 0.0,
            armature: 0.0,
            ctrl_range: [-10.0, 10.0],
            force_range: [-10.0, 10.0],
        },
    ];
    BatchModelSpec {
        name: "two_tree_sleep".to_owned(),
        timestep: 0.01,
        gravity: [0.0, 0.0, -9.81],
        ground_z: 0.0,
        ground_hfield: None,
        bodies,
        joints,
        actuators,
        geoms: Vec::new(),
        keyframes: Vec::new(),
        assets: BatchAssets::default(),
        sleep: BatchSleepConfig {
            enabled: true,
            velocity_tolerance: 1.0e-3,
            accel_tolerance: 1.0e-2,
            actuator_wake_tolerance: 1.0e-9,
            min_awake_steps: 4,
        },
        divergence: DivergenceGuard::default(),
        contact_cap: None,
        extra_state_dims: [0; 6],
    }
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn make_ctrl_matrix(run_id: RunId, nsim: usize, n_steps: usize, nu: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(nsim * n_steps * nu);
    for w in 0..nsim {
        let mut rng = WorldRngStream::new(run_id, w as u64, 0);
        for _ in 0..(n_steps * nu) {
            out.push(rng.next_range(-0.35, 0.35));
        }
    }
    out
}

#[test]
fn g0_philox4x32_10_kat_and_world_rng_bijection() {
    // Canonical Random123 kat_vectors for philox4x32_10.
    assert_eq!(
        philox4x32_10([0, 0, 0, 0], [0, 0]),
        [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
    );
    assert_eq!(
        philox4x32_10([u32::MAX; 4], [u32::MAX; 2]),
        [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]
    );
    assert_eq!(
        philox4x32_10(
            [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344],
            [0xa409_3822, 0x299f_31d0]
        ),
        [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1]
    );

    let mut s = WorldRngStream::new(RunId(77), 12, 3);
    assert_eq!(
        s.stream_key(),
        StreamKey {
            seed: 77,
            kernel_id: BATCH_RNG_KERNEL_ID,
            tile: 12,
            iteration: 3,
        }
    );
    let u0_ra = s.uniform01_at(0);
    let u1_ra = s.uniform01_at(1);
    assert_eq!(s.next_uniform01().to_bits(), u0_ra.to_bits());
    assert_eq!(s.next_uniform01().to_bits(), u1_ra.to_bits());
    assert!((0.0..1.0).contains(&u0_ra));
    s.seek(0);
    assert_eq!(s.next_uniform01().to_bits(), u0_ra.to_bits());

    let normal = s.next_standard_normal();
    assert!(normal.is_finite());

    // Distinct streams under single-bit changes in run_id, world_id (lo/hi), episode_id (lo/hi).
    let base = WorldRngStream::new(RunId(1), 1, 1).u64_at(0);
    for variant in [
        WorldRngStream::new(RunId(2), 1, 1),
        WorldRngStream::new(RunId(1 | (1 << 40)), 1, 1),
        WorldRngStream::new(RunId(1), 2, 1),
        WorldRngStream::new(RunId(1), 1 | (1 << 40), 1),
        WorldRngStream::new(RunId(1), 1, 2),
        WorldRngStream::new(RunId(1), 1, 1 | (1 << 40)),
    ] {
        assert_ne!(base, variant.u64_at(0));
    }
}

#[test]
fn g0_config_validation_rule_1_1_and_allocation_modes() {
    let model = Arc::new(
        BatchWorldModel::compile(&quadruped_spec(0.46, false, make_shared_assets()))
            .expect("compile quadruped"),
    );

    assert_eq!(
        BatchRunner::new(Arc::clone(&model), 0, BatchConfig::default()).err(),
        Some(BatchError::ZeroWorlds)
    );
    assert_eq!(
        BatchRunner::new(
            Arc::clone(&model),
            4,
            BatchConfig {
                n_threads: 0,
                ..BatchConfig::default()
            }
        )
        .err(),
        Some(BatchError::ZeroThreads)
    );
    assert_eq!(
        BatchRunner::new(
            Arc::clone(&model),
            4,
            BatchConfig {
                n_threads: 1,
                max_threads_cap: 0,
                ..BatchConfig::default()
            }
        )
        .err(),
        Some(BatchError::InvalidThreadCap { cap: 0 })
    );
    // RULE 1.1: > 8 refused even if max_threads_cap is raised without ElevatedThreadBudget.
    assert_eq!(
        BatchRunner::new(
            Arc::clone(&model),
            16,
            BatchConfig {
                n_threads: DEFAULT_MAX_THREADS_CAP + 1,
                max_threads_cap: 16,
                ..BatchConfig::default()
            }
        )
        .err(),
        Some(BatchError::ThreadCapExceeded {
            requested: DEFAULT_MAX_THREADS_CAP + 1,
            cap: DEFAULT_MAX_THREADS_CAP,
        })
    );
    assert!(ElevatedThreadBudget::admit(0, "bad").is_err());
    assert!(ElevatedThreadBudget::admit(12, "   ").is_err());
    let elevated = ElevatedThreadBudget::admit(16, "unit-test admission check").expect("admit");
    let admitted = BatchRunner::new(
        Arc::clone(&model),
        10,
        BatchConfig {
            n_threads: 12,
            elevated_budget: Some(elevated),
            ..BatchConfig::default()
        },
    )
    .expect("elevated budget admitted");
    assert_eq!(admitted.n_threads(), 10); // clamped to nsim

    // Global contact pool requires persistent = true and positive sizes.
    assert_eq!(
        BatchRunner::new(
            Arc::clone(&model),
            8,
            BatchConfig {
                n_threads: 2,
                persistent: false,
                global_contact_pool: Some(GlobalContactPoolConfig {
                    max_total_contacts: 16,
                    per_world_cap: 4,
                }),
                ..BatchConfig::default()
            }
        )
        .err(),
        Some(BatchError::GlobalContactPoolRequiresPersistent)
    );
    assert_eq!(
        BatchRunner::new(
            Arc::clone(&model),
            8,
            BatchConfig {
                n_threads: 2,
                persistent: true,
                global_contact_pool: Some(GlobalContactPoolConfig {
                    max_total_contacts: 0,
                    per_world_cap: 4,
                }),
                ..BatchConfig::default()
            }
        )
        .err(),
        Some(BatchError::InvalidContactPoolConfig {
            max_total_contacts: 0,
            per_world_cap: 4,
        })
    );

    // Non-persistent vs persistent allocation footprint check on nsim = 64, n_threads = 4.
    let non_pers = BatchRunner::new(
        Arc::clone(&model),
        64,
        BatchConfig {
            n_threads: 4,
            persistent: false,
            ..BatchConfig::default()
        },
    )
    .expect("non-persistent");
    let pers = BatchRunner::new(
        Arc::clone(&model),
        64,
        BatchConfig {
            n_threads: 4,
            persistent: true,
            ..BatchConfig::default()
        },
    )
    .expect("persistent");
    assert_eq!(non_pers.persistent_data_count(), 0);
    assert_eq!(non_pers.scratch_data_count(), 4);
    assert_eq!(non_pers.total_allocated_data_count(), 4);
    assert_eq!(pers.persistent_data_count(), 64);
    assert_eq!(pers.scratch_data_count(), 4);
    assert_eq!(pers.total_allocated_data_count(), 68);
    assert!(non_pers.allocated_data_bytes_estimate() * 10 < pers.allocated_data_bytes_estimate());
}

#[test]
fn g0_auto_dr_set_const_fixpoint_and_arc_sharing() {
    let assets = make_shared_assets();
    let base_spec = quadruped_spec(0.46, true, assets);
    let tpl = Arc::new(BatchWorldModel::compile(&base_spec).expect("compile base"));
    let nsim = 12usize;

    // 1. Friction-only DR: no set_const group reads geom_friction -> 0 iterations, 0 derived expanded.
    let mut runner_fric = BatchRunner::new(
        Arc::clone(&tpl),
        nsim,
        BatchConfig {
            n_threads: 4,
            persistent: false,
            ..BatchConfig::default()
        },
    )
    .expect("runner_fric");
    assert_eq!(runner_fric.field(ModelField::BodyMass).expect("f").len(), 1);
    assert_eq!(runner_fric.field(ModelField::DofM0).expect("f").len(), 1);
    {
        let fric = runner_fric
            .expand_field(ModelField::GeomFriction)
            .expect("expand fric");
        assert_eq!(fric.len(), nsim);
        for w in 0..nsim {
            fric.row_mut(w).expect("row")[1] = 0.4 + 0.05 * (w as f64);
        }
    }
    let rec_fric = runner_fric.set_const(None).expect("set_const fric");
    assert_eq!(rec_fric.groups_run, SetConstGroupMask::EMPTY);
    assert_eq!(rec_fric.iterations, 0);
    assert!(rec_fric.newly_expanded_derived.is_empty());
    assert_eq!(runner_fric.field(ModelField::DofM0).expect("f").len(), 1);
    assert_eq!(
        runner_fric.field(ModelField::SubtreeMass).expect("f").len(),
        1
    );

    // 2. Stiffness-only DR: ONLY Spring group runs; only DofEfm0 expands.
    let mut runner_stiff =
        BatchRunner::new(Arc::clone(&tpl), nsim, BatchConfig::default()).expect("stiff");
    {
        let k = runner_stiff
            .expand_field(ModelField::DofStiffness)
            .expect("expand k");
        for w in 0..nsim {
            k.row_mut(w).expect("row")[6] = 4.0 + 0.8 * (w as f64);
        }
    }
    let rec_stiff = runner_stiff.set_const(None).expect("set_const stiff");
    assert_eq!(rec_stiff.groups_run, SetConstGroup::Spring.mask());
    assert!(
        rec_stiff
            .newly_expanded_derived
            .contains(&ModelField::DofEfm0)
    );
    assert_eq!(runner_stiff.field(ModelField::DofM0).expect("f").len(), 1);
    assert_eq!(
        runner_stiff
            .field(ModelField::SubtreeMass)
            .expect("f")
            .len(),
        1
    );

    // 3. Armature-only DR: ONLY Inert0 | Spring run (Fixed and Kin0 skipped!).
    let mut runner_arm = BatchRunner::new(
        Arc::clone(&tpl),
        nsim,
        BatchConfig {
            n_threads: 4,
            persistent: true,
            ..BatchConfig::default()
        },
    )
    .expect("arm");
    {
        let arm = runner_arm
            .expand_field(ModelField::DofArmature)
            .expect("expand arm");
        for w in 0..nsim {
            arm.row_mut(w).expect("row")[6] = 0.015 + 0.005 * (w as f64);
        }
    }
    let rec_arm = runner_arm.set_const(None).expect("set_const arm");
    assert_eq!(
        rec_arm.groups_run,
        SetConstGroupMask::INERT0 | SetConstGroupMask::SPRING
    );
    assert!(rec_arm.newly_expanded_derived.contains(&ModelField::DofM0));
    assert!(
        rec_arm
            .newly_expanded_derived
            .contains(&ModelField::DofInvweight0)
    );
    assert!(
        rec_arm
            .newly_expanded_derived
            .contains(&ModelField::DampratioKv)
    );
    assert_eq!(
        runner_arm.field(ModelField::SubtreeMass).expect("f").len(),
        1
    );
    assert_eq!(
        runner_arm.field(ModelField::SubtreeCom0).expect("f").len(),
        1
    );
    assert_eq!(
        runner_arm
            .field(ModelField::BodyBoundRadius)
            .expect("f")
            .len(),
        1
    );

    // 4. Full multi-field DR (mass, CoM ipos, stiffness, armature, dampratio) vs fresh standalone compile.
    let mut runner = BatchRunner::new(
        Arc::clone(&tpl),
        nsim,
        BatchConfig {
            n_threads: 4,
            persistent: true,
            run_id: RunId(2026),
            ..BatchConfig::default()
        },
    )
    .expect("runner");
    let mut standalone_specs = Vec::with_capacity(nsim);
    for w in 0..nsim {
        let mut rng = runner.world_rng(w, 0).expect("rng");
        let mut sp = base_spec.clone();
        sp.bodies[0].mass *= rng.next_range(0.75, 1.35);
        sp.bodies[1].mass *= rng.next_range(0.7, 1.4);
        sp.bodies[2].ipos[2] += rng.next_range(-0.03, 0.03);
        sp.joints[1].armature += rng.next_range(0.0, 0.03);
        sp.joints[1].stiffness += rng.next_range(0.0, 6.0);
        sp.actuators[0].dampratio = rng.next_range(0.3, 1.2);
        standalone_specs.push(sp);
    }
    {
        let masses = runner.expand_field(ModelField::BodyMass).expect("mass");
        for (w, sp) in standalone_specs.iter().enumerate() {
            let row = masses.row_mut(w).expect("row");
            row[0] = sp.bodies[0].mass;
            row[1] = sp.bodies[1].mass;
        }
    }
    {
        let ipos = runner.expand_field(ModelField::BodyIpos).expect("ipos");
        for (w, sp) in standalone_specs.iter().enumerate() {
            ipos.row_mut(w).expect("row")[3 * 2 + 2] = sp.bodies[2].ipos[2];
        }
    }
    {
        let arm = runner.expand_field(ModelField::DofArmature).expect("arm");
        for (w, sp) in standalone_specs.iter().enumerate() {
            arm.row_mut(w).expect("row")[6] = sp.joints[1].armature;
        }
    }
    {
        let stiff = runner
            .expand_field(ModelField::DofStiffness)
            .expect("stiff");
        for (w, sp) in standalone_specs.iter().enumerate() {
            stiff.row_mut(w).expect("row")[6] = sp.joints[1].stiffness;
        }
    }
    {
        let dr = runner.expand_field(ModelField::ActDampratio).expect("dr");
        for (w, sp) in standalone_specs.iter().enumerate() {
            dr.row_mut(w).expect("row")[0] = sp.actuators[0].dampratio;
        }
    }

    let receipt = runner.set_const(None).expect("set_const full");
    assert_eq!(receipt.groups_run, SetConstGroupMask::ALL);
    assert_eq!(receipt.failed_worlds, 0);
    assert_eq!(receipt.cancelled_worlds, 0);
    assert!(receipt.iterations >= 2);
    for expected_derived in [
        ModelField::SubtreeMass,
        ModelField::BodyBoundRadius,
        ModelField::SubtreeCom0,
        ModelField::DofM0,
        ModelField::DofInvweight0,
        ModelField::BodyInvweight0,
        ModelField::DampratioKv,
        ModelField::DofEfm0,
    ] {
        assert!(
            receipt.newly_expanded_derived.contains(&expected_derived),
            "missing derived expansion: {expected_derived:?}"
        );
        assert!(runner.field(expected_derived).expect("f").is_derived());
        assert_eq!(runner.field(expected_derived).expect("f").len(), nsim);
    }
    // Unchanged kinematics / unrandomized fields stay modulo-broadcast len == 1.
    assert_eq!(runner.field(ModelField::BodyXpos0).expect("f").len(), 1);
    assert_eq!(runner.field(ModelField::BodyXquat0).expect("f").len(), 1);
    assert_eq!(runner.field(ModelField::GeomFriction).expect("f").len(), 1);

    // Verify Arc::ptr_eq sharing on heavy immutable assets (zero per-world copy!).
    assert!(runner.worker_models_share_assets());
    for (w, sp) in standalone_specs.iter().enumerate() {
        let fresh = BatchWorldModel::compile(sp).expect("compile standalone");
        let from_batch = runner.get_world_model(w).expect("get_world_model");
        assert!(Arc::ptr_eq(&from_batch.assets.meshes, &tpl.assets.meshes));
        assert!(Arc::ptr_eq(&from_batch.assets.hfields, &tpl.assets.hfields));
        assert!(Arc::ptr_eq(&from_batch.assets.bvhs, &tpl.assets.bvhs));
        assert!(Arc::ptr_eq(&from_batch.assets.octrees, &tpl.assets.octrees));

        for field in ModelField::DERIVED_OUTPUTS {
            let err = max_abs_diff(from_batch.field_slice(field), fresh.field_slice(field));
            assert!(
                err <= 1.0e-13,
                "world {w} field {} diff {err:e} > 1e-13",
                field.name()
            );
        }
        assert!((from_batch.scalars.total_mass - fresh.scalars.total_mass).abs() <= 1.0e-13);

        // Independent closed-form check on subtree_mass[0] and dampratio_kv[0].
        let mass_sum: f64 = sp.bodies.iter().map(|b| b.mass).sum();
        assert!((from_batch.subtree_mass[0] - mass_sum).abs() <= 1.0e-13);
        let g0 = sp.actuators[0].gear;
        let kp0 = sp.actuators[0].kp;
        let z0 = sp.actuators[0].dampratio;
        let kv0_indep = z0 * 2.0 * (kp0 / (g0 * g0 * from_batch.dof_invweight0[6])).sqrt();
        assert!((from_batch.dampratio_kv[0] - kv0_indep).abs() <= 1.0e-13);
    }

    // 5. Periodic MJWarp modulo-2 broadcasting.
    let mut mod_runner =
        BatchRunner::new(Arc::clone(&tpl), 10, BatchConfig::default()).expect("mod");
    let mut two_rows = Vec::with_capacity(2 * tpl.nbody);
    let mut m_even = tpl.body_mass.clone();
    m_even[0] = 5.0;
    let mut m_odd = tpl.body_mass.clone();
    m_odd[0] = 9.0;
    two_rows.extend_from_slice(&m_even);
    two_rows.extend_from_slice(&m_odd);
    mod_runner
        .set_periodic_field(ModelField::BodyMass, 2, two_rows)
        .expect("periodic");
    assert_eq!(mod_runner.field(ModelField::BodyMass).expect("f").len(), 2);
    let _ = mod_runner.set_const(None).expect("set_const periodic");
    assert_eq!(mod_runner.field(ModelField::BodyMass).expect("f").len(), 2);
    let wm0 = mod_runner.get_world_model(0).expect("wm0");
    let wm2 = mod_runner.get_world_model(2).expect("wm2");
    let wm1 = mod_runner.get_world_model(1).expect("wm1");
    let wm3 = mod_runner.get_world_model(3).expect("wm3");
    assert!(f64_slice_bits_eq(&wm0.dof_m0, &wm2.dof_m0));
    assert!(f64_slice_bits_eq(&wm1.dof_m0, &wm3.dof_m0));
    assert!(!f64_slice_bits_eq(&wm0.dof_m0, &wm1.dof_m0));

    // 6. Invalid DR parameter quarantine in set_const leaves sibling worlds healthy.
    runner
        .expand_field(ModelField::BodyMass)
        .expect("mass")
        .row_mut(7)
        .expect("w7")[0] = -2.0;
    let bad_rec = runner.set_const(None).expect("set_const quarantine");
    assert_eq!(bad_rec.failed_worlds, 1);
    assert!(matches!(
        runner.status(7).expect("st7"),
        WorldStatus::Failed(WorldFailure::InvalidModelParameter {
            world: 7,
            field: "body_mass",
            ..
        })
    ));
    for w in 0..nsim {
        if w != 7 {
            assert_eq!(runner.status(w).expect("st"), &WorldStatus::Healthy);
        }
    }

    // 7. Single-world (nsim == 1) auto-DR expansion still runs set_const.
    let mut single = BatchRunner::new(Arc::clone(&tpl), 1, BatchConfig::default()).expect("1w");
    single
        .expand_field(ModelField::BodyMass)
        .expect("expand")
        .row_mut(0)
        .expect("r0")[0] = 10.0;
    let rec1 = single.set_const(None).expect("set_const 1w");
    assert!(
        rec1.newly_expanded_derived
            .contains(&ModelField::SubtreeMass)
    );
    assert!(
        (single.get_world_model(0).expect("m0").subtree_mass[0] - (tpl.subtree_mass[0] + 3.5))
            .abs()
            <= 1.0e-13
    );
}

#[test]
fn g0_step2_continuation_bit_identity_and_counter_skip() {
    let model = Arc::new(
        BatchWorldModel::compile(&quadruped_spec(0.44, false, make_shared_assets()))
            .expect("compile"),
    );
    let nsim = 16usize;

    let mut pers = BatchRunner::new(
        Arc::clone(&model),
        nsim,
        BatchConfig {
            n_threads: 4,
            persistent: true,
            ..BatchConfig::default()
        },
    )
    .expect("pers");
    let mut non_pers = BatchRunner::new(
        Arc::clone(&model),
        nsim,
        BatchConfig {
            n_threads: 4,
            persistent: false,
            ..BatchConfig::default()
        },
    )
    .expect("non_pers");

    // Prime persistent caches at Velocity stage.
    let init_rec = pers
        .reset(None, ResetKey::Default, BatchStage::Velocity)
        .expect("reset pers");
    assert_eq!(init_rec.counters.pos_vel_evals, nsim as u64);
    assert_eq!(init_rec.counters.step2_continuations, 0);
    non_pers
        .reset(None, ResetKey::Default, BatchStage::None)
        .expect("reset non_pers");

    // Edit ONLY ctrl, qfrc_applied, and xfrc_applied on every world.
    for w in 0..nsim {
        let mut rng = WorldRngStream::new(RunId(9), w as u64, 0);
        for u in 0..model.nu {
            let val = rng.next_range(-0.4, 0.4);
            pers.world_ctrl_mut(w).expect("c")[u] = val;
            non_pers.world_ctrl_mut(w).expect("c")[u] = val;
        }
        let qf = rng.next_range(-1.5, 1.5);
        pers.world_qfrc_applied_mut(w).expect("qf")[6] = qf;
        non_pers.world_qfrc_applied_mut(w).expect("qf")[6] = qf;
        let fx = rng.next_range(-2.0, 2.0);
        pers.world_xfrc_applied_mut(w).expect("xf")[3] = fx;
        non_pers.world_xfrc_applied_mut(w).expect("xf")[3] = fx;
    }

    // Single step ending at BatchStage::None -> skips POS+VEL completely (0 pos_vel_evals!).
    let r_pers = pers
        .step(None, 1, BatchStage::None)
        .expect("step2 continued");
    let r_ref = non_pers.step(None, 1, BatchStage::None).expect("full step");
    assert_eq!(r_pers.counters.pos_vel_evals, 0);
    assert_eq!(r_pers.counters.step2_continuations, nsim as u64);
    assert_eq!(r_ref.counters.pos_vel_evals, nsim as u64);
    assert_eq!(r_ref.counters.step2_continuations, 0);
    assert!(f64_slice_bits_eq(pers.state_flat(), non_pers.state_flat()));

    // Multi-step RL loop (`stage = Velocity` each tick): 1 pos_vel_eval/world instead of 2.
    pers.forward(None, BatchStage::Velocity).expect("fwd");
    for tick in 0..8usize {
        for w in 0..nsim {
            let val = 0.25 * ((tick + w) as f64 * 0.3).sin();
            pers.world_ctrl_mut(w).expect("c")[0] = val;
            non_pers.world_ctrl_mut(w).expect("c")[0] = val;
        }
        let rp = pers.step(None, 1, BatchStage::Velocity).expect("rp");
        let rr = non_pers.step(None, 1, BatchStage::Velocity).expect("rr");
        assert_eq!(rp.counters.step2_continuations, nsim as u64);
        assert_eq!(rp.counters.pos_vel_evals, nsim as u64);
        assert_eq!(rr.counters.pos_vel_evals, (2 * nsim) as u64);
        assert!(f64_slice_bits_eq(pers.state_flat(), non_pers.state_flat()));
    }

    // Mutating an expanded model field on world 3 ONLY invalidates world 3's step2 continuation.
    pers.expand_field(ModelField::GeomFriction)
        .expect("exp")
        .row_mut(3)
        .expect("r3")[1] = 0.2;
    non_pers
        .expand_field(ModelField::GeomFriction)
        .expect("exp")
        .row_mut(3)
        .expect("r3")[1] = 0.2;
    let rp_after = pers.step(None, 1, BatchStage::None).expect("rp_after");
    let _ = non_pers.step(None, 1, BatchStage::None).expect("rr_after");
    assert_eq!(rp_after.counters.step2_continuations, (nsim - 1) as u64);
    assert_eq!(rp_after.counters.pos_vel_evals, 1);
    assert!(f64_slice_bits_eq(pers.state_flat(), non_pers.state_flat()));
}

#[test]
fn g0_non_persistent_sleeping_roundtrip_parity() {
    let model = Arc::new(BatchWorldModel::compile(&two_tree_sleep_spec()).expect("sleep model"));
    let nsim = 12usize;
    let mut pers = BatchRunner::new(
        Arc::clone(&model),
        nsim,
        BatchConfig {
            n_threads: 4,
            persistent: true,
            ..BatchConfig::default()
        },
    )
    .expect("pers");
    let mut non_pers = BatchRunner::new(
        Arc::clone(&model),
        nsim,
        BatchConfig {
            n_threads: 4,
            persistent: false,
            ..BatchConfig::default()
        },
    )
    .expect("non_pers");

    // Step one step at a time (12 separate calls) so non-persistent packs/unpacks SLEEP every step.
    for step_idx in 0..12 {
        let rp = pers.step(None, 1, BatchStage::None).expect("rp");
        let rn = non_pers.step(None, 1, BatchStage::None).expect("rn");
        assert!(
            f64_slice_bits_eq(pers.state_flat(), non_pers.state_flat()),
            "mismatch at settle step {step_idx}"
        );
        assert_eq!(
            rp.counters.sleep_skipped_trees,
            rn.counters.sleep_skipped_trees
        );
    }

    // Both trees must now be asleep (`tree_asleep == [0.0, 1.0]`).
    for w in 0..nsim {
        let sl = non_pers.world_sleep(w).expect("sleep");
        assert_eq!(sl[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(sl[1].to_bits(), 1.0_f64.to_bits());
    }
    assert!(non_pers.counters().sleep_skipped_trees > 0);

    // Wake ONLY tree 0 via actuator ctrl on world 5; tree 1 stays asleep across round-trip!
    pers.world_ctrl_mut(5).expect("c")[0] = 2.0;
    non_pers.world_ctrl_mut(5).expect("c")[0] = 2.0;
    let _ = pers.step(None, 2, BatchStage::None).expect("wake p");
    let _ = non_pers.step(None, 2, BatchStage::None).expect("wake n");
    assert!(f64_slice_bits_eq(pers.state_flat(), non_pers.state_flat()));
    let sl5 = non_pers.world_sleep(5).expect("sl5");
    assert!(sl5[0] < 0.0, "tree 0 should have woken, got {}", sl5[0]);
    assert_eq!(
        sl5[1].to_bits(),
        1.0_f64.to_bits(),
        "tree 1 must remain asleep"
    );

    // Corrupted lasso sleep link (`0 -> 1 -> 1`) is rejected fail-closed!
    non_pers
        .world_state_component_mut(2, BatchStateMask::SLEEP)
        .expect("mut sleep")[0] = 1.0;
    let rec = non_pers
        .step(Some(&[2]), 1, BatchStage::None)
        .expect("corrupt");
    assert_eq!(rec.failed_worlds, 1);
    assert!(matches!(
        non_pers.status(2).expect("st2"),
        WorldStatus::Failed(WorldFailure::CorruptedSleepState { world: 2, .. })
    ));
}

#[test]
fn g0_subset_ids_validation_and_keyframe_reset() {
    let model = Arc::new(
        BatchWorldModel::compile(&quadruped_spec(0.48, false, make_shared_assets()))
            .expect("compile"),
    );
    let mut runner = BatchRunner::new(
        Arc::clone(&model),
        16,
        BatchConfig {
            n_threads: 4,
            persistent: false,
            ..BatchConfig::default()
        },
    )
    .expect("runner");

    // Refuse unsorted, duplicate, and OOB ids across all entry points.
    for bad in [
        &[3usize, 1][..],
        &[2, 2][..],
        &[0, 16][..],
        &[1, 5, 5, 9][..],
    ] {
        assert!(matches!(
            runner.step(Some(bad), 1, BatchStage::None),
            Err(BatchError::InvalidSubsetIds { .. })
        ));
        assert!(matches!(
            runner.forward(Some(bad), BatchStage::Position),
            Err(BatchError::InvalidSubsetIds { .. })
        ));
        assert!(matches!(
            runner.reset(Some(bad), ResetKey::Default, BatchStage::None),
            Err(BatchError::InvalidSubsetIds { .. })
        ));
        assert!(matches!(
            runner.set_const(Some(bad)),
            Err(BatchError::InvalidSubsetIds { .. })
        ));
        assert!(matches!(
            runner.rollout(Some(bad), 1, BatchRolloutControls::None, &[]),
            Err(BatchError::InvalidSubsetIds { .. })
        ));
    }

    // Empty subset is a clean no-op.
    let before = runner.state_flat().to_vec();
    let empty = runner
        .step(Some(&[]), 2, BatchStage::None)
        .expect("empty subset");
    assert_eq!(empty.selected_worlds, 0);
    assert!(f64_slice_bits_eq(runner.state_flat(), &before));

    // Zero steps refused.
    assert_eq!(
        runner.step(None, 0, BatchStage::None).err(),
        Some(BatchError::ZeroSteps)
    );

    // Valid subset updates ONLY listed worlds.
    let subset = [1usize, 4, 9, 14];
    let rec = runner
        .step(Some(&subset), 3, BatchStage::None)
        .expect("subset step");
    assert_eq!(rec.selected_worlds, 4);
    assert_eq!(rec.healthy_worlds, 4);
    let nstate = runner.nstate().expect("homog");
    for w in 0..16 {
        let row = runner.world_state(w).expect("row");
        let orig = &before[w * nstate..(w + 1) * nstate];
        if subset.contains(&w) {
            assert!(!f64_slice_bits_eq(row, orig), "world {w} should advance");
            assert!((runner.world_time(w).expect("t") - 0.006).abs() <= 1.0e-15);
        } else {
            assert!(f64_slice_bits_eq(row, orig), "world {w} must be untouched");
        }
    }

    // Keyframe resets (Name, Index, PerSelected, and error checks).
    runner
        .reset(
            Some(&[1, 9]),
            ResetKey::Name("crouch"),
            BatchStage::Position,
        )
        .expect("crouch by name");
    assert_eq!(
        runner.world_time(1).expect("t1").to_bits(),
        0.5_f64.to_bits()
    );
    assert_eq!(
        runner.world_qpos(9).expect("q9")[7].to_bits(),
        0.35_f64.to_bits()
    );
    runner
        .reset(
            Some(&[1, 4]),
            ResetKey::PerSelected(&[Some(0), None]),
            BatchStage::None,
        )
        .expect("per selected");
    assert_eq!(
        runner.world_time(1).expect("t1").to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        runner.world_time(4).expect("t4").to_bits(),
        0.0_f64.to_bits()
    );
    assert!(matches!(
        runner.reset(None, ResetKey::Name("missing"), BatchStage::None),
        Err(BatchError::InvalidKeyframe(_))
    ));
    assert!(matches!(
        runner.reset(None, ResetKey::Index(99), BatchStage::None),
        Err(BatchError::InvalidKeyframe(_))
    ));
}

#[test]
fn g5_thread_count_bit_identity_homogeneous_randomized_and_mixed3() {
    let nsim = 64usize;
    let n_steps = 8usize;
    let assets = make_shared_assets();
    let q_model = Arc::new(
        BatchWorldModel::compile(&quadruped_spec(0.44, true, assets.clone())).expect("quad"),
    );
    let h_model = Arc::new(BatchWorldModel::compile(&humanoid_spec(assets.clone())).expect("hum"));
    let a_model = Arc::new(BatchWorldModel::compile(&arm6_spec(assets)).expect("arm6"));

    let recorders = [
        BatchRecordSpec::State(BatchStateMask::PHYSICS),
        BatchRecordSpec::Qacc,
        BatchRecordSpec::Xpos,
        BatchRecordSpec::Energy,
        BatchRecordSpec::ContactCount,
        BatchRecordSpec::SleepWords,
        BatchRecordSpec::QfrcActuator,
    ];

    // 1. Homogeneous quadruped across n_threads in [1, 2, 4, 8] & persistent in [false, true].
    let q_ctrl = make_ctrl_matrix(RunId(101), nsim, n_steps, q_model.nu);
    let mut ref_state: Option<Vec<f64>> = None;
    let mut ref_recs: Option<Vec<Vec<f64>>> = None;
    for persistent in [false, true] {
        for n_threads in [1usize, 2, 4, 8] {
            let mut r = BatchRunner::new(
                Arc::clone(&q_model),
                nsim,
                BatchConfig {
                    n_threads,
                    persistent,
                    run_id: RunId(101),
                    thread_weights: if n_threads == 4 {
                        vec![1, 3, 2, 4]
                    } else {
                        Vec::new()
                    },
                    ..BatchConfig::default()
                },
            )
            .expect("homog runner");
            let out = r
                .rollout(
                    None,
                    n_steps,
                    BatchRolloutControls::Homogeneous {
                        mask: BatchStateMask::CTRL,
                        values: &q_ctrl,
                    },
                    &recorders,
                )
                .expect("rollout");
            assert_eq!(out.receipt.healthy_worlds, nsim);
            assert_eq!(out.receipt.failed_worlds, 0);
            if let (Some(rs), Some(rr)) = (&ref_state, &ref_recs) {
                assert!(
                    f64_slice_bits_eq(r.state_flat(), rs),
                    "homog state drift persistent={persistent} n_threads={n_threads}"
                );
                for (ri, buf) in out.records.iter().enumerate() {
                    assert!(
                        f64_slice_bits_eq(buf.as_slice(), &rr[ri]),
                        "homog rec {ri} drift persistent={persistent} n_threads={n_threads}"
                    );
                }
            } else {
                ref_state = Some(r.state_flat().to_vec());
                ref_recs = Some(out.records.iter().map(|b| b.as_slice().to_vec()).collect());
            }
        }
    }

    // 2. Domain-randomized quadruped across n_threads in [1, 2, 4, 8].
    let mut dr_ref_state: Option<Vec<f64>> = None;
    let mut dr_ref_rec: Option<Vec<f64>> = None;
    for n_threads in [1usize, 2, 4, 8] {
        let mut r = BatchRunner::new(
            Arc::clone(&q_model),
            nsim,
            BatchConfig {
                n_threads,
                persistent: n_threads % 2 == 0,
                run_id: RunId(202),
                ..BatchConfig::default()
            },
        )
        .expect("dr runner");
        {
            let m = r.expand_field(ModelField::BodyMass).expect("m");
            for w in 0..nsim {
                let mut rng = WorldRngStream::new(RunId(202), w as u64, 1);
                m.row_mut(w).expect("r")[0] *= rng.next_range(0.8, 1.25);
            }
        }
        {
            let arm = r.expand_field(ModelField::DofArmature).expect("arm");
            for w in 0..nsim {
                let mut rng = WorldRngStream::new(RunId(202), w as u64, 2);
                arm.row_mut(w).expect("r")[6] += rng.next_range(0.0, 0.02);
            }
        }
        {
            let fric = r.expand_field(ModelField::GeomFriction).expect("fric");
            for w in 0..nsim {
                let mut rng = WorldRngStream::new(RunId(202), w as u64, 3);
                fric.row_mut(w).expect("r")[1] = rng.next_range(0.4, 1.2);
            }
        }
        let sc = r.set_const(None).expect("set_const");
        assert_eq!(sc.failed_worlds, 0);
        let out = r
            .rollout(
                None,
                n_steps,
                BatchRolloutControls::Homogeneous {
                    mask: BatchStateMask::CTRL,
                    values: &q_ctrl,
                },
                &[BatchRecordSpec::State(BatchStateMask::INTEGRATION)],
            )
            .expect("dr rollout");
        assert_eq!(out.receipt.healthy_worlds, nsim);
        if let (Some(rs), Some(rr)) = (&dr_ref_state, &dr_ref_rec) {
            assert!(f64_slice_bits_eq(r.state_flat(), rs));
            assert!(f64_slice_bits_eq(out.records[0].as_slice(), rr));
        } else {
            dr_ref_state = Some(r.state_flat().to_vec());
            dr_ref_rec = Some(out.records[0].as_slice().to_vec());
        }
    }

    // 3. Mixed-3 heterogeneous batch (Q + H + A interleaved across 64 worlds).
    let mixed_models: Vec<Arc<BatchWorldModel>> = (0..nsim)
        .map(|w| match w % 3 {
            0 => Arc::clone(&q_model),
            1 => Arc::clone(&h_model),
            _ => Arc::clone(&a_model),
        })
        .collect();
    let per_world_ctrl: Vec<Vec<f64>> = (0..nsim)
        .map(|w| {
            let nu = mixed_models[w].nu;
            let mut rng = WorldRngStream::new(RunId(303), w as u64, 0);
            (0..(n_steps * nu))
                .map(|_| rng.next_range(-0.3, 0.3))
                .collect()
        })
        .collect();

    let mut mix_ref_state: Option<Vec<f64>> = None;
    let mut mix_ref_recs: Option<Vec<Vec<f64>>> = None;
    for persistent in [false, true] {
        for n_threads in [1usize, 2, 4, 8] {
            let mut r = BatchRunner::with_heterogeneous_models(
                mixed_models.clone(),
                BatchConfig {
                    n_threads,
                    persistent,
                    run_id: RunId(303),
                    ..BatchConfig::default()
                },
            )
            .expect("mixed3");
            assert!(r.is_heterogeneous());
            assert_eq!(r.nstate(), None);
            assert!(matches!(
                r.expand_field(ModelField::BodyMass),
                Err(BatchError::HeterogeneousUnsupported(_))
            ));
            let out = r
                .rollout(
                    None,
                    n_steps,
                    BatchRolloutControls::PerWorld {
                        mask: BatchStateMask::CTRL,
                        rows: &per_world_ctrl,
                    },
                    &recorders,
                )
                .expect("mixed3 rollout");
            assert_eq!(out.receipt.healthy_worlds, nsim);
            if let (Some(rs), Some(rr)) = (&mix_ref_state, &mix_ref_recs) {
                assert!(
                    f64_slice_bits_eq(r.state_flat(), rs),
                    "mixed3 state drift persistent={persistent} n_threads={n_threads}"
                );
                for (ri, buf) in out.records.iter().enumerate() {
                    assert!(
                        f64_slice_bits_eq(buf.as_slice(), &rr[ri]),
                        "mixed3 rec {ri} drift persistent={persistent} n_threads={n_threads}"
                    );
                }
            } else {
                mix_ref_state = Some(r.state_flat().to_vec());
                mix_ref_recs = Some(out.records.iter().map(|b| b.as_slice().to_vec()).collect());
            }
        }
    }
}

#[test]
fn g5_world_isolation_nan_control_and_extreme_impulse() {
    let nsim = 64usize;
    let n_steps = 10usize;
    let bad_world = 17usize;
    let model = Arc::new(
        BatchWorldModel::compile(&quadruped_spec(0.45, false, make_shared_assets()))
            .expect("compile"),
    );
    let base_ctrl = make_ctrl_matrix(RunId(555), nsim, n_steps, model.nu);
    let recs = [
        BatchRecordSpec::State(BatchStateMask::FULL_PHYSICS),
        BatchRecordSpec::Qacc,
        BatchRecordSpec::Energy,
    ];

    // Unperturbed baseline.
    let mut base = BatchRunner::new(
        Arc::clone(&model),
        nsim,
        BatchConfig {
            n_threads: 4,
            persistent: false,
            run_id: RunId(555),
            ..BatchConfig::default()
        },
    )
    .expect("base");
    let base_out = base
        .rollout(
            None,
            n_steps,
            BatchRolloutControls::Homogeneous {
                mask: BatchStateMask::CTRL,
                values: &base_ctrl,
            },
            &recs,
        )
        .expect("base rollout");
    assert_eq!(base_out.receipt.healthy_worlds, nsim);

    // Subcase A: NaN control injected into world 17 at substep 5 (both persistent & non-persistent).
    let mut nan_ctrl = base_ctrl.clone();
    nan_ctrl[(bad_world * n_steps + 5) * model.nu + 2] = f64::NAN;
    for persistent in [false, true] {
        let mut r = BatchRunner::new(
            Arc::clone(&model),
            nsim,
            BatchConfig {
                n_threads: 4,
                persistent,
                run_id: RunId(555),
                ..BatchConfig::default()
            },
        )
        .expect("r");
        let out = r
            .rollout(
                None,
                n_steps,
                BatchRolloutControls::Homogeneous {
                    mask: BatchStateMask::CTRL,
                    values: &nan_ctrl,
                },
                &recs,
            )
            .expect("nan rollout");
        assert_eq!(out.receipt.failed_worlds, 1);
        assert_eq!(out.receipt.healthy_worlds, nsim - 1);
        assert_eq!(out.receipt.completed_steps[bad_world], 5);
        assert!(matches!(
            r.status(bad_world).expect("st"),
            WorldStatus::Failed(WorldFailure::NonFiniteControl {
                world: 17,
                component: "ctrl",
                index: 2,
            })
        ));
        // World 17's saved state must remain strictly finite (step 4 snapshot).
        assert!(
            r.world_state(bad_world)
                .expect("ws")
                .iter()
                .all(|v| v.is_finite())
        );
        // Recorder rows 5..10 repeat row 4 bit-for-bit!
        for rb in &out.records {
            let row4 = rb.world_step_slice(bad_world, 4);
            for k in 5..n_steps {
                assert!(
                    f64_slice_bits_eq(rb.world_step_slice(bad_world, k), row4),
                    "repeat mismatch persistent={persistent} step={k}"
                );
            }
        }
        // All other 63 worlds (including world 18 immediately reusing the same worker scratch!) match bit-for-bit!
        for w in 0..nsim {
            if w == bad_world {
                continue;
            }
            assert_eq!(r.status(w).expect("st"), &WorldStatus::Healthy);
            assert!(
                f64_slice_bits_eq(
                    r.world_state(w).expect("ws"),
                    base.world_state(w).expect("bws")
                ),
                "sibling world {w} corrupted (persistent={persistent})"
            );
            for (ri, rb) in out.records.iter().enumerate() {
                for k in 0..n_steps {
                    assert!(f64_slice_bits_eq(
                        rb.world_step_slice(w, k),
                        base_out.records[ri].world_step_slice(w, k)
                    ));
                }
            }
        }
    }

    // Subcase B: Extreme impulse injected at substep 0 into world 17's qfrc_applied.
    let mut r_imp = BatchRunner::new(
        Arc::clone(&model),
        nsim,
        BatchConfig {
            n_threads: 4,
            persistent: false,
            run_id: RunId(555),
            ..BatchConfig::default()
        },
    )
    .expect("r_imp");
    r_imp.world_qfrc_applied_mut(bad_world).expect("qf")[6] = 1.0e30;
    let out_imp = r_imp
        .rollout(
            None,
            n_steps,
            BatchRolloutControls::Homogeneous {
                mask: BatchStateMask::CTRL,
                values: &base_ctrl,
            },
            &recs,
        )
        .expect("imp rollout");
    assert_eq!(out_imp.receipt.failed_worlds, 1);
    assert_eq!(out_imp.receipt.completed_steps[bad_world], 0);
    assert!(matches!(
        r_imp.status(bad_world).expect("st"),
        WorldStatus::Failed(WorldFailure::Diverged { world: 17, .. })
    ));
    for rb in &out_imp.records {
        let row0 = rb.world_step_slice(bad_world, 0);
        assert!(row0.iter().all(|v| v.is_finite()));
        for k in 1..n_steps {
            assert!(f64_slice_bits_eq(rb.world_step_slice(bad_world, k), row0));
        }
    }
    for w in 0..nsim {
        if w != bad_world {
            assert!(f64_slice_bits_eq(
                r_imp.world_state(w).expect("ws"),
                base.world_state(w).expect("bws")
            ));
        }
    }
}

#[test]
fn g0_global_burst_contact_pool_deterministic_across_threads() {
    // At trunk_z = 0.42 all 4 feet penetrate flat ground (`z = 0.42 - 0.45 = -0.03 < 0`),
    // generating exactly 4 contacts per touching world (trunk stays above ground).
    let model = Arc::new(
        BatchWorldModel::compile(&quadruped_spec(0.42, false, make_shared_assets()))
            .expect("compile"),
    );
    let nsim = 24usize;
    let pool_cfg = GlobalContactPoolConfig {
        max_total_contacts: 12, // fits exactly 3 touching worlds (3 * 4 = 12)
        per_world_cap: 5,
    };

    let mut ref_state: Option<Vec<f64>> = None;
    let mut ref_statuses: Option<Vec<WorldStatus>> = None;
    let mut ref_rec: Option<Vec<f64>> = None;

    for n_threads in [1usize, 2, 4, 8] {
        let mut r = BatchRunner::new(
            Arc::clone(&model),
            nsim,
            BatchConfig {
                n_threads,
                persistent: true,
                global_contact_pool: Some(pool_cfg),
                ..BatchConfig::default()
            },
        )
        .expect("pool runner");
        // Even worlds in {0, 2, 4, 6, 8, 10} touch ground (4 contacts each); all others hover at z = 2.0 (0 contacts).
        for w in 0..nsim {
            if !(w % 2 == 0 && w <= 10) {
                r.world_qpos_mut(w).expect("qp")[2] = 2.0;
            }
        }
        let out = r
            .rollout(
                None,
                3,
                BatchRolloutControls::None,
                &[
                    BatchRecordSpec::ContactCount,
                    BatchRecordSpec::State(BatchStateMask::QPOS),
                ],
            )
            .expect("pool rollout");

        // Worlds 0, 2, 4 admitted (12 contacts total); worlds 6, 8, 10 quarantined deterministically!
        assert_eq!(out.receipt.failed_worlds, 3);
        assert_eq!(out.receipt.healthy_worlds, nsim - 3);
        for w in [0usize, 2, 4] {
            assert_eq!(r.status(w).expect("st"), &WorldStatus::Healthy);
        }
        for w in [6usize, 8, 10] {
            assert!(matches!(
                r.status(w).expect("st"),
                WorldStatus::Failed(WorldFailure::ContactBudgetExceeded {
                    world,
                    needed: 4,
                    capacity: 0,
                    global_pool: true,
                }) if *world == w
            ));
        }
        // Quiet hovering worlds keep stepping even after earlier worlds overflowed the pool!
        assert_eq!(r.status(11).expect("st11"), &WorldStatus::Healthy);
        assert_eq!(out.receipt.completed_steps[11], 3);

        let gp = r.global_contact_pool().expect("gp");
        assert_eq!(gp.last_used(), 12);
        assert_eq!(gp.peak_used(), 12);
        assert_eq!(gp.world_range(0), 0..4);
        assert_eq!(gp.world_range(2), 4..8);
        assert_eq!(gp.world_range(4), 8..12);
        assert_eq!(gp.world_range(6), 0..0);
        assert_eq!(gp.overflow_events(), 3);

        if let (Some(rs), Some(rst), Some(rr)) = (&ref_state, &ref_statuses, &ref_rec) {
            assert!(f64_slice_bits_eq(r.state_flat(), rs));
            assert_eq!(r.statuses(), rst.as_slice());
            assert!(f64_slice_bits_eq(out.records[1].as_slice(), rr));
        } else {
            ref_state = Some(r.state_flat().to_vec());
            ref_statuses = Some(r.statuses().to_vec());
            ref_rec = Some(out.records[1].as_slice().to_vec());
        }
    }

    // Per-world cap refusal triggers `global_pool: false` without stealing global slots.
    let mut r_pw = BatchRunner::new(
        Arc::clone(&model),
        4,
        BatchConfig {
            n_threads: 2,
            persistent: true,
            global_contact_pool: Some(GlobalContactPoolConfig {
                max_total_contacts: 20,
                per_world_cap: 2,
            }),
            ..BatchConfig::default()
        },
    )
    .expect("pw");
    r_pw.world_qpos_mut(1).expect("q")[2] = 2.0;
    r_pw.world_qpos_mut(2).expect("q")[2] = 2.0;
    r_pw.world_qpos_mut(3).expect("q")[2] = 2.0;
    let rec = r_pw.step(None, 1, BatchStage::None).expect("step pw");
    assert_eq!(rec.failed_worlds, 1);
    assert!(matches!(
        r_pw.status(0).expect("st0"),
        WorldStatus::Failed(WorldFailure::ContactBudgetExceeded {
            world: 0,
            capacity: 2,
            global_pool: false,
            ..
        })
    ));
    assert_eq!(r_pw.global_contact_pool().expect("gp").last_used(), 0);
}

#[test]
fn g4_cx_cancellation_clean_drain_and_zero_partial_corruption() {
    let nsim = 64usize;
    let n_steps = 10usize;
    let model = Arc::new(
        BatchWorldModel::compile(&quadruped_spec(0.46, false, make_shared_assets()))
            .expect("compile"),
    );
    let arena_pool = ArenaPool::new(ArenaConfig::default());
    let skey = StreamKey {
        seed: 42,
        kernel_id: BATCH_RNG_KERNEL_ID,
        tile: 0,
        iteration: 0,
    };

    // Subcase A: Pre-cancelled gate -> all worlds Cancelled, zero state changes.
    let mut r_pre = BatchRunner::new(
        Arc::clone(&model),
        nsim,
        BatchConfig {
            n_threads: 4,
            persistent: false,
            ..BatchConfig::default()
        },
    )
    .expect("r_pre");
    let pre_snap = r_pre.state_flat().to_vec();
    let pre_gate = CancelGate::new_clock_free();
    pre_gate.request();
    arena_pool.scope(|arena| {
        let cx = Cx::new(
            &pre_gate,
            arena,
            skey,
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let rec = r_pre
            .step_with_cx(None, 4, BatchStage::None, &cx)
            .expect("pre cancel step");
        assert_eq!(rec.cancelled_worlds, nsim);
        assert_eq!(rec.healthy_worlds, 0);
        assert_eq!(rec.failed_worlds, 0);
        assert!(rec.completed_steps.iter().all(|&c| c == 0));
    });
    assert!(f64_slice_bits_eq(r_pre.state_flat(), &pre_snap));

    // Subcase B: Deterministic mid-batch cancellation during 4-thread rollout.
    let ctrl = make_ctrl_matrix(RunId(777), nsim, n_steps, model.nu);
    let mut r_cancel = BatchRunner::new(
        Arc::clone(&model),
        nsim,
        BatchConfig {
            n_threads: 4,
            persistent: true,
            run_id: RunId(777),
            ..BatchConfig::default()
        },
    )
    .expect("r_cancel");
    let mid_gate = CancelGate::new_clock_free();
    let ticks = AtomicUsize::new(0);
    let cancel_out = arena_pool.scope(|arena| {
        let cx = Cx::new(
            &mid_gate,
            arena,
            skey,
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        r_cancel
            .rollout_with_cx_hook(
                None,
                n_steps,
                BatchRolloutControls::Homogeneous {
                    mask: BatchStateMask::CTRL,
                    values: &ctrl,
                },
                &[BatchRecordSpec::State(BatchStateMask::INTEGRATION)],
                &cx,
                |_world, _step| {
                    if ticks.fetch_add(1, Ordering::AcqRel) + 1 >= 35 {
                        mid_gate.request();
                    }
                },
            )
            .expect("mid cancel rollout")
    });
    assert_eq!(cancel_out.receipt.failed_worlds, 0);
    assert!(cancel_out.receipt.cancelled_worlds > 0);
    assert_eq!(
        cancel_out.receipt.healthy_worlds + cancel_out.receipt.cancelled_worlds,
        nsim
    );

    // Build full uncancelled reference trajectory to verify EVERY world matches exact `m = completed_steps[w]` bits!
    let mut r_ref = BatchRunner::new(
        Arc::clone(&model),
        nsim,
        BatchConfig {
            n_threads: 1,
            persistent: false,
            run_id: RunId(777),
            ..BatchConfig::default()
        },
    )
    .expect("r_ref");
    let ref_initial = r_ref.state_flat().to_vec();
    let ref_out = r_ref
        .rollout(
            None,
            n_steps,
            BatchRolloutControls::Homogeneous {
                mask: BatchStateMask::CTRL,
                values: &ctrl,
            },
            &[BatchRecordSpec::State(BatchStateMask::INTEGRATION)],
        )
        .expect("ref rollout");
    let nstate = r_ref.nstate().expect("nstate");

    for w in 0..nsim {
        let done = cancel_out.receipt.completed_steps[w];
        let actual = r_cancel.world_state(w).expect("ws");
        if done == 0 {
            assert!(f64_slice_bits_eq(
                actual,
                &ref_initial[w * nstate..(w + 1) * nstate]
            ));
        } else {
            let expected = ref_out.records[0].world_step_slice(w, done - 1);
            assert!(
                f64_slice_bits_eq(actual, expected),
                "world {w} partial row corruption at done={done}"
            );
            // Cancelled remaining recorder rows repeat `done - 1` cleanly.
            for k in done..n_steps {
                assert!(f64_slice_bits_eq(
                    cancel_out.records[0].world_step_slice(w, k),
                    expected
                ));
            }
        }
    }

    // Subcase C: `apply_with_cx` user error quarantine.
    let ok_gate = CancelGate::new_clock_free();
    let app_rec = arena_pool.scope(|arena| {
        let cx = Cx::new(
            &ok_gate,
            arena,
            skey,
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        r_ref
            .apply_with_cx(Some(&[0, 5, 10]), false, &cx, |w, _m, _d, _wcx| {
                if w == 5 {
                    Err("injected apply error".to_owned())
                } else {
                    Ok(())
                }
            })
            .expect("apply")
    });
    assert_eq!(app_rec.healthy_worlds, 2);
    assert_eq!(app_rec.failed_worlds, 1);
    assert!(matches!(
        r_ref.status(5).expect("st5"),
        WorldStatus::Failed(WorldFailure::UserError { world: 5, .. })
    ));
}

#[cfg(feature = "robotics-world")]
mod robotics {
    use super::*;
    use fs_runtime::batch::BatchStepReceipt;
    use fs_runtime::robotics_world::RoboticsWorldConfig;

    fn advance(runner: &mut BatchRunner, ids: Option<&[usize]>, n: usize) -> BatchStepReceipt {
        advance_at_gate(runner, ids, n, &CancelGate::new_clock_free())
    }

    fn advance_at_gate(
        runner: &mut BatchRunner,
        ids: Option<&[usize]>,
        n: usize,
        gate: &CancelGate,
    ) -> BatchStepReceipt {
        let key = StreamKey {
            seed: 0,
            kernel_id: BATCH_RNG_KERNEL_ID,
            tile: 0,
            iteration: 0,
        };
        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            let cx = Cx::new(gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            let config = RoboticsWorldConfig {
                max_constraint_rows: 32,
                ..Default::default()
            };
            runner
                .step_robotics(ids, n, config, &cx)
                .expect("step_robotics")
        })
    }

    fn free_bodies(xs: &[f64]) -> BatchModelSpec {
        let template = quadruped_spec(1.0, false, BatchAssets::default());
        let mut spec = BatchModelSpec {
            gravity: [0.0; 3],
            ..Default::default()
        };
        for (body, &x) in xs.iter().enumerate() {
            spec.bodies.push(BodySpec {
                ipos: [0.0; 3],
                mass: 2.0,
                inertia: [0.02, 0.03, 0.04],
                ..template.bodies[0].clone()
            });
            spec.joints.push(JointSpec {
                body,
                qpos0: vec![x, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                ..template.joints[0].clone()
            });
            spec.geoms.push(GeomSpec {
                body,
                radius: 0.1,
                ..template.geoms[0].clone()
            });
        }
        spec
    }

    #[test]
    fn moving_pair_transfers_momentum_above_the_floor_and_respects_contact_cap() {
        let mut spec = free_bodies(&[-0.099, 0.099]);
        let model = Arc::new(BatchWorldModel::compile(&spec).unwrap());
        spec.contact_cap = Some(0);
        let capped = Arc::new(BatchWorldModel::compile(&spec).unwrap());
        let mut runner = BatchRunner::with_heterogeneous_models(
            vec![model.clone(), capped, model],
            BatchConfig {
                persistent: true,
                n_threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
        for w in 0..3 {
            runner
                .world_state_component_mut(w, BatchStateMask::QVEL)
                .unwrap()[3] = 1.0;
        }
        let before = runner.world_state(1).unwrap().to_vec();
        let receipt = advance(&mut runner, Some(&[0, 1]), 1);
        assert_eq!(receipt.completed_steps, [1, 0], "{:?}", runner.statuses());
        let v = runner
            .world_state_component(0, BatchStateMask::QVEL)
            .unwrap();
        assert!(v[9] > 0.0 && v[3] < 1.0, "{v:?}");
        assert!((v[3] + v[9] - 1.0).abs() < 1e-12);
        assert_eq!(runner.persistent_world_data(0).unwrap().unwrap().ncon, 1);
        assert!(matches!(
            runner.statuses()[1],
            WorldStatus::Failed(WorldFailure::ContactBudgetExceeded {
                capacity: 0,
                needed: 1,
                ..
            })
        ));
        assert_eq!(runner.world_state(1).unwrap(), before);
        assert_eq!(runner.world_state(2).unwrap(), before);
    }

    #[test]
    fn rotated_world_torque_com_force_and_broadcast_mass_give_analytic_accelerations() {
        let mut spec = free_bodies(&[0.0]);
        let s = std::f64::consts::FRAC_1_SQRT_2;
        spec.joints[0].qpos0[3..].copy_from_slice(&[s, 0.0, 0.0, s]);
        let model = Arc::new(BatchWorldModel::compile(&spec).unwrap());
        let mut rows = Vec::new();
        for (persistent, n_threads) in [(false, 1), (true, 2)] {
            let mut runner = BatchRunner::new(
                model.clone(),
                2,
                BatchConfig {
                    persistent,
                    n_threads,
                    ..Default::default()
                },
            )
            .unwrap();
            runner
                .set_periodic_field(ModelField::BodyMass, 2, vec![2.0, 4.0])
                .unwrap();
            runner.set_const(None).unwrap();
            for w in 0..2 {
                runner
                    .world_state_component_mut(w, BatchStateMask::TIME)
                    .unwrap()[0] = 1.0;
                runner
                    .world_state_component_mut(w, BatchStateMask::QFRC_APPLIED)
                    .unwrap()[0] = 0.06;
                runner
                    .world_state_component_mut(w, BatchStateMask::XFRC_APPLIED)
                    .unwrap()[4] = 8.0;
            }
            let receipt = advance(&mut runner, None, 2);
            assert_eq!(receipt.completed_steps, [2, 2], "{:?}", runner.statuses());
            let t = 2.0 * spec.timestep;
            for (w, mass) in [2.0, 4.0].into_iter().enumerate() {
                // A quarter-turn about Z aligns the body Y inertia with world X.
                let expected = [t * 0.06 / 0.03, 0.0, 0.0, 0.0, t * 8.0 / mass, 0.0];
                let v = runner
                    .world_state_component(w, BatchStateMask::QVEL)
                    .unwrap();
                assert!(max_abs_diff(v, &expected) < 1e-12, "{v:?}");
                let time = runner
                    .world_state_component(w, BatchStateMask::TIME)
                    .unwrap()[0];
                assert!((time - 1.0 - t).abs() < 1e-14);
            }
            rows.push(runner.state_flat().to_vec());
        }
        assert!(f64_slice_bits_eq(&rows[0], &rows[1]));
    }

    #[test]
    fn off_centre_mass_load_resumes_without_spurious_torque_or_lost_time() {
        let mut spec = free_bodies(&[1.0]);
        spec.bodies[0].ipos = [0.15, 0.0, 0.0];
        let model = Arc::new(BatchWorldModel::compile(&spec).unwrap());
        let mut runner = BatchRunner::new(model, 1, BatchConfig::default()).unwrap();
        // Eight newtons along Y through the offset CoM should translate the
        // entire 2 kg body without spinning it about the link origin.
        runner
            .world_state_component_mut(0, BatchStateMask::XFRC_APPLIED)
            .unwrap()[4] = 8.0;
        assert_eq!(advance(&mut runner, None, 1).completed_steps, [1]);
        let accepted = runner.state_flat().to_vec();
        let gate = CancelGate::new_clock_free();
        gate.request();
        let cancelled = advance_at_gate(&mut runner, None, 1, &gate);
        assert_eq!(cancelled.cancelled_worlds, 1);
        assert_eq!(cancelled.completed_steps, [0]);
        assert!(f64_slice_bits_eq(&accepted, runner.state_flat()));
        assert_eq!(advance(&mut runner, None, 1).completed_steps, [1]);
        let time = runner
            .world_state_component(0, BatchStateMask::TIME)
            .unwrap()[0];
        let v = runner
            .world_state_component(0, BatchStateMask::QVEL)
            .unwrap();
        assert_eq!(time, 2.0 * spec.timestep);
        assert!(
            max_abs_diff(v, &[0., 0., 0., 0., 4.0 * time, 0.]) < 1e-12,
            "{v:?}"
        );
    }

    #[test]
    fn energy_guard_checks_the_committed_pose_and_preserves_the_last_safe_row() {
        let mut spec = two_tree_sleep_spec();
        spec.sleep.enabled = false;
        spec.timestep = 0.125;
        spec.gravity = [0.0, 0.0, -8.0];
        spec.joints[0].kind = BatchJointKind::Slide;
        spec.joints[0].axis = [0.0, 0.0, 1.0];
        spec.joints[0].armature = 0.5;
        spec.joints[0].stiffness = 0.0;
        spec.joints[0].damping = 0.0;
        spec.divergence.max_abs_energy = 1.0;
        let balanced = Arc::new(BatchWorldModel::compile(&spec).unwrap());
        spec.bodies[0].pos[2] = 0.0;
        spec.bodies[0].ipos[2] = 0.0;
        spec.bodies[0].gravcomp = 0.0;
        let lifting = Arc::new(BatchWorldModel::compile(&spec).unwrap());
        let mut runner = BatchRunner::with_heterogeneous_models(
            vec![balanced.clone(), balanced.clone(), balanced, lifting],
            BatchConfig::default(),
        )
        .unwrap();
        // With 1.5 kg + 0.5 kg armature, 16 N adds 1 m/s per step. Exactly 1 J is
        // admissible. World 2 starts over budget but would end its first step at rest.
        for (w, force) in [16.0, 8.0, -32.0, 28.0].into_iter().enumerate() {
            runner
                .world_state_component_mut(w, BatchStateMask::QFRC_APPLIED)
                .unwrap()[0] = force;
        }
        runner
            .world_state_component_mut(2, BatchStateMask::QVEL)
            .unwrap()[0] = 2.0;
        let initial = runner.world_state(2).unwrap().to_vec();
        let receipt = advance(&mut runner, None, 2);
        assert_eq!(
            receipt.completed_steps,
            [1, 2, 0, 0],
            "{:?}",
            runner.statuses()
        );
        assert_eq!(runner.world_state(2).unwrap(), initial);
        let time = runner
            .world_state_component(0, BatchStateMask::TIME)
            .unwrap();
        let v = runner
            .world_state_component(0, BatchStateMask::QVEL)
            .unwrap();
        assert_eq!(time, [0.125]);
        assert!((v[0] - 1.0).abs() < 1e-12);
        // World 3 lifts the mass by 0.125 m, adding 1.5 J of potential to 1 J of motion.
        for (w, expected) in [(0, 4.0), (2, 4.0), (3, 2.5)] {
            assert!(
                matches!(
                    runner.statuses()[w],
                    WorldStatus::Failed(WorldFailure::Diverged { quantity: "energy", value, .. })
                        if (value - expected).abs() < 1e-12
                ),
                "{:?}",
                runner.statuses()[w]
            );
        }
    }

    #[test]
    fn second_step_divergence_keeps_first_accepted_slide_motor_step() {
        let mut spec = two_tree_sleep_spec();
        spec.sleep.enabled = false;
        spec.gravity = [0.0; 3];
        spec.joints[0].kind = BatchJointKind::Slide;
        spec.joints[0].armature = 0.0;
        spec.joints[0].stiffness = 0.0;
        spec.joints[0].damping = 0.0;
        spec.actuators[0].gear = 2.0;
        spec.actuators[0].force_range = [-0.75, 0.75];
        spec.divergence.max_abs_qvel = 0.015;
        let model = Arc::new(BatchWorldModel::compile(&spec).unwrap());
        let mut runner = BatchRunner::new(model, 1, BatchConfig::default()).unwrap();
        runner
            .world_state_component_mut(0, BatchStateMask::CTRL)
            .unwrap()[0] = 5.0;
        let receipt = advance(&mut runner, None, 3);
        assert_eq!(receipt.completed_steps, [1], "{:?}", runner.statuses());
        assert!(matches!(
            runner.statuses()[0],
            WorldStatus::Failed(WorldFailure::Diverged {
                quantity: "qvel",
                ..
            })
        ));
        let v = runner
            .world_state_component(0, BatchStateMask::QVEL)
            .unwrap();
        assert!((v[0] - spec.timestep * 2.0 * 0.75 / 1.5).abs() < 1e-12);
        assert_eq!(
            runner
                .world_state_component(0, BatchStateMask::TIME)
                .unwrap()[0],
            spec.timestep
        );
    }
}

#[test]
fn throughput_receipt_quadruped_and_humanoid_64_worlds() {
    let nsim = 64usize;
    let n_steps = 20usize;
    let assets = make_shared_assets();
    let q_model = Arc::new(
        BatchWorldModel::compile(&quadruped_spec(0.45, false, assets.clone())).expect("quad"),
    );
    let h_model = Arc::new(BatchWorldModel::compile(&humanoid_spec(assets)).expect("hum"));

    for (label, model, persistent) in [
        ("quadruped_q_non_persistent", Arc::clone(&q_model), false),
        ("quadruped_q_persistent", Arc::clone(&q_model), true),
        ("humanoid_h_non_persistent", Arc::clone(&h_model), false),
        ("humanoid_h_persistent", Arc::clone(&h_model), true),
    ] {
        let mut r = BatchRunner::new(
            Arc::clone(&model),
            nsim,
            BatchConfig {
                n_threads: 4,
                persistent,
                run_id: RunId(999),
                ..BatchConfig::default()
            },
        )
        .expect("runner");
        let ctrl = make_ctrl_matrix(RunId(999), nsim, n_steps, model.nu);
        let t0 = Instant::now();
        let out = r
            .rollout(
                None,
                n_steps,
                BatchRolloutControls::Homogeneous {
                    mask: BatchStateMask::CTRL,
                    values: &ctrl,
                },
                &[BatchRecordSpec::Energy],
            )
            .expect("rollout");
        let elapsed_s = t0.elapsed().as_secs_f64().max(1.0e-9);
        let world_steps = (nsim * n_steps) as f64;
        let world_steps_per_sec = world_steps / elapsed_s;
        assert_eq!(out.receipt.healthy_worlds, nsim, "{label}");
        assert_eq!(out.receipt.failed_worlds, 0, "{label}");
        assert!(r.state_flat().iter().all(|v| v.is_finite()), "{label}");
        assert!(world_steps_per_sec.is_finite() && world_steps_per_sec > 0.0);
        println!(
            "THROUGHPUT_RECEIPT model={label} nsim={nsim} n_steps={n_steps} nv={} elapsed_ms={:.2} world_steps_per_sec={:.1}",
            model.nv,
            elapsed_s * 1_000.0,
            world_steps_per_sec
        );
    }
}
