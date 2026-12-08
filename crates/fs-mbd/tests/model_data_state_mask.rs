//! Gauntlet G0/G4/G5 integration tests for `Arc<ArticulatedModel>`,
//! [`ArticulatedData`], 15-bit [`StateMask`] (including `SLEEP`), and
//! [`StateLayout::extract_state`].

#![forbid(unsafe_code)]

use fs_ga::{Mat3, Quat, Se3, So3, So3Tangent, Twist, Vec3};
use fs_mbd::articulated::{
    ArticulatedError, ArticulatedModel, ArticulatedWorkspace, BaseState, FreeFloatingBaseState,
    JointModel, Link, SpatialInertia,
};
use fs_mbd::component::RigidBody;
use fs_mbd::component::mechanisms::{BacklashMesh, CompliantGearMesh, DryClutch};
use fs_mbd::model_data::ArticulatedData;
use fs_mbd::state_mask::{
    ALL_STATE_BITS, NUM_STATE_BITS, StateLayout, StateMask, StateMaskError, extract_state,
};
use std::sync::Arc;
use std::thread;

fn assert_send_sync<T: Send + Sync>() {}

fn identity_se3() -> Se3 {
    Se3::from_parts(
        So3::try_from_quat(Quat {
            w: 1.0,
            x: 0.0,
            y: 0.0,
            z: 0.0,
        })
        .unwrap(),
        Vec3::new(0.0, 0.0, 0.0),
    )
    .unwrap()
}

fn two_link_pendulum() -> ArticulatedModel {
    let inertia0 = SpatialInertia::new(
        1.4,
        Vec3::new(0.25, 0.0, 0.0),
        Mat3 {
            m: [0.04, 0.0, 0.0, 0.0, 0.09, 0.0, 0.0, 0.0, 0.11],
        },
    )
    .unwrap();
    let inertia1 = SpatialInertia::new(
        0.85,
        Vec3::new(0.20, -0.01, 0.0),
        Mat3 {
            m: [0.02, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.06],
        },
    )
    .unwrap();
    let link0 = Link::new(
        "upper".to_owned(),
        None,
        identity_se3(),
        JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
        inertia0,
    );
    let link1_pose = Se3::from_parts(
        So3::try_from_quat(Quat {
            w: 1.0,
            x: 0.0,
            y: 0.0,
            z: 0.0,
        })
        .unwrap(),
        Vec3::new(0.5, 0.0, 0.0),
    )
    .unwrap();
    let link1 = Link::new(
        "lower".to_owned(),
        Some(0),
        link1_pose,
        JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
        inertia1,
    );
    ArticulatedModel::new(vec![link0, link1]).unwrap()
}

fn rich_layout(model: &ArticulatedModel) -> StateLayout {
    StateLayout::for_articulated_model(model, false)
        .with_actuators(2, 2)
        .with_history(3)
        .with_equality(3)
        .with_mocap(2)
        .with_userdata(4)
        .with_plastic(2)
        .with_sleep(2)
}

fn populate_all_segments(data: &mut ArticulatedData) {
    data.time = 0.375;
    data.qpos.copy_from_slice(&[0.42, -0.71]);
    data.qvel.copy_from_slice(&[-0.19, 0.83]);
    data.act.copy_from_slice(&[0.25, -0.0]);
    data.history.copy_from_slice(&[1.1, -2.2, 3.3]);
    data.qacc_warmstart.copy_from_slice(&[0.5, -1.5]);
    data.ctrl.copy_from_slice(&[0.35, -0.12]);
    data.qfrc_applied.copy_from_slice(&[-0.08, 0.14]);
    for (i, slot) in data.xfrc_applied.iter_mut().enumerate() {
        *slot = (i as f64 - 5.5) * 0.03;
    }
    data.eq_active.copy_from_slice(&[true, false, true]);
    data.mocap_pos
        .copy_from_slice(&[1.0, 2.0, -3.0, 0.5, -0.25, 4.0]);
    data.mocap_quat
        .copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    data.userdata
        .copy_from_slice(&[42.0, -0.0, 1.0 / 3.0, -7.5]);
    data.plastic.copy_from_slice(&[0.015, -0.028]);
    data.sleep.copy_from_slice(&[0.0, 0.125]);
}

#[test]
fn g0_model_data_state_mask_and_stateless_components_are_send_sync() {
    assert_send_sync::<ArticulatedModel>();
    assert_send_sync::<Arc<ArticulatedModel>>();
    assert_send_sync::<ArticulatedData>();
    assert_send_sync::<ArticulatedWorkspace>();
    assert_send_sync::<StateMask>();
    assert_send_sync::<StateLayout>();
    assert_send_sync::<StateMaskError>();
    assert_send_sync::<RigidBody>();
    assert_send_sync::<CompliantGearMesh>();
    assert_send_sync::<BacklashMesh>();
    assert_send_sync::<DryClutch>();
}

#[test]
fn g0_state_mask_15_bits_and_composite_aliases() {
    assert_eq!(NUM_STATE_BITS, 15);
    assert_eq!(ALL_STATE_BITS, 0x7FFF);
    assert_eq!(StateMask::ALL_SINGLE_BITS.len(), 15);

    let mut union = StateMask::EMPTY;
    for (idx, &bit) in StateMask::ALL_SINGLE_BITS.iter().enumerate() {
        assert_eq!(bit.bits(), 1u32 << idx);
        assert_eq!(bit.count_bits(), 1);
        assert!(!union.intersects(bit));
        union |= bit;
    }
    assert_eq!(union.bits(), ALL_STATE_BITS);
    assert_eq!(union, StateMask::INTEGRATION);

    assert!(StateMask::from_bits(ALL_STATE_BITS).is_some());
    assert!(StateMask::from_bits(1u32 << 15).is_none());
    assert!(StateMask::from_bits(u32::MAX).is_none());
    assert_eq!(
        StateMask::from_bits_truncate(u32::MAX),
        StateMask::INTEGRATION
    );

    assert_eq!(
        StateMask::PHYSICS,
        StateMask::QPOS
            | StateMask::QVEL
            | StateMask::ACT
            | StateMask::HISTORY
            | StateMask::PLASTIC
    );
    assert_eq!(
        StateMask::FULL_PHYSICS,
        StateMask::TIME | StateMask::PHYSICS
    );
    assert_eq!(
        StateMask::USER,
        StateMask::CTRL
            | StateMask::QFRC_APPLIED
            | StateMask::XFRC_APPLIED
            | StateMask::EQ_ACTIVE
            | StateMask::MOCAP_POS
            | StateMask::MOCAP_QUAT
            | StateMask::USERDATA
    );
    assert!(StateMask::INTEGRATION.contains(StateMask::SLEEP));
    assert_eq!(
        (!StateMask::SLEEP) | StateMask::SLEEP,
        StateMask::INTEGRATION
    );
    assert_eq!(
        (StateMask::QPOS | StateMask::SLEEP) ^ StateMask::SLEEP,
        StateMask::QPOS
    );
    assert_eq!(StateMask::FULL_PHYSICS & StateMask::QVEL, StateMask::QVEL);

    let iterated: Vec<StateMask> = StateMask::INTEGRATION.iter_single_bits().collect();
    assert_eq!(iterated.as_slice(), &StateMask::ALL_SINGLE_BITS);
}

#[test]
fn g4_shared_arc_model_parallel_rollouts_match_serial_bit_for_bit() {
    let model = Arc::new(two_link_pendulum());
    let base = BaseState::stationary(identity_se3());
    let gravity = Vec3::new(0.0, -9.81, 0.0);
    let dt = 0.002;
    let initial_angles = [(0.3, -0.4), (-0.6, 0.25), (1.1, -0.9), (0.05, 0.85)];

    let serial: Vec<Vec<f64>> = initial_angles
        .iter()
        .map(|&(q0, q1)| {
            let mut d = ArticulatedData::new(Arc::clone(&model));
            d.qpos.copy_from_slice(&[q0, q1]);
            d.ctrl.copy_from_slice(&[0.15 * q0, -0.1 * q1]);
            for _ in 0..25 {
                d.step_prescribed_euler(base, gravity, dt).unwrap();
            }
            d.get_state_vec(StateMask::INTEGRATION)
        })
        .collect();

    let parallel: Vec<Vec<f64>> = thread::scope(|s| {
        let handles: Vec<_> = initial_angles
            .iter()
            .map(|&(q0, q1)| {
                let shared = Arc::clone(&model);
                s.spawn(move || {
                    let mut d = ArticulatedData::new(shared);
                    d.qpos.copy_from_slice(&[q0, q1]);
                    d.ctrl.copy_from_slice(&[0.15 * q0, -0.1 * q1]);
                    for _ in 0..25 {
                        d.step_prescribed_euler(base, gravity, dt).unwrap();
                    }
                    d.get_state_vec(StateMask::INTEGRATION)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (ser, par) in serial.iter().zip(&parallel) {
        assert_eq!(ser.len(), par.len());
        for (a, b) in ser.iter().zip(par) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
    // Distinct initial conditions must evolve independently.
    assert_ne!(serial[0][1].to_bits(), serial[1][1].to_bits());
}

#[test]
fn g5_bit_exact_mid_rollout_checkpoint_resume_including_sleep_and_scratch_isolation() {
    let model = Arc::new(two_link_pendulum());
    let layout = rich_layout(&model);
    let base = BaseState::stationary(identity_se3());
    let gravity = Vec3::new(0.0, -9.81, 0.0);
    let dt = 0.0025;

    let mut primary = ArticulatedData::with_layout(Arc::clone(&model), layout, false).unwrap();
    populate_all_segments(&mut primary);

    for _ in 0..10 {
        primary.step_prescribed_euler(base, gravity, dt).unwrap();
    }

    let mut snapshot = vec![0.0; primary.state_size(StateMask::INTEGRATION)];
    let written = primary
        .get_state(StateMask::INTEGRATION, &mut snapshot)
        .unwrap();
    assert_eq!(written, snapshot.len());

    // Continue primary 10 more steps to obtain reference end state.
    for _ in 0..10 {
        primary.step_prescribed_euler(base, gravity, dt).unwrap();
    }

    // Create resumed world, poison EVERY state field and transient scratch buffer.
    let mut resumed = ArticulatedData::with_layout(Arc::clone(&model), layout, false).unwrap();
    resumed.time = 999.0;
    resumed.qpos.fill(-12.3);
    resumed.qvel.fill(77.7);
    resumed.act.fill(5.5);
    resumed.history.fill(-9.9);
    resumed.qacc_warmstart.fill(123.0);
    resumed.ctrl.fill(-44.0);
    resumed.qfrc_applied.fill(88.0);
    resumed.xfrc_applied.fill(-3.0);
    resumed.eq_active.fill(false);
    resumed.mocap_pos.fill(50.0);
    resumed.mocap_quat.fill(0.5);
    resumed.userdata.fill(-111.0);
    resumed.plastic.fill(9.25);
    resumed.sleep.fill(-1.0);
    resumed.contact_buffer.extend_from_slice(&[1.0, 2.0, 3.0]);
    resumed.constraint_buffer.extend_from_slice(&[-4.0, -5.0]);
    let _ = resumed.forward_kinematics(base).unwrap();

    resumed
        .set_state(StateMask::INTEGRATION, &snapshot)
        .unwrap();

    // Clone with empty scratch must compare equal via PartialEq despite differing scratch.
    let clean_clone = resumed.clone();
    assert_eq!(resumed, clean_clone);
    assert!(!resumed.contact_buffer.is_empty());
    assert!(clean_clone.contact_buffer.is_empty());

    // Continue resumed world 10 more steps: must match primary bit-for-bit across all 15 segments.
    for _ in 0..10 {
        resumed.step_prescribed_euler(base, gravity, dt).unwrap();
    }
    assert!(primary.state_bits_eq(&resumed, StateMask::INTEGRATION));
    assert_eq!(primary, resumed);

    // Explicitly verify SLEEP bit governs continuation and is missed without StateMask::SLEEP.
    let mut sleeping = ArticulatedData::with_layout(Arc::clone(&model), layout, false).unwrap();
    populate_all_segments(&mut sleeping);
    sleeping.sleep[0] = -1.0; // asleep sentinel
    let snap_full = sleeping.get_state_vec(StateMask::INTEGRATION);
    let mask_without_sleep = StateMask::INTEGRATION.difference(StateMask::SLEEP);
    let snap_no_sleep = sleeping.get_state_vec(mask_without_sleep);

    let mut resume_with_sleep =
        ArticulatedData::with_layout(Arc::clone(&model), layout, false).unwrap();
    resume_with_sleep
        .set_state(StateMask::INTEGRATION, &snap_full)
        .unwrap();

    let mut resume_no_sleep =
        ArticulatedData::with_layout(Arc::clone(&model), layout, false).unwrap();
    resume_no_sleep.sleep[0] = 0.0; // awake prior state
    resume_no_sleep
        .set_state(mask_without_sleep, &snap_no_sleep)
        .unwrap();

    for _ in 0..5 {
        sleeping.step_prescribed_euler(base, gravity, dt).unwrap();
        resume_with_sleep
            .step_prescribed_euler(base, gravity, dt)
            .unwrap();
        resume_no_sleep
            .step_prescribed_euler(base, gravity, dt)
            .unwrap();
    }
    assert!(sleeping.state_bits_eq(&resume_with_sleep, StateMask::INTEGRATION));
    assert!(!sleeping.state_bits_eq(&resume_no_sleep, StateMask::QPOS));
}

#[test]
fn g0_extract_state_without_live_data_matches_get_state_bit_for_bit() {
    let model = Arc::new(two_link_pendulum());
    let layout = rich_layout(&model);
    let mut data = ArticulatedData::with_layout(Arc::clone(&model), layout, false).unwrap();
    populate_all_segments(&mut data);

    let full = data.get_state_vec(StateMask::INTEGRATION);

    // Every single bit.
    for &bit in &StateMask::ALL_SINGLE_BITS {
        let mut extracted = vec![0.0; layout.state_size(bit)];
        let n = extract_state(&layout, &full, StateMask::INTEGRATION, &mut extracted, bit).unwrap();
        assert_eq!(n, extracted.len());
        let direct = data.get_state_vec(bit);
        for (a, b) in extracted.iter().zip(&direct) {
            assert_eq!(a.to_bits(), b.to_bits(), "mismatch on bit {bit:?}");
        }
    }

    // Composite aliases and deterministic multi-bit subsets (both from INTEGRATION and partial src).
    let composites = [
        StateMask::EMPTY,
        StateMask::PHYSICS,
        StateMask::FULL_PHYSICS,
        StateMask::USER,
        StateMask::INTEGRATION,
        StateMask::TIME | StateMask::QPOS | StateMask::SLEEP,
        StateMask::ACT | StateMask::EQ_ACTIVE | StateMask::MOCAP_QUAT | StateMask::PLASTIC,
    ];
    for &dst in &composites {
        let mut extracted = vec![0.0; layout.state_size(dst)];
        layout
            .extract_state(&full, StateMask::INTEGRATION, &mut extracted, dst)
            .unwrap();
        let direct = data.get_state_vec(dst);
        assert_eq!(extracted.len(), direct.len());
        for (a, b) in extracted.iter().zip(&direct) {
            assert_eq!(a.to_bits(), b.to_bits(), "mismatch on mask {dst:?}");
        }
    }

    let mut lcg = 0x9E37_79B9_u32;
    for _ in 0..64 {
        lcg = lcg.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let src_mask = StateMask::from_bits_truncate(lcg);
        lcg = lcg.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let dst_mask = src_mask & StateMask::from_bits_truncate(lcg);

        let src_buf = data.get_state_vec(src_mask);
        let mut extracted = vec![0.0; layout.state_size(dst_mask)];
        data.extract_state(&src_buf, src_mask, &mut extracted, dst_mask)
            .unwrap();
        let direct = data.get_state_vec(dst_mask);
        for (a, b) in extracted.iter().zip(&direct) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}

#[test]
fn g0_copy_state_free_floating_reset_and_atomic_refusals() {
    let model = Arc::new(two_link_pendulum());
    let layout = rich_layout(&model);
    let mut src = ArticulatedData::with_layout(Arc::clone(&model), layout, false).unwrap();
    populate_all_segments(&mut src);
    let mut dst = ArticulatedData::with_layout(Arc::clone(&model), layout, false).unwrap();

    // Selective copy leaves unrequested segments untouched.
    dst.sleep.copy_from_slice(&[-5.0, -6.0]);
    ArticulatedData::copy_state(StateMask::QPOS | StateMask::QVEL, &src, &mut dst).unwrap();
    assert!(src.state_bits_eq(&dst, StateMask::QPOS | StateMask::QVEL));
    assert_eq!(dst.sleep, [-5.0, -6.0]);

    // Refusals: SubsetViolation, BufferLength, LayoutMismatch, NonFiniteFlag (atomic!).
    let partial = src.get_state_vec(StateMask::QPOS);
    let mut out = vec![0.0; layout.state_size(StateMask::QVEL)];
    assert_eq!(
        layout.extract_state(&partial, StateMask::QPOS, &mut out, StateMask::QVEL),
        Err(StateMaskError::SubsetViolation {
            src_mask: StateMask::QPOS,
            dst_mask: StateMask::QVEL,
        })
    );
    let mut short = vec![0.0; 1];
    assert_eq!(
        src.get_state(StateMask::QPOS, &mut short),
        Err(StateMaskError::BufferLength {
            expected: 2,
            actual: 1,
        })
    );

    let mut bad_snap = src.get_state_vec(StateMask::TIME | StateMask::EQ_ACTIVE);
    bad_snap[0] = 777.0;
    bad_snap[2] = f64::NAN;
    let before = dst.clone();
    assert_eq!(
        dst.set_state(StateMask::TIME | StateMask::EQ_ACTIVE, &bad_snap),
        Err(StateMaskError::NonFiniteFlag { index: 1 })
    );
    assert_eq!(dst, before);

    // Free-floating base round-trip and prescribed-step refusal.
    let mut ff = ArticulatedData::free_floating(Arc::clone(&model));
    assert!(ff.is_free_floating());
    assert_eq!(ff.layout().nq, 7 + model.dof_count());
    assert_eq!(ff.layout().nv, 6 + model.dof_count());
    assert_eq!(
        ArticulatedData::copy_state(StateMask::QPOS, &src, &mut ff),
        Err(StateMaskError::LayoutMismatch)
    );

    let rot = So3::exp(So3Tangent::new(Vec3::new(0.2, -0.35, 0.5))).unwrap();
    let pose = Se3::from_parts(rot, Vec3::new(1.5, -2.25, 0.75)).unwrap();
    let twist = Twist::new(Vec3::new(0.1, -0.2, 0.3), Vec3::new(-0.4, 0.5, -0.6));
    let base_ff = FreeFloatingBaseState::new(pose, twist);
    ff.set_free_base_state(base_ff).unwrap();
    let recovered = ff.free_base_state().unwrap().unwrap();
    let t = recovered.world_from_base.translation();
    assert!((t.x - 1.5).abs() <= 1.0e-14);
    assert!((t.y + 2.25).abs() <= 1.0e-14);
    assert!((t.z - 0.75).abs() <= 1.0e-14);
    assert_eq!(recovered.twist_body, twist);

    ff.qpos[3..7].copy_from_slice(&[0.0, 0.0, 0.0, 0.0]);
    assert_eq!(
        ff.free_base_state(),
        Err(StateMaskError::InvalidFreeBasePose)
    );

    assert!(matches!(
        ff.step_prescribed_euler(
            BaseState::stationary(identity_se3()),
            Vec3::new(0.0, -9.81, 0.0),
            0.01,
        ),
        Err(ArticulatedError::LengthMismatch { field: "qpos", .. })
    ));

    // Reset restores identity quaternions and retains Vec capacities.
    let qpos_cap = ff.qpos.capacity();
    ff.reset();
    assert_eq!(ff.qpos.capacity(), qpos_cap);
    assert_eq!(ff.qpos[3].to_bits(), 1.0_f64.to_bits());
    assert_eq!(ff.qpos[4..7], [0.0, 0.0, 0.0]);

    let mocap_cap = src.mocap_quat.capacity();
    src.reset();
    assert_eq!(src.mocap_quat.capacity(), mocap_cap);
    assert_eq!(src.mocap_quat, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
    assert!(src.eq_active.iter().all(|&f| !f));
}
