#![forbid(unsafe_code)]

use fs_math::det;
use fs_scenario::sensor::robotics::{
    CollisionTargetRef, ContactFieldMask, ContactMatchTarget, ContactReduction, ContactSensorSpec,
    FrameTargetRef, PhiloxStream, RoboticsSensorError, RoboticsSensorKind, RoboticsSensorSpec,
    SensorDataType, SensorHistoryInterp, SensorNoiseModel, SensorNoiseSpec, SensorSamplingSpec,
    SensorStage, apply_robotics_cutoff, apply_sensor_noise, validate_robotics_sensor_set,
};

#[test]
fn g0_metadata_validation_si_dims_and_stages() {
    let imu_acc = RoboticsSensorSpec::new(
        101,
        "imu_acc",
        RoboticsSensorKind::Accelerometer { site: 0 },
    )
    .with_cutoff(160.0)
    .with_sampling(
        SensorSamplingSpec::periodic_hz(200.0, 0.005, 8, SensorHistoryInterp::ZeroOrderHold)
            .expect("200 hz"),
    )
    .with_noise(
        SensorNoiseModel::Gaussian {
            std_dev: 0.02,
            bias: 0.001,
        },
        "BMI088 datasheet",
    );
    assert_eq!(imu_acc.stage(), SensorStage::Acc);
    assert_eq!(imu_acc.dim(), 3);
    assert_eq!(imu_acc.si_dims(), [1, 0, -2, 0, 0, 0]);
    assert_eq!(imu_acc.si_unit(), "m/s^2");

    let contact_pos = RoboticsSensorSpec::new(
        202,
        "foot_dist",
        RoboticsSensorKind::Contact(ContactSensorSpec {
            obj1: ContactMatchTarget::World,
            obj2: ContactMatchTarget::XBody(4),
            fields: ContactFieldMask::FOUND
                .union(ContactFieldMask::DIST)
                .union(ContactFieldMask::POS),
            reduction: ContactReduction::MinDist,
            max_slots: 4,
        }),
    );
    assert_eq!(contact_pos.stage(), SensorStage::Pos);
    assert_eq!(contact_pos.dim(), 4 * (1 + 1 + 3));

    let contact_vel = ContactSensorSpec {
        obj1: ContactMatchTarget::Wildcard,
        obj2: ContactMatchTarget::Body(2),
        fields: ContactFieldMask::LINVEL.union(ContactFieldMask::ANGVEL),
        reduction: ContactReduction::None,
        max_slots: 2,
    };
    assert_eq!(contact_vel.stage(), SensorStage::Vel);
    assert_eq!(contact_vel.output_dim(), 12);

    let frame_vel = RoboticsSensorSpec::new(
        303,
        "ee_rel_vel",
        RoboticsSensorKind::FrameLinVel {
            target: FrameTargetRef::Site(2),
            ref_frame: Some(FrameTargetRef::XBody(0)),
        },
    );
    assert_eq!(frame_vel.stage(), SensorStage::Vel);
    assert_eq!(frame_vel.si_dims(), [1, 0, -1, 0, 0, 0]);

    let total = validate_robotics_sensor_set(&[imu_acc.clone(), contact_pos, frame_vel])
        .expect("valid set");
    assert_eq!(total, 3 + 20 + 3);

    // Duplicate sensor_id refused.
    let dup_id = RoboticsSensorSpec::new(101, "other_name", RoboticsSensorKind::Clock);
    assert_eq!(
        validate_robotics_sensor_set(&[imu_acc.clone(), dup_id]),
        Err(RoboticsSensorError::DuplicateIdentifier { kind: "sensor_id" })
    );

    // Duplicate name refused.
    let dup_name = RoboticsSensorSpec::new(999, "imu_acc", RoboticsSensorKind::Clock);
    assert_eq!(
        validate_robotics_sensor_set(&[imu_acc, dup_name]),
        Err(RoboticsSensorError::DuplicateIdentifier { kind: "name" })
    );

    // Invalid parameters refused cleanly.
    let bad_noise = RoboticsSensorSpec::new(1, "bad", RoboticsSensorKind::Clock).with_noise(
        SensorNoiseModel::Gaussian {
            std_dev: -0.1,
            bias: 0.0,
        },
        "bad",
    );
    assert!(bad_noise.validate().is_err());

    let bad_cutoff =
        RoboticsSensorSpec::new(1, "bad_c", RoboticsSensorKind::Clock).with_cutoff(0.0);
    assert!(bad_cutoff.validate().is_err());

    assert!(ContactFieldMask::from_bits_checked(0).is_none());
    assert!(ContactFieldMask::from_bits_checked(1 << 9).is_none());
    assert_eq!(
        ContactFieldMask::ALL.slot_dim(),
        1 + 3 + 3 + 1 + 3 + 3 + 3 + 3 + 3
    );

    // Cutoff helper: GeomDist preserves negative penetration distance, Positive clamps [0, c].
    let mut gd = [-0.25];
    apply_robotics_cutoff(
        &mut gd,
        RoboticsSensorKind::GeomDist {
            target1: CollisionTargetRef::Geom(0),
            target2: CollisionTargetRef::Geom(1),
        },
        Some(0.1),
    );
    assert_eq!(gd[0], -0.25);
    let mut gd_far = [0.8];
    apply_robotics_cutoff(
        &mut gd_far,
        RoboticsSensorKind::GeomDist {
            target1: CollisionTargetRef::Geom(0),
            target2: CollisionTargetRef::Geom(1),
        },
        Some(0.1),
    );
    assert_eq!(gd_far[0], 0.1);
    let mut touch = [-1.0, 12.0];
    apply_robotics_cutoff(&mut touch, RoboticsSensorKind::Touch { site: 0 }, Some(5.0));
    assert_eq!(touch, [0.0, 5.0]);
}

#[test]
fn g5_noise_purity_and_deterministic_philox_keying() {
    let clean = RoboticsSensorSpec::new(
        (1_u64 << 40) | 7,
        "ankle_force",
        RoboticsSensorKind::Force { site: 1 },
    )
    .with_cutoff(500.0);
    let noisy = clean.clone().with_noise(
        SensorNoiseModel::Gaussian {
            std_dev: 1.5,
            bias: -0.25,
        },
        "ATI Mini45",
    );
    // Raw physics identity excludes noise metadata completely!
    assert_eq!(
        clean.raw_physics_identity_hash(),
        noisy.raw_physics_identity_hash()
    );
    assert_ne!(
        clean.canonical_identity_hash(),
        noisy.canonical_identity_hash()
    );

    let spec_a = noisy.noise_spec(0);
    let spec_b = RoboticsSensorSpec::new(
        (1_u64 << 40) | 8, // differs only above u32::MAX + low bit (full 64-bit key test)
        "gyro",
        RoboticsSensorKind::Gyro { site: 0 },
    )
    .with_noise(
        SensorNoiseModel::Uniform {
            half_width: 0.05,
            bias: 0.01,
        },
        "datasheet",
    )
    .noise_spec(3);
    let spec_c = SensorNoiseSpec::noiseless(999, 6, 1, SensorDataType::Positive);

    let raw = [10.0, -20.0, 300.0, 0.1, -0.2, 0.3, 42.0];

    // 1. Exact replay for identical (run_id, step, sensor_id).
    let mut r1 = raw;
    let mut r2 = raw;
    let mut s1 = PhiloxStream::new(0xDEAD_BEEF_CAFE_0001, 1_000_000_007);
    let mut s2 = PhiloxStream::new(0xDEAD_BEEF_CAFE_0001, 1_000_000_007);
    apply_sensor_noise(
        &mut r1,
        &[spec_a.clone(), spec_b.clone(), spec_c.clone()],
        &mut s1,
    )
    .expect("apply 1");
    apply_sensor_noise(
        &mut r2,
        &[spec_a.clone(), spec_b.clone(), spec_c.clone()],
        &mut s2,
    )
    .expect("apply 2");
    for k in 0..raw.len() {
        assert_eq!(r1[k].to_bits(), r2[k].to_bits(), "bit mismatch at {k}");
    }
    // Noiseless sensor slot untouched bitwise; draw count = 3*2 (Gaussian) + 3*1 (Uniform) + 0 = 9.
    assert_eq!(r1[6].to_bits(), raw[6].to_bits());
    assert_eq!(s1.draws_consumed(), 9);

    // 2. Shuffle invariance: reversing specs yields bitwise identical outputs!
    let mut r_rev = raw;
    let mut s_rev = PhiloxStream::new(0xDEAD_BEEF_CAFE_0001, 1_000_000_007);
    apply_sensor_noise(
        &mut r_rev,
        &[spec_c.clone(), spec_b.clone(), spec_a.clone()],
        &mut s_rev,
    )
    .expect("apply rev");
    for k in 0..raw.len() {
        assert_eq!(
            r1[k].to_bits(),
            r_rev[k].to_bits(),
            "shuffle mismatch at {k}"
        );
    }

    // 3. Sensor isolation: mutating spec_a noise leaves spec_b bitwise unchanged!
    let mut spec_a_heavy = spec_a.clone();
    spec_a_heavy.model = SensorNoiseModel::Gaussian {
        std_dev: 99.0,
        bias: 12.0,
    };
    let mut r_iso = raw;
    let mut s_iso = PhiloxStream::new(0xDEAD_BEEF_CAFE_0001, 1_000_000_007);
    apply_sensor_noise(
        &mut r_iso,
        &[spec_a_heavy, spec_b.clone(), spec_c],
        &mut s_iso,
    )
    .expect("apply iso");
    assert_ne!(r_iso[0].to_bits(), r1[0].to_bits());
    for k in 3..6 {
        assert_eq!(
            r_iso[k].to_bits(),
            r1[k].to_bits(),
            "isolation broken at {k}"
        );
    }

    // 4. Full 64-bit sensitivity to run_id, step, and sensor_id (no u32 truncation).
    let mut r_step = raw;
    let mut s_step = PhiloxStream::new(0xDEAD_BEEF_CAFE_0001, 1_000_000_008);
    apply_sensor_noise(&mut r_step, &[spec_a.clone()], &mut s_step).expect("step");
    assert_ne!(r_step[0].to_bits(), r1[0].to_bits());

    let mut r_run = raw;
    let mut s_run = PhiloxStream::new(0xDEAD_BEEF_CAFE_0002, 1_000_000_007);
    apply_sensor_noise(&mut r_run, &[spec_a.clone()], &mut s_run).expect("run");
    assert_ne!(r_run[0].to_bits(), r1[0].to_bits());

    let mut spec_hi = spec_a.clone();
    spec_hi.sensor_id ^= 1_u64 << 55;
    let mut r_id = raw;
    let mut s_id = PhiloxStream::new(0xDEAD_BEEF_CAFE_0001, 1_000_000_007);
    apply_sensor_noise(&mut r_id, &[spec_hi], &mut s_id).expect("hi id");
    assert_ne!(r_id[0].to_bits(), r1[0].to_bits());

    // 5. QuantizedGaussian grid rounding + BallQuat unit renormalization.
    let qg = SensorNoiseSpec {
        sensor_id: 50,
        offset: 0,
        dim: 1,
        model: SensorNoiseModel::QuantizedGaussian {
            std_dev: 0.2,
            bias: 0.0,
            resolution: 0.05,
        },
        cutoff: None,
        data_type: SensorDataType::Real,
        renormalize_unit: false,
        source: String::new(),
    };
    let quat_spec = RoboticsSensorSpec::new(51, "ball_q", RoboticsSensorKind::BallQuat { link: 0 })
        .with_noise(
            SensorNoiseModel::Gaussian {
                std_dev: 0.01,
                bias: 0.0,
            },
            "est",
        )
        .noise_spec(1);
    let mut buf = [1.03, 1.0, 0.0, 0.0, 0.0];
    let mut sq = PhiloxStream::new(7, 12);
    apply_sensor_noise(&mut buf, &[qg, quat_spec], &mut sq).expect("qg+quat");
    let ticks = (buf[0] / 0.05).round();
    assert!((buf[0] - ticks * 0.05).abs() <= 1.0e-14);
    let qn = det::sqrt(buf[1] * buf[1] + buf[2] * buf[2] + buf[3] * buf[3] + buf[4] * buf[4]);
    assert!((qn - 1.0).abs() <= 1.0e-14);

    // 6. Atomic validation: out-of-bounds second spec leaves first slice unmutated.
    let bad_oob = SensorNoiseSpec::noiseless(77, 10, 2, SensorDataType::Real);
    let mut untouched = raw;
    let mut s_bad = PhiloxStream::new(1, 2);
    assert!(apply_sensor_noise(&mut untouched, &[spec_a, bad_oob], &mut s_bad).is_err());
    for k in 0..raw.len() {
        assert_eq!(untouched[k].to_bits(), raw[k].to_bits());
    }

    // 7. Statistical moment sanity over 2048 steps of Box-Muller Gaussian N(bias, sigma^2).
    let bias = 1.5;
    let sigma = 0.4;
    let stat_spec = SensorNoiseSpec {
        sensor_id: 404,
        offset: 0,
        dim: 1,
        model: SensorNoiseModel::Gaussian {
            std_dev: sigma,
            bias,
        },
        cutoff: None,
        data_type: SensorDataType::Real,
        renormalize_unit: false,
        source: String::new(),
    };
    let n = 2048usize;
    let mut sum = 0.0;
    let mut sum_sq = 0.0;
    let mut st = PhiloxStream::new(12345, 0);
    for step in 0..n {
        st.set_step(step as u64);
        let mut x = [0.0];
        apply_sensor_noise(&mut x, std::slice::from_ref(&stat_spec), &mut st).expect("stat");
        sum += x[0];
        sum_sq += (x[0] - bias) * (x[0] - bias);
    }
    let mean = sum / (n as f64);
    let std_est = det::sqrt(sum_sq / (n as f64));
    assert!((mean - bias).abs() < 0.05, "mean={mean}");
    assert!((std_est - sigma).abs() < 0.05, "std_est={std_est}");
}

#[test]
fn inside_site_rangefinder_and_xbody_collision_ref_contract_and_hashing() {
    let inside = RoboticsSensorKind::InsideSite {
        target: FrameTargetRef::Site(0),
        site: 1,
    };
    let rf = RoboticsSensorKind::Rangefinder { site: 1 };
    let dist_body = RoboticsSensorKind::GeomDist {
        target1: CollisionTargetRef::Body(0),
        target2: CollisionTargetRef::WorldGeoms,
    };
    let dist_xbody = RoboticsSensorKind::GeomDist {
        target1: CollisionTargetRef::XBody(0),
        target2: CollisionTargetRef::WorldGeoms,
    };

    assert_eq!(inside.stage(), SensorStage::Pos);
    assert_eq!(inside.dim(), 1);
    assert_eq!(inside.data_type(), SensorDataType::Positive);
    assert_eq!(inside.si_dims(), [0, 0, 0, 0, 0, 0]);
    assert_eq!(inside.si_unit(), "1");
    assert_eq!(inside.label(), "inside-site");

    assert_eq!(rf.stage(), SensorStage::Pos);
    assert_eq!(rf.dim(), 1);
    assert_eq!(rf.data_type(), SensorDataType::Positive);
    assert_eq!(rf.si_dims(), [1, 0, 0, 0, 0, 0]);
    assert_eq!(rf.si_unit(), "m");
    assert_eq!(rf.label(), "rangefinder");

    let s_in = RoboticsSensorSpec::new(10, "in_zone", inside);
    let s_rf = RoboticsSensorSpec::new(11, "lidar", rf).with_cutoff(5.0);
    let s_db = RoboticsSensorSpec::new(12, "d_body", dist_body);
    let s_dx = RoboticsSensorSpec::new(12, "d_body", dist_xbody);
    s_in.validate().expect("inside valid");
    s_rf.validate().expect("rf valid");
    s_db.validate().expect("body dist valid");
    s_dx.validate().expect("xbody dist valid");

    assert_ne!(
        s_in.raw_physics_identity_hash(),
        s_rf.raw_physics_identity_hash()
    );
    assert_ne!(
        s_db.raw_physics_identity_hash(),
        s_dx.raw_physics_identity_hash(),
        "Body vs XBody collision target must produce distinct canonical digests"
    );
}
