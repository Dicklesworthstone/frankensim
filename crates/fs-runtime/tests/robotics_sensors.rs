#![forbid(unsafe_code)]

use fs_ports::PortKind;
use fs_runtime::robotics_sensors::{
    RoboticsSensorBank, attach_robotics_sensor_histories, probe_descriptor_for,
    read_runtime_probes_noisy,
};
use fs_runtime::{AssemblyRuntime, HistoryPosition, ProbeBinding};
use fs_scenario::sensor::robotics::{
    RoboticsSensorKind, RoboticsSensorSpec, SensorHistoryInterp, SensorNoiseModel,
    SensorSamplingSpec, SensorStage,
};
use fs_system::elements::{ControlledSource, Mass, Motion, SourceAccount};
use fs_system::{System, SystemBuilder};

#[test]
fn g0_periodic_200hz_imu_delay_and_cutoff() {
    // 1 kHz physics loop (dt = 1 ms), 200 Hz IMU (interval = 5 ms) with 5 ms transport delay.
    let dt = 1.0e-3;
    let imu_acc =
        RoboticsSensorSpec::new(1, "imu_acc", RoboticsSensorKind::Accelerometer { site: 0 })
            .with_cutoff(20.0)
            .with_sampling(
                SensorSamplingSpec::periodic_hz(
                    200.0,
                    0.005,
                    8,
                    SensorHistoryInterp::ZeroOrderHold,
                )
                .expect("200 hz"),
            )
            .with_noise(
                SensorNoiseModel::Gaussian {
                    std_dev: 0.05,
                    bias: 0.0,
                },
                "datasheet",
            );
    let joint_pos = RoboticsSensorSpec::new(2, "hip_q", RoboticsSensorKind::JointPos { link: 0 });

    let mut bank = RoboticsSensorBank::new(vec![imu_acc, joint_pos], 0.0, &[0.0, 0.0, 9.81, 0.0])
        .expect("bank init");
    assert_eq!(bank.total_dim(), 4);
    assert_eq!(bank.sample_count(0), Some(1));

    // Check SI probe descriptors.
    let descs = bank.probe_descriptors("pelvis");
    assert_eq!(descs[0].unit, "m/s^2");
    assert_eq!(descs[0].dims, [1, 0, -2, 0, 0, 0]);
    assert_eq!(descs[0].shape, vec![3]);
    assert_eq!(descs[1].shape, Vec::<usize>::new());

    let mut out = [0.0; 4];
    for step in 1usize..=20 {
        let t = (step as f64) * dt;
        // Raw x-acceleration grows linearly past cutoff 20.0 to test clamping at storage.
        let raw_ax = 2.0 * (step as f64);
        let raw_q = 0.1 * (step as f64);
        let full = [raw_ax, -1.0, 9.81, raw_q];
        let pos_committed = bank.record_stage(SensorStage::Pos, t, &full).expect("pos");
        let acc_committed = bank.record_stage(SensorStage::Acc, t, &full).expect("acc");
        assert_eq!(pos_committed, 1); // unbuffered hip_q always records
        let expected_tick = step % 5 == 0;
        assert_eq!(acc_committed, usize::from(expected_tick), "step {step}");

        bank.read_delayed(t, &mut out).expect("read");
        // Instantaneous joint_pos tracks current step exactly.
        assert!((out[3] - raw_q).abs() <= 1.0e-15);

        // 200 Hz IMU delayed by 5 ms (1 IMU period), ZOH:
        // t in [1..9] ms -> query in [-4..4] ms -> sample at t = 0 ms (ax = 0.0)
        // t in [10..14] ms -> query in [5..9] ms -> sample at t = 5 ms (ax = 10.0)
        // t in [15..19] ms -> query in [10..14] ms -> sample at t = 10 ms (ax = 20.0 clamped!)
        // t == 20 ms -> query = 15 ms -> sample at t = 15 ms (ax = min(30, 20) = 20.0 clamped!)
        let expected_ax = if step < 10 {
            0.0
        } else if step < 15 {
            10.0
        } else {
            20.0
        };
        assert_eq!(out[0], expected_ax, "step {step} t={t}");
    }
    // 1 initial sample at t=0 + 4 periodic ticks at 5, 10, 15, 20 ms = 5 samples!
    assert_eq!(bank.sample_count(0), Some(5));
    let mut imu_slice = [0.0; 3];
    let pos = bank
        .read_sensor_delayed(0, 0.020, &mut imu_slice)
        .expect("single read");
    assert_eq!(pos, Some(HistoryPosition::Within));
}

#[test]
fn g5_checkpoint_replay_and_zero_noise_mutation_during_step() {
    let dt = 1.0e-3;
    let base_spec = RoboticsSensorSpec::new(42, "gyro", RoboticsSensorKind::Gyro { site: 0 })
        .with_sampling(
            SensorSamplingSpec::periodic_hz(200.0, 0.005, 8, SensorHistoryInterp::Linear)
                .expect("sampling"),
        );
    let noisy_spec = base_spec.clone().with_noise(
        SensorNoiseModel::Gaussian {
            std_dev: 50.0,
            bias: 12.34,
        },
        "heavy noise",
    );

    let init = [0.1, -0.2, 0.3];
    let mut bank_clean = RoboticsSensorBank::new(vec![base_spec], 0.0, &init).expect("clean");
    let mut bank_noisy = RoboticsSensorBank::new(vec![noisy_spec], 0.0, &init).expect("noisy");

    let mut ckpt_mid = None;
    for step in 1usize..=40 {
        let t = (step as f64) * dt;
        let sample = [0.1 + t * 5.0, -0.2 - t * 3.0, 0.3 + t * 7.0];
        bank_clean.record_all(t, &sample).expect("rec clean");
        bank_noisy.record_all(t, &sample).expect("rec noisy");
        if step == 20 {
            ckpt_mid = Some(bank_clean.checkpoint());
            // Mid-run noise metadata change must produce zero bit change in raw state or history!
            bank_noisy
                .set_noise_model(
                    0,
                    SensorNoiseModel::Uniform {
                        half_width: 100.0,
                        bias: -5.0,
                    },
                    "swapped",
                )
                .expect("set noise");
        }
    }

    // 1. Raw buffer, delayed readout, and checkpoint words are 100% bitwise identical!
    let mut out_clean = [0.0; 3];
    let mut out_noisy_raw = [0.0; 3];
    bank_clean.read_delayed(0.040, &mut out_clean).expect("rc");
    bank_noisy
        .read_delayed(0.040, &mut out_noisy_raw)
        .expect("rn");
    for k in 0..3 {
        assert_eq!(out_clean[k].to_bits(), out_noisy_raw[k].to_bits());
        assert_eq!(
            bank_clean.raw_values()[k].to_bits(),
            bank_noisy.raw_values()[k].to_bits()
        );
    }
    assert_eq!(
        bank_clean.checkpoint().words(),
        bank_noisy.checkpoint().words()
    );

    // 2. Outer noisy readout perturbs ONLY caller buffer, never internal raw/history state.
    let mut obs_a = [0.0; 3];
    let mut obs_b = [0.0; 3];
    bank_noisy
        .read_delayed_noisy(0.040, 777, 40, &mut obs_a)
        .expect("obs a");
    bank_noisy
        .read_delayed_noisy(0.040, 777, 40, &mut obs_b)
        .expect("obs b");
    for k in 0..3 {
        assert_eq!(obs_a[k].to_bits(), obs_b[k].to_bits());
        assert_ne!(obs_a[k].to_bits(), out_clean[k].to_bits());
    }
    let mut verify_after = [0.0; 3];
    bank_noisy
        .read_delayed(0.040, &mut verify_after)
        .expect("after");
    for k in 0..3 {
        assert_eq!(verify_after[k].to_bits(), out_clean[k].to_bits());
    }

    // 3. Exact checkpoint/restore replay from step 20 -> step 40.
    let end_words = bank_clean.checkpoint().words().to_vec();
    let mid = ckpt_mid.expect("ckpt");
    bank_clean.restore(&mid).expect("restore");
    for step in 21usize..=40 {
        let t = (step as f64) * dt;
        let sample = [0.1 + t * 5.0, -0.2 - t * 3.0, 0.3 + t * 7.0];
        bank_clean.record_all(t, &sample).expect("replay");
    }
    assert_eq!(bank_clean.checkpoint().words(), end_words.as_slice());

    // 4. Atomic refusal on truncated checkpoint leaves bank untouched.
    let mut bad_words = end_words.clone();
    bad_words.pop();
    assert!(bank_clean.decode_words(&bad_words).is_err());
    assert_eq!(bank_clean.checkpoint().words(), end_words.as_slice());
}

#[test]
fn g0_assembly_runtime_history_attachment_and_outer_noise() {
    let dt = 1.0e-3;
    let kind = PortKind::MechanicalForceVelocity;
    let mut builder = SystemBuilder::new();
    let mass = builder
        .add_with_tangent(
            "cart",
            Mass::new(2.0).expect("mass"),
            Motion {
                position_m: 0.0,
                velocity_m_s: 0.0,
            },
        )
        .expect("add mass");
    let source = builder
        .add_with_tangent(
            "drive",
            ControlledSource::effort(kind),
            SourceAccount::default(),
        )
        .expect("add src");
    builder
        .common_flow(
            builder.port(mass, "p").expect("pm"),
            &[builder.port(source, "p").expect("ps")],
        )
        .expect("flow");
    builder
        .boundary(
            builder.port(source, "command").expect("cmd"),
            Box::new(|_t0, _, values| {
                values[0] = 4.0; // constant 2.0 m/s^2 acceleration
            }),
        )
        .expect("boundary");
    let system = builder.seal().expect("seal");

    let spec = RoboticsSensorSpec::new(500, "cart_vel", RoboticsSensorKind::JointVel { link: 0 })
        .with_sampling(
            SensorSamplingSpec::periodic_hz(200.0, 0.005, 8, SensorHistoryInterp::ZeroOrderHold)
                .expect("200 hz"),
        )
        .with_noise(
            SensorNoiseModel::Gaussian {
                std_dev: 0.1,
                bias: 0.0,
            },
            "encoder",
        );
    let raw_spec = RoboticsSensorSpec::new(
        499,
        "cart_vel_raw",
        RoboticsSensorKind::JointVel { link: 0 },
    );
    let probes = vec![
        ProbeBinding {
            descriptor: probe_descriptor_for(&raw_spec, "cart", 0, 0),
            reader: Box::new(move |sys: &System, out: &mut [f64]| {
                out[0] = sys
                    .state::<Motion>(mass)
                    .map_or(f64::NAN, |m| m.velocity_m_s);
            }),
        },
        ProbeBinding {
            descriptor: probe_descriptor_for(&spec, "cart", 1, 1),
            reader: Box::new(move |sys: &System, out: &mut [f64]| {
                out[0] = sys
                    .state::<Motion>(mass)
                    .map_or(f64::NAN, |m| m.velocity_m_s);
            }),
        },
    ];
    let mut rt =
        AssemblyRuntime::from_system("cart_imu", system, Vec::new(), probes, 11).expect("runtime");
    let noise_specs = attach_robotics_sensor_histories(&mut rt, &[1], std::slice::from_ref(&spec))
        .expect("attach");
    assert_eq!(noise_specs.len(), 1);
    assert_eq!(noise_specs[0].offset, 1);

    let mut mid_ckpt = None;
    let mut raw_at_10 = 0.0;
    let mut scratch = [0.0; 2];
    for step in 1usize..=15 {
        rt.step(dt).expect("step");
        if step == 7 {
            mid_ckpt = Some(rt.checkpoint().expect("ckpt"));
        }
        if step == 10 {
            rt.read_probes(&mut scratch).expect("read step 10");
            raw_at_10 = scratch[0];
        }
    }
    let mut raw_end = [0.0; 2];
    rt.read_probes(&mut raw_end).expect("read raw");
    // At t = 15 ms with 5 ms delay and 200 Hz sampling, probe 1 reads exact sample from t = 10 ms (|v| = 0.02 m/s).
    assert_eq!(raw_end[1].to_bits(), raw_at_10.to_bits());
    assert!(
        (raw_end[1].abs() - 0.02).abs() <= 1.0e-12,
        "raw_end={raw_end:?}"
    );
    assert_ne!(raw_end[0].to_bits(), raw_end[1].to_bits());

    // Outer noise leaves probe 0 (unlisted) and runtime's stored raw probes bitwise untouched.
    let mut noisy_end = [0.0; 2];
    read_runtime_probes_noisy(&rt, &noise_specs, 99, 15, &mut noisy_end).expect("noisy");
    assert_eq!(noisy_end[0].to_bits(), raw_end[0].to_bits());
    assert_ne!(noisy_end[1].to_bits(), raw_end[1].to_bits());
    let mut raw_check = [0.0; 2];
    rt.read_probes(&mut raw_check).expect("raw check");
    assert_eq!(raw_check[0].to_bits(), raw_end[0].to_bits());
    assert_eq!(raw_check[1].to_bits(), raw_end[1].to_bits());

    // Runtime checkpoint/restore replays delayed 200 Hz readout bitwise identically.
    rt.restore(&mid_ckpt.expect("mid")).expect("restore");
    for _ in 8usize..=15 {
        rt.step(dt).expect("replay");
    }
    let mut replay_end = [0.0; 2];
    rt.read_probes(&mut replay_end).expect("replay read");
    assert_eq!(replay_end[0].to_bits(), raw_end[0].to_bits());
    assert_eq!(replay_end[1].to_bits(), raw_end[1].to_bits());
}
