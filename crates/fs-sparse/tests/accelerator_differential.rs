//! CPU reference determinism, accelerator non-execution refusal, and device
//! cancellation-drain tests for accelerator pilot
//! (bead `frankensim-extreal-program-f85xj.15.3.3`, tightened in `.29.21`).

use fs_sparse::{
    AcceleratorCompilerIdentity, AcceleratorDeviceIdentity, AcceleratorReductionPolicy,
    AcceleratorRunReceipt, CancellationDrainReport, Coo, run_accelerator_spmv_pilot,
};

#[test]
fn test_pilot_returns_not_executed_refusal_on_cpu_path() {
    let coo = Coo::new(0, 0);
    let csr = coo.assemble();
    let x: Vec<f64> = vec![];
    let refusal = run_accelerator_spmv_pilot(&csr, &x, "test_empty")
        .expect_err("simulated CPU path must return AcceleratorNotExecutedReceipt");
    assert_eq!(refusal.refusal_decision_id, "test_empty");
    assert!(refusal.reason.contains("no accelerator kernel was compiled or executed"));
    let json = refusal.to_json();
    assert!(json.contains("frankensim.sparse.accelerator-not-executed.v1"));
    assert!(!json.contains("Apple M4 Max"));
}

#[test]
fn test_cpu_reference_diagonal_and_laplacian_determinism() {
    let mut coo = Coo::new(100, 100);
    for i in 0..100 {
        coo.push(i, i, (i + 1) as f64 * 1.5);
    }
    let csr = coo.assemble();
    let x: Vec<f64> = (0..100_i32).map(f64::from).collect();
    let mut y = vec![0.0; 100];
    csr.spmv(&x, &mut y);
    let expected: Vec<f64> = (0..100_i32)
        .map(|i| f64::from(i + 1) * 1.5 * f64::from(i))
        .collect();
    for (actual, expected_value) in y.iter().zip(&expected) {
        assert!((actual - expected_value).abs() < 1e-12);
    }

    // 1D tridiagonal Laplacian determinism on permanent CPU reference:
    let n = 200;
    let mut lap = Coo::new(n, n);
    for i in 0..n {
        lap.push(i, i, 2.0);
        if i > 0 {
            lap.push(i, i - 1, -1.0);
        }
        if i + 1 < n {
            lap.push(i, i + 1, -1.0);
        }
    }
    let lap_csr = lap.assemble();
    let lx: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
    let mut y1 = vec![0.0; n];
    let mut y2 = vec![0.0; n];
    lap_csr.spmv(&lx, &mut y1);
    lap_csr.spmv(&lx, &mut y2);
    assert_eq!(y1, y2, "Fixed-order reduction must be bit-identical");

    // Pilot still refuses rather than fabricating a Metal device run:
    assert!(run_accelerator_spmv_pilot(&lap_csr, &lx, "run_laplacian_1").is_err());
}

#[test]
fn test_device_receipt_checks_envelope_and_cancellation_drain() {
    let mut coo = Coo::new(3, 3);
    coo.push(0, 0, 1e20);
    coo.push(0, 1, 1e-20);
    coo.push(1, 1, -1e15);
    coo.push(2, 2, 4.2);
    let csr = coo.assemble();
    let x = vec![1.0, 1e20, 2.0];
    let mut cpu_y = vec![0.0; 3];
    csr.spmv(&x, &mut cpu_y);
    assert_eq!(cpu_y[0].to_bits(), (1e20_f64 + 1.0).to_bits());
    assert_eq!(cpu_y[1].to_bits(), (-1e35_f64).to_bits());
    assert!((cpu_y[2] - 8.4).abs() < 1e-12);

    let dev = AcceleratorDeviceIdentity {
        vendor: "RealDevice".to_string(),
        architecture: "RealArch".to_string(),
        model: "RealModel".to_string(),
        device_id: "dev_0".to_string(),
        memory_bytes: 16 * 1024 * 1024,
    };
    let comp = AcceleratorCompilerIdentity {
        compiler: "real-cc".to_string(),
        target: "real-target".to_string(),
        flags: "-O3".to_string(),
        build_id: "bld_1".to_string(),
    };

    // Good input: matching output + completed clean drain -> both flags true.
    let good = AcceleratorRunReceipt::from_verified_device_run(
        "dev_good",
        "AK-02",
        dev.clone(),
        comp.clone(),
        "real_hash",
        (3, 3, 4),
        AcceleratorReductionPolicy::FixedOrderAscending,
        0.001,
        0.002,
        0.0001,
        &cpu_y,
        &cpu_y,
        1e-12,
        CancellationDrainReport {
            cancel_requested: false,
            batches_completed: 4,
            batches_total: 4,
            batches_in_flight_after_exit: 0,
        },
    );
    assert!(good.envelope.passed);
    assert!(good.cancellation_drain_verified);

    // Broken input 1: cancelled job leaves in-flight work -> cancellation_drain_verified turns false.
    let undrained = AcceleratorRunReceipt::from_verified_device_run(
        "dev_undrained",
        "AK-02",
        dev.clone(),
        comp.clone(),
        "real_hash",
        (3, 3, 4),
        AcceleratorReductionPolicy::FixedOrderAscending,
        0.001,
        0.002,
        0.0001,
        &cpu_y,
        &cpu_y,
        1e-12,
        CancellationDrainReport {
            cancel_requested: true,
            batches_completed: 2,
            batches_total: 4,
            batches_in_flight_after_exit: 1,
        },
    );
    assert!(!undrained.cancellation_drain_verified);

    // Broken input 2: mismatched device output -> envelope.passed turns false.
    let mut bad_y = cpu_y.clone();
    bad_y[2] += 1.0;
    let bad_env = AcceleratorRunReceipt::from_verified_device_run(
        "dev_bad_env",
        "AK-02",
        dev,
        comp,
        "real_hash",
        (3, 3, 4),
        AcceleratorReductionPolicy::FixedOrderAscending,
        0.001,
        0.002,
        0.0001,
        &cpu_y,
        &bad_y,
        1e-12,
        CancellationDrainReport {
            cancel_requested: false,
            batches_completed: 4,
            batches_total: 4,
            batches_in_flight_after_exit: 0,
        },
    );
    assert!(!bad_env.envelope.passed);
}
