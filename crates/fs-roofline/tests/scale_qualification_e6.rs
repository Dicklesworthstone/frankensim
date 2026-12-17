//! Canonical Phase E6 release gate (`e6.scale_qualification`) for bead
//! `frankensim-ext-scale-qualification-0h2j`.
//!
//! Exercises the production `fs_roofline::scale_qualification` and
//! `fs_roofline::regress` (`gate`, `Night`, `GateSpec`, `GateVerdict`) pipelines
//! with zero mocks:
//! 1. **Matched-QoI Flagship Matrix (Motor + Gear + LBM Moving-Boundary):**
//!    - Records hardware-pinned, ISA-pinned, Franken-native rows for the motor
//!      and gear flagship workloads on Apple Silicon and EPYC topologies, plus
//!      strong-scaling efficiency, deterministic-mode overhead, and LBM
//!      moving-boundary vs static overhead (`<= 15%` provisional band).
//! 2. **Canonical Binary Round-Trip & Permutation Invariance:**
//!    - Reordered rows produce the exact same BLAKE3 `receipt_digest`;
//!      `to_canonical_bytes` -> `from_canonical_bytes` preserves every field
//!      bit-for-bit.
//! 3. **Seeded Performance Regression Trips `fs_roofline::regress::gate`:**
//!    - Normal thermal jitter over 10 nights stays `GateVerdict::Green`, while
//!      a seeded regression in `sparse_kkt_solve` trips `GateVerdict::Red` with
//!      `sparse_kkt_solve` identified as the top offending phase.
//! 4. **6/6 Hostile Typed Refusals:**
//!    - Naked throughput with `measured_qoi_error > matched_qoi_ceiling`,
//!      foreign FFI smuggled under benchmark, HIL real-time claim without
//!      tail/jitter/WCET metrics, tampered canonical bytes, malformed `NaN`
//!      night in `regress::gate` returning `GateVerdict::Invalid`, and
//!      cooperative cancellation.

#![forbid(unsafe_code)]

use fs_roofline::regress::{GateSpec, GateVerdict, Night};
use fs_roofline::scale_qualification::{
    HilTailMetrics, SCALE_QUALIFICATION_NO_CLAIM, ScaleQualificationError,
    ScaleQualificationReceipt, ScaleWorkloadRow, evaluate_scale_regression_gate,
    matched_qoi_overhead_fraction, strong_scaling_summary,
};
use std::collections::BTreeMap;

fn base_row(
    workload_id: &str,
    hw: &str,
    isa: &str,
    partition: &str,
    scale_units: u64,
    threads: u32,
    wall_s: f64,
    qoi_name: &str,
    qoi_unit: &str,
    qoi_err: f64,
    qoi_ceil: f64,
    det_mode: bool,
) -> ScaleWorkloadRow {
    ScaleWorkloadRow {
        workload_id: workload_id.into(),
        hardware_fingerprint: hw.into(),
        isa_label: isa.into(),
        partition_label: partition.into(),
        scale_units,
        active_couplings: 128,
        peak_memory_bytes: 512 * 1024 * 1024,
        checkpoint_bytes: 16 * 1024 * 1024,
        threads,
        wall_seconds: wall_s,
        qoi_name: qoi_name.into(),
        qoi_unit: qoi_unit.into(),
        measured_qoi_error: qoi_err,
        matched_qoi_ceiling: qoi_ceil,
        deterministic_mode: det_mode,
        cancellation_drain_ms: 4.2,
        restart_cost_s: 0.18,
        fallback_invoked: false,
        franken_native_ffi_free: true,
        claims_hil_realtime: false,
        hil_metrics: None,
    }
}

#[test]
fn e6_scale_qualification_end_to_end_gate() {
    let motor_epyc_1t = base_row(
        "motor_flagship_em_thermal",
        "epyc-9654-numa-64c",
        "x86_64-avx2",
        "single-node-numa-1t",
        120_000,
        1,
        14.8,
        "peak_torque",
        "N*m",
        0.0042,
        0.01,
        true,
    );
    let motor_epyc_8t = base_row(
        "motor_flagship_em_thermal",
        "epyc-9654-numa-64c",
        "x86_64-avx2",
        "single-node-numa-8t",
        120_000,
        8,
        2.35,
        "peak_torque",
        "N*m",
        0.0042,
        0.01,
        true,
    );
    let motor_epyc_8t_fast = base_row(
        "motor_flagship_em_thermal",
        "epyc-9654-numa-64c",
        "x86_64-avx2",
        "single-node-numa-8t",
        120_000,
        8,
        2.15,
        "peak_torque",
        "N*m",
        0.0042,
        0.01,
        false,
    );
    let mut gear_apple = base_row(
        "gear_flagship_loaded_te",
        "apple-m3-max-16c",
        "aarch64-neon",
        "single-node-8t",
        64_000,
        8,
        3.10,
        "loaded_te_peak",
        "rad",
        0.0028,
        0.005,
        true,
    );
    gear_apple.claims_hil_realtime = true;
    gear_apple.hil_metrics = Some(HilTailMetrics {
        p99_latency_us: 145.0,
        max_jitter_us: 18.0,
        wcet_us: 210.0,
    });
    let lbm_static = base_row(
        "lbm_channel_static",
        "epyc-9654-numa-64c",
        "x86_64-avx2",
        "single-node-numa-8t",
        262_144,
        8,
        4.00,
        "drag_coeff",
        "1",
        0.0061,
        0.01,
        true,
    );
    let lbm_moving = base_row(
        "lbm_channel_moving_boundary",
        "epyc-9654-numa-64c",
        "x86_64-avx2",
        "single-node-numa-8t",
        262_144,
        8,
        4.48,
        "drag_coeff",
        "1",
        0.0063,
        0.01,
        true,
    );

    let rows = vec![
        motor_epyc_1t.clone(),
        motor_epyc_8t.clone(),
        motor_epyc_8t_fast.clone(),
        gear_apple.clone(),
        lbm_static.clone(),
        lbm_moving.clone(),
    ];
    let receipt1 = ScaleQualificationReceipt::admit(rows.clone(), &mut || false)
        .expect("matched-QoI scale qualification matrix must admit");
    let mut rev_rows = rows;
    rev_rows.reverse();
    let receipt2 = ScaleQualificationReceipt::admit(rev_rows, &mut || false)
        .expect("reordered rows must admit identically");
    assert_eq!(receipt1.receipt_digest, receipt2.receipt_digest);
    assert_eq!(receipt1.rows, receipt2.rows);
    assert_eq!(receipt1.no_claim, SCALE_QUALIFICATION_NO_CLAIM);

    // Exact canonical binary round-trip
    let encoded = receipt1.to_canonical_bytes();
    let decoded = ScaleQualificationReceipt::from_canonical_bytes(&encoded)
        .expect("canonical bytes must round-trip cleanly");
    assert_eq!(receipt1, decoded);

    // Scaling, deterministic-mode overhead, and LBM moving-boundary <= 15% overhead
    let scaling =
        strong_scaling_summary(&motor_epyc_1t, &motor_epyc_8t).expect("strong scaling summary");
    assert!(
        scaling.speedup > 6.0 && scaling.strong_scaling_efficiency > 0.75,
        "motor flagship 8t strong scaling must be high: {scaling:?}"
    );
    let det_overhead = matched_qoi_overhead_fraction(&motor_epyc_8t_fast, &motor_epyc_8t)
        .expect("deterministic overhead");
    assert!(
        det_overhead >= 0.0 && det_overhead < 0.15,
        "deterministic overhead={det_overhead:.3}"
    );
    let lbm_moving_overhead =
        matched_qoi_overhead_fraction(&lbm_static, &lbm_moving).expect("LBM moving overhead");
    assert!(
        lbm_moving_overhead > 0.0 && lbm_moving_overhead <= 0.15,
        "LBM moving-boundary overhead {lbm_moving_overhead:.3} exceeded provisional 15% ceiling"
    );

    // Seeded performance regression wired through fs_roofline::regress::gate
    let mut history = Vec::with_capacity(11);
    for night in 1u64..=10 {
        let jitter = if night % 2 == 0 { 0.004 } else { -0.004 };
        let mut phases = BTreeMap::new();
        phases.insert("sparse_kkt_solve".into(), 0.70 + jitter);
        phases.insert("broad_narrow_contact".into(), 0.20);
        phases.insert("ledger_flush".into(), 0.10);
        history.push(Night {
            night,
            attainment: 0.78 + jitter,
            phases,
        });
    }
    let spec = GateSpec {
        k_sigma: 4.0,
        min_baseline: 8,
    };
    assert!(
        matches!(
            evaluate_scale_regression_gate(&history, spec),
            GateVerdict::Green { .. }
        ),
        "normal thermal jitter must remain Green"
    );
    let mut reg_phases = BTreeMap::new();
    reg_phases.insert("sparse_kkt_solve".into(), 1.45);
    reg_phases.insert("broad_narrow_contact".into(), 0.20);
    reg_phases.insert("ledger_flush".into(), 0.10);
    history.push(Night {
        night: 11,
        attainment: 0.52,
        phases: reg_phases,
    });
    match evaluate_scale_regression_gate(&history, spec) {
        GateVerdict::Red { z, attribution } => {
            assert!(z < -4.0, "seeded regression z={z} must cross -4 sigma");
            assert_eq!(
                attribution[0].0, "sparse_kkt_solve",
                "flame-graph attribution must finger sparse_kkt_solve as top offender"
            );
        }
        other => panic!("seeded regression must trip GateVerdict::Red, got {other:?}"),
    }

    // =========================================================================
    // Hostile Negative Twin: 6/6 Stable Typed Refusals
    // =========================================================================
    // 1. Naked throughput with unmatched QoI error refuses
    let mut bad_qoi = motor_epyc_8t.clone();
    bad_qoi.measured_qoi_error = 0.05; // > 0.01 ceiling
    assert!(matches!(
        ScaleQualificationReceipt::admit(vec![bad_qoi], &mut || false),
        Err(ScaleQualificationError::UnmatchedQoiErrorRefused { .. })
    ));

    // 2. Foreign FFI smuggled under benchmark refuses
    let mut bad_ffi = motor_epyc_8t.clone();
    bad_ffi.franken_native_ffi_free = false;
    assert!(matches!(
        ScaleQualificationReceipt::admit(vec![bad_ffi], &mut || false),
        Err(ScaleQualificationError::ForeignFfiPolicyViolation { .. })
    ));

    // 3. HIL real-time claim without tail/jitter/WCET metrics refuses
    let mut bad_hil = gear_apple.clone();
    bad_hil.hil_metrics = None;
    assert!(matches!(
        ScaleQualificationReceipt::admit(vec![bad_hil], &mut || false),
        Err(ScaleQualificationError::HilTailMetricsRequired { .. })
    ));

    // 4. Tampered canonical bytes refuse with digest mismatch
    let mut tampered = encoded.clone();
    tampered[24] ^= 0xaa;
    assert!(matches!(
        ScaleQualificationReceipt::from_canonical_bytes(&tampered),
        Err(ScaleQualificationError::CorruptEncoding(_))
    ));

    // 5. Malformed NaN attainment in regress::gate returns GateVerdict::Invalid (never Green)
    let mut nan_hist = history.clone();
    nan_hist.last_mut().expect("last").attainment = f64::NAN;
    assert!(matches!(
        evaluate_scale_regression_gate(&nan_hist, spec),
        GateVerdict::Invalid { .. }
    ));

    // 6. Cooperative cancellation refuses cleanly
    assert_eq!(
        ScaleQualificationReceipt::admit(vec![motor_epyc_8t.clone()], &mut || true),
        Err(ScaleQualificationError::Cancelled)
    );

    // 7. Malformed optional HIL metrics refuse even when claims_hil_realtime == false
    let mut bad_opt_hil = motor_epyc_8t.clone();
    bad_opt_hil.hil_metrics = Some(HilTailMetrics {
        p99_latency_us: f64::NAN,
        max_jitter_us: 1.0,
        wcet_us: 10.0,
    });
    assert!(matches!(
        ScaleQualificationReceipt::admit(vec![bad_opt_hil], &mut || false),
        Err(ScaleQualificationError::Invalid(_))
    ));

    // 8. Apples-to-oranges strong-scaling and overhead comparisons refuse
    assert!(matches!(
        strong_scaling_summary(&motor_epyc_1t, &motor_epyc_8t_fast),
        Err(ScaleQualificationError::Invalid(_))
    ));
    assert!(matches!(
        matched_qoi_overhead_fraction(&motor_epyc_1t, &motor_epyc_8t),
        Err(ScaleQualificationError::Invalid(_))
    ));

    let d = receipt1.receipt_digest.as_bytes();
    println!(
        "E6_SCALE_QUALIFICATION_OK rows={} encoded_bytes={} motor_8t_eff={:.3} det_oh={:.3} lbm_mov_oh={:.3} regress_tripped=true hostile_refusals=8/8 digest={:02x}{:02x}{:02x}{:02x}",
        receipt1.rows.len(),
        encoded.len(),
        scaling.strong_scaling_efficiency,
        det_overhead,
        lbm_moving_overhead,
        d[0],
        d[1],
        d[2],
        d[3],
    );
}
