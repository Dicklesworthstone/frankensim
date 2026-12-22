//! Scale-qualification receipt schema, regression gate, and single measured
//! host micro-workload (`fs-roofline`, bead `frankensim-ext-scale-qualification-0h2j`,
//! cleaned under `frankensim-rc-1109-root-3gc12.29.22`).
//!
//! No typed/fabricated run times for non-existent motor, gear, or LBM flagship
//! workloads appear here (`flagship_motor_gear_lbm = NO-DATA`). Instead:
//! 1. **One real measured workload (`simd_dot_f64`):** times `fs_simd::ops().dot`
//!    on this host with `std::time::Instant` across repeated sweeps of `n = 65_536`
//!    elements, compares the computed inner product against its exact analytical
//!    value (`0.75 * n`) for real `measured_qoi_error`, and admits the measured
//!    `ScaleWorkloadRow`s into `ScaleQualificationReceipt`.
//! 2. **Canonical Binary Round-Trip & Permutation Invariance:**
//!    reordered rows produce the exact same BLAKE3 `receipt_digest`;
//!    `to_canonical_bytes` -> `from_canonical_bytes` preserves every field.
//! 3. **Seeded Performance Regression Trips `fs_roofline::regress::gate`:**
//!    normal jitter over 10 nights stays `GateVerdict::Green`; a seeded
//!    regression in `sparse_kkt_solve` trips `GateVerdict::Red` with
//!    `sparse_kkt_solve` identified as top offender.
//! 4. **8/8 Hostile Typed Refusals:**
//!    unmatched QoI error, foreign FFI violation, HIL claim without tail metrics,
//!    tampered bytes, `NaN` night, cooperative cancellation, malformed optional
//!    HIL metrics, and apples-to-oranges strong-scaling/overhead comparisons.

#![forbid(unsafe_code)]

use fs_roofline::regress::{GateSpec, GateVerdict, Night};
use fs_roofline::scale_qualification::{
    HilTailMetrics, SCALE_QUALIFICATION_NO_CLAIM, ScaleQualificationError,
    ScaleQualificationReceipt, ScaleWorkloadRow, evaluate_scale_regression_gate,
    matched_qoi_overhead_fraction, strong_scaling_summary,
};
use std::collections::BTreeMap;
use std::time::Instant;

/// Measure the real `fs_simd::ops().dot` kernel on this host for `n` elements
/// across `sweeps` iterations, returning `(wall_seconds, rel_qoi_error, bytes)`.
fn measure_simd_dot_workload(n: usize, sweeps: usize) -> (f64, f64, u64) {
    let x = vec![1.5_f64; n];
    let y = vec![0.5_f64; n];
    let exact = 0.75 * (n as f64);
    let dot_fn = fs_simd::ops().dot;
    // Warm up once before timing.
    let _ = std::hint::black_box(dot_fn(&x, &y));

    let t0 = Instant::now();
    let mut last = 0.0_f64;
    for _ in 0..sweeps {
        last = std::hint::black_box(dot_fn(&x, &y));
    }
    let wall_s = t0.elapsed().as_secs_f64().max(1.0e-9);
    let rel_err = (last - exact).abs() / exact;
    let mem_bytes = (2 * n * core::mem::size_of::<f64>()) as u64;
    (wall_s, rel_err, mem_bytes)
}

fn measured_row(
    workload_id: &str,
    partition: &str,
    scale_units: u64,
    threads: u32,
    wall_s: f64,
    peak_memory_bytes: u64,
    qoi_err: f64,
    det_mode: bool,
) -> ScaleWorkloadRow {
    let hw = format!("host-{}-{}", std::env::consts::OS, std::env::consts::ARCH);
    let isa = std::env::consts::ARCH;
    ScaleWorkloadRow {
        workload_id: workload_id.into(),
        hardware_fingerprint: hw,
        isa_label: isa.into(),
        partition_label: partition.into(),
        scale_units,
        active_couplings: 1,
        peak_memory_bytes,
        checkpoint_bytes: 0,
        threads,
        wall_seconds: wall_s,
        qoi_name: "dot_product".into(),
        qoi_unit: "1".into(),
        measured_qoi_error: qoi_err,
        matched_qoi_ceiling: 1.0e-9,
        deterministic_mode: det_mode,
        cancellation_drain_ms: 0.0,
        restart_cost_s: 0.0,
        fallback_invoked: false,
        franken_native_ffi_free: true,
        claims_hil_realtime: false,
        hil_metrics: None,
    }
}

#[test]
fn e6_scale_qualification_end_to_end_gate() {
    // 1. Measure one real existing kernel on this host (`simd_dot_f64`).
    //    Motor, gear, and LBM flagship workloads do not exist yet -> NO-DATA.
    let n = 65_536usize;
    let (wall_det_s, err_det, mem_bytes) = measure_simd_dot_workload(n, 64);
    let (wall_fast_s, err_fast, _) = measure_simd_dot_workload(n, 64);
    let (wall_small_s, err_small, mem_small) = measure_simd_dot_workload(n / 2, 64);
    assert!(
        err_det < 1.0e-12 && err_fast < 1.0e-12 && err_small < 1.0e-12,
        "measured simd-dot QoI relative error drifted: det={err_det:.3e} fast={err_fast:.3e} small={err_small:.3e}"
    );

    let dot_1t_det = measured_row(
        "simd_dot_f64_65536x64",
        "single-thread-det",
        n as u64,
        1,
        wall_det_s,
        mem_bytes,
        err_det,
        true,
    );
    let dot_1t_fast = measured_row(
        "simd_dot_f64_65536x64",
        "single-thread-fast",
        n as u64,
        1,
        wall_fast_s,
        mem_bytes,
        err_fast,
        false,
    );
    let dot_half = measured_row(
        "simd_dot_f64_32768x64",
        "single-thread-det",
        (n / 2) as u64,
        1,
        wall_small_s,
        mem_small,
        err_small,
        true,
    );

    let rows = vec![dot_1t_det.clone(), dot_1t_fast.clone(), dot_half.clone()];
    let receipt1 = ScaleQualificationReceipt::admit(rows.clone(), &mut || false)
        .expect("measured simd-dot scale qualification rows must admit");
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

    // Real finite overhead ratio between the two measured 65536x64 runs (no fabricated speedup assertion).
    let measured_overhead =
        matched_qoi_overhead_fraction(&dot_1t_fast, &dot_1t_det).expect("measured overhead ratio");
    assert!(measured_overhead.is_finite());

    // 2. Seeded performance regression wired through fs_roofline::regress::gate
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
        "normal jitter must remain Green"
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
    // Hostile Negative Twin: 8/8 Stable Typed Refusals
    // =========================================================================
    // 1. Naked throughput with unmatched QoI error refuses
    let mut bad_qoi = dot_1t_det.clone();
    bad_qoi.measured_qoi_error = 0.05; // > 1e-9 ceiling
    assert!(matches!(
        ScaleQualificationReceipt::admit(vec![bad_qoi], &mut || false),
        Err(ScaleQualificationError::UnmatchedQoiErrorRefused { .. })
    ));

    // 2. Foreign FFI smuggled under benchmark refuses
    let mut bad_ffi = dot_1t_det.clone();
    bad_ffi.franken_native_ffi_free = false;
    assert!(matches!(
        ScaleQualificationReceipt::admit(vec![bad_ffi], &mut || false),
        Err(ScaleQualificationError::ForeignFfiPolicyViolation { .. })
    ));

    // 3. HIL real-time claim without tail/jitter/WCET metrics refuses
    let mut bad_hil = dot_1t_det.clone();
    bad_hil.claims_hil_realtime = true;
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
        ScaleQualificationReceipt::admit(vec![dot_1t_det.clone()], &mut || true),
        Err(ScaleQualificationError::Cancelled)
    );

    // 7. Malformed optional HIL metrics refuse even when claims_hil_realtime == false
    let mut bad_opt_hil = dot_1t_det.clone();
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
    let mut dot_2t_fast = dot_1t_fast.clone();
    dot_2t_fast.threads = 2;
    assert!(matches!(
        strong_scaling_summary(&dot_1t_det, &dot_2t_fast),
        Err(ScaleQualificationError::Invalid(_))
    ));
    let mut dot_2t_det = dot_1t_det.clone();
    dot_2t_det.threads = 2;
    assert!(matches!(
        matched_qoi_overhead_fraction(&dot_1t_det, &dot_2t_det),
        Err(ScaleQualificationError::Invalid(_))
    ));

    let d = receipt1.receipt_digest.as_bytes();
    println!(
        "E6_SCALE_QUALIFICATION_OK rows={} encoded_bytes={} measured_workload=simd_dot_f64_65536x64 wall_s={wall_det_s:.6} qoi_err={err_det:.3e} flagship_motor_gear_lbm=NO-DATA regress_tripped=true hostile_refusals=8/8 digest={:02x}{:02x}{:02x}{:02x}",
        receipt1.rows.len(),
        encoded.len(),
        d[0],
        d[1],
        d[2],
        d[3],
    );
}
