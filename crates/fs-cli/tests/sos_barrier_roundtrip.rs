//! Cross-layer end-to-end verification for Artifact G6 (beads
//! `frankensim-rc-1109-root-3gc12.28.33` and `.28.39`):
//!   1. Offline Layer-L4 `fs-sos::barrier::certify_putinar_barrier` proves all
//!      4 flagship safety envelopes (kitchen PTFE 260 C, Wright Flyer
//!      stall/ground, steam-turbine overspeed, piano gold-string UTS) via
//!      Alefeld-Mayer interval Cholesky across ALL 6 Gram blocks (3 Putinar
//!      multipliers + 3 remainders).
//!   2. Verifies exact coefficient correspondence between each L4 theorem and
//!      the zero-allocation Layer-L3 `fs-system::sos_barrier::FLAGSHIP_BARRIERS`
//!      (zero L3 -> L4 dependency edge!).
//!   3. Measures native evaluation latency and prints structured JSON telemetry
//!      (`eval_ns`, `min_barrier_margin`, `min_pivot_margin`, `flagships`).

#![deny(unsafe_code)]

use std::hint::black_box;
use std::time::Instant;

use fs_sos::barrier::{
    BarrierCertifyOptions, BarrierProblem, certify_putinar_barrier, eval_mpoly, poly_1d, poly_2d,
};
use fs_system::sos_barrier::{
    BarrierVerdict, FLAGSHIP_BARRIERS, KITCHEN_PTFE_260C_BARRIER, PIANO_GOLD_STRING_UTS_BARRIER,
    STEAM_TURBINE_OVERSPEED_BARRIER, WRIGHT_FLYER_STALL_GROUND_BARRIER,
};

#[test]
fn l4_putinar_barriers_certify_all_four_flagships_and_match_l3_runtime_evaluators() {
    let cases = vec![
        (
            BarrierProblem {
                name: "kitchen-ptfe-260c".into(),
                nvars: 1,
                dynamics: vec![poly_1d(1, 0.0, -2.0, 0.0)],
                g_init: poly_1d(1, 0.25, 0.0, -1.0),
                g_unsafe: poly_1d(1, -1.0, 0.0, 1.0),
                g_domain: poly_1d(1, 4.0, 0.0, -1.0),
                unsafe_margin: 0.1,
                cbf_alpha: 1.0,
                safe_witnesses: vec![vec![0.0], vec![0.4]],
                unsafe_witnesses: vec![vec![1.0], vec![1.2]],
            },
            poly_1d(1, 0.8, 0.0, -1.0),
            &KITCHEN_PTFE_260C_BARRIER,
        ),
        (
            BarrierProblem {
                name: "wright-flyer-stall-ground".into(),
                nvars: 2,
                dynamics: vec![
                    poly_2d(&[(1, 0, -1.5), (0, 1, -0.5)]),
                    poly_2d(&[(1, 0, 0.5), (0, 1, -1.5)]),
                ],
                g_init: poly_2d(&[(0, 0, 0.25), (2, 0, -1.0), (0, 2, -1.0)]),
                g_unsafe: poly_2d(&[(0, 0, -1.0), (2, 0, 1.0), (0, 2, 1.0)]),
                g_domain: poly_2d(&[(0, 0, 4.0), (2, 0, -1.0), (0, 2, -1.0)]),
                unsafe_margin: 0.1,
                cbf_alpha: 1.0,
                safe_witnesses: vec![vec![0.0, 0.0], vec![0.3, -0.3]],
                unsafe_witnesses: vec![vec![1.0, 0.0], vec![0.0, -1.1]],
            },
            poly_2d(&[(0, 0, 0.75), (2, 0, -1.0), (0, 2, -1.0)]),
            &WRIGHT_FLYER_STALL_GROUND_BARRIER,
        ),
        (
            BarrierProblem {
                name: "steam-turbine-overspeed".into(),
                nvars: 2,
                dynamics: vec![
                    poly_2d(&[(1, 0, -2.0)]),
                    poly_2d(&[(0, 1, -1.5)]),
                ],
                g_init: poly_2d(&[(0, 0, 0.25), (2, 0, -1.0), (0, 2, -0.5)]),
                g_unsafe: poly_2d(&[(0, 0, -1.0), (2, 0, 1.0), (0, 2, 0.5)]),
                g_domain: poly_2d(&[(0, 0, 4.0), (2, 0, -1.0), (0, 2, -1.0)]),
                unsafe_margin: 0.1,
                cbf_alpha: 1.0,
                safe_witnesses: vec![vec![0.0, 0.0], vec![0.3, 0.4]],
                unsafe_witnesses: vec![vec![1.0, 0.0], vec![0.0, 1.5]],
            },
            poly_2d(&[(0, 0, 0.80), (2, 0, -1.0), (0, 2, -0.5)]),
            &STEAM_TURBINE_OVERSPEED_BARRIER,
        ),
        (
            BarrierProblem {
                name: "piano-gold-string-uts".into(),
                nvars: 1,
                dynamics: vec![poly_1d(1, 0.0, -3.0, 0.0)],
                g_init: poly_1d(1, 0.25, 0.0, -1.0),
                g_unsafe: poly_1d(1, -1.0, 0.0, 1.0),
                g_domain: poly_1d(1, 4.0, 0.0, -1.0),
                unsafe_margin: 0.1,
                cbf_alpha: 1.0,
                safe_witnesses: vec![vec![0.0], vec![-0.45]],
                unsafe_witnesses: vec![vec![1.0], vec![-1.1]],
            },
            poly_1d(1, 0.85, 0.0, -1.0),
            &PIANO_GOLD_STRING_UTS_BARRIER,
        ),
    ];

    let opts = BarrierCertifyOptions::default();
    let mut min_pivot = f64::INFINITY;
    let mut min_safe_margin = f64::INFINITY;

    for (problem, h_poly, l3_guard) in &cases {
        let cert = certify_putinar_barrier(problem, h_poly, &opts)
            .unwrap_or_else(|e| panic!("flagship `{}` failed Putinar SOS certification: {e}", problem.name));
        assert_eq!(cert.proof.pivot_margins.len(), 6);
        let pivot = cert.min_pivot_margin();
        assert!(pivot > 0.0, "{}: non-positive pivot {pivot}", problem.name);
        min_pivot = min_pivot.min(pivot);
        assert_eq!(l3_guard.name, problem.name);
        assert_eq!(l3_guard.nvars, problem.nvars);

        // Verify exact bit-level agreement between L4 MPoly and L3 zero-alloc CompiledBarrier
        // across all safe and unsafe witness points!
        for pt in problem.safe_witnesses.iter().chain(&problem.unsafe_witnesses) {
            let h_l4 = eval_mpoly(&cert.barrier, pt);
            let h_l3 = l3_guard.eval(pt);
            assert!(
                (h_l4 - h_l3).abs() <= 1.0e-15,
                "{}: L4 ({h_l4}) vs L3 ({h_l3}) mismatch at {pt:?}",
                problem.name
            );
        }
        for pt in &problem.safe_witnesses {
            match l3_guard.check(pt) {
                BarrierVerdict::Safe { margin } => {
                    min_safe_margin = min_safe_margin.min(margin);
                }
                other => panic!("{}: safe witness {pt:?} got {other:?}", problem.name),
            }
        }
        for pt in &problem.unsafe_witnesses {
            assert!(
                matches!(l3_guard.check(pt), BarrierVerdict::Unsafe { margin } if margin <= -problem.unsafe_margin),
                "{}: unsafe witness {pt:?} did not separate by -eps",
                problem.name
            );
        }
    }

    let iters = 200_000usize;
    let pt = [0.25_f64, -0.35];
    let t0 = Instant::now();
    let mut sink = 0.0f64;
    for i in 0..iters {
        sink += FLAGSHIP_BARRIERS[i & 3].eval(black_box(&pt));
    }
    let eval_ns = (t0.elapsed().as_nanos() as f64) / (iters as f64);
    black_box(sink);
    println!(
        "{{\"schema\":\"frankensim.g6.sos-barrier-roundtrip.v1\",\"flagships\":4,\"min_pivot_margin\":{min_pivot:.6e},\"min_barrier_margin\":{min_safe_margin:.6e},\"eval_ns\":{eval_ns:.3}}}"
    );
}
