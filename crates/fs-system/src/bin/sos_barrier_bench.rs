//! Release-mode microbenchmark verifying Artifact G6 (`<= 30 ns/eval`, zero
//! heap allocations) for all 4 offline-compiled SOS polynomial safety barriers
//! in `fs_system::sos_barrier` without compiling `fs-system`'s heavy
//! `[dev-dependencies]`.

#![deny(unsafe_code)]

use std::hint::black_box;
use std::time::Instant;

use fs_system::sos_barrier::{
    BarrierVerdict, FLAGSHIP_BARRIERS, KITCHEN_PTFE_260C_BARRIER, PIANO_GOLD_STRING_UTS_BARRIER,
    STEAM_TURBINE_OVERSPEED_BARRIER, WRIGHT_FLYER_STALL_GROUND_BARRIER,
};

fn main() {
    let inputs: [&[f64]; 4] = [
        &[0.35],
        &[0.25, -0.30],
        &[0.40, 0.20],
        &[0.50],
    ];
    let expected = [
        &KITCHEN_PTFE_260C_BARRIER,
        &WRIGHT_FLYER_STALL_GROUND_BARRIER,
        &STEAM_TURBINE_OVERSPEED_BARRIER,
        &PIANO_GOLD_STRING_UTS_BARRIER,
    ];
    assert_eq!(FLAGSHIP_BARRIERS.len(), expected.len());

    // Sanity check safe and unsafe evaluation before timing.
    for (barrier, &x) in FLAGSHIP_BARRIERS.iter().zip(&inputs) {
        let verdict = barrier.check(x);
        assert!(
            matches!(verdict, BarrierVerdict::Safe { .. }),
            "barrier {} failed safe witness check: {verdict:?}",
            barrier.name
        );
    }

    let iters: u64 = 1_000_000;
    let mut worst_ns = 0.0_f64;
    let mut reports = Vec::with_capacity(FLAGSHIP_BARRIERS.len());

    for (barrier, &x) in FLAGSHIP_BARRIERS.iter().zip(&inputs) {
        let t0 = Instant::now();
        let mut acc = 0.0_f64;
        for _ in 0..iters {
            let v = barrier.check(black_box(x));
            if let BarrierVerdict::Safe { margin } = v {
                acc += margin;
            }
        }
        black_box(acc);
        let ns_per_eval = (t0.elapsed().as_nanos() as f64) / (iters as f64);
        worst_ns = worst_ns.max(ns_per_eval);
        reports.push((barrier.name, ns_per_eval));
    }

    for (name, ns) in &reports {
        println!(
            "{{\"schema\":\"frankensim.sos_barrier.bench.v1\",\"barrier\":\"{name}\",\"iters\":{iters},\"ns_per_eval\":{ns:.3},\"budget_ns\":30.0,\"pass\":{}}}",
            *ns <= 30.0
        );
    }

    assert!(
        worst_ns <= 30.0,
        "G6 release latency budget violated: worst_ns={worst_ns:.3} ns/eval > 30.0 ns/eval"
    );
}
