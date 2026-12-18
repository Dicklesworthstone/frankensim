//! fs-detaudit real-subject acceptance (bead 6nb.6): the audit runs
//! against a REAL fs-exec non-associative pooled reduction, a REAL
//! fs-rand logical stream, and the REAL PV/OED demo study, across the
//! full host worker matrix.

use core::ops::ControlFlow;
use fs_detaudit::{AuditConfig, StageHash, StagedTrace, Subject, WorkerMatrix, audit, fnv1a64};
use fs_exec::{
    Budget, CancelGate, Cancelled, Cx, ExecMode, PoolConfig, Reduce, StreamKey, TileKernel,
    TilePlan, TilePool,
};
use fs_math::eft::{
    CompensatedPair, compensated_tree_dot_pair, compensated_tree_sum_pair, dot2_pair, sum2_pair,
};
use fs_oed_e2e::{demo_candidates, run_campaign};
use fs_substrate::affinity::CcdTopology;

fn stage(label: &str, hash: u64) -> StageHash {
    StageHash {
        label: label.to_owned(),
        hash,
    }
}

/// Non-associative float reduction over the deterministic tile pool —
/// the fs-exec acceptance subject.
struct FloatKernel {
    tiles: u64,
}

impl TileKernel for FloatKernel {
    type Out = f64;

    fn tiles(&self) -> TilePlan {
        TilePlan::new("detaudit/float", self.tiles)
    }

    fn run(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, f64> {
        if cx.checkpoint().is_err() {
            return ControlFlow::Break(Cancelled);
        }
        let xs = cx
            .arena()
            .alloc_slice_with(fs_alloc::Site::named("detaudit/float"), 33, |i| {
                1.0 / ((tile * 33 + i as u64 + 1) as f64)
            })
            .expect("arena");
        ControlFlow::Continue(xs.iter().sum())
    }
}

fn exec_reduction_subject() -> Subject {
    Subject {
        name: "fs-exec/pooled-float-reduction",
        run: Box::new(|workers| {
            let pool = TilePool::new(PoolConfig::new(
                workers,
                CcdTopology::APPLE_M_CLASS,
                0xD37A_0D17,
            ));
            let out = pool
                .run(&FloatKernel { tiles: 257 })
                .expect("deterministic pool run");
            StagedTrace {
                stages: vec![
                    stage("plan", fnv1a64(b"detaudit/float:257")),
                    stage("reduction", fnv1a64(&out.to_bits().to_le_bytes())),
                ],
            }
        }),
    }
}

fn rand_stream_subject() -> Subject {
    Subject {
        name: "fs-rand/logical-stream",
        run: Box::new(|_workers| {
            // The logical stream is keyed by (seed, kernel, tile), never
            // worker-owned: any worker count reproduces the exact draws.
            let mut bytes = Vec::with_capacity(256 * 8);
            let mut stream = fs_rand::StreamKey {
                seed: 0x5EED_CA5E,
                kernel: 7,
                tile: 3,
            }
            .stream();
            for _ in 0..256 {
                bytes.extend_from_slice(&stream.next_u64().to_le_bytes());
            }
            StagedTrace {
                stages: vec![
                    stage("key", fnv1a64(b"philox:0x5EEDCA5E:7:3")),
                    stage("draws", fnv1a64(&bytes)),
                ],
            }
        }),
    }
}

#[test]
fn fs_exec_reduction_audits_bit_identical_across_the_host_matrix() {
    let report = audit(&exec_reduction_subject(), &AuditConfig::host_default(3));
    for line in report.json_lines() {
        println!("{line}");
    }
    assert!(
        report.identical(),
        "fs-exec deterministic pool reduction must be bit-identical across \
         the worker matrix: {:?}",
        report.divergences
    );
}

#[test]
fn fs_rand_stream_audits_bit_identical_across_the_host_matrix() {
    let report = audit(&rand_stream_subject(), &AuditConfig::host_default(2));
    for line in report.json_lines() {
        println!("{line}");
    }
    assert!(report.identical(), "logical streams are worker-independent");
}

/// The PV/OED demo study as an audit subject. The campaign is logically
/// scheduled under Cx (streams keyed by identity, never by worker), so
/// the worker knob is a no-op by construction — the audit verifies
/// run-to-run replay determinism of the full study artifact.
fn pv_study_subject() -> Subject {
    Subject {
        name: "fs-oed-e2e/pv-demo-study",
        run: Box::new(|_workers| {
            let stream = StreamKey {
                seed: 0x6f65_642d_6532_6501,
                kernel_id: 1,
                tile: 0,
                iteration: 0,
            };
            let gate = CancelGate::new();
            let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
            let report = pool.scope(|arena| {
                let clock = fs_exec::VirtualClock::new();
                let cx = Cx::new(
                    &gate,
                    arena,
                    stream,
                    Budget::INFINITE,
                    ExecMode::Deterministic,
                )
                .with_time_source(&clock);
                let candidates = demo_candidates().expect("demo candidates admit");
                let threshold =
                    fs_oed_e2e::ObjectiveValue::dimensionless(0.02).expect("threshold admits");
                run_campaign(&candidates, threshold, 6, &cx).expect("demo campaign runs")
            });
            // Exact-bits projection of the study artifact.
            let mut bytes = Vec::new();
            for p in report.placements() {
                bytes.extend_from_slice(p.as_bytes());
                bytes.push(0);
            }
            bytes.extend_from_slice(report.chosen_design().as_bytes());
            bytes.push(0);
            for (name, weight) in report.allocation() {
                bytes.extend_from_slice(name.as_bytes());
                bytes.extend_from_slice(&weight.to_bits().to_le_bytes());
            }
            let evpi_bytes: Vec<u8> = report
                .evpi_trace()
                .flat_map(|v| v.value().to_bits().to_le_bytes())
                .collect();
            StagedTrace {
                stages: vec![
                    stage("placements", fnv1a64(&bytes)),
                    stage("evpi-trace", fnv1a64(&evpi_bytes)),
                ],
            }
        }),
    }
}

/// Per-ISA ledger emitter for the cross-ISA report: run on EACH host
/// (`cargo test -p fs-detaudit --test real_subjects emit_isa_ledger --
/// --ignored --nocapture`), collect the `detaudit_ledger` JSON lines into
/// one file per ISA, then classify with the `cross-isa-report` bin.
#[test]
#[ignore = "ISA-ledger emitter: run per host to feed the cross-ISA report (bead 6nb.6)"]
fn emit_isa_ledger() {
    let emit = |artifact: &str, hash: u64, value_bits: Option<u64>| {
        let value = value_bits.map_or_else(|| "null".to_owned(), |v| format!("\"{v:016x}\""));
        println!(
            "{{\"detaudit_ledger\":\"{artifact}\",\"hash\":\"{hash:016x}\",\"value_bits\":{value}}}"
        );
    };
    let exec_trace = (exec_reduction_subject().run)(4);
    emit(
        "exec/pooled-float-reduction-257",
        exec_trace.stages[1].hash,
        None,
    );
    let rand_trace = (rand_stream_subject().run)(1);
    emit("rand/philox-256-draws", rand_trace.stages[1].hash, None);
    let pv_trace = (pv_study_subject().run)(1);
    emit("oed/pv-demo-placements", pv_trace.stages[0].hash, None);
    emit("oed/pv-demo-evpi-trace", pv_trace.stages[1].hash, None);
    let eft_trace = (eft_tree_reduction_subject().run)(4);
    emit("eft/compensated-tree-sum", eft_trace.stages[1].hash, None);
    emit("eft/compensated-tree-dot", eft_trace.stages[2].hash, None);
    // Platform-libm probes: the genuine cross-ISA divergence candidates,
    // declared under the libm-ULP envelope in the report policy.
    let atan2 = 0.7f64.atan2(-1.3);
    emit(
        "libm/platform-atan2",
        fnv1a64(&atan2.to_bits().to_le_bytes()),
        Some(atan2.to_bits()),
    );
    let tan = 1.234f64.tan();
    emit(
        "libm/platform-tan",
        fnv1a64(&tan.to_bits().to_le_bytes()),
        Some(tan.to_bits()),
    );
}

#[derive(Debug, Clone, Copy)]
struct EftReducePair(CompensatedPair);

impl Reduce for EftReducePair {
    fn identity() -> Self {
        Self(CompensatedPair::ZERO)
    }

    fn merge(self, other: Self) -> Self {
        Self(self.0.merge(other.0))
    }
}

const EFT_LEAF_SIZE: usize = 64;
const EFT_LEN: usize = 257 * EFT_LEAF_SIZE - 19;

fn eft_cancellation_vectors() -> (Vec<f64>, Vec<f64>) {
    // Catastrophically ill-conditioned vectors where tile 0 injects +1e16 and
    // the last tile injects -1e16 so naive summation loses all intermediate
    // signal while Ogita-Rump-Oishi Sum2/Dot2 tree reduction recovers exact
    // residual bits identically across every worker count and ISA.
    let mut a = Vec::with_capacity(EFT_LEN);
    let mut b = Vec::with_capacity(EFT_LEN);
    for i in 0..EFT_LEN {
        if i == 0 {
            a.push(1.0e8);
            b.push(1.0e8);
        } else if i + 1 == EFT_LEN {
            a.push(-1.0e8);
            b.push(1.0e8);
        } else {
            let phase = ((i as u64).wrapping_mul(2_654_435_761) & 0xFF) as f64 - 127.5;
            a.push(1.0 / ((i + 1) as f64) + phase * 1.0e-6);
            b.push(0.5 + ((i % 7) as f64) * 0.125);
        }
    }
    (a, b)
}

struct EftSumKernel<'a> {
    values: &'a [f64],
}

impl TileKernel for EftSumKernel<'_> {
    type Out = EftReducePair;

    fn tiles(&self) -> TilePlan {
        TilePlan::new(
            "detaudit/eft-sum2",
            self.values.len().div_ceil(EFT_LEAF_SIZE) as u64,
        )
    }

    fn run(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, EftReducePair> {
        if cx.checkpoint().is_err() {
            return ControlFlow::Break(Cancelled);
        }
        let start = (tile as usize) * EFT_LEAF_SIZE;
        let end = (start + EFT_LEAF_SIZE).min(self.values.len());
        ControlFlow::Continue(EftReducePair(sum2_pair(&self.values[start..end])))
    }
}

struct EftDotKernel<'a> {
    a: &'a [f64],
    b: &'a [f64],
}

impl TileKernel for EftDotKernel<'_> {
    type Out = EftReducePair;

    fn tiles(&self) -> TilePlan {
        TilePlan::new(
            "detaudit/eft-dot2",
            self.a.len().div_ceil(EFT_LEAF_SIZE) as u64,
        )
    }

    fn run(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, EftReducePair> {
        if cx.checkpoint().is_err() {
            return ControlFlow::Break(Cancelled);
        }
        let start = (tile as usize) * EFT_LEAF_SIZE;
        let end = (start + EFT_LEAF_SIZE).min(self.a.len());
        ControlFlow::Continue(EftReducePair(dot2_pair(
            &self.a[start..end],
            &self.b[start..end],
        )))
    }
}

fn eft_tree_reduction_subject() -> Subject {
    Subject {
        name: "fs-math/eft-compensated-tree-reduction",
        run: Box::new(|workers| {
            let (a, b) = eft_cancellation_vectors();
            let pool = TilePool::new(PoolConfig::new(
                workers,
                CcdTopology::APPLE_M_CLASS,
                0xEF70_0001,
            ));
            let sum_pair = pool
                .run(&EftSumKernel { values: &a })
                .expect("deterministic EFT sum pool run")
                .0;
            let dot_pair = pool
                .run(&EftDotKernel { a: &a, b: &b })
                .expect("deterministic EFT dot pool run")
                .0;

            let mut sum_bytes = [0_u8; 24];
            sum_bytes[..8].copy_from_slice(&sum_pair.sum.to_bits().to_le_bytes());
            sum_bytes[8..16].copy_from_slice(&sum_pair.err.to_bits().to_le_bytes());
            sum_bytes[16..24].copy_from_slice(&sum_pair.finalize().to_bits().to_le_bytes());

            let mut dot_bytes = [0_u8; 24];
            dot_bytes[..8].copy_from_slice(&dot_pair.sum.to_bits().to_le_bytes());
            dot_bytes[8..16].copy_from_slice(&dot_pair.err.to_bits().to_le_bytes());
            dot_bytes[16..24].copy_from_slice(&dot_pair.finalize().to_bits().to_le_bytes());

            StagedTrace {
                stages: vec![
                    stage("plan", fnv1a64(b"detaudit/eft:leaf64:257")),
                    stage("eft-tree-sum", fnv1a64(&sum_bytes)),
                    stage("eft-tree-dot", fnv1a64(&dot_bytes)),
                ],
            }
        }),
    }
}

#[test]
fn eft_compensated_tree_reduction_audits_bit_identical_across_the_host_matrix() {
    let report = audit(&eft_tree_reduction_subject(), &AuditConfig::host_default(3));
    for line in report.json_lines() {
        println!("{line}");
    }
    assert!(
        report.identical(),
        "Ogita-Rump-Oishi compensated tree reduction must be bit-identical \
         across the worker matrix: {:?}",
        report.divergences
    );

    // Parallel TilePool Reduce tree must match single-threaded
    // fs_math::eft::compensated_tree_{sum,dot}_pair bit-for-bit.
    let (a, b) = eft_cancellation_vectors();
    let seq_sum = compensated_tree_sum_pair(&a, EFT_LEAF_SIZE);
    let seq_dot = compensated_tree_dot_pair(&a, &b, EFT_LEAF_SIZE);
    let pool = TilePool::new(PoolConfig::new(4, CcdTopology::APPLE_M_CLASS, 0xEF70_0001));
    let par_sum = pool.run(&EftSumKernel { values: &a }).expect("sum").0;
    let par_dot = pool.run(&EftDotKernel { a: &a, b: &b }).expect("dot").0;
    assert_eq!(par_sum.sum.to_bits(), seq_sum.sum.to_bits());
    assert_eq!(par_sum.err.to_bits(), seq_sum.err.to_bits());
    assert_eq!(par_sum.finalize().to_bits(), seq_sum.finalize().to_bits());
    assert_eq!(par_dot.sum.to_bits(), seq_dot.sum.to_bits());
    assert_eq!(par_dot.err.to_bits(), seq_dot.err.to_bits());
    assert_eq!(par_dot.finalize().to_bits(), seq_dot.finalize().to_bits());
    // The +1e16 and -1e16 outer products cancel exactly; naive f64 dot loses
    // the harmonic/phase interior sum, whereas dot2 recovers it accurately.
    let interior_dot =
        compensated_tree_dot_pair(&a[1..EFT_LEN - 1], &b[1..EFT_LEN - 1], EFT_LEAF_SIZE).finalize();
    assert!(
        (par_dot.finalize() - interior_dot).abs() <= 1.0e-12 * interior_dot.abs().max(1.0),
        "compensated tree dot must cancel 1e16 terms cleanly: got {}, expected {}",
        par_dot.finalize(),
        interior_dot
    );
}

#[test]
fn pv_demo_study_audits_replay_deterministic() {
    let report = audit(
        &pv_study_subject(),
        &AuditConfig {
            matrix: WorkerMatrix::explicit(vec![1, 4]),
            repeats: 3,
        },
    );
    for line in report.json_lines() {
        println!("{line}");
    }
    assert!(
        report.identical(),
        "the PV demo study must replay bit-identically: {:?}",
        report.divergences
    );
}

fn ulp_distance_f64(a: f64, b: f64) -> u64 {
    assert!(
        a.is_finite() && b.is_finite(),
        "ulp_distance_f64 expects finite values, got a={a}, b={b}"
    );
    let key = |x: f64| -> i128 {
        let bits = x.to_bits();
        if x.is_sign_negative() {
            -i128::from(bits & 0x7fff_ffff_ffff_ffff)
        } else {
            i128::from(bits)
        }
    };
    key(a).abs_diff(key(b)) as u64
}

#[test]
fn eft_compensated_tree_reduction_matches_quad_double_within_one_ulp_across_1_2_4_8_workers() {
    // Explicit P in {1, 2, 4, 8} matrix required by RC.28.9 item 5.
    let report = audit(
        &eft_tree_reduction_subject(),
        &AuditConfig {
            matrix: WorkerMatrix::explicit(vec![1, 2, 4, 8]),
            repeats: 3,
        },
    );
    assert!(
        report.identical(),
        "EFT compensated tree reduction diverged across P in {{1,2,4,8}}: {:?}",
        report.divergences
    );

    // High-precision ~212-bit quad-double oracle (`fs_math::qd::Qd`) on the
    // exact same catastrophically cancelling vectors (+1e16 / -1e16 + interior).
    let (a, b) = eft_cancellation_vectors();
    let mut qd_sum = fs_math::qd::Qd::ZERO;
    let mut qd_dot = fs_math::qd::Qd::ZERO;
    for (&x, &y) in a.iter().zip(&b) {
        let qx = fs_math::qd::Qd::from_f64(x);
        let qy = fs_math::qd::Qd::from_f64(y);
        qd_sum = qd_sum + qx;
        qd_dot = qd_dot + (qx * qy);
    }

    let pool = TilePool::new(PoolConfig::new(8, CcdTopology::APPLE_M_CLASS, 0xEF70_0001));
    let par_sum = pool.run(&EftSumKernel { values: &a }).expect("sum").0;
    let par_dot = pool.run(&EftDotKernel { a: &a, b: &b }).expect("dot").0;

    let sum_ulps = ulp_distance_f64(par_sum.finalize(), qd_sum.c0);
    let dot_ulps = ulp_distance_f64(par_dot.finalize(), qd_dot.c0);
    assert!(
        sum_ulps <= 1,
        "EFT tree sum drifted {sum_ulps} ULPs from quad-double oracle (got {:.17e}, qd {:.17e})",
        par_sum.finalize(),
        qd_sum.c0
    );
    assert!(
        dot_ulps <= 1,
        "EFT tree dot drifted {dot_ulps} ULPs from quad-double oracle (got {:.17e}, qd {:.17e})",
        par_dot.finalize(),
        qd_dot.c0
    );

    // Cross-ISA wasm32 Dekker-Veltkamp emulated FMA path must agree bit-for-bit
    // with native hardware FMA on the interior product tails.
    for (&x, &y) in a.iter().zip(&b).skip(1).take(512) {
        let p = x * y;
        let hw_tail = x.mul_add(y, -p);
        let wasm_tail = fs_math::eft::fused_mul_add_emulated(x, y, -p)
            .expect("in-range interior operand must take emulated wasm32 FMA path");
        assert_eq!(
            wasm_tail.to_bits(),
            hw_tail.to_bits(),
            "wasm32 emulated FMA tail diverged from hardware FMA on ({x:e}, {y:e})"
        );
    }
}

#[test]
fn naive_worker_chunked_sum_is_caught_by_divergence_locator() {
    // Negative control: a worker-count-dependent reduction tree (splitting
    // directly by `workers` instead of canonical fixed tiles) MUST diverge
    // across P in {1, 2, 4, 8} and be pinpointed at stage 1 by DivergenceLocator.
    let subject = Subject {
        name: "negative-control/naive-worker-chunked-sum",
        run: Box::new(|workers| {
            let (a, _) = eft_cancellation_vectors();
            let chunk = a.len().div_ceil(workers);
            let mut partials = Vec::with_capacity(workers);
            for slice in a.chunks(chunk) {
                let mut acc = 0.0_f64;
                for &v in slice {
                    acc += v;
                }
                partials.push(acc);
            }
            let total: f64 = partials.into_iter().sum();
            StagedTrace {
                stages: vec![
                    stage("plan", fnv1a64(b"negative-control/naive-sum")),
                    stage("naive-worker-sum", fnv1a64(&total.to_bits().to_le_bytes())),
                ],
            }
        }),
    };
    let report = audit(
        &subject,
        &AuditConfig {
            matrix: WorkerMatrix::explicit(vec![1, 2, 4, 8]),
            repeats: 1,
        },
    );
    assert!(
        !report.identical(),
        "naive worker-chunked float sum on cancelling data must diverge across worker counts"
    );
    assert!(
        !report.divergences.is_empty(),
        "DivergenceLocator must record at least one divergence"
    );
    for div in &report.divergences {
        assert_eq!(div.first_stage, 1, "stage 0 (plan) matches; stage 1 diverges");
        assert_eq!(div.stage_label, "naive-worker-sum");
    }
}
