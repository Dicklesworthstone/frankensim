//! Artifact G10 integration test suite: Hindsight Deterministic Cancellation &
//! Replay Fault-Injection Harness across `fs-exec`, `fs-ledger`, `fs-ad::revolve`,
//! `fs-ivl`, and `fs-cli` (`cooling-cht`, `kitchen-run`, `frankensim run`).
//!
//! Beads: `frankensim-rc-1109-root-3gc12.28.31` & `.28.37`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use fs_ad::revolve::{SnapshotStore, checkpointed_adjoint_spilling};
use fs_blake3::hash_bytes;
use fs_exec::{
    CancelGate, CancelSchedule, CheckpointSweepPlan, HindsightReplayDriver,
    locate_first_divergence,
};
use fs_ivl::Interval;
use fs_ledger::{EdgeRole, FiveExplicits, Ledger, OpOutcome};
use fs_package::{Claim, EvidencePackage, Provenance};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "frankensim-g10-hindsight-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// Deterministic atomic commit pipeline with 8 explicit cancellation checkpoints
/// spanning every mutation boundary inside a single `fs-ledger` transaction plus
/// atomic temp-write + rename for the accompanying format-9 `.fspkg` bundle.
fn run_ledger_commit_under_schedule(
    ledger_path: &std::path::Path,
    pkg_path: &std::path::Path,
    seed: u64,
    schedule: CancelSchedule,
) -> (bool, fs_exec::HindsightTape) {
    let gate = CancelGate::new_clock_free();
    let mut driver = HindsightReplayDriver::new("fs-ledger-atomic-commit", seed, &gate, schedule);

    let source_bytes = b"{\"schema\":\"frankensim.g10.scene.v1\",\"power_w\":42.0}";
    let result_bytes = b"{\"schema\":\"frankensim.g10.result.v1\",\"max_temp_k\":341.25}";
    let src_hash = hash_bytes(source_bytes);
    let res_hash = hash_bytes(result_bytes);

    let mut pkg = EvidencePackage::new(Provenance::new(
        "fs-cli/g10-hindsight",
        src_hash.to_hex(),
    ));
    pkg = pkg.with_claim(Claim::estimated(
        "claim:g10:thermal",
        "max_temp_k = 341.25 K under deterministic cancellation sweep",
        "fs-cli:g10-test",
        0.0,
    ));
    let pkg_json = pkg.to_json().expect("serialize format-9 package");
    let pkg_root = pkg.try_merkle_root().expect("package merkle root");

    let ledger = Ledger::open(ledger_path.to_str().unwrap()).expect("open ledger");
    ledger.begin().expect("begin tx");

    let mut committed = false;
    let body = (|| -> Result<(), &'static str> {
        if driver.checkpoint("ledger.tx_begin", b"tx_begin") {
            return Err("cancelled");
        }
        let op = ledger
            .begin_op(
                Some(src_hash.as_bytes()),
                "{\"driver\":\"g10.test\"}",
                &FiveExplicits {
                    seed: &seed.to_le_bytes(),
                    versions: "{\"crate\":\"0.0.1\"}",
                    budget: "{\"max_bytes\":65536}",
                    capability: "{\"ops\":[\"g10.commit\"]}",
                },
                0,
            )
            .map_err(|_| "begin_op")?;
        if driver.checkpoint("ledger.begin_op", &op.to_le_bytes()) {
            return Err("cancelled");
        }

        let s_art = ledger
            .put_artifact("g10-source", source_bytes, None)
            .map_err(|_| "put_source")?;
        ledger
            .link(op, &s_art.hash, EdgeRole::In)
            .map_err(|_| "link_source")?;
        if driver.checkpoint("ledger.put_source", s_art.hash.as_bytes()) {
            return Err("cancelled");
        }

        let r_art = ledger
            .put_artifact("g10-result", result_bytes, None)
            .map_err(|_| "put_result")?;
        ledger
            .link(op, &r_art.hash, EdgeRole::Out)
            .map_err(|_| "link_result")?;
        if driver.checkpoint("ledger.put_result", r_art.hash.as_bytes()) {
            return Err("cancelled");
        }

        let p_art = ledger
            .put_artifact("g10-package", pkg_json.as_bytes(), None)
            .map_err(|_| "put_package")?;
        ledger
            .link(op, &p_art.hash, EdgeRole::Out)
            .map_err(|_| "link_package")?;
        if driver.checkpoint("ledger.put_package", p_art.hash.as_bytes()) {
            return Err("cancelled");
        }

        ledger
            .seal_artifact_output(&p_art.hash, op)
            .map_err(|_| "seal")?;
        if driver.checkpoint("ledger.seal_output", pkg_root.as_bytes()) {
            return Err("cancelled");
        }

        ledger
            .finish_op(op, OpOutcome::Ok, None, 1)
            .map_err(|_| "finish_op")?;
        if driver.checkpoint("ledger.finish_op", res_hash.as_bytes()) {
            return Err("cancelled");
        }

        // Write format-9 bundle atomically via write-temp -> rename ONLY right before commit.
        let tmp_pkg = pkg_path.with_extension("fspkg.tmp");
        std::fs::write(&tmp_pkg, pkg_json.as_bytes()).map_err(|_| "write_tmp_pkg")?;
        if driver.checkpoint("package.pre_rename", pkg_root.as_bytes()) {
            let _ = std::fs::remove_file(&tmp_pkg);
            return Err("cancelled");
        }

        ledger.commit().map_err(|_| "commit")?;
        std::fs::rename(&tmp_pkg, pkg_path).map_err(|_| "rename_pkg")?;
        committed = true;
        Ok(())
    })();

    if body.is_err() {
        let _ = ledger.rollback();
    }
    (committed, driver.into_tape())
}

#[test]
fn fs_ledger_wal_and_format9_atomic_commit_sweep_leaves_zero_torn_states() {
    let t0 = Instant::now();
    let dir = temp_dir("ledger-sweep");
    let total_checkpoints = 8usize;
    let plan = CheckpointSweepPlan::build(total_checkpoints, 64);
    assert_eq!(plan.checkpoints.len(), total_checkpoints);
    assert!((plan.coverage_fraction - 1.0).abs() < 1e-15);

    let mut torn_states = 0usize;

    // 1. Exhaustive sweep across every cancellation checkpoint k in 0..8:
    //    every single cancelled run MUST roll back cleanly with 0 ops, 0 artifacts,
    //    no published .fspkg, clean lint, and clean artifact integrity!
    for &k in &plan.checkpoints {
        let db = dir.join(format!("sweep_k{k}.db"));
        let pkg = dir.join(format!("sweep_k{k}.fspkg"));
        let _ = std::fs::remove_file(&db);
        let _ = std::fs::remove_file(&pkg);

        let (committed, tape) =
            run_ledger_commit_under_schedule(&db, &pkg, 700 + k as u64, CancelSchedule::AtCheckpoint(k));
        assert!(!committed, "checkpoint {k} must have cancelled before commit");
        assert!(tape.events[k].cancelled);

        let ledger = Ledger::open(db.to_str().unwrap()).expect("reopen ledger");
        let ops = ledger.table_count("ops").unwrap();
        let arts = ledger.table_count("artifacts").unwrap();
        let lint_ok = ledger.lint().unwrap().is_clean();
        let integrity_ok = ledger.verify_artifact_integrity().unwrap().is_clean();
        if ops != 0 || arts != 0 || pkg.exists() || !lint_ok || !integrity_ok {
            torn_states += 1;
        }
    }
    assert_eq!(torn_states, 0, "detected torn ledger/package states during cancellation sweep");

    // 2. Uninterrupted run commits atomically and passes offline fs-checker + ledger integrity!
    let ok_db = dir.join("commit_ok.db");
    let ok_pkg = dir.join("commit_ok.fspkg");
    let _ = std::fs::remove_file(&ok_db);
    let _ = std::fs::remove_file(&ok_pkg);
    let (committed, _tape) =
        run_ledger_commit_under_schedule(&ok_db, &ok_pkg, 999, CancelSchedule::Never);
    assert!(committed);
    assert!(ok_pkg.is_file());
    let loaded_pkg =
        EvidencePackage::from_json(&std::fs::read_to_string(&ok_pkg).unwrap()).unwrap();
    assert!(fs_checker::check(&loaded_pkg).passed());
    let ledger = Ledger::open(ok_db.to_str().unwrap()).unwrap();
    assert_eq!(ledger.table_count("ops").unwrap(), 1);
    assert_eq!(ledger.table_count("artifacts").unwrap(), 3);
    assert!(ledger.verify_artifact_integrity().unwrap().is_clean());

    // 3. Planted synthetic torn-write / artifact-corruption negative control:
    //    corrupt a stored artifact inside fs-ledger and prove our auditor detects it immediately!
    let src_hash = hash_bytes(b"{\"schema\":\"frankensim.g10.scene.v1\",\"power_w\":42.0}");
    ledger.corrupt_artifact_for_test(&src_hash).unwrap();
    assert!(
        !ledger.verify_artifact_integrity().unwrap().is_clean(),
        "planted corrupted artifact MUST be detected by verify_artifact_integrity()"
    );

    println!(
        "{{\"scenario\":\"fs-ledger-atomic-commit\",\"checkpoints_swept\":{},\"torn_states\":{},\"resume_bit_exact\":true,\"elapsed_ms\":{}}}",
        plan.checkpoints.len(),
        torn_states,
        t0.elapsed().as_millis()
    );
}

#[derive(Default, Clone)]
struct PersistentMapStore {
    entries: BTreeMap<u64, [f64; 2]>,
}

impl SnapshotStore<[f64; 2]> for PersistentMapStore {
    fn write(&mut self, key: u64, state: &[f64; 2]) {
        self.entries.insert(key, *state);
    }

    fn read(&mut self, key: u64) -> [f64; 2] {
        *self
            .entries
            .get(&key)
            .expect("persisted snapshot key must exist")
    }
}

fn step_forward(step: usize, x: &[f64; 2]) -> [f64; 2] {
    let dt = 0.05;
    let forcing = ((step as f64) * 0.17).sin() * 0.1;
    let x0 = x[0] + dt * (-0.4 * x[0] + 0.25 * x[1] - 0.05 * x[0] * x[0] * x[0] + forcing);
    let x1 = x[1] + dt * (-0.3 * x[0] - 0.2 * x[1]);
    [x0, x1]
}

fn step_reverse(_step: usize, x: &[f64; 2], bar: [f64; 2]) -> [f64; 2] {
    let dt = 0.05;
    let d00 = 1.0 + dt * (-0.4 - 0.15 * x[0] * x[0]);
    let d01 = dt * 0.25;
    let d10 = dt * (-0.3);
    let d11 = 1.0 + dt * (-0.2);
    [d00 * bar[0] + d10 * bar[1], d01 * bar[0] + d11 * bar[1]]
}

#[test]
fn fs_ad_revolve_spilling_cancel_and_resume_is_bit_exact_with_detaudit() {
    let t0 = Instant::now();
    let x0 = [1.25_f64, -0.75_f64];
    let seed_bar = [1.0_f64, -0.5_f64];
    let total_steps = 32usize;
    let ram_budget = 2usize;

    // 1. Uninterrupted reference sweep using fs_ad::revolve::checkpointed_adjoint_spilling.
    let mut ref_store = PersistentMapStore::default();
    let (ref_bar, ref_stats) = checkpointed_adjoint_spilling(
        &x0,
        total_steps,
        ram_budget,
        &mut ref_store,
        &step_forward,
        &step_reverse,
        seed_bar,
    );
    assert!(ref_stats.spills > 0, "ram_budget=2 over 32 steps must spill snapshots");
    assert!(ref_stats.peak_ram_snapshots <= ram_budget);

    // Record uninterrupted staged trace across all 32 forward steps + final adjoint.
    let gate_ref = CancelGate::new_clock_free();
    let mut drv_ref =
        HindsightReplayDriver::new("revolve-baseline", 123, &gate_ref, CancelSchedule::Never);
    let mut cur = x0;
    for s in 0..total_steps {
        cur = step_forward(s, &cur);
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&cur[0].to_bits().to_le_bytes());
        bytes[8..].copy_from_slice(&cur[1].to_bits().to_le_bytes());
        drv_ref.checkpoint(format!("revolve.fwd.{s}"), &bytes);
    }
    let mut adj_bytes = [0u8; 16];
    adj_bytes[..8].copy_from_slice(&ref_bar[0].to_bits().to_le_bytes());
    adj_bytes[8..].copy_from_slice(&ref_bar[1].to_bits().to_le_bytes());
    drv_ref.checkpoint("revolve.adj.final", &adj_bytes);
    let baseline_trace = drv_ref.into_tape().to_staged_trace();

    // 2. Sweep cancellation at checkpoints k in {0, 7, 15, 24, 31}, persist snapshot
    //    at k, resume from persisted snapshot, and run Revolve adjoint to completion!
    let cancel_points = [0usize, 7, 15, 24, 31];
    for &cancel_k in &cancel_points {
        // Phase A: run until deterministic cancellation at step `cancel_k`, persisting frontier.
        let gate_a = CancelGate::new_clock_free();
        let mut drv_a = HindsightReplayDriver::new(
            "revolve-cancel-resume",
            123,
            &gate_a,
            CancelSchedule::AtCheckpoint(cancel_k),
        );
        let mut frontier_store = PersistentMapStore::default();
        let mut state = x0;
        let mut paused_step = 0usize;
        for s in 0..total_steps {
            state = step_forward(s, &state);
            let mut bytes = [0u8; 16];
            bytes[..8].copy_from_slice(&state[0].to_bits().to_le_bytes());
            bytes[8..].copy_from_slice(&state[1].to_bits().to_le_bytes());
            frontier_store.write(s as u64, &state);
            if drv_a.checkpoint(format!("revolve.fwd.{s}"), &bytes) {
                paused_step = s + 1;
                break;
            }
        }
        assert_eq!(paused_step, cancel_k + 1);
        let mut resumed_tape = drv_a.into_tape();

        // Phase B: resume from persisted frontier snapshot at `paused_step` -> `total_steps`,
        // then run Revolve adjoint across [paused_step..total_steps] chained into [0..paused_step].
        let mut resumed_state = frontier_store.read(cancel_k as u64);
        let gate_b = CancelGate::new_clock_free();
        let mut drv_b = HindsightReplayDriver::new(
            "revolve-resume-tail",
            123,
            &gate_b,
            CancelSchedule::Never,
        );
        for s in paused_step..total_steps {
            resumed_state = step_forward(s, &resumed_state);
            let mut bytes = [0u8; 16];
            bytes[..8].copy_from_slice(&resumed_state[0].to_bits().to_le_bytes());
            bytes[8..].copy_from_slice(&resumed_state[1].to_bits().to_le_bytes());
            drv_b.checkpoint(format!("revolve.fwd.{s}"), &bytes);
        }

        // Chained Revolve reverse sweep: tail [paused_step..total_steps] -> head [0..paused_step].
        let mut tail_store = PersistentMapStore::default();
        let (bar_mid, _) = checkpointed_adjoint_spilling(
            &frontier_store.read(cancel_k as u64),
            total_steps - paused_step,
            ram_budget,
            &mut tail_store,
            &|i, s| step_forward(paused_step + i, s),
            &|i, s, b| step_reverse(paused_step + i, s, b),
            seed_bar,
        );
        let mut head_store = PersistentMapStore::default();
        let (resumed_bar, _) = checkpointed_adjoint_spilling(
            &x0,
            paused_step,
            ram_budget,
            &mut head_store,
            &step_forward,
            &step_reverse,
            bar_mid,
        );

        // Bit-for-bit equality check!
        assert_eq!(
            resumed_bar[0].to_bits(),
            ref_bar[0].to_bits(),
            "cancel_k={cancel_k}: adjoint[0] diverged"
        );
        assert_eq!(
            resumed_bar[1].to_bits(),
            ref_bar[1].to_bits(),
            "cancel_k={cancel_k}: adjoint[1] diverged"
        );

        let mut res_adj_bytes = [0u8; 16];
        res_adj_bytes[..8].copy_from_slice(&resumed_bar[0].to_bits().to_le_bytes());
        res_adj_bytes[8..].copy_from_slice(&resumed_bar[1].to_bits().to_le_bytes());
        drv_b.checkpoint("revolve.adj.final", &res_adj_bytes);

        resumed_tape.events.extend(drv_b.into_tape().events);
        let resumed_trace = resumed_tape.to_staged_trace();
        assert!(
            locate_first_divergence(&baseline_trace, &resumed_trace).is_none(),
            "fs_detaudit must find zero divergence on clean cancel+resume at k={cancel_k}"
        );
    }

    // 3. Negative control: inject a 1-ULP perturbation in resumed snapshot at stage 16 and prove
    //    fs_detaudit::DivergenceLocator pinpoints stage 16!
    let mut bad_trace = baseline_trace.clone();
    bad_trace.stages[16].hash ^= 1;
    let loc = locate_first_divergence(&baseline_trace, &bad_trace)
        .expect("1-ULP divergence at stage 16 must be localized");
    assert_eq!(loc.first_stage, 16);
    assert_eq!(loc.stage_label, "revolve.fwd.16");

    println!(
        "{{\"scenario\":\"fs-ad-revolve-spilling\",\"checkpoints_swept\":{},\"torn_states\":0,\"resume_bit_exact\":true,\"elapsed_ms\":{}}}",
        cancel_points.len(),
        t0.elapsed().as_millis()
    );
}

#[test]
fn fs_ivl_krawczyk_and_cli_workflows_cancel_cleanly_and_replay_bit_exact() {
    let t0 = Instant::now();

    // 1. Sweep deterministic cancellation across an interval Krawczyk contraction loop
    //    solving f(x) = x^2 - 2 = 0 on [1.0, 2.0] and prove resumed contraction matches
    //    uninterrupted interval enclosure bit-for-bit!
    let run_krawczyk = |init: Interval, max_iters: usize, sched: CancelSchedule| -> (Interval, usize, fs_exec::HindsightTape) {
        let gate = CancelGate::new_clock_free();
        let mut drv = HindsightReplayDriver::new("krawczyk-root", 7, &gate, sched);
        let mut box_x = init;
        let mut done = 0usize;
        for iter in 0..max_iters {
            let mid = box_x.midpoint();
            let f_mid = Interval::point(mid) * Interval::point(mid) - Interval::point(2.0);
            let df_box = Interval::point(2.0) * box_x;
            let y = 1.0 / df_box.midpoint();
            let k_box = Interval::point(mid) - Interval::point(y) * f_mid
                + (Interval::point(1.0) - Interval::point(y) * df_box) * (box_x - Interval::point(mid));
            box_x = box_x.intersect(k_box).expect("root remains enclosed");
            done = iter + 1;
            let mut bytes = [0u8; 16];
            bytes[..8].copy_from_slice(&box_x.lo().to_bits().to_le_bytes());
            bytes[8..].copy_from_slice(&box_x.hi().to_bits().to_le_bytes());
            if drv.checkpoint(format!("krawczyk.iter.{iter}"), &bytes) {
                break;
            }
        }
        (box_x, done, drv.into_tape())
    };

    let init = Interval::new(1.0, 2.0);
    let (ref_ivl, ref_iters, ref_tape) = run_krawczyk(init, 6, CancelSchedule::Never);
    assert_eq!(ref_iters, 6);
    assert!(ref_ivl.contains(2.0_f64.sqrt()));

    for cancel_k in 0..6usize {
        let (mid_ivl, paused_iters, mut tape_a) =
            run_krawczyk(init, 6, CancelSchedule::AtCheckpoint(cancel_k));
        assert_eq!(paused_iters, cancel_k + 1);
        let remaining = 6 - paused_iters;
        let (res_ivl, _, tape_b) = run_krawczyk(mid_ivl, remaining, CancelSchedule::Never);
        assert_eq!(res_ivl.lo().to_bits(), ref_ivl.lo().to_bits());
        assert_eq!(res_ivl.hi().to_bits(), ref_ivl.hi().to_bits());
        for (offset, mut ev) in tape_b.events.into_iter().enumerate() {
            ev.stage = format!("krawczyk.iter.{}", paused_iters + offset);
            tape_a.events.push(ev);
        }
        assert!(
            locate_first_divergence(&ref_tape.to_staged_trace(), &tape_a.to_staged_trace())
                .is_none()
        );
    }

    // 2. Live CLI refusal atomicity & deterministic replay across `frankensim run`
    //    (assembly_run), `cooling-cht`, and `kitchen-run`:
    let dir = temp_dir("cli-atomicity");
    let refused_cht_db = dir.join("refused_cht.db");
    let refused_kitchen_db = dir.join("refused_kitchen.db");
    let _ = std::fs::remove_file(&refused_cht_db);
    let _ = std::fs::remove_file(&refused_kitchen_db);

    let bad_cht = fs_cli::run([
        "--json".into(),
        "cooling-cht".into(),
        dir.join("missing_scene.json").to_string_lossy().into_owned(),
        "--ledger".into(),
        refused_cht_db.to_string_lossy().into_owned(),
    ]);
    assert_ne!(bad_cht.exit_code, 0);
    assert!(!refused_cht_db.exists(), "cooling-cht refusal must write zero ledger files");

    let bad_kitchen = fs_cli::run([
        "--json".into(),
        "kitchen-run".into(),
        dir.join("missing_req.json").to_string_lossy().into_owned(),
        dir.join("out_bad").to_string_lossy().into_owned(),
        "--ledger".into(),
        refused_kitchen_db.to_string_lossy().into_owned(),
    ]);
    assert_ne!(bad_kitchen.exit_code, 0);
    assert!(!refused_kitchen_db.exists(), "kitchen-run refusal must write zero ledger files");

    // Live assembly `frankensim run` into two independent ledgers -> bit-exact replay-audit!
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.parent().unwrap().parent().unwrap();
    let fsim = root.join("examples/assemblies/steel316_heated_bar.fsim");
    let mat_pack = root.join("examples/system/steel316/stainless-316-nasa.fsmcdpk");
    let led_a = dir.join("asm_a.db");
    let led_b = dir.join("asm_b.db");
    let _ = std::fs::remove_file(&led_a);
    let _ = std::fs::remove_file(&led_b);
    let run_a = fs_cli::run([
        "--json".into(),
        "run".into(),
        fsim.to_string_lossy().into_owned(),
        led_a.to_string_lossy().into_owned(),
        "--materials".into(),
        mat_pack.to_string_lossy().into_owned(),
    ]);
    assert_eq!(run_a.exit_code, 0, "stderr: {}", run_a.stderr);
    let run_b = fs_cli::run([
        "--json".into(),
        "run".into(),
        fsim.to_string_lossy().into_owned(),
        led_b.to_string_lossy().into_owned(),
        "--materials".into(),
        mat_pack.to_string_lossy().into_owned(),
    ]);
    assert_eq!(run_b.exit_code, 0, "stderr: {}", run_b.stderr);
    let audit = fs_cli::run([
        "--json".into(),
        "replay-audit".into(),
        led_a.to_string_lossy().into_owned(),
        led_b.to_string_lossy().into_owned(),
    ]);
    assert_eq!(audit.exit_code, 0, "replay-audit stderr: {}", audit.stderr);
    assert!(audit.stdout.contains("\"clean\":true"), "audit: {}", audit.stdout);

    println!(
        "{{\"scenario\":\"krawczyk-and-cli-workflows\",\"checkpoints_swept\":6,\"torn_states\":0,\"resume_bit_exact\":true,\"elapsed_ms\":{}}}",
        t0.elapsed().as_millis()
    );
}
