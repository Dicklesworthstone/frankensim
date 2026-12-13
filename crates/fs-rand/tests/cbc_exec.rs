//! G0/G3/G4-class battery for the tiled exact-CBC executor (bead 6ys.20,
//! execution tranche): byte-equivalence with the synchronous authority,
//! tile-shape and pause/resume invariance, request-drain-finalize
//! cancellation with no half-committed component, allowance exhaustion at
//! named boundaries, zero-allowance no-work, and schedule conformance
//! against the admission estimate.

use fs_rand::cbc::{CbcBudget, CbcProblem};
use fs_rand::cbc_exec::{
    CBC_EXECUTOR_SCHEMA_VERSION, CbcBoundary, CbcControl, CbcExecError, CbcExecutor, CbcRunStatus,
    CbcTileShape,
};
use fs_rand::qmc::Lattice;

const CASES: [(u32, usize); 5] = [(5, 3), (8, 3), (16, 4), (127, 4), (257, 5)];

fn admitted_executor(n: u32, dim: usize) -> CbcExecutor {
    let problem = CbcProblem::new(n, dim).expect("battery cases are structurally valid");
    let admission = problem
        .admit(CbcBudget::UNBOUNDED)
        .expect("battery cases admit under the unbounded budget");
    CbcExecutor::new(admission).expect("fresh admissions match the executor authority")
}

fn run_to_completion(executor: &mut CbcExecutor, tile: CbcTileShape) {
    let mut keep_going = || CbcControl::Continue;
    let status = executor
        .run(&mut keep_going, tile, u128::MAX)
        .expect("an admitted run must not breach its own schedule");
    assert_eq!(status, CbcRunStatus::Completed);
}

#[test]
fn cbx_001_executor_matches_synchronous_authority() {
    for (n, dim) in CASES {
        let reference = Lattice::cbc(n, dim);
        let mut executor = admitted_executor(n, dim);
        run_to_completion(
            &mut executor,
            CbcTileShape::new(3, 7).expect("static tile shape"),
        );
        let lattice = executor
            .into_lattice()
            .expect("completed construction yields the lattice");
        assert_eq!(
            lattice.z, reference.z,
            "n={n} dim={dim}: executor and Lattice::cbc disagree"
        );
        assert_eq!(lattice.n, reference.n);
    }
    // The independently pinned n=257 KAT from the exact-CBC repair.
    let mut executor = admitted_executor(257, 5);
    run_to_completion(
        &mut executor,
        CbcTileShape::new(64, 64).expect("static tile shape"),
    );
    assert_eq!(
        executor
            .into_lattice()
            .expect("completed construction yields the lattice")
            .z,
        vec![1, 71, 56, 106, 21],
        "the pinned n=257 generator vector moved"
    );
}

#[test]
fn cbx_002_tile_shape_never_changes_bytes_or_debits() {
    for (n, dim) in [(8, 3), (127, 4)] {
        let mut reference_z: Option<(Vec<u32>, u128)> = None;
        for (candidate_block, point_block) in [(1, 1), (3, 7), (64, 64), (1024, 1024)] {
            let mut executor = admitted_executor(n, dim);
            run_to_completion(
                &mut executor,
                CbcTileShape::new(candidate_block, point_block).expect("nonzero tile shape"),
            );
            let spent = executor.work_spent();
            let z = executor
                .into_lattice()
                .expect("completed construction yields the lattice")
                .z;
            match &reference_z {
                None => reference_z = Some((z, spent)),
                Some((reference, reference_spent)) => {
                    assert_eq!(
                        &z, reference,
                        "n={n} dim={dim} tile ({candidate_block},{point_block}) changed bytes"
                    );
                    assert_eq!(
                        spent, *reference_spent,
                        "n={n} dim={dim} tile ({candidate_block},{point_block}) changed debits"
                    );
                }
            }
        }
    }
}

#[test]
fn cbx_003_cancellation_drains_and_never_half_commits() {
    let reference = Lattice::cbc(16, 4);
    for cancel_after in [0_u32, 1, 2, 5, 11, 23] {
        let mut executor = admitted_executor(16, 4);
        let tile = CbcTileShape::new(2, 4).expect("static tile shape");
        let mut polls = 0_u32;
        let mut poll = move || {
            polls += 1;
            if polls > cancel_after {
                CbcControl::Cancel
            } else {
                CbcControl::Continue
            }
        };
        let status = executor
            .run(&mut poll, tile, u128::MAX)
            .expect("cancellation is a status, not an error");
        match status {
            CbcRunStatus::NeedAllowance(_, _) => panic!("u128::MAX allowance can never shortfall"),
            CbcRunStatus::Cancelled(_) => {
                // The committed prefix is a byte-exact prefix of the final
                // vector: no half-committed component exists.
                let prefix = executor.prefix().to_vec();
                assert!(
                    prefix.len() <= reference.z.len(),
                    "prefix cannot exceed the dimension"
                );
                assert_eq!(
                    prefix.as_slice(),
                    &reference.z[..prefix.len()],
                    "cancel_after={cancel_after}: committed prefix diverged"
                );
                // Resume with no further cancellation: identical final bytes.
                let mut keep_going = || CbcControl::Continue;
                let resumed = executor
                    .run(&mut keep_going, tile, u128::MAX)
                    .expect("resume after cancellation");
                assert_eq!(resumed, CbcRunStatus::Completed);
                assert_eq!(
                    executor
                        .into_lattice()
                        .expect("completed construction yields the lattice")
                        .z,
                    reference.z,
                    "cancel_after={cancel_after}: resume diverged from one-shot"
                );
            }
            CbcRunStatus::Completed => {
                assert!(
                    cancel_after > 0,
                    "an immediate cancel must not complete the construction"
                );
            }
            CbcRunStatus::AllowanceExhausted(_) => {
                panic!("an unbounded allowance cannot exhaust")
            }
        }
    }
}

#[test]
fn cbx_004_allowance_pause_resume_equals_one_shot() {
    let reference = Lattice::cbc(127, 3);
    let mut one_shot = admitted_executor(127, 3);
    run_to_completion(
        &mut one_shot,
        CbcTileShape::new(5, 32).expect("static tile shape"),
    );
    let one_shot_spent = one_shot.work_spent();

    let mut executor = admitted_executor(127, 3);
    let tile = CbcTileShape::new(5, 32).expect("static tile shape");
    let mut keep_going = || CbcControl::Continue;
    let mut runs = 0_u32;
    let mut slice = one_shot_spent / 97 + 1;
    loop {
        runs += 1;
        assert!(runs < 1_000_000, "allowance loop failed to converge");
        // Real drivers size the allowance to the remaining schedule
        // headroom so the final call lands exactly on the sealed bound.
        slice = slice.min(one_shot_spent - executor.work_spent());
        if std::env::var_os("CBC_DEBIT_TRACE").is_some() {
            println!(
                "IT {} spent={} slice={}",
                runs,
                executor.work_spent(),
                slice
            );
        }
        assert!(slice > 0, "headroom exhausted before completion");
        match executor
            .run(&mut keep_going, tile, slice)
            .expect("sliced runs must not breach the schedule")
        {
            CbcRunStatus::Completed => break,
            CbcRunStatus::NeedAllowance(_, minimum) => {
                // Strict protocol: raise the slice to cover the carried
                // minimum and resume. Nothing executed on the shortfall.
                slice += minimum;
            }
            CbcRunStatus::AllowanceExhausted(boundary) => {
                assert!(
                    matches!(
                        boundary,
                        CbcBoundary::PointBlock
                            | CbcBoundary::CandidateBlock
                            | CbcBoundary::Prefix
                            | CbcBoundary::LimbBlock
                    ),
                    "in-flight exhaustion must name a real tile boundary"
                );
            }
            CbcRunStatus::Cancelled(_) => panic!("nothing requested cancellation"),
        }
    }
    assert!(runs > 1, "the sliced allowance must actually pause");
    assert_eq!(
        executor.work_spent(),
        one_shot_spent,
        "pause/resume changed the debit total"
    );
    assert_eq!(
        executor
            .into_lattice()
            .expect("completed construction yields the lattice")
            .z,
        reference.z,
        "pause/resume changed the constructed bytes"
    );
}

#[test]
fn cbx_005_zero_allowance_invokes_no_work() {
    let mut executor = admitted_executor(16, 4);
    let mut poll_count = 0_u32;
    let mut counting_poll = || {
        poll_count += 1;
        CbcControl::Continue
    };
    let status = executor
        .run(
            &mut counting_poll,
            CbcTileShape::new(2, 4).expect("static tile shape"),
            0,
        )
        .expect("a zero allowance is a status, not an error");
    assert_eq!(status, CbcRunStatus::AllowanceExhausted(CbcBoundary::Entry));
    assert_eq!(executor.work_spent(), 0, "zero allowance performed work");
    assert!(
        executor.prefix().is_empty(),
        "zero allowance committed state"
    );
}

#[test]
fn cbx_006_debits_equal_the_admission_schedule_for_prime_and_composite_cases() {
    for (n, dim) in CASES {
        let problem = CbcProblem::new(n, dim).expect("battery cases are structurally valid");
        let estimate = problem.estimate().expect("battery cases estimate");
        let mut executor = admitted_executor(n, dim);
        run_to_completion(
            &mut executor,
            CbcTileShape::new(1, 1).expect("static tile shape"),
        );
        assert_eq!(
            executor.work_spent(),
            estimate.construction_work_units(),
            "n={n} dim={dim}: executor and admission schedule diverged",
        );
        assert!(
            executor.work_spent() > 0,
            "n={n} dim={dim}: a completed run must have debited work"
        );
    }
    let mut composite = admitted_executor(8, 3);
    run_to_completion(
        &mut composite,
        CbcTileShape::new(2, 3).expect("static tile shape"),
    );
    assert_eq!(composite.work_spent(), 3_699);
    let observed = composite.storage_observation();
    assert!(
        observed.maximum_product_length_limbs() <= observed.requested_product_limbs(),
        "logical product length escaped the admitted ceiling"
    );
    assert!(
        observed.minimum_observed_product_capacity_limbs() >= observed.requested_product_limbs(),
        "the requested reserve was not supplied"
    );
    assert!(
        observed.maximum_observed_product_capacity_limbs()
            >= observed.minimum_observed_product_capacity_limbs(),
        "allocator capacity observation is malformed"
    );
}

#[test]
fn cbx_007_structural_refusals_are_typed() {
    assert_eq!(
        CbcTileShape::new(0, 4),
        Err(CbcExecError::InvalidTileShape {
            candidate_block: 0,
            point_block: 4
        })
    );
    assert_eq!(
        CbcTileShape::new(4, 0),
        Err(CbcExecError::InvalidTileShape {
            candidate_block: 4,
            point_block: 0
        })
    );

    let mut executor = admitted_executor(5, 2);
    run_to_completion(
        &mut executor,
        CbcTileShape::new(1, 1).expect("static tile shape"),
    );
    let mut keep_going = || CbcControl::Continue;
    assert_eq!(
        executor.run(
            &mut keep_going,
            CbcTileShape::new(1, 1).expect("static tile shape"),
            u128::MAX
        ),
        Err(CbcExecError::AlreadyComplete),
        "running a completed executor must refuse"
    );

    assert_eq!(CBC_EXECUTOR_SCHEMA_VERSION, 3);
}

#[test]
fn tmp_oneshot_127_public() {
    use fs_rand::cbc::{CbcBudget, CbcExecutionMode, CbcProblem};
    let problem = CbcProblem::new(127, 3).expect("fixture");
    let admission = problem
        .admit_for(CbcExecutionMode::Construction, CbcBudget::UNBOUNDED)
        .expect("admits");
    let admitted = admission.estimate().work_units();
    let mut executor = fs_rand::cbc_exec::CbcExecutor::new(admission).expect("executor");
    let mut keep_going = || fs_rand::cbc_exec::CbcControl::Continue;
    let shape = fs_rand::cbc_exec::CbcTileShape::new(4, 2).expect("tile");
    let status = executor.run(&mut keep_going, shape, u128::MAX);
    println!(
        "status={status:?} spent={} admitted={admitted}",
        executor.work_spent()
    );
}

#[test]
fn cbx_008_pre_cancelled_zero_and_repeated_allowance_one_never_starve_cancellation() {
    let mut executor = admitted_executor(16, 4);
    let tile = CbcTileShape::with_limbs(2, 2, 2).expect("tile");
    let root_before = executor.state_root();

    // 1. Pre-cancelled with zero allowance -> Cancelled(Entry), 0 work, 0 remaining.
    let (status0, rcpt0) = executor
        .run_with_receipt(&mut || CbcControl::Cancel, tile, 0)
        .expect("pre-cancel zero allowance is a status");
    assert_eq!(status0, CbcRunStatus::Cancelled(CbcBoundary::Entry));
    assert_eq!(rcpt0.polls, 1);
    assert_eq!(rcpt0.allowance_requested, 0);
    assert_eq!(rcpt0.allowance_used, 0);
    assert_eq!(rcpt0.allowance_remaining, 0);
    assert_eq!(rcpt0.committed_transitions, 0);
    assert_eq!(rcpt0.state_root_before, root_before);
    assert_eq!(rcpt0.state_root_after, root_before);

    // 2. Repeated allowance=1 while cancelled MUST ALWAYS observe Cancelled(Entry)
    //    (never starved by AllowanceExhausted / NeedAllowance) and preserve remaining==1!
    for _ in 0..10 {
        let (status1, rcpt1) = executor
            .run_with_receipt(&mut || CbcControl::Cancel, tile, 1)
            .expect("pre-cancel allowance=1 is a status");
        assert_eq!(status1, CbcRunStatus::Cancelled(CbcBoundary::Entry));
        assert_eq!(rcpt1.polls, 1);
        assert_eq!(rcpt1.allowance_requested, 1);
        assert_eq!(rcpt1.allowance_used, 0);
        assert_eq!(rcpt1.allowance_remaining, 1);
        assert_eq!(rcpt1.committed_transitions, 0);
        assert_eq!(executor.work_spent(), 0);
        assert_eq!(executor.state_root(), root_before);
    }

    // 3. Clearing cancellation resumes cleanly to exact reference lattice!
    let reference = Lattice::cbc(16, 4);
    run_to_completion(&mut executor, tile);
    assert_eq!(executor.into_lattice().unwrap().z, reference.z);
}

#[test]
fn cbx_009_one_before_exact_one_after_allowance_boundaries_and_strict_cap() {
    let problem = CbcProblem::new(8, 3).expect("problem");
    let admission = problem.admit(CbcBudget::UNBOUNDED).expect("admit");
    let mut executor = CbcExecutor::new(admission).expect("executor");
    let tile = CbcTileShape::with_limbs(1, 1, 64).expect("tile");
    let mut keep = || CbcControl::Continue;

    // Discover first indivisible atomic unit via allowance=1 shortfall.
    let root0 = executor.state_root();
    let (st_short, r_short) = executor.run_with_receipt(&mut keep, tile, 1).unwrap();
    let CbcRunStatus::NeedAllowance(CbcBoundary::PointBlock, exact_init_u) = st_short else {
        panic!("expected NeedAllowance at PointBlock, got {st_short:?}");
    };
    assert_eq!(r_short.allowance_used, 0);
    assert_eq!(r_short.allowance_remaining, 1);
    assert_eq!(executor.work_spent(), 0);
    assert_eq!(executor.state_root(), root0);

    // One-before (exact - 1): zero execution, zero mutation, exact retry identity.
    let (st_before, r_before) = executor
        .run_with_receipt(&mut keep, tile, exact_init_u - 1)
        .unwrap();
    assert_eq!(
        st_before,
        CbcRunStatus::NeedAllowance(CbcBoundary::PointBlock, exact_init_u)
    );
    assert_eq!(r_before.allowance_used, 0);
    assert_eq!(r_before.allowance_remaining, exact_init_u - 1);
    assert_eq!(executor.state_root(), root0);

    // Exact (exact_init_u): executes exactly 1 point and exhausts at PointBlock.
    let (st_exact, r_exact) = executor
        .run_with_receipt(&mut keep, tile, exact_init_u)
        .unwrap();
    assert_eq!(st_exact, CbcRunStatus::AllowanceExhausted(CbcBoundary::PointBlock));
    assert_eq!(r_exact.allowance_used, exact_init_u);
    assert_eq!(r_exact.allowance_remaining, 0);
    assert_eq!(executor.work_spent(), exact_init_u);

    // One-after (exact_init_u + 1): spends strictly <= requested (exact_init_u), leaves 1 remaining!
    let (st_after, r_after) = executor
        .run_with_receipt(&mut keep, tile, exact_init_u + 1)
        .unwrap();
    assert_eq!(
        st_after,
        CbcRunStatus::NeedAllowance(CbcBoundary::PointBlock, exact_init_u)
    );
    assert_eq!(r_after.allowance_used, exact_init_u);
    assert_eq!(r_after.allowance_remaining, 1);
    assert_eq!(
        r_after.allowance_used + r_after.allowance_remaining,
        r_after.allowance_requested
    );
    assert_eq!(executor.work_spent(), 2 * exact_init_u);

    // Drain remaining construction with strict per-call allowance caps and verify
    // `allowance_used <= allowance_requested` and `used + remaining == requested` on EVERY call.
    let mut slice = exact_init_u;
    loop {
        let spent_before = executor.work_spent();
        let (st, rcpt) = executor.run_with_receipt(&mut keep, tile, slice).unwrap();
        assert!(rcpt.allowance_used <= rcpt.allowance_requested);
        assert_eq!(
            rcpt.allowance_used + rcpt.allowance_remaining,
            rcpt.allowance_requested
        );
        assert_eq!(executor.work_spent() - spent_before, rcpt.allowance_used);
        match st {
            CbcRunStatus::Completed => break,
            CbcRunStatus::NeedAllowance(_, min_u) => slice = min_u,
            CbcRunStatus::AllowanceExhausted(_) => slice = exact_init_u,
            CbcRunStatus::Cancelled(_) => panic!("unexpected cancel"),
        }
    }
    assert_eq!(executor.into_lattice().unwrap().z, Lattice::cbc(8, 3).z);
}

#[test]
fn cbx_010_resumed_candidate_finishing_mid_tile_and_tile_shrink_respect_bounds() {
    use fs_rand::cbc::CbcExecutionMode;
    use fs_rand::cbc_cert::audit_minimality_admitted;

    // n=5, d=3 with tile(2, 2, 3): candidate 1 visits points 0..2, 2..4, then resumes at point 4
    // (1 point left). Finishing candidate 1 MUST count that 1 point against the tile's point_block=2,
    // so candidate 2 gets AT MOST 1 point in that same tile (never a fresh full point_block=2)!
    let admission = CbcProblem::new(5, 3)
        .unwrap()
        .admit_for(CbcExecutionMode::Certified, CbcBudget::UNBOUNDED)
        .unwrap();
    let mut ref_exec = CbcExecutor::new(admission).unwrap();
    ref_exec.enable_certificates().unwrap();
    run_to_completion(&mut ref_exec, CbcTileShape::new(4, 4).unwrap());
    let ref_spent = ref_exec.work_spent();
    let ref_certs = ref_exec.certificates().to_vec();
    let ref_z = ref_exec.into_lattice().unwrap().z;

    let mut exec = CbcExecutor::new(admission).unwrap();
    exec.enable_certificates().unwrap();
    let tile_schedule = [
        CbcTileShape::with_limbs(4, 2, 3).unwrap(),
        CbcTileShape::with_limbs(2, 2, 2).unwrap(),
        CbcTileShape::with_limbs(1, 1, 1).unwrap(),
        CbcTileShape::with_limbs(3, 2, 4).unwrap(),
    ];
    let mut step = 0usize;
    let mut saw_mid_tile_point_cap = false;
    loop {
        let shape = tile_schedule[step % tile_schedule.len()];
        let mut polls = 0u32;
        let mut stop_after_one_tile = || {
            polls += 1;
            if polls >= 2 {
                CbcControl::Cancel
            } else {
                CbcControl::Continue
            }
        };
        let (st, rcpt) = exec
            .run_with_receipt(&mut stop_after_one_tile, shape, u128::MAX)
            .unwrap();
        // Every single tile observes <= 2 polls (entry + drain) and bounded transitions!
        assert!(rcpt.polls <= 2);
        if matches!(st, CbcRunStatus::Cancelled(CbcBoundary::PointBlock)) && shape.point_block() == 2 {
            saw_mid_tile_point_cap = true;
        }
        if let Some(mp) = exec.micro_progress() {
            // Even when shrinking candidate_block across calls, tile_candidates is bounded
            // cleanly on the next candidate admission.
            assert!(mp.scan_tile_candidates <= 4);
        }
        if st == CbcRunStatus::Completed {
            break;
        }
        step += 1;
        assert!(step < 20_000, "tile-shrink loop failed to converge");
    }
    assert!(saw_mid_tile_point_cap);
    assert_eq!(exec.work_spent(), ref_spent);
    assert_eq!(exec.certificates(), ref_certs.as_slice());
    for cert in exec.certificates() {
        audit_minimality_admitted(admission, cert).unwrap();
    }
    assert_eq!(exec.into_lattice().unwrap().z, ref_z);
}

#[test]
fn cbx_011_entry_and_drain_poll_faults_poison_terminally_with_no_partial_publication() {
    use fs_rand::cbc::CbcExecutionMode;
    use fs_rand::cbc_state::{CbcContinuationAuthority, CbcStateError};

    let admission = CbcProblem::new(11, 3)
        .unwrap()
        .admit_for(CbcExecutionMode::Construction, CbcBudget::UNBOUNDED)
        .unwrap();
    let tile = CbcTileShape::with_limbs(1, 1, 2).unwrap();

    // 1. Entry poll panic -> contained, irreversibly poisoned, into_lattice()==None.
    let mut exec1 = CbcExecutor::new(admission).unwrap();
    let mut panic_entry = || -> CbcControl { panic!("entry poll fault") };
    assert_eq!(
        exec1.run(&mut panic_entry, tile, u128::MAX),
        Err(CbcExecError::Poisoned {
            reason: "entry poll fault",
        })
    );
    assert!(exec1.is_poisoned());
    assert!(!exec1.is_complete());
    assert_eq!(
        exec1.run(&mut || CbcControl::Continue, tile, u128::MAX),
        Err(CbcExecError::Poisoned {
            reason: "entry poll fault",
        })
    );
    let mut auth = CbcContinuationAuthority::new_root(&admission).unwrap();
    assert_eq!(
        auth.pause_executor(&exec1, &admission, None, &mut || CbcControl::Continue),
        Err(CbcStateError::PoisonedState)
    );
    assert!(exec1.into_lattice().is_none());

    // 2. Drain poll panic mid-execution -> contained, irreversibly poisoned, no partial lattice!
    let mut exec2 = CbcExecutor::new(admission).unwrap();
    let mut polls = 0u32;
    let mut panic_on_drain = || -> CbcControl {
        polls += 1;
        if polls >= 4 {
            panic!("drain poll fault");
        }
        CbcControl::Continue
    };
    assert_eq!(
        exec2.run(&mut panic_on_drain, tile, u128::MAX),
        Err(CbcExecError::Poisoned {
            reason: "drain poll fault",
        })
    );
    assert!(exec2.is_poisoned());
    let contrib = exec2.execution_contribution();
    assert!(contrib.poisoned);
    assert!(!contrib.complete);
    assert!(exec2.into_lattice().is_none());
}

#[test]
fn cbx_012_execution_contribution_and_same_target_determinism_across_splits() {
    use fs_rand::cbc::CbcExecutionMode;
    use fs_rand::cbc_exec::CBC_EXECUTION_NO_CLAIM_POLICY;
    use fs_rand::cbc_state::CbcContinuationAuthority;

    let admission = CbcProblem::new(13, 4)
        .unwrap()
        .admit_for(CbcExecutionMode::Certified, CbcBudget::UNBOUNDED)
        .unwrap();

    let run_with_schedule = |shape: CbcTileShape, slice: u128| {
        let mut exec = CbcExecutor::new(admission).unwrap();
        exec.enable_certificates().unwrap();
        let mut keep = || CbcControl::Continue;
        let mut cur_slice = slice;
        loop {
            match exec.run(&mut keep, shape, cur_slice).unwrap() {
                CbcRunStatus::Completed => break,
                CbcRunStatus::NeedAllowance(_, min_u) => cur_slice = min_u,
                CbcRunStatus::AllowanceExhausted(_) => cur_slice = slice,
                CbcRunStatus::Cancelled(_) => unreachable!(),
            }
        }
        let contrib = exec.execution_contribution();
        assert_eq!(contrib.executor_schema_version, CBC_EXECUTOR_SCHEMA_VERSION);
        assert_eq!(contrib.no_claim_boundary, CBC_EXECUTION_NO_CLAIM_POLICY);
        assert!(contrib.complete);
        assert!(!contrib.poisoned);
        assert_eq!(contrib.committed_prefix_len, 4);

        let mut auth = CbcContinuationAuthority::new_root(&admission).unwrap();
        let (st, _) = auth.pause_executor(&exec, &admission, None, &mut keep).unwrap();
        let bytes = st.to_canonical_bytes().unwrap();
        let lat = exec.into_lattice().unwrap();
        (contrib, bytes, lat.z)
    };

    let (c0, b0, z0) = run_with_schedule(CbcTileShape::with_limbs(64, 64, 64).unwrap(), u128::MAX);
    for (shape, slice) in [
        (CbcTileShape::with_limbs(1, 1, 1).unwrap(), 100),
        (CbcTileShape::with_limbs(2, 3, 2).unwrap(), 250),
        (CbcTileShape::with_limbs(5, 7, 16).unwrap(), 777),
    ] {
        let (ci, bi, zi) = run_with_schedule(shape, slice);
        assert_eq!(ci, c0, "execution contribution must be split-invariant");
        assert_eq!(bi, b0, "same-target canonical state bytes must be split-invariant");
        assert_eq!(zi, z0, "final generator must be split-invariant");
    }
}
