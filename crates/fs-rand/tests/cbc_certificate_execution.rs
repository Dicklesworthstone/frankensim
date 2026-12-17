//! G0/G3/G4/G5 integration suite for separately admitted CBC certified
//! execution, atomic receipt publication, first-component unit-residue theorem
//! verification, linked prefix-chain auditing, and metered resumable/forkable
//! certificate checking (bead `frankensim-epic-bedrock-6ys.20.9`).
//!
//! Includes a completely independent base-2^32 arbitrary-precision oracle that
//! does not call `CbcExecutor`, `ExactNat`, or crate kernel/GCD helpers, plus a
//! thread-local counting/failing `GlobalAlloc` proving fallible storage refusal
//! without lost incumbents AND zero heap allocations during `CbcCheckerRunner::run`.

#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard};

use fs_rand::cbc::{CbcBudget, CbcProblem};
use fs_rand::cbc_cert::{
    ADMISSIBLE_RULE_UNITS, CBC_CERTIFICATE_NO_CLAIM_POLICY, CBC_CERTIFICATE_SCHEMA_VERSION,
    CBC_CERTIFIED_EXECUTION_SCHEMA_VERSION, CBC_CHECKER_SCHEMA_VERSION,
    CBC_FIRST_COMPONENT_THEOREM_VERSION, CBC_RECEIPT_PUBLICATION_WORK_UNITS, CbcCertError,
    CbcCertificateBudget, CbcCertificateReceipt, CbcCertifiedAdmission,
    CbcCertifiedAdmissionError, CbcCertifiedExecError, CbcCertifiedExecutor, CbcChainAuthority,
    CbcCheckerAdmission, CbcCheckerAdmissionError, CbcCheckerBudget, CbcCheckerError,
    CbcCheckerMode, CbcCheckerOutcome, CbcCheckerReceipt, CbcCheckerRunner,
    CbcCheckerUnknownReason, TIE_RULE_LOWEST_CANDIDATE, audit_certificate_chain_admitted,
    verify_certificate_chain_admitted, verify_first_component_theorem,
};
use fs_rand::cbc_exec::{
    CbcBoundary, CbcControl, CbcExecError, CbcRunStatus, CbcTileShape,
};
use fs_rand::cbc_state::{
    CbcContinuationAuthority, CbcCrossIsaPolicy, CbcDecodeLimits, CbcState,
};
use fs_rand::qmc::Lattice;

// ---------------------------------------------------------------------------
// Thread-local counting and single-shot fault-injecting allocator
// ---------------------------------------------------------------------------

static ALLOC_EVENTS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static INJECT_FAIL_NEXT: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    static THREAD_ALLOC_COUNT: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

struct CountingFaultAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingFaultAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if INJECT_FAIL_NEXT.with(|f| f.replace(false)) {
            return std::ptr::null_mut();
        }
        // SAFETY: delegates directly to System allocator with unchanged layout.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            ALLOC_EVENTS.fetch_add(1, Ordering::Relaxed);
            THREAD_ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if INJECT_FAIL_NEXT.with(|f| f.replace(false)) {
            return std::ptr::null_mut();
        }
        // SAFETY: delegates directly to System allocator with unchanged layout.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            ALLOC_EVENTS.fetch_add(1, Ordering::Relaxed);
            THREAD_ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: pointer originated from System with matching layout.
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, old_layout: Layout, new_size: usize) -> *mut u8 {
        if INJECT_FAIL_NEXT.with(|f| f.replace(false)) {
            return std::ptr::null_mut();
        }
        // SAFETY: delegates directly to System realloc.
        let out = unsafe { System.realloc(ptr, old_layout, new_size) };
        if !out.is_null() {
            ALLOC_EVENTS.fetch_add(1, Ordering::Relaxed);
            THREAD_ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
        }
        out
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingFaultAlloc = CountingFaultAlloc;

fn alloc_lock() -> MutexGuard<'static, ()> {
    static LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));
    match LOCK.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn arm_next_alloc_failure() {
    INJECT_FAIL_NEXT.with(|f| f.set(true));
}

fn disarm_alloc_failure() -> bool {
    INJECT_FAIL_NEXT.with(|f| f.replace(false))
}

fn thread_allocs() -> usize {
    THREAD_ALLOC_COUNT.with(core::cell::Cell::get)
}

// ---------------------------------------------------------------------------
// Completely independent arbitrary-precision exact CBC oracle (no crate math)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
struct OracleNat {
    limbs: Vec<u32>,
}

impl OracleNat {
    fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    fn one() -> Self {
        Self { limbs: vec![1] }
    }

    fn normalize(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    fn mul_u128(&self, factor: u128) -> Self {
        if self.limbs.is_empty() || factor == 0 {
            return Self::zero();
        }
        let f = [
            factor as u32,
            (factor >> 32) as u32,
            (factor >> 64) as u32,
            (factor >> 96) as u32,
        ];
        let flen = (0..4).rev().find(|&i| f[i] != 0).map_or(0, |i| i + 1);
        let mut out = vec![0_u32; self.limbs.len() + flen + 1];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0_u64;
            for (j, &b) in f[..flen].iter().enumerate() {
                let prod = u64::from(a) * u64::from(b) + u64::from(out[i + j]) + carry;
                out[i + j] = prod as u32;
                carry = prod >> 32;
            }
            let mut k = i + flen;
            while carry > 0 {
                let sum = u64::from(out[k]) + carry;
                out[k] = sum as u32;
                carry = sum >> 32;
                k += 1;
            }
        }
        let mut res = Self { limbs: out };
        res.normalize();
        res
    }

    fn add_assign(&mut self, other: &Self) {
        let len = self.limbs.len().max(other.limbs.len());
        self.limbs.resize(len, 0);
        let mut carry = 0_u64;
        for i in 0..len {
            let a = u64::from(self.limbs[i]);
            let b = u64::from(*other.limbs.get(i).unwrap_or(&0));
            let s = a + b + carry;
            self.limbs[i] = s as u32;
            carry = s >> 32;
        }
        if carry > 0 {
            self.limbs.push(carry as u32);
        }
        self.normalize();
    }

    fn cmp_nat(&self, other: &Self) -> core::cmp::Ordering {
        match self.limbs.len().cmp(&other.limbs.len()) {
            core::cmp::Ordering::Equal => self.limbs.iter().rev().cmp(other.limbs.iter().rev()),
            ord => ord,
        }
    }
}

fn oracle_gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn oracle_kernel(n: u32, r: u32) -> u128 {
    let nu = u128::from(n);
    let ru = u128::from(r);
    7 * nu * nu + 6 * ru * ru - 6 * ru * nu
}

struct OracleStep {
    prefix: Vec<u32>,
    winning_limbs: Vec<u32>,
    tie_class: Vec<u32>,
    runner_up: Option<(Vec<u32>, u32)>,
}

fn oracle_run_cbc(n: u32, dim: usize) -> (Vec<u32>, Vec<OracleStep>) {
    // Independently check first-component unit-residue permutation theorem:
    let mut unit_count = 0_u32;
    let mut expected_first_sum: Option<u128> = None;
    for c in 1..n {
        if oracle_gcd(c, n) != 1 {
            continue;
        }
        unit_count += 1;
        let mut s = 0_u128;
        for k in 0..n {
            let r = ((u64::from(k) * u64::from(c)) % u64::from(n)) as u32;
            s += oracle_kernel(n, r);
        }
        if let Some(prev) = expected_first_sum {
            assert_eq!(s, prev, "every unit modulo {n} must share exact first-component sum");
        } else {
            expected_first_sum = Some(s);
        }
    }
    assert!(unit_count >= 2);
    assert_eq!(
        expected_first_sum.unwrap(),
        6 * u128::from(n).pow(3) + u128::from(n)
    );

    let mut z = vec![1_u32];
    let mut products: Vec<OracleNat> = (0..n)
        .map(|k| OracleNat::one().mul_u128(oracle_kernel(n, k % n)))
        .collect();
    let mut steps = Vec::new();
    for _ in 1..dim {
        let mut best: Option<(OracleNat, u32)> = None;
        let mut ties = Vec::new();
        let mut scored: Vec<(u32, OracleNat)> = Vec::new();
        for c in 1..n {
            if oracle_gcd(c, n) != 1 {
                continue;
            }
            let mut score = OracleNat::zero();
            for (k, prod) in products.iter().enumerate() {
                let r = ((k as u64 * u64::from(c)) % u64::from(n)) as u32;
                let term = prod.mul_u128(oracle_kernel(n, r));
                score.add_assign(&term);
            }
            match &best {
                None => {
                    best = Some((score.clone(), c));
                    ties.clear();
                    ties.push(c);
                }
                Some((best_score, _)) => match score.cmp_nat(best_score) {
                    core::cmp::Ordering::Less => {
                        best = Some((score.clone(), c));
                        ties.clear();
                        ties.push(c);
                    }
                    core::cmp::Ordering::Equal => ties.push(c),
                    core::cmp::Ordering::Greater => {}
                },
            }
            scored.push((c, score));
        }
        let (winning, chosen) = best.unwrap();
        let mut runner_up: Option<(OracleNat, u32)> = None;
        for (c, s) in scored {
            if s.cmp_nat(&winning) == core::cmp::Ordering::Greater {
                let replace = match &runner_up {
                    None => true,
                    Some((r_score, _)) => s.cmp_nat(r_score) == core::cmp::Ordering::Less,
                };
                if replace {
                    runner_up = Some((s, c));
                }
            }
        }
        z.push(chosen);
        steps.push(OracleStep {
            prefix: z.clone(),
            winning_limbs: winning.limbs.clone(),
            tie_class: ties,
            runner_up: runner_up.map(|(s, c)| (s.limbs, c)),
        });
        for (k, prod) in products.iter_mut().enumerate() {
            let r = ((k as u64 * u64::from(chosen)) % u64::from(n)) as u32;
            *prod = prod.mul_u128(oracle_kernel(n, r));
        }
    }
    (z, steps)
}

fn admit_unbounded(n: u32, dim: usize) -> CbcCertifiedAdmission {
    let problem = CbcProblem::new(n, dim).expect("structural problem");
    CbcCertifiedAdmission::admit(problem, CbcCertificateBudget::UNBOUNDED)
        .expect("unbounded certified admission")
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn cce_001_independent_arbitrary_precision_oracle_and_first_component_theorem() {
    assert_eq!(CBC_CERTIFIED_EXECUTION_SCHEMA_VERSION, 1);
    assert_eq!(CBC_CERTIFICATE_SCHEMA_VERSION, 2);
    assert_eq!(CBC_FIRST_COMPONENT_THEOREM_VERSION, 1);
    assert_eq!(CBC_CHECKER_SCHEMA_VERSION, 1);

    // First-component theorem refusal checks.
    assert_eq!(
        verify_first_component_theorem(2, 1),
        Err(CbcCertError::InadmissiblePrefix)
    );
    assert_eq!(
        verify_first_component_theorem(8, 3),
        Err(CbcCertError::FirstComponentTheoremViolation {
            point_count: 8,
            declared: 3,
        })
    );

    // Multi-limb & structural-tie matrix spanning dim=1, prime, composite, power-of-two.
    for &(n, dim) in &[
        (3_u32, 1_usize),
        (5, 4),
        (6, 3),
        (8, 4),
        (9, 3),
        (12, 3),
        (16, 4),
    ] {
        let (oracle_z, oracle_steps) = oracle_run_cbc(n, dim);
        let admission = admit_unbounded(n, dim);
        assert!(admission.has_current_authority());
        let est = admission.estimate();
        assert_eq!(est.scanned_prefixes(), (dim - 1) as u128);
        assert_eq!(
            est.receipt_publication_work_units(),
            ((dim - 1) as u128) * CBC_RECEIPT_PUBLICATION_WORK_UNITS
        );
        assert_eq!(
            est.total_work_units(),
            est.construction_work_units() + est.certificate_work_units()
        );

        let mut exec = CbcCertifiedExecutor::new(admission).expect("certified executor builds");
        let (status, run_receipt) = exec
            .run_with_receipt(
                &mut || CbcControl::Continue,
                CbcTileShape::with_limbs(3, 5, 16).unwrap(),
                est.total_work_units(),
            )
            .expect("exact total work allowance completes");
        assert_eq!(status, CbcRunStatus::Completed);
        assert_eq!(run_receipt.allowance_used, est.total_work_units());
        assert_eq!(run_receipt.allowance_remaining, 0);
        assert_eq!(exec.total_work_spent(), est.total_work_units());
        assert_eq!(
            exec.receipt_work_spent(),
            est.receipt_publication_work_units()
        );
        assert_eq!(exec.published_receipt_headers().len(), dim - 1);
        assert_eq!(exec.certificates().len(), dim - 1);

        let contrib = exec.certificate_contribution();
        assert!(contrib.is_complete);
        assert!(contrib.shares_crate_arithmetic_primitives);
        assert_eq!(contrib.no_claim_boundary, CBC_CERTIFICATE_NO_CLAIM_POLICY);
        assert_eq!(contrib.total_work_spent, est.total_work_units());
        assert_eq!(contrib.published_certificate_count, dim - 1);

        let (lattice, first_receipt, receipts) =
            exec.into_certified_result().expect("complete certified result");
        assert_eq!(lattice.n, n);
        assert_eq!(lattice.z, oracle_z, "n={n} dim={dim} generator disagreed with oracle");
        first_receipt
            .verify_integrity()
            .expect("first-component theorem receipt intact");
        assert_eq!(first_receipt.chosen_component, 1);
        assert_eq!(
            first_receipt.common_numerator_sum,
            6 * u128::from(n).pow(3) + u128::from(n)
        );
        assert_eq!(receipts.len(), oracle_steps.len());

        for (i, (rcpt, oracle_step)) in receipts.iter().zip(oracle_steps.iter()).enumerate() {
            rcpt.verify_receipt_integrity()
                .expect("receipt digest and versions intact");
            assert_eq!(rcpt.certificate.prefix, oracle_step.prefix, "step {i}");
            assert_eq!(
                rcpt.certificate.winning_score_limbs, oracle_step.winning_limbs,
                "step {i} winning limbs"
            );
            assert_eq!(
                rcpt.certificate.tie_class, oracle_step.tie_class,
                "step {i} tie class"
            );
            assert_eq!(
                rcpt.certificate.runner_up, oracle_step.runner_up,
                "step {i} runner up"
            );
            assert_eq!(rcpt.certificate.tie_rule, TIE_RULE_LOWEST_CANDIDATE);
            assert_eq!(rcpt.certificate.admissible_rule, ADMISSIBLE_RULE_UNITS);
        }

        // Both linked chain verifiers agree and produce identical chain_root_digest.
        let report_cons = verify_certificate_chain_admitted(admission, &first_receipt, &receipts)
            .expect("consistency chain passes");
        let report_full = audit_certificate_chain_admitted(admission, &first_receipt, &receipts)
            .expect("full minimality chain passes");
        assert_eq!(report_cons.authority, CbcChainAuthority::ConsistencyOnly);
        assert_eq!(
            report_full.authority,
            CbcChainAuthority::FullMinimalityExhaustive
        );
        assert!(report_full.is_complete_lattice_chain);
        assert_eq!(report_full.verified_prefix, oracle_z);
        assert_eq!(report_full.chain_root_digest, contrib.certificate_chain_root);
        assert_eq!(report_cons.chain_root_digest, report_full.chain_root_digest);
        assert!(report_full.shares_crate_arithmetic_primitives);
    }
}

#[test]
fn cce_002_certified_budget_kat_one_under_exact_and_precedence() {
    let problem = CbcProblem::new(16, 4).unwrap();
    let est = CbcCertifiedAdmission::estimate_problem(problem).unwrap();
    assert!(est.certificate_work_units() > 0);
    assert!(est.certificate_memory_bytes() > 0);
    assert!(est.total_work_units() > est.construction_work_units());
    assert!(est.total_memory_bytes() > est.construction_memory_bytes());

    // Exact four-axis budget admits.
    let exact = CbcCertificateBudget::new(
        est.certificate_work_units(),
        est.certificate_memory_bytes(),
        est.total_work_units(),
        est.total_memory_bytes(),
    );
    let admitted = CbcCertifiedAdmission::admit(problem, exact).expect("exact budget admits");
    assert!(admitted.has_current_authority());

    // One-under certificate work refuses first.
    assert_eq!(
        CbcCertifiedAdmission::admit(
            problem,
            CbcCertificateBudget::new(
                est.certificate_work_units() - 1,
                0,
                0,
                0,
            ),
        ),
        Err(CbcCertifiedAdmissionError::CertificateWorkBudgetExceeded {
            required: est.certificate_work_units(),
            available: est.certificate_work_units() - 1,
        })
    );

    // One-under certificate memory refuses second.
    assert_eq!(
        CbcCertifiedAdmission::admit(
            problem,
            CbcCertificateBudget::new(
                est.certificate_work_units(),
                est.certificate_memory_bytes() - 1,
                0,
                0,
            ),
        ),
        Err(CbcCertifiedAdmissionError::CertificateMemoryBudgetExceeded {
            required: est.certificate_memory_bytes(),
            available: est.certificate_memory_bytes() - 1,
        })
    );

    // One-under total work refuses third.
    assert_eq!(
        CbcCertifiedAdmission::admit(
            problem,
            CbcCertificateBudget::new(
                est.certificate_work_units(),
                est.certificate_memory_bytes(),
                est.total_work_units() - 1,
                0,
            ),
        ),
        Err(CbcCertifiedAdmissionError::TotalWorkBudgetExceeded {
            required: est.total_work_units(),
            available: est.total_work_units() - 1,
        })
    );

    // One-under total memory refuses fourth.
    assert_eq!(
        CbcCertifiedAdmission::admit(
            problem,
            CbcCertificateBudget::new(
                est.certificate_work_units(),
                est.certificate_memory_bytes(),
                est.total_work_units(),
                est.total_memory_bytes() - 1,
            ),
        ),
        Err(CbcCertifiedAdmissionError::TotalMemoryBudgetExceeded {
            required: est.total_memory_bytes(),
            available: est.total_memory_bytes() - 1,
        })
    );

    // Checker budget G0 KATs: Consistency is strictly cheaper than FullMinimality.
    let mut exec = CbcCertifiedExecutor::new(admitted).unwrap();
    exec.run(&mut || CbcControl::Continue, CbcTileShape::new(4, 4).unwrap(), u128::MAX)
        .unwrap();
    let cert = &exec.certificates()[1];
    let est_cons =
        CbcCheckerAdmission::estimate_for(admitted, cert, CbcCheckerMode::Consistency).unwrap();
    let est_full =
        CbcCheckerAdmission::estimate_for(admitted, cert, CbcCheckerMode::FullMinimality).unwrap();
    assert!(
        est_cons.work_units() < est_full.work_units(),
        "consistency ({}) must be strictly cheaper than full minimality ({})",
        est_cons.work_units(),
        est_full.work_units()
    );
    assert!(est_cons.memory_bytes() < est_full.memory_bytes());

    // One-under checker work & memory refuse before any allocation/execution.
    assert_eq!(
        CbcCheckerAdmission::admit(
            admitted,
            cert,
            CbcCheckerMode::FullMinimality,
            CbcCheckerBudget::new(est_full.work_units() - 1, est_full.memory_bytes()),
        ),
        Err(CbcCheckerAdmissionError::WorkBudgetExceeded {
            required: est_full.work_units(),
            available: est_full.work_units() - 1,
        })
    );
    assert_eq!(
        CbcCheckerAdmission::admit(
            admitted,
            cert,
            CbcCheckerMode::FullMinimality,
            CbcCheckerBudget::new(est_full.work_units(), est_full.memory_bytes() - 1),
        ),
        Err(CbcCheckerAdmissionError::MemoryBudgetExceeded {
            required: est_full.memory_bytes(),
            available: est_full.memory_bytes() - 1,
        })
    );
}

#[test]
fn cce_003_g3_certified_vs_uncertified_tiles_splits_resume_and_fork_invariance() {
    let n = 12_u32;
    let dim = 4_usize;
    let uncertified = Lattice::try_cbc(n, dim, CbcBudget::UNBOUNDED).unwrap();
    let admission = admit_unbounded(n, dim);

    // 1. One-shot baseline with coarse tile (64, 64, 64).
    let mut base_exec = CbcCertifiedExecutor::new(admission).unwrap();
    assert_eq!(
        base_exec
            .run(
                &mut || CbcControl::Continue,
                CbcTileShape::with_limbs(64, 64, 64).unwrap(),
                u128::MAX,
            )
            .unwrap(),
        CbcRunStatus::Completed
    );
    let base_contrib = base_exec.certificate_contribution();
    let (base_lat, base_first, base_receipts) = base_exec.into_certified_result().unwrap();
    assert_eq!(base_lat.z, uncertified.z);
    let base_bytes: Vec<Vec<u8>> = base_receipts
        .iter()
        .map(CbcCertificateReceipt::to_canonical_le_bytes)
        .collect();

    // 2. Micro-tiled (1, 1, 1) with tight NeedAllowance-driven stepping.
    let mut micro_exec = CbcCertifiedExecutor::new(admission).unwrap();
    let micro_tile = CbcTileShape::with_limbs(1, 1, 1).unwrap();
    let mut next_allowance = 1_u128;
    let mut iters = 0_u32;
    loop {
        iters += 1;
        assert!(iters < 200_000, "micro stepping failed to converge");
        let (st, rcpt) = micro_exec
            .run_with_receipt(&mut || CbcControl::Continue, micro_tile, next_allowance)
            .unwrap();
        assert_eq!(
            rcpt.allowance_used + rcpt.allowance_remaining,
            rcpt.allowance_requested
        );
        assert_eq!(
            micro_exec.published_receipt_headers().len(),
            micro_exec.certificates().len(),
            "receipt headers must stay atomically synchronized at every boundary"
        );
        match st {
            CbcRunStatus::Completed => break,
            CbcRunStatus::NeedAllowance(_, min) => next_allowance = min,
            CbcRunStatus::AllowanceExhausted(_) => next_allowance = 1,
            CbcRunStatus::Cancelled(_) => panic!("unexpected cancel"),
        }
    }
    assert_eq!(micro_exec.certificate_contribution(), base_contrib);
    let (micro_lat, micro_first, micro_receipts) = micro_exec.into_certified_result().unwrap();
    assert_eq!(micro_lat.z, base_lat.z);
    assert_eq!(micro_first, base_first);
    assert_eq!(
        micro_receipts
            .iter()
            .map(CbcCertificateReceipt::to_canonical_le_bytes)
            .collect::<Vec<_>>(),
        base_bytes
    );

    // 3. Pause mid-run after certificate 0 -> canonical state round-trip -> fork into 2 -> resume both!
    let mut paused = CbcCertifiedExecutor::new(admission).unwrap();
    let mut steps = 0_u32;
    while paused.published_receipt_headers().is_empty() {
        steps += 1;
        assert!(steps < 50_000);
        let mut first = true;
        let _ = paused
            .run(
                &mut || {
                    if first {
                        first = false;
                        CbcControl::Continue
                    } else {
                        CbcControl::Cancel
                    }
                },
                CbcTileShape::new(2, 3).unwrap(),
                u128::MAX,
            )
            .unwrap();
    }
    assert_eq!(paused.published_receipt_headers().len(), 1);
    let base_adm = admission.base_admission();
    let mut auth = CbcContinuationAuthority::new_root(&base_adm).unwrap();
    let (snap, _) = paused
        .pause_state(&mut auth, None, &mut || CbcControl::Continue)
        .unwrap();
    let wire = snap.to_canonical_bytes().unwrap();
    let limits = CbcDecodeLimits::from_admission(&base_adm);
    let decoded =
        CbcState::from_canonical_bytes_checked(&wire, &limits, &mut || CbcControl::Continue)
            .unwrap();

    let remaining_exec = decoded.remaining_budget_authority;
    // Budget-partitioning fork: sum of child budgets cannot exceed remaining authority!
    assert!(
        auth.fork_state(
            &decoded,
            &base_adm,
            &[remaining_exec, 1],
            &mut || CbcControl::Continue,
        )
        .is_err(),
        "over-partitioning remaining budget across forks must fail closed"
    );
    let forks = auth
        .fork_state(
            &decoded,
            &base_adm,
            &[remaining_exec / 2, remaining_exec - remaining_exec / 2],
            &mut || CbcControl::Continue,
        )
        .unwrap();
    assert_eq!(forks.len(), 2);

    // Resume BOTH forks with different tile shapes and confirm byte-identical certified outputs!
    for ((fork_state, _), tile) in forks.into_iter().zip([
        CbcTileShape::new(1, 2).unwrap(),
        CbcTileShape::new(5, 7).unwrap(),
    ]) {
        let (mut resumed, _) = CbcCertifiedExecutor::resume_from_state(
            admission,
            fork_state,
            &mut auth,
            CbcCrossIsaPolicy::StrictSameTarget,
            true,
            &mut || CbcControl::Continue,
        )
        .unwrap();
        assert_eq!(resumed.published_receipt_headers().len(), 1);
        assert_eq!(
            resumed
                .run(&mut || CbcControl::Continue, tile, u128::MAX)
                .unwrap(),
            CbcRunStatus::Completed
        );
        assert_eq!(resumed.certificate_contribution(), base_contrib);
        let (lat, first, rcpts) = resumed.into_certified_result().unwrap();
        assert_eq!(lat.z, base_lat.z);
        assert_eq!(first, base_first);
        assert_eq!(
            rcpts
                .iter()
                .map(CbcCertificateReceipt::to_canonical_le_bytes)
                .collect::<Vec<_>>(),
            base_bytes
        );
    }
}

#[test]
fn cce_004_g4_atomic_publication_cancellation_no_lost_best_and_poll_panic_poison() {
    let admission = admit_unbounded(8, 3);
    let mut exec = CbcCertifiedExecutor::new(admission).unwrap();
    let tile = CbcTileShape::new(1, 1).unwrap();

    // 1. Entry cancellation precedes zero-allowance exhaustion and performs zero work.
    for allowance in [0_u128, 1, u128::MAX] {
        let (st, rcpt) = exec
            .run_with_receipt(&mut || CbcControl::Cancel, tile, allowance)
            .unwrap();
        assert_eq!(st, CbcRunStatus::Cancelled(CbcBoundary::Entry));
        assert_eq!(rcpt.allowance_used, 0);
        assert_eq!(rcpt.allowance_remaining, allowance);
        assert_eq!(exec.total_work_spent(), 0);
    }

    // Zero allowance without cancel exhausts at Entry.
    let (st, rcpt) = exec
        .run_with_receipt(&mut || CbcControl::Continue, tile, 0)
        .unwrap();
    assert_eq!(st, CbcRunStatus::AllowanceExhausted(CbcBoundary::Entry));
    assert_eq!(rcpt.allowance_used, 0);
    assert_eq!(rcpt.allowance_remaining, 0);

    // 2. Step until right before certificate 0 publication (probe NeedAllowance at CandidateBlock).
    let cert_min;
    let mut guard = 0_u32;
    loop {
        guard += 1;
        assert!(guard < 50_000);
        let (st, _) = exec
            .run_with_receipt(&mut || CbcControl::Continue, tile, 1)
            .unwrap();
        match st {
            CbcRunStatus::NeedAllowance(CbcBoundary::CandidateBlock, min) => {
                // Distinguish certificate emission from candidate control by checking prefix/certs.
                let before_work = exec.total_work_spent();
                let before_certs = exec.certificates().len();
                let before_headers = exec.published_receipt_headers().len();
                // Try min - 1 first: MUST refuse NeedAllowance with ZERO partial publication!
                let (st_short, rcpt_short) = exec
                    .run_with_receipt(&mut || CbcControl::Continue, tile, min - 1)
                    .unwrap();
                assert_eq!(
                    st_short,
                    CbcRunStatus::NeedAllowance(CbcBoundary::CandidateBlock, min)
                );
                assert_eq!(rcpt_short.allowance_used, 0);
                assert_eq!(rcpt_short.allowance_remaining, min - 1);
                assert_eq!(exec.total_work_spent(), before_work);
                assert_eq!(exec.certificates().len(), before_certs);
                assert_eq!(exec.published_receipt_headers().len(), before_headers);

                // Now grant exact `min`: atomically advances.
                let (st_exact, rcpt_exact) = exec
                    .run_with_receipt(&mut || CbcControl::Continue, tile, min)
                    .unwrap();
                assert_eq!(rcpt_exact.allowance_used, min);
                assert_eq!(rcpt_exact.allowance_remaining, 0);
                assert_eq!(
                    exec.published_receipt_headers().len(),
                    exec.certificates().len()
                );
                if exec.published_receipt_headers().len() == 1 {
                    cert_min = min;
                    assert_eq!(st_exact, CbcRunStatus::AllowanceExhausted(CbcBoundary::CandidateBlock));
                    break;
                }
            }
            CbcRunStatus::NeedAllowance(_, min) => {
                exec.run(&mut || CbcControl::Continue, tile, min).unwrap();
            }
            CbcRunStatus::AllowanceExhausted(_) => {}
            CbcRunStatus::Completed => panic!("should have observed certificate emission"),
            CbcRunStatus::Cancelled(_) => panic!("unexpected cancel"),
        }
    }
    assert!(
        cert_min > CBC_RECEIPT_PUBLICATION_WORK_UNITS,
        "atomic publication allowance includes both inner cert units and receipt units"
    );

    // Finish cleanly and verify against golden.
    assert_eq!(
        exec.run(&mut || CbcControl::Continue, tile, u128::MAX)
            .unwrap(),
        CbcRunStatus::Completed
    );
    assert_eq!(exec.total_work_spent(), admission.estimate().total_work_units());

    // 3. Panicking entry and drain polls poison terminally and never publish partial lattice.
    let mut poisoned_entry = CbcCertifiedExecutor::new(admission).unwrap();
    let err = poisoned_entry
        .run(&mut || panic!("certified entry poll boom"), tile, 100)
        .expect_err("entry panic must be contained");
    assert_eq!(
        err,
        CbcCertifiedExecError::Exec(CbcExecError::Poisoned {
            reason: "certified entry poll boom",
        })
    );
    assert!(poisoned_entry.is_poisoned());
    assert!(matches!(
        poisoned_entry.into_certified_result(),
        Err(CbcCertifiedExecError::Exec(CbcExecError::Poisoned {
            reason: "certified entry poll boom",
        }))
    ));

    let mut poisoned_drain = CbcCertifiedExecutor::new(admission).unwrap();
    let mut n_calls = 0_u32;
    let err = poisoned_drain
        .run(
            &mut || {
                n_calls += 1;
                if n_calls == 2 {
                    panic!("certified drain poll boom");
                }
                CbcControl::Continue
            },
            tile,
            u128::MAX,
        )
        .expect_err("drain panic must be contained");
    assert_eq!(
        err,
        CbcCertifiedExecError::Exec(CbcExecError::Poisoned {
            reason: "certified drain poll boom",
        })
    );
    assert!(poisoned_drain.is_poisoned());
}

#[test]
fn cce_005_linked_chain_audit_and_exhaustive_mutation_tamper_battery() {
    let admission = admit_unbounded(16, 4);
    let mut exec = CbcCertifiedExecutor::new(admission).unwrap();
    exec.run(
        &mut || CbcControl::Continue,
        CbcTileShape::new(4, 4).unwrap(),
        u128::MAX,
    )
    .unwrap();
    let (_, first, receipts) = exec.into_certified_result().unwrap();
    assert_eq!(receipts.len(), 3);
    audit_certificate_chain_admitted(admission, &first, &receipts).expect("baseline passes");

    // 1. Mutate every field of CbcFirstComponentTheoremReceipt.
    {
        let mut t = first;
        t.theorem_version += 1;
        assert!(matches!(
            audit_certificate_chain_admitted(admission, &t, &receipts),
            Err(CbcCertError::ReceiptIntegrityMismatch { .. })
        ));
    }
    {
        let mut t = first;
        t.chosen_component = 3;
        assert!(matches!(
            audit_certificate_chain_admitted(admission, &t, &receipts),
            Err(CbcCertError::FirstComponentTheoremViolation { .. })
        ));
    }
    {
        let mut t = first;
        t.common_numerator_sum ^= 1;
        assert!(matches!(
            audit_certificate_chain_admitted(admission, &t, &receipts),
            Err(CbcCertError::ReceiptIntegrityMismatch { .. })
        ));
    }
    {
        let mut t = first;
        t.receipt_digest[0] ^= 0x80;
        assert!(matches!(
            audit_certificate_chain_admitted(admission, &t, &receipts),
            Err(CbcCertError::ReceiptIntegrityMismatch { .. })
        ));
    }

    // 2. Mutate every header identity field of receipt[1].
    let header_mutators: &[(&str, fn(&mut CbcCertificateReceipt))] = &[
        ("certified_schema_version", |r| {
            r.header.certified_schema_version += 1
        }),
        ("certificate_schema_version", |r| {
            r.header.certificate_schema_version += 1
        }),
        ("executor_schema_version", |r| {
            r.header.executor_schema_version += 1
        }),
        ("theorem_version", |r| r.header.theorem_version += 1),
        ("sequence_index", |r| r.header.sequence_index += 1),
        ("parent_receipt_digest", |r| {
            r.header.parent_receipt_digest[0] ^= 1
        }),
        ("prefix_root_digest", |r| {
            r.header.prefix_root_digest[0] ^= 1
        }),
        ("schedule_digest", |r| r.header.schedule_digest[0] ^= 1),
        ("certified_admission_digest", |r| {
            r.header.certified_admission_digest[0] ^= 1
        }),
        ("certificate_payload_digest", |r| {
            r.header.certificate_payload_digest[0] ^= 1
        }),
        ("receipt_digest", |r| r.header.receipt_digest[0] ^= 1),
    ];
    for &(label, mutate) in header_mutators {
        let mut bad = receipts.clone();
        mutate(&mut bad[1]);
        assert!(
            audit_certificate_chain_admitted(admission, &first, &bad).is_err(),
            "mutating {label} must fail closed"
        );
    }

    // 3. Disconnected / reordered chain history (dropping receipt[0] so receipt[1] sits at index 0).
    let truncated_head = vec![receipts[1].clone()];
    assert!(
        matches!(
            audit_certificate_chain_admitted(admission, &first, &truncated_head),
            Err(CbcCertError::ChainLinkMismatch { index: 0, .. })
        ),
        "disconnected later certificate must be refused by linked chain audit"
    );

    // Swapping two receipts breaks order & parent linkage.
    let swapped = vec![receipts[1].clone(), receipts[0].clone(), receipts[2].clone()];
    assert!(matches!(
        audit_certificate_chain_admitted(admission, &first, &swapped),
        Err(CbcCertError::ChainLinkMismatch { index: 0, .. })
    ));

    // Foreign admission (same n, different budget ceiling -> different certified_admission_digest).
    let exact_budget = CbcCertificateBudget::new(
        admission.estimate().certificate_work_units(),
        admission.estimate().certificate_memory_bytes(),
        admission.estimate().total_work_units(),
        admission.estimate().total_memory_bytes(),
    );
    let other_admission = CbcCertifiedAdmission::admit(admission.problem(), exact_budget).unwrap();
    assert_eq!(
        audit_certificate_chain_admitted(other_admission, &first, &receipts),
        Err(CbcCertError::ReceiptIntegrityMismatch {
            field: "certified_admission_digest",
        })
    );

    // 4. Dropped tie-class member: honest consistency passes declared claim, full minimality rejects!
    let mut dropped_tie = receipts[0].certificate.clone();
    assert!(dropped_tie.tie_class.len() >= 2);
    dropped_tie.tie_class.pop();
    let cons_adm = CbcCheckerAdmission::admit(
        admission,
        &dropped_tie,
        CbcCheckerMode::Consistency,
        CbcCheckerBudget::UNBOUNDED,
    )
    .unwrap();
    let full_adm = CbcCheckerAdmission::admit(
        admission,
        &dropped_tie,
        CbcCheckerMode::FullMinimality,
        CbcCheckerBudget::UNBOUNDED,
    )
    .unwrap();
    let cons_rcpt = CbcCheckerRunner::new(cons_adm, &dropped_tie)
        .unwrap()
        .run(&mut || CbcControl::Continue, CbcTileShape::new(2, 2).unwrap(), u128::MAX)
        .unwrap();
    let full_rcpt = CbcCheckerRunner::new(full_adm, &dropped_tie)
        .unwrap()
        .run(&mut || CbcControl::Continue, CbcTileShape::new(2, 2).unwrap(), u128::MAX)
        .unwrap();
    assert_eq!(cons_rcpt.outcome, CbcCheckerOutcome::Verified);
    assert_eq!(
        full_rcpt.outcome,
        CbcCheckerOutcome::Rejected(CbcCertError::TieClassIncomplete)
    );
}

#[test]
fn cce_006_metered_resumable_forkable_checker_g0_g3_g4_g5() {
    let admission = admit_unbounded(16, 4);
    let mut exec = CbcCertifiedExecutor::new(admission).unwrap();
    exec.run(
        &mut || CbcControl::Continue,
        CbcTileShape::new(4, 4).unwrap(),
        u128::MAX,
    )
    .unwrap();
    let (_, _, receipts) = exec.into_certified_result().unwrap();
    let cert = &receipts[2].certificate;

    for mode in [CbcCheckerMode::Consistency, CbcCheckerMode::FullMinimality] {
        let est = CbcCheckerAdmission::estimate_for(admission, cert, mode).unwrap();
        let exact_budget = CbcCheckerBudget::new(est.work_units(), est.memory_bytes());
        let chk_adm = CbcCheckerAdmission::admit(admission, cert, mode, exact_budget).unwrap();
        assert!(chk_adm.has_current_authority());

        // Certificate swap after admission MUST refuse!
        assert_eq!(
            CbcCheckerRunner::new(chk_adm, &receipts[0].certificate).err(),
            Some(CbcCheckerError::AdmissionMismatch)
        );

        // 1. One-shot exact allowance run.
        let mut oneshot = CbcCheckerRunner::new(chk_adm, cert).unwrap();
        let oneshot_rcpt = oneshot
            .run(
                &mut || CbcControl::Continue,
                CbcTileShape::new(16, 16).unwrap(),
                est.work_units(),
            )
            .unwrap();
        assert_eq!(oneshot_rcpt.outcome, CbcCheckerOutcome::Verified);
        assert_eq!(oneshot_rcpt.work_spent, est.work_units());
        assert_eq!(oneshot_rcpt.call_work_used, est.work_units());
        assert_eq!(oneshot_rcpt.call_allowance_remaining, 0);
        assert!(oneshot_rcpt.shares_crate_arithmetic_primitives);
        oneshot_rcpt.verify_integrity().unwrap();

        // AlreadyComplete on second run.
        assert_eq!(
            oneshot.run(&mut || CbcControl::Continue, CbcTileShape::new(1, 1).unwrap(), 100),
            Err(CbcCheckerError::AlreadyComplete)
        );

        // Tamper receipt digest detection.
        let mut tampered_rcpt = oneshot_rcpt.clone();
        tampered_rcpt.work_spent ^= 1;
        assert!(tampered_rcpt.verify_integrity().is_err());

        // 2. Entry cancel + zero allowance + sliced resume + mid-run fork invariance!
        let mut stepped = CbcCheckerRunner::new(chk_adm, cert).unwrap();
        let tile_small = CbcTileShape::new(1, 3).unwrap();
        let r_cancel = stepped
            .run(&mut || CbcControl::Cancel, tile_small, 0)
            .unwrap();
        assert_eq!(
            r_cancel.outcome,
            CbcCheckerOutcome::Unknown(CbcCheckerUnknownReason::Cancelled)
        );
        assert_eq!(r_cancel.work_spent, 0);

        let r_zero = stepped
            .run(&mut || CbcControl::Continue, tile_small, 0)
            .unwrap();
        assert_eq!(
            r_zero.outcome,
            CbcCheckerOutcome::Unknown(CbcCheckerUnknownReason::AllowanceExhausted)
        );

        // Advance halfway, then fork!
        let half = est.work_units() / 2;
        let r_half = stepped
            .run(&mut || CbcControl::Continue, tile_small, half)
            .unwrap();
        assert!(matches!(r_half.outcome, CbcCheckerOutcome::Unknown(_)));
        assert!(!stepped.is_complete());

        let mut forked = stepped.fork().unwrap();

        // Finish original with NeedAllowance-driven stepping (1 unit at a time).
        let mut allow = 1_u128;
        let orig_final = loop {
            let r = stepped
                .run(&mut || CbcControl::Continue, tile_small, allow)
                .unwrap();
            r.verify_integrity().unwrap();
            match r.outcome {
                CbcCheckerOutcome::Verified => break r,
                CbcCheckerOutcome::Unknown(CbcCheckerUnknownReason::NeedAllowance { minimum }) => {
                    allow = minimum;
                }
                CbcCheckerOutcome::Unknown(_) => allow = 1,
                CbcCheckerOutcome::Rejected(e) => panic!("unexpected rejection: {e:?}"),
            }
        };
        assert_eq!(orig_final.work_spent, est.work_units());

        // Finish fork in one shot with remaining exact work.
        let rem_work = est.work_units() - forked.work_spent();
        let fork_final = forked
            .run(
                &mut || CbcControl::Continue,
                CbcTileShape::new(8, 8).unwrap(),
                rem_work,
            )
            .unwrap();
        assert_eq!(fork_final.outcome, CbcCheckerOutcome::Verified);
        assert_eq!(fork_final.work_spent, est.work_units());

        // Verify deterministic G5 canonical receipt bytes across identical invocations.
        let mut repeat = CbcCheckerRunner::new(chk_adm, cert).unwrap();
        let repeat_rcpt = repeat
            .run(
                &mut || CbcControl::Continue,
                CbcTileShape::new(1, 1).unwrap(),
                est.work_units(),
            )
            .unwrap();
        assert_eq!(
            repeat_rcpt.to_canonical_le_bytes(),
            oneshot_rcpt.to_canonical_le_bytes(),
            "G5 canonical checker receipt bytes must be tile-invariant"
        );

        // Panicking checker poll transitions into terminal Poisoned.
        let mut p_runner = CbcCheckerRunner::new(chk_adm, cert).unwrap();
        let p_err = p_runner
            .run(&mut || panic!("checker poll fault"), tile_small, 100)
            .expect_err("panicking poll must poison checker");
        assert_eq!(
            p_err,
            CbcCheckerError::Poisoned {
                reason: "checker poll fault",
            }
        );
        assert!(p_runner.is_poisoned());
    }
}

#[test]
fn cce_007_fallible_storage_injection_on_certified_executor_and_checker() {
    let _guard = alloc_lock();
    let admission = admit_unbounded(8, 3);
    let tile = CbcTileShape::new(2, 2).unwrap();

    // Golden reference run.
    let mut golden_exec = CbcCertifiedExecutor::new(admission).unwrap();
    golden_exec
        .run(&mut || CbcControl::Continue, tile, u128::MAX)
        .unwrap();
    let golden_contrib = golden_exec.certificate_contribution();
    let (golden_lat, _, golden_receipts) = golden_exec.into_certified_result().unwrap();

    // 0. Prove CbcCertifiedAdmission::admit and has_current_authority perform ZERO heap allocations!
    let allocs_adm_before = thread_allocs();
    let fresh_adm = CbcCertifiedAdmission::admit(
        CbcProblem::new(8, 3).unwrap(),
        CbcCertificateBudget::UNBOUNDED,
    )
    .unwrap();
    assert!(fresh_adm.has_current_authority());
    assert_eq!(
        thread_allocs(),
        allocs_adm_before,
        "CbcCertifiedAdmission::admit and has_current_authority must perform ZERO heap allocations"
    );

    // 1. Inject single-shot allocation failure into CbcCertifiedExecutor::new (first alloc = receipt_headers).
    arm_next_alloc_failure();
    let res_new = CbcCertifiedExecutor::new(admission);
    let _ = disarm_alloc_failure();
    let err = res_new
        .err()
        .expect("injected failure must surface as typed error");
    assert_eq!(
        err,
        CbcCertifiedExecError::ReceiptStorageDenied {
            requested: 2,
            admitted: 2,
        }
    );

    // 2. Inject allocation failure mid-run on CbcCertifiedExecutor across scan & certificate emission,
    // verify best/state preserved and atomic retry reaches golden bit-for-bit!
    let mut exec = CbcCertifiedExecutor::new(admission).unwrap();
    let single = CbcTileShape::new(1, 1).unwrap();
    let mut guard_steps = 0_u32;
    let mut saw_scan_storage_refusal = false;
    let saw_cert_emission_storage_refusal;
    loop {
        guard_steps += 1;
        assert!(guard_steps < 20_000);
        let (st, _) = exec
            .run_with_receipt(&mut || CbcControl::Continue, single, 1)
            .unwrap();
        match st {
            CbcRunStatus::NeedAllowance(CbcBoundary::CandidateBlock, min) => {
                // Non-coprime candidates perform 0 allocations; coprime candidates and finish_scan
                // allocate fallibly. Always disarm before asserting!
                arm_next_alloc_failure();
                let res = exec.run_with_receipt(&mut || CbcControl::Continue, single, min);
                let still_armed = disarm_alloc_failure();
                assert_eq!(
                    exec.published_receipt_headers().len(),
                    exec.certificates().len()
                );
                if !still_armed {
                    assert!(
                        matches!(res, Err(CbcCertifiedExecError::Exec(CbcExecError::Storage(_)))),
                        "expected typed storage refusal when allocation failed, got {res:?}"
                    );
                    // Retry with the exact same `min` now succeeds cleanly!
                    let certs_before = exec.published_receipt_headers().len();
                    exec.run(&mut || CbcControl::Continue, single, min).unwrap();
                    if exec.published_receipt_headers().len() > certs_before {
                        saw_cert_emission_storage_refusal = true;
                        break;
                    }
                    saw_scan_storage_refusal = true;
                } else {
                    // Non-coprime candidate skipped with 0 allocations; step already succeeded.
                    assert!(res.is_ok(), "non-allocating step should succeed, got {res:?}");
                }
            }
            CbcRunStatus::NeedAllowance(_, min) => {
                exec.run(&mut || CbcControl::Continue, single, min).unwrap();
            }
            CbcRunStatus::AllowanceExhausted(_) => {}
            _ => panic!("unexpected status {st:?}"),
        }
    }
    assert!(saw_scan_storage_refusal, "must exercise scan-phase storage refusal");
    assert!(
        saw_cert_emission_storage_refusal,
        "must exercise finish_scan certificate allocation refusal without losing best"
    );
    exec.run(&mut || CbcControl::Continue, tile, u128::MAX)
        .unwrap();
    assert_eq!(exec.certificate_contribution(), golden_contrib);
    let (lat, _, rcpts) = exec.into_certified_result().unwrap();
    assert_eq!(lat.z, golden_lat.z);
    assert_eq!(rcpts, golden_receipts);

    // 3. Prove CbcCheckerAdmission::admit performs ZERO heap allocations,
    // inject allocation failure into CbcCheckerRunner::new and ::fork,
    // and prove ZERO heap allocations during ::run!
    let cert = &golden_receipts[1].certificate;
    let allocs_chk_adm_before = thread_allocs();
    let chk_adm = CbcCheckerAdmission::admit(
        admission,
        cert,
        CbcCheckerMode::FullMinimality,
        CbcCheckerBudget::UNBOUNDED,
    )
    .unwrap();
    assert!(chk_adm.has_current_authority());
    assert_eq!(
        thread_allocs(),
        allocs_chk_adm_before,
        "CbcCheckerAdmission::admit and has_current_authority must perform ZERO heap allocations"
    );
    arm_next_alloc_failure();
    let res_chk_new = CbcCheckerRunner::new(chk_adm, cert);
    let _ = disarm_alloc_failure();
    assert!(matches!(
        res_chk_new,
        Err(CbcCheckerError::AllocationDenied { .. })
    ));

    let mut runner = CbcCheckerRunner::new(chk_adm, cert).unwrap();
    arm_next_alloc_failure();
    let res_chk_fork = runner.fork();
    let _ = disarm_alloc_failure();
    assert!(matches!(
        res_chk_fork,
        Err(CbcCheckerError::AllocationDenied { .. })
    ));

    // Prove ZERO heap allocations during full exhaustive CbcCheckerRunner::run!
    let allocs_before = thread_allocs();
    let rcpt = runner
        .run(
            &mut || CbcControl::Continue,
            CbcTileShape::new(2, 3).unwrap(),
            u128::MAX,
        )
        .unwrap();
    let allocs_after = thread_allocs();
    assert_eq!(
        allocs_after, allocs_before,
        "CbcCheckerRunner::run must perform ZERO heap allocations after pre-reservation"
    );
    assert_eq!(rcpt.outcome, CbcCheckerOutcome::Verified);
    assert_eq!(rcpt.work_spent, chk_adm.estimate().work_units());
}

#[test]
fn cce_008_dim1_zero_certificate_margin_and_canonical_receipt_wire_verification() {
    // 1. dim == 1 has zero scanned prefixes and zero marginal certificate cost.
    let p1 = CbcProblem::new(11, 1).unwrap();
    let est1 = CbcCertifiedAdmission::estimate_problem(p1).unwrap();
    assert_eq!(est1.scanned_prefixes(), 0);
    assert_eq!(est1.certificate_work_units(), 0);
    assert_eq!(est1.certificate_memory_bytes(), 0);
    let adm1 = CbcCertifiedAdmission::admit(
        p1,
        CbcCertificateBudget::new(
            0,
            0,
            est1.construction_work_units(),
            est1.construction_memory_bytes(),
        ),
    )
    .unwrap();
    let mut exec1 = CbcCertifiedExecutor::new(adm1).unwrap();
    assert_eq!(
        exec1
            .run(
                &mut || CbcControl::Continue,
                CbcTileShape::new(1, 2).unwrap(),
                est1.total_work_units(),
            )
            .unwrap(),
        CbcRunStatus::Completed
    );
    let (lat1, first1, rcpts1) = exec1.into_certified_result().unwrap();
    assert_eq!(lat1.z, vec![1]);
    assert!(rcpts1.is_empty());
    let rep1 = audit_certificate_chain_admitted(adm1, &first1, &rcpts1).unwrap();
    assert!(rep1.is_complete_lattice_chain);
    assert_eq!(rep1.chain_root_digest, first1.receipt_digest);

    // 2. Canonical wire verification for CbcCertificateReceipt and CbcCheckerReceipt
    // (Verified, Rejected, and Unknown outcomes), zero allocations, and single-byte tamper detection.
    let adm = admit_unbounded(8, 3);
    let mut exec = CbcCertifiedExecutor::new(adm).unwrap();
    exec.run(
        &mut || CbcControl::Continue,
        CbcTileShape::new(2, 2).unwrap(),
        u128::MAX,
    )
    .unwrap();
    let (_, _, rcpts) = exec.into_certified_result().unwrap();
    let rcpt = &rcpts[1];
    let rcpt_bytes = rcpt.to_canonical_le_bytes();

    let allocs_before = thread_allocs();
    let verified_rcpt_digest = CbcCertificateReceipt::verify_canonical_le_bytes(&rcpt_bytes)
        .expect("authentic certificate receipt bytes must verify");
    assert_eq!(
        thread_allocs(),
        allocs_before,
        "verify_canonical_le_bytes on CbcCertificateReceipt must perform zero allocations"
    );
    assert_eq!(verified_rcpt_digest, rcpt.header.receipt_digest);

    // Every single-byte flip, truncation, and trailing byte must fail closed.
    for idx in 0..rcpt_bytes.len() {
        let mut tampered = rcpt_bytes.clone();
        tampered[idx] ^= 0x01;
        assert!(
            CbcCertificateReceipt::verify_canonical_le_bytes(&tampered).is_err(),
            "certificate receipt byte flip at offset {idx} must be rejected"
        );
    }
    assert!(CbcCertificateReceipt::verify_canonical_le_bytes(&rcpt_bytes[..rcpt_bytes.len() - 1]).is_err());
    let mut with_tail = rcpt_bytes.clone();
    with_tail.push(0);
    assert!(CbcCertificateReceipt::verify_canonical_le_bytes(&with_tail).is_err());

    // Checker receipt wire verification across Verified, Unknown(Cancelled), and Rejected outcomes.
    let chk_adm = CbcCheckerAdmission::admit(
        adm,
        &rcpt.certificate,
        CbcCheckerMode::FullMinimality,
        CbcCheckerBudget::UNBOUNDED,
    )
    .unwrap();
    let mut runner = CbcCheckerRunner::new(chk_adm, &rcpt.certificate).unwrap();
    let unknown_rcpt = runner
        .run(&mut || CbcControl::Cancel, CbcTileShape::new(2, 2).unwrap(), 10)
        .unwrap();
    let verified_rcpt = runner
        .run(&mut || CbcControl::Continue, CbcTileShape::new(2, 2).unwrap(), u128::MAX)
        .unwrap();

    let mut bad_cert = rcpt.certificate.clone();
    bad_cert.winning_score_limbs[0] ^= 1;
    let bad_chk_adm = CbcCheckerAdmission::admit(
        adm,
        &bad_cert,
        CbcCheckerMode::FullMinimality,
        CbcCheckerBudget::UNBOUNDED,
    )
    .unwrap();
    let mut bad_runner = CbcCheckerRunner::new(bad_chk_adm, &bad_cert).unwrap();
    let rejected_rcpt = bad_runner
        .run(&mut || CbcControl::Continue, CbcTileShape::new(2, 2).unwrap(), u128::MAX)
        .unwrap();
    assert!(matches!(rejected_rcpt.outcome, CbcCheckerOutcome::Rejected(_)));

    for sample in [&unknown_rcpt, &verified_rcpt, &rejected_rcpt] {
        let bytes = sample.to_canonical_le_bytes();
        let before = thread_allocs();
        let digest = CbcCheckerReceipt::verify_canonical_le_bytes(&bytes)
            .expect("authentic checker receipt bytes must verify");
        assert_eq!(
            thread_allocs(),
            before,
            "verify_canonical_le_bytes on CbcCheckerReceipt must perform zero allocations"
        );
        assert_eq!(digest, sample.receipt_digest);
        for idx in 0..bytes.len() {
            let mut tampered = bytes.clone();
            tampered[idx] ^= 0x01;
            assert!(
                CbcCheckerReceipt::verify_canonical_le_bytes(&tampered).is_err(),
                "checker receipt byte flip at offset {idx} must be rejected"
            );
        }
        assert!(CbcCheckerReceipt::verify_canonical_le_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut with_tail = bytes.clone();
        with_tail.push(0);
        assert!(CbcCheckerReceipt::verify_canonical_le_bytes(&with_tail).is_err());
    }
}
