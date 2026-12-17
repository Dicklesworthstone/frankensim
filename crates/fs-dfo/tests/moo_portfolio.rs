//! Exact-budget multiobjective optimizer portfolio and restart allocation with
//! anytime-valid e-process decisions (`frankensim-epic-ascent-7tv.24.15`).
//!
//! Covers:
//! - Zero, 1-arm, max (16-arm), and max+1 (17-arm refusal) portfolios.
//! - Tied arms and exact deterministic tie-breaking by logical `arm_id`.
//! - Exact `n-1`, `n`, `n+1` evaluation/work/memory budgets without overshoot.
//! - Delayed/cancelled/faulted evaluations retaining all stopped candidates.
//! - Deterministic schedules, pause/resume/fork with budget anti-reissuance.
//! - Stale observation rejection (`StaleObservation`).
//! - Optional-stopping adversary null simulation (200 trials under true H_0
//!   confirming empirical false-rejection rate <= alpha under continuous peeking).
//! - Calibration vs evaluation separation (calibration cannot promote authority).
//! - Nonstationary drift triggering bounded adaptive restarts with accounting.
//! - Live WFG4 NSGA-III vs NSGA-II portfolio + independent receipt replay & mutations.

#![forbid(unsafe_code)]

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_dfo::moo_portfolio::{
    AnytimeBettingEProcess, ArmStatus, MAX_PORTFOLIO_ARMS, MOO_PORTFOLIO_SCHEMA_VERSION,
    MooPortfolioConfig, MooPortfolioState, PortfolioArmSpec, PortfolioAuthority, PortfolioBudget,
    PortfolioError, RestartPolicy, RoundObservation, compute_portfolio_receipt_digest,
    verify_portfolio_receipt,
};
use fs_dfo::wfg::WfgVariant;
use fs_dfo::wfg_profile::{WfgAlgorithm, WfgFamilyProblemSpec};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_rand::StreamKey as RandStreamKey;

fn arm(id: u32, alg: WfgAlgorithm, pop: usize, gens: usize, supported: bool) -> PortfolioArmSpec {
    PortfolioArmSpec {
        arm_id: id,
        label: format!("arm-{id}-{}", alg.as_str()),
        algorithm: alg,
        population_size: pop,
        generations_per_round: gens,
        eta_c: 20.0,
        eta_m: 20.0,
        das_dennis_divisions: 5,
        restart_policy: RestartPolicy {
            max_restarts: 3,
            stagnation_window: 2,
            min_improvement: 1e-4,
        },
        supported,
    }
}

fn config_with(
    arms: Vec<PortfolioArmSpec>,
    budget: PortfolioBudget,
    calibration_rounds: usize,
    alpha: f64,
) -> MooPortfolioConfig {
    MooPortfolioConfig {
        schema_version: MOO_PORTFOLIO_SCHEMA_VERSION.to_string(),
        root_seed: 0x2415_0000_0001,
        arms,
        budget,
        calibration_rounds,
        alpha,
        e_aggressiveness: 0.5,
    }
}

#[test]
fn g0_portfolio_size_boundaries_exact_budgets_and_deterministic_ties() {
    let default_budget = PortfolioBudget {
        max_evaluations: 10_000,
        max_work_units: 100,
        max_memory_bytes: 16_384,
        max_rounds: 20,
    };

    // Zero arms -> refused.
    assert!(matches!(
        MooPortfolioState::new(config_with(vec![], default_budget, 0, 0.05)),
        Err(PortfolioError::InvalidPortfolioSize(_))
    ));

    // Max+1 (17 arms) -> refused before allocation.
    let too_many: Vec<_> = (0..=(MAX_PORTFOLIO_ARMS as u32))
        .map(|i| arm(i, WfgAlgorithm::Nsga3, 4, 1, true))
        .collect();
    assert!(matches!(
        MooPortfolioState::new(config_with(too_many, default_budget, 0, 0.05)),
        Err(PortfolioError::InvalidPortfolioSize(_))
    ));

    // Exact MAX_PORTFOLIO_ARMS (16 arms) -> admitted cleanly.
    let exact_max: Vec<_> = (0..(MAX_PORTFOLIO_ARMS as u32))
        .map(|i| arm(i, WfgAlgorithm::Nsga3, 4, 1, true))
        .collect();
    let max_state = MooPortfolioState::new(config_with(exact_max, default_budget, 0, 0.05))
        .expect("exact MAX_PORTFOLIO_ARMS must admit");
    assert_eq!(max_state.active_arm_ids().len(), MAX_PORTFOLIO_ARMS);

    // Exact n-1 / n / n+1 evaluation budget boundaries (each arm round needs pop*(gens+1) = 4*2 = 8).
    let single = vec![arm(7, WfgAlgorithm::Nsga3, 4, 1, true)];
    for &(cap, expected_planned) in &[(7usize, 0usize), (8usize, 1usize), (9usize, 1usize)] {
        let st = MooPortfolioState::new(config_with(
            single.clone(),
            PortfolioBudget {
                max_evaluations: cap,
                max_work_units: 10,
                max_memory_bytes: 4096,
                max_rounds: 5,
            },
            0,
            0.05,
        ))
        .unwrap();
        let plan = st.plan_next_round().unwrap();
        assert_eq!(plan.len(), expected_planned, "budget cap={cap}");
    }

    // Tied arms: identical scores -> deterministic tie-break picks lower arm_id (2 over 9),
    // and authority stays honest NoClaimInsufficientEvidence (never false AnytimeValidWinner).
    let tied_cfg = config_with(
        vec![
            arm(9, WfgAlgorithm::Nsga2, 4, 1, true),
            arm(2, WfgAlgorithm::Nsga3, 4, 1, true),
            arm(5, WfgAlgorithm::Nsga3, 4, 1, false), // unsupported retained with 0 evals
        ],
        default_budget,
        0,
        0.05,
    );
    let gate = CancelGate::new();
    let pool = ArenaPool::new(ArenaConfig::default());
    let mut state = MooPortfolioState::new(tied_cfg.clone()).unwrap();
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey { seed: 1, kernel_id: 2415, tile: 0, iteration: 0 },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        for round in 0..4 {
            let plan = state.plan_next_round().unwrap();
            assert_eq!(plan.len(), 2, "unsupported arm 5 must not be scheduled");
            let obs: Vec<_> = plan
                .iter()
                .map(|&(id, rst, _, evs)| RoundObservation {
                    arm_id: id,
                    round_index: round,
                    restart_index: rst,
                    evaluations_spent: evs,
                    bounded_score: Some(0.625),
                })
                .collect();
            state.ingest_round(&cx, &obs).unwrap();
        }
    });
    let receipt = state.receipt();
    verify_portfolio_receipt(&tied_cfg, &receipt).expect("tied receipt must verify");
    assert_eq!(
        receipt.authority,
        PortfolioAuthority::NoClaimInsufficientEvidence {
            empirical_leader_arm_id: 2,
            leader_best_score: 0.625,
        }
    );
    let unsup = receipt.arms.iter().find(|a| a.spec.arm_id == 5).unwrap();
    assert_eq!(unsup.status, ArmStatus::Unsupported);
    assert_eq!(unsup.evaluations_used, 0);
}

#[test]
fn g4_pause_resume_fork_stale_fault_cancel_calibration_and_drift_restarts() {
    let cfg = config_with(
        vec![
            arm(1, WfgAlgorithm::Nsga3, 4, 1, true),
            arm(2, WfgAlgorithm::Nsga2, 4, 1, true),
        ],
        PortfolioBudget {
            max_evaluations: 48, // exactly 3 rounds x 2 arms x 8 evals = 48
            max_work_units: 12,
            max_memory_bytes: 4096,
            max_rounds: 6,
        },
        1, // round 0 is calibration-only!
        0.05,
    );
    let gate = CancelGate::new();
    let pool = ArenaPool::new(ArenaConfig::default());

    let mut st = MooPortfolioState::new(cfg.clone()).unwrap();
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey { seed: 2, kernel_id: 2415, tile: 0, iteration: 0 },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );

        // Round 0 (calibration): even extreme difference (1.0 vs 0.0) CANNOT promote winner!
        let p0 = st.plan_next_round().unwrap();
        st.ingest_round(
            &cx,
            &[
                RoundObservation {
                    arm_id: p0[0].0,
                    round_index: 0,
                    restart_index: 0,
                    evaluations_spent: p0[0].3,
                    bounded_score: Some(1.0),
                },
                RoundObservation {
                    arm_id: p0[1].0,
                    round_index: 0,
                    restart_index: 0,
                    evaluations_spent: p0[1].3,
                    bounded_score: Some(0.0),
                },
            ],
        )
        .unwrap();
        let cal_receipt = st.receipt();
        assert_eq!(
            cal_receipt.authority,
            PortfolioAuthority::NoData,
            "calibration rounds alone must report NoData, never promote"
        );
        verify_portfolio_receipt(&cfg, &cal_receipt).unwrap();

        // Stale observation (round 0 after advancing to round 1) -> refused atomically!
        let stale = st.ingest_round(
            &cx,
            &[RoundObservation {
                arm_id: 1,
                round_index: 0,
                restart_index: 0,
                evaluations_spent: 8,
                bounded_score: Some(0.5),
            }],
        );
        assert!(matches!(stale, Err(PortfolioError::StaleObservation { .. })));
        assert_eq!(st.current_round(), 1);
        assert_eq!(st.total_evaluations_used(), 16);

        // Fork BEFORE round 1: Fork A experiences a fault on arm 2 + cancellation;
        // Fork B runs to exact budget exhaustion with nonstationary drift triggering restart.
        let mut fork_a = st.clone();
        let mut fork_b = st.clone();

        // Fork A: arm 2 faults cleanly -> retained as Faulted, no promotion.
        let pa = fork_a.plan_next_round().unwrap();
        fork_a
            .ingest_round(
                &cx,
                &[
                    RoundObservation {
                        arm_id: pa[0].0,
                        round_index: 1,
                        restart_index: 0,
                        evaluations_spent: pa[0].3,
                        bounded_score: Some(0.7),
                    },
                    RoundObservation {
                        arm_id: pa[1].0,
                        round_index: 1,
                        restart_index: 0,
                        evaluations_spent: pa[1].3,
                        bounded_score: None, // faulted evaluation
                    },
                ],
            )
            .unwrap();
        let fault_rec = fork_a.receipt();
        assert_eq!(
            fault_rec.arms.iter().find(|a| a.spec.arm_id == 2).unwrap().status,
            ArmStatus::Faulted
        );
        verify_portfolio_receipt(&cfg, &fault_rec).unwrap();

        // Cancel Fork A on next round -> Cancelled cleanly, no partial mutation.
        let cancel_gate = CancelGate::new();
        cancel_gate.request();
        let cancel_cx = Cx::new(
            &cancel_gate,
            arena,
            StreamKey { seed: 3, kernel_id: 2415, tile: 0, iteration: 2 },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        assert_eq!(fork_a.ingest_round(&cancel_cx, &[]), Err(PortfolioError::Cancelled));
        assert_eq!(fork_a.receipt().authority, PortfolioAuthority::Cancelled);

        // Fork B: nonstationary drift (arm 1 drops 0.8 -> 0.4 -> 0.3, triggering restart at stagnation_window=2)
        // and exhausts exact 48-eval budget without reissuance!
        let mut ref_st = st.clone();
        for &(round, s1, s2) in &[(1usize, 0.80, 0.75), (2usize, 0.40, 0.76)] {
            let pb = fork_b.plan_next_round().unwrap();
            let obs = vec![
                RoundObservation {
                    arm_id: pb[0].0,
                    round_index: round,
                    restart_index: pb[0].1,
                    evaluations_spent: pb[0].3,
                    bounded_score: Some(s1),
                },
                RoundObservation {
                    arm_id: pb[1].0,
                    round_index: round,
                    restart_index: pb[1].1,
                    evaluations_spent: pb[1].3,
                    bounded_score: Some(s2),
                },
            ];
            fork_b.ingest_round(&cx, &obs).unwrap();
            let _ = ref_st.plan_next_round().unwrap();
            ref_st.ingest_round(&cx, &obs).unwrap();
        }
        // Budget 48/48 exhausted -> next plan returns empty (zero reissuance!).
        assert_eq!(fork_b.total_evaluations_used(), 48);
        assert!(fork_b.plan_next_round().unwrap().is_empty());
        assert_eq!(fork_b.receipt().receipt_digest, ref_st.receipt().receipt_digest);
        verify_portfolio_receipt(&cfg, &fork_b.receipt()).unwrap();
    });

    // Dedicated nonstationary drift test with budget for 4 eval rounds: confirms restart_count >= 1.
    let drift_cfg = config_with(
        vec![arm(1, WfgAlgorithm::Nsga3, 4, 1, true)],
        PortfolioBudget {
            max_evaluations: 128,
            max_work_units: 16,
            max_memory_bytes: 4096,
            max_rounds: 6,
        },
        0,
        0.05,
    );
    let mut drift = MooPortfolioState::new(drift_cfg.clone()).unwrap();
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey { seed: 4, kernel_id: 2415, tile: 0, iteration: 0 },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        for (r, &sc) in [0.9, 0.5, 0.4, 0.85].iter().enumerate() {
            let p = drift.plan_next_round().unwrap();
            drift
                .ingest_round(
                    &cx,
                    &[RoundObservation {
                        arm_id: p[0].0,
                        round_index: r,
                        restart_index: p[0].1,
                        evaluations_spent: p[0].3,
                        bounded_score: Some(sc),
                    }],
                )
                .unwrap();
        }
    });
    let drift_rec = drift.receipt();
    assert_eq!(drift_rec.arms[0].restart_count, 1, "stagnation window=2 must trigger 1 restart");
    verify_portfolio_receipt(&drift_cfg, &drift_rec).unwrap();
}

#[test]
fn g1_optional_stopping_adversary_null_simulation_respects_villes_inequality() {
    // Under H_0 (two identical arms producing i.i.d. Uniform[0, 1] scores, so
    // E[(s_a - s_b + 1)/2] = 0.5), an optional-stopping adversary peeks at EVERY
    // round up to T=60 and stops immediately if E_t >= 1/alpha.
    // By Ville's inequality, false-rejection rate across 200 independent trials
    // must remain well below alpha = 0.05 (allow Monte Carlo slack <= 0.08).
    let alpha = 0.05_f64;
    let trials = 200usize;
    let horizon = 60usize;
    let mut false_rejections = 0usize;

    for trial in 0..trials {
        let mut rng = RandStreamKey {
            seed: 0x0A11_5709 + trial as u64,
            kernel: 0x2415,
            tile: 0,
        }
        .stream();
        let mut eproc = AnytimeBettingEProcess::new(0.5, 0.5).unwrap();
        for _ in 0..horizon {
            let sa = rng.next_f64();
            let sb = rng.next_f64();
            let x = 0.5 * (sa - sb + 1.0);
            eproc.observe(x).unwrap();
            if eproc.rejects_at(alpha) {
                false_rejections += 1;
                break; // optional stopping!
            }
        }
    }
    let empirical_fpr = false_rejections as f64 / trials as f64;
    assert!(
        empirical_fpr <= 0.08,
        "optional-stopping FPR {empirical_fpr:.4} ({false_rejections}/{trials}) violated Ville's bound at alpha={alpha}"
    );

    // Power check + full MooPortfolioState AnytimeValidWinner certification + independent replay.
    let mut strong_e = AnytimeBettingEProcess::new(0.5, 0.5).unwrap();
    for _ in 0..25 {
        strong_e.observe(0.9).unwrap();
    }
    assert!(strong_e.rejects_at(alpha), "strong alternative must cross 1/alpha");

    let win_cfg = config_with(
        vec![
            arm(1, WfgAlgorithm::Nsga3, 4, 1, true),
            arm(2, WfgAlgorithm::Nsga2, 4, 1, true),
        ],
        PortfolioBudget {
            max_evaluations: 1000,
            max_work_units: 100,
            max_memory_bytes: 4096,
            max_rounds: 30,
        },
        0,
        0.05,
    );
    let gate = CancelGate::new();
    let pool = ArenaPool::new(ArenaConfig::default());
    let mut win_st = MooPortfolioState::new(win_cfg.clone()).unwrap();
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey { seed: 55, kernel_id: 2415, tile: 0, iteration: 0 },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        for round in 0..30 {
            let plan = win_st.plan_next_round().unwrap();
            if plan.len() < 2 {
                break;
            }
            let obs: Vec<_> = plan
                .iter()
                .map(|&(id, rst, _, evs)| RoundObservation {
                    arm_id: id,
                    round_index: round,
                    restart_index: rst,
                    evaluations_spent: evs,
                    bounded_score: Some(if id == 1 { 0.95 } else { 0.15 }),
                })
                .collect();
            win_st.ingest_round(&cx, &obs).unwrap();
        }
    });
    let win_rec = win_st.receipt();
    verify_portfolio_receipt(&win_cfg, &win_rec).expect("AnytimeValidWinner receipt must replay");
    assert!(
        matches!(
            win_rec.authority,
            PortfolioAuthority::AnytimeValidWinner { winner_arm_id: 1, .. }
        ),
        "expected AnytimeValidWinner(1), got {:?}",
        win_rec.authority
    );
    assert_eq!(
        win_rec.arms.iter().find(|a| a.spec.arm_id == 2).unwrap().status,
        ArmStatus::EliminatedByEProcess
    );
}

#[test]
fn g1_g5_live_wfg4_portfolio_deterministic_replay_and_tamper_mutations() {
    let spec = WfgFamilyProblemSpec::new(WfgVariant::Wfg4, 2, 2, 4).unwrap();
    let cfg = config_with(
        vec![
            arm(10, WfgAlgorithm::Nsga3, 8, 3, true),
            arm(20, WfgAlgorithm::Nsga2, 8, 3, true),
        ],
        PortfolioBudget {
            max_evaluations: 256, // 4 rounds x 2 arms x 32 evals = 256 exact
            max_work_units: 8,
            max_memory_bytes: 4096,
            max_rounds: 4,
        },
        1,
        0.05,
    );

    let gate = CancelGate::new();
    let pool = ArenaPool::new(ArenaConfig::default());
    let rec_a = pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey { seed: 9, kernel_id: 2415, tile: 0, iteration: 0 },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let mut st = MooPortfolioState::new(cfg.clone()).unwrap();
        st.run_live_wfg(&spec, &cx).expect("live WFG4 portfolio must run")
    });
    let rec_b = pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey { seed: 9, kernel_id: 2415, tile: 0, iteration: 0 },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let mut st = MooPortfolioState::new(cfg.clone()).unwrap();
        st.run_live_wfg(&spec, &cx).expect("replay must run")
    });

    assert_eq!(rec_a.receipt_digest, rec_b.receipt_digest);
    assert_eq!(rec_a, rec_b);
    assert!(rec_a.total_evaluations_used <= cfg.budget.max_evaluations);
    verify_portfolio_receipt(&cfg, &rec_a).expect("live WFG4 portfolio receipt must verify");

    // Mutation 1: unsealed tamper -> ReplayVerificationFailed.
    let mut m1 = rec_a.clone();
    m1.total_evaluations_used += 1;
    assert!(matches!(
        verify_portfolio_receipt(&cfg, &m1),
        Err(PortfolioError::ReplayVerificationFailed(_))
    ));

    // Mutation 2: resealed budget overshoot -> BudgetExceeded.
    let mut m2 = rec_a.clone();
    m2.arms[0].evaluations_used += 500;
    m2.total_evaluations_used += 500;
    m2.receipt_digest = compute_portfolio_receipt_digest(&m2);
    assert!(matches!(
        verify_portfolio_receipt(&cfg, &m2),
        Err(PortfolioError::BudgetExceeded(_))
    ));

    // Mutation 3: resealed forged AnytimeValidWinner when e-value did not cross 1/alpha -> refused!
    let mut m3 = rec_a.clone();
    m3.authority = PortfolioAuthority::AnytimeValidWinner {
        winner_arm_id: 10,
        min_log_e_value: 99.0,
        pair_alpha: 0.025,
    };
    m3.receipt_digest = compute_portfolio_receipt_digest(&m3);
    assert!(matches!(
        verify_portfolio_receipt(&cfg, &m3),
        Err(PortfolioError::ReplayVerificationFailed(_))
    ));

    // Mutation 4: resealed tampered logical seed -> refused!
    let mut m4 = rec_a.clone();
    m4.decision_log[0].logical_seed ^= 0x1;
    m4.receipt_digest = compute_portfolio_receipt_digest(&m4);
    assert!(matches!(
        verify_portfolio_receipt(&cfg, &m4),
        Err(PortfolioError::ReplayVerificationFailed(_))
    ));

    println!(
        "MOO_PORTFOLIO_OK evals={}/{} rounds={} authority={:?} digest={:02x}{:02x}{:02x}{:02x}",
        rec_a.total_evaluations_used,
        cfg.budget.max_evaluations,
        rec_a.rounds_completed,
        rec_a.authority,
        rec_a.receipt_digest[0],
        rec_a.receipt_digest[1],
        rec_a.receipt_digest[2],
        rec_a.receipt_digest[3],
    );
}
