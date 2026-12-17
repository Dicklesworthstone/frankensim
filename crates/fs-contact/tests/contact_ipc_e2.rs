//! Canonical Phase E2 release gate for `e2.contact_ipc`
//! (bead `frankensim-ext-contact-ipc-lane-wmwt`).
//!
//! Exercises the real production `fs_contact::ipc_barrier` smooth log-barrier
//! body-body lane with zero mocks:
//! 1. High-speed sphere dropping onto a static half-space (`v_z = -12 m/s`,
//!    predictor tunnels without CCD): certifies `ConditionalVerified` non-
//!    intersection on every step, triggers interval CCD clamping (`ccd_clamps > 0`),
//!    preserves `min_interval_gap_lo_m > 0`, satisfies Backward-Euler barrier
//!    dissipation bound, rebounds upward, and reproduces bitwise-identical
//!    BLAKE3 digests & kinematics on replay.
//! 2. Dynamic two-sphere head-on collision conserving linear momentum `< 1e-7`
//!    and certifying non-intersection through impact & separation.
//! 3. Sliding box on frictional half-space under Li et al. 2020 `C^1` mollified
//!    lagged Coulomb friction (`friction_dissipation_j > 0`, deceleration), plus
//!    explainable Rep-Router `select_contact_lane` (`IpcSmoothBarrier` vs
//!    `NonsmoothMoreauJean` vs `Refused`).
//! 4. 4/4 hostile-twin refusals:
//!    (a) initial penetration refused fail-closed with atomic no-mutation,
//!    (b) truncated candidate budget refused in strict mode & withheld in
//!        non-strict mode via independent all-pairs post-step audit,
//!    (c) duplicate body ID / `MAX+1` bodies / non-unit plane normal refused,
//!    (d) cooperative cancellation via `CancelGate` -> `IpcBarrierError::Cancelled`.

#![forbid(unsafe_code)]

use asupersync::types::Budget;
use fs_contact::ipc_barrier::{
    ContactLaneChoice, ContactLaneQuery, IpcBarrierError, IpcBarrierStepConfig, IpcBody,
    IpcBodyShape, LogBarrier, MAX_IPC_BARRIER_BODIES, NonIntersectionDisposition,
    PairFrictionCombine, pair_distance, select_contact_lane, step_ipc_barrier,
};
use fs_exec::{CancelGate, Cx, ExecMode, StreamKey};

fn with_cx<R>(cancelled: bool, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    if cancelled {
        gate.request();
    }
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0,
                kernel_id: 203,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

#[test]
fn e2_contact_ipc_end_to_end_gate() {
    let (ccd_clamps, min_gap_m, mom_err, fric_diss_j, replay_exact, hostile_active) =
        with_cx(false, |cx| {
            let cfg = IpcBarrierStepConfig {
                barrier: LogBarrier::new(2.0e5, 0.015).expect("valid barrier"),
                dt_s: 2.0e-3,
                enable_friction: false,
                max_newton_iters: 60,
                newton_tol_n: 1.0e-9,
                ..IpcBarrierStepConfig::default()
            };

            // 1. Fast sphere bounce + interval CCD clamping + bitwise deterministic replay.
            let mut bounce = vec![
                IpcBody::static_obstacle(
                    1,
                    IpcBodyShape::HalfSpace {
                        normal: [0.0, 0.0, 1.0],
                        offset_m: 0.0,
                    },
                    [0.0; 3],
                    0.0,
                ),
                IpcBody::dynamic(
                    2,
                    IpcBodyShape::Sphere { radius_m: 0.05 },
                    [0.0, 0.0, 0.068],
                    [0.0, 0.0, -12.0],
                    1.0,
                    0.0,
                    [0.0, 0.0, -9.81],
                ),
            ];
            let mut replay = bounce.clone();
            let mut ccd_clamps = 0u32;
            let mut min_gap_m = f64::INFINITY;
            let mut max_rebound_vz = f64::NEG_INFINITY;
            let mut digests = Vec::with_capacity(45);

            for step in 0..45 {
                let r = step_ipc_barrier(&mut bounce, &cfg, cx).expect("bounce step");
                assert_eq!(
                    r.non_intersection.disposition,
                    NonIntersectionDisposition::ConditionalVerified,
                    "step {step} non-intersection must certify"
                );
                assert!(r.non_intersection.min_interval_gap_lo_m > 0.0);
                assert!(r.non_intersection.min_pointwise_gap_m > 0.0);
                assert!(r.energy.backward_euler_dissipation_j >= 0.0);
                assert!(
                    r.energy.net_energy_change_j() <= -r.energy.backward_euler_dissipation_j + 1.0e-5
                );
                ccd_clamps += r.ccd_clamp_count;
                min_gap_m = min_gap_m.min(r.non_intersection.min_interval_gap_lo_m);
                max_rebound_vz = max_rebound_vz.max(bounce[1].velocity_m_s[2]);
                digests.push(r.digest);
            }
            assert!(ccd_clamps > 0);
            assert!(min_gap_m > 0.0 && min_gap_m < cfg.barrier.dhat);
            assert!(max_rebound_vz > 1.0);

            let mut replay_exact = true;
            for expected_digest in &digests {
                let r2 = step_ipc_barrier(&mut replay, &cfg, cx).expect("replay step");
                if r2.digest != *expected_digest {
                    replay_exact = false;
                }
            }
            if bounce[1].position_m != replay[1].position_m
                || bounce[1].velocity_m_s != replay[1].velocity_m_s
            {
                replay_exact = false;
            }
            assert!(replay_exact, "IPC replay digests and kinematics must match bitwise");

            // 2. Dynamic two-sphere head-on collision: linear momentum conservation + separation.
            let mut pair = vec![
                IpcBody::dynamic(
                    10,
                    IpcBodyShape::Sphere { radius_m: 0.05 },
                    [-0.08, 0.0, 0.0],
                    [4.0, 0.0, 0.0],
                    1.5,
                    0.0,
                    [0.0; 3],
                ),
                IpcBody::dynamic(
                    20,
                    IpcBodyShape::Sphere { radius_m: 0.05 },
                    [0.08, 0.0, 0.0],
                    [-2.0, 0.0, 0.0],
                    2.5,
                    0.0,
                    [0.0; 3],
                ),
            ];
            let p_init_x = 1.5 * 4.0 + 2.5 * (-2.0);
            let mut max_mom_err = 0.0_f64;
            for _ in 0..35 {
                let r = step_ipc_barrier(&mut pair, &cfg, cx).expect("pair step");
                assert_eq!(
                    r.non_intersection.disposition,
                    NonIntersectionDisposition::ConditionalVerified
                );
                let px = pair[0].mass_kg * pair[0].velocity_m_s[0]
                    + pair[1].mass_kg * pair[1].velocity_m_s[0];
                max_mom_err = max_mom_err.max((px - p_init_x).abs());
            }
            assert!(max_mom_err < 1.0e-7);
            assert!(pair[0].velocity_m_s[0] < pair[1].velocity_m_s[0]);

            // 3. Sliding box with lagged C^1 mollified Coulomb friction + Rep-Router lane check.
            let fric_cfg = IpcBarrierStepConfig {
                barrier: LogBarrier::new(5.0e5, 0.01).expect("fric barrier"),
                dt_s: 2.0e-3,
                enable_friction: true,
                friction_eps_v_m_s: 1.0e-2,
                max_friction_rounds: 10,
                friction_combine: PairFrictionCombine::GeometricMean,
                max_newton_iters: 60,
                newton_tol_n: 1.0e-8,
                ..IpcBarrierStepConfig::default()
            };
            let mut slide = vec![
                IpcBody::static_obstacle(
                    1,
                    IpcBodyShape::HalfSpace {
                        normal: [0.0, 0.0, 1.0],
                        offset_m: 0.0,
                    },
                    [0.0; 3],
                    0.5,
                ),
                IpcBody::dynamic(
                    2,
                    IpcBodyShape::AlignedBox {
                        half_extents_m: [0.05, 0.05, 0.05],
                    },
                    [0.0, 0.0, 0.054],
                    [1.5, 0.0, 0.0],
                    2.0,
                    0.5,
                    [0.0, 0.0, -2.0 * 9.81],
                ),
            ];
            let v0_x = slide[1].velocity_m_s[0];
            let mut fric_diss_j = 0.0;
            for _ in 0..25 {
                let r = step_ipc_barrier(&mut slide, &fric_cfg, cx).expect("slide step");
                assert_eq!(
                    r.non_intersection.disposition,
                    NonIntersectionDisposition::ConditionalVerified
                );
                assert!(r.energy.friction_dissipation_j >= 0.0);
                fric_diss_j += r.energy.friction_dissipation_j;
            }
            assert!(fric_diss_j > 0.05);
            assert!(slide[1].velocity_m_s[0] < v0_x - 0.05);

            let lane_q = ContactLaneQuery {
                contact_duration_s: 5.0e-3,
                dt_s: 1.0e-3,
                impact_speed_m_s: 1.0,
                target_restitution: 0.9,
                effective_mass_kg: 1.0,
                barrier_kappa: 1.0e5,
                barrier_dhat_m: 1.0e-2,
                requires_smooth_gradients: true,
                initially_admissible: true,
                max_stiffness_number: 1.0e4,
            };
            assert_eq!(
                select_contact_lane(&lane_q).expect("lane query").choice,
                ContactLaneChoice::IpcSmoothBarrier
            );
            let mut ns_q = lane_q;
            ns_q.target_restitution = 0.0;
            ns_q.requires_smooth_gradients = false;
            assert_eq!(
                select_contact_lane(&ns_q).expect("nonsmooth query").choice,
                ContactLaneChoice::NonsmoothMoreauJean
            );

            // 4. Hostile twin refusals (3 inside active Cx + 1 cancelled Cx = 4/4).
            let mut hostile = 0usize;

            // H1: Initial penetration refused fail-closed with atomic no-mutation.
            let mut pen = vec![
                IpcBody::static_obstacle(
                    1,
                    IpcBodyShape::HalfSpace {
                        normal: [0.0, 0.0, 1.0],
                        offset_m: 0.0,
                    },
                    [0.0; 3],
                    0.0,
                ),
                IpcBody::dynamic(
                    2,
                    IpcBodyShape::Sphere { radius_m: 0.1 },
                    [0.0, 0.0, 0.08],
                    [0.0; 3],
                    1.0,
                    0.0,
                    [0.0; 3],
                ),
            ];
            let pen_snap = pen.clone();
            assert!(matches!(
                step_ipc_barrier(&mut pen, &cfg, cx),
                Err(IpcBarrierError::InitialPenetration { .. })
            ));
            assert_eq!(pen, pen_snap);
            hostile += 1;

            // H2: Candidate budget exhaustion refused in strict mode & withheld in non-strict mode.
            let mut trunc = vec![
                IpcBody::static_obstacle(
                    1,
                    IpcBodyShape::HalfSpace {
                        normal: [0.0, 0.0, 1.0],
                        offset_m: 0.0,
                    },
                    [0.0; 3],
                    0.0,
                ),
                IpcBody::dynamic(
                    2,
                    IpcBodyShape::Sphere { radius_m: 0.05 },
                    [0.0, 0.0, 0.055],
                    [0.0, 0.0, -50.0],
                    1.0,
                    0.0,
                    [0.0; 3],
                ),
            ];
            let mut strict_cfg = cfg.clone();
            strict_cfg.max_candidate_pairs = 0;
            strict_cfg.fail_closed_on_candidate_budget = true;
            assert!(matches!(
                step_ipc_barrier(&mut trunc, &strict_cfg, cx),
                Err(IpcBarrierError::CandidateBudgetExhausted { .. })
            ));
            let mut non_strict = cfg.clone();
            non_strict.max_candidate_pairs = 0;
            non_strict.fail_closed_on_candidate_budget = false;
            let r_w = step_ipc_barrier(&mut trunc, &non_strict, cx).expect("non-strict withheld");
            assert!(matches!(
                r_w.non_intersection.disposition,
                NonIntersectionDisposition::Withheld { .. }
            ));
            hostile += 1;

            // H3: Duplicate body ID, MAX+1 bodies, and non-unit plane normal refused.
            let mut dup = vec![
                IpcBody::static_obstacle(7, IpcBodyShape::Sphere { radius_m: 0.1 }, [0.0; 3], 0.0),
                IpcBody::static_obstacle(7, IpcBodyShape::Sphere { radius_m: 0.1 }, [1.0, 0.0, 0.0], 0.0),
            ];
            assert!(matches!(
                step_ipc_barrier(&mut dup, &cfg, cx),
                Err(IpcBarrierError::DuplicateBodyId { id: 7 })
            ));
            let mut too_many: Vec<IpcBody> = (0..=MAX_IPC_BARRIER_BODIES)
                .map(|i| {
                    IpcBody::static_obstacle(
                        i as u64,
                        IpcBodyShape::Sphere { radius_m: 0.01 },
                        [i as f64, 0.0, 0.0],
                        0.0,
                    )
                })
                .collect();
            assert!(matches!(
                step_ipc_barrier(&mut too_many, &cfg, cx),
                Err(IpcBarrierError::TooManyBodies { .. })
            ));
            assert!(matches!(
                pair_distance(
                    IpcBodyShape::Sphere { radius_m: 0.05 },
                    [0.0, 0.0, 1.0],
                    IpcBodyShape::HalfSpace {
                        normal: [0.0, 0.0, 2.0],
                        offset_m: 0.0,
                    },
                    [0.0; 3],
                ),
                Err(IpcBarrierError::InvalidParameter { .. })
            ));
            hostile += 1;

            (ccd_clamps, min_gap_m, max_mom_err, fric_diss_j, replay_exact, hostile)
        });

    // H4: Cooperative cancellation via CancelGate refuses immediately.
    let h4 = with_cx(true, |cancelled_cx| {
        let cfg = IpcBarrierStepConfig::default();
        let mut bodies = vec![
            IpcBody::static_obstacle(
                1,
                IpcBodyShape::HalfSpace {
                    normal: [0.0, 0.0, 1.0],
                    offset_m: 0.0,
                },
                [0.0; 3],
                0.0,
            ),
            IpcBody::dynamic(
                2,
                IpcBodyShape::Sphere { radius_m: 0.05 },
                [0.0, 0.0, 0.06],
                [0.0, 0.0, -1.0],
                1.0,
                0.0,
                [0.0; 3],
            ),
        ];
        matches!(
            step_ipc_barrier(&mut bodies, &cfg, cancelled_cx),
            Err(IpcBarrierError::Cancelled)
        )
    });
    assert!(h4);
    let total_hostile = hostile_active + usize::from(h4);
    assert_eq!(total_hostile, 4);

    println!(
        "E2_CONTACT_IPC_OK case=e2.contact_ipc seed=0 ccd_clamps={ccd_clamps} min_gap_m={min_gap_m:.3e} mom_err={mom_err:.3e} fric_diss_j={fric_diss_j:.4} replay_exact={replay_exact} hostile_refused={total_hostile}/4"
    );
}
