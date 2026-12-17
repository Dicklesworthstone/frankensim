//! P6 inverse-rendering optimization sensor battery (`frankensim-iqh9`).
//!
//! Exercises the real L6 composition of:
//! - L5 `fs-render::diff` (edge-aware silhouette + interior gradients),
//! - L4 `fs-opt` (sealed `Problem`, `Problem::admit`, `Problem::route`, `ProblemSemanticId`),
//! - L4 `fs-ascent` (`LbfgsState::try_new` / `try_run`, `StopRule`, `Packing`),
//! - L0 `fs-exec` (`Cx`, `CancelGate`, deterministic `StreamKey`).

#![forbid(unsafe_code)]

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_ascent::StopReason;
use fs_diffreal_e2e::inverse_render::{
    INVERSE_RENDER_NO_CLAIM, InverseRenderConfig, InverseRenderError, InverseRenderSceneSpec,
    build_inverse_render_problem, fd_gradcheck_image_loss, run_inverse_render_optimization,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_render::diff::{RenderCfg, render};

fn with_cx<R>(seed: u64, cancelled: bool, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    if cancelled {
        gate.request();
    }
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed,
                kernel_id: 9,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

struct SeededFixture {
    id: &'static str,
    seed: u64,
    scene: InverseRenderSceneSpec,
    truth: [f64; 4],
    /// Signed 10% relative perturbation signs on `[cx, cy, cz, r]`.
    perturb_sign: [f64; 4],
}

fn three_seeded_fixtures() -> [SeededFixture; 3] {
    [
        SeededFixture {
            id: "seed-101-blended-front",
            seed: 101,
            scene: InverseRenderSceneSpec {
                fixed_center: [0.60, 0.56, 0.16],
                fixed_radius: 0.18,
                blend_k: 0.09,
            },
            truth: [0.38, 0.45, 0.08, 0.22],
            perturb_sign: [1.0, -1.0, 1.0, 1.0],
        },
        SeededFixture {
            id: "seed-202-blended-offset-z",
            seed: 202,
            scene: InverseRenderSceneSpec {
                fixed_center: [0.58, 0.54, 0.10],
                fixed_radius: 0.18,
                blend_k: 0.10,
            },
            truth: [0.42, 0.40, -0.06, 0.20],
            perturb_sign: [-1.0, 1.0, -1.0, -1.0],
        },
        SeededFixture {
            id: "seed-303-blended-reversed-z",
            seed: 303,
            scene: InverseRenderSceneSpec {
                fixed_center: [0.56, 0.44, -0.04],
                fixed_radius: 0.19,
                blend_k: 0.09,
            },
            truth: [0.35, 0.52, 0.12, 0.19],
            perturb_sign: [1.0, 1.0, -1.0, 1.0],
        },
    ]
}

fn perturbed_start(truth: [f64; 4], signs: [f64; 4]) -> [f64; 4] {
    std::array::from_fn(|i| truth[i] * (1.0 + 0.10 * signs[i]))
}

#[test]
fn iqh9_three_seeded_4dof_fixtures_recover_shape_and_pass_periodic_fd_gate() {
    let cfg = InverseRenderConfig::default();
    let fixtures = three_seeded_fixtures();
    let mut worst_overall_dev = 0.0f64;
    let mut worst_overall_fd = 0.0f64;
    let mut total_fd_checks = 0usize;

    for fx in &fixtures {
        let start = perturbed_start(fx.truth, fx.perturb_sign);
        let report = with_cx(fx.seed, false, |cx| {
            let target = render(&fx.scene.to_blend_params(&fx.truth), cx, cfg.render_cfg)
                .expect("primal target render must succeed");
            run_inverse_render_optimization(fx.id, fx.scene, start, &target, cfg, cx)
                .expect("4-DOF L-BFGS inverse render optimization must succeed")
        });

        assert_eq!(report.no_claim, INVERSE_RENDER_NO_CLAIM);
        assert!(
            report.evals <= cfg.max_evals,
            "{}: spent {} evals > budget {}",
            fx.id,
            report.evals,
            cfg.max_evals
        );
        assert!(
            report.fd_checks_passed >= 1,
            "{}: must execute at least the iter-0 FD gate",
            fx.id
        );
        let expected_fd_checks = 1 + (report.iters / cfg.fd_gate_stride);
        assert_eq!(
            report.fd_checks_passed, expected_fd_checks,
            "{}: FD gate must run at iter 0 and every {}th iter",
            fx.id, cfg.fd_gate_stride
        );
        assert!(
            report.worst_fd_rel_err <= cfg.fd_rel_tol,
            "{}: FD gate err {:.3e} > tol {:.3e}",
            fx.id,
            report.worst_fd_rel_err,
            cfg.fd_rel_tol
        );

        let max_param_dev = (0..4)
            .map(|i| (report.final_params[i] - fx.truth[i]).abs())
            .fold(0.0f64, f64::max);

        for row in &report.rows {
            if row.iter == 0 || row.iter % cfg.fd_gate_stride == 0 || row.iter == report.iters {
                println!("{}", row.to_jsonl(fx.id));
            }
        }

        assert!(
            max_param_dev < 1e-3,
            "{}: 4-DOF recovery failed: max_param_dev={max_param_dev:.3e} >= 1e-3 (truth={:?}, recovered={:?}, loss={:.3e}, reason={:?})",
            fx.id,
            fx.truth,
            report.final_params,
            report.final_loss,
            report.stop_reason
        );
        assert!(
            report.final_loss < 1e-8,
            "{}: final loss {:.3e} not converged",
            fx.id,
            report.final_loss
        );

        worst_overall_dev = worst_overall_dev.max(max_param_dev);
        worst_overall_fd = worst_overall_fd.max(report.worst_fd_rel_err);
        total_fd_checks += report.fd_checks_passed;
    }

    println!(
        "IQH9_INVERSE_RENDER_RECOVERY_OK fixtures=3 worst_4dof_dev={worst_overall_dev:.3e} worst_fd_rel={worst_overall_fd:.3e} fd_checks={total_fd_checks}"
    );
}

#[test]
fn iqh9_determinism_golden_bitwise_replay() {
    let cfg = InverseRenderConfig::default();
    let fx = &three_seeded_fixtures()[0];
    let start = perturbed_start(fx.truth, fx.perturb_sign);

    let run_once = || {
        with_cx(fx.seed, false, |cx| {
            let target = render(&fx.scene.to_blend_params(&fx.truth), cx, cfg.render_cfg)
                .expect("target render");
            run_inverse_render_optimization(fx.id, fx.scene, start, &target, cfg, cx)
                .expect("deterministic inverse render run")
        })
    };

    let r1 = run_once();
    let r2 = run_once();
    assert_eq!(r1.problem_semantic_id, r2.problem_semantic_id);
    assert_eq!(r1.stop_reason, r2.stop_reason);
    assert_eq!(r1.iters, r2.iters);
    assert_eq!(r1.evals, r2.evals);
    assert_eq!(r1.final_loss.to_bits(), r2.final_loss.to_bits());
    for i in 0..4 {
        assert_eq!(
            r1.final_params[i].to_bits(),
            r2.final_params[i].to_bits(),
            "param[{i}] must replay bitwise identically"
        );
    }
    assert_eq!(r1.trajectory_digest, r2.trajectory_digest);

    let d = r1.trajectory_digest.as_bytes();
    println!(
        "IQH9_DETERMINISM_GOLDEN_OK iters={} evals={} loss={:.3e} digest={:02x}{:02x}{:02x}{:02x}",
        r1.iters, r1.evals, r1.final_loss, d[0], d[1], d[2], d[3]
    );
}

#[test]
fn iqh9_hostile_controls_naive_fd_fail_routing_cancel_budget_malformed() {
    let cfg = InverseRenderConfig::default();
    let fx = &three_seeded_fixtures()[0];
    let start = perturbed_start(fx.truth, fx.perturb_sign);

    // 1. Negative control: naive interior-only autodiff (edge_terms=false) must FAIL the FD gate.
    let (edge_gc, naive_gc) = with_cx(fx.seed, false, |cx| {
        let target = render(&fx.scene.to_blend_params(&fx.truth), cx, cfg.render_cfg)
            .expect("target render");
        let edge = fd_gradcheck_image_loss(
            fx.scene,
            &start,
            &target,
            cfg.render_cfg,
            cfg.fd_step,
            cfg.fd_rel_tol,
            true,
            cx,
        )
        .expect("edge-aware gradcheck");
        let naive = fd_gradcheck_image_loss(
            fx.scene,
            &start,
            &target,
            cfg.render_cfg,
            cfg.fd_step,
            cfg.fd_rel_tol,
            false,
            cx,
        )
        .expect("naive gradcheck");
        (edge, naive)
    });
    assert!(edge_gc.pass, "edge-aware FD gate must pass: {edge_gc:?}");
    assert!(
        !naive_gc.pass && naive_gc.max_rel_err > 50.0 * edge_gc.max_rel_err,
        "naive autodiff must fail FD gate cleanly: edge={:.3e}, naive={:.3e}",
        edge_gc.max_rel_err,
        naive_gc.max_rel_err
    );

    // 2. fs-opt routing control: registering the objective without an adjoint must be refused for L-BFGS.
    assert!(matches!(
        build_inverse_render_problem("no-adjoint-sensor", 100, false),
        Err(InverseRenderError::ProblemRouting(_))
    ));

    // 3. Cooperative cancellation via fs_exec::CancelGate must drain cleanly with Cancelled.
    let target = with_cx(fx.seed, false, |cx| {
        render(&fx.scene.to_blend_params(&fx.truth), cx, cfg.render_cfg).expect("target")
    });
    let cancelled = with_cx(fx.seed, true, |cx| {
        run_inverse_render_optimization(fx.id, fx.scene, start, &target, cfg, cx)
    });
    assert_eq!(cancelled, Err(InverseRenderError::Cancelled));

    // 4. Hard evaluation budget ceiling must stop honestly with StopReason::Budget and evals <= 3.
    let tight_cfg = InverseRenderConfig {
        max_evals: 3,
        ..cfg
    };
    let budgeted = with_cx(fx.seed, false, |cx| {
        run_inverse_render_optimization(fx.id, fx.scene, start, &target, tight_cfg, cx)
            .expect("tight budget stops cleanly")
    });
    assert_eq!(budgeted.stop_reason, StopReason::Budget);
    assert!(
        budgeted.evals <= 3,
        "budget exceeded: {} > 3",
        budgeted.evals
    );

    // 5. Malformed inputs refuse fail-closed without panicking.
    let bad_radius = [start[0], start[1], start[2], -0.1];
    assert!(matches!(
        with_cx(fx.seed, false, |cx| run_inverse_render_optimization(
            fx.id, fx.scene, bad_radius, &target, cfg, cx
        )),
        Err(InverseRenderError::InvalidInput(_))
    ));
    let mut nan_target = target.clone();
    nan_target[0] = f64::NAN;
    assert!(matches!(
        with_cx(fx.seed, false, |cx| run_inverse_render_optimization(
            fx.id,
            fx.scene,
            start,
            &nan_target,
            cfg,
            cx
        )),
        Err(InverseRenderError::InvalidInput(_))
    ));
    let short_target = vec![0.0; 10];
    assert!(matches!(
        with_cx(fx.seed, false, |cx| run_inverse_render_optimization(
            fx.id,
            fx.scene,
            start,
            &short_target,
            InverseRenderConfig {
                render_cfg: RenderCfg::default(),
                ..cfg
            },
            cx
        )),
        Err(InverseRenderError::InvalidInput(_))
    ));

    println!(
        "IQH9_HOSTILE_CONTROLS_OK edge_fd={:.3e} naive_fd={:.3e} cancel=ok budget_evals={} malformed=3/3",
        edge_gc.max_rel_err, naive_gc.max_rel_err, budgeted.evals
    );
}
