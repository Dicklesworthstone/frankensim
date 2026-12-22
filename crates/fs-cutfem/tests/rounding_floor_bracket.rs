//! Regression tests for stalled rounding-floor acceptance in 2-D CutFEM
//! elasticity (`frankensim-rc88m`), matching the starting plate and solver
//! configuration of `examples/marquee/bracket-2d.fsim` and
//! `fs_topols::evaluate_compliance_design`.

use fs_cutfem::{
    BoundaryTraction, CutElasticity, CutFemError, CutSdf, CutStabilizationScaling, DesignBoxEdge,
    EdgeBand, Quadtree,
};
use fs_ivl::Interval;
use fs_material::IsotropicElastic;
use fs_solver::norm2;
use fs_solver::op::LinearOp;
use std::ops::ControlFlow;

/// Bilinear nodal SDF matching `fs_topols::GridSdf` for the two-hole starting
/// plate of `examples/marquee/bracket-2d.fsim`.
struct NodalGridSdf {
    n: usize,
    phi: Vec<f64>,
}

impl NodalGridSdf {
    fn bracket_plate(level: u32) -> Self {
        let n = 1usize << level;
        let holes = [([0.35_f64, 0.5_f64], 0.12_f64), ([0.65_f64, 0.5_f64], 0.12_f64)];
        let mut phi = Vec::with_capacity((n + 1) * (n + 1));
        for j in 0..=n {
            for i in 0..=n {
                let x = i as f64 / n as f64;
                let y = j as f64 / n as f64;
                let value = holes
                    .iter()
                    .map(|&(center, radius)| radius - (x - center[0]).hypot(y - center[1]))
                    .fold(-1.0_f64, f64::max);
                phi.push(value);
            }
        }
        Self { n, phi }
    }

    fn node(&self, i: usize, j: usize) -> f64 {
        self.phi[i + j * (self.n + 1)]
    }

    fn locate(&self, p: [f64; 2]) -> (usize, usize, f64, f64) {
        let nf = self.n as f64;
        let x = (p[0] * nf).clamp(0.0, nf);
        let y = (p[1] * nf).clamp(0.0, nf);
        let ci = (x.floor() as usize).min(self.n - 1);
        let cj = (y.floor() as usize).min(self.n - 1);
        (ci, cj, x - ci as f64, y - cj as f64)
    }

    fn value_at(&self, p: [f64; 2]) -> f64 {
        let (ci, cj, xi, et) = self.locate(p);
        let v00 = self.node(ci, cj);
        let v10 = self.node(ci + 1, cj);
        let v01 = self.node(ci, cj + 1);
        let v11 = self.node(ci + 1, cj + 1);
        v00 * (1.0 - xi) * (1.0 - et)
            + v10 * xi * (1.0 - et)
            + v01 * (1.0 - xi) * et
            + v11 * xi * et
    }
}

impl CutSdf for NodalGridSdf {
    fn value(&self, p: [f64; 2]) -> f64 {
        self.value_at(p)
    }

    fn gradient(&self, p: [f64; 2]) -> [f64; 2] {
        let (ci, cj, xi, et) = self.locate(p);
        let v00 = self.node(ci, cj);
        let v10 = self.node(ci + 1, cj);
        let v01 = self.node(ci, cj + 1);
        let v11 = self.node(ci + 1, cj + 1);
        let inv_h = self.n as f64;
        [
            ((v10 - v00) * (1.0 - et) + (v11 - v01) * et) * inv_h,
            ((v01 - v00) * (1.0 - xi) + (v11 - v10) * xi) * inv_h,
        ]
    }

    fn enclose(&self, lo: [f64; 2], hi: [f64; 2]) -> Interval {
        let nf = self.n as f64;
        let ci0 = ((lo[0] * nf).floor().clamp(0.0, nf - 1.0)) as usize;
        let ci1 = (((hi[0] * nf).ceil().clamp(1.0, nf)) as usize)
            .max(ci0 + 1)
            .min(self.n);
        let cj0 = ((lo[1] * nf).floor().clamp(0.0, nf - 1.0)) as usize;
        let cj1 = (((hi[1] * nf).ceil().clamp(1.0, nf)) as usize)
            .max(cj0 + 1)
            .min(self.n);
        let mut vmin = f64::INFINITY;
        let mut vmax = f64::NEG_INFINITY;
        let h = 1.0 / nf;
        for cj in cj0..cj1 {
            for ci in ci0..ci1 {
                let (cx0, cy0) = (ci as f64 * h, cj as f64 * h);
                let (cx1, cy1) = (cx0 + h, cy0 + h);
                let xa = lo[0].max(cx0);
                let xb = hi[0].min(cx1);
                let ya = lo[1].max(cy0);
                let yb = hi[1].min(cy1);
                if xa > xb || ya > yb {
                    continue;
                }
                for p in [[xa, ya], [xb, ya], [xb, yb], [xa, yb]] {
                    let v = self.value_at(p);
                    vmin = vmin.min(v);
                    vmax = vmax.max(v);
                }
            }
        }
        if !vmin.is_finite() || !vmax.is_finite() {
            return Interval::WHOLE;
        }
        let pad = 1e-13 * (1.0 + vmin.abs().max(vmax.abs()));
        Interval::new(vmin - pad, vmax + pad)
    }
}

fn independent_true_residual_and_floor(
    operator: &fs_cutfem::CutElasticityOperator,
    x: &[f64],
) -> (f64, f64) {
    let rhs = operator.rhs();
    let mut applied = vec![0.0; rhs.len()];
    operator.apply(x, &mut applied);
    let r: Vec<f64> = rhs.iter().zip(&applied).map(|(b, ax)| b - ax).collect();
    let b_norm = norm2(rhs).max(f64::MIN_POSITIVE);
    let rel = norm2(&r) / b_norm;
    let mut sum = 0.0f64;
    for (row, bi) in rhs.iter().enumerate() {
        let (cols, vals) = operator.matrix().row(row);
        let mag = cols
            .iter()
            .zip(vals)
            .fold(bi.abs(), |acc, (&c, v)| v.abs().mul_add(x[c].abs(), acc));
        let scaled = mag / b_norm;
        sum = scaled.mul_add(scaled, sum);
    }
    (rel, f64::EPSILON * fs_math::det::sqrt(sum))
}

fn run_bracket(
    level: u32,
    tol: f64,
    max_iters: usize,
) -> (
    fs_cutfem::CutElasticityOperator,
    Result<fs_cutfem::CutElasticitySolution, CutFemError>,
) {
    let grid = Quadtree::uniform(level);
    let sdf = NodalGridSdf::bracket_plate(level);
    let material = IsotropicElastic::new(70e9, 0.3, 1.0).expect("bracket material");
    let clamp = |x: f64, _y: f64| x < 1e-9;
    let traction = |_: f64, _: f64| [0.0, -1_000_000.0];
    let support = EdgeBand::new(DesignBoxEdge::Right, 0.375, 0.625).expect("load band");
    let solver = CutElasticity {
        grid: &grid,
        sdf: &sdf,
        material: &material,
        nitsche_beta: 20.0,
        ghost_gamma: 0.5,
        stabilization_scaling: CutStabilizationScaling::LongitudinalModulus,
        quad_depth: 2,
        clamp: Some(&clamp),
        boundary_traction: None,
        traction_free_interface: true,
        solver_tol: tol,
        solver_max_iters: max_iters,
    };
    let zero = |_: f64, _: f64| [0.0, 0.0];
    let operator = solver
        .assemble_with_boundary_traction(
            &zero,
            &zero,
            BoundaryTraction::EdgeBand {
                support,
                value: &traction,
            },
        )
        .expect("bracket assembly");
    let solved = solver.solve_with_boundary_traction(
        &zero,
        &zero,
        BoundaryTraction::EdgeBand {
            support,
            value: &traction,
        },
    );
    (operator, solved)
}

#[test]
fn bracket_level_5_meets_1e12_and_matches_controlled_and_stalls_below_floor() {
    let (operator, solved) = run_bracket(5, 1e-12, 60_000);
    let sol = solved.expect("level-5 bracket meets 1e-12");
    assert_eq!(sol.dof_count(), 2_094);
    assert!(
        (sol.compliance() - 7.529_653).abs() < 1e-5,
        "unexpected level-5 compliance: {:.9}",
        sol.compliance()
    );
    assert!(sol.rel_residual < 1e-12, "level-5 residual {:e}", sol.rel_residual);

    let ControlFlow::Continue(controlled) = operator
        .solve_controlled(1e-12, 60_000, 32, |_| ControlFlow::<()>::Continue(()))
        .expect("controlled level-5 solve")
    else {
        panic!("unexpected break");
    };
    assert_eq!(
        controlled.coefficients().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        sol.coefficients().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(controlled.compliance().to_bits(), sol.compliance().to_bits());
    assert_eq!(controlled.iters(), sol.iters);
    assert_eq!(controlled.residual_claim(), sol.residual_claim());

    // Below f64 rounding on level 5, both canonical and controlled stall cleanly
    // inside the rounding floor without spending 60,000 iterations.
    let (op_tight, solved_tight) = run_bracket(5, 1e-30, 60_000);
    let tight = solved_tight.expect("level-5 below-floor solve accepts at rounding floor");
    let (true_rel, floor) = independent_true_residual_and_floor(&op_tight, tight.coefficients());
    assert!(tight.iters < 5_000, "stalled level-5 solve burned {} iters", tight.iters);
    assert!(tight.rel_residual > 1e-30 && tight.rel_residual <= floor, "{:e} vs {:e}", tight.rel_residual, floor);
    assert_eq!(tight.rel_residual.to_bits(), true_rel.to_bits());
    assert!(
        (tight.compliance() - sol.compliance()).abs() <= 1e-9 * sol.compliance(),
        "floor compliance {:.9} drifted from 1e-12 compliance {:.9}",
        tight.compliance(),
        sol.compliance()
    );
    let ControlFlow::Continue(controlled_tight) = op_tight
        .solve_controlled(1e-30, 60_000, 32, |_| ControlFlow::<()>::Continue(()))
        .expect("controlled level-5 below-floor solve")
    else {
        panic!("unexpected break");
    };
    assert_eq!(
        controlled_tight.coefficients().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        tight.coefficients().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(controlled_tight.residual_claim(), tight.residual_claim());

    // Genuinely unconverged solve (budget cut off well above the floor) is refused.
    let (_, refused) = run_bracket(5, 1e-12, 10);
    assert!(matches!(
        refused,
        Err(CutFemError::SolveNotConverged { iters: 10, rel_residual })
            if rel_residual.is_finite() && rel_residual > 1e-4
    ));
}

#[test]
#[ignore = "256x256 level-8 (~121k DOF) benchmark regression; run with --release -- --ignored --nocapture"]
fn bracket_level_8_accepts_stalled_rounding_floor_residual() {
    let start = std::time::Instant::now();
    let (operator, solved) = run_bracket(8, 1e-12, 60_000);
    let elapsed = start.elapsed();
    let sol = solved.expect("level-8 bracket must accept at its rounding floor");
    let (true_rel, floor) = independent_true_residual_and_floor(&operator, sol.coefficients());
    eprintln!(
        "level-8 bracket: dofs={} iters={} compliance={:.6} J rel_residual={:.3e} floor={:.3e} elapsed={:.2}s",
        sol.dof_count(),
        sol.iters,
        sol.compliance(),
        sol.rel_residual,
        floor,
        elapsed.as_secs_f64()
    );
    assert!(sol.dof_count() > 110_000 && sol.dof_count() < 130_000);
    assert!(
        sol.iters < 60_000,
        "level-8 solve must stall cleanly instead of exhausting 60,000 iters (got {})",
        sol.iters
    );
    assert!(
        sol.compliance() > 8.07 && sol.compliance() < 8.20,
        "unexpected level-8 compliance {:.6} J",
        sol.compliance()
    );
    assert_eq!(sol.rel_residual.to_bits(), true_rel.to_bits());
    assert!(
        sol.rel_residual < 1e-12 || sol.rel_residual <= floor,
        "attained residual {:e} must meet 1e-12 or floor {:e}",
        sol.rel_residual,
        floor
    );

    let ControlFlow::Continue(controlled) = operator
        .solve_controlled(1e-12, 60_000, 128, |_| ControlFlow::<()>::Continue(()))
        .expect("controlled level-8 solve must accept identically")
    else {
        panic!("unexpected break");
    };
    assert_eq!(controlled.compliance().to_bits(), sol.compliance().to_bits());
    assert_eq!(controlled.iters(), sol.iters);
    assert_eq!(controlled.residual_claim(), sol.residual_claim());
    assert_eq!(
        controlled.coefficients().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        sol.coefficients().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}
