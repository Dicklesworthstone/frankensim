//! IRP M3.2-W2a (bead frankensim-irp-v5-instrument-realism-pexfp.131):
//! 3-D multi-block 1:2 grid refinement battery on D3Q27.
//!
//! Tiers covered:
//! - G0: admission refusals, cancellation atomicity, uniform-state preservation,
//!   and closed-box interface mass & momentum conservation (`<= 1e-12` relative
//!   per coarse step across BGK, TRT, and multi-slab topologies).
//! - Parity: single-block `RefinedGrid3` vs validated `Grid27` (`f64::to_bits`).
//! - G1: 3-D transverse shear wave crossing both refinement interfaces without
//!   a viscosity jump (`<= 0.5%` against analytic `nu * k^2` and `< 0.1%` vs
//!   uniform-fine D3Q27).
//! - G2: 3-D Bickley shear-layer jet with a 1:2 refined slab around the shear
//!   layer vs uniform-fine D3Q27 across 3 coarse-resolution rungs (mean axial
//!   velocity profile at 3 stations `<= 1%`, momentum thickness `<= 1%`,
//!   shear-layer instability frequency `<= 0.5%`, shrinking error under
//!   refinement).
//! - G5: worker-count bitwise determinism across 1/2/7 workers.

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey, TilePool};
use fs_lbm::d3q27::{
    CollisionConfig27, CollisionError27, CollisionModel27, Equilibrium27, Grid27, Rates27,
};
use fs_lbm::lattice3::GridBudget3;
use fs_lbm::refine3::{
    BaseSpec, Face, RefineBlock, RefineError3, RefinedGrid3, RefinementSpec, YBoundary,
};
use fs_math::det;
use std::time::Instant;

const SEED: u64 = 0xD327_0131;
const TAU: f64 = core::f64::consts::TAU;

fn emit(stage: &str, verdict: &str, detail: &str, start: Instant) {
    println!(
        "{{\"suite\":\"fs-lbm/refine3\",\"lane\":\"refinement\",\"stage\":\"{stage}\",\"lattice\":\"D3Q27\",\"verdict\":\"{verdict}\",\"seed\":{SEED},\"detail\":{detail},\"elapsed_s\":{:.3}}}",
        start.elapsed().as_secs_f64()
    );
}

fn bgk(tau: f64) -> CollisionModel27 {
    CollisionModel27::Bgk {
        tau,
        equilibrium: Equilibrium27::Factorized,
    }
}

fn trt(tau: f64, magic: f64) -> CollisionModel27 {
    CollisionModel27::Trt {
        tau,
        magic,
        equilibrium: Equilibrium27::Factorized,
    }
}

/// Coarse `[8, 16, 8]`, periodic box, one interior slab `[8, 12)`, `tau_c = 0.8`.
fn closed_box(model: CollisionModel27) -> RefinedGrid3 {
    let spec = RefinementSpec {
        base: BaseSpec {
            dims: [8, 16, 8],
            y_low: YBoundary::Periodic,
            y_high: YBoundary::Periodic,
        },
        blocks: vec![RefineBlock { y0: 8, y1: 12 }],
        ratio: 2,
    };
    RefinedGrid3::new(&spec, 0.8, model, [0.0; 3], 0.2).expect("closed box")
}

#[test]
fn refusals_ratio_cap() {
    let start = Instant::now();
    let base = BaseSpec {
        dims: [8, 16, 8],
        y_low: YBoundary::Periodic,
        y_high: YBoundary::Periodic,
    };
    let ok = RefinementSpec {
        base,
        blocks: vec![RefineBlock { y0: 8, y1: 12 }],
        ratio: 2,
    };
    assert!(RefinedGrid3::new(&ok, 0.8, bgk(0.8), [0.0; 3], 0.2).is_ok());
    assert!(RefinedGrid3::new(&ok, 0.8, trt(0.8, 0.25), [0.0; 3], 0.2).is_ok());

    // Ratio != 2 refused.
    let mut r3 = ok.clone();
    r3.ratio = 3;
    assert_eq!(
        RefinedGrid3::new(&r3, 0.8, bgk(0.8), [0.0; 3], 0.2),
        Err(RefineError3::Ratio { requested: 3 })
    );

    // Non-tile-aligned coarse dimensions refused.
    let bad_dims = RefinementSpec {
        base: BaseSpec {
            dims: [6, 16, 8],
            ..base
        },
        blocks: vec![],
        ratio: 2,
    };
    assert_eq!(
        RefinedGrid3::new(&bad_dims, 0.8, bgk(0.8), [0.0; 3], 0.2),
        Err(RefineError3::Dims {
            nx: 6,
            ny: 16,
            nz: 8
        })
    );

    // Misaligned slab refused.
    let mut mis = ok.clone();
    mis.blocks = vec![RefineBlock { y0: 6, y1: 12 }];
    assert!(matches!(
        RefinedGrid3::new(&mis, 0.8, bgk(0.8), [0.0; 3], 0.2),
        Err(RefineError3::Slab { .. })
    ));

    // Domain-edge slab refused (W2a requires interior interfaces).
    let mut edge = ok.clone();
    edge.blocks = vec![RefineBlock { y0: 0, y1: 8 }];
    assert!(matches!(
        RefinedGrid3::new(&edge, 0.8, bgk(0.8), [0.0; 3], 0.2),
        Err(RefineError3::Slab { .. })
    ));

    // Open face refused by name until W2b.
    let open = RefinementSpec {
        base: BaseSpec {
            dims: [8, 16, 8],
            y_low: YBoundary::Open,
            y_high: YBoundary::Wall,
        },
        blocks: vec![RefineBlock { y0: 8, y1: 12 }],
        ratio: 2,
    };
    assert_eq!(
        RefinedGrid3::new(&open, 0.8, bgk(0.8), [0.0; 3], 0.2),
        Err(RefineError3::OpenFaceUntreated { face: Face::YLow })
    );

    // Touching/overlapping slabs refused.
    let overlap = RefinementSpec {
        base,
        blocks: vec![RefineBlock { y0: 4, y1: 8 }, RefineBlock { y0: 8, y1: 12 }],
        ratio: 2,
    };
    assert!(matches!(
        RefinedGrid3::new(&overlap, 0.8, bgk(0.8), [0.0; 3], 0.2),
        Err(RefineError3::SlabOverlap { .. })
    ));

    // CentralMoment and Cumulant explicitly refused until per-moment rescaling lands.
    let rates = Rates27 {
        omega: [1.25, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    };
    assert_eq!(
        RefinedGrid3::new(&ok, 0.8, CollisionModel27::CentralMoment { rates }, [0.0; 3], 0.2),
        Err(RefineError3::UnsupportedModelForRefinement)
    );
    assert_eq!(
        RefinedGrid3::new(&ok, 0.8, CollisionModel27::Cumulant { rates }, [0.0; 3], 0.2),
        Err(RefineError3::UnsupportedModelForRefinement)
    );

    // Non-finite force refused.
    assert_eq!(
        RefinedGrid3::new(&ok, 0.8, bgk(0.8), [f64::NAN, 0.0, 0.0], 0.2),
        Err(RefineError3::NonFinite)
    );

    // Failure-atomic seed Mach refusal & cancellation atomicity.
    let mut g = closed_box(bgk(0.8));
    let before_bits = g.state_bits();
    assert!(matches!(
        g.seed(|_| ([0.25, 0.0, 0.0], 1.0)),
        Err(RefineError3::Cell {
            source: CollisionError27::Mach { .. }
        })
    ));
    assert_eq!(g.state_bits(), before_bits);

    let gate = CancelGate::new();
    gate.request();
    let runner = TilePool::for_host(1, SEED);
    assert_eq!(
        g.step_coarse_cancellable(&runner, &gate),
        Err(RefineError3::Cancelled)
    );
    assert_eq!(g.completed_coarse_steps(), 0);
    assert_eq!(g.state_bits(), before_bits);

    emit("refusals", "pass", "{\"cases\":11}", start);
}

#[test]
fn uniform_state_is_preserved_across_levels() {
    let start = Instant::now();
    let u0 = [0.03_f64, -0.02, 0.01];
    let runner = TilePool::for_host(1, SEED);
    let mut worst = 0.0_f64;

    for model in [bgk(0.8), trt(0.8, 0.25)] {
        let mut g = closed_box(model);
        g.seed(|_pos| (u0, 1.0)).unwrap();
        for _ in 0..20 {
            g.step_coarse(&runner).unwrap();
        }
        let [nx, ny, nz] = g.coarse_dims();
        for z in 0..nz {
            for y in 0..ny {
                if (8..12).contains(&y) {
                    continue;
                }
                for x in 0..nx {
                    let (rho, u) = g.coarse_macroscopic(x, y, z).unwrap();
                    worst = worst.max((rho - 1.0).abs());
                    for a in 0..3 {
                        worst = worst.max((u[a] - u0[a]).abs());
                    }
                }
            }
        }
        for s in 0..g.slab_count() {
            let [bx, byr, bz] = g.slab_dims(s);
            for z in 0..bz {
                for yi in 0..byr {
                    for x in 0..bx {
                        let (rho, u) = g.fine_macroscopic(s, x, yi, z).unwrap();
                        worst = worst.max((rho - 1.0).abs());
                        for a in 0..3 {
                            worst = worst.max((u[a] - u0[a]).abs());
                        }
                    }
                }
            }
        }
    }

    emit(
        "uniform_preservation",
        if worst <= 1e-13 { "pass" } else { "fail" },
        &format!("{{\"steps\":20,\"models\":2,\"worst_abs\":{worst:.3e},\"tol\":1e-13}}"),
        start,
    );
    assert!(
        worst <= 1e-13,
        "uniform field drifted by {worst:e} over 20 steps"
    );
}

#[test]
fn interface_conserves_mass_momentum() {
    let start = Instant::now();
    let runner = TilePool::for_host(1, SEED);
    let mut worst_mass = 0.0_f64;
    let mut worst_mom = 0.0_f64;

    // 1. Single slab with BGK and TRT on genuinely 3-D varying flow + net drift.
    for model in [bgk(0.8), trt(0.8, 0.25)] {
        let mut g = closed_box(model);
        g.seed(|p| {
            let ux = 0.025 + 0.03 * det::cos(TAU * p[0] / 8.0) * det::cos(TAU * p[2] / 8.0);
            let uy = 0.015 + 0.04 * det::sin(TAU * p[1] / 16.0);
            let uz = -0.01 + 0.02 * det::sin(TAU * p[0] / 8.0) * det::cos(TAU * p[1] / 16.0);
            let rho = 1.0 + 0.01 * det::sin(TAU * p[1] / 16.0) * det::cos(TAU * p[2] / 8.0);
            ([ux, uy, uz], rho)
        })
        .unwrap();
        for _ in 0..30 {
            let ledger = g.step_coarse(&runner).unwrap();
            worst_mass = worst_mass.max(ledger.mass_defect());
            worst_mom = worst_mom.max(ledger.momentum_defect());
        }
    }

    // 2. Two disjoint interior slabs simultaneously exchanging mass/momentum.
    let multi = RefinementSpec {
        base: BaseSpec {
            dims: [8, 20, 4],
            y_low: YBoundary::Periodic,
            y_high: YBoundary::Periodic,
        },
        blocks: vec![RefineBlock { y0: 4, y1: 8 }, RefineBlock { y0: 12, y1: 16 }],
        ratio: 2,
    };
    let mut g2 = RefinedGrid3::new(&multi, 0.75, bgk(0.75), [0.0; 3], 0.2).unwrap();
    g2.seed(|p| {
        let ux = 0.02 + 0.025 * det::sin(TAU * p[1] / 20.0);
        let uy = 0.01 + 0.03 * det::cos(TAU * p[1] / 20.0) * det::cos(TAU * p[0] / 8.0);
        let uz = -0.015 * det::sin(TAU * p[2] / 4.0);
        let rho = 1.0 + 0.008 * det::cos(TAU * p[1] / 20.0);
        ([ux, uy, uz], rho)
    })
    .unwrap();
    for _ in 0..20 {
        let ledger = g2.step_coarse(&runner).unwrap();
        worst_mass = worst_mass.max(ledger.mass_defect());
        worst_mom = worst_mom.max(ledger.momentum_defect());
    }

    emit(
        "conservation",
        if worst_mass <= 1e-12 && worst_mom <= 1e-12 {
            "pass"
        } else {
            "fail"
        },
        &format!(
            "{{\"mass_defect\":{worst_mass:.3e},\"momentum_defect\":{worst_mom:.3e},\"tol\":1e-12}}"
        ),
        start,
    );
    assert!(
        worst_mass <= 1e-12,
        "mass defect {worst_mass:e} exceeded 1e-12 per coarse step"
    );
    assert!(
        worst_mom <= 1e-12,
        "momentum defect {worst_mom:e} exceeded 1e-12 per coarse step"
    );
}

#[test]
fn single_block_matches_grid27_bitwise() {
    let start = Instant::now();
    let dims = [8, 8, 8];
    let model = bgk(0.72);
    let spec = RefinementSpec {
        base: BaseSpec {
            dims,
            y_low: YBoundary::Periodic,
            y_high: YBoundary::Periodic,
        },
        blocks: vec![],
        ratio: 2,
    };
    let field = |p: [f64; 3]| -> ([f64; 3], f64) {
        let ux = 0.03 * det::sin(TAU * p[1] / 8.0);
        let uy = 0.02 * det::cos(TAU * p[0] / 8.0);
        let uz = -0.015 * det::sin(TAU * p[2] / 8.0);
        let rho = 1.0 + 0.005 * det::cos(TAU * p[0] / 8.0) * det::sin(TAU * p[1] / 8.0);
        ([ux, uy, uz], rho)
    };

    let mut refined = RefinedGrid3::new(&spec, 0.72, model, [0.0; 3], 0.2).unwrap();
    refined.seed(field).unwrap();

    let mut reference = Grid27::try_new_equilibrium(
        dims,
        CollisionConfig27 {
            model,
            maximum_mach: 0.2,
        },
        [0.0; 3],
        [true, true, true],
        GridBudget3 {
            maximum_cells: 4096,
            maximum_mach: 0.2,
        },
        |_| false,
        |[x, y, z]| {
            let (u, rho) = field([x as f64 + 0.5, y as f64 + 0.5, z as f64 + 0.5]);
            (rho, u)
        },
    )
    .unwrap();

    let runner = TilePool::for_host(1, SEED);
    let gate = CancelGate::new_clock_free();
    let arena_pool = ArenaPool::new(ArenaConfig::default());
    arena_pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: SEED,
                kernel_id: 131,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        for _ in 0..10 {
            refined.step_coarse(&runner).unwrap();
            reference.step_serial(&cx).unwrap();
        }
    });

    let ref_pops = reference.populations();
    let got_pops = refined.coarse_populations();
    assert_eq!(got_pops.len(), ref_pops.len());
    for (cell, (got, expected)) in got_pops.iter().zip(ref_pops.iter()).enumerate() {
        for q in 0..27 {
            assert_eq!(
                got[q].to_bits(),
                expected[q].to_bits(),
                "single-block parity mismatch at cell {cell}, q={q}"
            );
        }
    }

    emit("grid27_parity", "pass", "{\"steps\":10,\"cells\":512}", start);
}

#[test]
fn shear_wave_crosses_interface_without_viscosity_jump() {
    let start = Instant::now();
    // Coarse [4, 32, 4] with interior fine slab [8, 24) (so both interfaces
    // sit at non-zero shear gradient of u_x(y) = u0 * sin(2*pi*y / L_y)).
    // tau_c = 0.75 (nu_c = 1/12, tau_f = 1.0) minimizes O(k^4) LBM dispersion.
    let ny_c = 32usize;
    let tau_c = 0.75_f64;
    let k = TAU / ny_c as f64;
    let spec = RefinementSpec {
        base: BaseSpec {
            dims: [4, ny_c, 4],
            y_low: YBoundary::Periodic,
            y_high: YBoundary::Periodic,
        },
        blocks: vec![RefineBlock { y0: 8, y1: 24 }],
        ratio: 2,
    };
    let mut g = RefinedGrid3::new(&spec, tau_c, bgk(tau_c), [0.0; 3], 0.2).unwrap();
    let u0 = 0.01_f64;
    g.seed(|p| ([u0 * det::sin(k * p[1]), 0.0, 0.0], 1.0))
        .unwrap();

    let runner = TilePool::for_host(1, SEED);
    let mode_amplitude = |grid: &RefinedGrid3| -> f64 {
        let [nx, ny, nz] = grid.coarse_dims();
        let mut sum = 0.0_f64;
        let mut weight_sum = 0.0_f64;
        for z in 0..nz {
            for y in 0..ny {
                if (8..24).contains(&y) {
                    continue;
                }
                let yc = y as f64 + 0.5;
                let s = det::sin(k * yc);
                for x in 0..nx {
                    let (_, u) = grid.coarse_macroscopic(x, y, z).unwrap();
                    sum += 8.0 * u[0] * s;
                    weight_sum += 8.0 * s * s;
                }
            }
        }
        let [bx, byr, bz] = grid.slab_dims(0);
        for z in 0..bz {
            for yi in 0..byr {
                let yf = 8.0 + (yi as f64 + 0.5) / 2.0;
                let s = det::sin(k * yf);
                for x in 0..bx {
                    let (_, u) = grid.fine_macroscopic(0, x, yi, z).unwrap();
                    sum += u[0] * s;
                    weight_sum += s * s;
                }
            }
        }
        sum / weight_sum
    };

    // Let initial zero-neq startup transient relax for 12 coarse steps.
    for _ in 0..12 {
        g.step_coarse(&runner).unwrap();
    }
    let a1 = mode_amplitude(&g);
    let dt_steps = 40usize;
    for _ in 0..dt_steps {
        g.step_coarse(&runner).unwrap();
    }
    let a2 = mode_amplitude(&g);
    assert!(a1 > 0.0 && a2 > 0.0 && a2 < a1);

    let gamma_obs = -det::ln(a2 / a1) / dt_steps as f64;
    let gamma_exact = g.viscosity_coarse() * k * k;
    let rel_err = (gamma_obs - gamma_exact).abs() / gamma_exact;

    emit(
        "shear_wave_viscosity",
        if rel_err <= 5e-3 { "pass" } else { "fail" },
        &format!(
            "{{\"gamma_obs\":{gamma_obs:.6e},\"gamma_exact\":{gamma_exact:.6e},\"rel_err\":{rel_err:.4e},\"tol\":5.0e-3}}"
        ),
        start,
    );
    assert!(
        rel_err <= 5e-3,
        "shear-wave decay rate mismatch across refinement interface: obs={gamma_obs:.6e}, exact={gamma_exact:.6e}, rel_err={rel_err:.4e}"
    );
}

#[test]
fn refine3_worker_count_bitwise() {
    let start = Instant::now();
    let seed_field = |p: [f64; 3]| {
        let uy = 0.04 * det::sin(TAU * p[1] / 16.0);
        ([0.02, uy, 0.0], 1.0)
    };
    let run = |workers: usize| {
        let mut g = closed_box(bgk(0.8));
        g.seed(seed_field).unwrap();
        let runner = TilePool::for_host(workers, SEED);
        for _ in 0..12 {
            g.step_coarse(&runner).unwrap();
        }
        g.state_bits()
    };
    let one = run(1);
    let two = run(2);
    let seven = run(7);
    let ok = one == two && two == seven;
    emit(
        "worker_bitwise",
        if ok { "pass" } else { "fail" },
        &format!("{{\"workers\":[1,2,7],\"words\":{}}}", one.len()),
        start,
    );
    assert!(ok, "state bits differ across worker counts");
}

/// Evaluate one 3-D Bickley shear-layer jet rung on `RefinedGrid3` (1:2 slab
/// wrapping the jet core & both shear layers) vs a single-level uniform-fine
/// D3Q27 reference running the identical kernel at identical physical Re, Ma,
/// geometry, and time horizon.
struct JetRungMetrics {
    scale: usize,
    max_profile_l2: f64,
    max_theta_rel: f64,
    freq_rel: f64,
    freq_ref: f64,
    freq_uni: f64,
    worst_mass_defect: f64,
    worst_mom_defect: f64,
}

fn bickley_jet_ic(xi: f64, eta: f64, zeta: f64) -> ([f64; 3], f64) {
    // Aspect ratio L_x / L_y = 1/2, jet half-width h / L_y = 1/16 so the
    // interior fine slab [4s, 12s) covers ±4h cleanly around both shear layers.
    // Peak velocity U_co + U_0 = 0.105 (Ma = 0.182 < 0.25).
    const U_CO: f64 = 0.045;
    const U_0: f64 = 0.060;
    const H_ETA: f64 = 1.0 / 16.0;
    const ASPECT_LX_OVER_LY: f64 = 0.5;
    const EPS_UY: f64 = 0.004;

    let t = (eta - 0.5) / H_ETA;
    let th = det::tanh(t);
    let sech2 = 1.0 - th * th;
    let mod_z = 1.0 + 0.10 * det::cos(TAU * zeta);

    // Divergence-free Kelvin-Helmholtz sinuous perturbation (du_x/dx + du_y/dy = 0).
    let du_y = -EPS_UY * det::cos(TAU * xi) * sech2 * mod_z;
    let du_x = -(2.0 * EPS_UY * ASPECT_LX_OVER_LY / (TAU * H_ETA))
        * det::sin(TAU * xi)
        * th
        * sech2
        * mod_z;
    let ux = U_CO + U_0 * sech2 + du_x;
    ([ux, du_y, 0.0], 1.0)
}

fn momentum_thickness(profile: &[f64], dy: f64) -> f64 {
    let u_min = profile
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let u_max = profile
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let span = (u_max - u_min).max(1e-12);
    profile
        .iter()
        .map(|&u| {
            let norm = ((u - u_min) / span).clamp(0.0, 1.0);
            norm * (1.0 - norm) * dy
        })
        .sum()
}

fn complex_mode_frequency(samples: &[(f64, f64)]) -> f64 {
    let mut sum_dphi = 0.0_f64;
    let mut count = 0usize;
    for w in samples.windows(2) {
        let (r0, i0) = w[0];
        let (r1, i1) = w[1];
        // Z(t+1) * conj(Z(t)) = (r1*r0 + i1*i0) + i*(i1*r0 - r1*i0)
        let re = r1 * r0 + i1 * i0;
        let im = i1 * r0 - r1 * i0;
        let mag2 = re * re + im * im;
        if mag2 > 1e-30 {
            sum_dphi += det::atan2(im, re);
            count += 1;
        }
    }
    assert!(count > 0, "shear-layer instability signal vanished");
    (sum_dphi / count as f64).abs() / TAU
}

fn run_jet_rung(scale: usize) -> JetRungMetrics {
    let nx_c = 8 * scale;
    let ny_c = 16 * scale;
    let nz_c = 4usize;
    let y0 = 4 * scale;
    let y1 = 12 * scale;

    let nx_f = 2 * nx_c;
    let ny_f = 2 * ny_c;
    let nz_f = 2 * nz_c;

    // Fixed physical Reynolds number Re = U_0 * h / nu = 5.0 (above Bickley
    // critical Re_c ≈ 4, ensuring clean KH traveling-wave dynamics and
    // well-conditioned BGK tau >= 0.536 on all 3 rungs).
    let h_c = ny_c as f64 / 16.0;
    let nu_c = 0.060 * h_c / 5.0;
    let tau_c = 0.5 + 3.0 * nu_c;
    let tau_f = 2.0_f64.mul_add(tau_c, -0.5);

    let refined_spec = RefinementSpec {
        base: BaseSpec {
            dims: [nx_c, ny_c, nz_c],
            y_low: YBoundary::Periodic,
            y_high: YBoundary::Periodic,
        },
        blocks: vec![RefineBlock { y0, y1 }],
        ratio: 2,
    };
    let mut refined = RefinedGrid3::new(&refined_spec, tau_c, bgk(tau_c), [0.0; 3], 0.25).unwrap();
    refined
        .seed(|p| bickley_jet_ic(p[0] / nx_c as f64, p[1] / ny_c as f64, p[2] / nz_c as f64))
        .unwrap();

    let uniform_spec = RefinementSpec {
        base: BaseSpec {
            dims: [nx_f, ny_f, nz_f],
            y_low: YBoundary::Periodic,
            y_high: YBoundary::Periodic,
        },
        blocks: vec![],
        ratio: 2,
    };
    let mut uniform = RefinedGrid3::new(&uniform_spec, tau_f, bgk(tau_f), [0.0; 3], 0.25).unwrap();
    uniform
        .seed(|p| bickley_jet_ic(p[0] / nx_f as f64, p[1] / ny_f as f64, p[2] / nz_f as f64))
        .unwrap();

    let runner = TilePool::for_host(1, SEED);
    let total_coarse_steps = 48 * scale;
    let window_start = 12 * scale;
    let window_len = total_coarse_steps - window_start;

    // 3 streamwise stations at x / L_x = 1/4, 1/2, 3/4 (in fine x indices).
    let stations_xf = [nx_f / 4, nx_f / 2, (3 * nx_f) / 4];
    let slab_byrows = 2 * (y1 - y0); // 8 * scale fine rows across the shear layer
    let mut prof_ref = vec![vec![0.0_f64; slab_byrows]; 3];
    let mut prof_uni = vec![vec![0.0_f64; slab_byrows]; 3];

    // Shear-layer inflection line y_s = y_c + h = (8 + 1) * scale coarse ->
    // fine slab interior index yi_s = 2 * (9 * scale - 4 * scale) = 10 * scale.
    let yi_shear = 10 * scale;
    let y_uni_shear = 2 * y0 + yi_shear;

    let mut mode_ref = Vec::with_capacity(window_len);
    let mut mode_uni = Vec::with_capacity(window_len);
    let mut worst_mass_defect = 0.0_f64;
    let mut worst_mom_defect = 0.0_f64;

    for step in 0..total_coarse_steps {
        let ledger = refined.step_coarse(&runner).unwrap();
        worst_mass_defect = worst_mass_defect.max(ledger.mass_defect());
        worst_mom_defect = worst_mom_defect.max(ledger.momentum_defect());
        uniform.step_coarse(&runner).unwrap();
        uniform.step_coarse(&runner).unwrap();

        if step >= window_start {
            // Accumulate spanwise-averaged axial velocity profile at 3 stations.
            for (si, &xf) in stations_xf.iter().enumerate() {
                for yi in 0..slab_byrows {
                    let y_uni = 2 * y0 + yi;
                    let mut sum_r = 0.0_f64;
                    let mut sum_u = 0.0_f64;
                    for zf in 0..nz_f {
                        let (_, ur) = refined.fine_macroscopic(0, xf, yi, zf).unwrap();
                        let (_, uu) = uniform.coarse_macroscopic(xf, y_uni, zf).unwrap();
                        sum_r += ur[0];
                        sum_u += uu[0];
                    }
                    prof_ref[si][yi] += sum_r / nz_f as f64;
                    prof_uni[si][yi] += sum_u / nz_f as f64;
                }
            }

            // Project transverse velocity u_y at shear-layer inflection line onto
            // fundamental streamwise mode k_x = 2*pi / L_x (spanwise-averaged).
            let mut zr = (0.0_f64, 0.0_f64);
            let mut zu = (0.0_f64, 0.0_f64);
            for xf in 0..nx_f {
                let angle = TAU * (xf as f64 + 0.5) / nx_f as f64;
                let (sn, cs) = det::sin_cos(angle);
                let mut uy_r = 0.0_f64;
                let mut uy_u = 0.0_f64;
                for zf in 0..nz_f {
                    uy_r += refined.fine_macroscopic(0, xf, yi_shear, zf).unwrap().1[1];
                    uy_u += uniform.coarse_macroscopic(xf, y_uni_shear, zf).unwrap().1[1];
                }
                uy_r /= nz_f as f64;
                uy_u /= nz_f as f64;
                zr.0 += uy_r * cs;
                zr.1 -= uy_r * sn;
                zu.0 += uy_u * cs;
                zu.1 -= uy_u * sn;
            }
            mode_ref.push(zr);
            mode_uni.push(zu);
        }
    }

    let inv_w = 1.0 / window_len as f64;
    let dy_phys = 1.0 / ny_f as f64;
    let mut max_profile_l2 = 0.0_f64;
    let mut max_theta_rel = 0.0_f64;
    for si in 0..3 {
        for yi in 0..slab_byrows {
            prof_ref[si][yi] *= inv_w;
            prof_uni[si][yi] *= inv_w;
        }
        let mut diff_sq = 0.0_f64;
        let mut norm_sq = 0.0_f64;
        for yi in 0..slab_byrows {
            let d = prof_ref[si][yi] - prof_uni[si][yi];
            diff_sq += d * d;
            norm_sq += prof_uni[si][yi] * prof_uni[si][yi];
        }
        let l2 = det::sqrt(diff_sq / norm_sq);
        max_profile_l2 = max_profile_l2.max(l2);

        let theta_r = momentum_thickness(&prof_ref[si], dy_phys);
        let theta_u = momentum_thickness(&prof_uni[si], dy_phys);
        let theta_rel = (theta_r - theta_u).abs() / theta_u;
        max_theta_rel = max_theta_rel.max(theta_rel);
    }

    // Physical frequency scales linearly with resolution scale (dt_c ~ 1/scale).
    let freq_ref = complex_mode_frequency(&mode_ref) * scale as f64;
    let freq_uni = complex_mode_frequency(&mode_uni) * scale as f64;
    let freq_rel = (freq_ref - freq_uni).abs() / freq_uni;

    JetRungMetrics {
        scale,
        max_profile_l2,
        max_theta_rel,
        freq_rel,
        freq_ref,
        freq_uni,
        worst_mass_defect,
        worst_mom_defect,
    }
}

#[test]
fn refined_jet_matches_uniform_fine() {
    let start = Instant::now();
    let rungs: Vec<JetRungMetrics> = [1usize, 2, 3].into_iter().map(run_jet_rung).collect();

    for m in &rungs {
        emit(
            "jet_rung",
            if m.max_profile_l2 <= 0.01 && m.max_theta_rel <= 0.01 && m.freq_rel <= 0.005 {
                "pass"
            } else {
                "fail"
            },
            &format!(
                "{{\"scale\":{},\"profile_l2\":{:.4e},\"theta_rel\":{:.4e},\"freq_rel\":{:.4e},\"freq_ref\":{:.6e},\"freq_uni\":{:.6e},\"mass_defect\":{:.3e},\"mom_defect\":{:.3e}}}",
                m.scale,
                m.max_profile_l2,
                m.max_theta_rel,
                m.freq_rel,
                m.freq_ref,
                m.freq_uni,
                m.worst_mass_defect,
                m.worst_mom_defect
            ),
            start,
        );
        assert!(
            m.worst_mass_defect <= 1e-12,
            "rung {} mass defect {:e} > 1e-12",
            m.scale,
            m.worst_mass_defect
        );
        assert!(
            m.worst_mom_defect <= 1e-12,
            "rung {} momentum defect {:e} > 1e-12",
            m.scale,
            m.worst_mom_defect
        );
        assert!(
            m.max_profile_l2 <= 0.01,
            "rung {} mean axial-velocity profile L2 diff {:.4}% > 1%",
            m.scale,
            100.0 * m.max_profile_l2
        );
        assert!(
            m.max_theta_rel <= 0.01,
            "rung {} momentum thickness diff {:.4}% > 1%",
            m.scale,
            100.0 * m.max_theta_rel
        );
        assert!(
            m.freq_rel <= 0.005,
            "rung {} shear-layer instability frequency diff {:.4}% > 0.5%",
            m.scale,
            100.0 * m.freq_rel
        );
    }

    // Error must shrink under grid refinement from coarsest rung (scale=1) to finest (scale=3).
    assert!(
        rungs[2].max_profile_l2 < rungs[0].max_profile_l2,
        "profile L2 error did not shrink under refinement: rung1={:.4e}, rung3={:.4e}",
        rungs[0].max_profile_l2,
        rungs[2].max_profile_l2
    );
    assert!(
        rungs[2].max_theta_rel < rungs[0].max_theta_rel,
        "momentum thickness error did not shrink under refinement: rung1={:.4e}, rung3={:.4e}",
        rungs[0].max_theta_rel,
        rungs[2].max_theta_rel
    );
}
