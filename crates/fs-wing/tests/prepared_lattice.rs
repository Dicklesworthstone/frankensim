//! Verification tests for `fs_wing::prepared::PreparedLattice` (`3gc12.11.20.2`):
//! 1. Agreement with legacy `solve_weissinger_linear` and `solve_nonlinear`.
//! 2. Zero warm heap allocations under a thread-local counting `GlobalAlloc`.
//! 3. Elliptic planform (`AR >= 12`) emergent induced drag `CDi = CL^2 / (pi * AR)`.
//! 4. Biplane-with-canard nonlinear Newton closure converges in `<= 10` iterations.
//! 5. Freestream-independent `geometry_digest` and optional ground-plane mirror images.

use core::cell::Cell;
use core::f64::consts::PI;
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_wing::images::GroundPlane;
use fs_wing::nonlinear::{InfluenceOperator, StripRegime, StripSpec, solve_nonlinear};
use fs_wing::prepared::{
    GenericPanel, GenericSurface, PreparedLattice, PreparedNewtonControls, PreparedSolution,
};
use fs_wing::{Panel, SurfaceId, flat_surface, solve_weissinger_linear};
use std::alloc::{GlobalAlloc, Layout, System};

struct CountingAllocator;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: Forwarding counting allocator using `const` static TLS (zero heap allocations).
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACKING.with(|t| t.set(true));
    let out = f();
    TRACKING.with(|t| t.set(false));
    (
        out,
        ALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    )
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 1903,
                kernel_id: 202,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

const RHO: f64 = 1.294;
const V: f64 = 13.86;

fn freestream(alpha: f64) -> [f64; 3] {
    [V * alpha.cos(), 0.0, V * alpha.sin()]
}

fn biplane_with_canard() -> (Vec<Panel>, Vec<StripSpec>) {
    let mut p = flat_surface(SurfaceId::WingLower, 12.29, 1.981, 0.0, 0.0, 8, 2).unwrap();
    p.extend(flat_surface(SurfaceId::WingUpper, 12.29, 1.981, 0.0, -1.89, 8, 2).unwrap());
    p.extend(flat_surface(SurfaceId::CanardLower, 3.66, 0.76, 3.0, 0.3, 4, 2).unwrap());
    p.extend(flat_surface(SurfaceId::CanardUpper, 3.66, 0.76, 3.0, -0.46, 4, 2).unwrap());
    let mut strips = Vec::new();
    for surf in 0..2 {
        let base = surf * 16;
        for s in 0..8 {
            strips.push(StripSpec {
                panel_indices: vec![base + s, base + 8 + s],
                chord_m: 1.981,
                twist_rad: 0.0,
            });
        }
    }
    for surf in 0..2 {
        let base = 32 + surf * 8;
        for s in 0..4 {
            strips.push(StripSpec {
                panel_indices: vec![base + s, base + 4 + s],
                chord_m: 0.76,
                twist_rad: 0.03,
            });
        }
    }
    (p, strips)
}

fn camber_closure(_s: usize, alpha: f64) -> (f64, StripRegime) {
    let camber = 0.05;
    let attached = 2.0 * PI * (alpha + 2.0 * camber);
    let a = alpha.abs();
    if a <= 0.30 {
        (attached, StripRegime::Attached)
    } else if a < 0.45 {
        let t = (a - 0.30) / 0.15;
        let s = t * t * (3.0 - 2.0 * t);
        let sep = 1.98 * alpha.sin() * alpha.cos();
        (attached * (1.0 - s) + sep * s, StripRegime::Blended)
    } else {
        (1.98 * alpha.sin() * alpha.cos(), StripRegime::Separated)
    }
}

#[test]
fn g1_prepared_matches_legacy_linear_and_nonlinear_and_newton_le_10() {
    let (panels, strips) = biplane_with_canard();
    let vel = freestream(0.08);
    let leg_lin = solve_weissinger_linear(&panels, vel, RHO).unwrap();
    let op = InfluenceOperator::build(&panels, vel, RHO).unwrap();
    let leg_nl = solve_nonlinear(&op, &panels, &strips, vel, RHO, &camber_closure, None, None)
        .expect("legacy nonlinear biplane+canard converges");

    let mut lat = PreparedLattice::from_legacy(&panels, &strips, vel, None).unwrap();
    let mut sol = PreparedSolution::for_lattice(&lat);

    // 1. Geometry digest does not depend on wake/freestream direction.
    let lat_other_wake =
        PreparedLattice::from_legacy(&panels, &strips, freestream(0.20), None).unwrap();
    assert_eq!(lat.geometry_digest(), lat_other_wake.geometry_digest());

    // 2. Linear Weissinger-L agreement (within 1e-11 relative due to FMA order in LuWorkspace).
    lat.solve_linear_into(vel, RHO, &mut sol).unwrap();
    assert!(
        (sol.freestream_lift_n - leg_lin.total_lift_n).abs()
            <= 1.0e-11 * leg_lin.total_lift_n.abs().max(1.0),
        "linear lift diff: {} vs {}",
        sol.freestream_lift_n,
        leg_lin.total_lift_n
    );
    for (g_new, g_old) in sol.gamma.iter().zip(&leg_lin.gamma) {
        assert!(
            (g_new - g_old).abs() <= 1.0e-11 * g_old.abs().max(1.0),
            "gamma diff: {g_new} vs {g_old}"
        );
    }
    assert!(sol.condition_est > 1.0 && sol.condition_est.is_finite());
    assert!(
        sol.induced_drag_n > 0.0,
        "lifting lattice produces positive induced drag"
    );

    // 3. Nonlinear biplane+canard agreement AND Newton convergence in <= 10 iterations!
    with_cx(|cx| {
        lat.solve_nonlinear_into(
            vel,
            RHO,
            &camber_closure,
            None,
            PreparedNewtonControls::default(),
            cx,
            &mut sol,
        )
        .unwrap();
        assert!(
            sol.iterations <= 10,
            "expected <= 10 Newton iterations on biplane+canard, got {} (legacy Picard took {})",
            sol.iterations,
            leg_nl.iterations
        );
        assert!(
            (sol.freestream_lift_n - leg_nl.total_lift_n).abs()
                <= 1.0e-7 * leg_nl.total_lift_n.abs().max(1.0),
            "nonlinear lift diff: {} vs {}",
            sol.freestream_lift_n,
            leg_nl.total_lift_n
        );
        for (g_new, g_old) in sol.gamma.iter().zip(&leg_nl.gamma) {
            assert!(
                (g_new - g_old).abs() <= 1.0e-7 * g_old.abs().max(1.0),
                "nonlinear gamma diff: {g_new} vs {g_old}"
            );
        }
        assert_eq!(sol.branch_id_hex(), leg_nl.branch_id);

        // Also test near-stall / blended biplane+canard regime (alpha = 0.31 rad) <= 10 Newton iters.
        let vel_stall = freestream(0.31);
        lat.reprepare_wake(vel_stall, None, true).unwrap();
        lat.solve_nonlinear_into(
            vel_stall,
            RHO,
            &camber_closure,
            None,
            PreparedNewtonControls::default(),
            cx,
            &mut sol,
        )
        .unwrap();
        assert!(
            sol.iterations <= 10,
            "expected <= 10 Newton iterations on blended biplane+canard, got {}",
            sol.iterations
        );
    });
}

#[test]
fn g0_warm_linear_and_nonlinear_solves_zero_alloc() {
    let (panels, strips) = biplane_with_canard();
    let vel = freestream(0.08);
    let mut lat = PreparedLattice::from_legacy(&panels, &strips, vel, None).unwrap();
    let mut sol = PreparedSolution::for_lattice(&lat);
    let mut anchor = vec![0.0; panels.len()];
    let controls = PreparedNewtonControls::default();

    with_cx(|cx| {
        // Warm up Newton workspace once.
        lat.solve_nonlinear_into(vel, RHO, &camber_closure, None, controls, cx, &mut sol)
            .unwrap();
        anchor.copy_from_slice(&sol.gamma);

        // Measure warm linear solve, wake re-preparation (compute_condition = false),
        // and warm-started nonlinear Newton solve.
        let ((), count, bytes) = measure_allocs(|| {
            for alpha in [0.06_f64, 0.08, 0.11, 0.14] {
                let v = freestream(alpha);
                lat.solve_linear_into(v, RHO, &mut sol).unwrap();
                lat.solve_nonlinear_into(
                    v,
                    RHO,
                    &camber_closure,
                    Some(&anchor),
                    controls,
                    cx,
                    &mut sol,
                )
                .unwrap();
                anchor.copy_from_slice(&sol.gamma);
            }
            lat.reprepare_wake(freestream(0.10), None, false).unwrap();
            lat.solve_nonlinear_into(
                freestream(0.10),
                RHO,
                &camber_closure,
                Some(&anchor),
                controls,
                cx,
                &mut sol,
            )
            .unwrap();
        });
        assert_eq!(
            (count, bytes),
            (0, 0),
            "warm PreparedLattice solves performed {count} allocs ({bytes} bytes)"
        );
    });
}

#[test]
fn g1_elliptic_wing_ar16_induced_drag_matches_cl_sq_over_pi_ar() {
    // Cosine-spaced 48-panel single-row elliptic planform, AR = 16.
    // b = 16 m, S = (pi/4) * b * c0 => c0 = 4 * b / (pi * AR) = 4 / pi m.
    let n_span = 48_usize;
    let span = 16.0_f64;
    let ar = 16.0_f64;
    let c0 = 4.0 * span / (PI * ar);
    let area = 0.25 * PI * span * c0;
    assert!((span * span / area - ar).abs() < 1.0e-12);

    let surfaces = vec![GenericSurface::new(0, "elliptic_wing")];
    let mut panels = Vec::with_capacity(n_span);
    let mut strips = Vec::with_capacity(n_span);
    for k in 0..n_span {
        let th0 = PI * (k as f64) / (n_span as f64);
        let th1 = PI * ((k + 1) as f64) / (n_span as f64);
        let y0 = -0.5 * span * th0.cos();
        let y1 = -0.5 * span * th1.cos();
        let ym = 0.5 * (y0 + y1);
        let dy = y1 - y0;
        let eta = (2.0 * ym / span).clamp(-1.0, 1.0);
        let chord = c0 * (1.0 - eta * eta).sqrt();
        // Straight quarter-chord line at x = 0; control point at three-quarter chord x = -0.5 * chord.
        panels.push(GenericPanel {
            surface_index: 0,
            a: [0.0, y0, 0.0],
            b: [0.0, y1, 0.0],
            ctrl: [-0.5 * chord, ym, 0.0],
            normal: [0.0, 0.0, -1.0],
            width_m: dy,
        });
        strips.push(StripSpec {
            panel_indices: vec![k],
            chord_m: chord,
            twist_rad: 0.0,
        });
    }

    let rho = 1.225_f64;
    let v_mag = 20.0_f64;
    let alpha = 0.05_f64; // small angle, attached linear regime
    let vel = [v_mag * alpha.cos(), 0.0, v_mag * alpha.sin()];
    let q = 0.5 * rho * v_mag * v_mag;

    let mut lat = PreparedLattice::new(surfaces, panels, &strips, vel, None).unwrap();
    let mut sol = PreparedSolution::for_lattice(&lat);
    let thin = |_s: usize, a: f64| (2.0 * PI * a, StripRegime::Attached);

    with_cx(|cx| {
        lat.solve_nonlinear_into(
            vel,
            rho,
            &thin,
            None,
            PreparedNewtonControls::default(),
            cx,
            &mut sol,
        )
        .unwrap();
    });

    let cl = sol.wind_lift_n / (q * area);
    let cdi = sol.induced_drag_n / (q * area);
    let expected_cl = 2.0 * PI * alpha / (1.0 + 2.0 / ar);
    let expected_cdi = cl * cl / (PI * ar);
    let cl_rel = (cl - expected_cl).abs() / expected_cl;
    let cdi_rel = (cdi - expected_cdi).abs() / expected_cdi;
    assert!(
        cl_rel < 0.02,
        "elliptic AR=16 CL={cl:.6} vs Prandtl {expected_cl:.6} (rel={cl_rel:.4})"
    );
    assert!(
        cdi_rel < 0.03,
        "elliptic AR=16 CDi={cdi:.6e} vs CL^2/(pi*AR)={expected_cdi:.6e} (rel={cdi_rel:.4})"
    );

    // Optional ground image reduces induced drag and boosts lift at fixed alpha.
    let ground = GroundPlane::horizontal(2.0, 0.0, 0.0);
    lat.reprepare_wake(vel, Some(ground), true).unwrap();
    let mut sol_ge = PreparedSolution::for_lattice(&lat);
    with_cx(|cx| {
        lat.solve_nonlinear_into(
            vel,
            rho,
            &thin,
            None,
            PreparedNewtonControls::default(),
            cx,
            &mut sol_ge,
        )
        .unwrap();
    });
    assert!(
        sol_ge.wind_lift_n > sol.wind_lift_n,
        "ground effect raises lift"
    );
    let cl_ge = sol_ge.wind_lift_n / (q * area);
    let cdi_ge = sol_ge.induced_drag_n / (q * area);
    assert!(
        cdi_ge / (cl_ge * cl_ge) < cdi / (cl * cl),
        "ground effect lowers induced-drag factor CDi/CL^2"
    );
}
