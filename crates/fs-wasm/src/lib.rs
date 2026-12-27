//! fs-wasm — a thin browser surface over FrankenSim's pure numerical leaves.
//!
//! Every function here runs FrankenSim's real pure-Rust numerical stack just
//! targeted at `wasm32-unknown-unknown`; there are no mock results. A small
//! number of browser-safe campaign transcriptions avoid native-only support
//! code, and their contracts explicitly state where native/WASM bit identity
//! has not yet been established by a retained golden.
//!
//! Kernels surfaced: `fs-sparse` (sparse assembly + SpMV + CG), `fs-cheb`
//! (Chebyshev spectral + Orr–Sommerfeld), `fs-rand` (Philox streams + Sobol'
//! QMC), `fs-math` (strict elementary functions + error-free transforms),
//! `fs-ivl` (certified interval / Taylor-model arithmetic + exact geometric
//! predicates), `fs-ad` (forward-mode automatic differentiation), `fs-fft`
//! (real FFT), and `fs-la` (randomized SVD + symmetric eigensolve).
//!
//! The plain `pub fn`s below compile natively (rlib) and to wasm (cdylib). The
//! `#[wasm_bindgen]` layer at the bottom is compiled only for wasm32 and
//! exposes them to JavaScript as `Float64Array`-returning functions. Every
//! input is clamped to a safe range and every fallible kernel result is
//! folded to `NaN` / an empty vector — nothing here can trap at runtime.

use std::cell::RefCell;

use fs_ad::{Real, second_directional};
use fs_cheb::{Cheb1, orr_sommerfeld};
use fs_couple::render::{ControlDelta, ReedBoreVoice, RenderContext, RenderVoice};
use fs_couple::thin_plate::PlateBank;
use fs_duct::{Duct, Segment, Termination};
use fs_fft::RealFft;
use fs_ivl::{Interval, Sign, TaylorModel1, orient2d};
use fs_la::{eigen::jacobi_eigh, rand_nla::rsvd};
use fs_material::gas::{GasSpec, GasState};
use fs_math::{det, eft::two_sum};
use fs_rand::{StreamKey, qmc::Sobol};
use fs_scenario::BeatingReed;
use fs_sparse::{Coo, Csr};

// ---------------------------------------------------------------------------
// Tier-2 demos: bespoke 3D/WebGL-oriented computations, each still running the
// real compiled kernel math. Split into topical modules for readability; every
// public entry point is re-exported at the crate root and re-surfaced through
// the `#[wasm_bindgen]` layer at the bottom of this file.
// ---------------------------------------------------------------------------
/// Compile-time cryptographic build attestation for browser/Node schema and
/// freshness verification (`frankensim.wasm-build-attestation.v1`, Artifact M6).
#[must_use]
pub fn build_attestation() -> String {
    format!(
        "{{\"schema\":\"frankensim.wasm-build-attestation.v1\",\"crate_name\":\"{}\",\"feature_set\":\"{}\",\"git_head\":\"{}\",\"cargo_lock_blake3\":\"{}\",\"matdb_pack_schema_version\":1,\"built_at_utc\":\"{}\"}}",
        env!("CARGO_PKG_NAME"),
        env!("FRANKENSIM_BUILD_FEATURE_SET"),
        env!("FRANKENSIM_BUILD_GIT_HEAD"),
        env!("FRANKENSIM_BUILD_LOCK_BLAKE3"),
        env!("FRANKENSIM_BUILD_AT_UTC"),
    )
}

pub mod aeroacoustic_device;
pub mod brownian;
pub mod diffusion1d;
pub mod campaigns;
pub mod certified;
pub mod deep;
/// Consolidated packed CMA-ES ask/tell, learned policy rollout, and locomotion/manipulation browser surface.
pub mod dfo_viz;
pub mod dynamics;
pub mod flagships;
pub mod geom;
pub mod laminar_vessel;
/// Consolidated closed-form and kinematic mechanism browser screens (fs-flux, fs-conduction, fs-mbd).
pub mod mechanism_screens;
/// Consolidated multi-component dynamic mechanism browser boundaries (fs-system::mechanisms).
pub mod mechanism_systems;
pub mod pde;
pub mod philox_normals;
/// Consolidated 2D scalar-field rasterizer, toroidal FFT field stepper, and analytic screening surfaces.
pub mod viz_kernels;

pub use brownian::{
    BROWNIAN_MAX_OUTPUT_LEN, BROWNIAN_STREAM_KERNEL_ID, admit_brownian_checkpoint,
    admit_brownian_frames, admit_brownian_frames_window, brownian_frames, brownian_frames_admitted,
    brownian_frames_window,
};
pub use diffusion1d::{
    DIFFUSION1D_MAX_OUTPUT_LEN, DIFFUSION1D_MAX_TOTAL_STEPS, admit_diffusion1d_frames,
    assemble_zero_flux_laplacian, diffusion1d_frames, diffusion1d_frames_admitted, stability_ratio,
};
pub use campaigns::{
    anytimebo, flowcert, fluttercert, grammarforge, metamatcert, neuroshape, proofrobust,
    schedule_campaign, sensorforge, sensorforge_with_cx, trusspath,
};
pub use certified::mandelbrot_certified;
pub use deep::{
    betti_shapes, cmaes_trace, cutfem_quadtree, cyclic_symmetry, ffd_deform, gp_regression,
    hodge_decomposition, krylov_convergence, navier_stokes_cavity, optimal_transport,
};
pub use dynamics::{ga_motor_orbit, lorenz_points, symplectic_vs_euler};
pub use flagships::{run_frame, run_ornithoid, run_vessel};
pub use geom::{marching_cubes, sdf_volume};
pub use laminar_vessel::{LaminarVesselError, run_laminar_vessel};
pub use pde::{
    PDE_TEACHING_TOY_CLASSIFICATION, PDE_TEACHING_TOY_DISCLOSURES, fluid_frames, gray_scott_frames,
    pde_teaching_toy_manifest_json, topopt_frames, wave2d_frames,
};
pub use philox_normals::{
    admit_philox_normals, philox_normals, philox_normals_admitted, philox_normals_envelope_json,
    PHILOX_NORMALS_MAX_COUNT,
};

/// One admitted audio-rate callback block. The renderer keeps its state in the
/// calling browser/Apple thread and accepts one control-rate gesture between
/// successive blocks.
pub const INSTRUMENT_REED_BLOCK_SAMPLES: usize = 480;
/// The fixed sample rate of the exposed reed image.
pub const INSTRUMENT_REED_SAMPLE_RATE_HZ: u32 = 48_000;
const INSTRUMENT_REED_MAX_PRESSURE_PA: f64 = 8_000.0;
/// A sample is the pressure inside the bore. Under a rigid reed-lay closure
/// stop, standing-wave reflection against the closed mouthpiece can reach up to
/// twice the blowing pressure (`2 * p_mouth`), so full scale carries 2× headroom
/// over `INSTRUMENT_REED_MAX_PRESSURE_PA` to avoid hard-clipping strong notes.
const INSTRUMENT_REED_FULL_SCALE_PA: f64 = 2.0 * INSTRUMENT_REED_MAX_PRESSURE_PA;
const INSTRUMENT_REED_LINE_SAMPLES: usize = 4_800;

thread_local! {
    static INSTRUMENT_REED_CONTEXT: RefCell<Option<RenderContext>> = const { RefCell::new(None) };
}

fn new_instrument_reed_context() -> Option<RenderContext> {
    let air = GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).ok()?;
    let bore = Duct {
        segments: vec![Segment::Cylinder {
            radius: 0.0022,
            length: 0.50,
        }],
    };
    let reed = BeatingReed {
        rest_opening_m: 4.0e-4,
        width_m: 0.013,
        closing_pressure_pa: 6_000.0,
        blowing_pressure_pa: 2_800.0,
        attack_s: 0.008,
        mass_kg: 0.0,
        stiffness_n_m: 0.0,
        damping_ratio: 0.35,
    };
    let voice = ReedBoreVoice::new(
        &bore,
        &air,
        reed,
        Termination::UnflangedOpen,
        PlateBank::default(),
        1.0,
        INSTRUMENT_REED_SAMPLE_RATE_HZ,
        INSTRUMENT_REED_LINE_SAMPLES,
        None,
    )
    .ok()?;
    Some(RenderContext::new(
        vec![RenderVoice::ReedBore(voice)],
        INSTRUMENT_REED_BLOCK_SAMPLES,
    ))
}

/// Render one non-peak-normalized, mono floating-point PCM block from the
/// existing reed-bore kernel. `blowing_pressure_pa` is the single control-rate
/// gesture for this boundary; non-finite input refuses, while finite input is
/// clamped to the admitted `[0, 8000] Pa` budget. A refusal returns an empty
/// block and discards a potentially advanced context instead of publishing a
/// partial block.
///
/// This is a bounded interactive image only: it does not promote the reed to
/// `live_default` or stand in for the owner-adjudicated listening receipt.
pub fn run_instrument_reed(blowing_pressure_pa: f64) -> Vec<f64> {
    if !blowing_pressure_pa.is_finite() {
        return Vec::new();
    }
    let pressure_pa = blowing_pressure_pa.clamp(0.0, INSTRUMENT_REED_MAX_PRESSURE_PA);
    INSTRUMENT_REED_CONTEXT.with(|slot| {
        let mut stored = slot.borrow_mut();
        if stored.is_none() {
            *stored = new_instrument_reed_context();
        }
        let Some(context) = stored.as_mut() else {
            return Vec::new();
        };
        if context
            .apply_controls(&[ControlDelta::SetBlowingPressure {
                voice: 0,
                pressure_pa,
            }])
            .is_err()
        {
            return Vec::new();
        }
        let mut pressure = vec![0.0; INSTRUMENT_REED_BLOCK_SAMPLES];
        if context.block(&mut pressure).is_err() {
            *stored = None;
            return Vec::new();
        }
        pressure
            .into_iter()
            .map(|sample_pa| (sample_pa / INSTRUMENT_REED_FULL_SCALE_PA).clamp(-1.0, 1.0))
            .collect()
    })
}

/* ----------------------------------------------------------------------- */
/*  L1 · BEDROCK — sparse linear algebra: a real 2D Poisson solve           */
/* ----------------------------------------------------------------------- */

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Assemble the 5-point Laplacian (SPD, `-Δ` up to the `1/h²` scale) on an
/// `n×n` interior grid of the unit square with zero Dirichlet boundaries.
pub(crate) fn laplacian_5pt(n: usize) -> Csr {
    let m = n * n;
    let mut coo = Coo::new(m, m);
    let idx = |i: usize, j: usize| i * n + j;
    for i in 0..n {
        for j in 0..n {
            let k = idx(i, j);
            coo.push(k, k, 4.0);
            if i > 0 {
                coo.push(k, idx(i - 1, j), -1.0);
            }
            if i + 1 < n {
                coo.push(k, idx(i + 1, j), -1.0);
            }
            if j > 0 {
                coo.push(k, idx(i, j - 1), -1.0);
            }
            if j + 1 < n {
                coo.push(k, idx(i, j + 1), -1.0);
            }
        }
    }
    coo.assemble()
}

/// Conjugate gradients against a `Csr` operator (matrix-free via `spmv`).
pub(crate) fn cg(a: &Csr, b: &[f64], maxit: usize, tol: f64) -> Vec<f64> {
    let m = b.len();
    let mut x = vec![0.0f64; m];
    let mut r = b.to_vec();
    let mut p = r.clone();
    let mut ap = vec![0.0f64; m];
    let mut rs = dot(&r, &r);
    let bnorm = dot(b, b).sqrt().max(1e-30);
    for _ in 0..maxit {
        a.spmv(&p, &mut ap);
        let denom = dot(&p, &ap);
        if denom.abs() < 1e-300 {
            break;
        }
        let alpha = rs / denom;
        for i in 0..m {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let rs_new = dot(&r, &r);
        if rs_new.sqrt() / bnorm < tol {
            break;
        }
        let beta = rs_new / rs;
        for i in 0..m {
            p[i] = r[i] + beta * p[i];
        }
        rs = rs_new;
    }
    x
}

/// Solve `-Δu = f` on an `n×n` grid (two Gaussian sources) with conjugate
/// gradients on the assembled Laplacian. Returns the field row-major (`n*n`).
/// Real `fs-sparse` assembly + SpMV + a matrix-free CG.
pub fn poisson2d(n_in: usize) -> Vec<f64> {
    let n = n_in.clamp(3, 110);
    let m = n * n;
    let a = laplacian_5pt(n);
    let h = 1.0 / (n as f64 + 1.0);
    let mut b = vec![0.0f64; m];
    for i in 0..n {
        for j in 0..n {
            let x = (i as f64 + 1.0) * h;
            let y = (j as f64 + 1.0) * h;
            let g = |cx: f64, cy: f64, s: f64| {
                (-(((x - cx).powi(2) + (y - cy).powi(2)) / (2.0 * s * s))).exp()
            };
            b[i * n + j] = (g(0.32, 0.34, 0.10) - 0.85 * g(0.68, 0.66, 0.12)) * h * h * 60.0;
        }
    }
    cg(&a, &b, 600, 1e-9)
}

/// Explicit heat diffusion of an initial two-spot field, stepped with the real
/// Laplacian SpMV. Returns `frames` snapshots concatenated (`frames * n*n`) so
/// the browser can animate the diffusion in time.
pub fn heat_frames(n_in: usize, frames_in: usize, steps_per_frame_in: usize) -> Vec<f64> {
    let n = n_in.clamp(3, 96);
    let frames = frames_in.clamp(1, 240);
    let spf = steps_per_frame_in.clamp(1, 40);
    let m = n * n;
    let a = laplacian_5pt(n);
    // Initial condition: a hot and a cold blob.
    let mut u = vec![0.0f64; m];
    let h = 1.0 / (n as f64 + 1.0);
    for i in 0..n {
        for j in 0..n {
            let x = (i as f64 + 1.0) * h;
            let y = (j as f64 + 1.0) * h;
            let g = |cx: f64, cy: f64, s: f64| {
                (-(((x - cx).powi(2) + (y - cy).powi(2)) / (2.0 * s * s))).exp()
            };
            u[i * n + j] = g(0.3, 0.3, 0.07) - g(0.7, 0.68, 0.08);
        }
    }
    let dt = 0.20; // A has ~4 on the diagonal → 8 spectral bound → dt < 0.25.
    let mut au = vec![0.0f64; m];
    let mut out = Vec::with_capacity(frames * m);
    for _ in 0..frames {
        out.extend_from_slice(&u);
        for _ in 0..spf {
            a.spmv(&u, &mut au); // Au approximates (-Δu)·something ≥ 0
            for i in 0..m {
                u[i] -= dt * au[i];
            }
        }
    }
    out
}

/* ----------------------------------------------------------------------- */
/*  L1 · BEDROCK — Chebyshev spectral: hydrodynamic stability               */
/* ----------------------------------------------------------------------- */

/// Maximum temporal growth rate of plane Poiseuille flow at `(Re, α)` via a
/// Chebyshev-collocation Orr–Sommerfeld solve. Positive ⇒ unstable. Real
/// `fs-cheb` spectral eigensolve — the physics behind "the spout that never
/// dribbles."
pub fn orr_sommerfeld_max_growth(re: f64, alpha: f64, n_in: usize) -> f64 {
    let n = n_in.clamp(16, 120);
    orr_sommerfeld::max_growth(re, alpha, n).unwrap_or(f64::NAN)
}

/// A growth-rate curve `max_growth(Re)` at fixed `α`, sampled over
/// `[re_min, re_max]` in `steps` points — for a neutral-stability plot.
pub fn orr_sommerfeld_curve(
    alpha: f64,
    n_in: usize,
    re_min: f64,
    re_max: f64,
    steps_in: usize,
) -> Vec<f64> {
    let n = n_in.clamp(16, 100);
    let steps = steps_in.clamp(2, 400);
    (0..steps)
        .map(|k| {
            let t = k as f64 / ((steps - 1) as f64);
            let re = re_min + (re_max - re_min) * t;
            orr_sommerfeld::max_growth(re, alpha, n).unwrap_or(f64::NAN)
        })
        .collect()
}

/// The chosen smooth test function on `[-1, 1]`. `kind`:
/// 0 = Runge `1/(1+25x²)`, 1 = `sin(6x)`, 2 = `tanh(6x)`, 3 = `exp(-4x²)`.
/// All four resolve to machine precision well under 300 Chebyshev modes, so
/// the adaptive builder never exceeds its degree cap (no runtime trap).
fn cheb_testfn(kind: u32) -> impl Fn(f64) -> f64 {
    move |x: f64| match kind {
        0 => 1.0 / (1.0 + 25.0 * x * x),
        1 => (6.0 * x).sin(),
        2 => (6.0 * x).tanh(),
        _ => (-4.0 * x * x).exp(),
    }
}

/// Adaptive Chebyshev approximation of a chosen smooth test function on
/// `[-1,1]`, sampled at `samples` points, returning `[f, p, p']` interleaved
/// (`3 * samples`) so the browser can overlay the spectral fit and its exact
/// derivative on the truth. Real `fs-cheb` (DCT-based analysis + Clenshaw).
pub fn chebyshev_fit(kind: u32, samples_in: usize) -> Vec<f64> {
    // 256 modes resolve every listed test function; cap at 300 so the adaptive
    // builder's `n <= max_degree` guard never fires (it doubles 16→…→256).
    let max_degree = 300usize;
    let samples = samples_in.clamp(8, 1024);
    let f = cheb_testfn(kind);
    let cheb = Cheb1::build(&f, -1.0, 1.0, max_degree);
    let dcheb = cheb.differentiate();
    let mut out = Vec::with_capacity(samples * 3);
    for k in 0..samples {
        let x = -1.0 + 2.0 * (k as f64) / ((samples - 1) as f64);
        out.push(f(x));
        out.push(cheb.eval(x));
        out.push(dcheb.eval(x));
    }
    out
}

/// Magnitudes of the Chebyshev coefficients (spectral decay) of the same
/// smooth test function — the classic "spectral accuracy" fingerprint, one
/// value per retained mode (length = resolved degree + 1). Real `fs-cheb`.
pub fn chebyshev_spectrum(kind: u32) -> Vec<f64> {
    let max_degree = 300usize;
    let f = cheb_testfn(kind);
    Cheb1::build(&f, -1.0, 1.0, max_degree)
        .coeffs()
        .iter()
        .map(|c| c.abs())
        .collect()
}

/* ----------------------------------------------------------------------- */
/*  fs-ivl — a PROVEN enclosure via a Taylor model                          */
/* ----------------------------------------------------------------------- */

/// Certified enclosure of the nonlinear function `f(x) = exp(sin(x))` over a
/// domain `[center-radius, center+radius]`, built with a rigorous
/// [`TaylorModel1`] (polynomial part + outward-rounded Lagrange remainder).
///
/// Output layout (length `K + 2`, where `K = order`):
/// - `[0 .. K]`  — rigorous remainder WIDTH at expansion orders `1..=K`. This
///   is a *proven* upper bound on the truncation+rounding error, and it
///   shrinks like `O(w^{n+1})` as the order climbs (the convergence curve).
/// - `[K]`       — certified lower bound of `f` over the whole domain.
/// - `[K+1]`     — certified upper bound of `f` over the whole domain.
///
/// The last two bracket the TRUE range with a machine-checkable guarantee —
/// not a float estimate. Real `fs-ivl` interval + Taylor-model arithmetic.
/// Non-finite inputs or a bounded Taylor allocation refusal return an empty
/// vector, which carries no enclosure claim.
pub fn taylor_bound(center: f64, radius: f64, order_in: usize) -> Vec<f64> {
    if !center.is_finite() || !radius.is_finite() {
        return Vec::new();
    }
    let c = center.clamp(-3.0, 3.0);
    let r = radius.clamp(1.0e-3, 2.0);
    let k = order_in.clamp(1, 16);
    let dom = Interval::new(c - r, c + r);
    let mut out = Vec::new();
    if out.try_reserve_exact(k + 2).is_err() {
        return out;
    }
    let mut lo = f64::NAN;
    let mut hi = f64::NAN;
    for order in 1..=k {
        let Ok(x) = TaylorModel1::variable(dom, order) else {
            return Vec::new();
        };
        let Ok(f) = x.sin().and_then(|sine| sine.exp()) else {
            return Vec::new();
        }; // exp∘sin — genuinely nonlinear, non-monotone
        out.push(f.remainder().width());
        if order == k {
            let b = f.bound();
            lo = b.lo();
            hi = b.hi();
        }
    }
    out.push(lo);
    out.push(hi);
    out
}

/* ----------------------------------------------------------------------- */
/*  fs-ad — exact automatic differentiation vs finite differences           */
/* ----------------------------------------------------------------------- */

/// The differentiation test function `f(x) = sin(3x)·exp(-x²/4)`, written once
/// generic over `Real` so it runs on `f64` (primal) and on nested duals
/// (exact derivatives) from the SAME source — the fs-ad contract.
fn ad_testfn<T: Real>(x: T) -> T {
    let three = T::from_f64(3.0);
    let quarter = T::from_f64(0.25);
    (three * x).sin() * (-(x * x * quarter)).exp()
}

/// Exact value + first + second derivative of `f(x) = sin(3x)·exp(-x²/4)` at
/// `samples` points across `[xmin, xmax]`, via forward-mode AD through NESTED
/// dual numbers (fs-ad `second_directional`). No finite differences — these
/// derivatives are exact to machine precision.
///
/// Output layout: `4 * samples` values, interleaved per point as
/// `[x, f(x), f'(x), f''(x)]`.
pub fn autodiff_derivatives(xmin: f64, xmax: f64, samples_in: usize) -> Vec<f64> {
    let a = xmin.clamp(-20.0, 20.0);
    let b = xmax.clamp(-20.0, 20.0);
    let (a, b) = if a <= b { (a, b) } else { (b, a) };
    let samples = samples_in.clamp(2, 2048);
    let mut out = Vec::with_capacity(samples * 4);
    for i in 0..samples {
        let t = i as f64 / ((samples - 1) as f64);
        let x = a + (b - a) * t;
        let (f, d1, d2) = second_directional([x], [1.0], |v| ad_testfn(v[0]));
        out.push(x);
        out.push(f);
        out.push(d1);
        out.push(d2);
    }
    out
}

/// Finite-difference error of `f'(x0)` across a log-spaced sweep of step sizes
/// `h`, contrasted with automatic differentiation (which is exact). At each
/// `h`, the central difference `(f(x0+h) − f(x0−h)) / 2h` is compared against
/// the AD-exact derivative; the error curve is U-shaped — truncation error
/// falls as `h²`, then rounding error blows up as `1/h`, bottoming near
/// `√ε ≈ 1e-8`. AD has none of that: it is exact for every `h`.
///
/// Output layout: `2 * steps` values, interleaved as `[h, |fd_error|]`,
/// with `h` running log-spaced from `1e-1` down to `1e-13`. (AD's error is
/// ~machine epsilon and flat — the demo draws it as a reference line.)
pub fn finite_difference_error(x0: f64, steps_in: usize) -> Vec<f64> {
    let x = x0.clamp(-10.0, 10.0);
    let steps = steps_in.clamp(4, 400);
    let (_, dexact, _) = second_directional([x], [1.0], |v| ad_testfn(v[0]));
    let mut out = Vec::with_capacity(steps * 2);
    for i in 0..steps {
        let t = i as f64 / ((steps - 1) as f64);
        let h = 10.0f64.powf(-1.0 - 12.0 * t); // 1e-1 → 1e-13
        let fd = (ad_testfn(x + h) - ad_testfn(x - h)) / (2.0 * h);
        let err = (fd - dexact).abs();
        out.push(h);
        out.push(err.max(1.0e-18)); // floor keeps log-plots finite
    }
    out
}

/* ----------------------------------------------------------------------- */
/*  fs-la — randomized SVD of a smooth (numerically low-rank) kernel matrix  */
/* ----------------------------------------------------------------------- */

/// Randomized SVD (fs-la `rsvd`) of an `n×n` symmetric RBF kernel matrix
/// `A[i,j] = exp(-((i-j)/bw)²) + small symmetric noise` — a smooth,
/// numerically low-rank operator with fast-decaying spectrum. Returns the
/// TRUE top-`k` singular values (from a dense symmetric eigensolve,
/// `jacobi_eigh`) alongside the RANDOMIZED estimates, plus the rank-`k`
/// reconstruction error — randomized numerical linear algebra, in the browser.
///
/// Output layout (length `2*k + 1`):
/// - `[0 .. k]`     — true singular values, descending (|eigenvalues| of A).
/// - `[k .. 2k]`    — randomized singular values from `rsvd`, descending.
/// - `[2k]`         — relative Frobenius reconstruction error
///   `‖A − U diag(σ) Vᵀ‖_F / ‖A‖_F` at rank `k`.
pub fn randomized_svd(n_in: usize, rank_in: usize, seed_in: u32) -> Vec<f64> {
    let n = n_in.clamp(6, 64);
    let k = rank_in.clamp(1, n.min(16));
    let seed = seed_in as u64;
    // Build the symmetric RBF kernel + tiny symmetric noise (low-rank + noise).
    let bw = (n as f64 / 6.0).max(1.0);
    let noise_amp = 1.0e-3;
    let mut nz = StreamKey {
        seed,
        kernel: 0xF5_01,
        tile: 0,
    }
    .stream();
    let mut a = vec![0.0f64; n * n];
    for i in 0..n {
        for j in i..n {
            let d = (i as f64 - j as f64) / bw;
            let val = det::exp(-(d * d)) + noise_amp * nz.next_normal();
            a[i * n + j] = val;
            a[j * n + i] = val;
        }
    }
    // TRUE spectrum: symmetric eigenvalues → singular values are |λ|.
    let (evals, _) = jacobi_eigh(&a, n);
    let mut sv: Vec<f64> = evals.iter().map(|v| v.abs()).collect();
    sv.sort_by(|x, y| y.total_cmp(x)); // descending
    // RANDOMIZED SVD.
    let (u, sigma, v, _report) = rsvd(&a, n, n, k, 5, 2, seed ^ 0x9E37_79B9);
    let keep = sigma.len();
    // Rank-k reconstruction error (Frobenius, relative).
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let mut ak = 0.0f64;
            for l in 0..keep {
                ak += u[i * keep + l] * sigma[l] * v[j * keep + l];
            }
            let d = a[i * n + j] - ak;
            num += d * d;
            den += a[i * n + j] * a[i * n + j];
        }
    }
    let relerr = if den > 0.0 {
        (num / den).sqrt()
    } else {
        f64::NAN
    };
    let mut out = Vec::with_capacity(2 * k + 1);
    for i in 0..k {
        out.push(sv.get(i).copied().unwrap_or(0.0));
    }
    for i in 0..k {
        out.push(sigma.get(i).copied().unwrap_or(0.0));
    }
    out.push(relerr);
    out
}

/* ----------------------------------------------------------------------- */
/*  fs-fft — power spectrum of a synthetic multi-tone signal                 */
/* ----------------------------------------------------------------------- */

/// Power spectrum of a synthetic multi-tone signal plus Gaussian noise,
/// length `n` rounded to a power of two, computed with the real packed
/// real-input FFT (fs-fft `RealFft`). Three pure tones are injected; the
/// spectrum shows clean peaks at exactly their bins above the noise floor.
///
/// Output layout: `n/2 + 1` values — the per-bin power `|X[k]|²` for
/// `k = 0 ..= n/2` (bin `k` is frequency `k` cycles across the window).
pub fn fft_power_spectrum(n_in: usize, seed_in: u32) -> Vec<f64> {
    let mut n = n_in.clamp(64, 4096).next_power_of_two();
    if n > 4096 {
        n = 4096;
    }
    let seed = seed_in as u64;
    // Injected tones (bins strictly below n/2), with amplitudes.
    let k1 = (n / 32).max(2);
    let k2 = (n / 12).max(5);
    let k3 = (n / 6).max(11);
    let two_pi = 2.0 * std::f64::consts::PI;
    let mut nz = StreamKey {
        seed,
        kernel: 0xF5_02,
        tile: 0,
    }
    .stream();
    let mut sig = vec![0.0f64; n];
    for (j, s) in sig.iter_mut().enumerate() {
        let jf = j as f64;
        let nf = n as f64;
        *s = 1.0 * det::cos(two_pi * k1 as f64 * jf / nf)
            + 0.6 * det::cos(two_pi * k2 as f64 * jf / nf)
            + 0.8 * det::sin(two_pi * k3 as f64 * jf / nf)
            + 0.15 * nz.next_normal();
    }
    let spectrum = RealFft::new(n).forward(&sig);
    spectrum.iter().map(|c| c.norm_sq()).collect()
}

/* ----------------------------------------------------------------------- */
/*  fs-la — vibration modes of the 1D Laplacian (symmetric eigensolve)       */
/* ----------------------------------------------------------------------- */

/// The lowest `k` eigenpairs of the 1D Dirichlet Laplacian (the symmetric
/// tridiagonal `[-1, 2, -1]` on `n` interior nodes), from the dense
/// cyclic-Jacobi symmetric eigensolver (fs-la `jacobi_eigh`). The
/// eigenvectors are the exact discrete standing-wave / vibration modes — a
/// plucked string's harmonics — ready to animate.
///
/// Output layout (length `k + k*n`):
/// - `[0 .. k]` — the `k` smallest eigenvalues, ascending.
/// - then `k` blocks of `n` values each: eigenvector `m` occupies
///   `[k + m*n .. k + (m+1)*n]` (mode shape sampled at the `n` nodes).
pub fn laplacian_modes(n_in: usize, k_in: usize) -> Vec<f64> {
    let n = n_in.clamp(4, 80);
    let k = k_in.clamp(1, n.min(8));
    // Dense symmetric tridiagonal 1D Laplacian.
    let mut a = vec![0.0f64; n * n];
    for i in 0..n {
        a[i * n + i] = 2.0;
        if i + 1 < n {
            a[i * n + i + 1] = -1.0;
            a[(i + 1) * n + i] = -1.0;
        }
    }
    let (evals, evecs) = jacobi_eigh(&a, n);
    let mut out = Vec::with_capacity(k + k * n);
    for m in 0..k {
        out.push(evals.get(m).copied().unwrap_or(f64::NAN));
    }
    // eigenvectors are columns of the row-major evecs matrix.
    for m in 0..k {
        for i in 0..n {
            out.push(evecs[i * n + m]);
        }
    }
    out
}

/* ----------------------------------------------------------------------- */
/*  fs-rand — QMC vs Monte-Carlo convergence (π via the unit disk)           */
/* ----------------------------------------------------------------------- */

/// Convergence of a π estimate (fraction of points inside the unit quarter
/// disk, ×4) as the sample count grows, comparing plain pseudorandom Monte
/// Carlo (fs-rand Philox stream) against scrambled Sobol' quasi-Monte-Carlo
/// (fs-rand `Sobol::scrambled`, true Owen scrambling). QMC converges faster
/// than the `1/√N` MC rate — visibly, in the browser.
///
/// Output layout: `3 * steps` values, interleaved as `[N, mc_error, qmc_error]`
/// for `N = 2^6, 2^7, …, 2^max_log2` (so `steps = max_log2 − 5`). Errors are
/// `|estimate − π|`.
pub fn qmc_vs_mc(max_log2_in: usize, seed_in: u32) -> Vec<f64> {
    let lg = max_log2_in.clamp(8, 18);
    let seed = seed_in as u64;
    let nmax = 1u32 << lg;
    let sob = Sobol::scrambled(2, seed);
    let mut mc = StreamKey {
        seed,
        kernel: 0xF5_03,
        tile: 0,
    }
    .stream();
    let mut buf = [0.0f64; 2];
    let mut qmc_in = 0u64;
    let mut mc_in = 0u64;
    let pi = std::f64::consts::PI;
    let mut out = Vec::new();
    for i in 0..nmax {
        // QMC point.
        sob.point(i, &mut buf);
        if buf[0] * buf[0] + buf[1] * buf[1] < 1.0 {
            qmc_in += 1;
        }
        // MC point (two fresh uniforms).
        let mx = mc.next_f64();
        let my = mc.next_f64();
        if mx * mx + my * my < 1.0 {
            mc_in += 1;
        }
        // Record at every power-of-two checkpoint from 2^6 up.
        let count = i + 1;
        if count >= 64 && count.is_power_of_two() {
            let nf = count as f64;
            let mc_est = 4.0 * mc_in as f64 / nf;
            let qmc_est = 4.0 * qmc_in as f64 / nf;
            out.push(nf);
            out.push((mc_est - pi).abs());
            out.push((qmc_est - pi).abs());
        }
    }
    out
}

/* ----------------------------------------------------------------------- */
/*  fs-ivl — provably robust convex hull via EXACT geometric predicates      */
/* ----------------------------------------------------------------------- */

/// The exact convex hull of every integer lattice point inside a disk of the
/// given radius (a maximally-degenerate input: hull edges carry many exactly
/// collinear points that break naive floating-point hulls). Turn tests use
/// the adaptive-precision, provably-exact `orient2d` predicate (fs-ivl), so
/// the monotone-chain hull is correct with zero risk of the misordered /
/// self-crossing polygons a float cross-product produces on collinear input.
///
/// Output layout (a single flat array the viz slices):
/// - `[0]`                         — `P`, the number of input points.
/// - `[1 .. 1+2P]`                 — input points, interleaved `x,y`.
/// - `[1+2P]`                      — `H`, the number of hull vertices.
/// - `[2+2P .. 2+2P+2H]`           — hull vertices in counter-clockwise order,
///   interleaved `x,y` (strict hull: no collinear points on the edges).
pub fn robust_hull(radius_in: usize) -> Vec<f64> {
    let r = radius_in.clamp(2, 12) as i64;
    let r2 = r * r;
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for x in -r..=r {
        for y in -r..=r {
            if x * x + y * y <= r2 {
                pts.push((x as f64, y as f64));
            }
        }
    }
    let hull = convex_hull_exact(&pts);
    let mut out = Vec::with_capacity(1 + 2 * pts.len() + 1 + 2 * hull.len());
    out.push(pts.len() as f64);
    for &(x, y) in &pts {
        out.push(x);
        out.push(y);
    }
    out.push(hull.len() as f64);
    for &(x, y) in &hull {
        out.push(x);
        out.push(y);
    }
    out
}

/// Andrew's monotone-chain convex hull using the EXACT `orient2d` predicate
/// for every turn decision (strict hull — collinear boundary points dropped).
fn convex_hull_exact(points: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut p = points.to_vec();
    p.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    p.dedup();
    if p.len() <= 2 {
        return p;
    }
    // A left turn (strictly CCW) keeps the middle vertex; anything else pops.
    let keep = |o: (f64, f64), a: (f64, f64), b: (f64, f64)| -> bool {
        orient2d([o.0, o.1], [a.0, a.1], [b.0, b.1]) == Sign::Positive
    };
    let mut lower: Vec<(f64, f64)> = Vec::new();
    for &pt in &p {
        while lower.len() >= 2 {
            let o = lower[lower.len() - 2];
            let a = lower[lower.len() - 1];
            if keep(o, a, pt) {
                break;
            }
            lower.pop();
        }
        lower.push(pt);
    }
    let mut upper: Vec<(f64, f64)> = Vec::new();
    for &pt in p.iter().rev() {
        while upper.len() >= 2 {
            let o = upper[upper.len() - 2];
            let a = upper[upper.len() - 1];
            if keep(o, a, pt) {
                break;
            }
            upper.pop();
        }
        upper.push(pt);
    }
    // Drop each chain's last point (it is the first of the other).
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/* ----------------------------------------------------------------------- */
/*  fs-math — error-free transforms: exact vs naive summation                */
/* ----------------------------------------------------------------------- */

/// Deterministic compensated summation vs naive accumulation on a
/// catastrophically-cancelling series `[B, 1, 1, …, 1 (×count), −B]`, whose
/// exact sum is `count`. Naive left-to-right addition loses every `1` under
/// the huge `B` and returns `0`; the compensated sum — built on fs-math's
/// `two_sum` error-free transform (Kahan–Babuška) — recovers `count` exactly.
///
/// Output layout (length 5):
/// `[naive_sum, compensated_sum, true_value, |naive_error|, |compensated_error|]`.
pub fn compensated_sum(count_in: usize, log10_big_in: i32) -> Vec<f64> {
    let count = count_in.clamp(1, 4_000_000);
    let log10_big = log10_big_in.clamp(6, 300);
    let big = det::powi(10.0, log10_big);
    let truth = count as f64;

    let mut xs = Vec::with_capacity(count + 2);
    xs.push(big);
    xs.extend(std::iter::repeat_n(1.0, count));
    xs.push(-big);

    // Naive left-to-right accumulation.
    let mut naive = 0.0f64;
    for &x in &xs {
        naive += x;
    }
    // Compensated: accumulate the exact rounding error via two_sum.
    let mut s = 0.0f64;
    let mut c = 0.0f64;
    for &x in &xs {
        let (t, e) = two_sum(s, x);
        c += e;
        s = t;
    }
    let comp = s + c;

    vec![
        naive,
        comp,
        truth,
        (naive - truth).abs(),
        (comp - truth).abs(),
    ]
}

/* ----------------------------------------------------------------------- */
/*  The JavaScript boundary (wasm32 only)                                   */
#[cfg(test)]
mod tests {
    use super::dynamics::push_motor_image;
    use super::{INSTRUMENT_REED_BLOCK_SAMPLES, ga_motor_orbit, run_instrument_reed, taylor_bound};
    use fs_ga::{Motor, Pga, Point};

    #[cfg(not(target_arch = "wasm32"))]
    use fs_substrate::CapabilityProbe;
    #[cfg(not(target_arch = "wasm32"))]
    use std::time::Instant;

    #[test]
    fn taylor_bound_refuses_non_finite_inputs_without_trapping() {
        assert!(taylor_bound(f64::NAN, 1.0, 5).is_empty());
        assert!(taylor_bound(0.0, f64::INFINITY, 5).is_empty());
        assert_eq!(taylor_bound(0.0, 0.25, 5).len(), 7);
    }

    #[test]
    fn reed_block_refuses_non_finite_gestures_and_stays_pcm_bounded() {
        assert!(run_instrument_reed(f64::NAN).is_empty());
        let block = run_instrument_reed(2_800.0);
        assert_eq!(block.len(), INSTRUMENT_REED_BLOCK_SAMPLES);
        assert!(
            block
                .iter()
                .all(|sample| sample.is_finite() && sample.abs() <= 1.0)
        );
    }

    #[test]
    fn the_reeds_sound_is_heard_and_not_cut_off() {
        for blowing_pa in [2_800.0, 5_000.0, 6_800.0] {
            let (mut loudest, mut cut_off) = (0.0_f64, 0);
            for block in 0..100 {
                for sample in run_instrument_reed(blowing_pa) {
                    cut_off += usize::from(sample.abs() >= 1.0);
                    if block >= 50 {
                        loudest = loudest.max(sample.abs());
                    }
                }
            }
            println!("blown at {blowing_pa} Pa: loudest sample {loudest:.3}, {cut_off} cut off");
            assert_eq!(cut_off, 0, "at {blowing_pa} Pa");
            assert!(loudest > 0.1, "at {blowing_pa} Pa the loudest sample is {loudest}");
        }
    }

    /// Native measurement seam for the actual 480-sample public wrapper.
    ///
    /// This deliberately times the thread-local context, control application,
    /// output allocation, and PCM scaling in [`run_instrument_reed`]. It is
    /// not wasm32 or browser-performance evidence.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "heavy native wrapper budget minting; run in release on an identified host"]
    fn mint_native_instrument_reed_wrapper_budget_row() {
        const REPS: usize = 32;
        const BLOCKS_PER_REP: usize = 32;
        const PRESSURE_PA: f64 = 2_800.0;

        let cold_started = Instant::now();
        let cold_block = run_instrument_reed(PRESSURE_PA);
        let cold_first_call_seconds = cold_started.elapsed().as_secs_f64();
        assert_eq!(cold_block.len(), INSTRUMENT_REED_BLOCK_SAMPLES);
        assert!(
            cold_block
                .iter()
                .all(|sample| sample.is_finite() && (-1.0..=1.0).contains(sample))
        );

        // Warm the same thread-local context that the steady-state calls use.
        for _ in 0..BLOCKS_PER_REP {
            let block = run_instrument_reed(PRESSURE_PA);
            assert_eq!(block.len(), INSTRUMENT_REED_BLOCK_SAMPLES);
            assert!(
                block
                    .iter()
                    .all(|sample| sample.is_finite() && (-1.0..=1.0).contains(sample))
            );
        }

        let mut seconds = Vec::with_capacity(REPS);
        for _ in 0..REPS {
            let started = Instant::now();
            for _ in 0..BLOCKS_PER_REP {
                std::hint::black_box(run_instrument_reed(PRESSURE_PA));
            }
            seconds.push(started.elapsed().as_secs_f64());
        }
        let post_timing_block = run_instrument_reed(PRESSURE_PA);
        assert_eq!(post_timing_block.len(), INSTRUMENT_REED_BLOCK_SAMPLES);
        assert!(
            post_timing_block
                .iter()
                .all(|sample| sample.is_finite() && (-1.0..=1.0).contains(sample))
        );
        seconds.sort_by(f64::total_cmp);
        let median = seconds[seconds.len() / 2];
        let p25 = seconds[seconds.len() / 4];
        let p75 = seconds[(3 * seconds.len()) / 4];
        let dispersion = if median > 0.0 {
            (p75 - p25) / median
        } else {
            f64::INFINITY
        };
        let samples = (BLOCKS_PER_REP * INSTRUMENT_REED_BLOCK_SAMPLES) as f64;
        let samples_per_sec = samples / median;
        let headroom_at_48k = samples_per_sec / f64::from(super::INSTRUMENT_REED_SAMPLE_RATE_HZ);
        let median_block_deadline_ratio = (median / BLOCKS_PER_REP as f64) / 0.010;
        let nondebug_build = !cfg!(debug_assertions);
        // The binary can prove only this code-generation property, not the
        // exact Cargo invocation or profile identity. Keep the emitted row
        // diagnostic-only; an external retained `cargo test --release ...`
        // command receipt must adjudicate canonical eligibility.
        let admissible = false;

        assert!(
            nondebug_build,
            "wrapper budget rows require debug assertions disabled; use --release for the canonical lane"
        );
        assert!(samples_per_sec.is_finite() && samples_per_sec > 0.0);
        assert!(dispersion.is_finite() && dispersion >= 0.0);
        assert!(cold_first_call_seconds.is_finite() && cold_first_call_seconds > 0.0);
        assert!(headroom_at_48k > 1.0, "native wrapper is below real time");

        println!(
            "frankensim-host-native-wrapper-diagnostic-v1\ncold-first-call-seconds\t{cold_first_call_seconds:e}\nmedian-block-deadline-ratio\t{median_block_deadline_ratio:e}\n"
        );
        println!(
            "frankensim-budget-row-v1\nfixture\trun_instrument_reed host-native wrapper, massless-reed 2.2mm radiation-damped pipe, empty plate bank\nimage\twind-reed/interactive-wrapper-host-native\nstates\t1\nblock\t{}\nrate\t{}\nprofile\tdebug-assertions-disabled\nmachine\t{:016x}\nreps\t{}\nmedian-samples-per-sec\t{:e}\ndispersion\t{:e}\nheadroom-48k\t{:e}\nadmissible\t{}\n",
            INSTRUMENT_REED_BLOCK_SAMPLES,
            super::INSTRUMENT_REED_SAMPLE_RATE_HZ,
            CapabilityProbe::topology_only().fingerprint(),
            REPS,
            samples_per_sec,
            dispersion,
            headroom_at_48k,
            admissible,
        );
    }

    /// A refused motor sandwich must serialize as `NaN`, never as the
    /// untransformed seed: the seed is finite and bit-indistinguishable from a
    /// genuine identity image, so publishing it would assert "this is the
    /// motor's image of the seed" on a slot where no image exists.
    #[test]
    fn refused_motor_image_folds_to_nan_not_the_untransformed_seed() {
        // A zero even-subalgebra element is not a versor: the sandwich product
        // has zero weight, so `transform_point` refuses with `IdealPoint`.
        let degenerate = Motor(Pga::zero());
        let seed = Point::new(1.35, 0.0, 0.25);
        assert!(
            degenerate.transform_point(seed).is_err(),
            "the degenerate motor must refuse, or this test proves nothing"
        );

        let mut out = Vec::new();
        push_motor_image(&mut out, &degenerate, seed);
        assert_eq!(out.len(), 3, "one refused image is still one xyz slot");
        assert!(
            out.iter().all(|v| v.is_nan()),
            "a refusal must not be published as a coordinate: {out:?}"
        );

        // The shipped screw motor is a proper rigid motion, so the demo itself
        // publishes only finite coordinates — the fold changes nothing there.
        let coil = ga_motor_orbit(16, 240);
        assert_eq!(coil.len(), 2 + 240 * 16 * 3);
        assert!(
            coil[2..].iter().all(|v| v.is_finite()),
            "the fixed screw motor never refuses"
        );
    }
}

/* ----------------------------------------------------------------------- */

#[cfg(target_arch = "wasm32")]
mod wasm {
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    pub fn poisson2d(n: usize) -> Vec<f64> {
        super::poisson2d(n)
    }

    #[wasm_bindgen]
    pub fn heat_frames(n: usize, frames: usize, steps_per_frame: usize) -> Vec<f64> {
        super::heat_frames(n, frames, steps_per_frame)
    }

    #[wasm_bindgen]
    pub fn orr_sommerfeld_max_growth(re: f64, alpha: f64, n: usize) -> f64 {
        super::orr_sommerfeld_max_growth(re, alpha, n)
    }

    #[wasm_bindgen]
    pub fn orr_sommerfeld_curve(
        alpha: f64,
        n: usize,
        re_min: f64,
        re_max: f64,
        steps: usize,
    ) -> Vec<f64> {
        super::orr_sommerfeld_curve(alpha, n, re_min, re_max, steps)
    }

    #[wasm_bindgen]
    pub fn chebyshev_fit(kind: u32, samples: usize) -> Vec<f64> {
        super::chebyshev_fit(kind, samples)
    }

    #[wasm_bindgen]
    pub fn chebyshev_spectrum(kind: u32) -> Vec<f64> {
        super::chebyshev_spectrum(kind)
    }

    #[wasm_bindgen]
    pub fn taylor_bound(center: f64, radius: f64, order: usize) -> Vec<f64> {
        super::taylor_bound(center, radius, order)
    }

    #[wasm_bindgen]
    pub fn autodiff_derivatives(xmin: f64, xmax: f64, samples: usize) -> Vec<f64> {
        super::autodiff_derivatives(xmin, xmax, samples)
    }

    #[wasm_bindgen]
    pub fn finite_difference_error(x0: f64, steps: usize) -> Vec<f64> {
        super::finite_difference_error(x0, steps)
    }

    #[wasm_bindgen]
    pub fn randomized_svd(n: usize, rank: usize, seed: u32) -> Vec<f64> {
        super::randomized_svd(n, rank, seed)
    }

    #[wasm_bindgen]
    pub fn fft_power_spectrum(n: usize, seed: u32) -> Vec<f64> {
        super::fft_power_spectrum(n, seed)
    }

    #[wasm_bindgen]
    pub fn laplacian_modes(n: usize, k: usize) -> Vec<f64> {
        super::laplacian_modes(n, k)
    }

    #[wasm_bindgen]
    pub fn qmc_vs_mc(max_log2: usize, seed: u32) -> Vec<f64> {
        super::qmc_vs_mc(max_log2, seed)
    }

    #[wasm_bindgen]
    pub fn robust_hull(radius: usize) -> Vec<f64> {
        super::robust_hull(radius)
    }

    #[wasm_bindgen]
    pub fn compensated_sum(count: usize, log10_big: i32) -> Vec<f64> {
        super::compensated_sum(count, log10_big)
    }

    /* ------------------------------------------------------------------- */
    /*  Tier-2 demos (3D / WebGL): fields, meshes, trajectories             */
    /* ------------------------------------------------------------------- */

    #[wasm_bindgen]
    pub fn topopt_frames(nx: usize, ny: usize, iters: usize, volfrac: f64) -> Vec<f64> {
        super::topopt_frames(nx, ny, iters, volfrac)
    }

    #[wasm_bindgen]
    pub fn marching_cubes(res: usize, kind: u32, iso: f64) -> Vec<f64> {
        super::marching_cubes(res, kind, iso)
    }

    #[wasm_bindgen]
    pub fn sdf_volume(res: usize, kind: u32, t: f64) -> Vec<f64> {
        super::sdf_volume(res, kind, t)
    }

    #[wasm_bindgen]
    pub fn ga_motor_orbit(n_points: usize, steps: usize) -> Vec<f64> {
        super::ga_motor_orbit(n_points, steps)
    }

    #[wasm_bindgen]
    pub fn symplectic_vs_euler(steps: usize, dt: f64) -> Vec<f64> {
        super::symplectic_vs_euler(steps, dt)
    }

    #[wasm_bindgen]
    pub fn lorenz_points(steps: usize, dt: f64, rho: f64) -> Vec<f64> {
        super::lorenz_points(steps, dt, rho)
    }

    #[wasm_bindgen]
    pub fn wave2d_frames(n: usize, frames: usize, steps_per_frame: usize) -> Vec<f64> {
        super::wave2d_frames(n, frames, steps_per_frame)
    }

    #[wasm_bindgen]
    pub fn gray_scott_frames(n: usize, frames: usize, feed: f64, kill: f64) -> Vec<f64> {
        super::gray_scott_frames(n, frames, feed, kill)
    }

    #[wasm_bindgen]
    pub fn mandelbrot_certified(
        w: usize,
        h: usize,
        cx: f64,
        cy: f64,
        scale: f64,
        maxiter: usize,
    ) -> Vec<f64> {
        super::mandelbrot_certified(w, h, cx, cy, scale, maxiter)
    }

    #[wasm_bindgen]
    pub fn fluid_frames(n: usize, frames: usize) -> Vec<f64> {
        super::fluid_frames(n, frames)
    }

    #[wasm_bindgen]
    pub fn pde_teaching_toy_manifest_json() -> String {
        super::pde_teaching_toy_manifest_json()
    }

    /* ------------------------------------------------------------------- */
    /*  Tier-4 CAMPAIGN demos: evidence-bearing end-to-end pipelines        */
    /* ------------------------------------------------------------------- */

    #[wasm_bindgen]
    pub fn proofrobust(alpha: f64, sigma: f64, n: usize) -> Vec<f64> {
        super::proofrobust(alpha, sigma, n)
    }

    #[wasm_bindgen]
    pub fn metamatcert(n: usize, points: usize, rmax: f64) -> Vec<f64> {
        super::metamatcert(n, points, rmax)
    }

    #[wasm_bindgen]
    pub fn fluttercert(lo: f64, hi: f64, steps: usize) -> Vec<f64> {
        super::fluttercert(lo, hi, steps)
    }

    #[wasm_bindgen]
    pub fn schedule_campaign(
        windtunnel_latency: f64,
        design_b_mean: f64,
        stop_threshold: f64,
    ) -> Vec<f64> {
        super::schedule_campaign(windtunnel_latency, design_b_mean, stop_threshold)
    }

    #[wasm_bindgen]
    pub fn trusspath(nx: usize, ny: usize, gap_tol: f64) -> Vec<f64> {
        super::trusspath(nx, ny, gap_tol)
    }

    #[wasm_bindgen]
    pub fn sensorforge(threshold: f64, max_sensors: usize, b_prior_mean: f64) -> Vec<f64> {
        super::sensorforge(threshold, max_sensors, b_prior_mean)
    }

    #[wasm_bindgen]
    pub fn neuroshape(lift: f64, ring_r: f64, inner: f64) -> Vec<f64> {
        super::neuroshape(lift, ring_r, inner)
    }

    #[wasm_bindgen]
    pub fn grammarforge(match_tol: f64, simplify_radius_threshold: f64) -> Vec<f64> {
        super::grammarforge(match_tol, simplify_radius_threshold)
    }

    #[wasm_bindgen]
    pub fn anytimebo(max_iters: usize, delta: f64, alpha: f64) -> Vec<f64> {
        super::anytimebo(max_iters, delta, alpha)
    }

    #[wasm_bindgen]
    pub fn flowcert(steps: usize, tol: f64) -> Vec<f64> {
        super::flowcert(steps, tol)
    }

    #[wasm_bindgen]
    pub fn run_instrument_reed(blowing_pressure_pa: f64) -> Vec<f64> {
        super::run_instrument_reed(blowing_pressure_pa)
    }

    /// A build stamp so the page can prove it's running the real engine.
    #[wasm_bindgen]
    pub fn engine() -> String {
        "fs-wasm · FrankenSim numerical kernels (fs-sparse · fs-cheb · fs-rand · fs-ivl · \
         fs-ad · fs-fft · fs-la · fs-ga · fs-math)"
            .into()
    }

    /// JS result of a fallible brownian export. `envelope` is always present.
    /// `values` is empty only when `envelope` is a refusal; a successful call
    /// always has length `n_particles * (steps + 1) >= 2`.
    #[wasm_bindgen]
    pub struct BrownianJs {
        envelope: String,
        values: Vec<f64>,
    }

    #[wasm_bindgen]
    impl BrownianJs {
        #[wasm_bindgen(getter)]
        pub fn envelope(&self) -> String {
            self.envelope.clone()
        }

        #[wasm_bindgen(getter)]
        pub fn values(&self) -> Vec<f64> {
            self.values.clone()
        }
    }

    /// Admit-or-refuse JSON without packing the sample buffer as JSON numbers.
    #[wasm_bindgen]
    pub fn admit_brownian_frames(
        n_particles: usize,
        steps: usize,
        step_kernel: u32,
        seed: u64,
        diffusion: f64,
        dt: f64,
    ) -> String {
        match super::admit_brownian_frames(n_particles, steps, step_kernel, seed, diffusion, dt) {
            Ok(spec) => {
                let n = spec.n_particles() * (spec.steps() + 1);
                super::brownian::ok_envelope_json(&spec, n)
            }
            Err(r) => r.to_json(),
        }
    }

    /// One-shot frames. Refusals travel in `envelope`; `values` is then empty
    /// because the envelope names the refusal, not because the buffer is the
    /// refusal.
    #[wasm_bindgen]
    pub fn brownian_frames(
        n_particles: usize,
        steps: usize,
        step_kernel: u32,
        seed: u64,
        diffusion: f64,
        dt: f64,
    ) -> BrownianJs {
        match super::admit_brownian_frames(n_particles, steps, step_kernel, seed, diffusion, dt) {
            Ok(spec) => {
                let n = spec.n_particles() * (spec.steps() + 1);
                BrownianJs {
                    envelope: super::brownian::ok_envelope_json(&spec, n),
                    values: super::brownian_frames_admitted(&spec),
                }
            }
            Err(r) => BrownianJs {
                envelope: r.to_json(),
                values: Vec::new(),
            },
        }
    }

    /// JS result of `philox_normals`. Empty `values` only when `envelope` names
    /// a refusal or budget miss; the empty buffer is not itself the refusal.
    #[wasm_bindgen]
    pub struct PhiloxNormalsJs {
        envelope: String,
        values: Vec<f64>,
    }

    #[wasm_bindgen]
    impl PhiloxNormalsJs {
        #[wasm_bindgen(getter)]
        pub fn envelope(&self) -> String {
            self.envelope.clone()
        }

        #[wasm_bindgen(getter)]
        pub fn values(&self) -> Vec<f64> {
            self.values.clone()
        }
    }

    #[wasm_bindgen]
    pub fn admit_philox_normals(
        seed: u64,
        stream_kernel: u32,
        tile: u32,
        start_index: u64,
        count: usize,
    ) -> String {
        match super::admit_philox_normals(seed, stream_kernel, tile, start_index, count) {
            Ok(_) => format!(
                "{{\"ok\":{{\"kernel\":\"{}\",\"export\":\"philox_normals\"}}}}",
                fs_rand::philox_normals::KERNEL_VERSION
            ),
            Err(_) => super::philox_normals_envelope_json(
                seed,
                stream_kernel,
                tile,
                start_index,
                count,
            ),
        }
    }

    #[wasm_bindgen]
    pub fn philox_normals(
        seed: u64,
        stream_kernel: u32,
        tile: u32,
        start_index: u64,
        count: usize,
    ) -> PhiloxNormalsJs {
        match super::philox_normals(seed, stream_kernel, tile, start_index, count) {
            Ok(values) => PhiloxNormalsJs {
                envelope: super::philox_normals_envelope_json(
                    seed,
                    stream_kernel,
                    tile,
                    start_index,
                    count,
                ),
                values,
            },
            Err(_) => PhiloxNormalsJs {
                envelope: super::philox_normals_envelope_json(
                    seed,
                    stream_kernel,
                    tile,
                    start_index,
                    count,
                ),
                values: Vec::new(),
            },
        }
    }

    /// JS result of `diffusion1d_frames`. Empty `values` only when `envelope`
    /// names a refusal; the empty buffer is not itself the refusal.
    #[wasm_bindgen]
    pub struct Diffusion1dJs {
        envelope: String,
        values: Vec<f64>,
    }

    #[wasm_bindgen]
    impl Diffusion1dJs {
        #[wasm_bindgen(getter)]
        pub fn envelope(&self) -> String {
            self.envelope.clone()
        }

        #[wasm_bindgen(getter)]
        pub fn values(&self) -> Vec<f64> {
            self.values.clone()
        }
    }

    #[wasm_bindgen]
    pub fn admit_diffusion1d_frames(
        n: usize,
        frames: usize,
        steps_per_frame: usize,
        diffusion: f64,
        dx: f64,
        dt: f64,
        profile: u32,
    ) -> String {
        match super::admit_diffusion1d_frames(n, frames, steps_per_frame, diffusion, dx, dt, profile)
        {
            Ok(spec) => super::diffusion1d::ok_envelope_json(&spec, spec.frames() * spec.n()),
            Err(r) => r.to_json(),
        }
    }

    #[wasm_bindgen]
    pub fn diffusion1d_frames(
        n: usize,
        frames: usize,
        steps_per_frame: usize,
        diffusion: f64,
        dx: f64,
        dt: f64,
        profile: u32,
    ) -> Diffusion1dJs {
        match super::admit_diffusion1d_frames(n, frames, steps_per_frame, diffusion, dx, dt, profile)
        {
            Ok(spec) => match super::diffusion1d_frames_admitted(&spec) {
                Ok(values) => Diffusion1dJs {
                    envelope: super::diffusion1d::ok_envelope_json(&spec, values.len()),
                    values,
                },
                Err(r) => Diffusion1dJs {
                    envelope: r.to_json(),
                    values: Vec::new(),
                },
            },
            Err(r) => Diffusion1dJs {
                envelope: r.to_json(),
                values: Vec::new(),
            },
        }
    }

    #[wasm_bindgen]
    pub fn build_attestation() -> String {
        super::build_attestation()
    }
}
