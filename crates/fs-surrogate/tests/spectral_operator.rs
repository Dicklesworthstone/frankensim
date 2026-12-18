//! End-to-end verification of Artifacts G7 & G9 in `fs-surrogate`:
//! - Depth-2/3 Truncated Rough-Path Signatures (reparameterization invariance +
//!   out-of-order hybrid event rejection via Lévy signed area);
//! - Pure-Rust `fs-cheb` / `fs-fft` 1D, 2D, and periodic Fourier spectral
//!   operator surrogates (spectral convergence, strict `Estimate`-only
//!   authority, `ModelForm` uncertainty, fail-closed `fs-regime` & drift-guard
//!   refusals);
//! - L4 `SpectralWarmStartPredictor` implementing L3
//!   `fs_system::safeguarded_newton::WarmStartPredictor` on a real 16-node
//!   nonlinear conduction + Stefan-Boltzmann radiation (`T^4`) BVP (`>= 5x`
//!   Newton iteration reduction in-distribution + exact residual `<= 1e-11` +
//!   bit-exact classical fallback when out-of-hull or poisoned).

use fs_evidence::NumericalKind;
use fs_evidence::uncertainty::EngineeringUncertaintyKind;
use fs_surrogate::{
    AdaptiveGuardConfig, AdaptiveSurrogateGuard, ChebSpectralOperator1d, ChebSpectralOperator2d,
    ExtrapolationPolicy, FourierSpectralOperator1d, OutOfRegimeRefusal, RoughPathSignature,
    SignatureHull, SpectralWarmStartPredictor,
};
use fs_system::safeguarded_newton::{
    SafeguardedNewtonWork, WarmStartContext, WarmStartOutcome, WarmStartPredictor, WarmStartRefusal,
};

// Analytic 1D parametric fin heat-conduction solution with Robin/Biot parameter:
// -T'' + m^2 (T - T_inf) = 0, T(0) = 1, T'(1) + Bi * T(1) = 0, m = sqrt(Bi).
fn heat_conduction_1d_truth(bi: f64, x: f64) -> f64 {
    let m = bi.sqrt();
    let num = m * (m * (1.0 - x)).cosh() + bi * (m * (1.0 - x)).sinh();
    let den = m * m.cosh() + bi * m.sinh();
    num / den
}

// Analytic 2D smooth parametric thermal-conduction solution on [0, 1]^2:
// u(x, y; p) = exp(-p * (0.3 * x^2 + 0.25 * y^2)) * cos(0.7 * x) * cos(0.5 * y) + 0.2 * p / (1 + x + y)
fn heat_conduction_2d_truth(p: f64, x: f64, y: f64) -> f64 {
    (-p * (0.3 * x * x + 0.25 * y * y)).exp() * (0.7 * x).cos() * (0.5 * y).cos()
        + 0.2 * p / (1.0 + x + y)
}

// Analytic periodic 1D azimuthal heat-conduction ring solution on [0, 2*pi):
fn periodic_ring_heat_truth(p: f64, theta: f64) -> f64 {
    let denom = 1.0 + 0.25 * p;
    1.0 / denom
        + (0.4 * theta.cos() + 0.25 * (2.0 * theta - 0.3).sin()) / (1.0 + 0.5 * p)
        + 0.1 * (3.0 * theta).cos() / (1.0 + p * p)
}

// Solve the 16-node nonlinear 1D conduction + Stefan-Boltzmann radiation BVP:
//   k_eff * (2*T_i - T_{i-1} - T_{i+1}) + rad * (T_i^4 - T_wall^4) - q_load * s_i = 0
// with Dirichlet boundaries T_left = T_right = 300 K.
// Dimensionless O(1) balance (scaled by 1e-4 W^-1 so ||F(T)||_inf <= 1e-12
// is a true 1e-12 relative energy balance residual well above f64 ULP):
const N_NODES: usize = 16;
const T_WALL: f64 = 300.0;
const K_EFF: f64 = 1.8e-3;
const RAD_COEFF: f64 = 2.0e-13;

fn bvp_source(x: f64, q_load: f64) -> f64 {
    // Smooth sinusoidal heat-flux profile vanishing at the cooled Dirichlet walls.
    q_load * 0.65 * (std::f64::consts::PI * x).sin()
}

/// T^4 with the multiply order `fs_math::det::powi(x, 4)` pins, (x*x)*(x*x):
/// `f64::powi` rounding depends on the optimization level (bead 4xnt).
fn pow4(x: f64) -> f64 {
    let x2 = x * x;
    x2 * x2
}

fn eval_nonlinear_cht_bvp(t: &[f64], residual: &mut [f64], xs: &[f64], q_load: f64) {
    let n = t.len();
    let t_wall_4 = pow4(T_WALL);
    for i in 0..n {
        let t_l = if i == 0 { T_WALL } else { t[i - 1] };
        let t_r = if i + 1 == n { T_WALL } else { t[i + 1] };
        let ti = t[i];
        residual[i] = K_EFF * (2.0 * ti - t_l - t_r) + RAD_COEFF * (pow4(ti) - t_wall_4)
            - bvp_source(xs[i], q_load);
    }
}

// Exact tridiagonal Thomas solver for J(T) dx = -F(T).
fn step_nonlinear_cht_bvp(t: &[f64], residual: &[f64], step: &mut [f64]) -> bool {
    let n = t.len();
    let mut diag = vec![0.0_f64; n];
    let mut rhs = vec![0.0_f64; n];
    let sub = -K_EFF;
    let sup = -K_EFF;
    for i in 0..n {
        diag[i] = 2.0 * K_EFF + 4.0 * RAD_COEFF * t[i].powi(3);
        rhs[i] = -residual[i];
    }
    for i in 1..n {
        if diag[i - 1].abs() < 1e-30 {
            return false;
        }
        let m = sub / diag[i - 1];
        diag[i] -= m * sup;
        rhs[i] -= m * rhs[i - 1];
    }
    if diag[n - 1].abs() < 1e-30 {
        return false;
    }
    step[n - 1] = rhs[n - 1] / diag[n - 1];
    for i in (0..(n - 1)).rev() {
        step[i] = (rhs[i] - sup * step[i + 1]) / diag[i];
    }
    step.iter().all(|v| v.is_finite())
}

fn solve_bvp_exact_profile(xs: &[f64], q_load: f64) -> Vec<f64> {
    let unknowns: Vec<usize> = (0..xs.len()).collect();
    let is_temp = vec![true; xs.len()];
    let mut t = vec![T_WALL; xs.len()];
    let mut work = SafeguardedNewtonWork::new(xs.len());
    work.set_merit_weights(&vec![1.0; xs.len()], &vec![1.0e-12; xs.len()], 1.0e-12);
    let ctx = WarmStartContext {
        dt_s: 1.0,
        time_s: 0.0,
        parameters: &[q_load],
        block_id: 0,
    };
    let rep = work
        .solve_with_optional_warm_start::<SpectralWarmStartPredictor, (), _, _>(
            None,
            &ctx,
            &unknowns,
            &is_temp,
            &mut t,
            64,
            1e-12,
            |u, r| {
                eval_nonlinear_cht_bvp(u, r, xs, q_load);
                Ok(None)
            },
            |u, r, s| Ok(step_nonlinear_cht_bvp(u, r, s)),
        )
        .expect("truth BVP solve");
    assert!(rep.converged, "truth BVP failed to converge for q={q_load}");
    t
}

fn eval_bvp_continuous(q_load: f64, x: f64) -> f64 {
    let xs: Vec<f64> = (1..=N_NODES)
        .map(|i| i as f64 / (N_NODES as f64 + 1.0))
        .collect();
    let sol = solve_bvp_exact_profile(&xs, q_load);
    // Exact C^inf discrete-sine interpolant through all N_NODES interior nodes
    // with Dirichlet boundary T(0) = T(1) = T_WALL: reproduces sol[i] exactly
    // at every x = xs[i] while remaining smooth for Chebyshev spectral fitting.
    let m = (N_NODES + 1) as f64;
    let scale = 2.0 / m;
    let mut t = T_WALL;
    for k in 1..=N_NODES {
        let mut ak = 0.0_f64;
        for (idx, &ti) in sol.iter().enumerate() {
            let j = (idx + 1) as f64;
            ak += (ti - T_WALL) * (std::f64::consts::PI * (k as f64) * j / m).sin();
        }
        t += (scale * ak) * (std::f64::consts::PI * (k as f64) * x).sin();
    }
    t
}

#[test]
fn rough_path_signature_is_reparameterization_invariant_and_catches_out_of_order_events() {
    // 3-channel hybrid kitchen event trace: [thermostat_cmd, door_open, boiling_spike]
    // Nominal sequence: thermostat ramps first (0 -> 1), THEN door opens (0 -> 1), THEN boiling spikes.
    let nominal_trace = vec![
        vec![0.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0],
        vec![1.0, 1.0, 0.0],
        vec![1.0, 1.0, 1.0],
    ];
    // Monotone non-uniform time reparameterization / subdivision of the exact same path.
    let reparam_trace = vec![
        vec![0.0, 0.0, 0.0],
        vec![0.2, 0.0, 0.0],
        vec![0.73, 0.0, 0.0],
        vec![1.0, 0.0, 0.0],
        vec![1.0, 0.41, 0.0],
        vec![1.0, 1.0, 0.0],
        vec![1.0, 1.0, 0.15],
        vec![1.0, 1.0, 0.88],
        vec![1.0, 1.0, 1.0],
    ];

    let sig_nom = RoughPathSignature::from_trace(&nominal_trace, 3).expect("depth-3 signature");
    let sig_rep = RoughPathSignature::from_trace(&reparam_trace, 3).expect("reparam signature");
    let reparam_dist = sig_nom.l2_distance(&sig_rep);
    assert!(
        reparam_dist < 1e-12,
        "rough-path signature must be reparameterization-invariant, got L2 dist = {reparam_dist:.3e}"
    );
    assert!(
        sig_nom.levy_area(0, 1) > 0.4,
        "thermostat-before-door must have positive Lévy area, got {}",
        sig_nom.levy_area(0, 1)
    );

    // Out-of-order trace: door opens FIRST (0 -> 1), THEN thermostat ramps (0 -> 1).
    // Note: pointwise min/max bounding box is IDENTICAL ([0, 1]^3) and Level-1 totals are IDENTICAL ([1, 1, 1])!
    let reversed_trace = vec![
        vec![0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![1.0, 1.0, 0.0],
        vec![1.0, 1.0, 1.0],
    ];
    let sig_rev = RoughPathSignature::from_trace(&reversed_trace, 3).expect("reversed signature");
    assert_eq!(sig_nom.level1(), sig_rev.level1());
    assert!(
        sig_rev.levy_area(0, 1) < -0.4,
        "door-before-thermostat must flip Lévy area sign, got {}",
        sig_rev.levy_area(0, 1)
    );

    // Fit SignatureHull on a realistic family of nominal-order traces (slight amplitude variations).
    let train_traces = vec![
        nominal_trace.clone(),
        vec![
            vec![0.0, 0.0, 0.0],
            vec![0.9, 0.0, 0.0],
            vec![0.9, 0.95, 0.0],
            vec![0.9, 0.95, 0.92],
        ],
        vec![
            vec![0.0, 0.0, 0.0],
            vec![1.1, 0.0, 0.0],
            vec![1.1, 1.05, 0.0],
            vec![1.1, 1.05, 1.08],
        ],
    ];
    let hull = SignatureHull::fit(&train_traces, 3, 0.10).expect("fit signature hull");
    assert!(
        hull.assess(&sig_rep).is_ok(),
        "reparameterized nominal trace must be admitted"
    );
    let err = hull
        .assess(&sig_rev)
        .expect_err("out-of-order trace must be rejected");
    assert!(
        matches!(
            err,
            OutOfRegimeRefusal::RoughPathOrderViolation {
                channel_i: 0,
                channel_j: 1,
                ..
            }
        ),
        "expected RoughPathOrderViolation on (0,1), got {err:?}"
    );
}

#[test]
fn spectral_operator_1d_and_2d_achieve_spectral_convergence_and_strict_estimate_authority() {
    // 1. 1D parametric heat conduction over Bi in [0.2, 4.0], x in [0, 1].
    let cal_1d: Vec<(f64, f64)> = (0..25)
        .map(|k| {
            let bi = 0.3 + 3.5 * ((k % 5) as f64) / 4.0;
            let x = 0.05 + 0.9 * ((k / 5) as f64) / 4.0;
            (bi, x)
        })
        .collect();
    let op1d_coarse = ChebSpectralOperator1d::fit(
        "surrogate.heat-1d-coarse",
        "Bi",
        (0.2, 4.0),
        (0.0, 1.0),
        2,
        6,
        1e-2,
        &cal_1d,
        0.10,
        &heat_conduction_1d_truth,
    )
    .expect("fit coarse 1D spectral operator");
    let op1d_fine = ChebSpectralOperator1d::fit(
        "surrogate.heat-1d-fine",
        "Bi",
        (0.2, 4.0),
        (0.0, 1.0),
        12,
        24,
        1e-12,
        &cal_1d,
        0.10,
        &heat_conduction_1d_truth,
    )
    .expect("fit fine 1D spectral operator");

    let xs: Vec<f64> = (0..11).map(|i| i as f64 / 10.0).collect();
    let bi_test = 1.73;
    let pred_coarse = op1d_coarse
        .predict(bi_test, &xs, None, ExtrapolationPolicy::FailClosed)
        .expect("coarse 1D prediction");
    let pred_fine = op1d_fine
        .predict(bi_test, &xs, None, ExtrapolationPolicy::FailClosed)
        .expect("fine 1D prediction");

    let err_coarse = pred_coarse
        .values
        .iter()
        .zip(&xs)
        .map(|(&v, &x)| (v - heat_conduction_1d_truth(bi_test, x)).abs())
        .fold(0.0_f64, f64::max);
    let err_fine = pred_fine
        .values
        .iter()
        .zip(&xs)
        .map(|(&v, &x)| (v - heat_conduction_1d_truth(bi_test, x)).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        err_fine < 1e-8 && err_fine < err_coarse * 1e-4,
        "1D spectral convergence failed: coarse={err_coarse:.3e}, fine={err_fine:.3e}"
    );
    // Strict Estimate-only authority and ModelForm uncertainty invariant.
    assert_eq!(pred_fine.authority, NumericalKind::Estimate);
    assert_eq!(pred_fine.certificate.kind, NumericalKind::Estimate);
    assert_eq!(
        pred_fine.uncertainty_kind,
        EngineeringUncertaintyKind::ModelForm
    );
    assert!(pred_fine.regime_admission.allowed);
    assert!(pred_fine.model_form_bound.is_finite() && pred_fine.model_form_bound > 0.0);

    // 2. 2D parametric heat conduction over p in [0.5, 3.0], (x, y) in [0, 1]^2.
    let cal_2d: Vec<(f64, f64, f64)> = (0..24)
        .map(|k| {
            let p = 0.6 + 2.2 * ((k % 4) as f64) / 3.0;
            let x = 0.1 + 0.8 * (((k / 4) % 3) as f64) / 2.0;
            let y = 0.2 + 0.6 * ((k / 12) as f64);
            (p, x, y)
        })
        .collect();
    let op2d_coarse = ChebSpectralOperator2d::fit(
        "surrogate.heat-2d-coarse",
        "Pe",
        (0.5, 3.0),
        (0.0, 1.0, 0.0, 1.0),
        4,
        3,
        6,
        1e-2,
        &cal_2d,
        0.10,
        &heat_conduction_2d_truth,
    )
    .expect("fit coarse 2D operator");
    let op2d_fine = ChebSpectralOperator2d::fit(
        "surrogate.heat-2d-fine",
        "Pe",
        (0.5, 3.0),
        (0.0, 1.0, 0.0, 1.0),
        16,
        10,
        20,
        1e-12,
        &cal_2d,
        0.10,
        &heat_conduction_2d_truth,
    )
    .expect("fit fine 2D operator");

    let coords = vec![(0.15, 0.25), (0.5, 0.5), (0.85, 0.72), (0.33, 0.91)];
    let p_test = 1.87;
    let p2_coarse = op2d_coarse
        .predict(p_test, &coords, None, ExtrapolationPolicy::FailClosed)
        .expect("coarse 2D predict");
    let p2_fine = op2d_fine
        .predict(p_test, &coords, None, ExtrapolationPolicy::FailClosed)
        .expect("fine 2D predict");
    let err2_coarse = p2_coarse
        .values
        .iter()
        .zip(&coords)
        .map(|(&v, &(x, y))| (v - heat_conduction_2d_truth(p_test, x, y)).abs())
        .fold(0.0_f64, f64::max);
    let err2_fine = p2_fine
        .values
        .iter()
        .zip(&coords)
        .map(|(&v, &(x, y))| (v - heat_conduction_2d_truth(p_test, x, y)).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        err2_fine < 1e-9 && err2_fine < err2_coarse * 1e-4,
        "2D spectral convergence failed: coarse={err2_coarse:.3e}, fine={err2_fine:.3e}"
    );
    assert_eq!(p2_fine.authority, NumericalKind::Estimate);
    assert_eq!(p2_fine.certificate.kind, NumericalKind::Estimate);
    assert_eq!(
        p2_fine.uncertainty_kind,
        EngineeringUncertaintyKind::ModelForm
    );

    // 3. Periodic 1D Fourier-Chebyshev spectral operator.
    let cal_f: Vec<(f64, f64)> = (0..20)
        .map(|k| {
            let p = 0.2 + 1.6 * ((k % 4) as f64) / 3.0;
            let th = std::f64::consts::TAU * ((k / 4) as f64) / 5.0;
            (p, th)
        })
        .collect();
    let op_fourier = FourierSpectralOperator1d::fit(
        "surrogate.ring-fourier-1d",
        "Bi",
        (0.1, 2.0),
        16,
        16,
        &cal_f,
        0.10,
        &periodic_ring_heat_truth,
    )
    .expect("fit Fourier spectral operator");
    let thetas = [0.0, 0.7, 1.9, 3.4, 5.1];
    let pf = op_fourier
        .predict(1.13, &thetas, None, ExtrapolationPolicy::FailClosed)
        .expect("Fourier predict");
    let err_f = pf
        .values
        .iter()
        .zip(&thetas)
        .map(|(&v, &th)| (v - periodic_ring_heat_truth(1.13, th)).abs())
        .fold(0.0_f64, f64::max);
    assert!(err_f < 1e-9, "Fourier operator error {err_f:.3e} >= 1e-9");
    assert_eq!(pf.authority, NumericalKind::Estimate);
    assert_eq!(pf.uncertainty_kind, EngineeringUncertaintyKind::ModelForm);
}

#[test]
fn out_of_regime_and_drift_queries_refuse_fail_closed_and_support_conservative_no_claim() {
    let cal_1d: Vec<(f64, f64)> = (0..20)
        .map(|k| {
            let bi = 0.3 + 3.4 * ((k % 5) as f64) / 4.0;
            let x = 0.1 + 0.8 * ((k / 5) as f64) / 3.0;
            (bi, x)
        })
        .collect();
    let train_traces = vec![
        vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![1.0, 1.0]],
        vec![vec![0.0, 0.0], vec![0.9, 0.0], vec![0.9, 1.1]],
    ];
    let hull = SignatureHull::fit(&train_traces, 2, 0.10).expect("fit hull");

    let mut guard =
        AdaptiveSurrogateGuard::new(AdaptiveGuardConfig::default()).expect("adaptive guard");
    guard
        .seed_calibration(&vec![1e-4; 20])
        .expect("seed calibration");

    let mut op = ChebSpectralOperator1d::fit(
        "surrogate.heat-1d-guarded",
        "Bi",
        (0.2, 4.0),
        (0.0, 1.0),
        10,
        20,
        1e-10,
        &cal_1d,
        0.10,
        &heat_conduction_1d_truth,
    )
    .expect("fit operator")
    .with_signature_hull(hull)
    .with_drift_guard(guard);

    let good_trace = vec![vec![0.0, 0.0], vec![0.95, 0.0], vec![0.95, 1.05]];
    let reversed_trace = vec![vec![0.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];

    // 1. In-regime + valid event order succeeds with Estimate authority.
    let ok = op
        .predict(
            1.5,
            &[0.25, 0.75],
            Some(&good_trace),
            ExtrapolationPolicy::FailClosed,
        )
        .expect("in-regime prediction");
    assert_eq!(ok.authority, NumericalKind::Estimate);
    assert!(ok.signature_distance.is_some());

    // 2. Out-of-regime Bi = 9.5 fails closed under FailClosed policy.
    let ood = op
        .predict(
            9.5,
            &[0.5],
            Some(&good_trace),
            ExtrapolationPolicy::FailClosed,
        )
        .expect_err("out-of-regime must refuse");
    assert!(
        matches!(ood, OutOfRegimeRefusal::RegimeHullViolation { distance, .. } if distance > 0.0),
        "expected RegimeHullViolation, got {ood:?}"
    );

    // 3. ConservativeNoClaim returns NoClaim + infinite ModelForm bound (never silent Estimate).
    let no_claim = op
        .predict(
            9.5,
            &[0.5],
            Some(&good_trace),
            ExtrapolationPolicy::ConservativeNoClaim,
        )
        .expect("conservative no-claim");
    assert_eq!(no_claim.authority, NumericalKind::NoClaim);
    assert_eq!(no_claim.certificate.kind, NumericalKind::NoClaim);
    assert!(no_claim.model_form_bound.is_infinite());

    // 4. Reversed hybrid event order refuses with RoughPathOrderViolation.
    let bad_order = op
        .predict(
            1.5,
            &[0.5],
            Some(&reversed_trace),
            ExtrapolationPolicy::FailClosed,
        )
        .expect_err("reversed trace must refuse");
    assert!(
        matches!(
            bad_order,
            OutOfRegimeRefusal::RoughPathOrderViolation { .. }
        ),
        "expected RoughPathOrderViolation, got {bad_order:?}"
    );

    // 5. Online residual shift trips AdaptiveSurrogateGuard -> AdaptiveDriftAlarm.
    let g = op.drift_guard_mut().expect("guard present");
    for _ in 0..8 {
        let _ = g.observe_truth(0.5, 2.5);
    }
    let drift_err = op
        .predict(
            1.5,
            &[0.5],
            Some(&good_trace),
            ExtrapolationPolicy::FailClosed,
        )
        .expect_err("drift alarm must refuse");
    assert!(
        matches!(drift_err, OutOfRegimeRefusal::AdaptiveDriftAlarm { .. }),
        "expected AdaptiveDriftAlarm, got {drift_err:?}"
    );
}

#[test]
fn spectral_warm_start_predictor_achieves_5x_newton_speedup_and_bit_exact_poisoned_fallback() {
    let xs: Vec<f64> = (1..=N_NODES)
        .map(|i| i as f64 / (N_NODES as f64 + 1.0))
        .collect();
    let unknowns: Vec<usize> = (0..N_NODES).collect();
    let is_temp = vec![true; N_NODES];

    // Train pure-Rust Chebyshev spectral operator on Q in [1.0, 4.0], x in [0, 1].
    let cal_pts: Vec<(f64, f64)> = (0..20)
        .map(|k| {
            let q = 1.15 + 2.7 * ((k % 5) as f64) / 4.0;
            let x = xs[(k * 3) % N_NODES];
            (q, x)
        })
        .collect();
    let op = ChebSpectralOperator1d::fit(
        "surrogate.nonlinear-cht-bvp",
        "Q_load",
        (1.0, 4.0),
        (0.0, 1.0),
        12,
        48,
        1e-10,
        &cal_pts,
        0.10,
        &eval_bvp_continuous,
    )
    .expect("fit BVP spectral operator");

    let mut predictor =
        SpectralWarmStartPredictor::new(op, xs.clone()).expect("build warm-start predictor");

    // Held-out in-distribution load Q = 2.75.
    let q_in = 2.75;
    let ctx_in = WarmStartContext {
        dt_s: 1.0,
        time_s: 0.0,
        parameters: &[q_in],
        block_id: 0,
    };

    // Baseline classical safeguarded Newton from cold uniform T = 300 K.
    let mut work_cold = SafeguardedNewtonWork::new(N_NODES);
    work_cold.set_merit_weights(&vec![1.0; N_NODES], &vec![1.0e-12; N_NODES], 1.0e-12);
    let mut t_cold = vec![T_WALL; N_NODES];
    let rep_cold = work_cold
        .solve_with_optional_warm_start::<SpectralWarmStartPredictor, (), _, _>(
            None,
            &ctx_in,
            &unknowns,
            &is_temp,
            &mut t_cold,
            64,
            1e-11,
            |u, r| {
                eval_nonlinear_cht_bvp(u, r, &xs, q_in);
                Ok(None)
            },
            |u, r, s| Ok(step_nonlinear_cht_bvp(u, r, s)),
        )
        .expect("cold solve");
    assert!(rep_cold.converged);
    assert!(
        rep_cold.iterations >= 5,
        "expected >= 5 cold Newton iterations, got {}",
        rep_cold.iterations
    );

    // Warm-started safeguarded Newton via L4 SpectralWarmStartPredictor -> L3 WarmStartPredictor.
    let mut work_warm = SafeguardedNewtonWork::new(N_NODES);
    work_warm.set_merit_weights(&vec![1.0; N_NODES], &vec![1.0e-12; N_NODES], 1.0e-12);
    let mut t_warm = vec![T_WALL; N_NODES];
    let rep_warm = work_warm
        .solve_with_optional_warm_start(
            Some(&predictor),
            &ctx_in,
            &unknowns,
            &is_temp,
            &mut t_warm,
            64,
            1e-11,
            |u, r| {
                eval_nonlinear_cht_bvp(u, r, &xs, q_in);
                Ok::<Option<f64>, ()>(None)
            },
            |u, r, s| Ok(step_nonlinear_cht_bvp(u, r, s)),
        )
        .expect("warm solve");
    assert!(rep_warm.converged);
    assert!(
        matches!(rep_warm.warm_start, WarmStartOutcome::Accepted { merit_ratio, .. } if merit_ratio < 1e-4),
        "expected strong warm-start merit drop, got {:?}",
        rep_warm.warm_start
    );
    assert!(
        rep_warm.final_residual_inf <= 1e-11,
        "warm-started final residual {} exceeds 1e-11",
        rep_warm.final_residual_inf
    );
    let speedup = rep_cold.iterations as f64 / (rep_warm.iterations.max(1) as f64);
    assert!(
        speedup >= 5.0,
        "expected >= 5x Newton iteration reduction: cold={} vs warm={} ({speedup:.2}x)",
        rep_cold.iterations,
        rep_warm.iterations
    );
    // Final converged solution matches exact classical solution to < 1e-11 across all 16 nodes.
    let max_sol_diff = t_cold
        .iter()
        .zip(&t_warm)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_sol_diff < 1e-11,
        "warm-started solution diverged from classical truth: {max_sol_diff:.3e}"
    );

    // Out-of-hull query Q = 8.0: predictor declines -> BIT-EXACT classical fallback!
    let q_ood = 8.0;
    let ctx_ood = WarmStartContext {
        dt_s: 1.0,
        time_s: 0.0,
        parameters: &[q_ood],
        block_id: 0,
    };
    let mut work_ood_cold = SafeguardedNewtonWork::new(N_NODES);
    work_ood_cold.set_merit_weights(&vec![1.0; N_NODES], &vec![1.0e-12; N_NODES], 1.0e-12);
    let mut t_ood_cold = vec![T_WALL; N_NODES];
    let rep_ood_cold = work_ood_cold
        .solve_with_optional_warm_start::<SpectralWarmStartPredictor, (), _, _>(
            None,
            &ctx_ood,
            &unknowns,
            &is_temp,
            &mut t_ood_cold,
            64,
            1e-11,
            |u, r| {
                eval_nonlinear_cht_bvp(u, r, &xs, q_ood);
                Ok(None)
            },
            |u, r, s| Ok(step_nonlinear_cht_bvp(u, r, s)),
        )
        .expect("ood cold");

    let mut work_ood_warm = SafeguardedNewtonWork::new(N_NODES);
    work_ood_warm.set_merit_weights(&vec![1.0; N_NODES], &vec![1.0e-12; N_NODES], 1.0e-12);
    let mut t_ood_warm = vec![T_WALL; N_NODES];
    let rep_ood_warm = work_ood_warm
        .solve_with_optional_warm_start(
            Some(&predictor),
            &ctx_ood,
            &unknowns,
            &is_temp,
            &mut t_ood_warm,
            64,
            1e-11,
            |u, r| {
                eval_nonlinear_cht_bvp(u, r, &xs, q_ood);
                Ok::<Option<f64>, ()>(None)
            },
            |u, r, s| Ok(step_nonlinear_cht_bvp(u, r, s)),
        )
        .expect("ood warm fallback");
    assert_eq!(
        rep_ood_warm.warm_start,
        WarmStartOutcome::PredictorDeclined(WarmStartRefusal::OutOfRegimeHull)
    );
    assert_eq!(rep_ood_warm.iterations, rep_ood_cold.iterations);
    for i in 0..N_NODES {
        assert_eq!(
            t_ood_warm[i].to_bits(),
            t_ood_cold[i].to_bits(),
            "out-of-hull fallback node {i} drifted from bit-exact classical solve"
        );
    }

    // Poisoned predictor injecting negative temperature / NaN -> rejected before evaluate, bit-exact fallback!
    struct PoisonPredictor;
    impl WarmStartPredictor for PoisonPredictor {
        fn propose_warm_start(
            &self,
            _context: &WarmStartContext<'_>,
            _baseline: &[f64],
            proposal_out: &mut [f64],
        ) -> Result<(), WarmStartRefusal> {
            proposal_out.fill(-100.0);
            Ok(())
        }
    }
    let mut work_poison = SafeguardedNewtonWork::new(N_NODES);
    work_poison.set_merit_weights(&vec![1.0; N_NODES], &vec![1.0e-12; N_NODES], 1.0e-12);
    let mut t_poison = vec![T_WALL; N_NODES];
    let rep_poison = work_poison
        .solve_with_optional_warm_start(
            Some(&PoisonPredictor),
            &ctx_in,
            &unknowns,
            &is_temp,
            &mut t_poison,
            64,
            1e-11,
            |u, r| {
                eval_nonlinear_cht_bvp(u, r, &xs, q_in);
                Ok::<Option<f64>, ()>(None)
            },
            |u, r, s| Ok(step_nonlinear_cht_bvp(u, r, s)),
        )
        .expect("poisoned fallback");
    assert!(matches!(
        rep_poison.warm_start,
        WarmStartOutcome::RejectedDomain(_)
    ));
    assert_eq!(rep_poison.iterations, rep_cold.iterations);
    for i in 0..N_NODES {
        assert_eq!(
            t_poison[i].to_bits(),
            t_cold[i].to_bits(),
            "poisoned fallback node {i} drifted from bit-exact classical solve"
        );
    }
    // Exercise set_active_signature API explicitly as well.
    predictor.set_active_signature(None);
}
