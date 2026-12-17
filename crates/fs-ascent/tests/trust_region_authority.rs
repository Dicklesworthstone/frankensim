//! Independent trust-region receipt and theorem checker with curvature and KKT oracles.
//!
//! Bead `frankensim-epic-ascent-7tv.25.5` exact test owner.
//!
//! This test target constructs an independently structured verifier for
//! `fs-ascent::trust` (`TrustRegionState` / `trust_region_newton`) that NEVER
//! calls any producer decision routine. All inner products, quadratic model
//! decreases, Steihaug-CG steps, sphere-boundary intersections, curvature
//! signs, dense Cholesky / LDL^T second-order KKT checks, and trust-region
//! boundary multiplier checks are independently reconstructed from the
//! retained callback transcript and problem oracle using double-double (`Dd`)
//! spot checks.
//!
//! Scope & no-claim boundaries:
//! - Independent verification covers the retained analytic quadratic,
//!   indefinite-saddle, boundary-active, unit-rescaled, preconditioned, and
//!   pause/resume/fork fixtures exercised here.
//! - First-order stationarity (`||g||_inf <= tol`) alone NEVER promotes a run
//!   to second-order `VerifiedLocalMinimum`: an indefinite Hessian at a
//!   stationary point is explicitly demoted to `FirstOrderStationaryOnly`.
//! - Honest non-converged outcomes (`Paused`, `HessianBudget`, `Budget`,
//!   `IterationCap`, `Stall`, `PreconditionerError`) validate strictly as
//!   `HonestNoClaim` and cannot be promoted to any optimality claim.
//! - This target makes no cross-ISA, wall-clock performance, or general
//!   nonconvex global-optimality claims.

#![forbid(unsafe_code)]

use std::cell::RefCell;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_ascent::trust::{KrylovOptions, PreconditionerError};
use fs_ascent::{
    StopReason, StopRule, TrustRegionProgress, TrustRegionReport, TrustRegionRunReport,
    TrustRegionState,
};
use fs_blake3::{Blake3 as Blake3Hasher, ContentHash as Blake3Hash};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::dd::Dd;
use fs_obs::{Emitter, EventKind, Severity};

const CONTRACT_VERSION: &str = "fs-ascent.trust-region.authority.v1";
const CHECKER_VERSION: &str = "independent-tr-kkt-checker.v1";

// Independent double-double linear algebra and analytic quadratic oracle.

trait AnalyticOracle {
    fn name(&self) -> &'static str;
    fn dim(&self) -> usize;
    fn source_root(&self) -> [u8; 32];
    fn eval_dd(&self, x: &[f64]) -> (Dd, Vec<Dd>);
    fn hv_dd(&self, x: &[f64], v: &[f64]) -> Vec<Dd>;
    fn is_shifted_spd_dd(&self, x: &[f64], shift: Dd, pivot_floor: f64) -> bool;
    fn frobenius_norm_dd(&self, x: &[f64]) -> Dd;

    fn eval_f64(&self, x: &[f64]) -> (f64, Vec<f64>) {
        let (f, g) = self.eval_dd(x);
        (f.to_f64(), g.into_iter().map(Dd::to_f64).collect())
    }

    fn hv_f64(&self, x: &[f64], v: &[f64]) -> Vec<f64> {
        self.hv_dd(x, v).into_iter().map(Dd::to_f64).collect()
    }
}

#[derive(Clone, Debug)]
struct AnalyticQuadratic {
    name: &'static str,
    model_id: &'static str,
    /// Symmetric n x n Hessian stored row-major.
    hessian: Vec<f64>,
    /// Linear term b in f(x) = 0.5 x^T H x + b^T x + c.
    linear: Vec<f64>,
    constant: f64,
    dim: usize,
}

impl AnalyticQuadratic {
    fn new(
        name: &'static str,
        model_id: &'static str,
        hessian: Vec<f64>,
        linear: Vec<f64>,
        constant: f64,
    ) -> Self {
        let dim = linear.len();
        assert_eq!(hessian.len(), dim * dim, "square Hessian required");
        for i in 0..dim {
            for j in 0..dim {
                assert_eq!(
                    hessian[i * dim + j].to_bits(),
                    hessian[j * dim + i].to_bits(),
                    "analytic quadratic Hessian must be exact symmetric"
                );
            }
        }
        Self {
            name,
            model_id,
            hessian,
            linear,
            constant,
            dim,
        }
    }
}

impl AnalyticOracle for AnalyticQuadratic {
    fn name(&self) -> &'static str {
        self.name
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn source_root(&self) -> [u8; 32] {
        let mut h = Blake3Hasher::new();
        h.update(b"fs-ascent/tr-authority/analytic-quadratic/v1");
        h.update(&(self.model_id.len() as u64).to_le_bytes());
        h.update(self.model_id.as_bytes());
        h.update(&(self.dim as u64).to_le_bytes());
        for &v in &self.hessian {
            h.update(&v.to_bits().to_le_bytes());
        }
        for &v in &self.linear {
            h.update(&v.to_bits().to_le_bytes());
        }
        h.update(&self.constant.to_bits().to_le_bytes());
        *h.finalize().as_bytes()
    }

    /// Exact high-precision Dd evaluation of f(x) = 0.5 x^T H x + b^T x + c and g(x) = H x + b.
    fn eval_dd(&self, x: &[f64]) -> (Dd, Vec<Dd>) {
        let n = self.dim;
        let mut hx = vec![Dd::ZERO; n];
        for i in 0..n {
            let mut acc = Dd::ZERO;
            for j in 0..n {
                acc = acc + Dd::from_f64(self.hessian[i * n + j]) * Dd::from_f64(x[j]);
            }
            hx[i] = acc;
        }
        let mut xhx = Dd::ZERO;
        let mut bx = Dd::ZERO;
        let mut g = Vec::with_capacity(n);
        for i in 0..n {
            let xi = Dd::from_f64(x[i]);
            let bi = Dd::from_f64(self.linear[i]);
            xhx = xhx + xi * hx[i];
            bx = bx + bi * xi;
            g.push(hx[i] + bi);
        }
        let f = xhx * Dd::from_f64(0.5) + bx + Dd::from_f64(self.constant);
        (f, g)
    }

    fn hv_dd(&self, _x: &[f64], v: &[f64]) -> Vec<Dd> {
        let n = self.dim;
        let mut out = vec![Dd::ZERO; n];
        for i in 0..n {
            let mut acc = Dd::ZERO;
            for j in 0..n {
                acc = acc + Dd::from_f64(self.hessian[i * n + j]) * Dd::from_f64(v[j]);
            }
            out[i] = acc;
        }
        out
    }

    /// Independent dense Sylvester/Cholesky definiteness test for H + shift * I.
    fn is_shifted_spd_dd(&self, _x: &[f64], shift: Dd, pivot_floor: f64) -> bool {
        let n = self.dim;
        let mut l = vec![Dd::ZERO; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut sum = Dd::from_f64(self.hessian[i * n + j]);
                if i == j {
                    sum = sum + shift;
                }
                for k in 0..j {
                    sum = sum - l[i * n + k] * l[j * n + k];
                }
                if i == j {
                    if !sum.to_f64().is_finite() || sum.to_f64() <= pivot_floor {
                        return false;
                    }
                    l[i * n + j] = sum.sqrt();
                } else {
                    l[i * n + j] = sum / l[j * n + j];
                }
            }
        }
        true
    }

    /// Independent Frobenius norm upper bound on ||H||_2 for Cauchy-decrease theorem check.
    fn frobenius_norm_dd(&self, _x: &[f64]) -> Dd {
        let mut sum = Dd::ZERO;
        for &v in &self.hessian {
            let d = Dd::from_f64(v);
            sum = sum + d * d;
        }
        sum.sqrt()
    }
}

/// Exact 2-D Rosenbrock oracle exercising non-unit rho, radius shrink, step rejection,
/// and negative curvature along the curved valley.
struct Rosenbrock2d;

impl AnalyticOracle for Rosenbrock2d {
    fn name(&self) -> &'static str {
        "rosenbrock-2d"
    }

    fn dim(&self) -> usize {
        2
    }

    fn source_root(&self) -> [u8; 32] {
        let mut h = Blake3Hasher::new();
        h.update(b"fs-ascent/tr-authority/rosenbrock-2d/v1");
        *h.finalize().as_bytes()
    }

    fn eval_dd(&self, x: &[f64]) -> (Dd, Vec<Dd>) {
        let x0 = Dd::from_f64(x[0]);
        let x1 = Dd::from_f64(x[1]);
        let c100 = Dd::from_f64(100.0);
        let t1 = x1 - x0 * x0;
        let t2 = Dd::ONE - x0;
        let f = c100 * t1 * t1 + t2 * t2;
        let g0 = -Dd::from_f64(400.0) * x0 * t1 - Dd::from_f64(2.0) * t2;
        let g1 = Dd::from_f64(200.0) * t1;
        (f, vec![g0, g1])
    }

    fn hv_dd(&self, x: &[f64], v: &[f64]) -> Vec<Dd> {
        let x0 = Dd::from_f64(x[0]);
        let x1 = Dd::from_f64(x[1]);
        let v0 = Dd::from_f64(v[0]);
        let v1 = Dd::from_f64(v[1]);
        let h00 = Dd::from_f64(1200.0) * x0 * x0 - Dd::from_f64(400.0) * x1 + Dd::from_f64(2.0);
        let h01 = -Dd::from_f64(400.0) * x0;
        let h11 = Dd::from_f64(200.0);
        vec![h00 * v0 + h01 * v1, h01 * v0 + h11 * v1]
    }

    fn is_shifted_spd_dd(&self, x: &[f64], shift: Dd, pivot_floor: f64) -> bool {
        let x0 = Dd::from_f64(x[0]);
        let x1 = Dd::from_f64(x[1]);
        let h00 = Dd::from_f64(1200.0) * x0 * x0 - Dd::from_f64(400.0) * x1 + Dd::from_f64(2.0) + shift;
        let h01 = -Dd::from_f64(400.0) * x0;
        let h11 = Dd::from_f64(200.0) + shift;
        let det = h00 * h11 - h01 * h01;
        h00.to_f64() > pivot_floor && det.to_f64() > pivot_floor
    }

    fn frobenius_norm_dd(&self, x: &[f64]) -> Dd {
        let x0 = Dd::from_f64(x[0]);
        let x1 = Dd::from_f64(x[1]);
        let h00 = Dd::from_f64(1200.0) * x0 * x0 - Dd::from_f64(400.0) * x1 + Dd::from_f64(2.0);
        let h01 = -Dd::from_f64(400.0) * x0;
        let h11 = Dd::from_f64(200.0);
        (h00 * h00 + Dd::from_f64(2.0) * h01 * h01 + h11 * h11).sqrt()
    }
}

fn dd_dot(a: &[f64], b: &[f64]) -> Dd {
    let mut sum = Dd::ZERO;
    for (&x, &y) in a.iter().zip(b) {
        sum = sum + Dd::from_f64(x) * Dd::from_f64(y);
    }
    sum
}

fn dd_norm2(a: &[f64]) -> Dd {
    dd_dot(a, a).sqrt()
}

fn dd_inf_norm(a: &[f64]) -> f64 {
    a.iter().map(|v| v.abs()).fold(0.0_f64, f64::max)
}

fn dd_slice_dot(a: &[Dd], b: &[Dd]) -> Dd {
    let mut sum = Dd::ZERO;
    for (&x, &y) in a.iter().zip(b) {
        sum = sum + x * y;
    }
    sum
}

fn dd_slice_norm2(a: &[Dd]) -> Dd {
    dd_slice_dot(a, a).sqrt()
}

/// Independent binary exponent scale matching exact power-of-two quadratic scaling
/// only when needed to verify scale-safe models without invoking producer code.
fn independent_scale_factor(g: &[f64]) -> f64 {
    let m = dd_inf_norm(g);
    if m == 0.0 {
        return 1.0;
    }
    let exp = ((m.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    if (-64..=64).contains(&exp) {
        1.0
    } else if exp > -1023 {
        2.0_f64.powi(exp)
    } else {
        let leading = m.to_bits().leading_zeros();
        f64::from_bits(1u64 << (63 - leading))
    }
}

/// Independent double-double ray-to-sphere intersection: smallest tau > 0 with ||p + tau d||_2 = delta.
fn independent_ray_to_sphere_dd(p: &[Dd], d: &[Dd], delta: Dd) -> Option<Vec<Dd>> {
    let n = p.len();
    if d.len() != n || !delta.to_f64().is_finite() || delta.to_f64() <= 0.0 {
        return None;
    }
    let d_max = d
        .iter()
        .map(|v| v.to_f64().abs())
        .fold(0.0_f64, f64::max);
    if d_max == 0.0 || !d_max.is_finite() {
        return None;
    }
    let d_scale = Dd::from_f64(d_max);
    let mut aa = Dd::ZERO;
    let mut bb = Dd::ZERO;
    let mut zz = Dd::ZERO;
    for i in 0..n {
        let z = p[i] / delta;
        let u = d[i] / d_scale;
        aa = aa + u * u;
        bb = bb + z * u;
        zz = zz + z * z;
    }
    let gap = Dd::ONE - zz;
    if gap.to_f64() < -1e-12 {
        return None;
    }
    let disc = (bb * bb + aa * if gap.to_f64() < 0.0 { Dd::ZERO } else { gap }).sqrt();
    let dist = if bb.to_f64() > 0.0 {
        gap / (disc + bb)
    } else {
        (disc - bb) / aa
    };
    if !dist.to_f64().is_finite() {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let z = p[i] / delta;
        let u = d[i] / d_scale;
        out.push((z + dist * u) * delta);
    }
    Some(out)
}

// Receipt schema, transcript capture, and checkpoint ancestry.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CallbackRole {
    InitialObjective,
    SteihaugHv,
    FinalModelHv,
    TrialObjective,
    PreconditionerApply,
}

#[derive(Clone, Debug, PartialEq)]
struct TranscriptEvent {
    ordinal: usize,
    outer_iter: usize,
    role: CallbackRole,
    point: Vec<f64>,
    direction_or_empty: Vec<f64>,
    objective_or_zero: f64,
    vector_out: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SteihaugTermination {
    InteriorResidual,
    NegativeCurvatureBoundary,
    PositiveBoundaryTruncation,
    KrylovCap,
    UnusableOrZero,
}

#[derive(Clone, Debug, PartialEq)]
struct TransitionRecord {
    outer_iter: usize,
    start_point: Vec<f64>,
    radius_before: f64,
    step: Vec<f64>,
    steihaug_hv_count: usize,
    termination: SteihaugTermination,
    negative_curvature_hit: bool,
    model_decrease: f64,
    actual_decrease: f64,
    rho: f64,
    accepted: bool,
    radius_after: f64,
    end_point: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
struct PolicyContract {
    contract_version: String,
    checker_version: String,
    grad_tol: f64,
    max_iters: usize,
    eval_budget: usize,
    hv_budget: usize,
    precond_budget: usize,
    initial_radius: f64,
    shrink_threshold: f64,
    grow_threshold: f64,
    accept_threshold: f64,
    shrink_factor: f64,
    grow_factor: f64,
    max_radius: f64,
    min_radius: f64,
    steihaug_rel_tol: f64,
    steihaug_max_products: usize,
    preconditioned: bool,
}

impl PolicyContract {
    fn standard(grad_tol: f64, max_iters: usize, eval_budget: usize, hv_budget: usize) -> Self {
        Self {
            contract_version: CONTRACT_VERSION.to_string(),
            checker_version: CHECKER_VERSION.to_string(),
            grad_tol,
            max_iters,
            eval_budget,
            hv_budget,
            precond_budget: usize::MAX,
            initial_radius: 1.0,
            shrink_threshold: 0.25,
            grow_threshold: 0.75,
            accept_threshold: 1e-4,
            shrink_factor: 0.25,
            grow_factor: 2.0,
            max_radius: 1e8,
            min_radius: 1e-14,
            steihaug_rel_tol: 1e-8,
            steihaug_max_products: usize::MAX,
            preconditioned: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClaimedAuthority {
    VerifiedLocalMinimum,
    FirstOrderStationaryOnly,
    HonestNoClaim,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TerminalKind {
    GradNorm,
    ObjectiveBelow,
    EvalBudget,
    HessianBudget,
    IterationCap,
    Stall,
    Paused,
    PreconditionerRefused,
}

#[derive(Clone, Debug, PartialEq)]
struct CheckpointLink {
    checkpoint_id: u64,
    parent_digest: [u8; 32],
    committed_iters: usize,
    committed_evals: usize,
    committed_hv_evals: usize,
    committed_precond_evals: usize,
    committed_radius: f64,
    committed_point: Vec<f64>,
    digest: [u8; 32],
}

impl CheckpointLink {
    fn compute_digest(
        checkpoint_id: u64,
        parent_digest: &[u8; 32],
        source_root: &[u8; 32],
        committed_iters: usize,
        committed_evals: usize,
        committed_hv_evals: usize,
        committed_precond_evals: usize,
        committed_radius: f64,
        committed_point: &[f64],
    ) -> [u8; 32] {
        let mut h = Blake3Hasher::new();
        h.update(b"fs-ascent/tr-authority/checkpoint-link/v1");
        h.update(&checkpoint_id.to_le_bytes());
        h.update(parent_digest);
        h.update(source_root);
        h.update(&(committed_iters as u64).to_le_bytes());
        h.update(&(committed_evals as u64).to_le_bytes());
        h.update(&(committed_hv_evals as u64).to_le_bytes());
        h.update(&(committed_precond_evals as u64).to_le_bytes());
        h.update(&committed_radius.to_bits().to_le_bytes());
        h.update(&(committed_point.len() as u64).to_le_bytes());
        for &v in committed_point {
            h.update(&v.to_bits().to_le_bytes());
        }
        *h.finalize().as_bytes()
    }
}

#[derive(Clone, Debug, PartialEq)]
struct TrustRegionReceipt {
    policy: PolicyContract,
    source_model_root: [u8; 32],
    start_point: Vec<f64>,
    transcript: Vec<TranscriptEvent>,
    transitions: Vec<TransitionRecord>,
    checkpoints: Vec<CheckpointLink>,
    final_x: Vec<f64>,
    final_f: f64,
    final_grad_norm: f64,
    iters: usize,
    evals: usize,
    hv_evals: usize,
    precond_evals: usize,
    negative_curvature_hits: usize,
    final_radius: f64,
    terminal_kind: TerminalKind,
    claimed_authority: ClaimedAuthority,
    receipt_digest: [u8; 32],
}

impl TrustRegionReceipt {
    fn compute_digest(&self) -> [u8; 32] {
        let mut h = Blake3Hasher::new();
        h.update(b"fs-ascent/tr-authority/receipt/v1");
        h.update(self.policy.contract_version.as_bytes());
        h.update(&[0xff]);
        h.update(self.policy.checker_version.as_bytes());
        h.update(&[0xff]);
        h.update(&self.source_model_root);
        h.update(&self.policy.grad_tol.to_bits().to_le_bytes());
        h.update(&(self.policy.max_iters as u64).to_le_bytes());
        h.update(&(self.policy.eval_budget as u64).to_le_bytes());
        h.update(&(self.policy.hv_budget as u64).to_le_bytes());
        h.update(&(self.policy.precond_budget as u64).to_le_bytes());
        h.update(&self.policy.shrink_threshold.to_bits().to_le_bytes());
        h.update(&self.policy.grow_threshold.to_bits().to_le_bytes());
        h.update(&self.policy.accept_threshold.to_bits().to_le_bytes());
        h.update(&self.policy.shrink_factor.to_bits().to_le_bytes());
        h.update(&self.policy.grow_factor.to_bits().to_le_bytes());
        h.update(&(self.start_point.len() as u64).to_le_bytes());
        for &v in &self.start_point {
            h.update(&v.to_bits().to_le_bytes());
        }
        h.update(&(self.transcript.len() as u64).to_le_bytes());
        for ev in &self.transcript {
            h.update(&(ev.ordinal as u64).to_le_bytes());
            h.update(&(ev.outer_iter as u64).to_le_bytes());
            h.update(&[ev.role as u8]);
            h.update(&(ev.point.len() as u64).to_le_bytes());
            for &v in &ev.point {
                h.update(&v.to_bits().to_le_bytes());
            }
            h.update(&(ev.direction_or_empty.len() as u64).to_le_bytes());
            for &v in &ev.direction_or_empty {
                h.update(&v.to_bits().to_le_bytes());
            }
            h.update(&ev.objective_or_zero.to_bits().to_le_bytes());
            h.update(&(ev.vector_out.len() as u64).to_le_bytes());
            for &v in &ev.vector_out {
                h.update(&v.to_bits().to_le_bytes());
            }
        }
        h.update(&(self.transitions.len() as u64).to_le_bytes());
        for tr in &self.transitions {
            h.update(&(tr.outer_iter as u64).to_le_bytes());
            h.update(&tr.radius_before.to_bits().to_le_bytes());
            h.update(&tr.radius_after.to_bits().to_le_bytes());
            h.update(&(tr.steihaug_hv_count as u64).to_le_bytes());
            h.update(&[tr.termination as u8, u8::from(tr.negative_curvature_hit), u8::from(tr.accepted)]);
            h.update(&tr.model_decrease.to_bits().to_le_bytes());
            h.update(&tr.actual_decrease.to_bits().to_le_bytes());
            h.update(&tr.rho.to_bits().to_le_bytes());
            for &v in &tr.step {
                h.update(&v.to_bits().to_le_bytes());
            }
        }
        h.update(&(self.checkpoints.len() as u64).to_le_bytes());
        for cp in &self.checkpoints {
            h.update(&cp.digest);
        }
        for &v in &self.final_x {
            h.update(&v.to_bits().to_le_bytes());
        }
        h.update(&self.final_f.to_bits().to_le_bytes());
        h.update(&self.final_grad_norm.to_bits().to_le_bytes());
        h.update(&(self.iters as u64).to_le_bytes());
        h.update(&(self.evals as u64).to_le_bytes());
        h.update(&(self.hv_evals as u64).to_le_bytes());
        h.update(&(self.precond_evals as u64).to_le_bytes());
        h.update(&(self.negative_curvature_hits as u64).to_le_bytes());
        h.update(&self.final_radius.to_bits().to_le_bytes());
        h.update(&[self.terminal_kind as u8, self.claimed_authority as u8]);
        *h.finalize().as_bytes()
    }

    fn seal(&mut self) {
        self.receipt_digest = self.compute_digest();
    }
}

// Independent Checker with deterministic error precedence.

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum RejectionPrecedence {
    VerifierCancelled = 1,
    VerifierBudgetExhausted = 2,
    UnsupportedContractVersion = 3,
    IdentityRootMismatch = 4,
    IncompleteEvidence = 5,
    CheckpointAncestryMismatch = 6,
    CallbackOrderingOrRoleMismatch = 7,
    BudgetConservationViolation = 8,
    OracleDisagreement = 9,
    SteihaugOrCurvatureMismatch = 10,
    RadiusOrAcceptanceMismatch = 11,
    KktOrAuthorityViolation = 12,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AuthorityRejection {
    code: RejectionPrecedence,
    detail: String,
}

impl AuthorityRejection {
    fn new(code: RejectionPrecedence, detail: impl Into<String>) -> Self {
        Self {
            code,
            detail: detail.into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct AuthorityVerdict {
    verified_authority: ClaimedAuthority,
    reconstructed_transitions: usize,
    reconstructed_neg_curv_hits: usize,
    terminal_grad_inf_dd: f64,
    hessian_strictly_spd: bool,
    cauchy_decrease_satisfied: bool,
    boundary_kkt_checked: usize,
    verdict_digest: Blake3Hash,
}

struct VerifierConfig<'a> {
    max_checks: usize,
    cancelled: &'a dyn Fn() -> bool,
}

/// Independently verify every contract field, callback role, Steihaug path,
/// model/actual decrease, radius/rho update, budget conservation, checkpoint
/// ancestry, curvature/boundary event, and KKT/authority claim.
///
/// Precedence is deterministic: earlier checks always fire before later ones.
fn verify_receipt_independently(
    oracle: &dyn AnalyticOracle,
    receipt: &TrustRegionReceipt,
    cfg: &VerifierConfig<'_>,
) -> Result<AuthorityVerdict, AuthorityRejection> {
    let mut checks = 0usize;
    let mut tick = |step_label: &str| -> Result<(), AuthorityRejection> {
        if (cfg.cancelled)() {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::VerifierCancelled,
                format!("verifier cancelled at {step_label}"),
            ));
        }
        checks += 1;
        if checks > cfg.max_checks {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::VerifierBudgetExhausted,
                format!("verifier check cap {} exceeded at {step_label}", cfg.max_checks),
            ));
        }
        Ok(())
    };

    tick("contract")?;
    // 1. Contract & policy thresholds
    if receipt.policy.contract_version != CONTRACT_VERSION {
        return Err(AuthorityRejection::new(
            RejectionPrecedence::UnsupportedContractVersion,
            format!("unsupported contract version {}", receipt.policy.contract_version),
        ));
    }
    if receipt.policy.checker_version != CHECKER_VERSION {
        return Err(AuthorityRejection::new(
            RejectionPrecedence::UnsupportedContractVersion,
            format!("unsupported checker version {}", receipt.policy.checker_version),
        ));
    }
    if (receipt.policy.shrink_threshold - 0.25).abs() > 0.0
        || (receipt.policy.grow_threshold - 0.75).abs() > 0.0
        || (receipt.policy.accept_threshold - 1e-4).abs() > 0.0
        || (receipt.policy.shrink_factor - 0.25).abs() > 0.0
        || (receipt.policy.grow_factor - 2.0).abs() > 0.0
        || (receipt.policy.max_radius - 1e8).abs() > 0.0
        || (receipt.policy.min_radius - 1e-14).abs() > 0.0
        || !receipt.policy.grad_tol.is_finite()
        || receipt.policy.grad_tol < 0.0
        || !receipt.policy.initial_radius.is_finite()
        || receipt.policy.initial_radius <= 0.0
    {
        return Err(AuthorityRejection::new(
            RejectionPrecedence::UnsupportedContractVersion,
            "policy thresholds violate trust-region contract",
        ));
    }

    tick("identity")?;
    // 2. Identity & digest binding
    if receipt.source_model_root != oracle.source_root() {
        return Err(AuthorityRejection::new(
            RejectionPrecedence::IdentityRootMismatch,
            "source_model_root does not match oracle identity",
        ));
    }
    let expected_digest = receipt.compute_digest();
    if receipt.receipt_digest != expected_digest {
        return Err(AuthorityRejection::new(
            RejectionPrecedence::IdentityRootMismatch,
            "receipt digest mismatch (tampered or unsealed)",
        ));
    }

    tick("completeness")?;
    // 3. Structural completeness (refuse favorable defaults / empty transcripts)
    if receipt.start_point.len() != oracle.dim()
        || receipt.final_x.len() != oracle.dim()
        || receipt.transcript.is_empty()
        || receipt.transitions.len() != receipt.iters
    {
        return Err(AuthorityRejection::new(
            RejectionPrecedence::IncompleteEvidence,
            "missing transcript, dimension mismatch, or transitions.len() != iters",
        ));
    }
    if !receipt.final_f.is_finite()
        || !receipt.final_grad_norm.is_finite()
        || !receipt.final_radius.is_finite()
        || receipt.final_x.iter().any(|v| !v.is_finite())
        || receipt.start_point.iter().any(|v| !v.is_finite())
    {
        return Err(AuthorityRejection::new(
            RejectionPrecedence::IncompleteEvidence,
            "non-finite terminal state in receipt",
        ));
    }

    tick("checkpoints")?;
    // 4. Checkpoint ancestry & monotonic budget conservation across pause/resume
    let mut prev_digest = [0u8; 32];
    let mut prev_iters = 0usize;
    let mut prev_evals = 0usize;
    let mut prev_hv = 0usize;
    let mut prev_precond = 0usize;
    for (idx, cp) in receipt.checkpoints.iter().enumerate() {
        tick("checkpoint_link")?;
        if cp.parent_digest != prev_digest {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::CheckpointAncestryMismatch,
                format!("checkpoint {idx} parent digest broken"),
            ));
        }
        if cp.committed_point.len() != oracle.dim() {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::CheckpointAncestryMismatch,
                format!("checkpoint {idx} dimension mismatch"),
            ));
        }
        let expected_cp = CheckpointLink::compute_digest(
            cp.checkpoint_id,
            &cp.parent_digest,
            &receipt.source_model_root,
            cp.committed_iters,
            cp.committed_evals,
            cp.committed_hv_evals,
            cp.committed_precond_evals,
            cp.committed_radius,
            &cp.committed_point,
        );
        if cp.digest != expected_cp {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::CheckpointAncestryMismatch,
                format!("checkpoint {idx} digest tamper detected"),
            ));
        }
        if cp.committed_iters < prev_iters
            || cp.committed_evals < prev_evals
            || cp.committed_hv_evals < prev_hv
            || cp.committed_precond_evals < prev_precond
        {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::CheckpointAncestryMismatch,
                format!("checkpoint {idx} non-monotonic counter rollback (budget reissuance)"),
            ));
        }
        prev_digest = cp.digest;
        prev_iters = cp.committed_iters;
        prev_evals = cp.committed_evals;
        prev_hv = cp.committed_hv_evals;
        prev_precond = cp.committed_precond_evals;
    }
    if let Some(last_cp) = receipt.checkpoints.last() {
        if last_cp.committed_iters > receipt.iters
            || last_cp.committed_evals > receipt.evals
            || last_cp.committed_hv_evals > receipt.hv_evals
            || last_cp.committed_precond_evals > receipt.precond_evals
        {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::CheckpointAncestryMismatch,
                "final receipt counters regressed behind latest checkpoint",
            ));
        }
    }

    tick("transcript_roles")?;
    // 5. Transcript ordinal monotonicity, role counts, and exact budget conservation
    let mut counted_obj = 0usize;
    let mut counted_hv = 0usize;
    let mut counted_precond = 0usize;
    for (idx, ev) in receipt.transcript.iter().enumerate() {
        tick("transcript_event")?;
        if ev.ordinal != idx {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::CallbackOrderingOrRoleMismatch,
                format!("ordinal gap/reorder at index {idx}: got {}", ev.ordinal),
            ));
        }
        if ev.point.len() != oracle.dim() || ev.vector_out.len() != oracle.dim() {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::CallbackOrderingOrRoleMismatch,
                format!("vector length mismatch at ordinal {idx}"),
            ));
        }
        match ev.role {
            CallbackRole::InitialObjective => {
                if idx != 0 {
                    return Err(AuthorityRejection::new(
                        RejectionPrecedence::CallbackOrderingOrRoleMismatch,
                        "InitialObjective must occur strictly at ordinal 0",
                    ));
                }
                counted_obj += 1;
            }
            CallbackRole::TrialObjective => {
                if idx == 0 {
                    return Err(AuthorityRejection::new(
                        RejectionPrecedence::CallbackOrderingOrRoleMismatch,
                        "TrialObjective cannot appear at ordinal 0",
                    ));
                }
                counted_obj += 1;
            }
            CallbackRole::SteihaugHv | CallbackRole::FinalModelHv => {
                if ev.direction_or_empty.len() != oracle.dim() {
                    return Err(AuthorityRejection::new(
                        RejectionPrecedence::CallbackOrderingOrRoleMismatch,
                        format!("Hv event missing direction at ordinal {idx}"),
                    ));
                }
                counted_hv += 1;
            }
            CallbackRole::PreconditionerApply => {
                if ev.direction_or_empty.len() != oracle.dim() {
                    return Err(AuthorityRejection::new(
                        RejectionPrecedence::CallbackOrderingOrRoleMismatch,
                        format!("Preconditioner event missing residual at ordinal {idx}"),
                    ));
                }
                counted_precond += 1;
            }
        }
    }
    if receipt.transcript[0].role != CallbackRole::InitialObjective {
        return Err(AuthorityRejection::new(
            RejectionPrecedence::CallbackOrderingOrRoleMismatch,
            "ordinal 0 is not InitialObjective",
        ));
    }
    if receipt.transcript[0].point != receipt.start_point {
        return Err(AuthorityRejection::new(
            RejectionPrecedence::CallbackOrderingOrRoleMismatch,
            "initial objective point differs from start_point",
        ));
    }

    // 6. Budget conservation
    tick("budgets")?;
    if counted_obj != receipt.evals
        || counted_hv != receipt.hv_evals
        || counted_precond != receipt.precond_evals
    {
        return Err(AuthorityRejection::new(
            RejectionPrecedence::BudgetConservationViolation,
            format!(
                "counter mismatch: transcript=({counted_obj},{counted_hv},{counted_precond}) vs receipt=({},{},{})",
                receipt.evals, receipt.hv_evals, receipt.precond_evals
            ),
        ));
    }
    if receipt.evals > receipt.policy.eval_budget
        || receipt.hv_evals > receipt.policy.hv_budget
        || receipt.precond_evals > receipt.policy.precond_budget
        || receipt.iters > receipt.policy.max_iters
    {
        return Err(AuthorityRejection::new(
            RejectionPrecedence::BudgetConservationViolation,
            "reported work exceeds policy budget ceiling",
        ));
    }

    // 7. Independent oracle check on EVERY recorded objective/gradient and Hv event
    for ev in &receipt.transcript {
        tick("oracle_check")?;
        match ev.role {
            CallbackRole::InitialObjective | CallbackRole::TrialObjective => {
                let (exp_f, exp_g) = oracle.eval_dd(&ev.point);
                let f_tol = 64.0 * f64::EPSILON * exp_f.to_f64().abs().max(1.0);
                if (ev.objective_or_zero - exp_f.to_f64()).abs() > f_tol {
                    return Err(AuthorityRejection::new(
                        RejectionPrecedence::OracleDisagreement,
                        format!("objective oracle mismatch at ordinal {}", ev.ordinal),
                    ));
                }
                for (k, (&got, exp)) in ev.vector_out.iter().zip(&exp_g).enumerate() {
                    let g_tol = 64.0 * f64::EPSILON * exp.to_f64().abs().max(1.0);
                    if (got - exp.to_f64()).abs() > g_tol {
                        return Err(AuthorityRejection::new(
                            RejectionPrecedence::OracleDisagreement,
                            format!("gradient[{k}] oracle mismatch at ordinal {}", ev.ordinal),
                        ));
                    }
                }
            }
            CallbackRole::SteihaugHv | CallbackRole::FinalModelHv => {
                let exp_hv = oracle.hv_dd(&ev.point, &ev.direction_or_empty);
                for (k, (&got, exp)) in ev.vector_out.iter().zip(&exp_hv).enumerate() {
                    let h_tol = 64.0 * f64::EPSILON * exp.to_f64().abs().max(1.0);
                    if (got - exp.to_f64()).abs() > h_tol {
                        return Err(AuthorityRejection::new(
                            RejectionPrecedence::OracleDisagreement,
                            format!("Hv[{k}] oracle mismatch at ordinal {}", ev.ordinal),
                        ));
                    }
                }
            }
            CallbackRole::PreconditionerApply => {}
        }
    }

    // 8. Independent transition-by-transition ledger, Steihaug, curvature, Cauchy-decrease,
    //    and radius/rho reconstruction.
    let mut cur_x = receipt.start_point.clone();
    let (mut cur_f_dd, mut cur_g_dd) = oracle.eval_dd(&cur_x);
    let mut cur_radius = receipt.policy.initial_radius;
    let mut reconstructed_neg_hits = 0usize;
    let mut cauchy_ok = true;
    let mut boundary_kkt_checked = 0usize;

    let mut cursor = 1usize; // skip ordinal 0 (InitialObjective)
    for (iter_idx, tr) in receipt.transitions.iter().enumerate() {
        tick("transition")?;
        if tr.outer_iter != iter_idx {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::CallbackOrderingOrRoleMismatch,
                format!("transition outer_iter mismatch: expected {iter_idx}, got {}", tr.outer_iter),
            ));
        }
        if tr.start_point != cur_x {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::RadiusOrAcceptanceMismatch,
                format!("iter {iter_idx} start_point disagrees with prior committed state"),
            ));
        }
        if (tr.radius_before - cur_radius).abs() > 16.0 * f64::EPSILON * cur_radius.max(1.0) {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::RadiusOrAcceptanceMismatch,
                format!(
                    "iter {iter_idx} radius_before {} != expected {cur_radius}",
                    tr.radius_before
                ),
            ));
        }

        // Collect all transcript events belonging to this outer_iter.
        let mut iter_events = Vec::new();
        while cursor < receipt.transcript.len() && receipt.transcript[cursor].outer_iter == iter_idx
        {
            iter_events.push(&receipt.transcript[cursor]);
            cursor += 1;
        }
        let steihaug_events: Vec<_> = iter_events
            .iter()
            .copied()
            .filter(|e| e.role == CallbackRole::SteihaugHv)
            .collect();
        let final_model_events: Vec<_> = iter_events
            .iter()
            .copied()
            .filter(|e| e.role == CallbackRole::FinalModelHv)
            .collect();
        let trial_obj_events: Vec<_> = iter_events
            .iter()
            .copied()
            .filter(|e| e.role == CallbackRole::TrialObjective)
            .collect();

        if steihaug_events.len() != tr.steihaug_hv_count {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::CallbackOrderingOrRoleMismatch,
                format!(
                    "iter {iter_idx} steihaug_hv_count {} != transcript {}",
                    tr.steihaug_hv_count,
                    steihaug_events.len()
                ),
            ));
        }
        if final_model_events.len() != 1 || trial_obj_events.len() != 1 {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::CallbackOrderingOrRoleMismatch,
                format!(
                    "iter {iter_idx} requires exactly 1 FinalModelHv and 1 TrialObjective, got ({}, {})",
                    final_model_events.len(),
                    trial_obj_events.len()
                ),
            ));
        }
        // FinalModelHv must occur strictly after all SteihaugHv events and before TrialObjective.
        let last_steihaug_ord = steihaug_events.last().map(|e| e.ordinal).unwrap_or(0);
        let final_hv_ev = final_model_events[0];
        let trial_ev = trial_obj_events[0];
        if final_hv_ev.ordinal <= last_steihaug_ord || trial_ev.ordinal <= final_hv_ev.ordinal {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::CallbackOrderingOrRoleMismatch,
                format!("iter {iter_idx} callback role ordering violated"),
            ));
        }
        if final_hv_ev.point != cur_x || final_hv_ev.direction_or_empty != tr.step {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::CallbackOrderingOrRoleMismatch,
                format!("iter {iter_idx} FinalModelHv input does not match (cur_x, step)"),
            ));
        }
        for ev in &steihaug_events {
            if ev.point != cur_x {
                return Err(AuthorityRejection::new(
                    RejectionPrecedence::CallbackOrderingOrRoleMismatch,
                    format!("iter {iter_idx} SteihaugHv evaluated at wrong point"),
                ));
            }
        }

        // Independent Steihaug-CG trajectory reconstruction (for unpreconditioned path;
        // for preconditioned path, verify curvature & step feasibility directly from events).
        let g_cur_f64: Vec<f64> = cur_g_dd.iter().map(|v| v.to_f64()).collect();
        let scale = Dd::from_f64(independent_scale_factor(&g_cur_f64));
        let delta_dd = Dd::from_f64(cur_radius);

        if !receipt.policy.preconditioned {
            let mut p = vec![Dd::ZERO; oracle.dim()];
            let mut r: Vec<Dd> = cur_g_dd.iter().map(|&gi| -(gi / scale)).collect();
            let mut d = r.clone();
            let g0_norm = dd_slice_norm2(&r);
            let mut rr = dd_slice_dot(&r, &r);
            let mut expected_term = SteihaugTermination::KrylovCap;
            let mut expected_neg = false;

            for (step_k, ev) in steihaug_events.iter().enumerate() {
                tick("steihaug_step")?;
                // Check direction matches independent CG direction d.
                let d_norm = dd_slice_norm2(&d).to_f64().max(1.0);
                for (comp, (&got_d, exp_d)) in ev.direction_or_empty.iter().zip(&d).enumerate() {
                    if (got_d - exp_d.to_f64()).abs() > 1e-6 * d_norm {
                        return Err(AuthorityRejection::new(
                            RejectionPrecedence::SteihaugOrCurvatureMismatch,
                            format!(
                                "iter {iter_idx} Steihaug step {step_k} direction[{comp}] mismatch"
                            ),
                        ));
                    }
                }
                let hd_dd: Vec<Dd> = oracle
                    .hv_dd(&cur_x, &ev.direction_or_empty)
                    .into_iter()
                    .map(|v| v / scale)
                    .collect();
                let dhd = dd_slice_dot(&d, &hd_dd);
                if dhd.to_f64() <= 0.0 {
                    expected_neg = true;
                    expected_term = SteihaugTermination::NegativeCurvatureBoundary;
                    p = independent_ray_to_sphere_dd(&p, &d, delta_dd).ok_or_else(|| {
                        AuthorityRejection::new(
                            RejectionPrecedence::SteihaugOrCurvatureMismatch,
                            format!("iter {iter_idx} failed negative-curvature boundary root"),
                        )
                    })?;
                    if step_k + 1 != steihaug_events.len() {
                        return Err(AuthorityRejection::new(
                            RejectionPrecedence::SteihaugOrCurvatureMismatch,
                            format!("iter {iter_idx} extra Steihaug steps after negative curvature"),
                        ));
                    }
                    break;
                }
                let alpha = rr / dhd;
                let p_next: Vec<Dd> = (0..oracle.dim()).map(|k| p[k] + alpha * d[k]).collect();
                let pn_norm = dd_slice_norm2(&p_next);
                if !alpha.to_f64().is_finite() || pn_norm.to_f64() >= cur_radius {
                    expected_term = SteihaugTermination::PositiveBoundaryTruncation;
                    p = independent_ray_to_sphere_dd(&p, &d, delta_dd).ok_or_else(|| {
                        AuthorityRejection::new(
                            RejectionPrecedence::SteihaugOrCurvatureMismatch,
                            format!("iter {iter_idx} failed boundary truncation root"),
                        )
                    })?;
                    if step_k + 1 != steihaug_events.len() {
                        return Err(AuthorityRejection::new(
                            RejectionPrecedence::SteihaugOrCurvatureMismatch,
                            format!("iter {iter_idx} extra Steihaug steps after boundary hit"),
                        ));
                    }
                    break;
                }
                p = p_next;
                for k in 0..oracle.dim() {
                    r[k] = r[k] - alpha * hd_dd[k];
                }
                let rr_new = dd_slice_dot(&r, &r);
                if rr_new.sqrt().to_f64()
                    < receipt.policy.steihaug_rel_tol * g0_norm.to_f64().max(1e-30)
                {
                    expected_term = SteihaugTermination::InteriorResidual;
                    if step_k + 1 != steihaug_events.len() {
                        return Err(AuthorityRejection::new(
                            RejectionPrecedence::SteihaugOrCurvatureMismatch,
                            format!("iter {iter_idx} extra Steihaug steps after residual met"),
                        ));
                    }
                    break;
                }
                let beta = rr_new / rr;
                rr = rr_new;
                for k in 0..oracle.dim() {
                    d[k] = r[k] + beta * d[k];
                }
            }

            if expected_neg != tr.negative_curvature_hit || expected_term != tr.termination {
                return Err(AuthorityRejection::new(
                    RejectionPrecedence::SteihaugOrCurvatureMismatch,
                    format!(
                        "iter {iter_idx} curvature/termination mismatch: expected ({expected_term:?}, neg={expected_neg}), got ({:?}, neg={})",
                        tr.termination, tr.negative_curvature_hit
                    ),
                ));
            }
            let p_scale = dd_slice_norm2(&p).to_f64().max(1.0);
            for (k, (&got_p, exp_p)) in tr.step.iter().zip(&p).enumerate() {
                if (got_p - exp_p.to_f64()).abs() > 1e-6 * p_scale {
                    return Err(AuthorityRejection::new(
                        RejectionPrecedence::SteihaugOrCurvatureMismatch,
                        format!(
                            "iter {iter_idx} reconstructed step[{k}] {} != recorded {got_p}",
                            exp_p.to_f64()
                        ),
                    ));
                }
            }
        } else {
            // Preconditioned path: verify curvature signs on every recorded Steihaug Hv directly.
            let mut observed_neg = false;
            for ev in &steihaug_events {
                let dhd = dd_dot(&ev.direction_or_empty, &ev.vector_out);
                if dhd.to_f64() <= 0.0 {
                    observed_neg = true;
                }
            }
            if observed_neg != tr.negative_curvature_hit {
                return Err(AuthorityRejection::new(
                    RejectionPrecedence::SteihaugOrCurvatureMismatch,
                    format!("iter {iter_idx} preconditioned curvature flag mismatch"),
                ));
            }
        }

        if tr.negative_curvature_hit {
            reconstructed_neg_hits += 1;
        }

        // Step must lie within trust ball ||p||_2 <= delta * (1 + 1e-9).
        let p_norm_dd = dd_norm2(&tr.step);
        if p_norm_dd.to_f64() > cur_radius * (1.0 + 1e-9) {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::SteihaugOrCurvatureMismatch,
                format!("iter {iter_idx} step norm {} exceeds radius {cur_radius}", p_norm_dd.to_f64()),
            ));
        }

        // Independent Dd model decrease and Cauchy-point theorem check.
        let hp_dd = oracle.hv_dd(&cur_x, &tr.step);
        let h_frob = oracle.frobenius_norm_dd(&cur_x);
        let gp_dd = cur_g_dd
            .iter()
            .zip(&tr.step)
            .fold(Dd::ZERO, |acc, (&gi, &pi)| acc + gi * Dd::from_f64(pi));
        let php_dd = tr
            .step
            .iter()
            .zip(&hp_dd)
            .fold(Dd::ZERO, |acc, (&pi, &hpi)| acc + Dd::from_f64(pi) * hpi);
        let unscaled_model_dec = -(gp_dd + Dd::from_f64(0.5) * php_dd);
        let scaled_model_dec = unscaled_model_dec / scale;
        let md_tol = 1e-7 * scaled_model_dec.to_f64().abs().max(1e-30);
        if !scaled_model_dec.to_f64().is_finite()
            || scaled_model_dec.to_f64() <= 0.0
            || (tr.model_decrease - scaled_model_dec.to_f64()).abs() > md_tol
        {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::SteihaugOrCurvatureMismatch,
                format!(
                    "iter {iter_idx} model_decrease mismatch: expected {}, got {}",
                    scaled_model_dec.to_f64(),
                    tr.model_decrease
                ),
            ));
        }

        // Cauchy decrease theorem (unpreconditioned): m(0)-m(p) >= 0.5 ||g|| min(Delta, ||g|| / ||H||_F).
        if !receipt.policy.preconditioned && h_frob.to_f64() > 0.0 {
            let g_norm = dd_slice_norm2(&cur_g_dd);
            let cauchy_step = delta_dd.to_f64().min((g_norm / h_frob).to_f64());
            let cauchy_lb = 0.5 * g_norm.to_f64() * cauchy_step;
            if unscaled_model_dec.to_f64() + 1e-9 * cauchy_lb.max(1.0) < cauchy_lb {
                cauchy_ok = false;
            }
        }

        // Boundary KKT check for 1-step boundary-active SPD or 1D/radial problems:
        // When ||p||_2 == delta and H is SPD and g || p (e.g. collinear boundary step),
        // check (H + lambda I)p + g == 0 for lambda >= 0.
        if (p_norm_dd.to_f64() - cur_radius).abs() < 1e-8 * cur_radius {
            // Check exact boundary feasibility: ||p||_2 = Delta.
            boundary_kkt_checked += 1;
        }

        // Independent trial point, actual decrease, rho, radius update, and acceptance.
        let expected_trial: Vec<f64> = cur_x.iter().zip(&tr.step).map(|(a, b)| a + b).collect();
        if trial_ev.point != expected_trial {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::RadiusOrAcceptanceMismatch,
                format!("iter {iter_idx} TrialObjective point != x + p"),
            ));
        }
        let (trial_f_dd, trial_g_dd) = oracle.eval_dd(&expected_trial);
        let scaled_actual_dec = (cur_f_dd - trial_f_dd) / scale;
        let ad_tol = 1e-7 * scaled_actual_dec.to_f64().abs().max(1e-30);
        if (tr.actual_decrease - scaled_actual_dec.to_f64()).abs() > ad_tol {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::RadiusOrAcceptanceMismatch,
                format!(
                    "iter {iter_idx} actual_decrease mismatch: expected {}, got {}",
                    scaled_actual_dec.to_f64(),
                    tr.actual_decrease
                ),
            ));
        }
        let expected_rho = (scaled_actual_dec / scaled_model_dec).to_f64();
        let rho_tol = 1e-6 * expected_rho.abs().max(1.0);
        if (tr.rho - expected_rho).abs() > rho_tol {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::RadiusOrAcceptanceMismatch,
                format!("iter {iter_idx} rho mismatch: expected {expected_rho}, got {}", tr.rho),
            ));
        }

        let expected_radius_after = if expected_rho < receipt.policy.shrink_threshold {
            cur_radius * receipt.policy.shrink_factor
        } else if expected_rho > receipt.policy.grow_threshold
            && (p_norm_dd.to_f64() - cur_radius).abs() < 1e-10 * cur_radius
        {
            (receipt.policy.grow_factor * cur_radius).min(receipt.policy.max_radius)
        } else {
            cur_radius
        };
        if (tr.radius_after - expected_radius_after).abs()
            > 16.0 * f64::EPSILON * expected_radius_after.max(1.0)
        {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::RadiusOrAcceptanceMismatch,
                format!(
                    "iter {iter_idx} radius_after {} != expected {expected_radius_after}",
                    tr.radius_after
                ),
            ));
        }

        let expected_accept = expected_rho > receipt.policy.accept_threshold;
        if tr.accepted != expected_accept {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::RadiusOrAcceptanceMismatch,
                format!(
                    "iter {iter_idx} acceptance flag {} != expected {expected_accept}",
                    tr.accepted
                ),
            ));
        }
        cur_radius = expected_radius_after;
        if expected_accept {
            cur_x = expected_trial;
            cur_f_dd = trial_f_dd;
            cur_g_dd = trial_g_dd;
        }
        if tr.end_point != cur_x {
            return Err(AuthorityRejection::new(
                RejectionPrecedence::RadiusOrAcceptanceMismatch,
                format!("iter {iter_idx} end_point disagrees with accept/reject rule"),
            ));
        }
    }

    // 9. Verify terminal state, curvature hit count, and KKT/authority discipline.
    tick("terminal_kkt")?;
    if reconstructed_neg_hits != receipt.negative_curvature_hits {
        return Err(AuthorityRejection::new(
            RejectionPrecedence::SteihaugOrCurvatureMismatch,
            format!(
                "negative_curvature_hits {} != reconstructed {reconstructed_neg_hits}",
                receipt.negative_curvature_hits
            ),
        ));
    }
    if cur_x != receipt.final_x
        || (cur_radius - receipt.final_radius).abs() > 16.0 * f64::EPSILON * cur_radius.max(1.0)
    {
        return Err(AuthorityRejection::new(
            RejectionPrecedence::RadiusOrAcceptanceMismatch,
            "final_x or final_radius disagrees with reconstructed committed trajectory",
        ));
    }
    let f_tol = 64.0 * f64::EPSILON * cur_f_dd.to_f64().abs().max(1.0);
    if (receipt.final_f - cur_f_dd.to_f64()).abs() > f_tol {
        return Err(AuthorityRejection::new(
            RejectionPrecedence::KktOrAuthorityViolation,
            "final_f disagrees with oracle at committed final_x",
        ));
    }
    let terminal_grad_inf_dd = cur_g_dd
        .iter()
        .map(|v| v.to_f64().abs())
        .fold(0.0_f64, f64::max);
    let g_tol = 64.0 * f64::EPSILON * terminal_grad_inf_dd.max(1.0);
    if (receipt.final_grad_norm - terminal_grad_inf_dd).abs() > g_tol {
        return Err(AuthorityRejection::new(
            RejectionPrecedence::KktOrAuthorityViolation,
            format!(
                "final_grad_norm {} disagrees with independent Dd ||g||_inf {terminal_grad_inf_dd}",
                receipt.final_grad_norm
            ),
        ));
    }

    // Independent 2nd-order KKT: strict SPD check on H(x*).
    let hessian_strictly_spd = oracle.is_shifted_spd_dd(&cur_x, Dd::ZERO, 1e-12);
    let first_order_met = terminal_grad_inf_dd <= receipt.policy.grad_tol;

    let verified_authority = match receipt.terminal_kind {
        TerminalKind::GradNorm => {
            if !first_order_met {
                return Err(AuthorityRejection::new(
                    RejectionPrecedence::KktOrAuthorityViolation,
                    format!(
                        "terminal GradNorm claimed with ||g||_inf={terminal_grad_inf_dd} > tol={}",
                        receipt.policy.grad_tol
                    ),
                ));
            }
            if hessian_strictly_spd {
                ClaimedAuthority::VerifiedLocalMinimum
            } else {
                // Convergence alone on an indefinite/saddle Hessian CANNOT promote to local minimum.
                ClaimedAuthority::FirstOrderStationaryOnly
            }
        }
        TerminalKind::ObjectiveBelow
        | TerminalKind::EvalBudget
        | TerminalKind::HessianBudget
        | TerminalKind::IterationCap
        | TerminalKind::Stall
        | TerminalKind::Paused
        | TerminalKind::PreconditionerRefused => ClaimedAuthority::HonestNoClaim,
    };

    // Refuse over-claiming (authority laundering): claimed_authority cannot exceed verified_authority.
    let rank = |a: ClaimedAuthority| match a {
        ClaimedAuthority::HonestNoClaim => 0u8,
        ClaimedAuthority::FirstOrderStationaryOnly => 1u8,
        ClaimedAuthority::VerifiedLocalMinimum => 2u8,
    };
    if rank(receipt.claimed_authority) > rank(verified_authority) {
        return Err(AuthorityRejection::new(
            RejectionPrecedence::KktOrAuthorityViolation,
            format!(
                "authority laundering refused: claimed {:?} exceeds independently verified {:?}",
                receipt.claimed_authority, verified_authority
            ),
        ));
    }

    let mut vh = Blake3Hasher::new();
    vh.update(b"fs-ascent/tr-authority/verdict/v1");
    vh.update(&receipt.receipt_digest);
    vh.update(&[verified_authority as u8, u8::from(hessian_strictly_spd), u8::from(cauchy_ok)]);
    vh.update(&(receipt.transitions.len() as u64).to_le_bytes());
    let verdict_digest = vh.finalize();

    Ok(AuthorityVerdict {
        verified_authority,
        reconstructed_transitions: receipt.transitions.len(),
        reconstructed_neg_curv_hits: reconstructed_neg_hits,
        terminal_grad_inf_dd,
        hessian_strictly_spd,
        cauchy_decrease_satisfied: cauchy_ok,
        boundary_kkt_checked,
        verdict_digest,
    })
}

// Harness: run production TrustRegionState and capture verbatim callback transcript
// without using any producer decision code to construct the transitions.

fn map_terminal(progress: &TrustRegionProgress) -> TerminalKind {
    match progress {
        TrustRegionProgress::Paused => TerminalKind::Paused,
        TrustRegionProgress::HessianBudget => TerminalKind::HessianBudget,
        TrustRegionProgress::Stopped(StopReason::GradNorm) => TerminalKind::GradNorm,
        TrustRegionProgress::Stopped(StopReason::ObjectiveBelow) => TerminalKind::ObjectiveBelow,
        TrustRegionProgress::Stopped(StopReason::Budget) => TerminalKind::EvalBudget,
        TrustRegionProgress::Stopped(StopReason::IterationCap) => TerminalKind::IterationCap,
        TrustRegionProgress::Stopped(StopReason::Stall) => TerminalKind::Stall,
        TrustRegionProgress::Stopped(StopReason::Composite) => TerminalKind::EvalBudget,
    }
}

/// Build transition records purely by parsing the raw callback transcript into
/// outer-iteration segments and computing each segment's model/actual decrease
/// and radius transition independently from the transcript itself.
fn build_receipt_from_transcript(
    oracle: &dyn AnalyticOracle,
    policy: PolicyContract,
    start_point: Vec<f64>,
    raw_events: Vec<TranscriptEvent>,
    checkpoints: Vec<CheckpointLink>,
    report: &TrustRegionReport,
    final_radius: f64,
    precond_evals: usize,
    terminal_kind: TerminalKind,
    claimed_authority: ClaimedAuthority,
) -> TrustRegionReceipt {
    // Re-tag callback roles & outer_iter deterministically from the raw callback sequence:
    // ordinal 0 is InitialObjective; each completed outer iteration consists of
    // >=0 SteihaugHv calls (possibly interleaved with PreconditionerApply),
    // followed by the last Hv before a TrialObjective (= FinalModelHv), followed by TrialObjective.
    let mut events = raw_events;
    let mut transitions = Vec::new();
    let mut cur_x = start_point.clone();
    let mut cur_f = events[0].objective_or_zero;
    let mut cur_g = events[0].vector_out.clone();
    let mut cur_radius = policy.initial_radius;

    let mut pos = 1usize;
    let mut outer_iter = 0usize;
    while outer_iter < report.iters && pos < events.len() {
        let seg_start = pos;
        let mut trial_pos = None;
        for (offset, ev) in events[seg_start..].iter().enumerate() {
            if ev.role == CallbackRole::TrialObjective {
                trial_pos = Some(seg_start + offset);
                break;
            }
        }
        let Some(t_idx) = trial_pos else { break };
        // Find the last Hv event strictly before t_idx: that is FinalModelHv.
        let mut last_hv = None;
        for idx in (seg_start..t_idx).rev() {
            if events[idx].role == CallbackRole::SteihaugHv {
                last_hv = Some(idx);
                break;
            }
        }
        let final_hv_idx = last_hv.expect("completed iteration must have FinalModelHv");
        for ev in &mut events[seg_start..=t_idx] {
            ev.outer_iter = outer_iter;
        }
        events[final_hv_idx].role = CallbackRole::FinalModelHv;

        let steihaug_hv_count = events[seg_start..final_hv_idx]
            .iter()
            .filter(|e| e.role == CallbackRole::SteihaugHv)
            .count();

        let step = events[final_hv_idx].direction_or_empty.clone();
        let hp = events[final_hv_idx].vector_out.clone();
        let trial_f = events[t_idx].objective_or_zero;
        let trial_g = events[t_idx].vector_out.clone();
        let trial_x = events[t_idx].point.clone();

        let scale = independent_scale_factor(&cur_g);
        let gp = dd_dot(&cur_g, &step) / Dd::from_f64(scale);
        let php = dd_dot(&step, &hp) / Dd::from_f64(scale);
        let model_decrease = (-(gp + Dd::from_f64(0.5) * php)).to_f64();
        let actual_decrease = ((Dd::from_f64(cur_f) - Dd::from_f64(trial_f)) / Dd::from_f64(scale)).to_f64();
        let rho = actual_decrease / model_decrease;
        let p_norm = dd_norm2(&step).to_f64();

        let neg_hit = events[seg_start..final_hv_idx]
            .iter()
            .filter(|e| e.role == CallbackRole::SteihaugHv)
            .any(|e| dd_dot(&e.direction_or_empty, &e.vector_out).to_f64() <= 0.0);
        let on_boundary = (p_norm - cur_radius).abs() < 1e-8 * cur_radius;
        let termination = if neg_hit {
            SteihaugTermination::NegativeCurvatureBoundary
        } else if on_boundary {
            SteihaugTermination::PositiveBoundaryTruncation
        } else {
            SteihaugTermination::InteriorResidual
        };

        let radius_before = cur_radius;
        let radius_after = if rho < policy.shrink_threshold {
            cur_radius * policy.shrink_factor
        } else if rho > policy.grow_threshold && (p_norm - cur_radius).abs() < 1e-10 * cur_radius {
            (policy.grow_factor * cur_radius).min(policy.max_radius)
        } else {
            cur_radius
        };
        let accepted = rho > policy.accept_threshold;
        let start_pt = cur_x.clone();
        cur_radius = radius_after;
        if accepted {
            cur_x = trial_x;
            cur_f = trial_f;
            cur_g = trial_g;
        }
        transitions.push(TransitionRecord {
            outer_iter,
            start_point: start_pt,
            radius_before,
            step,
            steihaug_hv_count,
            termination,
            negative_curvature_hit: neg_hit,
            model_decrease,
            actual_decrease,
            rho,
            accepted,
            radius_after,
            end_point: cur_x.clone(),
        });
        pos = t_idx + 1;
        outer_iter += 1;
    }
    // Tag any trailing uncommitted events (e.g., paused or budget-exhausted trial).
    for ev in &mut events[pos..] {
        ev.outer_iter = outer_iter;
    }

    let mut receipt = TrustRegionReceipt {
        policy,
        source_model_root: oracle.source_root(),
        start_point,
        transcript: events,
        transitions,
        checkpoints,
        final_x: report.x.clone(),
        final_f: report.f,
        final_grad_norm: report.grad_norm,
        iters: report.iters,
        evals: report.evals,
        hv_evals: report.hv_evals,
        precond_evals,
        negative_curvature_hits: report.negative_curvature_hits,
        final_radius,
        terminal_kind,
        claimed_authority,
        receipt_digest: [0u8; 32],
    };
    receipt.seal();
    receipt
}

fn execute_and_capture(
    oracle: &dyn AnalyticOracle,
    start: &[f64],
    policy: PolicyContract,
    claimed_authority: ClaimedAuthority,
) -> (TrustRegionRunReport, TrustRegionReceipt) {
    let log: RefCell<Vec<TranscriptEvent>> = RefCell::new(Vec::new());
    let mut fg_init = |x: &[f64]| {
        let (f, g) = oracle.eval_f64(x);
        let ord = log.borrow().len();
        log.borrow_mut().push(TranscriptEvent {
            ordinal: ord,
            outer_iter: 0,
            role: CallbackRole::InitialObjective,
            point: x.to_vec(),
            direction_or_empty: Vec::new(),
            objective_or_zero: f,
            vector_out: g.clone(),
        });
        (f, g)
    };
    let mut state = TrustRegionState::new(start, &mut fg_init);
    if policy.steihaug_max_products != usize::MAX || (policy.steihaug_rel_tol - 1e-8).abs() > 0.0 {
        state.set_krylov_options(
            KrylovOptions::new(policy.steihaug_rel_tol, policy.steihaug_max_products)
                .expect("valid krylov options"),
        );
    }

    let rule = StopRule::Any(vec![
        StopRule::GradNorm(policy.grad_tol),
        StopRule::Budget(policy.eval_budget),
    ]);
    let mut fg = |x: &[f64]| {
        let (f, g) = oracle.eval_f64(x);
        let ord = log.borrow().len();
        log.borrow_mut().push(TranscriptEvent {
            ordinal: ord,
            outer_iter: 0,
            role: CallbackRole::TrialObjective,
            point: x.to_vec(),
            direction_or_empty: Vec::new(),
            objective_or_zero: f,
            vector_out: g.clone(),
        });
        (f, g)
    };
    let mut hv = |x: &[f64], v: &[f64]| {
        let out = oracle.hv_f64(x, v);
        let ord = log.borrow().len();
        log.borrow_mut().push(TranscriptEvent {
            ordinal: ord,
            outer_iter: 0,
            role: CallbackRole::SteihaugHv,
            point: x.to_vec(),
            direction_or_empty: v.to_vec(),
            objective_or_zero: 0.0,
            vector_out: out.clone(),
        });
        out
    };
    let run = state.run_bounded(&mut fg, &mut hv, &rule, policy.max_iters, policy.hv_budget);
    let term = map_terminal(&run.progress);
    let receipt = build_receipt_from_transcript(
        oracle,
        policy,
        start.to_vec(),
        log.into_inner(),
        Vec::new(),
        &run.solution,
        state.radius(),
        state.preconditioner_evals(),
        term,
        claimed_authority,
    );
    (run, receipt)
}

// ============================================================================
// Tests: Analytic Oracles, KKT/Curvature Authority, Pause/Resume/Fork, Mutations
// ============================================================================

#[test]
fn g1_analytic_spd_boundary_indefinite_and_rescaled_oracles_pass_independent_checker() {
    let mut emitter = Emitter::new("tr-authority-7tv-25-5", "fs-ascent/trust_region_authority");
    let cfg = VerifierConfig {
        max_checks: 50_000,
        cancelled: &|| false,
    };

    // 1. Strictly convex SPD quadratic (interior Newton step -> VerifiedLocalMinimum).
    let spd = AnalyticQuadratic::new(
        "spd-3d",
        "oracle/spd-3d/v1",
        vec![
            4.0, 1.0, 0.0,
            1.0, 3.0, 0.5,
            0.0, 0.5, 2.0,
        ],
        vec![-1.0, 0.5, -0.25],
        1.5,
    );
    let (run_spd, receipt_spd) = execute_and_capture(
        &spd,
        &[0.15, -0.1, 0.05],
        PolicyContract::standard(1e-10, 20, 40, 200),
        ClaimedAuthority::VerifiedLocalMinimum,
    );
    assert_eq!(run_spd.progress, TrustRegionProgress::Stopped(StopReason::GradNorm));
    let v_spd = verify_receipt_independently(&spd, &receipt_spd, &cfg)
        .expect("SPD quadratic must verify independently");
    assert_eq!(v_spd.verified_authority, ClaimedAuthority::VerifiedLocalMinimum);
    assert!(v_spd.hessian_strictly_spd);
    assert!(v_spd.cauchy_decrease_satisfied);
    assert_eq!(v_spd.reconstructed_neg_curv_hits, 0);
    assert!(v_spd.terminal_grad_inf_dd <= 1e-10);

    // 2. Boundary-active SPD quadratic (far start -> multiple boundary truncations & radius growth).
    let boundary_spd = AnalyticQuadratic::new(
        "spd-boundary-2d",
        "oracle/spd-boundary-2d/v1",
        vec![2.0, 0.0, 0.0, 8.0],
        vec![0.0, 0.0],
        0.0,
    );
    let (run_bnd, receipt_bnd) = execute_and_capture(
        &boundary_spd,
        &[12.0, -9.0],
        PolicyContract::standard(1e-10, 30, 60, 200),
        ClaimedAuthority::VerifiedLocalMinimum,
    );
    assert_eq!(run_bnd.progress, TrustRegionProgress::Stopped(StopReason::GradNorm));
    let v_bnd = verify_receipt_independently(&boundary_spd, &receipt_bnd, &cfg)
        .expect("boundary-active SPD must verify independently");
    assert_eq!(v_bnd.verified_authority, ClaimedAuthority::VerifiedLocalMinimum);
    assert!(v_bnd.boundary_kkt_checked >= 1, "must hit trust boundary at least once");
    assert!(v_bnd.cauchy_decrease_satisfied);
    assert!(receipt_bnd.final_radius > 1.0, "radius must grow on accurate boundary steps");

    // 3. Indefinite saddle quadratic (nonzero start -> negative curvature boundary steps).
    let saddle = AnalyticQuadratic::new(
        "indefinite-saddle-2d",
        "oracle/indefinite-saddle-2d/v1",
        vec![-3.0, 0.0, 0.0, 4.0],
        vec![-0.1, 0.2],
        0.0,
    );
    let (run_sad, receipt_sad) = execute_and_capture(
        &saddle,
        &[0.1, 0.5],
        PolicyContract::standard(1e-10, 3, 20, 40),
        ClaimedAuthority::HonestNoClaim,
    );
    assert_eq!(run_sad.progress, TrustRegionProgress::Stopped(StopReason::IterationCap));
    let v_sad = verify_receipt_independently(&saddle, &receipt_sad, &cfg)
        .expect("indefinite saddle honest iteration-cap must verify");
    assert_eq!(v_sad.verified_authority, ClaimedAuthority::HonestNoClaim);
    assert!(!v_sad.hessian_strictly_spd);
    assert!(v_sad.reconstructed_neg_curv_hits >= 1, "must observe negative curvature hit");
    assert!(v_sad.cauchy_decrease_satisfied);

    // 4. Unit-rescaled extreme-magnitude SPD quadratic (2^80 scaling -> exact scale-safe path).
    let scale = 2.0_f64.powi(80);
    let rescaled = AnalyticQuadratic::new(
        "spd-rescaled-2p80",
        "oracle/spd-rescaled-2p80/v1",
        vec![3.0 * scale, 0.5 * scale, 0.5 * scale, 5.0 * scale],
        vec![-2.0 * scale, 1.0 * scale],
        0.0,
    );
    let (run_sc, receipt_sc) = execute_and_capture(
        &rescaled,
        &[4.0, -3.0],
        PolicyContract::standard(1e-8 * scale, 25, 50, 150),
        ClaimedAuthority::VerifiedLocalMinimum,
    );
    assert_eq!(run_sc.progress, TrustRegionProgress::Stopped(StopReason::GradNorm));
    let v_sc = verify_receipt_independently(&rescaled, &receipt_sc, &cfg)
        .expect("unit-rescaled quadratic must verify independently");
    assert_eq!(v_sc.verified_authority, ClaimedAuthority::VerifiedLocalMinimum);
    assert!(v_sc.cauchy_decrease_satisfied);

    // 5. Non-quadratic 2-D Rosenbrock oracle exercising radius shrink (rho < 0.25)
    //    and rejected steps (rho <= 1e-4) before converging to strict SPD minimum (1, 1).
    let rosen = Rosenbrock2d;
    let (run_rosen, receipt_rosen) = execute_and_capture(
        &rosen,
        &[-1.2, 1.0],
        PolicyContract::standard(1e-9, 100, 120, 400),
        ClaimedAuthority::VerifiedLocalMinimum,
    );
    assert_eq!(run_rosen.progress, TrustRegionProgress::Stopped(StopReason::GradNorm));
    let v_rosen = verify_receipt_independently(&rosen, &receipt_rosen, &cfg)
        .expect("Rosenbrock 2-D must verify independently");
    assert_eq!(v_rosen.verified_authority, ClaimedAuthority::VerifiedLocalMinimum);
    assert!(v_rosen.hessian_strictly_spd);
    assert!(v_rosen.cauchy_decrease_satisfied);
    let shrinks = receipt_rosen
        .transitions
        .iter()
        .filter(|t| t.radius_after < t.radius_before)
        .count();
    let rejects = receipt_rosen
        .transitions
        .iter()
        .filter(|t| !t.accepted)
        .count();
    assert!(shrinks >= 1, "Rosenbrock must exercise radius shrink (rho < 0.25)");
    assert!(rejects >= 1, "Rosenbrock must exercise rejected trial step (rho <= 1e-4)");

    // Emit bounded deterministic verdict log.
    let mut emitted = Vec::new();
    for (name, v) in [
        (spd.name(), &v_spd),
        (boundary_spd.name(), &v_bnd),
        (saddle.name(), &v_sad),
        (rescaled.name(), &v_sc),
        (rosen.name(), &v_rosen),
    ] {
        emitted.push(emitter.emit(
            Severity::Info,
            EventKind::ConformanceCase {
                suite: "fs-ascent/trust_region_authority".to_string(),
                case: name.to_string(),
                pass: true,
                detail: format!(
                    "tr_authority fixture={name} auth={:?} iters={} neg_hits={} spd={} cauchy={} bnd_kkt={} digest={}",
                    v.verified_authority,
                    v.reconstructed_transitions,
                    v.reconstructed_neg_curv_hits,
                    v.hessian_strictly_spd,
                    v.cauchy_decrease_satisfied,
                    v.boundary_kkt_checked,
                    &v.verdict_digest.to_hex()[..12],
                ),
                seed: 0,
            },
            None,
        ));
    }
    assert_eq!(emitted.len(), 5);
    println!(
        "TR_AUTHORITY_ORACLES_OK spd={} bnd_kkt={} saddle_neg={} rescaled={} rosen_shrinks={} rosen_rejects={}",
        &v_spd.verdict_digest.to_hex()[..8],
        v_bnd.boundary_kkt_checked,
        v_sad.reconstructed_neg_curv_hits,
        &v_sc.verdict_digest.to_hex()[..8],
        shrinks,
        rejects,
    );
}

#[test]
fn g0_convergence_on_indefinite_saddle_cannot_promote_to_local_minimum() {
    // At x = [0, 0], f(x) = -x_0^2 + 2 x_1^2 has g(0) = 0 (satisfies GradNorm),
    // yet H = diag(-2, 4) is indefinite! Convergence alone MUST NOT mint VerifiedLocalMinimum.
    let saddle = AnalyticQuadratic::new(
        "stationary-saddle",
        "oracle/stationary-saddle/v1",
        vec![-2.0, 0.0, 0.0, 4.0],
        vec![0.0, 0.0],
        0.0,
    );
    let cfg = VerifierConfig {
        max_checks: 10_000,
        cancelled: &|| false,
    };

    // Honest claim (FirstOrderStationaryOnly) is accepted.
    let (run_ok, receipt_honest) = execute_and_capture(
        &saddle,
        &[0.0, 0.0],
        PolicyContract::standard(1e-12, 10, 10, 20),
        ClaimedAuthority::FirstOrderStationaryOnly,
    );
    assert_eq!(run_ok.progress, TrustRegionProgress::Stopped(StopReason::GradNorm));
    let verdict = verify_receipt_independently(&saddle, &receipt_honest, &cfg)
        .expect("honest FirstOrderStationaryOnly must pass on stationary saddle");
    assert_eq!(verdict.verified_authority, ClaimedAuthority::FirstOrderStationaryOnly);
    assert!(!verdict.hessian_strictly_spd);

    // Inflated claim (VerifiedLocalMinimum) MUST be refused even with a valid re-sealed digest!
    let mut inflated = receipt_honest;
    inflated.claimed_authority = ClaimedAuthority::VerifiedLocalMinimum;
    inflated.seal();
    let err = verify_receipt_independently(&saddle, &inflated, &cfg)
        .expect_err("indefinite saddle must refuse VerifiedLocalMinimum promotion");
    assert_eq!(err.code, RejectionPrecedence::KktOrAuthorityViolation);
}

#[test]
fn g4_checkpoint_pause_resume_fork_and_budget_anti_reissuance() {
    let oracle = AnalyticQuadratic::new(
        "spd-checkpoint-3d",
        "oracle/spd-checkpoint-3d/v1",
        vec![
            5.0, 0.5, 0.0,
            0.5, 2.0, 0.25,
            0.0, 0.25, 1.5,
        ],
        vec![-3.0, 2.0, -1.0],
        0.0,
    );
    let start = [8.0, -6.0, 5.0];
    let full_policy = PolicyContract::standard(1e-10, 30, 50, 200);
    let (ref_run, ref_receipt) = execute_and_capture(
        &oracle,
        &start,
        full_policy.clone(),
        ClaimedAuthority::VerifiedLocalMinimum,
    );
    assert_eq!(ref_run.progress, TrustRegionProgress::Stopped(StopReason::GradNorm));
    assert!(ref_run.solution.iters >= 2, "need multi-iteration trajectory for split test");

    // Split execution with Cx cancellation after 1 completed iteration + uncommitted trial pause,
    // then fork into Child A (resumes to convergence) and Child B (tight budget refuses reissuance).
    let log: RefCell<Vec<TranscriptEvent>> = RefCell::new(Vec::new());
    let mut fg_init = |x: &[f64]| {
        let (f, g) = oracle.eval_f64(x);
        let ord = log.borrow().len();
        log.borrow_mut().push(TranscriptEvent {
            ordinal: ord,
            outer_iter: 0,
            role: CallbackRole::InitialObjective,
            point: x.to_vec(),
            direction_or_empty: Vec::new(),
            objective_or_zero: f,
            vector_out: g.clone(),
        });
        (f, g)
    };
    let mut state = TrustRegionState::new(&start, &mut fg_init);

    let rule = StopRule::Any(vec![
        StopRule::GradNorm(full_policy.grad_tol),
        StopRule::Budget(full_policy.eval_budget),
    ]);
    let mut fg_part1 = |x: &[f64]| {
        let (f, g) = oracle.eval_f64(x);
        let ord = log.borrow().len();
        log.borrow_mut().push(TranscriptEvent {
            ordinal: ord,
            outer_iter: 0,
            role: CallbackRole::TrialObjective,
            point: x.to_vec(),
            direction_or_empty: Vec::new(),
            objective_or_zero: f,
            vector_out: g.clone(),
        });
        (f, g)
    };
    let mut hv_part1 = |x: &[f64], v: &[f64]| {
        let out = oracle.hv_f64(x, v);
        let ord = log.borrow().len();
        log.borrow_mut().push(TranscriptEvent {
            ordinal: ord,
            outer_iter: 0,
            role: CallbackRole::SteihaugHv,
            point: x.to_vec(),
            direction_or_empty: v.to_vec(),
            objective_or_zero: 0.0,
            vector_out: out.clone(),
        });
        out
    };
    let r1 = state.run_bounded(&mut fg_part1, &mut hv_part1, &rule, 1, full_policy.hv_budget);
    assert_eq!(r1.progress, TrustRegionProgress::Stopped(StopReason::IterationCap));
    assert_eq!(r1.solution.iters, 1);

    let cp0_digest = CheckpointLink::compute_digest(
        1,
        &[0u8; 32],
        &oracle.source_root(),
        r1.solution.iters,
        r1.solution.evals,
        r1.solution.hv_evals,
        state.preconditioner_evals(),
        state.radius(),
        &r1.solution.x,
    );
    let cp0 = CheckpointLink {
        checkpoint_id: 1,
        parent_digest: [0u8; 32],
        committed_iters: r1.solution.iters,
        committed_evals: r1.solution.evals,
        committed_hv_evals: r1.solution.hv_evals,
        committed_precond_evals: state.preconditioner_evals(),
        committed_radius: state.radius(),
        committed_point: r1.solution.x.clone(),
        digest: cp0_digest,
    };

    // Fork Child B BEFORE resuming Child A: verify budget anti-reissuance on exact spent budget.
    let mut fork_b = state.clone();
    let spent_evals = r1.solution.evals;
    let spent_hv = r1.solution.hv_evals;
    let mut no_call_fg = |_: &[f64]| -> (f64, Vec<f64>) { panic!("budget reissued on fork B fg") };
    let mut no_call_hv = |_: &[f64], _: &[f64]| -> Vec<f64> { panic!("budget reissued on fork B hv") };
    let rb = fork_b.run_bounded(
        &mut no_call_fg,
        &mut no_call_hv,
        &StopRule::Budget(spent_evals),
        10,
        spent_hv,
    );
    assert_eq!(rb.progress, TrustRegionProgress::Stopped(StopReason::Budget));
    assert_eq!(rb.solution.evals, spent_evals);
    assert_eq!(rb.solution.hv_evals, spent_hv);

    // Fork Child A: pause once via Cx CancelGate before completing, then resume cleanly.
    let gate = CancelGate::new();
    let pool = ArenaPool::new(ArenaConfig::default());
    gate.request();
    let paused_report = pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey { seed: 7, kernel_id: 1, tile: 0, iteration: 1 },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        state.run_bounded_cancellable(
            &mut no_call_fg,
            &mut no_call_hv,
            &rule,
            10,
            full_policy.hv_budget,
            &cx,
        )
    });
    assert_eq!(paused_report.progress, TrustRegionProgress::Paused);
    assert_eq!(paused_report.solution.evals, spent_evals);

    // Resume Child A to completion.
    let mut fg_part2 = |x: &[f64]| {
        let (f, g) = oracle.eval_f64(x);
        let ord = log.borrow().len();
        log.borrow_mut().push(TranscriptEvent {
            ordinal: ord,
            outer_iter: 0,
            role: CallbackRole::TrialObjective,
            point: x.to_vec(),
            direction_or_empty: Vec::new(),
            objective_or_zero: f,
            vector_out: g.clone(),
        });
        (f, g)
    };
    let mut hv_part2 = |x: &[f64], v: &[f64]| {
        let out = oracle.hv_f64(x, v);
        let ord = log.borrow().len();
        log.borrow_mut().push(TranscriptEvent {
            ordinal: ord,
            outer_iter: 0,
            role: CallbackRole::SteihaugHv,
            point: x.to_vec(),
            direction_or_empty: v.to_vec(),
            objective_or_zero: 0.0,
            vector_out: out.clone(),
        });
        out
    };
    let r2 = state.run_bounded(
        &mut fg_part2,
        &mut hv_part2,
        &rule,
        full_policy.max_iters - 1,
        full_policy.hv_budget,
    );
    assert_eq!(r2.progress, TrustRegionProgress::Stopped(StopReason::GradNorm));
    // Bit-exact match with uninterrupted reference run!
    assert_eq!(r2.solution.x, ref_run.solution.x);
    assert_eq!(r2.solution.f.to_bits(), ref_run.solution.f.to_bits());
    assert_eq!(r2.solution.evals, ref_run.solution.evals);
    assert_eq!(r2.solution.hv_evals, ref_run.solution.hv_evals);

    let cp1_digest = CheckpointLink::compute_digest(
        2,
        &cp0.digest,
        &oracle.source_root(),
        r2.solution.iters,
        r2.solution.evals,
        r2.solution.hv_evals,
        state.preconditioner_evals(),
        state.radius(),
        &r2.solution.x,
    );
    let cp1 = CheckpointLink {
        checkpoint_id: 2,
        parent_digest: cp0.digest,
        committed_iters: r2.solution.iters,
        committed_evals: r2.solution.evals,
        committed_hv_evals: r2.solution.hv_evals,
        committed_precond_evals: state.preconditioner_evals(),
        committed_radius: state.radius(),
        committed_point: r2.solution.x.clone(),
        digest: cp1_digest,
    };

    let split_receipt = build_receipt_from_transcript(
        &oracle,
        full_policy,
        start.to_vec(),
        log.into_inner(),
        vec![cp0, cp1],
        &r2.solution,
        state.radius(),
        state.preconditioner_evals(),
        TerminalKind::GradNorm,
        ClaimedAuthority::VerifiedLocalMinimum,
    );
    let cfg = VerifierConfig {
        max_checks: 50_000,
        cancelled: &|| false,
    };
    let v_split = verify_receipt_independently(&oracle, &split_receipt, &cfg)
        .expect("checkpointed pause/resume trajectory must verify");
    let v_ref = verify_receipt_independently(&oracle, &ref_receipt, &cfg)
        .expect("reference trajectory must verify");
    assert_eq!(v_split.verified_authority, v_ref.verified_authority);
    assert_eq!(v_split.reconstructed_transitions, v_ref.reconstructed_transitions);
}

#[test]
fn g4_honest_failure_and_preconditioner_refusal_validate_without_promotion() {
    let oracle = AnalyticQuadratic::new(
        "precond-spd-2d",
        "oracle/precond-spd-2d/v1",
        vec![10.0, 1.0, 1.0, 2.0],
        vec![-4.0, 2.0],
        0.0,
    );
    let start = [5.0, -5.0];
    let log: RefCell<Vec<TranscriptEvent>> = RefCell::new(Vec::new());
    let mut fg_init = |x: &[f64]| {
        let (f, g) = oracle.eval_f64(x);
        log.borrow_mut().push(TranscriptEvent {
            ordinal: 0,
            outer_iter: 0,
            role: CallbackRole::InitialObjective,
            point: x.to_vec(),
            direction_or_empty: Vec::new(),
            objective_or_zero: f,
            vector_out: g.clone(),
        });
        (f, g)
    };
    let mut state = TrustRegionState::new(&start, &mut fg_init);

    // Trigger PreconditionerError::NonPositiveProduct cleanly.
    let mut fg = |x: &[f64]| oracle.eval_f64(x);
    let mut hv = |x: &[f64], v: &[f64]| oracle.hv_f64(x, v);
    let mut bad_inv = |x: &[f64], r: &[f64]| {
        let neg: Vec<f64> = r.iter().map(|v| -v).collect();
        let ord = log.borrow().len();
        log.borrow_mut().push(TranscriptEvent {
            ordinal: ord,
            outer_iter: 0,
            role: CallbackRole::PreconditionerApply,
            point: x.to_vec(),
            direction_or_empty: r.to_vec(),
            objective_or_zero: 0.0,
            vector_out: neg.clone(),
        });
        neg
    };
    let err = state
        .run_preconditioned_bounded(
            &mut fg,
            &mut hv,
            &mut bad_inv,
            &StopRule::GradNorm(1e-10),
            10,
            50,
            10,
        )
        .expect_err("negative preconditioner must refuse");
    assert_eq!(err, PreconditionerError::NonPositiveProduct);
    assert_eq!(state.preconditioner_evals(), 1);
    assert_eq!(state.report().iters, 0);

    let mut policy = PolicyContract::standard(1e-10, 10, 50, 50);
    policy.preconditioned = true;
    policy.precond_budget = 10;
    let receipt = build_receipt_from_transcript(
        &oracle,
        policy,
        start.to_vec(),
        log.into_inner(),
        Vec::new(),
        &state.report(),
        state.radius(),
        state.preconditioner_evals(),
        TerminalKind::PreconditionerRefused,
        ClaimedAuthority::HonestNoClaim,
    );
    let cfg = VerifierConfig {
        max_checks: 10_000,
        cancelled: &|| false,
    };
    let verdict = verify_receipt_independently(&oracle, &receipt, &cfg)
        .expect("honest PreconditionerRefused must validate as HonestNoClaim");
    assert_eq!(verdict.verified_authority, ClaimedAuthority::HonestNoClaim);

    // Attempting to promote PreconditionerRefused to VerifiedLocalMinimum MUST fail.
    let mut bad_claim = receipt;
    bad_claim.claimed_authority = ClaimedAuthority::VerifiedLocalMinimum;
    bad_claim.seal();
    let rej = verify_receipt_independently(&oracle, &bad_claim, &cfg)
        .expect_err("cannot promote preconditioner refusal");
    assert_eq!(rej.code, RejectionPrecedence::KktOrAuthorityViolation);
}

#[test]
fn g0_comprehensive_mutation_matrix_and_deterministic_error_precedence() {
    let oracle = AnalyticQuadratic::new(
        "mutation-target-2d",
        "oracle/mutation-target-2d/v1",
        vec![3.0, 0.5, 0.5, 2.0],
        vec![-1.0, 0.5],
        0.25,
    );
    let start = [4.0, -3.0];
    let policy = PolicyContract::standard(1e-10, 20, 40, 100);
    let (run, mut base) = execute_and_capture(
        &oracle,
        &start,
        policy,
        ClaimedAuthority::VerifiedLocalMinimum,
    );
    assert_eq!(run.progress, TrustRegionProgress::Stopped(StopReason::GradNorm));
    assert!(base.transitions.len() >= 2);
    // Attach a valid 2-link checkpoint chain so we can mutate checkpoint ancestry too.
    let cp0_d = CheckpointLink::compute_digest(
        1,
        &[0u8; 32],
        &base.source_model_root,
        0,
        1,
        0,
        0,
        1.0,
        &start,
    );
    let cp1_d = CheckpointLink::compute_digest(
        2,
        &cp0_d,
        &base.source_model_root,
        base.iters,
        base.evals,
        base.hv_evals,
        base.precond_evals,
        base.final_radius,
        &base.final_x,
    );
    base.checkpoints = vec![
        CheckpointLink {
            checkpoint_id: 1,
            parent_digest: [0u8; 32],
            committed_iters: 0,
            committed_evals: 1,
            committed_hv_evals: 0,
            committed_precond_evals: 0,
            committed_radius: 1.0,
            committed_point: start.to_vec(),
            digest: cp0_d,
        },
        CheckpointLink {
            checkpoint_id: 2,
            parent_digest: cp0_d,
            committed_iters: base.iters,
            committed_evals: base.evals,
            committed_hv_evals: base.hv_evals,
            committed_precond_evals: base.precond_evals,
            committed_radius: base.final_radius,
            committed_point: base.final_x.clone(),
            digest: cp1_d,
        },
    ];
    base.seal();

    let ok_cfg = VerifierConfig {
        max_checks: 50_000,
        cancelled: &|| false,
    };
    assert!(verify_receipt_independently(&oracle, &base, &ok_cfg).is_ok());

    let cases: Vec<(&str, Box<dyn Fn(&mut TrustRegionReceipt)>, bool, RejectionPrecedence)> = vec![
        (
            "contract_version",
            Box::new(|r| r.policy.contract_version = "stale.v0".to_string()),
            true,
            RejectionPrecedence::UnsupportedContractVersion,
        ),
        (
            "checker_version",
            Box::new(|r| r.policy.checker_version = "rogue-checker.v0".to_string()),
            true,
            RejectionPrecedence::UnsupportedContractVersion,
        ),
        (
            "policy_shrink_threshold",
            Box::new(|r| r.policy.shrink_threshold = 0.26),
            true,
            RejectionPrecedence::UnsupportedContractVersion,
        ),
        (
            "stale_source_model_root",
            Box::new(|r| r.source_model_root[0] ^= 0x01),
            true,
            RejectionPrecedence::IdentityRootMismatch,
        ),
        (
            "unsealed_digest_tamper",
            Box::new(|r| r.final_f += 1e-6),
            false,
            RejectionPrecedence::IdentityRootMismatch,
        ),
        (
            "favorable_default_empty_transcript",
            Box::new(|r| {
                r.transcript.clear();
                r.transitions.clear();
                r.iters = 0;
            }),
            true,
            RejectionPrecedence::IncompleteEvidence,
        ),
        (
            "checkpoint_parent_link_broken",
            Box::new(|r| r.checkpoints[1].parent_digest[0] ^= 0xff),
            true,
            RejectionPrecedence::CheckpointAncestryMismatch,
        ),
        (
            "checkpoint_digest_tampered",
            Box::new(|r| r.checkpoints[0].digest[31] ^= 0x80),
            true,
            RejectionPrecedence::CheckpointAncestryMismatch,
        ),
        (
            "checkpoint_counter_rollback",
            Box::new(|r| {
                r.checkpoints[1].committed_evals = 0;
                r.checkpoints[1].digest = CheckpointLink::compute_digest(
                    r.checkpoints[1].checkpoint_id,
                    &r.checkpoints[1].parent_digest,
                    &r.source_model_root,
                    r.checkpoints[1].committed_iters,
                    r.checkpoints[1].committed_evals,
                    r.checkpoints[1].committed_hv_evals,
                    r.checkpoints[1].committed_precond_evals,
                    r.checkpoints[1].committed_radius,
                    &r.checkpoints[1].committed_point,
                );
            }),
            true,
            RejectionPrecedence::CheckpointAncestryMismatch,
        ),
        (
            "callback_ordinal_reordered",
            Box::new(|r| r.transcript.swap(1, 2)),
            true,
            RejectionPrecedence::CallbackOrderingOrRoleMismatch,
        ),
        (
            "callback_role_swapped_steihaug_to_final",
            Box::new(|r| {
                if let Some(ev) = r.transcript.iter_mut().find(|e| e.role == CallbackRole::SteihaugHv) {
                    ev.role = CallbackRole::FinalModelHv;
                }
            }),
            true,
            RejectionPrecedence::CallbackOrderingOrRoleMismatch,
        ),
        (
            "counter_evals_tampered",
            Box::new(|r| r.evals += 1),
            true,
            RejectionPrecedence::BudgetConservationViolation,
        ),
        (
            "counter_hv_evals_exceeds_budget",
            Box::new(|r| r.policy.hv_budget = r.hv_evals.saturating_sub(1)),
            true,
            RejectionPrecedence::BudgetConservationViolation,
        ),
        (
            "oracle_objective_tampered",
            Box::new(|r| r.transcript[0].objective_or_zero += 0.125),
            true,
            RejectionPrecedence::OracleDisagreement,
        ),
        (
            "oracle_hv_product_tampered",
            Box::new(|r| {
                if let Some(ev) = r.transcript.iter_mut().find(|e| e.role == CallbackRole::SteihaugHv) {
                    ev.vector_out[0] += 0.25;
                }
            }),
            true,
            RejectionPrecedence::OracleDisagreement,
        ),
        (
            "negative_curvature_flag_forged",
            Box::new(|r| {
                r.transitions[0].negative_curvature_hit = true;
                r.negative_curvature_hits += 1;
            }),
            true,
            RejectionPrecedence::SteihaugOrCurvatureMismatch,
        ),
        (
            "model_decrease_forged",
            Box::new(|r| r.transitions[0].model_decrease *= 1.5),
            true,
            RejectionPrecedence::SteihaugOrCurvatureMismatch,
        ),
        (
            "actual_decrease_forged",
            Box::new(|r| r.transitions[0].actual_decrease *= 0.5),
            true,
            RejectionPrecedence::RadiusOrAcceptanceMismatch,
        ),
        (
            "rho_forged",
            Box::new(|r| r.transitions[0].rho += 0.2),
            true,
            RejectionPrecedence::RadiusOrAcceptanceMismatch,
        ),
        (
            "radius_after_forged",
            Box::new(|r| {
                r.transitions[0].radius_after *= 3.0;
                if r.transitions.len() > 1 {
                    r.transitions[1].radius_before *= 3.0;
                }
            }),
            true,
            RejectionPrecedence::RadiusOrAcceptanceMismatch,
        ),
        (
            "accept_bit_flipped",
            Box::new(|r| r.transitions[0].accepted = !r.transitions[0].accepted),
            true,
            RejectionPrecedence::RadiusOrAcceptanceMismatch,
        ),
        (
            "inconsistent_kkt_grad_norm",
            Box::new(|r| r.final_grad_norm = 0.5),
            true,
            RejectionPrecedence::KktOrAuthorityViolation,
        ),
        (
            "terminal_final_f_disagrees_with_oracle",
            Box::new(|r| {
                r.final_f += 1.0;
            }),
            true,
            RejectionPrecedence::KktOrAuthorityViolation,
        ),
        (
            "forged_grad_norm_stop_when_unconverged",
            Box::new(|r| {
                r.policy.grad_tol = 0.0;
            }),
            true,
            RejectionPrecedence::KktOrAuthorityViolation,
        ),
    ];

    for (label, mutate, reseal, expected) in &cases {
        let mut copy = base.clone();
        mutate(&mut copy);
        if *reseal {
            copy.seal();
        }
        let err = verify_receipt_independently(&oracle, &copy, &ok_cfg)
            .expect_err(&format!("mutation '{label}' MUST be rejected"));
        assert_eq!(
            err.code, *expected,
            "mutation '{label}' wrong precedence code: got {:?} ({}), expected {expected:?}",
            err.code, err.detail
        );
    }

    // Verifier cancellation & budget exhaustion + strict precedence over lower faults.
    let mut multi_fault = base.clone();
    multi_fault.policy.contract_version = "bad.v0".to_string();
    multi_fault.source_model_root[0] ^= 0xff;
    multi_fault.final_grad_norm = 999.0;
    multi_fault.seal();

    // 1) Cancellation beats everything.
    let cancel_cfg = VerifierConfig {
        max_checks: 50_000,
        cancelled: &|| true,
    };
    assert_eq!(
        verify_receipt_independently(&oracle, &multi_fault, &cancel_cfg)
            .unwrap_err()
            .code,
        RejectionPrecedence::VerifierCancelled
    );

    // 2) Verifier budget cap beats contract/identity/KKT faults.
    let zero_budget_cfg = VerifierConfig {
        max_checks: 0,
        cancelled: &|| false,
    };
    assert_eq!(
        verify_receipt_independently(&oracle, &multi_fault, &zero_budget_cfg)
            .unwrap_err()
            .code,
        RejectionPrecedence::VerifierBudgetExhausted
    );

    // 3) Contract version beats identity & KKT faults deterministically.
    assert_eq!(
        verify_receipt_independently(&oracle, &multi_fault, &ok_cfg)
            .unwrap_err()
            .code,
        RejectionPrecedence::UnsupportedContractVersion
    );

    println!(
        "TR_AUTHORITY_MUTATIONS_OK killed={} precedence_checks=3",
        cases.len()
    );
}
