//! P6 differentiable rendering as an optimization sensor (`frankensim-iqh9`).
//!
//! Composes L5 edge-aware differentiable rendering ([`fs_render::diff`]) with
//! L4 typed problem registration ([`fs_opt::Problem`]) and L4 first-order
//! optimization ([`fs_ascent::LbfgsState`], [`fs_ascent::StopRule`]) at L6.
//!
//! No bespoke optimization loop is used: the 4-DOF SDF shape parameters
//! `[cx, cy, cz, r]` are registered in a sealed [`fs_opt::Problem`], routed
//! through [`fs_opt::Problem::route`] for [`fs_opt::OptimizerFamily::Lbfgs`],
//! packed via [`fs_ascent::Packing`], and driven by [`fs_ascent::LbfgsState::try_run`]
//! under explicit evaluation budgets, cooperative [`fs_exec::Cx`] cancellation,
//! and periodic independent central-FD gradient gating.

#![forbid(unsafe_code)]

use core::fmt;
use core::num::NonZeroU64;
use fs_ascent::{LbfgsError, LbfgsState, Packing, StopReason, StopRule};
use fs_blake3::{ContentHash, hash_domain};
use fs_exec::Cx;
use fs_opt::{
    EvalLimit, Manifold, OptError, OptimizerFamily, Problem, ProblemBuilder, ProblemSemanticId,
    Sense,
};
use fs_qty::{Dims, Length};
use fs_render::charts::{MAX_SPHERE_TRACE_STEP_BUDGET, TraceTermination};
use fs_render::diff::{NPARAMS, RenderCfg, RenderError, loss_and_grad, render, render_grad};
use std::fmt::Write as _;

/// Schema version for [`InverseRenderIterationRow`] JSONL records.
pub const INVERSE_RENDER_LOG_SCHEMA: &str = "frankensim.inverse-render-sensor.v1";

/// Explicit scope / no-claim boundary attached to every [`InverseRenderReport`].
pub const INVERSE_RENDER_NO_CLAIM: &str =
    "FixtureScaleDeterministicQuadratureOnly:NoMonteCarloOrGlobalOptimalityClaim";

/// Fixed backdrop primitive parameters for the 2-sphere smooth-min SDF scene,
/// leaving sphere 1's 4 DOF `[cx, cy, cz, r]` as the active design vector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InverseRenderSceneSpec {
    /// Fixed second sphere center `[x, y, z]`.
    pub fixed_center: [f64; 3],
    /// Fixed second sphere radius (`> 0`).
    pub fixed_radius: f64,
    /// Smooth-min blend width `k` (`> 0`).
    pub blend_k: f64,
}

impl InverseRenderSceneSpec {
    /// Expand a 4-DOF design vector `[cx, cy, cz, r]` into the full
    /// `BlendScene` parameter array expected by `fs_render::diff`.
    #[must_use]
    pub const fn to_blend_params(&self, x: &[f64; 4]) -> [f64; NPARAMS] {
        [
            x[0],
            x[1],
            x[2],
            x[3],
            self.fixed_center[0],
            self.fixed_center[1],
            self.fixed_center[2],
            self.fixed_radius,
            self.blend_k,
        ]
    }
}

/// Configuration and hard resource/accuracy budgets for an inverse-rendering
/// optimization run.
#[derive(Debug, Clone, Copy)]
pub struct InverseRenderConfig {
    /// Differentiable renderer quadrature and sphere-trace budget.
    pub render_cfg: RenderCfg,
    /// Maximum outer L-BFGS iterations (`>= 1`).
    pub max_iters: usize,
    /// Hard cumulative function+gradient evaluation ceiling (`>= 1`),
    /// threaded into both `fs_opt::EvalLimit` and `fs_ascent::StopRule::Budget`.
    pub max_evals: usize,
    /// L-BFGS history memory length (`>= 1`).
    pub lbfgs_memory: usize,
    /// Infinity-norm gradient stopping threshold (`> 0`).
    pub grad_tol: f64,
    /// Objective stopping threshold (`>= 0`).
    pub loss_tol: f64,
    /// Run central-FD gradcheck at iteration 0 and every `fd_gate_stride`-th
    /// iteration (`>= 1`).
    pub fd_gate_stride: usize,
    /// Central finite-difference step `h` (`> 0`).
    pub fd_step: f64,
    /// Scale-aware relative error tolerance for the FD gradcheck gate (`> 0`).
    pub fd_rel_tol: f64,
    /// Minimum admissible sphere radius during Wolfe trials (`> 0`); smaller
    /// trial radii return `+inf` (the documented `LbfgsState::try_run`
    /// rejected-domain convention).
    pub min_radius: f64,
    /// Maximum admissible sphere radius during Wolfe trials (`> min_radius`).
    pub max_radius: f64,
}

impl Default for InverseRenderConfig {
    fn default() -> Self {
        Self {
            render_cfg: RenderCfg {
                max_trace_steps: MAX_SPHERE_TRACE_STEP_BUDGET,
                ..RenderCfg::default()
            },
            max_iters: 120,
            max_evals: 400,
            lbfgs_memory: 12,
            grad_tol: 1e-9,
            loss_tol: 1e-13,
            fd_gate_stride: 10,
            fd_step: 2.5e-5,
            fd_rel_tol: 5e-4,
            min_radius: 0.03,
            max_radius: 0.45,
        }
    }
}

/// Typed fail-closed error surface for the P6 inverse-rendering sensor.
#[derive(Debug, Clone, PartialEq)]
pub enum InverseRenderError {
    /// Invalid scene, configuration, target image, or starting point.
    InvalidInput(String),
    /// `fs-opt` problem construction, admission, or optimizer routing refused.
    ProblemRouting(String),
    /// Differentiable renderer refused or encountered a singular boundary.
    Render(RenderError),
    /// `fs-ascent` L-BFGS engine reported a non-finite or dimension error.
    Optimizer(String),
    /// Independent central-FD gradcheck failed at an active gate iteration.
    GradCheckFailed {
        /// Iteration where the FD gate failed.
        iter: usize,
        /// Worst scale-aware relative error across the 4 DOF.
        max_rel_err: f64,
        /// Parameter index achieving `max_rel_err`.
        worst_index: usize,
        /// Declared FD tolerance.
        tol: f64,
    },
    /// Cooperative cancellation was requested via `fs_exec::Cx`.
    Cancelled,
}

impl fmt::Display for InverseRenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "inverse-render invalid input: {msg}"),
            Self::ProblemRouting(msg) => write!(f, "inverse-render fs-opt routing error: {msg}"),
            Self::Render(err) => write!(f, "inverse-render fs-render error: {err:?}"),
            Self::Optimizer(msg) => write!(f, "inverse-render fs-ascent error: {msg}"),
            Self::GradCheckFailed {
                iter,
                max_rel_err,
                worst_index,
                tol,
            } => write!(
                f,
                "inverse-render FD gate failed at iter {iter}: max_rel_err={max_rel_err:.3e} > tol={tol:.3e} (param {worst_index})"
            ),
            Self::Cancelled => f.write_str("inverse-render optimization cancelled"),
        }
    }
}

impl std::error::Error for InverseRenderError {}

/// Independent central-FD gradient check report over the 4-DOF image L2 loss.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageGradCheck {
    /// Edge-aware (or control) analytic gradient over `[cx, cy, cz, r]`.
    pub grad: [f64; 4],
    /// Independent central-FD gradient via primal `fs_render::diff::render`.
    pub fd: [f64; 4],
    /// Maximum scale-aware relative error `|g - fd| / max(|g|, |fd|, 1e-4)`.
    pub max_rel_err: f64,
    /// Coordinate index `0..4` achieving `max_rel_err`.
    pub worst_index: usize,
    /// Declared relative tolerance.
    pub tol: f64,
    /// True iff all components are finite and `max_rel_err <= tol`.
    pub pass: bool,
}

/// One structured per-iteration telemetry record for JSONL logging and replay.
#[derive(Debug, Clone, PartialEq)]
pub struct InverseRenderIterationRow {
    /// Optimization iteration index (`0` = initial iterate).
    pub iter: usize,
    /// Cumulative objective+gradient evaluations spent.
    pub evals: usize,
    /// Image L2 loss at this accepted iterate.
    pub loss: f64,
    /// Accepted 4-DOF shape parameters `[cx, cy, cz, r]`.
    pub params: [f64; 4],
    /// Infinity-norm of the 4-DOF edge-aware image gradient.
    pub grad_norm: f64,
    /// Optional FD gradcheck residual when gated on this iteration.
    pub gradcheck_rel_err: Option<f64>,
    /// Optional FD gradcheck verdict when gated on this iteration.
    pub gradcheck_pass: Option<bool>,
}

impl InverseRenderIterationRow {
    /// Format this iteration row as a single deterministic JSONL line.
    #[must_use]
    pub fn to_jsonl(&self, fixture_id: &str) -> String {
        let mut out = String::with_capacity(220);
        let gc_err = match self.gradcheck_rel_err {
            Some(v) if v.is_finite() => format!("{v:.6e}"),
            _ => "null".to_string(),
        };
        let gc_pass = match self.gradcheck_pass {
            Some(v) => v.to_string(),
            None => "null".to_string(),
        };
        let escaped_fixture = escape_json_str(fixture_id);
        let _ = write!(
            out,
            "{{\"schema\":\"{INVERSE_RENDER_LOG_SCHEMA}\",\"fixture\":\"{escaped_fixture}\",\"iter\":{},\"evals\":{},\"loss\":{:.12e},\"params\":[{:.10e},{:.10e},{:.10e},{:.10e}],\"grad_norm\":{:.6e},\"gradcheck_rel_err\":{gc_err},\"gradcheck_pass\":{gc_pass}}}",
            self.iter,
            self.evals,
            self.loss,
            self.params[0],
            self.params[1],
            self.params[2],
            self.params[3],
            self.grad_norm,
        );
        out
    }
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Complete receipt returned by [`run_inverse_render_optimization`].
#[derive(Debug, Clone, PartialEq)]
pub struct InverseRenderReport {
    /// Admitted `fs_opt` semantic identity of the registered objective problem.
    pub problem_semantic_id: ProblemSemanticId,
    /// Terminal stop reason reported by `fs_ascent::LbfgsState`.
    pub stop_reason: StopReason,
    /// Recovered 4-DOF shape parameters `[cx, cy, cz, r]`.
    pub final_params: [f64; 4],
    /// Final image L2 loss.
    pub final_loss: f64,
    /// Final gradient infinity norm.
    pub final_grad_norm: f64,
    /// Total L-BFGS iterations executed.
    pub iters: usize,
    /// Total objective+gradient evaluations spent.
    pub evals: usize,
    /// Number of periodic FD gradcheck gates executed and passed.
    pub fd_checks_passed: usize,
    /// Worst FD gradcheck relative error observed across all gated iterations.
    pub worst_fd_rel_err: f64,
    /// Per-iteration structured rows.
    pub rows: Vec<InverseRenderIterationRow>,
    /// Explicit no-claim scope boundary.
    pub no_claim: &'static str,
    /// Domain-separated BLAKE3 digest over the semantic ID, terminal state, and trajectory.
    pub trajectory_digest: ContentHash,
}

/// Build, admit, and route the 4-DOF inverse-rendering objective in `fs-opt`.
///
/// Setting `adjoint_available = false` serves as the negative routing control:
/// `Problem::route(OptimizerFamily::Lbfgs)` refuses with [`OptError::NoAdjoint`].
pub fn build_inverse_render_problem(
    study_name: &str,
    max_evals: usize,
    adjoint_available: bool,
) -> Result<(Problem, ProblemSemanticId, Packing), InverseRenderError> {
    let nz_evals = NonZeroU64::new(max_evals as u64).ok_or_else(|| {
        InverseRenderError::InvalidInput("max_evals must be strictly positive".into())
    })?;
    let mut builder = ProblemBuilder::new();
    let shape_var = builder
        .var("sphere1_shape", Manifold::Rn { dim: 4 }, Length::DIMS)
        .map_err(|e| InverseRenderError::ProblemRouting(e.to_string()))?;
    let loss_node = builder
        .pde_residual(study_name, shape_var, adjoint_available, Dims::NONE)
        .map_err(|e| InverseRenderError::ProblemRouting(e.to_string()))?;
    builder
        .objective(loss_node, Sense::Minimize, 1.0)
        .map_err(|e| InverseRenderError::ProblemRouting(e.to_string()))?;
    builder.set_eval_limit(EvalLimit::Limited(nz_evals));
    let problem = builder.finish();
    let admission = problem
        .admit()
        .map_err(|report| InverseRenderError::ProblemRouting(format!("{report:?}")))?;
    problem
        .route(OptimizerFamily::Lbfgs)
        .map_err(|e| InverseRenderError::ProblemRouting(format_opt_error(&e)))?;
    let packing = Packing::new(&problem);
    if packing.dim != 4 || packing.param_dim != 4 {
        return Err(InverseRenderError::ProblemRouting(format!(
            "unexpected packing dimensions: dim={} param_dim={}",
            packing.dim, packing.param_dim
        )));
    }
    Ok((problem, admission.semantic_id(), packing))
}

fn format_opt_error(err: &OptError) -> String {
    format!("{err}")
}

fn image_l2_loss(img: &[f64], target: &[f64]) -> f64 {
    let inv = 1.0 / (img.len() as f64);
    img.iter()
        .zip(target)
        .map(|(a, b)| {
            let d = a - b;
            d * d
        })
        .sum::<f64>()
        * inv
}

/// Evaluate the 4-DOF image gradient (edge-aware when `edge_terms == true`,
/// or the naive-autodiff negative control when `edge_terms == false`) against
/// independent central finite differences of primal `fs_render::diff::render`.
pub fn fd_gradcheck_image_loss(
    scene: InverseRenderSceneSpec,
    x: &[f64; 4],
    target: &[f64],
    cfg: RenderCfg,
    fd_step: f64,
    tol: f64,
    edge_terms: bool,
    cx: &Cx<'_>,
) -> Result<ImageGradCheck, InverseRenderError> {
    if !fd_step.is_finite() || fd_step <= 0.0 || !tol.is_finite() || tol < 0.0 {
        return Err(InverseRenderError::InvalidInput(
            "fd_step must be > 0 and tol must be >= 0".into(),
        ));
    }
    let expected_pixels = cfg
        .res
        .checked_mul(cfg.res)
        .ok_or_else(|| InverseRenderError::InvalidInput("render resolution overflow".into()))?;
    if expected_pixels == 0 || target.len() != expected_pixels {
        return Err(InverseRenderError::InvalidInput(format!(
            "target image length {} does not match {}x{}",
            target.len(),
            cfg.res,
            cfg.res
        )));
    }
    if target.iter().any(|p| !p.is_finite()) {
        return Err(InverseRenderError::InvalidInput(
            "target image contains non-finite pixels".into(),
        ));
    }
    cx.checkpoint().map_err(|_| InverseRenderError::Cancelled)?;
    let full_params = scene.to_blend_params(x);
    let dual_img = render_grad(&full_params, cx, cfg, edge_terms).map_err(map_render_error)?;
    let inv = 1.0 / (dual_img.len() as f64);
    let mut grad = [0.0f64; 4];
    for (pix, &tgt) in dual_img.iter().zip(target) {
        let diff = pix.re - tgt;
        let coeff = 2.0 * diff * inv;
        for (k, g_slot) in grad.iter_mut().enumerate() {
            *g_slot += coeff * pix.eps[k];
        }
    }

    let mut fd = [0.0f64; 4];
    let mut max_rel_err = 0.0f64;
    let mut worst_index = 0usize;
    let mut all_finite = true;
    for k in 0..4 {
        cx.checkpoint().map_err(|_| InverseRenderError::Cancelled)?;
        let mut xp = *x;
        let mut xm = *x;
        xp[k] += fd_step;
        xm[k] -= fd_step;
        let lp = image_l2_loss(
            &render(&scene.to_blend_params(&xp), cx, cfg).map_err(map_render_error)?,
            target,
        );
        let lm = image_l2_loss(
            &render(&scene.to_blend_params(&xm), cx, cfg).map_err(map_render_error)?,
            target,
        );
        let approx = (lp - lm) / (2.0 * fd_step);
        fd[k] = approx;
        if !grad[k].is_finite() || !approx.is_finite() {
            all_finite = false;
            max_rel_err = f64::INFINITY;
            worst_index = k;
            continue;
        }
        let scale = grad[k].abs().max(approx.abs()).max(1e-4);
        let rel = (grad[k] - approx).abs() / scale;
        if rel > max_rel_err {
            max_rel_err = rel;
            worst_index = k;
        }
    }

    Ok(ImageGradCheck {
        grad,
        fd,
        max_rel_err,
        worst_index,
        tol,
        pass: all_finite && max_rel_err <= tol,
    })
}

fn map_render_error(err: RenderError) -> InverseRenderError {
    match err {
        RenderError::Cancelled => InverseRenderError::Cancelled,
        other => InverseRenderError::Render(other),
    }
}

fn inf_norm4(v: &[f64]) -> f64 {
    v.iter().map(|x| x.abs()).fold(0.0f64, f64::max)
}

fn in_admissible_box(x: &[f64; 4], cfg: &InverseRenderConfig) -> bool {
    x.iter().all(|v| v.is_finite())
        && x[0] > 0.05
        && x[0] < 0.95
        && x[1] > 0.05
        && x[1] < 0.95
        && x[2] > -0.6
        && x[2] < 0.6
        && x[3] >= cfg.min_radius
        && x[3] <= cfg.max_radius
}

fn validate_inputs(
    scene: &InverseRenderSceneSpec,
    initial_4dof: &[f64; 4],
    target: &[f64],
    cfg: &InverseRenderConfig,
) -> Result<(), InverseRenderError> {
    if !scene.fixed_center.iter().all(|v| v.is_finite())
        || !scene.fixed_radius.is_finite()
        || scene.fixed_radius <= 0.0
        || !scene.blend_k.is_finite()
        || scene.blend_k <= 0.0
    {
        return Err(InverseRenderError::InvalidInput(
            "fixed backdrop sphere parameters must be finite with positive radius and blend_k"
                .into(),
        ));
    }
    if cfg.max_iters == 0
        || cfg.max_evals == 0
        || cfg.lbfgs_memory == 0
        || cfg.fd_gate_stride == 0
        || !cfg.grad_tol.is_finite()
        || cfg.grad_tol <= 0.0
        || !cfg.loss_tol.is_finite()
        || cfg.loss_tol < 0.0
        || !cfg.fd_step.is_finite()
        || cfg.fd_step <= 0.0
        || !cfg.fd_rel_tol.is_finite()
        || cfg.fd_rel_tol <= 0.0
        || !cfg.min_radius.is_finite()
        || cfg.min_radius <= 0.0
        || !cfg.max_radius.is_finite()
        || cfg.max_radius <= cfg.min_radius
    {
        return Err(InverseRenderError::InvalidInput(
            "invalid inverse-render configuration budgets or tolerances".into(),
        ));
    }
    if !in_admissible_box(initial_4dof, cfg) {
        return Err(InverseRenderError::InvalidInput(
            "initial 4-DOF shape parameters outside admissible domain".into(),
        ));
    }
    let expected_pixels = cfg
        .render_cfg
        .res
        .checked_mul(cfg.render_cfg.res)
        .ok_or_else(|| InverseRenderError::InvalidInput("render resolution overflow".into()))?;
    if expected_pixels == 0 || target.len() != expected_pixels {
        return Err(InverseRenderError::InvalidInput(format!(
            "target image length {} does not match {}x{}",
            target.len(),
            cfg.render_cfg.res,
            cfg.render_cfg.res
        )));
    }
    if target.iter().any(|p| !p.is_finite()) {
        return Err(InverseRenderError::InvalidInput(
            "target image contains non-finite pixels".into(),
        ));
    }
    Ok(())
}

fn digest_trajectory(
    semantic_id: ProblemSemanticId,
    stop_reason: &StopReason,
    final_params: &[f64; 4],
    final_loss: f64,
    iters: usize,
    evals: usize,
    rows: &[InverseRenderIterationRow],
) -> ContentHash {
    let mut buf = Vec::<u8>::with_capacity(128 + rows.len() * 64);
    buf.extend_from_slice(semantic_id.as_hash().as_bytes());
    let reason_tag: u8 = match stop_reason {
        StopReason::GradNorm => 1,
        StopReason::ObjectiveBelow => 2,
        StopReason::Budget => 3,
        StopReason::Stall => 4,
        StopReason::IterationCap => 5,
        StopReason::Composite => 6,
    };
    buf.push(reason_tag);
    for &p in final_params {
        buf.extend_from_slice(&p.to_bits().to_le_bytes());
    }
    buf.extend_from_slice(&final_loss.to_bits().to_le_bytes());
    buf.extend_from_slice(&(iters as u64).to_le_bytes());
    buf.extend_from_slice(&(evals as u64).to_le_bytes());
    buf.extend_from_slice(&(rows.len() as u64).to_le_bytes());
    for row in rows {
        buf.extend_from_slice(&(row.iter as u64).to_le_bytes());
        buf.extend_from_slice(&(row.evals as u64).to_le_bytes());
        buf.extend_from_slice(&row.loss.to_bits().to_le_bytes());
        for &p in &row.params {
            buf.extend_from_slice(&p.to_bits().to_le_bytes());
        }
        buf.extend_from_slice(&row.grad_norm.to_bits().to_le_bytes());
    }
    hash_domain("org.frankensim.fs-diffreal-e2e.inverse-render.v1", &buf)
}

/// Drive 4-DOF SDF inverse rendering through a registered `fs-opt::Problem`
/// and `fs-ascent::LbfgsState`, gating the edge-aware image gradient against
/// independent central finite differences every `cfg.fd_gate_stride` iterations.
pub fn run_inverse_render_optimization(
    study_name: &str,
    scene: InverseRenderSceneSpec,
    initial_4dof: [f64; 4],
    target: &[f64],
    cfg: InverseRenderConfig,
    cx: &Cx<'_>,
) -> Result<InverseRenderReport, InverseRenderError> {
    validate_inputs(&scene, &initial_4dof, target, &cfg)?;
    cx.checkpoint().map_err(|_| InverseRenderError::Cancelled)?;

    let (_problem, semantic_id, _packing) =
        build_inverse_render_problem(study_name, cfg.max_evals, true)?;

    let stop_rule = StopRule::Any(vec![
        StopRule::GradNorm(cfg.grad_tol),
        StopRule::ObjectiveBelow(cfg.loss_tol),
        StopRule::Budget(cfg.max_evals),
    ]);

    let mut eval_fg = |x: &[f64]| -> Result<(f64, Vec<f64>), InverseRenderError> {
        cx.checkpoint().map_err(|_| InverseRenderError::Cancelled)?;
        if x.len() != 4 {
            return Err(InverseRenderError::InvalidInput(
                "expected 4-DOF decision vector".into(),
            ));
        }
        let arr = [x[0], x[1], x[2], x[3]];
        if !in_admissible_box(&arr, &cfg) {
            // Documented LbfgsState::try_run rejected-domain convention:
            // +inf objective with finite gradient causes strong-Wolfe backtrack.
            return Ok((f64::INFINITY, vec![0.0; 4]));
        }
        let full = scene.to_blend_params(&arr);
        match loss_and_grad(&full, target, cx, cfg.render_cfg) {
            Ok((loss, g9)) => Ok((loss, vec![g9[0], g9[1], g9[2], g9[3]])),
            Err(RenderError::Cancelled) => Err(InverseRenderError::Cancelled),
            Err(
                RenderError::SingularBoundary
                | RenderError::SingularHit
                | RenderError::BackendFailure(
                    TraceTermination::ResidualLimit | TraceTermination::StepLimit,
                ),
            ) => {
                // Reject grazing-tangent trial points cleanly in Wolfe search
                // (LbfgsState::try_new still refuses +inf at the initial point).
                Ok((f64::INFINITY, vec![0.0; 4]))
            }
            Err(other) => Err(InverseRenderError::Render(other)),
        }
    };

    let mut state = LbfgsState::try_new(&initial_4dof, cfg.lbfgs_memory, &mut eval_fg)
        .map_err(map_lbfgs_error)?;

    let mut rows = Vec::with_capacity(cfg.max_iters + 1);
    let mut fd_checks_passed = 0usize;
    let mut worst_fd_rel_err = 0.0f64;

    // Iteration 0 FD gate.
    let x0 = [state.x[0], state.x[1], state.x[2], state.x[3]];
    let gc0 = fd_gradcheck_image_loss(
        scene,
        &x0,
        target,
        cfg.render_cfg,
        cfg.fd_step,
        cfg.fd_rel_tol,
        true,
        cx,
    )?;
    if !gc0.pass {
        return Err(InverseRenderError::GradCheckFailed {
            iter: 0,
            max_rel_err: gc0.max_rel_err,
            worst_index: gc0.worst_index,
            tol: gc0.tol,
        });
    }
    fd_checks_passed += 1;
    worst_fd_rel_err = worst_fd_rel_err.max(gc0.max_rel_err);
    rows.push(InverseRenderIterationRow {
        iter: 0,
        evals: state.evals,
        loss: state.f,
        params: x0,
        grad_norm: inf_norm4(&state.g),
        gradcheck_rel_err: Some(gc0.max_rel_err),
        gradcheck_pass: Some(gc0.pass),
    });

    let mut terminal_reason = StopReason::IterationCap;
    while state.iters < cfg.max_iters {
        cx.checkpoint().map_err(|_| InverseRenderError::Cancelled)?;
        let prev_iters = state.iters;
        let report = state
            .try_run(&mut eval_fg, &stop_rule, 1, cfg.max_evals)
            .map_err(map_lbfgs_error)?;

        if state.iters > prev_iters {
            let xk = [state.x[0], state.x[1], state.x[2], state.x[3]];
            let (gc_err, gc_pass) = if state.iters % cfg.fd_gate_stride == 0 {
                let gc = fd_gradcheck_image_loss(
                    scene,
                    &xk,
                    target,
                    cfg.render_cfg,
                    cfg.fd_step,
                    cfg.fd_rel_tol,
                    true,
                    cx,
                )?;
                if !gc.pass {
                    return Err(InverseRenderError::GradCheckFailed {
                        iter: state.iters,
                        max_rel_err: gc.max_rel_err,
                        worst_index: gc.worst_index,
                        tol: gc.tol,
                    });
                }
                fd_checks_passed += 1;
                worst_fd_rel_err = worst_fd_rel_err.max(gc.max_rel_err);
                (Some(gc.max_rel_err), Some(gc.pass))
            } else {
                (None, None)
            };
            rows.push(InverseRenderIterationRow {
                iter: state.iters,
                evals: state.evals,
                loss: state.f,
                params: xk,
                grad_norm: inf_norm4(&state.g),
                gradcheck_rel_err: gc_err,
                gradcheck_pass: gc_pass,
            });
        }

        if report.reason != StopReason::IterationCap {
            terminal_reason = report.reason;
            break;
        }
    }

    let final_params = [state.x[0], state.x[1], state.x[2], state.x[3]];
    let final_grad_norm = inf_norm4(&state.g);
    let trajectory_digest = digest_trajectory(
        semantic_id,
        &terminal_reason,
        &final_params,
        state.f,
        state.iters,
        state.evals,
        &rows,
    );

    Ok(InverseRenderReport {
        problem_semantic_id: semantic_id,
        stop_reason: terminal_reason,
        final_params,
        final_loss: state.f,
        final_grad_norm,
        iters: state.iters,
        evals: state.evals,
        fd_checks_passed,
        worst_fd_rel_err,
        rows,
        no_claim: INVERSE_RENDER_NO_CLAIM,
        trajectory_digest,
    })
}

fn map_lbfgs_error(err: LbfgsError<InverseRenderError>) -> InverseRenderError {
    match err {
        LbfgsError::Evaluation(inner) => inner,
        other => InverseRenderError::Optimizer(other.to_string()),
    }
}
