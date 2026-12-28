//! The nonlinear steady state with ZIP loads (B-W1-ACNET-04A): fixed-point
//! current injection with Anderson acceleration on one stored factor
//! (slice 1), then Newton with an Armijo line search on the load's own law
//! (slice 2).
//!
//! The iteration matrix is the network's nodal matrix with each ZIP load
//! stamped as its admittance at its reference voltage, `y_ref =
//! conj(S0) / v_ref^2` (OpenDSS style). The load's law `I(V)` differs from
//! `y_ref V` by the injection `c = y_ref V - I(V)` into its `a` terminal
//! (and `-c` into `b`), so the equilibrium is the fixed point of
//!
//! ```text
//! G(x) = Y^-1 (rhs + b(x))
//! ```
//!
//! started from the linear solve `x_0 = Y^-1 rhs` (every load at its
//! reference admittance). A load that is all constant impedance has
//! `c = 0` exactly, so a network of them is solved by `x_0` itself.
//!
//! Acceptance needs both tolerances at the same iterate `x`: the update
//! (volts) and the power mismatch `max |V_g| |F_g(x)|` (volt-amperes) over
//! the unknown node groups, where `F(x) = Y x - rhs - b(x)` is the KCL
//! residual computed from the matrix, not inferred from the update. The
//! fixed point's update is `max |G(x) - x|`; Newton's is the full step
//! `max |dx|`. The reported state is that `x`.
//!
//! Newton runs when the fixed point meets its tolerances at no iterate
//! within its cap (from its last iterate), and when it settles at a point
//! that puts a load with a constant-current or constant-power share below
//! its `v_min_v` (from that point). The fixed point evaluates those shares
//! there by its floored extension; Newton evaluates the law itself, so a
//! settle on the extension is never reported and the law decides. Newton
//! solves `J dx = -F(x)` in real form (`2n` unknowns, since a
//! constant-current or constant-power current is real-linear in `V`, not
//! complex-analytic) and backtracks by halving until `||F||^2` decreases
//! by the Armijo fraction. Only a Newton failure is the refusal
//! [`AcNetError::NonConvergence`]: a numerical failure, never a physical
//! finding ("collapse" is never inferred from it).
//!
//! Meeting both tolerances is not enough where rounding hides the loads.
//! Each load is stamped as `y_ref`, so at a voltage far above its reference
//! `y_ref V` swamps the load's own current in `F(x)`, and `F` can round to
//! zero at a point that balances nothing (`unresolved_balance`). Such a
//! point is refused, never reported.
//!
//! The fixed point can end far from any solution (Anderson mixing can throw
//! a node that only constant-power loads hold), so when Newton fails from
//! its last iterate, or accepts a point below a load's minimum voltage,
//! Newton runs once more from the linear solve. The report says so; when
//! that run fails too, the first refusal stands.
//!
//! [`crate::trace_load_family`] (04B) traces the same law along a load
//! family by continuation; it shares this module's law, residual and
//! Jacobian.

use fs_exec::Cx;
use fs_la::factor::lu;
use fs_math::c64::C64;

use crate::anderson::Anderson;
use crate::solve::{FactoredNetwork, ModelLabels, PREDICATES, ZipSite, factor_nonlinear};
use crate::zip::ZipLaw;
use crate::{AcNetError, BackendKind, DENSE_N_MAX, ElementKind, NetworkReport, NetworkSpec};

/// Largest fixed-point iteration cap a request may set.
pub const MAX_FIXED_POINT_ITERATIONS: usize = 10_000;
/// Largest Newton iteration cap a request may set.
pub const MAX_NEWTON_ITERATIONS: usize = 100;
/// Largest Anderson depth a request may set (the plan's working range is
/// 3 to 5).
pub const MAX_ANDERSON_DEPTH: usize = 8;
/// Halvings of the Newton step before the line search stalls.
const MAX_HALVINGS: usize = 30;
/// The Armijo fraction: a step `t dx` is taken when `||F||^2` falls to at
/// most `(1 - 2 ARMIJO t)` of its value (the full decrease along the Newton
/// direction is `2 t ||F||^2`).
const ARMIJO: f64 = 1e-4;

/// The largest share of the loads' power that rounding in the current
/// balance may reach at an accepted point ([`unresolved_balance`]).
const UNRESOLVED_SHARE: f64 = 1e-2;

/// Result-domain model of the nonlinear steady state.
pub(crate) const MODEL: &str = "nonlinear-phasor-zip-v1";
/// The linear predicates, with the element predicate widened to ZIP loads,
/// plus the tolerance and minimum-voltage checks.
pub(crate) const NONLINEAR_PREDICATES: [&str; 7] = [
    PREDICATES[0],
    "elements.linear_or_zip_single_frequency",
    PREDICATES[2],
    PREDICATES[3],
    PREDICATES[4],
    "nonlinear.update_and_power_mismatch_within_tolerance",
    "zip.current_and_power_shares_at_or_above_v_min",
];
/// Labels of a point the fixed point accepted.
const FIXED_POINT_LABELS: ModelLabels = ModelLabels {
    model: MODEL,
    estimator: "fs-acnet/fixed-point-anderson-dense-lu-v1",
    predicates: &NONLINEAR_PREDICATES,
};
/// Labels of a point Newton accepted.
const NEWTON_LABELS: ModelLabels = ModelLabels {
    model: MODEL,
    estimator: "fs-acnet/newton-armijo-real-dense-lu-v1",
    predicates: &NONLINEAR_PREDICATES,
};

/// Controls of the nonlinear steady state. Every field is required; there
/// are no defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NonlinearControls {
    /// Largest accepted update over node groups, in volts (the fixed
    /// point's `max |G(x) - x|`, Newton's full step `max |dx|`); finite and
    /// positive.
    pub voltage_tol_v: f64,
    /// Largest accepted power mismatch `max |V| |KCL residual|` over node
    /// groups, in volt-amperes; finite and positive.
    pub power_tol_va: f64,
    /// Fixed-point map evaluations, `0..=MAX_FIXED_POINT_ITERATIONS`; 0
    /// skips the stage, so Newton starts from the linear solve.
    pub fixed_point_max_iterations: usize,
    /// Anderson depth, `0..=MAX_ANDERSON_DEPTH`; 0 is the plain fixed point.
    pub anderson_depth: usize,
    /// Newton iterations (Jacobian factorizations),
    /// `1..=MAX_NEWTON_ITERATIONS`.
    pub newton_max_iterations: usize,
}

/// The stage whose iterate met the tolerances, or that failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NonlinearStage {
    /// Fixed-point current injection (with Anderson acceleration when the
    /// depth is positive).
    FixedPoint,
    /// Newton with an Armijo line search on the load's law.
    Newton,
    /// Pseudo-arclength continuation of the load family from no load
    /// ([`crate::trace_load_family`], 04B): its corrector, Newton on the
    /// law with the load factor held at 1 for a reported steady state.
    Continuation,
}

/// Why Newton stopped without meeting the tolerances.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NonConvergenceCause {
    /// `newton_max_iterations` ran out.
    IterationCap,
    /// No step in `MAX_HALVINGS` halvings decreased `||F||^2` by the
    /// Armijo fraction (beyond a network's loadability, Newton stops here,
    /// near the least residual).
    LineSearchStall,
    /// The Jacobian factorization found no pivot, or its step was not
    /// finite.
    SingularJacobian,
    /// Continuation only: the corrector failed at every step down to the
    /// declared `min_step`, or the nose bracket could not be narrowed to
    /// the declared tolerance.
    StepBelowMinimum,
    /// Both tolerances were met at a point where rounding in the current
    /// balance could reach one percent of the loads' power, so the power
    /// mismatch there says nothing about them. The refusal's `mismatch` is
    /// that rounding, in volt-amperes.
    UnresolvedBalance,
}

/// The branch label of a nonlinear steady state (plan §6.3.1, R06).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchId {
    /// No continuation placed the solution on a traced branch (every
    /// [`solve_nonlinear`] result). A scored check counts it as not
    /// assessed.
    Undetermined,
    /// [`crate::trace_load_family`] reached the solution from no load with
    /// the load factor rising at every traced point: the upper-voltage
    /// branch of that family. It says nothing about dynamic stability.
    UpperVoltageContinuation,
}

/// The dynamic-stability label of a static result (plan §6.3.1, R06).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DynamicStability {
    /// Every static study: no state model has linearized the declared
    /// dynamics at this equilibrium.
    NotAssessed,
}

/// A nonlinear steady state whose residual tolerances are met at the
/// reported point (`equilibrium_found`). Its existence says nothing about
/// which branch it lies on or whether it is dynamically stable; those are
/// the separate labels.
#[derive(Debug, Clone, PartialEq)]
pub struct NonlinearReport {
    /// The network at the reported point. A ZIP load's currents and power
    /// are its law's at that point; the KCL and power-balance residuals are
    /// the network's there. The estimator names the stage.
    pub network: NetworkReport,
    /// The stage that met the tolerances.
    pub stage: NonlinearStage,
    /// Fixed-point map evaluations (each one solve with the stored factor),
    /// the accepting one included when the fixed point met the tolerances.
    pub fixed_point_iterations: usize,
    /// Newton iterations (each one Jacobian factorization), the accepting
    /// one included; 0 when the fixed point met the tolerances. After a
    /// restart they are the second run's.
    pub newton_iterations: usize,
    /// Newton did not end at a reportable point from the fixed point's last
    /// iterate, and reached this one from the linear solve.
    pub restarted_from_linear_solve: bool,
    /// The controls as given.
    pub controls: NonlinearControls,
    /// The stage's update at the reported point, in volts.
    pub achieved_voltage_update_v: f64,
    /// `max |V| |KCL residual|` at the reported point, in volt-amperes.
    pub achieved_power_mismatch_va: f64,
    /// [`BranchId::Undetermined`] from [`solve_nonlinear`];
    /// [`BranchId::UpperVoltageContinuation`] from a trace that reached it.
    pub branch_id: BranchId,
    /// [`DynamicStability::NotAssessed`] for every static study.
    pub dynamic_stability: DynamicStability,
}

pub(crate) fn check_controls(c: &NonlinearControls) -> Result<(), AcNetError> {
    let bad = |reason| Err(AcNetError::BadNonlinearControls { reason });
    if !(c.voltage_tol_v.is_finite() && c.voltage_tol_v > 0.0) {
        return bad("voltage_tol_v must be finite and positive");
    }
    if !(c.power_tol_va.is_finite() && c.power_tol_va > 0.0) {
        return bad("power_tol_va must be finite and positive");
    }
    if c.fixed_point_max_iterations > MAX_FIXED_POINT_ITERATIONS {
        return bad("fixed_point_max_iterations must be at most MAX_FIXED_POINT_ITERATIONS");
    }
    if c.anderson_depth > MAX_ANDERSON_DEPTH {
        return bad("anderson_depth must be at most MAX_ANDERSON_DEPTH");
    }
    if !(1..=MAX_NEWTON_ITERATIONS).contains(&c.newton_max_iterations) {
        return bad("newton_max_iterations must be in 1..=MAX_NEWTON_ITERATIONS");
    }
    Ok(())
}

/// One ZIP load or current-limited source: its id, place and law.
pub(crate) struct Load<'a> {
    pub(crate) id: &'a str,
    pub(crate) site: ZipSite,
    pub(crate) law: ZipLaw,
}

/// Every ZIP load and current-limited source of `spec`, in assembled
/// (sorted id) order.
pub(crate) fn loads<'a>(
    spec: &'a NetworkSpec,
    net: &FactoredNetwork,
) -> Result<Vec<Load<'a>>, AcNetError> {
    let mut out = Vec::new();
    for e in &spec.elements {
        let law = match &e.kind {
            ElementKind::ZipLoad {
                v_ref_v,
                s_ref_va,
                zip_p,
                zip_q,
                v_min_v,
                ..
            } => ZipLaw::new(&e.id, *v_ref_v, *s_ref_va, *zip_p, *zip_q, *v_min_v)?,
            ElementKind::CurrentLimitedSource {
                s_va, i_limit_a, ..
            } => ZipLaw::limited_source(&e.id, *s_va, *i_limit_a)?,
            _ => continue,
        };
        let site = net
            .assembled()
            .zip_site(&e.id)
            .ok_or(AcNetError::Unsupported {
                element: Some(e.id.clone()),
                what: "a ZIP load or current-limited source the assembly did not stamp",
            })?;
        out.push(Load {
            id: &e.id,
            site,
            law,
        });
    }
    out.sort_by_key(|l| l.site.element);
    Ok(out)
}

/// Each load's terminal voltage `V_a - V_b` at the group voltages `vg`.
pub(crate) fn load_voltage(load: &Load<'_>, vg: &[C64]) -> C64 {
    vg[load.site.groups[0]] - vg[load.site.groups[1]]
}

/// The unknowns of a load's terminals with their signs, `+1` at `a` and
/// `-1` at `b`; a known terminal is `None`.
pub(crate) fn ends(net: &FactoredNetwork, load: &Load<'_>) -> [(Option<usize>, f64); 2] {
    let asm = net.assembled();
    [
        (asm.unknown_of(load.site.groups[0]), 1.0),
        (asm.unknown_of(load.site.groups[1]), -1.0),
    ]
}

/// The injection `b(x)` over the unknown groups, with each load's current
/// from `current`; `Err(k)` when `current` is undefined for load `k`.
pub(crate) fn injection_by(
    net: &FactoredNetwork,
    loads: &[Load<'_>],
    x: &[C64],
    current: impl Fn(&ZipLaw, C64) -> Option<C64>,
) -> Result<Vec<C64>, usize> {
    let vg = net.group_voltages(x);
    let mut b = vec![C64::ZERO; x.len()];
    for (k, load) in loads.iter().enumerate() {
        let v = load_voltage(load, &vg);
        let c = load.law.y_ref() * v - current(&load.law, v).ok_or(k)?;
        for (u, sign) in ends(net, load) {
            if let Some(u) = u {
                b[u] = b[u] + c.scale(sign);
            }
        }
    }
    Ok(b)
}

/// The injection of the fixed point's floored law, defined everywhere.
fn floored_injection(net: &FactoredNetwork, loads: &[Load<'_>], x: &[C64]) -> Vec<C64> {
    injection_by(net, loads, x, |law, v| Some(law.current(v))).unwrap_or_default()
}

/// The KCL residual of the load's law itself at `x`; `Err(k)` when load
/// `k` is at 0 V with a constant-current or constant-power share, where
/// the law is undefined.
fn exact_residual(net: &FactoredNetwork, loads: &[Load<'_>], x: &[C64]) -> Result<Vec<C64>, usize> {
    let b = injection_by(net, loads, x, ZipLaw::exact_current)?;
    Ok(net.kcl_residual(x, &b))
}

/// The largest power mismatch and its unknown, first on ties.
/// Any `NaN` product propagates immediately instead of being dropped by `>`.
pub(crate) fn power_mismatch(x: &[C64], residual: &[C64]) -> (f64, Option<usize>) {
    let mut worst = (0.0, None);
    for (u, (v, r)) in x.iter().zip(residual).enumerate() {
        let m = v.abs() * r.abs();
        if m.is_nan() {
            return (f64::NAN, Some(u));
        }
        if worst.1.is_none() || m > worst.0 {
            worst = (m, Some(u));
        }
    }
    worst
}

/// The unknown where rounding in the current balance at `x` is largest as
/// power, with that power in volt-amperes, when it exceeds
/// [`UNRESOLVED_SHARE`] of the power the loads take there; `None` when the
/// balance resolves the loads, or when they take nothing.
///
/// A load's law divides by its squared voltage. Where that overflows, past
/// about 1e154 V, the law gives 0 A whatever the load draws, so such a point
/// is unresolved too.
///
/// Rounding is estimated as `f64::EPSILON` times the terms each row of the
/// residual adds, the stamped `y_ref` of each load and its terminals'
/// voltages included.
pub(crate) fn unresolved_balance(
    net: &FactoredNetwork,
    loads: &[Load<'_>],
    x: &[C64],
) -> Option<(usize, f64)> {
    let vg = net.group_voltages(x);
    let mut scale = net.kcl_scale(x);
    let mut power = 0.0;
    let mut lost = false;
    for load in loads {
        let v = load_voltage(load, &vg);
        lost |= !v.norm_sq().is_finite();
        power += v.abs() * load.law.current(v).abs();
        let terminals: f64 = load.site.groups.iter().map(|&g| vg[g].abs()).sum();
        for (u, _) in ends(net, load) {
            if let Some(u) = u {
                scale[u] += load.law.y_ref().abs() * terminals;
            }
        }
    }
    let (u, rounding_va) = scale
        .iter()
        .zip(x)
        .map(|(s, v)| f64::EPSILON * s * v.abs())
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    let hidden = power > 0.0 && rounding_va > UNRESOLVED_SHARE * power;
    (lost || hidden).then_some((u, rounding_va.min(f64::MAX)))
}

/// What the acceptance test says of an iterate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Settled {
    /// A tolerance is not met.
    NotYet,
    /// Both are met, but [`unresolved_balance`] holds there.
    Unresolved(usize, f64),
    Here,
}

/// The acceptance test of Newton and of the continuation's corrector.
pub(crate) fn settled(
    net: &FactoredNetwork,
    loads: &[Load<'_>],
    x: &[C64],
    update: f64,
    mismatch: f64,
    controls: &NonlinearControls,
) -> Settled {
    if !(update <= controls.voltage_tol_v && mismatch <= controls.power_tol_va) {
        return Settled::NotYet;
    }
    unresolved_balance(net, loads, x).map_or(Settled::Here, |(u, va)| Settled::Unresolved(u, va))
}

/// `||F||^2`, the line search's merit.
fn merit(residual: &[C64]) -> f64 {
    residual.iter().map(|r| r.norm_sq()).sum()
}

/// The largest magnitude in `v`, propagating `NaN`.
pub(crate) fn max_abs(v: &[C64]) -> f64 {
    let mut best = 0.0_f64;
    for z in v {
        let a = z.abs();
        if a.is_nan() {
            return f64::NAN;
        }
        if a > best {
            best = a;
        }
    }
    best
}

/// The nonlinear steady state of `spec` (ZIP loads allowed): fixed-point
/// current injection with Anderson acceleration, then Newton when that
/// stage does not end at a point of the load's law (module docs).
///
/// # Errors
/// - [`AcNetError::BadNonlinearControls`] for invalid controls;
/// - any [`AcNetError`] of the linear assembly and factorization, except
///   that a ZIP load is admitted ([`AcNetError::BadZipLoad`] for an invalid
///   one);
/// - [`AcNetError::NonConvergence`] when Newton meets the tolerances at no
///   iterate (its cap, a line-search stall or a singular Jacobian), or
///   meets them only where rounding hides the loads. Newton has then run
///   from the fixed point's last iterate and from the linear solve; the
///   refusal is the first run's;
/// - [`AcNetError::ConstantPowerBelowMinimumVoltage`] when the accepted
///   point puts a load with a constant-current or constant-power share
///   below its `v_min_v`, or when Newton would start with such a load at
///   0 V, where its law is undefined;
/// - [`AcNetError::CurrentLimitedSourceAngleUndefined`] in the same two
///   cases for a current-limited source (at 0 V, below `1e-9` of its
///   knee);
/// - [`AcNetError::Cancelled`], polled in every solve, every Newton
///   iteration and every line-search trial.
pub fn solve_nonlinear(
    spec: &NetworkSpec,
    controls: &NonlinearControls,
    cx: &Cx<'_>,
) -> Result<NonlinearReport, AcNetError> {
    check_controls(controls)?;
    let net = factor_nonlinear(spec, cx)?;
    let loads = loads(spec, &net)?;
    let mut x = net.assembled().rhs().to_vec();
    net.solve_in_place(&mut x, cx)?;
    let linear = x.clone();
    let (start, fixed_point_iterations) = match fixed_point(&net, &loads, x, controls, cx)? {
        FixedPointEnd::Met { x, met } => {
            if below_floor(&loads, &net, &x).is_none()
                && unresolved_balance(&net, &loads, &x).is_none()
            {
                return finish(&net, &loads, &x, controls, &met, cx);
            }
            (x, met.fixed_point_iterations)
        }
        FixedPointEnd::Capped { x } => (x, controls.fixed_point_max_iterations),
    };
    let first = newton(&net, &loads, start, fixed_point_iterations, controls, cx);
    let again = fixed_point_iterations > 0
        && matches!(
            first,
            Err(AcNetError::NonConvergence { .. }
                | AcNetError::ConstantPowerBelowMinimumVoltage { .. })
        );
    if !again {
        return first;
    }
    match newton(&net, &loads, linear, fixed_point_iterations, controls, cx) {
        Ok(mut report) => {
            report.restarted_from_linear_solve = true;
            Ok(report)
        }
        Err(AcNetError::Cancelled) => Err(AcNetError::Cancelled),
        Err(_) => first,
    }
}

/// An iterate that met both tolerances, and the counts that reached it.
struct Met {
    stage: NonlinearStage,
    fixed_point_iterations: usize,
    newton_iterations: usize,
    update: f64,
    mismatch: f64,
}

/// Where the fixed-point stage ended.
enum FixedPointEnd {
    /// Both tolerances met at `x`.
    Met { x: Vec<C64>, met: Met },
    /// The cap ran out (or was 0); `x` is the last iterate.
    Capped { x: Vec<C64> },
}

/// The fixed-point stage from the linear solve `x`.
fn fixed_point(
    net: &FactoredNetwork,
    loads: &[Load<'_>],
    mut x: Vec<C64>,
    controls: &NonlinearControls,
    cx: &Cx<'_>,
) -> Result<FixedPointEnd, AcNetError> {
    let mut anderson = Anderson::new(controls.anderson_depth);
    for k in 1..=controls.fixed_point_max_iterations {
        let b = floored_injection(net, loads, &x);
        let residual = net.kcl_residual(&x, &b);
        let mut g: Vec<C64> = net
            .assembled()
            .rhs()
            .iter()
            .zip(&b)
            .map(|(&r, &c)| r + c)
            .collect();
        net.solve_in_place(&mut g, cx)?;
        let f: Vec<C64> = g.iter().zip(&x).map(|(&a, &b)| a - b).collect();
        let update = max_abs(&f);
        let (mismatch, _) = power_mismatch(&x, &residual);
        if update <= controls.voltage_tol_v && mismatch <= controls.power_tol_va {
            let met = Met {
                stage: NonlinearStage::FixedPoint,
                fixed_point_iterations: k,
                newton_iterations: 0,
                update,
                mismatch,
            };
            return Ok(FixedPointEnd::Met { x, met });
        }
        x = anderson.next(&g, &f);
    }
    Ok(FixedPointEnd::Capped { x })
}

/// The refusal for the first load (in assembled order) that `x` puts below
/// its minimum with a floored share nonzero.
pub(crate) fn below_floor(
    loads: &[Load<'_>],
    net: &FactoredNetwork,
    x: &[C64],
) -> Option<AcNetError> {
    let vg = net.group_voltages(x);
    loads.iter().find_map(|load| {
        let v = load_voltage(load, &vg);
        load.law
            .below_minimum(v)
            .map(|voltage_v| below_minimum(load, voltage_v))
    })
}

pub(crate) fn below_minimum(load: &Load<'_>, voltage_v: f64) -> AcNetError {
    if load.law.limit_a().is_some() {
        return AcNetError::CurrentLimitedSourceAngleUndefined {
            element: load.id.to_string(),
            voltage_v,
        };
    }
    AcNetError::ConstantPowerBelowMinimumVoltage {
        element: load.id.to_string(),
        voltage_v,
        v_min_v: load.law.v_min(),
    }
}

/// Newton's Jacobian is dense, of twice the network's order, and is not
/// symmetric: refuse it for a network on the sparse backend.
///
/// # Errors
/// [`AcNetError::TooLarge`].
pub(crate) fn dense_jacobian(net: &FactoredNetwork) -> Result<(), AcNetError> {
    let asm = net.assembled();
    if asm.backend() == BackendKind::DenseLu {
        return Ok(());
    }
    Err(AcNetError::TooLarge {
        what: "unknown node groups for Newton's dense Jacobian (the fixed-point stage did not end the solve)",
        count: asm.unknowns(),
        limit: DENSE_N_MAX,
    })
}

/// Newton with an Armijo line search on the load's law, from `x`.
pub(crate) fn newton(
    net: &FactoredNetwork,
    loads: &[Load<'_>],
    mut x: Vec<C64>,
    fixed_point_iterations: usize,
    controls: &NonlinearControls,
    cx: &Cx<'_>,
) -> Result<NonlinearReport, AcNetError> {
    let fail = |cause, newton_iterations, x: &[C64], residual: &[C64]| {
        let (mismatch, worst) = power_mismatch(x, residual);
        AcNetError::NonConvergence {
            stage: NonlinearStage::Newton,
            cause,
            fixed_point_iterations,
            newton_iterations,
            worst_node: worst
                .map(|u| net.assembled().unknown_name(u).to_string())
                .unwrap_or_default(),
            mismatch,
        }
    };
    let mut residual = match exact_residual(net, loads, &x) {
        Ok(r) => r,
        Err(k) => return Err(below_minimum(&loads[k], 0.0)),
    };
    for k in 1..=controls.newton_max_iterations {
        dense_jacobian(net)?;
        cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;
        let (mismatch, _) = power_mismatch(&x, &residual);
        let Some(dx) = newton_step(net, loads, &x, &residual) else {
            return Err(fail(
                NonConvergenceCause::SingularJacobian,
                k,
                &x,
                &residual,
            ));
        };
        cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;
        let update = max_abs(&dx);
        match settled(net, loads, &x, update, mismatch, controls) {
            Settled::NotYet => {}
            Settled::Unresolved(u, rounding_va) => {
                return Err(AcNetError::NonConvergence {
                    stage: NonlinearStage::Newton,
                    cause: NonConvergenceCause::UnresolvedBalance,
                    fixed_point_iterations,
                    newton_iterations: k,
                    worst_node: net.assembled().unknown_name(u).to_string(),
                    mismatch: rounding_va,
                });
            }
            Settled::Here => {
                let met = Met {
                    stage: NonlinearStage::Newton,
                    fixed_point_iterations,
                    newton_iterations: k,
                    update,
                    mismatch,
                };
                return finish(net, loads, &x, controls, &met, cx);
            }
        }
        let Some(step) = line_search(net, loads, &x, &dx, &residual, cx)? else {
            return Err(fail(NonConvergenceCause::LineSearchStall, k, &x, &residual));
        };
        x = step.x;
        residual = step.residual;
    }
    Err(fail(
        NonConvergenceCause::IterationCap,
        controls.newton_max_iterations,
        &x,
        &residual,
    ))
}

/// Add `z dx_c` (complex-linear) to row `r` of the real-form matrix `j` of
/// order `m`.
fn add_linear(j: &mut [f64], m: usize, r: usize, c: usize, z: C64) {
    j[2 * r * m + 2 * c] += z.re;
    j[2 * r * m + 2 * c + 1] -= z.im;
    j[(2 * r + 1) * m + 2 * c] += z.im;
    j[(2 * r + 1) * m + 2 * c + 1] += z.re;
}

/// Add `z conj(dx_c)` (conjugate-linear) to row `r` of `j`.
fn add_conjugate(j: &mut [f64], m: usize, r: usize, c: usize, z: C64) {
    j[2 * r * m + 2 * c] += z.re;
    j[2 * r * m + 2 * c + 1] += z.im;
    j[(2 * r + 1) * m + 2 * c] += z.im;
    j[(2 * r + 1) * m + 2 * c + 1] -= z.re;
}

/// The Jacobian of the law's KCL residual at `x` in real form: unknown
/// `u`'s real and imaginary parts are columns `2u` and `2u + 1`, and its
/// residual's are rows `2u` and `2u + 1`. A load contributes
/// `(a - y_ref) dV + b conj(dV)` at `a` (negated at `b`), with `(a, b)` its
/// law's derivative; `None` where a law is undefined.
///
/// With every load's law scaled by `scale` (the load factor of a traced
/// family), a load contributes `(scale a - y_ref) dV + scale b conj(dV)`.
/// Newton's `scale` is 1, which is exact (`a` and `b` unchanged bit for
/// bit). At `scale` 0 the law is not evaluated (each load is absent:
/// `-y_ref dV`), so it is defined at 0 V.
pub(crate) fn jacobian_scaled(
    net: &FactoredNetwork,
    loads: &[Load<'_>],
    x: &[C64],
    scale: f64,
) -> Option<Vec<f64>> {
    let asm = net.assembled();
    let n = asm.unknowns();
    let m = 2 * n;
    let mut j = vec![0.0; m * m];
    let y = asm.matrix();
    for r in 0..n {
        for c in 0..n {
            add_linear(&mut j, m, r, c, y[r * n + c]);
        }
    }
    let vg = net.group_voltages(x);
    for load in loads {
        let (a, b) = if scale == 0.0 {
            (C64::ZERO, C64::ZERO)
        } else {
            let (a, b) = load.law.derivative(load_voltage(load, &vg))?;
            (a.scale(scale), b.scale(scale))
        };
        let linear = a - load.law.y_ref();
        let ends = ends(net, load);
        for &(row, sr) in &ends {
            for &(col, sc) in &ends {
                if let (Some(row), Some(col)) = (row, col) {
                    add_linear(&mut j, m, row, col, linear.scale(sr * sc));
                    add_conjugate(&mut j, m, row, col, b.scale(sr * sc));
                }
            }
        }
    }
    Some(j)
}

/// The Newton step `dx` solving `J dx = -F`; `None` when the Jacobian has
/// no pivot or the step is not finite.
fn newton_step(
    net: &FactoredNetwork,
    loads: &[Load<'_>],
    x: &[C64],
    residual: &[C64],
) -> Option<Vec<C64>> {
    newton_step_scaled(net, loads, x, residual, 1.0)
}

/// [`newton_step`] with every load's law scaled by `scale`
/// ([`jacobian_scaled`]); [`newton_step`] is `scale` 1.
pub(crate) fn newton_step_scaled(
    net: &FactoredNetwork,
    loads: &[Load<'_>],
    x: &[C64],
    residual: &[C64],
    scale: f64,
) -> Option<Vec<C64>> {
    let n = x.len();
    if n == 0 {
        return Some(Vec::new());
    }
    let j = jacobian_scaled(net, loads, x, scale)?;
    let factor = lu(&j, 2 * n).ok()?;
    let mut rhs: Vec<f64> = residual.iter().flat_map(|r| [-r.re, -r.im]).collect();
    factor.solve(&mut rhs);
    let dx: Vec<C64> = rhs
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[re, im]| C64::new(re, im))
        .collect();
    dx.iter()
        .all(|z| z.re.is_finite() && z.im.is_finite())
        .then_some(dx)
}

/// A step the line search took: the new iterate and the law's residual
/// there.
struct Step {
    x: Vec<C64>,
    residual: Vec<C64>,
}

/// The first of `x + t dx`, `t = 1, 1/2, ...` (at most `MAX_HALVINGS`
/// halvings) where the law is defined and `||F||^2` meets the Armijo
/// decrease; `None` when no trial does.
fn line_search(
    net: &FactoredNetwork,
    loads: &[Load<'_>],
    x: &[C64],
    dx: &[C64],
    residual: &[C64],
    cx: &Cx<'_>,
) -> Result<Option<Step>, AcNetError> {
    let phi0 = merit(residual);
    let mut t = 1.0_f64;
    for _ in 0..=MAX_HALVINGS {
        if cx.is_cancel_requested() {
            return Err(AcNetError::Cancelled);
        }
        let trial: Vec<C64> = x.iter().zip(dx).map(|(&v, &d)| v + d.scale(t)).collect();
        if let Ok(r) = exact_residual(net, loads, &trial)
            && merit(&r) <= (1.0 - 2.0 * ARMIJO * t) * phi0
        {
            return Ok(Some(Step {
                x: trial,
                residual: r,
            }));
        }
        t *= 0.5;
    }
    Ok(None)
}

/// Check the loads' minimum voltages at the accepted `x` and build the
/// report.
fn finish(
    net: &FactoredNetwork,
    loads: &[Load<'_>],
    x: &[C64],
    controls: &NonlinearControls,
    met: &Met,
    cx: &Cx<'_>,
) -> Result<NonlinearReport, AcNetError> {
    if let Some(refusal) = below_floor(loads, net, x) {
        return Err(refusal);
    }
    let vg = net.group_voltages(x);
    let replaced: Vec<(usize, C64)> = loads
        .iter()
        .map(|load| (load.site.element, load.law.current(load_voltage(load, &vg))))
        .collect();
    let labels = match met.stage {
        NonlinearStage::FixedPoint => &FIXED_POINT_LABELS,
        // Only the fixed point and Newton reach here; the continuation
        // builds its own report (continuation.rs).
        NonlinearStage::Newton | NonlinearStage::Continuation => &NEWTON_LABELS,
    };
    let network = net.report_at(x, &replaced, labels, cx)?;
    Ok(NonlinearReport {
        network,
        stage: met.stage,
        fixed_point_iterations: met.fixed_point_iterations,
        newton_iterations: met.newton_iterations,
        restarted_from_linear_solve: false,
        controls: *controls,
        achieved_voltage_update_v: met.update,
        achieved_power_mismatch_va: met.mismatch,
        branch_id: BranchId::Undetermined,
        dynamic_stability: DynamicStability::NotAssessed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Element, PhasorConvention};

    fn el(id: &str, kind: ElementKind) -> Element {
        Element {
            id: id.into(),
            kind,
        }
    }

    fn zip(id: &str, a: &str, b: &str, s: C64, p: [f64; 3], q: [f64; 3]) -> Element {
        el(
            id,
            ElementKind::ZipLoad {
                a: a.into(),
                b: b.into(),
                v_ref_v: 120.0,
                s_ref_va: s,
                zip_p: p,
                zip_q: q,
                v_min_v: 40.0,
            },
        )
    }

    fn imp(id: &str, a: &str, b: &str, z: C64) -> Element {
        el(
            id,
            ElementKind::Impedance {
                a: a.into(),
                b: b.into(),
                z,
            },
        )
    }

    #[test]
    fn jacobian_matches_central_differences_of_the_residual() {
        // A source behind a line, two buses, a line-to-neutral load on each
        // and a line-to-line load between them: every stamp pattern (both
        // ends unknown, one end known).
        let spec = NetworkSpec {
            frequency_hz: 60.0,
            convention: PhasorConvention::ACNET,
            reference: "gnd".into(),
            nodes: ["gnd", "s", "b1", "b2"].map(String::from).to_vec(),
            elements: vec![
                el(
                    "vs",
                    ElementKind::IdealSource {
                        pos: "s".into(),
                        neg: "gnd".into(),
                        emf: C64::new(120.0, 0.0),
                    },
                ),
                imp("l1", "s", "b1", C64::new(0.3, 0.1)),
                imp("l2", "b1", "b2", C64::new(0.2, 0.15)),
                zip(
                    "z1",
                    "b1",
                    "gnd",
                    C64::new(2000.0, 900.0),
                    [0.2, 0.3, 0.5],
                    [0.1, 0.4, 0.5],
                ),
                zip(
                    "z2",
                    "b2",
                    "gnd",
                    C64::new(1500.0, -300.0),
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0],
                ),
                zip(
                    "z3",
                    "b1",
                    "b2",
                    C64::new(400.0, 100.0),
                    [0.5, 0.0, 0.5],
                    [0.0, 0.0, 1.0],
                ),
            ],
        };
        let net = factor_nonlinear_for_test(&spec);
        let loads = loads(&spec, &net).expect("loads");
        let x = vec![C64::new(111.0, -7.0), C64::new(104.0, -12.0)];
        let n = x.len();
        let m = 2 * n;
        let j = jacobian_scaled(&net, &loads, &x, 1.0).expect("defined");
        let h = 1e-6;
        for col in 0..m {
            let mut plus = x.clone();
            let mut minus = x.clone();
            let d = if col % 2 == 0 {
                C64::new(h, 0.0)
            } else {
                C64::new(0.0, h)
            };
            plus[col / 2] = plus[col / 2] + d;
            minus[col / 2] = minus[col / 2] - d;
            let fp = exact_residual(&net, &loads, &plus).expect("defined");
            let fm = exact_residual(&net, &loads, &minus).expect("defined");
            for row in 0..m {
                let diff = (fp[row / 2] - fm[row / 2]).scale(0.5 / h);
                let fd = if row % 2 == 0 { diff.re } else { diff.im };
                let an = j[row * m + col];
                assert!(
                    (fd - an).abs() <= 1e-6 * (1.0 + an.abs()),
                    "J[{row}][{col}] {an} vs {fd}"
                );
            }
        }
    }

    fn factor_nonlinear_for_test(spec: &NetworkSpec) -> FactoredNetwork {
        use fs_alloc::{ArenaConfig, ArenaPool};
        use fs_exec::{Budget, CancelGate, ExecMode, StreamKey};
        let gate = CancelGate::new();
        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 7,
                    kernel_id: 4105,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            factor_nonlinear(spec, &cx).expect("factor")
        })
    }

    /// Three constant-power loads from three 114 V lines to one floating
    /// point: only the loads hold `star`.
    fn floating_star() -> NetworkSpec {
        let mut elements = Vec::new();
        for (i, (p, r)) in [(800.0, 0.47), (1500.0, 0.38), (1000.0, 0.68)]
            .into_iter()
            .enumerate()
        {
            let angle = (-120.0 * f64::from(u8::try_from(i).unwrap())).to_radians();
            elements.push(el(
                &format!("v{i}"),
                ElementKind::IdealSource {
                    pos: format!("s{i}"),
                    neg: "gnd".into(),
                    emf: C64::new(114.0 * angle.cos(), 114.0 * angle.sin()),
                },
            ));
            elements.push(imp(
                &format!("z{i}"),
                &format!("s{i}"),
                &format!("l{i}"),
                C64::new(r, r / 4.0),
            ));
            elements.push(zip(
                &format!("load{i}"),
                &format!("l{i}"),
                "star",
                C64::new(p, 0.0),
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
            ));
        }
        NetworkSpec {
            frequency_hz: 60.0,
            convention: PhasorConvention::ACNET,
            reference: "gnd".into(),
            nodes: ["gnd", "s0", "s1", "s2", "l0", "l1", "l2", "star"]
                .map(String::from)
                .to_vec(),
            elements,
        }
    }

    /// At 1e10 V the loads together pass 3.3e-7 A into `star`, 3,300 VA out
    /// of balance, and the stamped admittances about 1e9 A: the residual
    /// cannot carry the loads. At 100 V it can.
    #[test]
    fn a_point_whose_rounding_hides_the_loads_is_unresolved() {
        let spec = floating_star();
        let net = factor_nonlinear_for_test(&spec);
        let loads = loads(&spec, &net).expect("loads");
        let names: Vec<&str> = (0..net.assembled().unknowns())
            .map(|u| net.assembled().unknown_name(u))
            .collect();
        let at = |star: f64| -> Vec<C64> {
            names
                .iter()
                .map(|n| C64::new(if *n == "star" { star } else { 114.0 }, 0.0))
                .collect()
        };
        let (u, rounding_va) =
            unresolved_balance(&net, &loads, &at(-1e10)).expect("rounding hides the loads");
        assert_eq!(names[u], "star");
        assert!(rounding_va > 33.0, "{rounding_va}");
        assert_eq!(unresolved_balance(&net, &loads, &at(1.0)), None);
        assert_eq!(unresolved_balance(&net, &[], &at(-1e10)), None);
        // Past 1e154 V the law's own division overflows, and the loads seem
        // to take nothing.
        assert_eq!(loads[0].law.current(C64::new(1e204, 0.0)), C64::ZERO);
        let (_, rounding_va) =
            unresolved_balance(&net, &loads, &at(-1e204)).expect("the law is lost there");
        assert!(rounding_va.is_finite());
        // The two tolerances settle none of these points by themselves.
        let controls = NonlinearControls {
            voltage_tol_v: 1e-7,
            power_tol_va: 1e-7,
            fixed_point_max_iterations: 0,
            anderson_depth: 0,
            newton_max_iterations: 1,
        };
        let says = |star: f64, update: f64, mismatch: f64| {
            settled(&net, &loads, &at(star), update, mismatch, &controls)
        };
        assert_eq!(says(1.0, 1e-8, 1e-8), Settled::Here);
        assert!(matches!(says(-1e10, 0.0, 0.0), Settled::Unresolved(..)));
        assert!(matches!(says(-1e204, 0.0, 0.0), Settled::Unresolved(..)));
        for (update, mismatch) in [(1e-6, 0.0), (0.0, 1e-6), (f64::NAN, 0.0), (0.0, f64::NAN)] {
            assert_eq!(says(1.0, update, mismatch), Settled::NotYet);
        }
    }

    #[test]
    fn max_abs_and_power_mismatch_propagate_nan() {
        assert!(max_abs(&[C64::new(0.0, 0.0), C64::new(f64::NAN, 0.0)]).is_nan());
        assert!(max_abs(&[C64::new(1.0, 0.0), C64::new(0.0, f64::NAN)]).is_nan());
        let (m, idx) = power_mismatch(
            &[C64::new(1.0, 0.0), C64::new(0.0, 0.0)],
            &[C64::new(0.0, 0.0), C64::new(f64::INFINITY, 0.0)],
        );
        assert!(m.is_nan());
        assert_eq!(idx, Some(1));
    }
}
