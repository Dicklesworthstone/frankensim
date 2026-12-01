//! The nonlinear steady state with ZIP loads (B-W1-ACNET-04A slice 1):
//! fixed-point current injection with Anderson acceleration on one stored
//! factor.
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
//! Convergence needs both tolerances at the same iterate `x`: the update
//! `max |G(x) - x|` (volts) and the power mismatch `max |V_g| |F_g(x)|`
//! (volt-amperes) over the unknown node groups, where `F(x) = Y x - rhs -
//! b(x)` is the KCL residual computed from the matrix, not inferred from
//! the update. The reported state is that `x`. When no iterate meets both
//! within the cap, the result is the refusal
//! [`AcNetError::NonConvergence`]: a numerical failure, never a physical
//! finding ("collapse" is never inferred from it). Newton with line search
//! (slice 2) will run from the last fixed-point iterate before that
//! refusal; until then the fixed point is the only stage.

use fs_exec::Cx;
use fs_math::c64::C64;

use crate::anderson::Anderson;
use crate::solve::{FactoredNetwork, ModelLabels, PREDICATES, ZipSite, factor_nonlinear};
use crate::zip::ZipLaw;
use crate::{AcNetError, ElementKind, NetworkReport, NetworkSpec};

/// Largest iteration cap a request may set.
pub const MAX_NONLINEAR_ITERATIONS: usize = 10_000;
/// Largest Anderson depth a request may set (the plan's working range is
/// 3 to 5).
pub const MAX_ANDERSON_DEPTH: usize = 8;

/// Estimator identity of the fixed-point stage.
const ESTIMATOR: &str = "fs-acnet/fixed-point-anderson-dense-lu-v1";
/// Result-domain model of the nonlinear steady state.
const MODEL: &str = "nonlinear-phasor-zip-v1";
/// The linear predicates, with the element predicate widened to ZIP loads,
/// plus the tolerance and minimum-voltage checks.
const NONLINEAR_PREDICATES: [&str; 7] = [
    PREDICATES[0],
    "elements.linear_or_zip_single_frequency",
    PREDICATES[2],
    PREDICATES[3],
    PREDICATES[4],
    "nonlinear.update_and_power_mismatch_within_tolerance",
    "zip.current_and_power_shares_at_or_above_v_min",
];
const LABELS: ModelLabels = ModelLabels {
    model: MODEL,
    estimator: ESTIMATOR,
    predicates: &NONLINEAR_PREDICATES,
};

/// Controls of the nonlinear steady state. Every field is required; there
/// are no defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NonlinearControls {
    /// Largest accepted update `max |G(x) - x|` over node groups, in volts;
    /// finite and positive.
    pub voltage_tol_v: f64,
    /// Largest accepted power mismatch `max |V| |KCL residual|` over node
    /// groups, in volt-amperes; finite and positive.
    pub power_tol_va: f64,
    /// Fixed-point iteration cap, `1..=MAX_NONLINEAR_ITERATIONS`.
    pub max_iterations: usize,
    /// Anderson depth, `0..=MAX_ANDERSON_DEPTH`; 0 is the plain fixed point.
    pub anderson_depth: usize,
}

/// The stage whose iterate met the tolerances.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NonlinearStage {
    /// Fixed-point current injection (with Anderson acceleration when the
    /// depth is positive).
    FixedPoint,
}

/// The branch label of a nonlinear steady state (plan §6.3.1, R06).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchId {
    /// No continuation placed the solution on a traced branch (04B adds
    /// `upper_voltage_continuation`). A scored check counts it as not
    /// assessed.
    Undetermined,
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
    /// the network's there.
    pub network: NetworkReport,
    /// The stage that met the tolerances.
    pub stage: NonlinearStage,
    /// Fixed-point map evaluations (each one solve with the stored factor),
    /// the converged one included.
    pub fixed_point_iterations: usize,
    /// Newton iterations (0 until slice 2).
    pub newton_iterations: usize,
    /// The controls as given.
    pub controls: NonlinearControls,
    /// `max |G(x) - x|` at the reported point, in volts.
    pub achieved_voltage_update_v: f64,
    /// `max |V| |KCL residual|` at the reported point, in volt-amperes.
    pub achieved_power_mismatch_va: f64,
    /// [`BranchId::Undetermined`] until continuation (04B).
    pub branch_id: BranchId,
    /// [`DynamicStability::NotAssessed`] for every static study.
    pub dynamic_stability: DynamicStability,
}

fn check_controls(c: &NonlinearControls) -> Result<(), AcNetError> {
    let bad = |reason| Err(AcNetError::BadNonlinearControls { reason });
    if !(c.voltage_tol_v.is_finite() && c.voltage_tol_v > 0.0) {
        return bad("voltage_tol_v must be finite and positive");
    }
    if !(c.power_tol_va.is_finite() && c.power_tol_va > 0.0) {
        return bad("power_tol_va must be finite and positive");
    }
    if !(1..=MAX_NONLINEAR_ITERATIONS).contains(&c.max_iterations) {
        return bad("max_iterations must be in 1..=MAX_NONLINEAR_ITERATIONS");
    }
    if c.anderson_depth > MAX_ANDERSON_DEPTH {
        return bad("anderson_depth must be at most MAX_ANDERSON_DEPTH");
    }
    Ok(())
}

/// One ZIP load: its id, place and law.
struct Load<'a> {
    id: &'a str,
    site: ZipSite,
    law: ZipLaw,
}

/// Every ZIP load of `spec`, in assembled (sorted id) order.
fn loads<'a>(spec: &'a NetworkSpec, net: &FactoredNetwork) -> Result<Vec<Load<'a>>, AcNetError> {
    let mut out = Vec::new();
    for e in &spec.elements {
        let ElementKind::ZipLoad {
            v_ref_v,
            s_ref_va,
            zip_p,
            zip_q,
            v_min_v,
            ..
        } = &e.kind
        else {
            continue;
        };
        let law = ZipLaw::new(&e.id, *v_ref_v, *s_ref_va, *zip_p, *zip_q, *v_min_v)?;
        let site = net
            .assembled()
            .zip_site(&e.id)
            .ok_or(AcNetError::Unsupported {
                element: Some(e.id.clone()),
                what: "a ZIP load the assembly did not stamp",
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
fn load_voltage(load: &Load<'_>, vg: &[C64]) -> C64 {
    vg[load.site.groups[0]] - vg[load.site.groups[1]]
}

/// The injection `b(x)` over the unknown groups.
fn injection(net: &FactoredNetwork, loads: &[Load<'_>], x: &[C64]) -> Vec<C64> {
    let asm = net.assembled();
    let vg = net.group_voltages(x);
    let mut b = vec![C64::ZERO; x.len()];
    for load in loads {
        let v = load_voltage(load, &vg);
        let c = load.law.y_ref() * v - load.law.current(v);
        if let Some(u) = asm.unknown_of(load.site.groups[0]) {
            b[u] = b[u] + c;
        }
        if let Some(u) = asm.unknown_of(load.site.groups[1]) {
            b[u] = b[u] - c;
        }
    }
    b
}

/// The largest power mismatch and its unknown, first on ties.
fn power_mismatch(x: &[C64], residual: &[C64]) -> (f64, Option<usize>) {
    let mut worst = (0.0, None);
    for (u, (v, r)) in x.iter().zip(residual).enumerate() {
        let m = v.abs() * r.abs();
        if worst.1.is_none() || m > worst.0 {
            worst = (m, Some(u));
        }
    }
    worst
}

/// The nonlinear steady state of `spec` (ZIP loads allowed): fixed-point
/// current injection with Anderson acceleration (module docs).
///
/// # Errors
/// - [`AcNetError::BadNonlinearControls`] for invalid controls;
/// - any [`AcNetError`] of the linear assembly and factorization, except
///   that a ZIP load is admitted ([`AcNetError::BadZipLoad`] for an invalid
///   one);
/// - [`AcNetError::NonConvergence`] when no iterate meets both tolerances
///   within `max_iterations`;
/// - [`AcNetError::ConstantPowerBelowMinimumVoltage`] when the converged
///   point puts a load with a constant-current or constant-power share
///   below its `v_min_v`;
/// - [`AcNetError::Cancelled`], polled in every solve.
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
    let mut anderson = Anderson::new(controls.anderson_depth);
    let mut last = (0.0, None);
    for k in 1..=controls.max_iterations {
        let b = injection(&net, &loads, &x);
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
        let update = f.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let (mismatch, worst) = power_mismatch(&x, &residual);
        if update <= controls.voltage_tol_v && mismatch <= controls.power_tol_va {
            let met = Met {
                iterations: k,
                update,
                mismatch,
            };
            return finish(&net, &loads, &x, controls, &met, cx);
        }
        last = (mismatch, worst);
        x = anderson.next(&g, &f);
    }
    Err(AcNetError::NonConvergence {
        iterations: controls.max_iterations,
        worst_node: last
            .1
            .map(|u| net.assembled().unknown_name(u).to_string())
            .unwrap_or_default(),
        mismatch: last.0,
    })
}

/// The iterate that met both tolerances.
struct Met {
    iterations: usize,
    update: f64,
    mismatch: f64,
}

/// Check the loads' minimum voltages at the converged `x` and build the
/// report.
fn finish(
    net: &FactoredNetwork,
    loads: &[Load<'_>],
    x: &[C64],
    controls: &NonlinearControls,
    met: &Met,
    cx: &Cx<'_>,
) -> Result<NonlinearReport, AcNetError> {
    let vg = net.group_voltages(x);
    let mut replaced = Vec::with_capacity(loads.len());
    for load in loads {
        let v = load_voltage(load, &vg);
        if let Some(voltage_v) = load.law.below_minimum(v) {
            return Err(AcNetError::ConstantPowerBelowMinimumVoltage {
                element: load.id.to_string(),
                voltage_v,
                v_min_v: load.law.v_min(),
            });
        }
        replaced.push((load.site.element, load.law.current(v)));
    }
    let network = net.report_at(x, &replaced, &LABELS, cx)?;
    Ok(NonlinearReport {
        network,
        stage: NonlinearStage::FixedPoint,
        fixed_point_iterations: met.iterations,
        newton_iterations: 0,
        controls: *controls,
        achieved_voltage_update_v: met.update,
        achieved_power_mismatch_va: met.mismatch,
        branch_id: BranchId::Undetermined,
        dynamic_stability: DynamicStability::NotAssessed,
    })
}
