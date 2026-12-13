//! Certified event-capture accounting, Krawczyk root isolation, grazing and
//! simultaneous event classification, defect+Lipschitz a-posteriori tubes,
//! nonsmooth-lane separation, R5 RK45 fallback receipts, PO-4 step logs, and
//! L1 `fs-ad::saltation` schedule emission
//! (bead `frankensim-ext-time-validated-step-ow2o`).

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fmt;

use fs_ad::saltation::{
    EventTransitionKind, HybridAdjointSchedule, ResetTimeConvention, SaltationError,
    SaltationTransition,
};
use fs_blake3::ContentHash;
use fs_exec::Cx;
use fs_ivl::Interval;

use crate::adaptive::{AdaptiveState, AdaptiveStatus, PiController, rk45_adaptive_controlled};

use super::events::{
    CrossingDirection, GuardBounds, GuardError, GuardOptions, GuardWindow, GuardWindowKind,
    scan_guard,
};
use super::trajectory::{
    TrajectoryOptions, TrajectoryStop, TrajectoryTube, validated_trajectory,
};
use super::{ValidatedError, ValidatedOptions, finite};

/// Smoothness class declared for a dynamical model before attempting a smooth
/// true-flow enclosure or smooth saltation certificate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DynamicsSmoothnessClass {
    /// Locally Lipschitz explicit smooth ODE `x' = f(t, x)`.
    SmoothOde,
    /// Constrained smooth DAE `x' = f(t, x, z), 0 = g(t, x, z)` (must use `validated::dae`).
    ConstrainedSmoothDae,
    /// Nonsmooth contact / complementarity differential inclusion (must use
    /// `fs-contact` Moreau-Jean or IPC lane — never forced through smooth ODE tubes).
    NonsmoothComplementarityInclusion,
}

/// Typed errors for certified event capture, fallback integration, and
/// nonsmooth lane separation.
#[derive(Clone, Debug, PartialEq)]
pub enum CertifiedEventError {
    /// Nonsmooth contact / complementarity dynamics refused by smooth ODE lane.
    NonsmoothLaneRequired {
        /// Diagnostic note directing callers to the inclusion/contact lane.
        detail: &'static str,
    },
    /// Invalid scalar option, empty guard set, or duplicate guard ID.
    InvalidInput {
        /// Parameter or field name.
        field: &'static str,
        /// Human-readable reason.
        detail: String,
    },
    /// Underlying validated ODE failure that cannot be downgraded to fallback.
    Validated(ValidatedError),
    /// Underlying guard scan failure unrelated to budget exhaustion.
    Guard(GuardError),
    /// R5 RK45 fallback failed numerically.
    FallbackFailed {
        /// Underlying RK45 failure string.
        detail: String,
    },
    /// Bridge to `fs-ad::saltation` failed.
    Saltation(SaltationError),
    /// Caller-supplied event derivative descriptor callback failed.
    DerivativeCallbackFailed {
        /// Guard ID.
        guard_id: u64,
        /// Error detail.
        detail: String,
    },
    /// Cooperative cancellation requested via [`Cx`].
    Cancelled,
}

impl fmt::Display for CertifiedEventError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "certified validated event operation refused: {self:?}")
    }
}

impl std::error::Error for CertifiedEventError {}

impl From<SaltationError> for CertifiedEventError {
    fn from(err: SaltationError) -> Self {
        match err {
            SaltationError::Cancelled => Self::Cancelled,
            other => Self::Saltation(other),
        }
    }
}

/// Enforce the separation boundary between smooth ODE tubes and nonsmooth
/// contact / complementarity inclusions.
pub fn ensure_smooth_ode_admissible(
    class: DynamicsSmoothnessClass,
) -> Result<(), CertifiedEventError> {
    match class {
        DynamicsSmoothnessClass::SmoothOde => Ok(()),
        DynamicsSmoothnessClass::ConstrainedSmoothDae => Err(CertifiedEventError::InvalidInput {
            field: "smoothness_class",
            detail: "constrained DAEs must enter through fs_time::validated::dae (manifold-residual tubes + consistent-init receipt)".to_owned(),
        }),
        DynamicsSmoothnessClass::NonsmoothComplementarityInclusion => {
            Err(CertifiedEventError::NonsmoothLaneRequired {
                detail: "nonsmooth contact / complementarity inclusions are a separate lane (fs-contact Moreau-Jean or IPC) and are never forced through a smooth ODE ValidatedStep certificate",
            })
        }
    }
}

/// Enclosure / integration method recorded in per-step PO-4 structured logs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnclosureMethod {
    /// Strict interval Picard inclusion (`ValidatedStep`).
    IntervalPicard,
    /// Defect-plus-Lipschitz Gronwall a-posteriori true-flow tube.
    DefectPlusLipschitz,
    /// Classical Dormand-Prince RK45 dense-output lane (Estimated fallback ONLY).
    Rk45EstimatedFallback,
}

/// Per-step authority class logged for auditability (PO-4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepAuthorityClass {
    /// True-flow interval enclosure certified for this step.
    VerifiedTrueFlow,
    /// Classical point integration without a true-flow interval proof.
    EstimatedFallback,
}

/// Per-step structured log entry (PO-4: enclosure method, widths, iterations,
/// subdivision count, certificate class).
#[derive(Clone, Debug, PartialEq)]
pub struct ValidatedStepLogRow {
    /// Zero-based sequential step index.
    pub step_index: usize,
    /// Covered time interval `[t0, t1]`.
    pub time_interval: [f64; 2],
    /// Enclosure or fallback method used for this step.
    pub method: EnclosureMethod,
    /// Maximum state-component interval width across the step enclosure (`0.0` for point fallback).
    pub max_enclosure_width: f64,
    /// Picard iterations (or RK45 accepted steps for a fallback segment).
    pub solver_iterations: usize,
    /// Subdivision / retry attempts logged before accepting this step.
    pub subdivisions: usize,
    /// Honest step-level certificate authority class.
    pub authority: StepAuthorityClass,
}

/// A-posteriori true-flow enclosure obtained by combining an approximate
/// trajectory enclosure with a certified residual defect bound and local
/// Lipschitz constant via outward-rounded Gronwall bounds:
/// `r(h) = r_0 * exp(L h) + (delta / L) * (exp(L h) - 1)` (or `r_0 + delta * h` when `L == 0`).
#[derive(Clone, Debug, PartialEq)]
pub struct DefectLipschitzTube {
    /// Covered time interval `[start, end]`.
    pub time_interval: [f64; 2],
    /// Whole-step true-flow state enclosure.
    pub enclosure: Vec<Interval>,
    /// Endpoint true-flow state enclosure at `end`.
    pub endpoint: Vec<Interval>,
    /// Certified initial sup-norm deviation `r_0`.
    pub initial_error_radius: f64,
    /// Certified Gronwall error inflation radius `r(h)` added around `approx`.
    pub gronwall_radius: f64,
    /// Declared defect ceiling `delta`.
    pub defect_bound: f64,
    /// Declared local Lipschitz constant `L`.
    pub lipschitz_constant: f64,
}

/// Construct an outward-rounded defect-plus-Lipschitz a-posteriori true-flow
/// enclosure on `[start, end]`.
///
/// Caller obligation: `defect_bound` bounds `||x_hat'(t) - f(t, x_hat(t))||_inf`
/// on `[start, end]` and `lipschitz_constant` bounds the sup-norm Lipschitz
/// constant of `f(t, .)` on the resulting inflated tube.
#[allow(clippy::too_many_arguments)]
pub fn defect_lipschitz_step(
    cx: &Cx<'_>,
    start: f64,
    end: f64,
    initial: &[Interval],
    approx_start: &[Interval],
    approx_enclosure: &[Interval],
    approx_endpoint: &[Interval],
    defect_bound: f64,
    lipschitz_constant: f64,
    options: &ValidatedOptions,
) -> Result<DefectLipschitzTube, ValidatedError> {
    cx.checkpoint().map_err(|_| ValidatedError::Cancelled)?;
    if !(start.is_finite() && end.is_finite() && end > start && (end - start).is_finite()) {
        return Err(ValidatedError::InvalidTime);
    }
    let n = initial.len();
    if n == 0 {
        return Err(ValidatedError::EmptyState);
    }
    if n > options.max_dimension {
        return Err(ValidatedError::DimensionLimit {
            dimension: n,
            limit: options.max_dimension,
        });
    }
    if approx_start.len() != n || approx_enclosure.len() != n || approx_endpoint.len() != n {
        return Err(ValidatedError::InvalidOptions(
            "approx slices must match initial state dimension",
        ));
    }
    if !(defect_bound.is_finite() && defect_bound >= 0.0) {
        return Err(ValidatedError::InvalidOptions(
            "defect_bound must be finite and >= 0",
        ));
    }
    if !(lipschitz_constant.is_finite() && lipschitz_constant >= 0.0) {
        return Err(ValidatedError::InvalidOptions(
            "lipschitz_constant must be finite and >= 0",
        ));
    }
    if !(options.max_width.is_finite() && options.max_width > 0.0) {
        return Err(ValidatedError::InvalidOptions(
            "max_width must be finite and > 0",
        ));
    }

    let mut r0 = 0.0_f64;
    for i in 0..n {
        if !finite(initial[i]) || !finite(approx_start[i]) {
            return Err(ValidatedError::NonFiniteInitial { component: i });
        }
        if !finite(approx_enclosure[i]) || !finite(approx_endpoint[i]) {
            return Err(ValidatedError::Arithmetic {
                phase: "approx enclosure",
                component: i,
            });
        }
        if approx_enclosure[i].lo() > approx_start[i].lo()
            || approx_enclosure[i].hi() < approx_start[i].hi()
            || approx_enclosure[i].lo() > approx_endpoint[i].lo()
            || approx_enclosure[i].hi() < approx_endpoint[i].hi()
        {
            return Err(ValidatedError::InvalidOptions(
                "approx_enclosure must enclose approx_start and approx_endpoint",
            ));
        }
        let diff = (initial[i] - approx_start[i]).abs().hi();
        if !diff.is_finite() {
            return Err(ValidatedError::Arithmetic {
                phase: "initial defect radius",
                component: i,
            });
        }
        if diff > r0 {
            r0 = diff;
        }
    }

    let h = Interval::point(end) - Interval::point(start);
    let r0_ivl = Interval::point(r0);
    let d_ivl = Interval::point(defect_bound);
    let gronwall_ivl = if lipschitz_constant == 0.0 {
        r0_ivl + d_ivl * h
    } else {
        let l_ivl = Interval::point(lipschitz_constant);
        let exp_lh = (l_ivl * h).exp();
        if !finite(exp_lh) {
            return Err(ValidatedError::Arithmetic {
                phase: "Gronwall exp(L*h)",
                component: 0,
            });
        }
        let exp_minus_one = exp_lh - Interval::point(1.0);
        r0_ivl * exp_lh + (d_ivl / l_ivl) * exp_minus_one
    };
    let radius = gronwall_ivl.hi();
    if !(radius.is_finite() && radius >= 0.0) {
        return Err(ValidatedError::Arithmetic {
            phase: "Gronwall radius",
            component: 0,
        });
    }

    let pad = Interval::new(-radius, radius);
    let mut enclosure = Vec::with_capacity(n);
    let mut endpoint = Vec::with_capacity(n);
    for i in 0..n {
        let enc = approx_enclosure[i] + pad;
        let ep_raw = approx_endpoint[i] + pad;
        if !finite(enc) || !finite(ep_raw) {
            return Err(ValidatedError::Arithmetic {
                phase: "Gronwall inflation",
                component: i,
            });
        }
        let ep = ep_raw.intersect(enc).unwrap_or(ep_raw);
        let w = enc.width();
        if !w.is_finite() || w > options.max_width {
            return Err(ValidatedError::WidthLimit {
                component: i,
                width: w,
                limit: options.max_width,
            });
        }
        enclosure.push(enc);
        endpoint.push(ep);
    }

    cx.checkpoint().map_err(|_| ValidatedError::Cancelled)?;
    Ok(DefectLipschitzTube {
        time_interval: [start, end],
        enclosure,
        endpoint,
        initial_error_radius: r0,
        gronwall_radius: radius,
        defect_bound,
        lipschitz_constant,
    })
}

/// Named scalar guard with interval value + optional total derivative evaluator
/// `g_t + g_x . f` along the enclosed flow.
pub struct CertifiedGuard<'a> {
    /// Stable unique guard identifier.
    pub id: u64,
    /// Human-readable guard name for structured logs.
    pub name: &'static str,
    /// Interval extension evaluator over `(time_box, state_box, cx)`.
    #[allow(clippy::type_complexity)]
    pub eval: &'a mut dyn FnMut(Interval, &[Interval], &Cx<'_>) -> Result<GuardBounds, GuardError>,
}

/// Class-qualified event window emitted by [`scan_guards_certified`].
#[derive(Clone, Debug, PartialEq)]
pub enum ClassifiedEventWindow {
    /// Single isolated guard crossed strictly transversely with certified
    /// non-zero crossing speed above `crossing_speed_floor` and disjoint from
    /// every other guard's candidate windows. Eligible for smooth saltation.
    IsolatedUniqueCrossing {
        /// Triggering guard identifier.
        guard_id: u64,
        /// Step index containing this window.
        step_index: usize,
        /// Certified crossing direction.
        direction: CrossingDirection,
        /// Closed (Krawczyk-tightened) time bracket containing the unique root.
        time_interval: [f64; 2],
        /// Outward-rounded enclosure of the total crossing speed `g_t + g_x . f`.
        crossing_speed_bounds: Interval,
        /// True iff 1D interval Newton/Krawczyk proved strict self-mapping `N(T) ⊂ int(T)`.
        krawczyk_certified: bool,
    },
    /// Two or more distinct guards have overlapping zero-containing windows.
    /// Smooth single-valued saltation is withheld (`GeneralizedNoClaim`).
    SimultaneousOrOverlapping {
        /// Sorted list of overlapping guard identifiers.
        guard_ids: Vec<u64>,
        /// Union closed time interval covering the overlapping windows.
        time_interval: [f64; 2],
    },
    /// Single guard whose zero-containing window also contains zero (or falls at
    /// or below `crossing_speed_floor`) in its total derivative — indicating a
    /// grazing tangency or even/higher-multiplicity root.
    GrazingOrHigherMultiplicity {
        /// Guard identifier.
        guard_id: u64,
        /// Step index (or `None` on a zero-duration trajectory).
        step_index: Option<usize>,
        /// Closed time window containing the grazing / higher-multiplicity set.
        time_interval: [f64; 2],
        /// Guard range over the window.
        guard_value: Interval,
        /// Total guard derivative range over the window.
        total_derivative: Interval,
    },
    /// Zero could not be excluded or isolated as a unique transverse crossing
    /// (e.g. missing derivative enclosure, flat identically-zero guard, or
    /// inconsistent bounds). Explicit `Unknown` — never guessed.
    Unresolved {
        /// Guard identifier.
        guard_id: u64,
        /// Step index (or `None` on a zero-duration trajectory).
        step_index: Option<usize>,
        /// Closed time window.
        time_interval: [f64; 2],
        /// Guard range over the window.
        guard_value: Interval,
        /// Human-readable reason the window remained unresolved.
        reason: &'static str,
    },
}

impl ClassifiedEventWindow {
    /// Covered closed time interval `[t_lo, t_hi]`.
    #[must_use]
    pub const fn time_interval(&self) -> [f64; 2] {
        match self {
            Self::IsolatedUniqueCrossing { time_interval, .. }
            | Self::SimultaneousOrOverlapping { time_interval, .. }
            | Self::GrazingOrHigherMultiplicity { time_interval, .. }
            | Self::Unresolved { time_interval, .. } => *time_interval,
        }
    }

    /// True iff this window is an isolated transverse simple root eligible for
    /// smooth saltation derivatives.
    #[must_use]
    pub const fn is_smooth_isolated(&self) -> bool {
        matches!(self, Self::IsolatedUniqueCrossing { .. })
    }
}

/// Complete multi-guard scan result over a [`TrajectoryTube`].
#[derive(Clone, Debug, PartialEq)]
pub struct MultiGuardReport {
    /// Complete time interval scanned.
    pub time_interval: [f64; 2],
    /// Chronologically ordered classified event windows across all guards.
    pub windows: Vec<ClassifiedEventWindow>,
    /// Total cells examined across all guards.
    pub total_cells: usize,
    /// Total guard evaluations across all guards (including Krawczyk tightening).
    pub total_guard_evaluations: usize,
    /// True iff zero windows were retained (proves complete event absence across
    /// all registered guards over the entire trajectory interval).
    pub no_events_proved: bool,
    /// Deterministic BLAKE3 digest of the classified event identities and intervals.
    pub digest: ContentHash,
}

/// Perform complete multi-guard event accounting over a [`TrajectoryTube`] with:
/// - gap-free interval exclusion per guard (`scan_guard`),
/// - 1D interval Krawczyk tightening for monotone crossings,
/// - explicit `GrazingOrHigherMultiplicity` detection when `|g'(T)|` touches or
///   falls below `crossing_speed_floor`, and
/// - cross-guard overlap merging into `SimultaneousOrOverlapping`.
pub fn scan_guards_certified(
    cx: &Cx<'_>,
    trajectory: &TrajectoryTube,
    guards: &mut [CertifiedGuard<'_>],
    options: &GuardOptions,
    crossing_speed_floor: f64,
) -> Result<MultiGuardReport, CertifiedEventError> {
    cx.checkpoint().map_err(|_| CertifiedEventError::Cancelled)?;
    if guards.is_empty() {
        return Err(CertifiedEventError::InvalidInput {
            field: "guards",
            detail: "at least one guard is required for certified event scanning".to_owned(),
        });
    }
    if !(crossing_speed_floor.is_finite() && crossing_speed_floor >= 0.0) {
        return Err(CertifiedEventError::InvalidInput {
            field: "crossing_speed_floor",
            detail: format!("must be finite and >= 0, got {crossing_speed_floor}"),
        });
    }
    let mut seen_ids = BTreeSet::new();
    for g in guards.iter() {
        if !seen_ids.insert(g.id) {
            return Err(CertifiedEventError::InvalidInput {
                field: "guards",
                detail: format!("duplicate guard id {}", g.id),
            });
        }
    }

    let mut per_guard_windows: Vec<(u64, ClassifiedEventWindow)> = Vec::new();
    let mut total_cells = 0usize;
    let mut total_evals = 0usize;

    for guard in guards.iter_mut() {
        cx.checkpoint().map_err(|_| CertifiedEventError::Cancelled)?;
        let scan = scan_guard(
            cx,
            trajectory,
            &mut |t, x, inner_cx| (guard.eval)(t, x, inner_cx),
            options,
        )
        .map_err(|e| match e {
            GuardError::Cancelled => CertifiedEventError::Cancelled,
            other => CertifiedEventError::Guard(other),
        })?;
        total_cells = total_cells.saturating_add(scan.cells());
        total_evals = total_evals.saturating_add(scan.guard_evaluations());

        // Group contiguous/touching windows of the same guard into connected
        // components so multi-cell wrapping bands still get exact IVT + Rolle
        // uniqueness certification or unified grazing classification.
        let raw_windows = scan.windows();
        let mut idx = 0usize;
        while idx < raw_windows.len() {
            let mut end_idx = idx + 1;
            let mut comp_hi = raw_windows[idx].interval()[1];
            while end_idx < raw_windows.len() && raw_windows[end_idx].interval()[0] <= comp_hi {
                comp_hi = comp_hi.max(raw_windows[end_idx].interval()[1]);
                end_idx += 1;
            }
            let (classified, extra_evals) = classify_guard_component(
                cx,
                trajectory,
                guard,
                &raw_windows[idx..end_idx],
                crossing_speed_floor,
            )?;
            total_evals = total_evals.saturating_add(extra_evals);
            per_guard_windows.push((guard.id, classified));
            idx = end_idx;
        }
    }

    // Sort chronologically by (t_lo, t_hi, guard_id) and merge any overlapping
    // windows from distinct guards into `SimultaneousOrOverlapping`.
    per_guard_windows.sort_by(|a, b| {
        let ta = a.1.time_interval();
        let tb = b.1.time_interval();
        ta[0]
            .total_cmp(&tb[0])
            .then_with(|| ta[1].total_cmp(&tb[1]))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut merged: Vec<ClassifiedEventWindow> = Vec::new();
    let mut i = 0usize;
    while i < per_guard_windows.len() {
        let (gid0, ref w0) = per_guard_windows[i];
        let mut cluster_lo = w0.time_interval()[0];
        let mut cluster_hi = w0.time_interval()[1];
        let mut cluster_guards = BTreeSet::new();
        cluster_guards.insert(gid0);
        let mut j = i + 1;
        while j < per_guard_windows.len() {
            let (gid_j, ref w_j) = per_guard_windows[j];
            let tj = w_j.time_interval();
            if tj[0] <= cluster_hi {
                cluster_lo = cluster_lo.min(tj[0]);
                cluster_hi = cluster_hi.max(tj[1]);
                cluster_guards.insert(gid_j);
                j += 1;
            } else {
                break;
            }
        }
        if cluster_guards.len() > 1 {
            merged.push(ClassifiedEventWindow::SimultaneousOrOverlapping {
                guard_ids: cluster_guards.into_iter().collect(),
                time_interval: [cluster_lo, cluster_hi],
            });
        } else {
            for k in i..j {
                merged.push(per_guard_windows[k].1.clone());
            }
        }
        i = j;
    }

    let no_events_proved = merged.is_empty();
    let digest = digest_multi_guard(trajectory.interval(), &merged);
    Ok(MultiGuardReport {
        time_interval: trajectory.interval(),
        windows: merged,
        total_cells,
        total_guard_evaluations: total_evals,
        no_events_proved,
        digest,
    })
}

fn eval_guard_checked(
    guard: &mut CertifiedGuard<'_>,
    time: Interval,
    state: &[Interval],
    cx: &Cx<'_>,
) -> Result<GuardBounds, CertifiedEventError> {
    let b = (guard.eval)(time, state, cx).map_err(|e| match e {
        GuardError::Cancelled => CertifiedEventError::Cancelled,
        other => CertifiedEventError::Guard(other),
    })?;
    if !finite(b.value) {
        return Err(CertifiedEventError::Guard(GuardError::NonFiniteGuard));
    }
    if let Some(d) = b.derivative
        && !finite(d)
    {
        return Err(CertifiedEventError::Guard(GuardError::NonFiniteDerivative));
    }
    Ok(b)
}

fn classify_guard_component(
    cx: &Cx<'_>,
    trajectory: &TrajectoryTube,
    guard: &mut CertifiedGuard<'_>,
    component: &[GuardWindow],
    crossing_speed_floor: f64,
) -> Result<(ClassifiedEventWindow, usize), CertifiedEventError> {
    if component.len() == 1 {
        return classify_single_guard_window(cx, trajectory, guard, &component[0], crossing_speed_floor);
    }
    let mut evals = 0usize;
    let first = &component[0];
    let last = &component[component.len() - 1];
    let t_lo = first.interval()[0];
    let t_hi = last.interval()[1];
    let (Some(first_step_idx), Some(last_step_idx)) = (first.step_index(), last.step_index()) else {
        return Ok((
            ClassifiedEventWindow::Unresolved {
                guard_id: guard.id,
                step_index: first.step_index(),
                time_interval: [t_lo, t_hi],
                guard_value: first.value().hull(last.value()),
                reason: "zero-duration initial-state guard component has no step crossing",
            },
            evals,
        ));
    };

    // Accumulate value hull and total-derivative hull over every cell in the component.
    let mut val_hull = first.value();
    let mut deriv_hull: Option<Interval> = None;
    let mut all_have_deriv = true;
    let mut any_identically_zero = false;
    for cell in component {
        cx.checkpoint().map_err(|_| CertifiedEventError::Cancelled)?;
        val_hull = val_hull.hull(cell.value());
        if cell.value().lo() == 0.0 && cell.value().hi() == 0.0 {
            any_identically_zero = true;
        }
        let Some(s_idx) = cell.step_index() else {
            all_have_deriv = false;
            continue;
        };
        let step = &trajectory.steps()[s_idx];
        let cell_t = Interval::new(cell.interval()[0], cell.interval()[1]);
        let state_box = step.range(cell_t, cx).map_err(|e| match e {
            ValidatedError::Cancelled => CertifiedEventError::Cancelled,
            other => CertifiedEventError::Validated(other),
        })?;
        let b = eval_guard_checked(guard, cell_t, &state_box, cx)?;
        evals += 1;
        val_hull = val_hull.hull(b.value);
        if let Some(d) = b.derivative {
            deriv_hull = Some(match deriv_hull {
                Some(acc) => acc.hull(d),
                None => d,
            });
        } else {
            all_have_deriv = false;
        }
    }

    if any_identically_zero {
        return Ok((
            ClassifiedEventWindow::Unresolved {
                guard_id: guard.id,
                step_index: Some(first_step_idx),
                time_interval: [t_lo, t_hi],
                guard_value: val_hull,
                reason: "identically zero guard plateau over component",
            },
            evals,
        ));
    }

    if all_have_deriv && let Some(deriv) = deriv_hull {
        if deriv.contains_zero() || deriv.abs().lo() <= crossing_speed_floor {
            return Ok((
                ClassifiedEventWindow::GrazingOrHigherMultiplicity {
                    guard_id: guard.id,
                    step_index: Some(first_step_idx),
                    time_interval: [t_lo, t_hi],
                    guard_value: val_hull,
                    total_derivative: deriv,
                },
                evals,
            ));
        }

        // Strictly monotone total derivative across the entire connected component:
        // check strict opposite endpoint signs at t_lo and t_hi (IVT + Rolle theorem!).
        let left_state = trajectory.steps()[first_step_idx]
            .range(Interval::point(t_lo), cx)
            .map_err(|e| match e {
                ValidatedError::Cancelled => CertifiedEventError::Cancelled,
                other => CertifiedEventError::Validated(other),
            })?;
        let left_val = eval_guard_checked(guard, Interval::point(t_lo), &left_state, cx)?.value;
        let right_state = trajectory.steps()[last_step_idx]
            .range(Interval::point(t_hi), cx)
            .map_err(|e| match e {
                ValidatedError::Cancelled => CertifiedEventError::Cancelled,
                other => CertifiedEventError::Validated(other),
            })?;
        let right_val = eval_guard_checked(guard, Interval::point(t_hi), &right_state, cx)?.value;
        evals += 2;

        let direction = if deriv.lo() > crossing_speed_floor && left_val.hi() < 0.0 && right_val.lo() > 0.0 {
            Some(CrossingDirection::Rising)
        } else if deriv.hi() < -crossing_speed_floor && left_val.lo() > 0.0 && right_val.hi() < 0.0 {
            Some(CrossingDirection::Falling)
        } else {
            None
        };

        if let Some(direction) = direction {
            // If the component lies inside a single step, attempt Krawczyk tightening too.
            let mut t_cur = Interval::new(t_lo, t_hi);
            let mut krawczyk_certified = false;
            if first_step_idx == last_step_idx {
                let step = &trajectory.steps()[first_step_idx];
                let mid = t_cur.lo().midpoint(t_cur.hi());
                let mid_state = step.range(Interval::point(mid), cx).map_err(|e| match e {
                    ValidatedError::Cancelled => CertifiedEventError::Cancelled,
                    other => CertifiedEventError::Validated(other),
                })?;
                let g_mid = eval_guard_checked(guard, Interval::point(mid), &mid_state, cx)?;
                evals += 1;
                let k_img = Interval::point(mid) - g_mid.value / deriv;
                if finite(k_img) {
                    if k_img.lo() > t_cur.lo() && k_img.hi() < t_cur.hi() {
                        krawczyk_certified = true;
                    }
                    let Some(next) = t_cur.intersect(k_img) else {
                        return Ok((
                            ClassifiedEventWindow::Unresolved {
                                guard_id: guard.id,
                                step_index: Some(first_step_idx),
                                time_interval: [t_cur.lo(), t_cur.hi()],
                                guard_value: val_hull,
                                reason: "interval Krawczyk image emptied component (inconsistent guard/derivative callback)",
                            },
                            evals,
                        ));
                    };
                    t_cur = next;
                }
            }
            return Ok((
                ClassifiedEventWindow::IsolatedUniqueCrossing {
                    guard_id: guard.id,
                    step_index: first_step_idx,
                    direction,
                    time_interval: [t_cur.lo(), t_cur.hi()],
                    crossing_speed_bounds: deriv,
                    krawczyk_certified,
                },
                evals,
            ));
        }
    }

    Ok((
        ClassifiedEventWindow::Unresolved {
            guard_id: guard.id,
            step_index: Some(first_step_idx),
            time_interval: [t_lo, t_hi],
            guard_value: val_hull,
            reason: "connected guard component could not isolate a unique monotone crossing",
        },
        evals,
    ))
}

fn classify_single_guard_window(
    cx: &Cx<'_>,
    trajectory: &TrajectoryTube,
    guard: &mut CertifiedGuard<'_>,
    w: &GuardWindow,
    crossing_speed_floor: f64,
) -> Result<(ClassifiedEventWindow, usize), CertifiedEventError> {
    let mut evals = 0usize;
    let time = w.interval();
    let Some(step_idx) = w.step_index() else {
        return Ok((
            ClassifiedEventWindow::Unresolved {
                guard_id: guard.id,
                step_index: None,
                time_interval: time,
                guard_value: w.value(),
                reason: "zero-duration initial-state guard zero has no step crossing",
            },
            evals,
        ));
    };
    let step = &trajectory.steps()[step_idx];
    let state_box = step
        .range(Interval::new(time[0], time[1]), cx)
        .map_err(|e| match e {
            ValidatedError::Cancelled => CertifiedEventError::Cancelled,
            other => CertifiedEventError::Validated(other),
        })?;
    let bounds = eval_guard_checked(guard, Interval::new(time[0], time[1]), &state_box, cx)?;
    evals += 1;

    match w.kind() {
        GuardWindowKind::UniqueCrossing { direction } => {
            let Some(mut deriv) = bounds.derivative else {
                return Ok((
                    ClassifiedEventWindow::Unresolved {
                        guard_id: guard.id,
                        step_index: Some(step_idx),
                        time_interval: time,
                        guard_value: bounds.value,
                        reason: "missing total derivative enclosure on crossing window",
                    },
                    evals,
                ));
            };
            if deriv.contains_zero() || deriv.abs().lo() <= crossing_speed_floor {
                return Ok((
                    ClassifiedEventWindow::GrazingOrHigherMultiplicity {
                        guard_id: guard.id,
                        step_index: Some(step_idx),
                        time_interval: time,
                        guard_value: bounds.value,
                        total_derivative: deriv,
                    },
                    evals,
                ));
            }
            // Attempt up to 4 rounds of 1D interval Newton / Krawczyk tightening:
            //   K(T) = t_m - g(t_m) / g'(T).
            let mut t_cur = Interval::new(time[0], time[1]);
            let mut krawczyk_certified = false;
            for _ in 0..4 {
                let mid = t_cur.lo().midpoint(t_cur.hi());
                let mid_state = step
                    .range(Interval::point(mid), cx)
                    .map_err(|e| match e {
                        ValidatedError::Cancelled => CertifiedEventError::Cancelled,
                        other => CertifiedEventError::Validated(other),
                    })?;
                let g_mid = eval_guard_checked(guard, Interval::point(mid), &mid_state, cx)?;
                evals += 1;
                let k_img = Interval::point(mid) - g_mid.value / deriv;
                if !finite(k_img) {
                    break;
                }
                if k_img.lo() > t_cur.lo() && k_img.hi() < t_cur.hi() {
                    krawczyk_certified = true;
                }
                let Some(next) = t_cur.intersect(k_img) else {
                    return Ok((
                        ClassifiedEventWindow::Unresolved {
                            guard_id: guard.id,
                            step_index: Some(step_idx),
                            time_interval: [t_cur.lo(), t_cur.hi()],
                            guard_value: bounds.value,
                            reason: "interval Krawczyk image emptied window (inconsistent guard/derivative callback)",
                        },
                        evals,
                    ));
                };
                if next.width() >= 0.99 * t_cur.width() {
                    t_cur = next;
                    break;
                }
                t_cur = next;
                // Re-evaluate derivative over tightened window.
                let next_state = step.range(t_cur, cx).map_err(|e| match e {
                    ValidatedError::Cancelled => CertifiedEventError::Cancelled,
                    other => CertifiedEventError::Validated(other),
                })?;
                let next_bounds = eval_guard_checked(guard, t_cur, &next_state, cx)?;
                evals += 1;
                if let Some(d_next) = next_bounds.derivative
                    && finite(d_next)
                    && !d_next.contains_zero()
                    && d_next.abs().lo() > crossing_speed_floor
                {
                    deriv = d_next;
                } else {
                    break;
                }
            }
            Ok((
                ClassifiedEventWindow::IsolatedUniqueCrossing {
                    guard_id: guard.id,
                    step_index: step_idx,
                    direction,
                    time_interval: [t_cur.lo(), t_cur.hi()],
                    crossing_speed_bounds: deriv,
                    krawczyk_certified,
                },
                evals,
            ))
        }
        GuardWindowKind::Unresolved => {
            if bounds.value.lo() == 0.0 && bounds.value.hi() == 0.0 {
                return Ok((
                    ClassifiedEventWindow::Unresolved {
                        guard_id: guard.id,
                        step_index: Some(step_idx),
                        time_interval: time,
                        guard_value: bounds.value,
                        reason: "identically zero guard plateau over window",
                    },
                    evals,
                ));
            }
            if let Some(deriv) = bounds.derivative
                && (deriv.contains_zero() || deriv.abs().lo() <= crossing_speed_floor)
            {
                return Ok((
                    ClassifiedEventWindow::GrazingOrHigherMultiplicity {
                        guard_id: guard.id,
                        step_index: Some(step_idx),
                        time_interval: time,
                        guard_value: bounds.value,
                        total_derivative: deriv,
                    },
                    evals,
                ));
            }
            Ok((
                ClassifiedEventWindow::Unresolved {
                    guard_id: guard.id,
                    step_index: Some(step_idx),
                    time_interval: time,
                    guard_value: bounds.value,
                    reason: "zero could not be isolated as a unique monotone crossing",
                },
                evals,
            ))
        }
    }
}

/// Configuration for the R5 classical RK45 dense-output `EstimatedFallback` lane.
#[derive(Clone, Debug, PartialEq)]
pub struct Rk45FallbackConfig {
    /// Relative tolerance for RK45 fallback.
    pub rtol: f64,
    /// Absolute tolerance for RK45 fallback.
    pub atol: f64,
    /// Initial fallback step size.
    pub initial_step: f64,
    /// Maximum RK45 attempts.
    pub max_steps: usize,
}

impl Default for Rk45FallbackConfig {
    fn default() -> Self {
        Self {
            rtol: 1.0e-8,
            atol: 1.0e-10,
            initial_step: 1.0e-3,
            max_steps: 20_000,
        }
    }
}

/// Trajectory-level event-capture authority disposition.
#[derive(Clone, Debug, PartialEq)]
pub enum EventCaptureAuthority {
    /// Every step covered `[t0, t_end]` with true-flow interval enclosures AND
    /// complete guard accounting finished over all registered guards.
    Verified,
    /// Validation or guard subdivision hit its explicit resource cap without
    /// falling back; result is `Unknown`, never a guess.
    UnknownBudgetExhausted {
        /// Human-readable budget/refusal reason.
        reason: String,
        /// Time prefix covered before stopping.
        covered_prefix: [f64; 2],
    },
    /// Risk Card R5 explicit lane change: true-flow validation could not cover
    /// the full horizon (e.g. wrapping blow-up or step-shrink exhaustion) and
    /// continued on the classical RK45 dense-output `Estimated` lane.
    EstimatedFallback {
        /// Why the validated lane handed off to RK45.
        fallback_reason: String,
        /// End time of the validated true-flow prefix before handoff.
        validated_prefix_end: f64,
        /// Accepted RK45 steps executed in fallback.
        rk45_accepted_steps: usize,
        /// Final RK45 point state at `t_end` (or stop time).
        fallback_endpoint: Vec<f64>,
    },
}

/// Trajectory-level event-capture certificate pairing the honest authority
/// class, optional validated tube + multi-guard report, and PO-4 per-step logs.
#[derive(Clone, Debug, PartialEq)]
pub struct EventCaptureCertificate {
    /// Requested horizon `[t_start, t_end]`.
    pub requested_horizon: [f64; 2],
    /// Honest event-capture authority (`Verified` ONLY when full true-flow
    /// coverage AND complete guard accounting both hold).
    pub authority: EventCaptureAuthority,
    /// Accepted validated trajectory prefix (covers full horizon iff `Verified`).
    pub validated_tube: Option<TrajectoryTube>,
    /// Complete multi-guard report over `validated_tube` when guard accounting completed.
    pub guard_report: Option<MultiGuardReport>,
    /// Per-step structured audit log (PO-4).
    pub step_logs: Vec<ValidatedStepLogRow>,
    /// Deterministic BLAKE3 digest of the certificate disposition and coverage.
    pub digest: ContentHash,
}

/// Run true-flow validated integration + complete multi-guard event accounting
/// with explicit Risk Card R5 fallback to the classical RK45 `Estimated` lane
/// when wrapping blow-up or subdivision limits prevent full true-flow coverage.
///
/// Guarantees:
/// - Refuses `DynamicsSmoothnessClass::NonsmoothComplementarityInclusion` fail-closed.
/// - Emits `EventCaptureAuthority::Verified` **ONLY** when every step covers
///   `[start, end]` via true-flow `ValidatedStep` AND complete guard accounting
///   succeeds for every guard.
/// - Logs every accepted step and any R5 lane change in `step_logs` (PO-4).
#[allow(clippy::too_many_arguments)]
pub fn integrate_certified_with_fallback<Fi, Fp>(
    cx: &Cx<'_>,
    smoothness: DynamicsSmoothnessClass,
    start: f64,
    end: f64,
    initial: &[Interval],
    mut interval_rhs: Fi,
    point_rhs: &Fp,
    guards: &mut [CertifiedGuard<'_>],
    traj_options: &TrajectoryOptions,
    guard_options: &GuardOptions,
    crossing_speed_floor: f64,
    fallback_rk45: Option<&Rk45FallbackConfig>,
) -> Result<EventCaptureCertificate, CertifiedEventError>
where
    Fi: FnMut(Interval, &[Interval], &mut [Interval], &Cx<'_>) -> Result<(), ValidatedError>,
    Fp: Fn(f64, &[f64], &mut [f64]),
{
    cx.checkpoint().map_err(|_| CertifiedEventError::Cancelled)?;
    ensure_smooth_ode_admissible(smoothness)?;
    if !(crossing_speed_floor.is_finite() && crossing_speed_floor >= 0.0) {
        return Err(CertifiedEventError::InvalidInput {
            field: "crossing_speed_floor",
            detail: format!("must be finite and >= 0, got {crossing_speed_floor}"),
        });
    }

    match validated_trajectory(cx, start, end, initial, &mut interval_rhs, traj_options) {
        Ok(tube) => {
            let step_logs = build_picard_step_logs(&tube);
            match scan_guards_certified(cx, &tube, guards, guard_options, crossing_speed_floor) {
                Ok(report) => {
                    let digest = digest_event_certificate(
                        [start, end],
                        1,
                        &step_logs,
                        Some(report.digest),
                    );
                    Ok(EventCaptureCertificate {
                        requested_horizon: [start, end],
                        authority: EventCaptureAuthority::Verified,
                        validated_tube: Some(tube),
                        guard_report: Some(report),
                        step_logs,
                        digest,
                    })
                }
                Err(CertifiedEventError::Cancelled) => Err(CertifiedEventError::Cancelled),
                Err(CertifiedEventError::Guard(
                    ref g_err @ (GuardError::CellLimit { .. }
                    | GuardError::GuardEvaluationLimit { .. }
                    | GuardError::FrontierLimit { .. }
                    | GuardError::WindowLimit { .. }
                    | GuardError::WorkLimit { .. }),
                )) => {
                    let reason = format!("complete guard scan budget exhausted: {g_err}");
                    let digest = digest_event_certificate([start, end], 2, &step_logs, None);
                    Ok(EventCaptureCertificate {
                        requested_horizon: [start, end],
                        authority: EventCaptureAuthority::UnknownBudgetExhausted {
                            reason,
                            covered_prefix: tube.interval(),
                        },
                        validated_tube: Some(tube),
                        guard_report: None,
                        step_logs,
                        digest,
                    })
                }
                Err(other) => Err(other),
            }
        }
        Err(failure) => {
            match failure.stop() {
                TrajectoryStop::Step(ValidatedError::Cancelled) => {
                    return Err(CertifiedEventError::Cancelled);
                }
                TrajectoryStop::Step(
                    err @ (ValidatedError::InvalidOptions(_)
                    | ValidatedError::InvalidTime
                    | ValidatedError::EmptyState
                    | ValidatedError::NonFiniteInitial { .. }),
                ) => {
                    return Err(CertifiedEventError::Validated(err.clone()));
                }
                _ => {}
            }
            let stop_reason = format!("{:?}", failure.stop());
            let prefix = failure.into_prefix();
            let mut step_logs = prefix
                .as_ref()
                .map_or_else(Vec::new, build_picard_step_logs);
            let covered_prefix = prefix.as_ref().map_or([start, start], TrajectoryTube::interval);

            let can_fallback = fallback_rk45.is_some()
                && !initial.is_empty()
                && initial.iter().all(|v| finite(*v))
                && start.is_finite()
                && end.is_finite()
                && end > start;

            if let (true, Some(rk_cfg)) = (can_fallback, fallback_rk45) {
                let t_handoff = covered_prefix[1];
                let u_handoff: Vec<f64> = prefix
                    .as_ref()
                    .map_or(initial, TrajectoryTube::endpoint)
                    .iter()
                    .map(|ivl| ivl.lo().midpoint(ivl.hi()))
                    .collect();
                let mut rk_state = AdaptiveState::new(t_handoff, &u_handoff, rk_cfg.initial_step);
                let pi = PiController::default();
                let report = rk45_adaptive_controlled(
                    &mut rk_state,
                    point_rhs,
                    end,
                    rk_cfg.rtol,
                    rk_cfg.atol,
                    &pi,
                    rk_cfg.max_steps,
                    &mut || cx.is_cancel_requested(),
                )
                .map_err(|e| CertifiedEventError::FallbackFailed {
                    detail: format!("{e}"),
                })?;
                if report.status == AdaptiveStatus::Cancelled {
                    return Err(CertifiedEventError::Cancelled);
                }
                if report.status != AdaptiveStatus::ReachedEnd {
                    return Err(CertifiedEventError::FallbackFailed {
                        detail: format!(
                            "RK45 fallback stopped before horizon end (status={:?}, t={} < end={end})",
                            report.status, rk_state.t
                        ),
                    });
                }
                if !rk_state.t.is_finite() || !rk_state.u.iter().all(|v| v.is_finite()) {
                    return Err(CertifiedEventError::FallbackFailed {
                        detail: "RK45 fallback produced non-finite endpoint state".to_owned(),
                    });
                }
                step_logs.push(ValidatedStepLogRow {
                    step_index: step_logs.len(),
                    time_interval: [t_handoff, rk_state.t],
                    method: EnclosureMethod::Rk45EstimatedFallback,
                    max_enclosure_width: 0.0,
                    solver_iterations: report.accepted,
                    subdivisions: report.rejected,
                    authority: StepAuthorityClass::EstimatedFallback,
                });
                let digest = digest_event_certificate([start, end], 3, &step_logs, None);
                Ok(EventCaptureCertificate {
                    requested_horizon: [start, end],
                    authority: EventCaptureAuthority::EstimatedFallback {
                        fallback_reason: stop_reason,
                        validated_prefix_end: t_handoff,
                        rk45_accepted_steps: report.accepted,
                        fallback_endpoint: rk_state.u,
                    },
                    validated_tube: prefix,
                    guard_report: None,
                    step_logs,
                    digest,
                })
            } else {
                let digest = digest_event_certificate([start, end], 2, &step_logs, None);
                Ok(EventCaptureCertificate {
                    requested_horizon: [start, end],
                    authority: EventCaptureAuthority::UnknownBudgetExhausted {
                        reason: stop_reason,
                        covered_prefix,
                    },
                    validated_tube: prefix,
                    guard_report: None,
                    step_logs,
                    digest,
                })
            }
        }
    }
}

/// Derivative terms supplied for an isolated transverse crossing when bridging
/// a certified trajectory to L1 `fs-ad::saltation::HybridAdjointSchedule`.
#[derive(Clone, Debug, PartialEq)]
pub struct IsolatedEventDerivatives {
    /// Continuing vs terminal derivative convention.
    pub convention: ResetTimeConvention,
    /// Pre-event vector field `f_-(t*, x_-, p)`.
    pub f_minus: Vec<f64>,
    /// Post-event vector field `f_+(t*, x_+, p)` (required if `Continuing`).
    pub f_plus: Vec<f64>,
    /// Guard state gradient `g_x(t*, x_-, p)`.
    pub guard_x: Vec<f64>,
    /// Guard partial time derivative `g_t(t*, x_-, p)`.
    pub guard_t: f64,
    /// Guard partial parameter gradient `g_p(t*, x_-, p)`.
    pub guard_p: Vec<f64>,
    /// Reset partial time derivative `R_t(t*, x_-, p)`.
    pub reset_t: Vec<f64>,
}

/// Build an L1 solver-agnostic [`HybridAdjointSchedule`] directly beside a
/// validated [`TrajectoryTube`] and its classified [`ClassifiedEventWindow`]s.
///
/// - Each [`ValidatedStep`] is emitted as a `SmoothStep`.
/// - Each [`ClassifiedEventWindow::IsolatedUniqueCrossing`] invokes
///   `describe_isolated` and emits a [`SaltationTransition::regular`] record
///   (`SmoothVerified` iff `|g_t + g_x . f_-| > crossing_speed_floor`).
/// - Every `GrazingOrHigherMultiplicity`, `SimultaneousOrOverlapping`, and
///   `Unresolved` window emits an explicit non-smooth [`SaltationTransition::non_smooth`]
///   record (`GeneralizedNoClaim`) so downstream `fs-adjoint` reverse sweeps
///   refuse to mint fictitious smooth gradients.
pub fn build_hybrid_adjoint_schedule<F>(
    trajectory: &TrajectoryTube,
    windows: &[ClassifiedEventWindow],
    param_dim: usize,
    crossing_speed_floor: f64,
    mut describe_isolated: F,
) -> Result<HybridAdjointSchedule, CertifiedEventError>
where
    F: FnMut(u64, f64, &[f64]) -> Result<IsolatedEventDerivatives, String>,
{
    if !(crossing_speed_floor.is_finite() && crossing_speed_floor >= 0.0) {
        return Err(CertifiedEventError::InvalidInput {
            field: "crossing_speed_floor",
            detail: format!("must be finite and >= 0, got {crossing_speed_floor}"),
        });
    }
    let state_dim = trajectory.initial().len();
    let mut schedule = HybridAdjointSchedule::new(state_dim, param_dim)?;
    let [traj_lo, traj_hi] = trajectory.interval();

    // Sort window indices chronologically and verify every window falls within
    // the trajectory's covered time horizon (never silently drop mismatched events).
    let mut ordered_windows: Vec<&ClassifiedEventWindow> = windows.iter().collect();
    ordered_windows.sort_by(|a, b| {
        let ta = a.time_interval();
        let tb = b.time_interval();
        ta[0]
            .total_cmp(&tb[0])
            .then_with(|| ta[1].total_cmp(&tb[1]))
    });
    for w in &ordered_windows {
        let [w0, w1] = w.time_interval();
        let t_mid = w0.midpoint(w1);
        if !(w0.is_finite() && w1.is_finite() && w0 <= w1 && t_mid >= traj_lo && t_mid <= traj_hi) {
            return Err(CertifiedEventError::InvalidInput {
                field: "windows",
                detail: format!(
                    "event window [{w0}, {w1}] lies outside trajectory horizon [{traj_lo}, {traj_hi}]"
                ),
            });
        }
    }

    if trajectory.steps().is_empty() {
        for w in ordered_windows {
            let [w0, w1] = w.time_interval();
            let t_mid = w0.midpoint(w1);
            let transition = match w {
                ClassifiedEventWindow::GrazingOrHigherMultiplicity { guard_id, .. } => {
                    SaltationTransition::non_smooth(
                        *guard_id,
                        t_mid,
                        state_dim,
                        param_dim,
                        ResetTimeConvention::Continuing,
                        EventTransitionKind::Grazing,
                        "zero-duration grazing event",
                    )?
                }
                ClassifiedEventWindow::SimultaneousOrOverlapping { guard_ids, .. } => {
                    SaltationTransition::non_smooth(
                        guard_ids.first().copied().unwrap_or(0),
                        t_mid,
                        state_dim,
                        param_dim,
                        ResetTimeConvention::Continuing,
                        EventTransitionKind::Simultaneous,
                        format!("zero-duration overlapping guard windows {guard_ids:?}"),
                    )?
                }
                ClassifiedEventWindow::Unresolved {
                    guard_id, reason, ..
                } => SaltationTransition::non_smooth(
                    *guard_id,
                    t_mid,
                    state_dim,
                    param_dim,
                    ResetTimeConvention::Continuing,
                    EventTransitionKind::UnresolvedGuard,
                    *reason,
                )?,
                ClassifiedEventWindow::IsolatedUniqueCrossing { guard_id, .. } => {
                    SaltationTransition::non_smooth(
                        *guard_id,
                        t_mid,
                        state_dim,
                        param_dim,
                        ResetTimeConvention::Continuing,
                        EventTransitionKind::UnresolvedGuard,
                        "isolated crossing window cannot attach to an empty zero-duration trajectory",
                    )?
                }
            };
            schedule.push_event(transition)?;
        }
        return Ok(schedule);
    }

    for (step_idx, step) in trajectory.steps().iter().enumerate() {
        let [t0, t1] = step.interval();
        schedule.push_smooth_step(step_idx, t0, t1)?;
        for &w in &ordered_windows {
            let [w0, w1] = w.time_interval();
            let t_mid = w0.midpoint(w1);
            // Attach event to the step whose interval contains its midpoint (avoid double-attaching on shared seam).
            let belongs = if step_idx + 1 == trajectory.steps().len() {
                t_mid >= t0 && t_mid <= t1
            } else {
                t_mid >= t0 && t_mid < t1
            };
            if !belongs {
                continue;
            }
            let transition = match w {
                ClassifiedEventWindow::IsolatedUniqueCrossing {
                    guard_id,
                    time_interval,
                    ..
                } => {
                    let t_ev = time_interval[0].midpoint(time_interval[1]);
                    let alpha = if t1 > t0 {
                        ((t_ev - t0) / (t1 - t0)).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    let state_mid: Vec<f64> = step
                        .initial()
                        .iter()
                        .zip(step.endpoint().iter())
                        .zip(step.enclosure().iter())
                        .map(|((x0, x1), enc)| {
                            let m0 = x0.lo().midpoint(x0.hi());
                            let m1 = x1.lo().midpoint(x1.hi());
                            (m0 + alpha * (m1 - m0)).clamp(enc.lo(), enc.hi())
                        })
                        .collect();
                    let d = describe_isolated(*guard_id, t_ev, &state_mid).map_err(|detail| {
                        CertifiedEventError::DerivativeCallbackFailed {
                            guard_id: *guard_id,
                            detail,
                        }
                    })?;
                    SaltationTransition::regular(
                        *guard_id,
                        t_ev,
                        d.convention,
                        d.f_minus,
                        d.f_plus,
                        d.guard_x,
                        d.guard_t,
                        d.guard_p,
                        d.reset_t,
                        crossing_speed_floor,
                    )?
                }
                ClassifiedEventWindow::GrazingOrHigherMultiplicity {
                    guard_id,
                    time_interval,
                    ..
                } => SaltationTransition::non_smooth(
                    *guard_id,
                    time_interval[0].midpoint(time_interval[1]),
                    state_dim,
                    param_dim,
                    ResetTimeConvention::Continuing,
                    EventTransitionKind::Grazing,
                    "guard total derivative contains zero or falls at/below crossing_speed_floor",
                )?,
                ClassifiedEventWindow::SimultaneousOrOverlapping {
                    guard_ids,
                    time_interval,
                } => SaltationTransition::non_smooth(
                    guard_ids.first().copied().unwrap_or(0),
                    time_interval[0].midpoint(time_interval[1]),
                    state_dim,
                    param_dim,
                    ResetTimeConvention::Continuing,
                    EventTransitionKind::Simultaneous,
                    format!("overlapping guard windows for guards {guard_ids:?}"),
                )?,
                ClassifiedEventWindow::Unresolved {
                    guard_id,
                    time_interval,
                    reason,
                    ..
                } => SaltationTransition::non_smooth(
                    *guard_id,
                    time_interval[0].midpoint(time_interval[1]),
                    state_dim,
                    param_dim,
                    ResetTimeConvention::Continuing,
                    EventTransitionKind::UnresolvedGuard,
                    *reason,
                )?,
            };
            schedule.push_event(transition)?;
        }
    }
    Ok(schedule)
}

fn build_picard_step_logs(tube: &TrajectoryTube) -> Vec<ValidatedStepLogRow> {
    let mut rows = Vec::with_capacity(tube.steps().len());
    for (idx, step) in tube.steps().iter().enumerate() {
        let max_w = step
            .enclosure()
            .iter()
            .map(|ivl| ivl.width())
            .fold(0.0_f64, f64::max);
        rows.push(ValidatedStepLogRow {
            step_index: idx,
            time_interval: step.interval(),
            method: EnclosureMethod::IntervalPicard,
            max_enclosure_width: max_w,
            solver_iterations: step.iterations(),
            subdivisions: 0,
            authority: StepAuthorityClass::VerifiedTrueFlow,
        });
    }
    rows
}

fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 { 0.0_f64.to_bits() } else { v.to_bits() }
}

fn digest_multi_guard(horizon: [f64; 2], windows: &[ClassifiedEventWindow]) -> ContentHash {
    let mut bytes = Vec::with_capacity(64 + windows.len() * 32);
    bytes.extend_from_slice(b"fs-time:multi-guard-certified:v1:");
    bytes.extend_from_slice(&canonical_f64_bits(horizon[0]).to_le_bytes());
    bytes.extend_from_slice(&canonical_f64_bits(horizon[1]).to_le_bytes());
    bytes.extend_from_slice(&(windows.len() as u32).to_le_bytes());
    for w in windows {
        match w {
            ClassifiedEventWindow::IsolatedUniqueCrossing {
                guard_id,
                direction,
                ..
            } => {
                bytes.push(1);
                bytes.extend_from_slice(&guard_id.to_le_bytes());
                bytes.push(match direction {
                    CrossingDirection::Rising => 1,
                    CrossingDirection::Falling => 2,
                });
            }
            ClassifiedEventWindow::SimultaneousOrOverlapping { guard_ids, .. } => {
                bytes.push(2);
                bytes.extend_from_slice(&(guard_ids.len() as u32).to_le_bytes());
                for gid in guard_ids {
                    bytes.extend_from_slice(&gid.to_le_bytes());
                }
            }
            ClassifiedEventWindow::GrazingOrHigherMultiplicity { guard_id, .. } => {
                bytes.push(3);
                bytes.extend_from_slice(&guard_id.to_le_bytes());
            }
            ClassifiedEventWindow::Unresolved { guard_id, .. } => {
                bytes.push(4);
                bytes.extend_from_slice(&guard_id.to_le_bytes());
            }
        }
        let t = w.time_interval();
        bytes.extend_from_slice(&canonical_f64_bits(t[0]).to_le_bytes());
        bytes.extend_from_slice(&canonical_f64_bits(t[1]).to_le_bytes());
    }
    fs_blake3::hash_bytes(&bytes)
}

fn digest_event_certificate(
    horizon: [f64; 2],
    authority_tag: u8,
    logs: &[ValidatedStepLogRow],
    guard_digest: Option<ContentHash>,
) -> ContentHash {
    let mut bytes = Vec::with_capacity(128);
    bytes.extend_from_slice(b"fs-time:event-capture-cert:v1:");
    bytes.push(authority_tag);
    bytes.extend_from_slice(&canonical_f64_bits(horizon[0]).to_le_bytes());
    bytes.extend_from_slice(&canonical_f64_bits(horizon[1]).to_le_bytes());
    bytes.extend_from_slice(&(logs.len() as u32).to_le_bytes());
    if let Some(gd) = guard_digest {
        bytes.push(1);
        bytes.extend_from_slice(gd.as_bytes());
    } else {
        bytes.push(0);
    }
    fs_blake3::hash_bytes(&bytes)
}
