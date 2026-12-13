//! Solver-agnostic L1 protocols for smooth hybrid-step sensitivities and
//! event-time saltation derivatives (`frankensim-ext-time-validated-step-ow2o`).
//!
//! ## Layering Contract
//!
//! `fs-ad` lives in **Layer L1 (BEDROCK)** and never depends on `fs-time` or any
//! L3 integrator. Integrators (`fs-time`) emit [`HybridPrimalSegment`] records
//! beside each primal step and event transition; adjoint composition engines
//! (`fs-adjoint`) pull cotangents backward through [`reverse_hybrid_sweep`] using
//! solver-supplied [`HybridAdjointCallbacks`].
//!
//! ## Mathematical Formulas (Regular Isolated Transverse Event)
//!
//! Let a smooth guard `g(t, x, p) = 0` be crossed transversely at `(t*, x_-)`:
//! - Total crossing speed: `d = g_t + g_x^T f_-`, with `|d| > crossing_speed_floor >= 0`.
//! - Event-time sensitivity: `dt/dp = -(g_x^T S_- + g_p) / d`.
//! - Pre-event total state tangent: `dx_event = S_- + f_- * dt/dp`.
//! - Post-event tangent (`Continuing`):
//!   `S_+ = R_x dx_event + R_t * dt/dp + R_p - f_+ * dt/dp`
//!   (for `Terminal` resets, `- f_+ * dt/dp` is omitted so `S_+` is the state
//!   derivative AT the parameter-dependent terminal time `t*`).
//! - Exact reverse-mode VJP for incoming cotangents `(lambda_+, lambda_t)` where
//!   `delta J = lambda_+^T delta x_+ + lambda_t delta t*`:
//!   - `mu_x = R_x^T lambda_+`, `mu_p = R_p^T lambda_+`
//!   - `alpha_t = lambda_t + mu_x^T f_- + lambda_+^T R_t - (if Continuing { lambda_+^T f_+ } else { 0 })`
//!   - `lambda_- = mu_x - (alpha_t / d) g_x`
//!   - `grad_p_contrib = mu_p - (alpha_t / d) g_p`.
//!
//! ## Honest Non-Smooth Boundary
//!
//! Grazing (`|d| <= floor`), simultaneous/overlapping guards, active-set
//! switches, Zeno accumulation, and unresolved guard windows carry
//! [`DerivativeApplicability::GeneralizedNoClaim`] (or explicit set-valued
//! bounds) and **never** emit a fictitious smooth gradient.

#![forbid(unsafe_code)]

use std::fmt;

/// Classification of a hybrid event transition for differentiability purposes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum EventTransitionKind {
    /// Single isolated guard crossed strictly transversely (`|g_t + g_x . f_-| > floor`).
    RegularIsolated,
    /// Guard crossed tangentially or with crossing speed below the certified floor.
    Grazing,
    /// Two or more guards activated simultaneously or with overlapping event windows.
    Simultaneous,
    /// Multi-mode active-set switch (e.g. stick-slip or multi-contact lift-off/activation).
    ActiveSetSwitch,
    /// Accumulation of infinitely many or budget-capped chattering events (Zeno regime).
    ZenoAccumulation,
    /// Underlying event locator could not prove an isolated unique crossing.
    UnresolvedGuard,
}

/// Whether post-event derivatives hold clock time fixed or follow a terminal event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetTimeConvention {
    /// Continuing trajectory: derivatives are evaluated at fixed clock time after
    /// the reset (includes the `-f_+ * dt/dp` saltation correction).
    Continuing,
    /// Terminal event: derivatives are evaluated at the parameter-dependent
    /// terminal event time `t*(p)` (omits `-f_+ * dt/dp`).
    Terminal,
}

/// Honest applicability disposition for smooth vs generalized derivatives at an event.
#[derive(Clone, Debug, PartialEq)]
pub enum DerivativeApplicability {
    /// Smooth local derivative / saltation map is well-defined and certified
    /// against the supplied crossing-speed floor.
    SmoothVerified {
        /// Evaluated total crossing speed `g_t + g_x . f_-`.
        crossing_speed: f64,
        /// Caller-supplied strictly non-negative crossing-speed floor.
        crossing_speed_floor: f64,
    },
    /// Smooth single-valued derivative does not exist or cannot be certified;
    /// generalized / Clarke / Bouligand sensitivity is required.
    GeneralizedNoClaim {
        /// Concrete non-smooth classification.
        kind: EventTransitionKind,
        /// Human-readable explanation of why smooth sensitivity is withheld.
        reason: String,
    },
    /// Explicit set-valued / interval enclosure of event-time sensitivities
    /// supplied when a smooth point derivative is unavailable.
    SetValuedBounded {
        /// Underlying non-smooth classification.
        kind: EventTransitionKind,
        /// Per-parameter `[lo, hi]` interval enclosure of `dt*/dp_j`.
        time_derivative_bounds: Vec<[f64; 2]>,
        /// Human-readable explanation of the set-valued enclosure.
        reason: String,
    },
}

impl DerivativeApplicability {
    /// Returns the certified crossing speed iff smooth derivatives apply.
    #[must_use]
    pub const fn smooth_crossing_speed(&self) -> Option<f64> {
        match self {
            Self::SmoothVerified { crossing_speed, .. } => Some(*crossing_speed),
            Self::GeneralizedNoClaim { .. } | Self::SetValuedBounded { .. } => None,
        }
    }
}

/// Typed errors for L1 saltation and hybrid adjoint protocols.
#[derive(Clone, Debug, PartialEq)]
pub enum SaltationError {
    /// Slice or vector dimension did not match the transition/schedule contract.
    InvalidDimension {
        /// Field or operand name.
        field: &'static str,
        /// Expected length.
        expected: usize,
        /// Observed length.
        actual: usize,
    },
    /// A scalar or vector entry was NaN or infinite.
    NonFiniteInput {
        /// Field or operand name.
        field: &'static str,
    },
    /// Crossing-speed floor was negative or non-finite.
    InvalidCrossingFloor {
        /// Supplied floor value.
        floor: f64,
    },
    /// Smooth sensitivity was requested across a non-smooth or uncertified event.
    NoClaimGeneralizedRequired {
        /// Zero-based segment index in the schedule (or `0` for standalone calls).
        segment_index: usize,
        /// Event identifier.
        event_id: u64,
        /// Non-smooth classification.
        kind: EventTransitionKind,
        /// Reason smooth differentiation was refused.
        reason: String,
    },
    /// Caller-supplied VJP/JVP callback failed.
    CallbackFailed {
        /// Context describing which callback failed.
        context: &'static str,
        /// Underlying error string.
        detail: String,
    },
    /// Cooperative cancellation requested before sweep completion.
    Cancelled,
}

impl fmt::Display for SaltationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimension {
                field,
                expected,
                actual,
            } => write!(
                f,
                "saltation dimension mismatch for `{field}`: expected {expected}, got {actual}"
            ),
            Self::NonFiniteInput { field } => {
                write!(f, "saltation input `{field}` contains a non-finite value")
            }
            Self::InvalidCrossingFloor { floor } => {
                write!(f, "invalid crossing-speed floor {floor} (must be finite and >= 0)")
            }
            Self::NoClaimGeneralizedRequired {
                segment_index,
                event_id,
                kind,
                reason,
            } => write!(
                f,
                "smooth saltation refused at segment {segment_index} (event {event_id}, {kind:?}): {reason}"
            ),
            Self::CallbackFailed { context, detail } => {
                write!(f, "saltation callback `{context}` failed: {detail}")
            }
            Self::Cancelled => write!(f, "hybrid reverse sweep cancelled"),
        }
    }
}

impl std::error::Error for SaltationError {}

/// Solver-agnostic L1 record describing one hybrid event transition beside a
/// primal trajectory.
#[derive(Clone, Debug, PartialEq)]
pub struct SaltationTransition {
    /// Stable identifier of the triggering guard/event.
    pub event_id: u64,
    /// Primal event time `t*`.
    pub event_time: f64,
    /// Differential state dimension `n`.
    pub state_dim: usize,
    /// Parameter dimension `p`.
    pub param_dim: usize,
    /// Continuing vs terminal derivative convention.
    pub convention: ResetTimeConvention,
    /// Transition classification.
    pub kind: EventTransitionKind,
    /// Smooth vs generalized/set-valued applicability disposition.
    pub applicability: DerivativeApplicability,
    /// Pre-event vector field `f_-(t*, x_-, p)` (length `state_dim` when smooth).
    pub f_minus: Vec<f64>,
    /// Post-event vector field `f_+(t*, x_+, p)` (length `state_dim` when smooth & continuing).
    pub f_plus: Vec<f64>,
    /// Guard state gradient `g_x(t*, x_-, p)` (length `state_dim` when smooth).
    pub guard_x: Vec<f64>,
    /// Guard partial time derivative `g_t(t*, x_-, p)`.
    pub guard_t: f64,
    /// Guard partial parameter gradient `g_p(t*, x_-, p)` (length `param_dim` when smooth).
    pub guard_p: Vec<f64>,
    /// Reset partial time derivative `R_t(t*, x_-, p)` (length `state_dim` when smooth).
    pub reset_t: Vec<f64>,
}

impl SaltationTransition {
    /// Construct a regular isolated transition record and automatically check
    /// transversality against `crossing_speed_floor`.
    ///
    /// If `|g_t + g_x . f_-| <= crossing_speed_floor`, this constructor does NOT
    /// error; instead it honestly downgrades the record to
    /// [`EventTransitionKind::Grazing`] + [`DerivativeApplicability::GeneralizedNoClaim`]
    /// so downstream adjoint sweeps fail closed rather than dividing by zero.
    #[allow(clippy::too_many_arguments)]
    pub fn regular(
        event_id: u64,
        event_time: f64,
        convention: ResetTimeConvention,
        f_minus: Vec<f64>,
        f_plus: Vec<f64>,
        guard_x: Vec<f64>,
        guard_t: f64,
        guard_p: Vec<f64>,
        reset_t: Vec<f64>,
        crossing_speed_floor: f64,
    ) -> Result<Self, SaltationError> {
        let n = f_minus.len();
        if n == 0 {
            return Err(SaltationError::InvalidDimension {
                field: "f_minus",
                expected: 1,
                actual: 0,
            });
        }
        if !event_time.is_finite() {
            return Err(SaltationError::NonFiniteInput {
                field: "event_time",
            });
        }
        if !guard_t.is_finite() {
            return Err(SaltationError::NonFiniteInput { field: "guard_t" });
        }
        if !(crossing_speed_floor.is_finite() && crossing_speed_floor >= 0.0) {
            return Err(SaltationError::InvalidCrossingFloor {
                floor: crossing_speed_floor,
            });
        }
        if guard_x.len() != n {
            return Err(SaltationError::InvalidDimension {
                field: "guard_x",
                expected: n,
                actual: guard_x.len(),
            });
        }
        if reset_t.len() != n {
            return Err(SaltationError::InvalidDimension {
                field: "reset_t",
                expected: n,
                actual: reset_t.len(),
            });
        }
        if convention == ResetTimeConvention::Continuing && f_plus.len() != n {
            return Err(SaltationError::InvalidDimension {
                field: "f_plus",
                expected: n,
                actual: f_plus.len(),
            });
        }
        if convention == ResetTimeConvention::Terminal && !f_plus.is_empty() && f_plus.len() != n {
            return Err(SaltationError::InvalidDimension {
                field: "f_plus",
                expected: n,
                actual: f_plus.len(),
            });
        }
        check_finite(&f_minus, "f_minus")?;
        check_finite(&f_plus, "f_plus")?;
        check_finite(&guard_x, "guard_x")?;
        check_finite(&guard_p, "guard_p")?;
        check_finite(&reset_t, "reset_t")?;

        let param_dim = guard_p.len();
        let crossing_speed = guard_t + dot(&guard_x, &f_minus);
        let (kind, applicability) = if crossing_speed.is_finite()
            && crossing_speed.abs() > crossing_speed_floor
        {
            (
                EventTransitionKind::RegularIsolated,
                DerivativeApplicability::SmoothVerified {
                    crossing_speed,
                    crossing_speed_floor,
                },
            )
        } else {
            (
                EventTransitionKind::Grazing,
                DerivativeApplicability::GeneralizedNoClaim {
                    kind: EventTransitionKind::Grazing,
                    reason: format!(
                        "total guard crossing speed |g_t + g_x.f_-| = {:.3e} does not exceed floor {:.3e}",
                        crossing_speed.abs(),
                        crossing_speed_floor
                    ),
                },
            )
        };

        Ok(Self {
            event_id,
            event_time,
            state_dim: n,
            param_dim,
            convention,
            kind,
            applicability,
            f_minus,
            f_plus,
            guard_x,
            guard_t,
            guard_p,
            reset_t,
        })
    }

    /// Construct an explicit non-smooth transition record that withholds smooth
    /// derivatives (for simultaneous guards, grazing, active-set switches,
    /// Zeno accumulation, or unresolved guard windows).
    pub fn non_smooth(
        event_id: u64,
        event_time: f64,
        state_dim: usize,
        param_dim: usize,
        convention: ResetTimeConvention,
        kind: EventTransitionKind,
        reason: impl Into<String>,
    ) -> Result<Self, SaltationError> {
        if state_dim == 0 {
            return Err(SaltationError::InvalidDimension {
                field: "state_dim",
                expected: 1,
                actual: 0,
            });
        }
        if !event_time.is_finite() {
            return Err(SaltationError::NonFiniteInput {
                field: "event_time",
            });
        }
        let reason_str = reason.into();
        Ok(Self {
            event_id,
            event_time,
            state_dim,
            param_dim,
            convention,
            kind,
            applicability: DerivativeApplicability::GeneralizedNoClaim {
                kind,
                reason: reason_str,
            },
            f_minus: Vec::new(),
            f_plus: Vec::new(),
            guard_x: Vec::new(),
            guard_t: 0.0,
            guard_p: Vec::new(),
            reset_t: Vec::new(),
        })
    }

    /// Construct a set-valued bounded transition record carrying conservative
    /// interval bounds `[lo, hi]` on `dt*/dp_j` when single-valued smooth
    /// derivatives do not apply.
    pub fn set_valued(
        event_id: u64,
        event_time: f64,
        state_dim: usize,
        convention: ResetTimeConvention,
        kind: EventTransitionKind,
        time_derivative_bounds: Vec<[f64; 2]>,
        reason: impl Into<String>,
    ) -> Result<Self, SaltationError> {
        if state_dim == 0 {
            return Err(SaltationError::InvalidDimension {
                field: "state_dim",
                expected: 1,
                actual: 0,
            });
        }
        if !event_time.is_finite() {
            return Err(SaltationError::NonFiniteInput {
                field: "event_time",
            });
        }
        for &[lo, hi] in &time_derivative_bounds {
            if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
                return Err(SaltationError::NonFiniteInput {
                    field: "time_derivative_bounds",
                });
            }
        }
        let param_dim = time_derivative_bounds.len();
        Ok(Self {
            event_id,
            event_time,
            state_dim,
            param_dim,
            convention,
            kind,
            applicability: DerivativeApplicability::SetValuedBounded {
                kind,
                time_derivative_bounds,
                reason: reason.into(),
            },
            f_minus: Vec::new(),
            f_plus: Vec::new(),
            guard_x: Vec::new(),
            guard_t: 0.0,
            guard_p: Vec::new(),
            reset_t: Vec::new(),
        })
    }

    /// True iff smooth point-valued JVP/VJP saltation is certified for this event
    /// and all smoothness preconditions currently hold.
    #[must_use]
    pub fn is_smooth(&self) -> bool {
        self.require_smooth(0).is_ok()
    }

    fn require_smooth(&self, segment_index: usize) -> Result<f64, SaltationError> {
        match &self.applicability {
            DerivativeApplicability::SmoothVerified {
                crossing_speed,
                crossing_speed_floor,
            } => {
                if self.state_dim == 0 {
                    return Err(SaltationError::InvalidDimension {
                        field: "state_dim",
                        expected: 1,
                        actual: 0,
                    });
                }
                if !self.event_time.is_finite() {
                    return Err(SaltationError::NonFiniteInput {
                        field: "event_time",
                    });
                }
                if !self.guard_t.is_finite() {
                    return Err(SaltationError::NonFiniteInput { field: "guard_t" });
                }
                if self.f_minus.len() != self.state_dim {
                    return Err(SaltationError::InvalidDimension {
                        field: "f_minus",
                        expected: self.state_dim,
                        actual: self.f_minus.len(),
                    });
                }
                if self.guard_x.len() != self.state_dim {
                    return Err(SaltationError::InvalidDimension {
                        field: "guard_x",
                        expected: self.state_dim,
                        actual: self.guard_x.len(),
                    });
                }
                if self.reset_t.len() != self.state_dim {
                    return Err(SaltationError::InvalidDimension {
                        field: "reset_t",
                        expected: self.state_dim,
                        actual: self.reset_t.len(),
                    });
                }
                if self.guard_p.len() != self.param_dim {
                    return Err(SaltationError::InvalidDimension {
                        field: "guard_p",
                        expected: self.param_dim,
                        actual: self.guard_p.len(),
                    });
                }
                if self.convention == ResetTimeConvention::Continuing
                    && self.f_plus.len() != self.state_dim
                {
                    return Err(SaltationError::InvalidDimension {
                        field: "f_plus",
                        expected: self.state_dim,
                        actual: self.f_plus.len(),
                    });
                }
                check_finite(&self.f_minus, "f_minus")?;
                check_finite(&self.guard_x, "guard_x")?;
                check_finite(&self.reset_t, "reset_t")?;
                check_finite(&self.guard_p, "guard_p")?;
                if self.convention == ResetTimeConvention::Continuing {
                    check_finite(&self.f_plus, "f_plus")?;
                }
                let recomputed = self.guard_t + dot(&self.guard_x, &self.f_minus);
                let scale = 1.0 + recomputed.abs().max(crossing_speed.abs());
                if !crossing_speed.is_finite()
                    || !crossing_speed_floor.is_finite()
                    || *crossing_speed_floor < 0.0
                    || !recomputed.is_finite()
                    || recomputed.abs() <= *crossing_speed_floor
                    || crossing_speed.abs() <= *crossing_speed_floor
                    || (recomputed - *crossing_speed).abs() > 1.0e-12 * scale
                {
                    return Err(SaltationError::NoClaimGeneralizedRequired {
                        segment_index,
                        event_id: self.event_id,
                        kind: EventTransitionKind::Grazing,
                        reason: format!(
                            "crossing speed precondition failed (stored={crossing_speed}, recomputed={recomputed}, floor={crossing_speed_floor})"
                        ),
                    });
                }
                Ok(recomputed)
            }
            DerivativeApplicability::GeneralizedNoClaim { kind, reason }
            | DerivativeApplicability::SetValuedBounded { kind, reason, .. } => {
                Err(SaltationError::NoClaimGeneralizedRequired {
                    segment_index,
                    event_id: self.event_id,
                    kind: *kind,
                    reason: reason.clone(),
                })
            }
        }
    }
}

/// Output of one forward saltation JVP across a regular isolated event.
#[derive(Clone, Debug, PartialEq)]
pub struct SaltationJvpOutput {
    /// Post-event state tangent `S_+` (length `state_dim`).
    pub delta_x_plus: Vec<f64>,
    /// Event-time directional derivative `dt*`.
    pub delta_event_time: f64,
    /// Certified total guard crossing speed `g_t + g_x . f_-`.
    pub crossing_speed: f64,
}

/// Output of one reverse saltation VJP across a regular isolated event.
#[derive(Clone, Debug, PartialEq)]
pub struct SaltationVjpOutput {
    /// Pre-event state cotangent `lambda_-` (length `state_dim`).
    pub lambda_minus: Vec<f64>,
    /// Parameter gradient contribution from this event (length `param_dim`).
    pub grad_p: Vec<f64>,
    /// Effective event-time sensitivity multiplier `alpha_t / d`.
    pub event_time_multiplier: f64,
}

/// Matrix-free forward JVP across one regular isolated event transition.
///
/// `reset_jvp(delta_x_at_event, delta_p, out)` computes
/// `R_x * delta_x_at_event + R_p * delta_p` into `out` (length `state_dim`).
pub fn saltation_jvp<F>(
    transition: &SaltationTransition,
    delta_x_minus: &[f64],
    delta_p: &[f64],
    mut reset_jvp: F,
) -> Result<SaltationJvpOutput, SaltationError>
where
    F: FnMut(&[f64], &[f64], &mut [f64]) -> Result<(), String>,
{
    let d = transition.require_smooth(0)?;
    let n = transition.state_dim;
    let p = transition.param_dim;
    if delta_x_minus.len() != n {
        return Err(SaltationError::InvalidDimension {
            field: "delta_x_minus",
            expected: n,
            actual: delta_x_minus.len(),
        });
    }
    if delta_p.len() != p {
        return Err(SaltationError::InvalidDimension {
            field: "delta_p",
            expected: p,
            actual: delta_p.len(),
        });
    }
    check_finite(delta_x_minus, "delta_x_minus")?;
    check_finite(delta_p, "delta_p")?;

    let num = dot(&transition.guard_x, delta_x_minus) + dot(&transition.guard_p, delta_p);
    let dt = -num / d;
    if !dt.is_finite() {
        return Err(SaltationError::NonFiniteInput {
            field: "delta_event_time",
        });
    }

    let mut dx_at_event = vec![0.0; n];
    for i in 0..n {
        dx_at_event[i] = delta_x_minus[i] + transition.f_minus[i] * dt;
    }
    check_finite(&dx_at_event, "dx_at_event")?;

    let mut out = vec![f64::NAN; n];
    reset_jvp(&dx_at_event, delta_p, &mut out).map_err(|detail| SaltationError::CallbackFailed {
        context: "reset_jvp",
        detail,
    })?;
    check_finite(&out, "reset_jvp_out")?;

    for i in 0..n {
        let mut v = out[i] + transition.reset_t[i] * dt;
        if transition.convention == ResetTimeConvention::Continuing {
            v -= transition.f_plus[i] * dt;
        }
        if !v.is_finite() {
            return Err(SaltationError::NonFiniteInput {
                field: "delta_x_plus",
            });
        }
        out[i] = v;
    }

    Ok(SaltationJvpOutput {
        delta_x_plus: out,
        delta_event_time: dt,
        crossing_speed: d,
    })
}

/// Matrix-free reverse VJP (adjoint saltation) across one regular isolated event.
///
/// `reset_vjp(lambda_plus, out_mu_x, out_mu_p)` computes
/// `out_mu_x = R_x^T * lambda_plus` and `out_mu_p = R_p^T * lambda_plus`.
///
/// Exact adjoint identity:
/// `dot(lambda_plus, jvp.delta_x_plus) + lambda_event_time * jvp.delta_event_time`
/// `== dot(vjp.lambda_minus, delta_x_minus) + dot(vjp.grad_p, delta_p)`.
pub fn saltation_vjp<F>(
    transition: &SaltationTransition,
    lambda_plus: &[f64],
    lambda_event_time: f64,
    mut reset_vjp: F,
) -> Result<SaltationVjpOutput, SaltationError>
where
    F: FnMut(&[f64], &mut [f64], &mut [f64]) -> Result<(), String>,
{
    saltation_vjp_indexed(0, transition, lambda_plus, lambda_event_time, &mut reset_vjp)
}

fn saltation_vjp_indexed<F>(
    segment_index: usize,
    transition: &SaltationTransition,
    lambda_plus: &[f64],
    lambda_event_time: f64,
    reset_vjp: &mut F,
) -> Result<SaltationVjpOutput, SaltationError>
where
    F: FnMut(&[f64], &mut [f64], &mut [f64]) -> Result<(), String>,
{
    let d = transition.require_smooth(segment_index)?;
    let n = transition.state_dim;
    let p = transition.param_dim;
    if lambda_plus.len() != n {
        return Err(SaltationError::InvalidDimension {
            field: "lambda_plus",
            expected: n,
            actual: lambda_plus.len(),
        });
    }
    if !lambda_event_time.is_finite() {
        return Err(SaltationError::NonFiniteInput {
            field: "lambda_event_time",
        });
    }
    check_finite(lambda_plus, "lambda_plus")?;

    let mut mu_x = vec![f64::NAN; n];
    let mut mu_p = vec![f64::NAN; p];
    reset_vjp(lambda_plus, &mut mu_x, &mut mu_p).map_err(|detail| {
        SaltationError::CallbackFailed {
            context: "reset_vjp",
            detail,
        }
    })?;
    check_finite(&mu_x, "reset_vjp_mu_x")?;
    check_finite(&mu_p, "reset_vjp_mu_p")?;

    let mut alpha_t = lambda_event_time
        + dot(&mu_x, &transition.f_minus)
        + dot(lambda_plus, &transition.reset_t);
    if transition.convention == ResetTimeConvention::Continuing {
        alpha_t -= dot(lambda_plus, &transition.f_plus);
    }
    let scale = alpha_t / d;
    if !scale.is_finite() {
        return Err(SaltationError::NonFiniteInput {
            field: "event_time_multiplier",
        });
    }

    let mut lambda_minus = vec![0.0; n];
    for i in 0..n {
        let v = mu_x[i] - scale * transition.guard_x[i];
        if !v.is_finite() {
            return Err(SaltationError::NonFiniteInput {
                field: "lambda_minus",
            });
        }
        lambda_minus[i] = v;
    }
    let mut grad_p = vec![0.0; p];
    for j in 0..p {
        let v = mu_p[j] - scale * transition.guard_p[j];
        if !v.is_finite() {
            return Err(SaltationError::NonFiniteInput { field: "grad_p" });
        }
        grad_p[j] = v;
    }

    Ok(SaltationVjpOutput {
        lambda_minus,
        grad_p,
        event_time_multiplier: scale,
    })
}

/// Assemble the dense `n x n` state saltation matrix
/// `S_x = R_x - ((R_x f_- + R_t - f_+) g_x^T) / (g_t + g_x^T f_-)`
/// in row-major order (for monodromy / Floquet / small-state sensitivity work).
///
/// `reset_jacobian_row_major` has length `n * n`. For `Terminal` resets, `- f_+`
/// is omitted.
pub fn saltation_state_matrix(
    transition: &SaltationTransition,
    reset_jacobian_row_major: &[f64],
) -> Result<Vec<f64>, SaltationError> {
    let d = transition.require_smooth(0)?;
    let n = transition.state_dim;
    let expected = n.checked_mul(n).ok_or(SaltationError::InvalidDimension {
        field: "reset_jacobian_row_major",
        expected: usize::MAX,
        actual: reset_jacobian_row_major.len(),
    })?;
    if reset_jacobian_row_major.len() != expected {
        return Err(SaltationError::InvalidDimension {
            field: "reset_jacobian_row_major",
            expected,
            actual: reset_jacobian_row_major.len(),
        });
    }
    check_finite(reset_jacobian_row_major, "reset_jacobian_row_major")?;

    // v_jump = R_x f_- + R_t (- f_+ if Continuing)
    let mut v_jump = vec![0.0; n];
    for i in 0..n {
        let mut rx_fm = 0.0;
        for j in 0..n {
            rx_fm += reset_jacobian_row_major[i * n + j] * transition.f_minus[j];
        }
        let mut vj = rx_fm + transition.reset_t[i];
        if transition.convention == ResetTimeConvention::Continuing {
            vj -= transition.f_plus[i];
        }
        v_jump[i] = vj;
    }

    let mut out = vec![0.0; expected];
    for i in 0..n {
        let vi_over_d = v_jump[i] / d;
        if !vi_over_d.is_finite() {
            return Err(SaltationError::NonFiniteInput {
                field: "saltation_state_matrix",
            });
        }
        for j in 0..n {
            let val = reset_jacobian_row_major[i * n + j] - vi_over_d * transition.guard_x[j];
            if !val.is_finite() {
                return Err(SaltationError::NonFiniteInput {
                    field: "saltation_state_matrix",
                });
            }
            out[i * n + j] = val;
        }
    }
    Ok(out)
}

/// One segment in a solver-agnostic primal hybrid execution schedule.
#[derive(Clone, Debug, PartialEq)]
pub enum HybridPrimalSegment {
    /// A smooth continuous integration step `[t_start, t_end]`.
    SmoothStep {
        /// Stable caller-assigned step index for matching checkpoints/VJPs.
        step_id: usize,
        /// Step start time.
        t_start: f64,
        /// Step end time.
        t_end: f64,
        /// State dimension.
        state_dim: usize,
        /// Parameter dimension.
        param_dim: usize,
    },
    /// A discrete event transition at `event_time`.
    Event(SaltationTransition),
}

/// Ordered primal schedule recorded beside a hybrid integration for reverse
/// adjoint composition (consumed by `fs-adjoint` without depending on `fs-time`).
#[derive(Clone, Debug, PartialEq)]
pub struct HybridAdjointSchedule {
    state_dim: usize,
    param_dim: usize,
    segments: Vec<HybridPrimalSegment>,
}

impl HybridAdjointSchedule {
    /// Create an empty schedule for states of dimension `state_dim` and
    /// parameters of dimension `param_dim`.
    pub fn new(state_dim: usize, param_dim: usize) -> Result<Self, SaltationError> {
        if state_dim == 0 {
            return Err(SaltationError::InvalidDimension {
                field: "state_dim",
                expected: 1,
                actual: 0,
            });
        }
        Ok(Self {
            state_dim,
            param_dim,
            segments: Vec::new(),
        })
    }

    /// Record a smooth continuous step `[t_start, t_end]` in chronological order.
    pub fn push_smooth_step(
        &mut self,
        step_id: usize,
        t_start: f64,
        t_end: f64,
    ) -> Result<(), SaltationError> {
        if !(t_start.is_finite() && t_end.is_finite() && t_end >= t_start) {
            return Err(SaltationError::NonFiniteInput {
                field: "step_interval",
            });
        }
        self.segments.push(HybridPrimalSegment::SmoothStep {
            step_id,
            t_start,
            t_end,
            state_dim: self.state_dim,
            param_dim: self.param_dim,
        });
        Ok(())
    }

    /// Record a discrete event transition (smooth or non-smooth).
    pub fn push_event(&mut self, transition: SaltationTransition) -> Result<(), SaltationError> {
        if transition.state_dim != self.state_dim {
            return Err(SaltationError::InvalidDimension {
                field: "transition.state_dim",
                expected: self.state_dim,
                actual: transition.state_dim,
            });
        }
        if transition.param_dim != self.param_dim {
            return Err(SaltationError::InvalidDimension {
                field: "transition.param_dim",
                expected: self.param_dim,
                actual: transition.param_dim,
            });
        }
        self.segments.push(HybridPrimalSegment::Event(transition));
        Ok(())
    }

    /// Recorded segments in chronological order.
    #[must_use]
    pub fn segments(&self) -> &[HybridPrimalSegment] {
        &self.segments
    }

    /// State dimension.
    #[must_use]
    pub const fn state_dim(&self) -> usize {
        self.state_dim
    }

    /// Parameter dimension.
    #[must_use]
    pub const fn param_dim(&self) -> usize {
        self.param_dim
    }

    /// True iff every event transition in the schedule is certified smooth.
    #[must_use]
    pub fn all_events_smooth(&self) -> bool {
        self.segments.iter().all(|seg| match seg {
            HybridPrimalSegment::SmoothStep { .. } => true,
            HybridPrimalSegment::Event(tr) => tr.is_smooth(),
        })
    }
}

/// Solver-agnostic VJP protocol implemented by a primal integrator or adjoint
/// composition layer.
pub trait HybridAdjointCallbacks {
    /// Pull `lambda_after` backward across smooth step `step_id`, writing the
    /// pre-step cotangent into `out_lambda_before` and this step's parameter
    /// gradient contribution into `out_grad_p`.
    fn smooth_step_vjp(
        &mut self,
        step_id: usize,
        lambda_after: &[f64],
        out_lambda_before: &mut [f64],
        out_grad_p: &mut [f64],
    ) -> Result<(), String>;

    /// Pull `lambda_plus` backward across the reset map of `event_id`, writing
    /// `R_x^T * lambda_plus` into `out_mu_x` and `R_p^T * lambda_plus` into `out_mu_p`.
    fn reset_vjp(
        &mut self,
        event_id: u64,
        lambda_plus: &[f64],
        out_mu_x: &mut [f64],
        out_mu_p: &mut [f64],
    ) -> Result<(), String>;

    /// Direct objective cotangent `dJ/dt*` with respect to `event_id`'s event
    /// time (defaults to `0.0` when the objective depends only on terminal state).
    fn event_time_cotangent(&self, _event_id: u64) -> f64 {
        0.0
    }
}

/// Result of a complete reverse hybrid adjoint sweep.
#[derive(Clone, Debug, PartialEq)]
pub struct HybridReverseSweepOutput {
    /// Cotangent with respect to initial state `x(t_0)`.
    pub lambda_initial: Vec<f64>,
    /// Accumulated total parameter gradient `dJ/dp`.
    pub grad_p: Vec<f64>,
    /// Number of smooth steps pulled back.
    pub smooth_steps_reversed: usize,
    /// Number of regular isolated events pulled back through saltation.
    pub events_reversed: usize,
}

/// Pull a terminal state cotangent backward through an entire
/// [`HybridAdjointSchedule`], composing smooth-step VJPs and exact saltation VJPs.
///
/// Fails closed with [`SaltationError::NoClaimGeneralizedRequired`] if any event
/// in the schedule is non-smooth (grazing, simultaneous, active-set, Zeno, or
/// unresolved), publishing zero partial gradient.
pub fn reverse_hybrid_sweep<C, Cancel>(
    schedule: &HybridAdjointSchedule,
    terminal_cotangent: &[f64],
    callbacks: &mut C,
    mut is_cancelled: Cancel,
) -> Result<HybridReverseSweepOutput, SaltationError>
where
    C: HybridAdjointCallbacks,
    Cancel: FnMut() -> bool,
{
    let n = schedule.state_dim;
    let p = schedule.param_dim;
    if terminal_cotangent.len() != n {
        return Err(SaltationError::InvalidDimension {
            field: "terminal_cotangent",
            expected: n,
            actual: terminal_cotangent.len(),
        });
    }
    check_finite(terminal_cotangent, "terminal_cotangent")?;

    // Preflight all event transitions so a non-smooth event refuses immediately
    // before doing wasted backward work or mutating state.
    for (idx, seg) in schedule.segments.iter().enumerate() {
        if let HybridPrimalSegment::Event(tr) = seg {
            let _ = tr.require_smooth(idx)?;
        }
    }

    let mut lambda = terminal_cotangent.to_vec();
    let mut grad_p = vec![0.0; p];
    let mut next_lambda = vec![0.0; n];
    let mut step_grad_p = vec![0.0; p];
    let mut smooth_steps_reversed = 0usize;
    let mut events_reversed = 0usize;

    for (idx, seg) in schedule.segments.iter().enumerate().rev() {
        if is_cancelled() {
            return Err(SaltationError::Cancelled);
        }
        match seg {
            HybridPrimalSegment::SmoothStep { step_id, .. } => {
                next_lambda.fill(f64::NAN);
                step_grad_p.fill(f64::NAN);
                callbacks
                    .smooth_step_vjp(*step_id, &lambda, &mut next_lambda, &mut step_grad_p)
                    .map_err(|detail| SaltationError::CallbackFailed {
                        context: "smooth_step_vjp",
                        detail,
                    })?;
                check_finite(&next_lambda, "smooth_step_vjp_lambda")?;
                check_finite(&step_grad_p, "smooth_step_vjp_grad_p")?;
                lambda.copy_from_slice(&next_lambda);
                for j in 0..p {
                    grad_p[j] += step_grad_p[j];
                    if !grad_p[j].is_finite() {
                        return Err(SaltationError::NonFiniteInput { field: "grad_p" });
                    }
                }
                smooth_steps_reversed += 1;
            }
            HybridPrimalSegment::Event(tr) => {
                let lt = callbacks.event_time_cotangent(tr.event_id);
                let out = saltation_vjp_indexed(idx, tr, &lambda, lt, &mut |lp, mx, mp| {
                    callbacks.reset_vjp(tr.event_id, lp, mx, mp)
                })?;
                lambda = out.lambda_minus;
                for j in 0..p {
                    grad_p[j] += out.grad_p[j];
                    if !grad_p[j].is_finite() {
                        return Err(SaltationError::NonFiniteInput { field: "grad_p" });
                    }
                }
                events_reversed += 1;
            }
        }
    }

    Ok(HybridReverseSweepOutput {
        lambda_initial: lambda,
        grad_p,
        smooth_steps_reversed,
        events_reversed,
    })
}

fn check_finite(values: &[f64], field: &'static str) -> Result<(), SaltationError> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(SaltationError::NonFiniteInput { field })
    }
}

/// Deterministic scalar dot product (no `.mul_add` for cross-ISA parity).
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (x, y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}
