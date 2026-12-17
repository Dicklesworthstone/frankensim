//! Hybrid adjoint composition, operator-family VJP registry, and merge-blocking
//! gradient evidence gates over L1 `fs-ad::saltation` protocols
//! (bead `frankensim-ext-adjoint-composition-easb`).
//!
//! ## Layering Contract
//!
//! `fs-adjoint` lives in **Layer L3 (FLUX)** and NEVER depends on `fs-time` or
//! higher domain crates. Primal integrators emit solver-agnostic L1
//! [`HybridAdjointSchedule`] records via `fs-ad::saltation`; this module
//! composes recorded step VJPs + saltation jumps, enforces operator-family VJP
//! completeness lints, and pairs every smooth gradient claim with an
//! independent finite-difference evidence gate.
//!
//! ## Honest Non-Smooth Boundary (Doctrine D8)
//!
//! Every solver claiming differentiability either registers verified VJPs for
//! every operator in its path and passes regular-regime saltation + FD gates,
//! or declares an explicit non-smooth excuse and derivative-free / generalized
//! fallback — never a silent zero gradient.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;

use fs_ad::saltation::{
    DerivativeApplicability, EventTransitionKind, HybridAdjointCallbacks, HybridAdjointSchedule,
    HybridPrimalSegment, SaltationError, reverse_hybrid_sweep,
};
use fs_blake3::ContentHash;
use fs_exec::Cx;

use crate::verify::{GradientVerdict, verify_gradient};

/// Explicit fallback path recommended when smooth classical adjoints are refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DerivativeFreeFallback {
    /// Generalized Clarke/Bouligand set-valued sensitivity or directional subgradient.
    GeneralizedSetValued,
    /// Derivative-free optimization / finite-difference / surrogate search.
    DerivativeFreeSearch,
    /// Explicitly split domain / isolate smooth sub-regimes before differentiating.
    SplitSmoothRegimes,
}

/// Typed errors for adjoint composition, VJP registry linting, and evidence gates.
#[derive(Clone, Debug, PartialEq)]
pub enum AdjointCompositionError {
    /// Invalid input dimensions, non-finite values, or bad tolerances.
    InvalidInput {
        /// Field name.
        field: &'static str,
        /// Human-readable reason.
        detail: String,
    },
    /// Registry completeness lint failed: a solver claimed differentiability
    /// for an operator with no registered VJP or an explicitly non-smooth op.
    RegistryIncomplete {
        /// Offending operator name.
        operator: String,
        /// Concrete diagnostic reason.
        reason: String,
    },
    /// Underlying L1 saltation / VJP callback error.
    Saltation(SaltationError),
    /// Cooperative cancellation requested via [`Cx`].
    Cancelled,
}

impl fmt::Display for AdjointCompositionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "adjoint composition error: {self:?}")
    }
}

impl std::error::Error for AdjointCompositionError {}

impl From<SaltationError> for AdjointCompositionError {
    fn from(err: SaltationError) -> Self {
        match err {
            SaltationError::Cancelled => Self::Cancelled,
            other => Self::Saltation(other),
        }
    }
}

/// One deterministic regularity-check audit entry logged by the gradient gate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegularityAuditRow {
    /// Subject checked (e.g. `"event:101"`, `"operator:weighted_hodge_star"`).
    pub subject: String,
    /// Whether this check passed smooth regularity requirements.
    pub smooth_admitted: bool,
    /// Human-readable regularity note or refusal excuse.
    pub note: String,
}

/// Outcome of composing a hybrid adjoint sweep over [`HybridAdjointSchedule`].
#[derive(Clone, Debug, PartialEq)]
pub enum HybridAdjointOutcome {
    /// All recorded events were regular isolated transverse crossings; exact
    /// reverse-mode state and parameter gradients were composed.
    SmoothComposed {
        /// Cotangent with respect to initial state `x(t_0)`.
        lambda_initial: Vec<f64>,
        /// Composed total parameter gradient `dJ/dp`.
        grad_p: Vec<f64>,
        /// Number of smooth continuous steps pulled back.
        smooth_steps_reversed: usize,
        /// Number of regular isolated events pulled back through saltation.
        events_reversed: usize,
        /// Primal checkpoint / trajectory ancestry digest bound to this sweep.
        primal_ancestry: ContentHash,
        /// Audit log of all regularity checks consulted.
        regularity_checks: Vec<RegularityAuditRow>,
        /// Deterministic BLAKE3 digest of the composed gradient receipt.
        digest: ContentHash,
    },
    /// Smooth adjoint was refused because one or more recorded events are
    /// non-smooth (grazing, simultaneous, active-set, Zeno, or unresolved).
    /// Zero partial or fictitious gradient is published.
    RefusedNonSmooth {
        /// Segment index of the first non-smooth event.
        segment_index: usize,
        /// Event identifier.
        event_id: u64,
        /// Concrete non-smooth classification.
        kind: EventTransitionKind,
        /// Exact excuse explaining why smooth differentiation does not apply.
        excuse: String,
        /// Recommended generalized or derivative-free fallback.
        recommended_fallback: DerivativeFreeFallback,
        /// Primal ancestry digest.
        primal_ancestry: ContentHash,
        /// Audit log of all regularity checks consulted.
        regularity_checks: Vec<RegularityAuditRow>,
        /// Deterministic BLAKE3 digest of the refusal record.
        digest: ContentHash,
    },
}

/// Compose reverse-mode adjoints across a solver-agnostic L1
/// [`HybridAdjointSchedule`], binding primal checkpoint ancestry and emitting
/// structured regularity audit logs.
///
/// - Regular isolated events compose exact step VJPs + saltation jumps.
/// - Non-smooth events (grazing, simultaneous, active-set, Zeno, unresolved)
///   return [`HybridAdjointOutcome::RefusedNonSmooth`] cleanly with zero
///   fictitious gradient and an explicit fallback recommendation.
/// - Cancellation propagates immediately as [`AdjointCompositionError::Cancelled`].
pub fn compose_hybrid_adjoint<C>(
    cx: &Cx<'_>,
    schedule: &HybridAdjointSchedule,
    terminal_cotangent: &[f64],
    primal_ancestry: ContentHash,
    callbacks: &mut C,
) -> Result<HybridAdjointOutcome, AdjointCompositionError>
where
    C: HybridAdjointCallbacks,
{
    cx.checkpoint()
        .map_err(|_| AdjointCompositionError::Cancelled)?;

    if terminal_cotangent.len() != schedule.state_dim() {
        return Err(AdjointCompositionError::InvalidInput {
            field: "terminal_cotangent",
            detail: format!(
                "length {} != schedule state_dim {}",
                terminal_cotangent.len(),
                schedule.state_dim()
            ),
        });
    }
    if !terminal_cotangent.iter().all(|v| v.is_finite()) {
        return Err(AdjointCompositionError::InvalidInput {
            field: "terminal_cotangent",
            detail: "must be finite".to_owned(),
        });
    }

    let mut regularity_checks = Vec::new();
    let mut first_nonsmooth: Option<(usize, u64, EventTransitionKind, String)> = None;

    for (idx, seg) in schedule.segments().iter().enumerate() {
        if cx.is_cancel_requested() {
            return Err(AdjointCompositionError::Cancelled);
        }
        if let HybridPrimalSegment::Event(tr) = seg {
            match &tr.applicability {
                DerivativeApplicability::SmoothVerified {
                    crossing_speed,
                    crossing_speed_floor,
                } => {
                    if tr.is_smooth() {
                        regularity_checks.push(RegularityAuditRow {
                            subject: format!("event:{}:seg:{idx}", tr.event_id),
                            smooth_admitted: true,
                            note: format!(
                                "isolated transverse crossing |d|={:.3e} > floor={:.3e}",
                                crossing_speed.abs(),
                                crossing_speed_floor
                            ),
                        });
                    } else {
                        let reason = "smooth saltation precondition failed (inconsistent or singular crossing speed)".to_owned();
                        regularity_checks.push(RegularityAuditRow {
                            subject: format!("event:{}:seg:{idx}", tr.event_id),
                            smooth_admitted: false,
                            note: format!("{:?}: {reason}", EventTransitionKind::Grazing),
                        });
                        if first_nonsmooth.is_none() {
                            first_nonsmooth = Some((
                                idx,
                                tr.event_id,
                                EventTransitionKind::Grazing,
                                reason,
                            ));
                        }
                    }
                }
                DerivativeApplicability::GeneralizedNoClaim { kind, reason }
                | DerivativeApplicability::SetValuedBounded { kind, reason, .. } => {
                    regularity_checks.push(RegularityAuditRow {
                        subject: format!("event:{}:seg:{idx}", tr.event_id),
                        smooth_admitted: false,
                        note: format!("{kind:?}: {reason}"),
                    });
                    if first_nonsmooth.is_none() {
                        first_nonsmooth = Some((idx, tr.event_id, *kind, reason.clone()));
                    }
                }
            }
        }
    }

    if let Some((segment_index, event_id, kind, excuse)) = first_nonsmooth {
        let recommended_fallback = match kind {
            EventTransitionKind::Grazing | EventTransitionKind::ActiveSetSwitch => {
                DerivativeFreeFallback::GeneralizedSetValued
            }
            EventTransitionKind::Simultaneous | EventTransitionKind::UnresolvedGuard => {
                DerivativeFreeFallback::SplitSmoothRegimes
            }
            EventTransitionKind::ZenoAccumulation | EventTransitionKind::RegularIsolated => {
                DerivativeFreeFallback::DerivativeFreeSearch
            }
        };
        let digest = digest_refusal(primal_ancestry, segment_index, event_id, kind, &excuse);
        return Ok(HybridAdjointOutcome::RefusedNonSmooth {
            segment_index,
            event_id,
            kind,
            excuse,
            recommended_fallback,
            primal_ancestry,
            regularity_checks,
            digest,
        });
    }

    let rev = reverse_hybrid_sweep(schedule, terminal_cotangent, callbacks, || {
        cx.is_cancel_requested()
    })?;
    cx.checkpoint()
        .map_err(|_| AdjointCompositionError::Cancelled)?;

    let digest = digest_smooth_composed(
        primal_ancestry,
        &rev.lambda_initial,
        &rev.grad_p,
        rev.smooth_steps_reversed,
        rev.events_reversed,
    );
    Ok(HybridAdjointOutcome::SmoothComposed {
        lambda_initial: rev.lambda_initial,
        grad_p: rev.grad_p,
        smooth_steps_reversed: rev.smooth_steps_reversed,
        events_reversed: rev.events_reversed,
        primal_ancestry,
        regularity_checks,
        digest,
    })
}

// ---------------------------------------------------------------------------
// Operator-Family VJP Primitives & Completeness Registry (easb clause 3)
// ---------------------------------------------------------------------------

/// Differentiability scope explicitly declared for an operator family in the
/// VJP registry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OperatorVjpStatus {
    /// Exact linear/smooth VJP registered for the listed differentiable inputs;
    /// `non_free_exclusions` explicitly names any inputs (e.g. mesh motion,
    /// nonlinear material law, or time step) that do NOT differentiate for free
    /// and must be registered separately.
    RegisteredLinearExact {
        /// Input slots covered by the exact VJP.
        differentiable_inputs: Vec<&'static str>,
        /// Input slots explicitly excluded (not differentiated for free).
        non_free_exclusions: Vec<&'static str>,
    },
    /// Explicitly registered as non-differentiable with an honest excuse and
    /// fallback lane (Doctrine D8).
    UnsupportedNonSmooth {
        /// Human-readable excuse.
        excuse: &'static str,
        /// Recommended fallback.
        fallback: DerivativeFreeFallback,
    },
}

/// Canonical operator-family VJP registry supporting completeness linting.
#[derive(Clone, Debug, Default)]
pub struct OperatorFamilyRegistry {
    entries: BTreeMap<String, OperatorVjpStatus>,
}

impl OperatorFamilyRegistry {
    /// Empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registry pre-populated with the standard E2 linear operator families:
    /// - `"weighted_hodge_star"` (linear in state & linear in diagonal weights),
    /// - `"winding_pairing"` (linear in state on fixed mesh; mesh motion,
    ///   nonlinear material parameters, and time differentiation explicitly excluded),
    /// - `"transfer_operator"` (linear prolongation/restriction/projection on fixed maps).
    #[must_use]
    pub fn with_e2_defaults() -> Self {
        let mut reg = Self::new();
        reg.register(
            "weighted_hodge_star",
            OperatorVjpStatus::RegisteredLinearExact {
                differentiable_inputs: vec!["state", "weights"],
                non_free_exclusions: vec!["mesh_topology_change"],
            },
        );
        reg.register(
            "winding_pairing",
            OperatorVjpStatus::RegisteredLinearExact {
                differentiable_inputs: vec!["state_cochain"],
                non_free_exclusions: vec![
                    "geometry_motion",
                    "nonlinear_material",
                    "time_differentiation",
                ],
            },
        );
        reg.register(
            "transfer_operator",
            OperatorVjpStatus::RegisteredLinearExact {
                differentiable_inputs: vec!["source_field"],
                non_free_exclusions: vec!["remesh_topology_change"],
            },
        );
        reg
    }

    /// Register or update an operator family entry.
    pub fn register(&mut self, name: impl Into<String>, status: OperatorVjpStatus) {
        self.entries.insert(name.into(), status);
    }

    /// Look up an operator family entry.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&OperatorVjpStatus> {
        self.entries.get(name)
    }

    /// Registry completeness lint (easb): a solver claiming differentiability
    /// over `claimed_operators` MUST have a `RegisteredLinearExact` (or smooth)
    /// VJP for every operator AND must not claim an input explicitly listed in
    /// `non_free_exclusions` without separate registration.
    pub fn lint_differentiability_claim(
        &self,
        claimed_operators: &[(&str, &str)],
    ) -> Result<Vec<RegularityAuditRow>, AdjointCompositionError> {
        if claimed_operators.is_empty() {
            return Err(AdjointCompositionError::InvalidInput {
                field: "claimed_operators",
                detail: "differentiability claim must declare at least one operator".to_owned(),
            });
        }
        let mut audit = Vec::with_capacity(claimed_operators.len());
        for &(op_name, claimed_input) in claimed_operators {
            match self.entries.get(op_name) {
                None => {
                    return Err(AdjointCompositionError::RegistryIncomplete {
                        operator: op_name.to_owned(),
                        reason: format!(
                            "operator `{op_name}` has no registered VJP entry (solver cannot claim differentiability without registered VJPs)"
                        ),
                    });
                }
                Some(OperatorVjpStatus::UnsupportedNonSmooth { excuse, fallback }) => {
                    return Err(AdjointCompositionError::RegistryIncomplete {
                        operator: op_name.to_owned(),
                        reason: format!(
                            "operator `{op_name}` is declared non-smooth ({excuse}); use fallback {fallback:?}"
                        ),
                    });
                }
                Some(OperatorVjpStatus::RegisteredLinearExact {
                    differentiable_inputs,
                    non_free_exclusions,
                }) => {
                    if non_free_exclusions.contains(&claimed_input) {
                        return Err(AdjointCompositionError::RegistryIncomplete {
                            operator: op_name.to_owned(),
                            reason: format!(
                                "input `{claimed_input}` of `{op_name}` is explicitly excluded from free linear VJP ({non_free_exclusions:?}) and requires separate derivative registration"
                            ),
                        });
                    }
                    if !differentiable_inputs.contains(&claimed_input) {
                        return Err(AdjointCompositionError::RegistryIncomplete {
                            operator: op_name.to_owned(),
                            reason: format!(
                                "input `{claimed_input}` is not in registered differentiable inputs {differentiable_inputs:?} of `{op_name}`"
                            ),
                        });
                    }
                    audit.push(RegularityAuditRow {
                        subject: format!("operator:{op_name}:{claimed_input}"),
                        smooth_admitted: true,
                        note: "registered exact VJP verified by completeness lint".to_owned(),
                    });
                }
            }
        }
        Ok(audit)
    }
}

/// Exact VJP for a diagonal/weighted Hodge star `y_i = w_i * x_i`.
///
/// Returns `(bar_x, bar_weights)` where `bar_x_i = w_i * bar_y_i` and
/// `bar_weights_i = x_i * bar_y_i`.
pub fn weighted_hodge_star_vjp(
    weights: &[f64],
    primal_x: &[f64],
    bar_y: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), AdjointCompositionError> {
    let n = weights.len();
    if n == 0 || primal_x.len() != n || bar_y.len() != n {
        return Err(AdjointCompositionError::InvalidInput {
            field: "weighted_hodge_star_vjp",
            detail: format!(
                "non-empty matching lengths required (w={n}, x={}, bar_y={})",
                primal_x.len(),
                bar_y.len()
            ),
        });
    }
    if !weights
        .iter()
        .chain(primal_x.iter())
        .chain(bar_y.iter())
        .all(|v| v.is_finite())
    {
        return Err(AdjointCompositionError::InvalidInput {
            field: "weighted_hodge_star_vjp",
            detail: "inputs must be finite".to_owned(),
        });
    }
    let mut bar_x = Vec::with_capacity(n);
    let mut bar_w = Vec::with_capacity(n);
    for i in 0..n {
        let bx = weights[i] * bar_y[i];
        let bw = primal_x[i] * bar_y[i];
        if !(bx.is_finite() && bw.is_finite()) {
            return Err(AdjointCompositionError::InvalidInput {
                field: "weighted_hodge_star_vjp",
                detail: "overflowed to non-finite cotangent".to_owned(),
            });
        }
        bar_x.push(bx);
        bar_w.push(bw);
    }
    Ok((bar_x, bar_w))
}

/// Exact VJP for a fixed-mesh linear sparse operator `y = A * x` (covering
/// both fixed-mesh `winding_pairing` and linear `transfer_operator`
/// prolongation/restriction maps given as CSR/COO triplets `(row, col, val)`).
///
/// Computes `bar_x = A^T * bar_y`. Geometry motion, nonlinear material laws,
/// and remesh topology changes are NOT differentiated by this fixed-mesh map.
pub fn sparse_linear_operator_vjp(
    rows: usize,
    cols: usize,
    triplets: &[(usize, usize, f64)],
    bar_y: &[f64],
) -> Result<Vec<f64>, AdjointCompositionError> {
    if rows == 0 || cols == 0 || bar_y.len() != rows {
        return Err(AdjointCompositionError::InvalidInput {
            field: "sparse_linear_operator_vjp",
            detail: format!(
                "invalid dimensions rows={rows} cols={cols} bar_y={}",
                bar_y.len()
            ),
        });
    }
    if !bar_y.iter().all(|v| v.is_finite()) {
        return Err(AdjointCompositionError::InvalidInput {
            field: "bar_y",
            detail: "must be finite".to_owned(),
        });
    }
    let mut bar_x = vec![0.0; cols];
    for &(r, c, val) in triplets {
        if r >= rows || c >= cols || !val.is_finite() {
            return Err(AdjointCompositionError::InvalidInput {
                field: "triplets",
                detail: format!("invalid triplet ({r}, {c}, {val}) for {rows}x{cols} operator"),
            });
        }
        bar_x[c] += val * bar_y[r];
        if !bar_x[c].is_finite() {
            return Err(AdjointCompositionError::InvalidInput {
                field: "bar_x",
                detail: "overflowed to non-finite cotangent".to_owned(),
            });
        }
    }
    Ok(bar_x)
}

// ---------------------------------------------------------------------------
// Merge-Blocking Gradient Evidence Gate (easb clause 4)
// ---------------------------------------------------------------------------

/// Structured merge-blocking receipt emitted by [`run_gradient_evidence_gate`].
#[derive(Clone, Debug)]
pub struct GradientEvidenceGateReceipt {
    /// Whether the gradient passed ALL checks (registry lint, smooth event
    /// regularity, and independent central-FD directional agreement).
    pub gate_passed: bool,
    /// Underlying composed hybrid adjoint outcome (smooth or refused).
    pub adjoint_outcome: HybridAdjointOutcome,
    /// Independent central-FD verdict when the adjoint composed smoothly.
    pub fd_verdict: Option<GradientVerdict>,
    /// Combined per-gate log of operator & event regularity checks consulted.
    pub regularity_checks: Vec<RegularityAuditRow>,
    /// Human-readable gate disposition summary.
    pub summary: String,
    /// Deterministic BLAKE3 digest of the gate receipt.
    pub digest: ContentHash,
}

/// Execute the merge-blocking gradient evidence gate (easb clause 4):
/// 1. Enforces [`OperatorFamilyRegistry::lint_differentiability_claim`].
/// 2. Composes the hybrid adjoint across `schedule` via [`compose_hybrid_adjoint`].
/// 3. If smooth, verifies `grad_p` against an independent central-FD oracle
///    via [`verify_gradient`] (refusing vacuous/zero-signal probes and any
///    deviation `>= fd_tol`).
/// 4. If non-smooth, fails the smooth gate honestly with the exact excuse and
///    fallback path (never minting a passing verdict for a refused gradient).
#[allow(clippy::too_many_arguments)]
pub fn run_gradient_evidence_gate<C>(
    cx: &Cx<'_>,
    registry: &OperatorFamilyRegistry,
    claimed_operators: &[(&str, &str)],
    schedule: &HybridAdjointSchedule,
    terminal_cotangent: &[f64],
    primal_ancestry: ContentHash,
    callbacks: &mut C,
    objective: &dyn Fn(&[f64]) -> f64,
    params: &[f64],
    directions: &[Vec<f64>],
    fd_eps: f64,
    fd_tol: f64,
) -> Result<GradientEvidenceGateReceipt, AdjointCompositionError>
where
    C: HybridAdjointCallbacks,
{
    cx.checkpoint()
        .map_err(|_| AdjointCompositionError::Cancelled)?;

    // 1. Registry completeness lint (merge-blocking).
    let mut regularity_checks = registry.lint_differentiability_claim(claimed_operators)?;

    // Validate finite-difference gate inputs upfront so malformed/non-finite
    // probes fail closed immediately without executing reverse sweeps.
    if !(fd_eps.is_finite() && fd_eps > 0.0) {
        return Err(AdjointCompositionError::InvalidInput {
            field: "fd_eps",
            detail: format!("must be finite and > 0, got {fd_eps}"),
        });
    }
    if !(fd_tol.is_finite() && fd_tol > 0.0) {
        return Err(AdjointCompositionError::InvalidInput {
            field: "fd_tol",
            detail: format!("must be finite and > 0, got {fd_tol}"),
        });
    }
    if params.len() != schedule.param_dim() {
        return Err(AdjointCompositionError::InvalidInput {
            field: "params",
            detail: format!(
                "parameter slice length {} != schedule param_dim {}",
                params.len(),
                schedule.param_dim()
            ),
        });
    }
    if !params.iter().all(|v| v.is_finite()) {
        return Err(AdjointCompositionError::InvalidInput {
            field: "params",
            detail: "parameters must be finite".to_owned(),
        });
    }
    if directions.is_empty() {
        return Err(AdjointCompositionError::InvalidInput {
            field: "directions",
            detail: "must provide at least one verification direction".to_owned(),
        });
    }
    for (idx, d) in directions.iter().enumerate() {
        if d.len() != params.len() {
            return Err(AdjointCompositionError::InvalidInput {
                field: "directions",
                detail: format!(
                    "direction[{idx}] length {} != params length {}",
                    d.len(),
                    params.len()
                ),
            });
        }
        if !d.iter().all(|v| v.is_finite()) || d.iter().all(|v| *v == 0.0) {
            return Err(AdjointCompositionError::InvalidInput {
                field: "directions",
                detail: format!("direction[{idx}] must be finite and non-zero"),
            });
        }
    }

    // 2. Hybrid adjoint composition.
    let outcome = compose_hybrid_adjoint(
        cx,
        schedule,
        terminal_cotangent,
        primal_ancestry,
        callbacks,
    )?;

    match &outcome {
        HybridAdjointOutcome::RefusedNonSmooth {
            event_id,
            kind,
            excuse,
            regularity_checks: ev_checks,
            digest: out_digest,
            ..
        } => {
            regularity_checks.extend(ev_checks.iter().cloned());
            let summary = format!(
                "gate refused smooth gradient: event {event_id} is {kind:?} ({excuse})"
            );
            let digest = digest_gate(false, *out_digest, f64::INFINITY, regularity_checks.len());
            Ok(GradientEvidenceGateReceipt {
                gate_passed: false,
                adjoint_outcome: outcome,
                fd_verdict: None,
                regularity_checks,
                summary,
                digest,
            })
        }
        HybridAdjointOutcome::SmoothComposed {
            grad_p,
            regularity_checks: ev_checks,
            digest: out_digest,
            ..
        } => {
            regularity_checks.extend(ev_checks.iter().cloned());
            let verdict = verify_gradient(objective, params, grad_p, directions, fd_eps, fd_tol);
            let gate_passed = verdict.pass;
            let summary = if gate_passed {
                format!(
                    "gate PASSED: max_rel_err={:.3e} < tol={:.3e} across {} informative directions",
                    verdict.max_rel_err, fd_tol, verdict.informative_directions
                )
            } else {
                format!(
                    "gate FAILED: max_rel_err={:.3e} (tol={:.3e}, informative_directions={})",
                    verdict.max_rel_err, fd_tol, verdict.informative_directions
                )
            };
            let digest = digest_gate(
                gate_passed,
                *out_digest,
                verdict.max_rel_err,
                regularity_checks.len(),
            );
            Ok(GradientEvidenceGateReceipt {
                gate_passed,
                adjoint_outcome: outcome,
                fd_verdict: Some(verdict),
                regularity_checks,
                summary,
                digest,
            })
        }
    }
}

fn canonical_f64_bits(v: f64) -> u64 {
    if v.is_nan() {
        f64::NAN.to_bits()
    } else if v == 0.0 {
        0.0_f64.to_bits()
    } else {
        v.to_bits()
    }
}

fn digest_smooth_composed(
    ancestry: ContentHash,
    lambda_init: &[f64],
    grad_p: &[f64],
    smooth_steps: usize,
    events: usize,
) -> ContentHash {
    let mut b = Vec::with_capacity(112 + (lambda_init.len() + grad_p.len()) * 8);
    b.extend_from_slice(b"fs-adjoint:hybrid-composed:v1:");
    b.extend_from_slice(ancestry.as_bytes());
    b.extend_from_slice(&(smooth_steps as u64).to_le_bytes());
    b.extend_from_slice(&(events as u64).to_le_bytes());
    b.extend_from_slice(&(lambda_init.len() as u64).to_le_bytes());
    for &v in lambda_init {
        b.extend_from_slice(&canonical_f64_bits(v).to_le_bytes());
    }
    b.extend_from_slice(&(grad_p.len() as u64).to_le_bytes());
    for &v in grad_p {
        b.extend_from_slice(&canonical_f64_bits(v).to_le_bytes());
    }
    fs_blake3::hash_bytes(&b)
}

fn digest_refusal(
    ancestry: ContentHash,
    segment_index: usize,
    event_id: u64,
    kind: EventTransitionKind,
    excuse: &str,
) -> ContentHash {
    let mut b = Vec::with_capacity(104 + excuse.len());
    b.extend_from_slice(b"fs-adjoint:hybrid-refused:v1:");
    b.extend_from_slice(ancestry.as_bytes());
    b.extend_from_slice(&(segment_index as u64).to_le_bytes());
    b.extend_from_slice(&event_id.to_le_bytes());
    b.push(kind as u8);
    b.extend_from_slice(&(excuse.len() as u64).to_le_bytes());
    b.extend_from_slice(excuse.as_bytes());
    fs_blake3::hash_bytes(&b)
}

fn digest_gate(
    passed: bool,
    outcome_digest: ContentHash,
    max_rel_err: f64,
    checks: usize,
) -> ContentHash {
    let mut b = Vec::with_capacity(96);
    b.extend_from_slice(b"fs-adjoint:gradient-evidence-gate:v1:");
    b.push(u8::from(passed));
    b.extend_from_slice(outcome_digest.as_bytes());
    b.extend_from_slice(&canonical_f64_bits(max_rel_err).to_le_bytes());
    b.extend_from_slice(&(checks as u64).to_le_bytes());
    fs_blake3::hash_bytes(&b)
}
