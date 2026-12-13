//! Constrained DAE validated tubes: manifold-residual enclosures, explicit
//! index and regularity assumptions, and consistent-initialization receipts
//! (bead `frankensim-ext-time-validated-step-ow2o`).
//!
//! A semi-explicit DAE `x' = f(t, x, z)`, `0 = g(t, x, z)` cannot be certified
//! by a pure explicit ODE box alone: algebraic drift violates the constraint
//! manifold even if differential states stay bounded. Every [`ValidatedDaeStep`]
//! therefore pairs:
//! 1. an explicit [`DaeRegularityAssumptions`] declaration (index 1/2/3,
//!    invertible algebraic Jacobian assumption, residual ceilings),
//! 2. a [`ConsistentInitReceipt`] enclosing `g(t0, x0, z0)` (and hidden
//!    derivative constraint `g_dot` for index >= 2), and
//! 3. an outward-rounded **manifold-residual tube** `G([t0, t1], Y_diff, Z_alg)`
//!    checked against `max_manifold_residual` so injected drift is caught
//!    honestly and refused rather than silently accepted.

#![forbid(unsafe_code)]

use std::fmt;

use fs_blake3::ContentHash;
use fs_exec::Cx;
use fs_ivl::Interval;

use super::{ValidatedError, ValidatedOptions, ValidatedStep, finite, validated_step};

/// Differential index of a constrained semi-explicit DAE.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DaeIndex {
    /// Index-1 DAE (`dg/dz` nonsingular along the trajectory).
    Index1,
    /// Index-2 DAE (e.g., velocity-level mechanical constraints; requires hidden
    /// derivative constraint consistency check at initialization).
    Index2,
    /// Index-3 DAE (e.g., position-level multibody constraints; requires hidden
    /// constraint consistency check at initialization).
    Index3,
}

impl DaeIndex {
    /// Numeric index value (`1`, `2`, or `3`).
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Index1 => 1,
            Self::Index2 => 2,
            Self::Index3 => 3,
        }
    }

    /// True iff initialization requires an explicit hidden-constraint check.
    #[must_use]
    pub const fn requires_hidden_constraint_init(self) -> bool {
        !matches!(self, Self::Index1)
    }
}

/// Explicit index and regularity assumptions recorded with every DAE receipt.
///
/// Caller obligation: regularity (`dg/dz` or hidden constraint Jacobian
/// nonsingularity) is an explicit declared assumption, never inferred from
/// finite samples alone.
#[derive(Clone, Debug, PartialEq)]
pub struct DaeRegularityAssumptions {
    /// Declared DAE index.
    pub index: DaeIndex,
    /// Explicit caller assertion that the governing algebraic/projected
    /// constraint Jacobian is nonsingular on the admitted tube.
    pub algebraic_jacobian_nonsingular_assumed: bool,
    /// Maximum tolerated outward-rounded initial manifold residual `|g(t0, x0, z0)|`.
    pub max_init_residual: f64,
    /// Maximum tolerated outward-rounded manifold residual across any step tube.
    pub max_manifold_residual: f64,
    /// Human-readable provenance note for the declared regularity assumption.
    pub assumption_note: &'static str,
}

impl DaeRegularityAssumptions {
    /// Validate finiteness, positivity/non-negativity, and regularity declaration.
    pub fn validate(&self) -> Result<(), DaeValidatedError> {
        if !self.algebraic_jacobian_nonsingular_assumed {
            return Err(DaeValidatedError::RegularityAssumptionMissing {
                index: self.index,
                detail: "algebraic_jacobian_nonsingular_assumed must be explicitly asserted true"
                    .to_owned(),
            });
        }
        if !(self.max_init_residual.is_finite() && self.max_init_residual >= 0.0) {
            return Err(DaeValidatedError::InvalidParameter {
                field: "max_init_residual",
                detail: format!("must be finite and >= 0, got {}", self.max_init_residual),
            });
        }
        if !(self.max_manifold_residual.is_finite() && self.max_manifold_residual >= 0.0) {
            return Err(DaeValidatedError::InvalidParameter {
                field: "max_manifold_residual",
                detail: format!(
                    "must be finite and >= 0, got {}",
                    self.max_manifold_residual
                ),
            });
        }
        Ok(())
    }
}

/// Typed refusals for constrained DAE validated enclosures.
#[derive(Clone, Debug, PartialEq)]
pub enum DaeValidatedError {
    /// Invalid scalar option or empty algebraic/constraint vector.
    InvalidParameter {
        /// Parameter name.
        field: &'static str,
        /// Reason.
        detail: String,
    },
    /// Required regularity assumption was omitted or false.
    RegularityAssumptionMissing {
        /// Declared DAE index.
        index: DaeIndex,
        /// Diagnostic note.
        detail: String,
    },
    /// Index-2 or Index-3 DAE initialization omitted required hidden-constraint check.
    MissingHiddenConstraintCheck {
        /// Declared DAE index.
        index: DaeIndex,
    },
    /// Initial state/algebraic box violates the constraint manifold beyond `max_init_residual`.
    InconsistentInitialization {
        /// First violating constraint index.
        constraint_index: usize,
        /// Whether violation occurred on the hidden derivative constraint.
        is_hidden_constraint: bool,
        /// Worst outward-rounded residual magnitude `max(|lo|, |hi|)`.
        observed_max_abs: f64,
        /// Configured ceiling.
        limit: f64,
    },
    /// Step manifold-residual enclosure exceeded `max_manifold_residual` (drift caught!).
    ManifoldDriftExceeded {
        /// First violating constraint index.
        constraint_index: usize,
        /// Worst outward-rounded residual magnitude over the step tube.
        observed_max_abs: f64,
        /// Configured ceiling.
        limit: f64,
        /// Full manifold-residual tube observed on the refused step.
        manifold_residual_tube: Vec<Interval>,
    },
    /// Constraint callback produced a non-finite or unwritten interval slot.
    NonFiniteConstraint {
        /// Constraint index.
        constraint_index: usize,
    },
    /// Algebraic state enclosure contained a non-finite endpoint.
    NonFiniteAlgebraic {
        /// Algebraic variable index.
        component: usize,
    },
    /// Constraint callback refused the supplied box.
    ConstraintRefused(&'static str),
    /// Underlying differential Picard enclosure failed.
    Differential(ValidatedError),
    /// Cooperative cancellation requested via [`Cx`].
    Cancelled,
}

impl fmt::Display for DaeValidatedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "validated DAE enclosure refused: {self:?}")
    }
}

impl std::error::Error for DaeValidatedError {}

impl From<ValidatedError> for DaeValidatedError {
    fn from(err: ValidatedError) -> Self {
        match err {
            ValidatedError::Cancelled => Self::Cancelled,
            other => Self::Differential(other),
        }
    }
}

/// Outward-rounded consistent-initialization receipt for a constrained DAE.
#[derive(Clone, Debug, PartialEq)]
pub struct ConsistentInitReceipt {
    /// Initial time `t0`.
    pub time: f64,
    /// Declared DAE index and regularity assumptions.
    pub assumptions: DaeRegularityAssumptions,
    /// Outward-rounded enclosure of primary constraints `g(t0, x0, z0)`.
    pub constraint_enclosure: Vec<Interval>,
    /// Optional outward-rounded enclosure of hidden constraints `g_dot(t0, x0, z0)`
    /// (required for Index-2 and Index-3 DAEs).
    pub hidden_constraint_enclosure: Option<Vec<Interval>>,
    /// Worst-case absolute manifold residual across primary + hidden constraints.
    pub max_abs_residual: f64,
    /// Deterministic BLAKE3 digest of the consistent-initialization evidence.
    pub digest: ContentHash,
}

/// Certify that `(t0, diff_initial, alg_initial)` satisfies the DAE constraint
/// manifold (and hidden derivative constraints for Index >= 2) within
/// `assumptions.max_init_residual`.
///
/// Fails closed if any constraint interval exceeds `max_init_residual`, if an
/// Index >= 2 DAE omits `hidden_constraint_eval`, or if `Cx` is cancelled.
#[allow(clippy::too_many_arguments)]
pub fn certify_dae_consistent_init<Fg, Fh>(
    cx: &Cx<'_>,
    time: f64,
    diff_initial: &[Interval],
    alg_initial: &[Interval],
    constraint_dim: usize,
    mut constraint_eval: Fg,
    hidden_constraint_dim: Option<usize>,
    mut hidden_constraint_eval: Option<Fh>,
    assumptions: &DaeRegularityAssumptions,
) -> Result<ConsistentInitReceipt, DaeValidatedError>
where
    Fg: FnMut(Interval, &[Interval], &[Interval], &mut [Interval], &Cx<'_>) -> Result<(), &'static str>,
    Fh: FnMut(Interval, &[Interval], &[Interval], &mut [Interval], &Cx<'_>) -> Result<(), &'static str>,
{
    cx.checkpoint().map_err(|_| DaeValidatedError::Cancelled)?;
    assumptions.validate()?;
    if !time.is_finite() {
        return Err(DaeValidatedError::InvalidParameter {
            field: "time",
            detail: format!("must be finite, got {time}"),
        });
    }
    if diff_initial.is_empty() {
        return Err(DaeValidatedError::Differential(ValidatedError::EmptyState));
    }
    if alg_initial.is_empty() {
        return Err(DaeValidatedError::InvalidParameter {
            field: "alg_initial",
            detail: "constrained DAE requires at least one algebraic variable".to_owned(),
        });
    }
    if constraint_dim == 0 {
        return Err(DaeValidatedError::InvalidParameter {
            field: "constraint_dim",
            detail: "constrained DAE requires at least one constraint equation".to_owned(),
        });
    }
    for (i, &v) in diff_initial.iter().enumerate() {
        if !finite(v) {
            return Err(DaeValidatedError::Differential(
                ValidatedError::NonFiniteInitial { component: i },
            ));
        }
    }
    for (i, &v) in alg_initial.iter().enumerate() {
        if !finite(v) {
            return Err(DaeValidatedError::NonFiniteAlgebraic { component: i });
        }
    }

    let t_ivl = Interval::point(time);
    let mut g_out = vec![Interval::WHOLE; constraint_dim];
    constraint_eval(t_ivl, diff_initial, alg_initial, &mut g_out, cx)
        .map_err(DaeValidatedError::ConstraintRefused)?;
    cx.checkpoint().map_err(|_| DaeValidatedError::Cancelled)?;

    let mut max_abs_residual = 0.0_f64;
    for (i, &ivl) in g_out.iter().enumerate() {
        if !finite(ivl) {
            return Err(DaeValidatedError::NonFiniteConstraint {
                constraint_index: i,
            });
        }
        let mag = interval_max_abs(ivl);
        if mag > assumptions.max_init_residual {
            return Err(DaeValidatedError::InconsistentInitialization {
                constraint_index: i,
                is_hidden_constraint: false,
                observed_max_abs: mag,
                limit: assumptions.max_init_residual,
            });
        }
        if mag > max_abs_residual {
            max_abs_residual = mag;
        }
    }

    let hidden_enclosure = if let Some(ref mut eval_h) = hidden_constraint_eval {
        let h_dim = hidden_constraint_dim.unwrap_or(constraint_dim);
        if h_dim == 0 {
            return Err(DaeValidatedError::InvalidParameter {
                field: "hidden_constraint_dim",
                detail: "must be >= 1 when hidden constraint callback is provided".to_owned(),
            });
        }
        let mut h_out = vec![Interval::WHOLE; h_dim];
        eval_h(t_ivl, diff_initial, alg_initial, &mut h_out, cx)
            .map_err(DaeValidatedError::ConstraintRefused)?;
        cx.checkpoint().map_err(|_| DaeValidatedError::Cancelled)?;
        for (i, &ivl) in h_out.iter().enumerate() {
            if !finite(ivl) {
                return Err(DaeValidatedError::NonFiniteConstraint {
                    constraint_index: i,
                });
            }
            let mag = interval_max_abs(ivl);
            if mag > assumptions.max_init_residual {
                return Err(DaeValidatedError::InconsistentInitialization {
                    constraint_index: i,
                    is_hidden_constraint: true,
                    observed_max_abs: mag,
                    limit: assumptions.max_init_residual,
                });
            }
            if mag > max_abs_residual {
                max_abs_residual = mag;
            }
        }
        Some(h_out)
    } else if assumptions.index.requires_hidden_constraint_init() {
        return Err(DaeValidatedError::MissingHiddenConstraintCheck {
            index: assumptions.index,
        });
    } else {
        None
    };

    let digest = digest_dae_init(time, assumptions, &g_out, hidden_enclosure.as_deref());
    Ok(ConsistentInitReceipt {
        time,
        assumptions: assumptions.clone(),
        constraint_enclosure: g_out,
        hidden_constraint_enclosure: hidden_enclosure,
        max_abs_residual,
        digest,
    })
}

/// One validated DAE step carrying both the true-flow differential Picard tube
/// and the outward-rounded algebraic manifold-residual tube.
#[derive(Clone, Debug, PartialEq)]
pub struct ValidatedDaeStep {
    /// True-flow Picard enclosure of the differential states over `[t0, t1]`.
    pub differential: ValidatedStep,
    /// Outward-rounded algebraic state box admitted over `[t0, t1]`.
    pub algebraic_enclosure: Vec<Interval>,
    /// Outward-rounded manifold-residual enclosure `g([t0, t1], Y_diff, Z_alg)`.
    pub manifold_residual_tube: Vec<Interval>,
    /// Worst-case absolute manifold residual over the full step tube.
    pub max_abs_manifold_residual: f64,
    /// Declared index and regularity assumptions for this step.
    pub assumptions: DaeRegularityAssumptions,
    /// Deterministic BLAKE3 digest of the step tube + manifold residual.
    pub digest: ContentHash,
}

/// Compute one validated constrained DAE step on `[start, end]`:
/// 1. Validates declared index & regularity assumptions.
/// 2. Encloses the differential state flow `x' = f(t, x, z)` over `[start, end]`
///    for all `z in alg_enclosure` via strict interval Picard inclusion.
/// 3. Evaluates the outward-rounded manifold-residual tube
///    `g([start, end], differential.enclosure(), alg_enclosure)`.
/// 4. Refuses fail-closed with [`DaeValidatedError::ManifoldDriftExceeded`] if
///    any constraint residual exceeds `assumptions.max_manifold_residual`.
#[allow(clippy::too_many_arguments)]
pub fn validated_dae_step<Fd, Fg>(
    cx: &Cx<'_>,
    start: f64,
    end: f64,
    diff_initial: &[Interval],
    alg_enclosure: &[Interval],
    constraint_dim: usize,
    mut diff_rhs: Fd,
    mut constraint_eval: Fg,
    step_options: &ValidatedOptions,
    assumptions: &DaeRegularityAssumptions,
) -> Result<ValidatedDaeStep, DaeValidatedError>
where
    Fd: FnMut(Interval, &[Interval], &[Interval], &mut [Interval], &Cx<'_>) -> Result<(), ValidatedError>,
    Fg: FnMut(Interval, &[Interval], &[Interval], &mut [Interval], &Cx<'_>) -> Result<(), &'static str>,
{
    cx.checkpoint().map_err(|_| DaeValidatedError::Cancelled)?;
    assumptions.validate()?;
    if alg_enclosure.is_empty() {
        return Err(DaeValidatedError::InvalidParameter {
            field: "alg_enclosure",
            detail: "must be non-empty".to_owned(),
        });
    }
    if constraint_dim == 0 {
        return Err(DaeValidatedError::InvalidParameter {
            field: "constraint_dim",
            detail: "must be >= 1".to_owned(),
        });
    }
    for (i, &z) in alg_enclosure.iter().enumerate() {
        if !finite(z) {
            return Err(DaeValidatedError::NonFiniteAlgebraic { component: i });
        }
    }

    let differential = validated_step(
        cx,
        start,
        end,
        diff_initial,
        &mut |t_ivl, x_box, out, inner_cx| diff_rhs(t_ivl, x_box, alg_enclosure, out, inner_cx),
        step_options,
    )?;

    cx.checkpoint().map_err(|_| DaeValidatedError::Cancelled)?;
    let t_step = Interval::new(start, end);
    let mut residual = vec![Interval::WHOLE; constraint_dim];
    constraint_eval(
        t_step,
        differential.enclosure(),
        alg_enclosure,
        &mut residual,
        cx,
    )
    .map_err(DaeValidatedError::ConstraintRefused)?;
    cx.checkpoint().map_err(|_| DaeValidatedError::Cancelled)?;

    let mut max_abs = 0.0_f64;
    for (i, &ivl) in residual.iter().enumerate() {
        if !finite(ivl) {
            return Err(DaeValidatedError::NonFiniteConstraint {
                constraint_index: i,
            });
        }
        let mag = interval_max_abs(ivl);
        if mag > assumptions.max_manifold_residual {
            return Err(DaeValidatedError::ManifoldDriftExceeded {
                constraint_index: i,
                observed_max_abs: mag,
                limit: assumptions.max_manifold_residual,
                manifold_residual_tube: residual,
            });
        }
        if mag > max_abs {
            max_abs = mag;
        }
    }

    let digest = digest_dae_step(&differential, alg_enclosure, &residual, assumptions);
    Ok(ValidatedDaeStep {
        differential,
        algebraic_enclosure: alg_enclosure.to_vec(),
        manifold_residual_tube: residual,
        max_abs_manifold_residual: max_abs,
        assumptions: assumptions.clone(),
        digest,
    })
}

/// Multi-step validated DAE trajectory composed from a certified consistent
/// initialization and contiguous [`ValidatedDaeStep`]s.
#[derive(Clone, Debug, PartialEq)]
pub struct ValidatedDaeTrajectory {
    /// Certified consistent initialization at `t0`.
    pub init: ConsistentInitReceipt,
    /// Contiguous validated DAE steps.
    pub steps: Vec<ValidatedDaeStep>,
    /// Maximum manifold residual observed across all accepted steps.
    pub max_abs_manifold_residual: f64,
}

impl ValidatedDaeTrajectory {
    /// Compose an already-certified consistent initialization and a sequence of
    /// contiguous [`ValidatedDaeStep`]s, checking exact time continuity, index
    /// agreement, dimension consistency, and differential tube containment across
    /// every step seam.
    pub fn from_parts(
        init: ConsistentInitReceipt,
        steps: Vec<ValidatedDaeStep>,
    ) -> Result<Self, DaeValidatedError> {
        init.assumptions.validate()?;
        if !init.time.is_finite() {
            return Err(DaeValidatedError::InvalidParameter {
                field: "init.time",
                detail: format!("must be finite, got {}", init.time),
            });
        }
        if init.constraint_enclosure.is_empty() {
            return Err(DaeValidatedError::InvalidParameter {
                field: "init.constraint_enclosure",
                detail: "must be non-empty".to_owned(),
            });
        }
        if !init.max_abs_residual.is_finite()
            || init.max_abs_residual < 0.0
            || init.max_abs_residual > init.assumptions.max_init_residual
        {
            return Err(DaeValidatedError::InvalidParameter {
                field: "init.max_abs_residual",
                detail: format!(
                    "init residual {} violates declared limit {}",
                    init.max_abs_residual, init.assumptions.max_init_residual
                ),
            });
        }
        let expected_constraint_dim = init.constraint_enclosure.len();
        let mut expected_t = init.time;
        let mut max_res = init.max_abs_residual;
        let mut prev_endpoint: Option<&[Interval]> = None;
        let mut expected_alg_dim: Option<usize> = None;
        for step in &steps {
            step.assumptions.validate()?;
            if step.assumptions.index != init.assumptions.index {
                return Err(DaeValidatedError::InvalidParameter {
                    field: "steps",
                    detail: format!(
                        "DAE step index {:?} != init index {:?}",
                        step.assumptions.index, init.assumptions.index
                    ),
                });
            }
            if step.manifold_residual_tube.len() != expected_constraint_dim {
                return Err(DaeValidatedError::InvalidParameter {
                    field: "steps",
                    detail: format!(
                        "DAE constraint dimension mismatch: {} != {expected_constraint_dim}",
                        step.manifold_residual_tube.len()
                    ),
                });
            }
            if !step.max_abs_manifold_residual.is_finite()
                || step.max_abs_manifold_residual < 0.0
                || step.max_abs_manifold_residual > step.assumptions.max_manifold_residual
            {
                return Err(DaeValidatedError::InvalidParameter {
                    field: "steps",
                    detail: format!(
                        "DAE step manifold residual {} violates declared limit {}",
                        step.max_abs_manifold_residual, step.assumptions.max_manifold_residual
                    ),
                });
            }
            if let Some(ad) = expected_alg_dim {
                if step.algebraic_enclosure.len() != ad {
                    return Err(DaeValidatedError::InvalidParameter {
                        field: "steps",
                        detail: format!(
                            "DAE algebraic dimension mismatch: {} != {ad}",
                            step.algebraic_enclosure.len()
                        ),
                    });
                }
            } else {
                expected_alg_dim = Some(step.algebraic_enclosure.len());
            }
            let [t0, t1] = step.differential.interval();
            if t0 != expected_t {
                return Err(DaeValidatedError::InvalidParameter {
                    field: "steps",
                    detail: format!(
                        "non-contiguous DAE step start {t0} != previous end {expected_t}"
                    ),
                });
            }
            if let Some(prev_ep) = prev_endpoint {
                let next_init = step.differential.initial();
                if next_init.len() != prev_ep.len() {
                    return Err(DaeValidatedError::InvalidParameter {
                        field: "steps",
                        detail: format!(
                            "DAE differential dimension mismatch: {} != {}",
                            next_init.len(),
                            prev_ep.len()
                        ),
                    });
                }
                for (k, (&pe, &ni)) in prev_ep.iter().zip(next_init.iter()).enumerate() {
                    if ni.lo() > pe.lo() || ni.hi() < pe.hi() {
                        return Err(DaeValidatedError::InvalidParameter {
                            field: "steps",
                            detail: format!(
                                "DAE step seam discontinuity on component {k}: next initial {ni:?} does not enclose previous endpoint {pe:?}"
                            ),
                        });
                    }
                }
            }
            if step.max_abs_manifold_residual > max_res {
                max_res = step.max_abs_manifold_residual;
            }
            expected_t = t1;
            prev_endpoint = Some(step.differential.endpoint());
        }
        Ok(Self {
            init,
            steps,
            max_abs_manifold_residual: max_res,
        })
    }

    /// Covered time interval `[t_start, t_end]`.
    #[must_use]
    pub fn interval(&self) -> [f64; 2] {
        [
            self.init.time,
            self.steps
                .last()
                .map_or(self.init.time, |s| s.differential.interval()[1]),
        ]
    }
}

fn interval_max_abs(ivl: Interval) -> f64 {
    ivl.lo().abs().max(ivl.hi().abs())
}

fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 { 0.0_f64.to_bits() } else { v.to_bits() }
}

fn digest_dae_init(
    time: f64,
    assumptions: &DaeRegularityAssumptions,
    g: &[Interval],
    h: Option<&[Interval]>,
) -> ContentHash {
    let mut bytes = Vec::with_capacity(96 + g.len() * 16);
    bytes.extend_from_slice(b"fs-time:dae-consistent-init:v1:");
    bytes.push(assumptions.index.as_u8());
    bytes.extend_from_slice(&canonical_f64_bits(time).to_le_bytes());
    bytes.extend_from_slice(&canonical_f64_bits(assumptions.max_init_residual).to_le_bytes());
    bytes.extend_from_slice(&(g.len() as u32).to_le_bytes());
    for ivl in g {
        bytes.extend_from_slice(&canonical_f64_bits(ivl.lo()).to_le_bytes());
        bytes.extend_from_slice(&canonical_f64_bits(ivl.hi()).to_le_bytes());
    }
    if let Some(hid) = h {
        bytes.push(1);
        bytes.extend_from_slice(&(hid.len() as u32).to_le_bytes());
        for ivl in hid {
            bytes.extend_from_slice(&canonical_f64_bits(ivl.lo()).to_le_bytes());
            bytes.extend_from_slice(&canonical_f64_bits(ivl.hi()).to_le_bytes());
        }
    } else {
        bytes.push(0);
    }
    fs_blake3::hash_bytes(&bytes)
}

fn digest_dae_step(
    diff: &ValidatedStep,
    alg: &[Interval],
    residual: &[Interval],
    assumptions: &DaeRegularityAssumptions,
) -> ContentHash {
    let mut bytes = Vec::with_capacity(128 + (alg.len() + residual.len()) * 16);
    bytes.extend_from_slice(b"fs-time:dae-validated-step:v1:");
    bytes.push(assumptions.index.as_u8());
    let [t0, t1] = diff.interval();
    bytes.extend_from_slice(&canonical_f64_bits(t0).to_le_bytes());
    bytes.extend_from_slice(&canonical_f64_bits(t1).to_le_bytes());
    bytes.extend_from_slice(&(diff.endpoint().len() as u32).to_le_bytes());
    for ivl in diff.endpoint() {
        bytes.extend_from_slice(&canonical_f64_bits(ivl.lo()).to_le_bytes());
        bytes.extend_from_slice(&canonical_f64_bits(ivl.hi()).to_le_bytes());
    }
    bytes.extend_from_slice(&(alg.len() as u32).to_le_bytes());
    for ivl in alg {
        bytes.extend_from_slice(&canonical_f64_bits(ivl.lo()).to_le_bytes());
        bytes.extend_from_slice(&canonical_f64_bits(ivl.hi()).to_le_bytes());
    }
    bytes.extend_from_slice(&(residual.len() as u32).to_le_bytes());
    for ivl in residual {
        bytes.extend_from_slice(&canonical_f64_bits(ivl.lo()).to_le_bytes());
        bytes.extend_from_slice(&canonical_f64_bits(ivl.hi()).to_le_bytes());
    }
    fs_blake3::hash_bytes(&bytes)
}
