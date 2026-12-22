//! IPC-family smooth log-barrier contact lane for body-to-body interaction
//! (bead `frankensim-ext-contact-ipc-lane-wmwt`).
//!
//! ## Architecture & Ownership
//!
//! This module hoists the reusable Incremental Potential Contact (IPC) smooth
//! log-barrier, lagged smoothed-Coulomb friction mollifier, conservative
//! broad-phase candidate certification, interval-checked CCD-limited filtered
//! line search, conditional non-intersection certification, local
//! feature-regime sensitivity reporting, and explainable lane selection into
//! `fs-contact`. Downstream crates such as `fs-solid` consume these primitives
//! from `fs-contact` — never the reverse.
//!
//! ## Honest Non-Intersection Claim (Normative)
//!
//! Non-intersection is **conditional** on:
//! 1. initially admissible geometry (strictly positive interval-verified pair
//!    gaps at step entry),
//! 2. a complete conservative candidate set (zero budget exhaustion),
//! 3. accepted interval-certified CCD-limited line-search steps over every
//!    iterate,
//! 4. converged optimization within budget, and
//! 5. independent post-step outward-rounded interval verification over all
//!    pairs.
//!
//! If any precondition fails or is violated, [`NonIntersectionDisposition::Withheld`]
//! is returned naming every unmet precondition — never claimed from the barrier
//! name alone.
//!
//! ## Differentiability Boundary
//!
//! Smooth sensitivities are **local** to a fixed smooth active feature and
//! friction regime ([`SensitivityDisposition::LocalSmoothVerified`]). Contact
//! activation/deactivation, feature-crease / medial-axis crossings, and
//! stick-slip mode transitions require generalized sensitivities and emit
//! [`SensitivityDisposition::NoClaimGeneralizedNeeded`].

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fmt;

use fs_blake3::ContentHash;
use fs_exec::Cx;
use fs_ivl::Interval;
use fs_math::det;

/// Maximum dynamic + static bodies admitted in a single dense IPC barrier step.
pub const MAX_IPC_BARRIER_BODIES: usize = 256;

/// Appendix-D literature verification status for pinned references.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AppendixDStatus {
    /// Reference identified but not yet read.
    Unread,
    /// Paper text read and equations checked.
    Read,
    /// Equations re-derived independently from first principles.
    Derived,
    /// Equations implemented and verified against analytic/FD/energy oracles.
    Reproduced,
}

/// Pinned literature reference with explicit Appendix-D status and smoothness
/// regime scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IpcReferencePin {
    /// Short identifier for logs and receipts.
    pub id: &'static str,
    /// Citation title and venue.
    pub citation: &'static str,
    /// Preprint / DOI identifier.
    pub preprint_id: &'static str,
    /// Verification status under Appendix-D discipline.
    pub status: AppendixDStatus,
    /// Explicit smoothness and validity regime statement.
    pub regime_note: &'static str,
}

/// Pinned IPC and Convergent IPC references for this lane.
pub const IPC_REFERENCE_PINS: [IpcReferencePin; 2] = [
    IpcReferencePin {
        id: "li2020_ipc",
        citation: "M. Li, Z. Ferguson, T. Schneider, T. Langlois, D. Zorin, D. Panozzo, C. Jiang, D. M. Kaufman, Incremental Potential Contact: Intersection- and Inversion-free, Large-Deformation Dynamics, ACM TOG (SIGGRAPH) 39(4), 2020",
        preprint_id: "arXiv:2002.07368v3",
        status: AppendixDStatus::Reproduced,
        regime_note: "C^2 log-barrier on (0, dhat); C^1 lagged friction mollifier; local smoothness holds only within a fixed feature and friction mode.",
    },
    IpcReferencePin {
        id: "li2023_cipc",
        citation: "M. Li, D. M. Kaufman, C. Jiang, Convergent Formulation of Contact and Friction, ACM TOG 2023",
        preprint_id: "arXiv:2307.15908v2",
        status: AppendixDStatus::Derived,
        regime_note: "Area/measure-consistent barrier scaling and convergent friction mollification; exact continuum limit requires mesh/support refinement.",
    },
];

/// Typed errors returned by the IPC smooth barrier lane.
#[derive(Clone, Debug, PartialEq)]
pub enum IpcBarrierError {
    /// Invalid scalar or vector parameter.
    InvalidParameter {
        /// Parameter name.
        field: &'static str,
        /// Human-readable reason.
        detail: String,
    },
    /// Too many bodies supplied for this dense lane.
    TooManyBodies {
        /// Supplied body count.
        bodies: usize,
        /// Ceiling.
        max: usize,
    },
    /// Duplicate body ID.
    DuplicateBodyId {
        /// Offending body ID.
        id: u64,
    },
    /// Initially intersecting or degenerate pair geometry (violates barrier domain `d > 0`).
    InitialPenetration {
        /// First body index.
        body_a: usize,
        /// Second body index.
        body_b: usize,
        /// Observed gap `[m]` (`<= 0`).
        gap_m: f64,
    },
    /// Broad-phase candidate budget exhausted (strict mode refusal).
    CandidateBudgetExhausted {
        /// Configured cap.
        max_pairs: usize,
        /// Number of overlapping pairs discovered.
        discovered_pairs: usize,
    },
    /// CCD interval subdivision budget exhausted without certifying a positive step.
    CcdBudgetExhausted {
        /// First body index.
        body_a: usize,
        /// Second body index.
        body_b: usize,
        /// Maximum subdivisions permitted.
        max_subdivisions: usize,
    },
    /// Linear solver failed to produce a finite descent direction.
    LinearSolveFailed {
        /// Diagnostic note.
        detail: &'static str,
    },
    /// Cooperative cancellation requested via [`Cx`].
    Cancelled,
}

impl fmt::Display for IpcBarrierError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter { field, detail } => {
                write!(f, "invalid IPC barrier parameter `{field}`: {detail}")
            }
            Self::TooManyBodies { bodies, max } => {
                write!(f, "IPC barrier lane received {bodies} bodies (max {max})")
            }
            Self::DuplicateBodyId { id } => {
                write!(f, "duplicate IPC barrier body id {id}")
            }
            Self::InitialPenetration {
                body_a,
                body_b,
                gap_m,
            } => write!(
                f,
                "initial geometry violates strict positivity for pair ({body_a}, {body_b}): gap={gap_m:.6e} m <= 0"
            ),
            Self::CandidateBudgetExhausted {
                max_pairs,
                discovered_pairs,
            } => write!(
                f,
                "IPC candidate budget {max_pairs} exhausted ({discovered_pairs} overlapping pairs)"
            ),
            Self::CcdBudgetExhausted {
                body_a,
                body_b,
                max_subdivisions,
            } => write!(
                f,
                "IPC interval CCD budget ({max_subdivisions} subdivisions) exhausted for pair ({body_a}, {body_b})"
            ),
            Self::LinearSolveFailed { detail } => {
                write!(f, "IPC Newton linear solve failed: {detail}")
            }
            Self::Cancelled => write!(f, "IPC barrier step cancelled"),
        }
    }
}

impl std::error::Error for IpcBarrierError {}

/// Hoisted $C^2$ IPC log-barrier:
/// `b(d) = -kappa * (d - dhat)^2 * ln(d / dhat)` for `0 < d < dhat`, `0` for `d >= dhat`.
///
/// With `kappa` in `N/m^2` and `d, dhat` in `m`:
/// - `value(d)` has units of energy `[J]` (or energy per unit depth `[J/m]` in 2D plane strain),
/// - `d1(d)` has units of force `[N]` (strictly negative on `(0, dhat)`),
/// - `d2(d)` has units of stiffness `[N/m]` (strictly positive on `(0, dhat)`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogBarrier {
    /// Barrier stiffness parameter `kappa > 0`.
    pub kappa: f64,
    /// Activation distance `dhat > 0` `[m]`.
    pub dhat: f64,
}

impl LogBarrier {
    /// Construct and validate a [`LogBarrier`].
    pub fn new(kappa: f64, dhat: f64) -> Result<Self, IpcBarrierError> {
        let barrier = Self { kappa, dhat };
        barrier.validate()?;
        Ok(barrier)
    }

    /// Validate that `kappa` and `dhat` are finite and strictly positive.
    pub fn validate(&self) -> Result<(), IpcBarrierError> {
        if !(self.kappa.is_finite() && self.kappa > 0.0) {
            return Err(IpcBarrierError::InvalidParameter {
                field: "kappa",
                detail: format!("must be finite and > 0, got {}", self.kappa),
            });
        }
        if !(self.dhat.is_finite() && self.dhat > 0.0) {
            return Err(IpcBarrierError::InvalidParameter {
                field: "dhat",
                detail: format!("must be finite and > 0, got {}", self.dhat),
            });
        }
        Ok(())
    }

    /// Barrier potential `b(d)`.
    #[must_use]
    pub fn value(&self, d: f64) -> f64 {
        if !d.is_finite() || d <= 0.0 {
            return f64::INFINITY;
        }
        if d >= self.dhat {
            return 0.0;
        }
        let g = d - self.dhat;
        -self.kappa * (g * g) * det::ln(d / self.dhat)
    }

    /// First derivative `b'(d)` (strictly `< 0` on `(0, dhat)`).
    #[must_use]
    pub fn d1(&self, d: f64) -> f64 {
        if !d.is_finite() || d <= 0.0 {
            return f64::NAN;
        }
        if d >= self.dhat {
            return 0.0;
        }
        let g = d - self.dhat;
        let l = det::ln(d / self.dhat);
        -self.kappa * (2.0 * g * l + (g * g) / d)
    }

    /// Second derivative `b''(d)` (strictly `> 0` on `(0, dhat)`).
    #[must_use]
    pub fn d2(&self, d: f64) -> f64 {
        if !d.is_finite() || d <= 0.0 {
            return f64::NAN;
        }
        if d >= self.dhat {
            return 0.0;
        }
        let g = d - self.dhat;
        let l = det::ln(d / self.dhat);
        -self.kappa * ((2.0 * l + 4.0 * g / d) - (g * g) / (d * d))
    }

    /// Outward-rounded interval enclosure of `b(d)` over a strictly positive
    /// gap interval `gap`. Returns `None` if `gap` touches or crosses `0`.
    #[must_use]
    pub fn enclose_value(&self, gap: Interval) -> Option<Interval> {
        if !(self.kappa.is_finite()
            && self.kappa > 0.0
            && self.dhat.is_finite()
            && self.dhat > 0.0)
        {
            return None;
        }
        if !gap.lo().is_finite() || !gap.hi().is_finite() || gap.lo() <= 0.0 {
            return None;
        }
        if gap.lo() >= self.dhat {
            return Some(Interval::point(0.0));
        }
        // `b` is strictly decreasing on `(0, dhat)` and zero on `[dhat, +inf)`,
        // so `b([lo, hi]) = [b(hi), b(lo)]`. Evaluate each endpoint in outward
        // interval arithmetic for certified rounding.
        let b_at_lo = self.enclose_point(gap.lo())?;
        let b_at_hi = if gap.hi() >= self.dhat {
            Interval::point(0.0)
        } else {
            self.enclose_point(gap.hi())?
        };
        Some(Interval::new(b_at_hi.lo().max(0.0), b_at_lo.hi()))
    }

    fn enclose_point(&self, d: f64) -> Option<Interval> {
        if !d.is_finite() || d <= 0.0 {
            return None;
        }
        if d >= self.dhat {
            return Some(Interval::point(0.0));
        }
        let d_ivl = Interval::point(d);
        let dhat_ivl = Interval::point(self.dhat);
        let k_ivl = Interval::point(self.kappa);
        let g = d_ivl - dhat_ivl;
        let ratio = d_ivl / dhat_ivl;
        if ratio.lo() <= 0.0 {
            return None;
        }
        let ln_r = ratio.ln();
        let val = Interval::point(0.0) - k_ivl * (g * g) * ln_r;
        Some(Interval::new(val.lo().max(0.0), val.hi()))
    }
}

/// Hoisted $C^1$ Huber tangential friction kernel (consumed by `fs-solid` 2D
/// obstacle contact as well as scalar friction models).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HuberFrictionKernel {
    /// Displacement-scale smoothing half-width `eps_v > 0` `[m]`.
    pub eps_v: f64,
}

impl HuberFrictionKernel {
    /// Construct and validate a [`HuberFrictionKernel`].
    pub fn new(eps_v: f64) -> Result<Self, IpcBarrierError> {
        if !(eps_v.is_finite() && eps_v > 0.0) {
            return Err(IpcBarrierError::InvalidParameter {
                field: "eps_v",
                detail: format!("must be finite and > 0, got {eps_v}"),
            });
        }
        Ok(Self { eps_v })
    }

    /// Scalar Huber potential `h(s)`: quadratic for `|s| <= eps_v`, linear above.
    #[must_use]
    pub fn value_scalar(&self, s: f64) -> f64 {
        let a = s.abs();
        if a <= self.eps_v {
            (a * a) / (2.0 * self.eps_v)
        } else {
            a - 0.5 * self.eps_v
        }
    }

    /// Scalar Huber first derivative `h'(s) in [-1, 1]`.
    #[must_use]
    pub fn d1_scalar(&self, s: f64) -> f64 {
        (s / self.eps_v).clamp(-1.0, 1.0)
    }

    /// Scalar Huber second derivative `h''(s)` (`1/eps_v` in stick, `0` in slip).
    #[must_use]
    pub fn d2_scalar(&self, s: f64) -> f64 {
        if s.is_nan() {
            return f64::NAN;
        }
        if s.abs() < self.eps_v {
            1.0 / self.eps_v
        } else {
            0.0
        }
    }
}

/// Li et al. (2020) $C^1$ IPC friction mollifier on tangent slip norm `u = ||u_t|| >= 0`:
/// - `f0(u) = -u^3 / (3 * eps^2) + u^2 / eps` for `u < eps`,
/// - `f0(u) = u - eps / 3` for `u >= eps`.
///
/// Its gradient `f1(u)/u * u_t` is smooth everywhere (including `u_t = 0`, where
/// `f1(u)/u = 2/eps`) and its 2x2 tangent Hessian is strictly positive
/// semidefinite on all of `R^2`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IpcFrictionMollifier {
    /// Displacement-scale transition threshold `eps_x = eps_v * dt > 0` `[m]`.
    pub eps_x: f64,
}

impl IpcFrictionMollifier {
    /// Construct and validate an [`IpcFrictionMollifier`].
    pub fn new(eps_x: f64) -> Result<Self, IpcBarrierError> {
        if !(eps_x.is_finite() && eps_x > 0.0) {
            return Err(IpcBarrierError::InvalidParameter {
                field: "eps_x",
                detail: format!("must be finite and > 0, got {eps_x}"),
            });
        }
        Ok(Self { eps_x })
    }

    /// Mollified potential `f0(u) >= 0` `[m]` for `u >= 0`.
    #[must_use]
    pub fn f0(&self, u: f64) -> f64 {
        if u.is_nan() {
            return f64::NAN;
        }
        let e = self.eps_x;
        if u <= 0.0 {
            0.0
        } else if u < e {
            -(u * u * u) / (3.0 * e * e) + (u * u) / e
        } else {
            u - e / 3.0
        }
    }

    /// First derivative `f1(u) = f0'(u) in [0, 1]`.
    #[must_use]
    pub fn f1(&self, u: f64) -> f64 {
        if u.is_nan() {
            return f64::NAN;
        }
        let e = self.eps_x;
        if u <= 0.0 {
            0.0
        } else if u < e {
            -(u * u) / (e * e) + (2.0 * u) / e
        } else {
            1.0
        }
    }

    /// Smooth ratio `f1(u) / u` `[1/m]` (evaluates smoothly to `2/eps_x` at `u = 0`).
    #[must_use]
    pub fn f1_over_u(&self, u: f64) -> f64 {
        if u.is_nan() {
            return f64::NAN;
        }
        let e = self.eps_x;
        if u <= 0.0 {
            2.0 / e
        } else if u < e {
            -u / (e * e) + 2.0 / e
        } else {
            1.0 / u
        }
    }

    /// Radial second derivative `f1'(u) >= 0` `[1/m]`.
    #[must_use]
    pub fn f2(&self, u: f64) -> f64 {
        if u.is_nan() {
            return f64::NAN;
        }
        let e = self.eps_x;
        if u <= 0.0 {
            2.0 / e
        } else if u < e {
            (2.0 / e) * (1.0 - u / e)
        } else {
            0.0
        }
    }

    /// Exact 2x2 symmetric PSD Hessian of `f0(||u_t||)` in the local 2D tangent plane `[1/m]`.
    #[must_use]
    pub fn tangent_hessian_2x2(&self, u_t: [f64; 2]) -> [[f64; 2]; 2] {
        let u2 = u_t[0] * u_t[0] + u_t[1] * u_t[1];
        let u = det::sqrt(u2);
        let iso = self.f1_over_u(u);
        if u <= 1.0e-15 * self.eps_x {
            return [[iso, 0.0], [0.0, iso]];
        }
        let rad = self.f2(u);
        let inv_u2 = 1.0 / u2;
        let diff = rad - iso;
        let h00 = iso + diff * (u_t[0] * u_t[0]) * inv_u2;
        let h01 = diff * (u_t[0] * u_t[1]) * inv_u2;
        let h11 = iso + diff * (u_t[1] * u_t[1]) * inv_u2;
        [[h00, h01], [h01, h11]]
    }

    /// Whether `u` lies in the stick (mollified) regime `u < eps_x`.
    #[must_use]
    pub fn is_sticking(&self, u: f64) -> bool {
        u < self.eps_x
    }
}

/// Geometry primitives admitted by the body-body smooth IPC barrier lane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IpcBodyShape {
    /// Sphere of radius `radius_m > 0` centered at the body position.
    Sphere {
        /// Radius `[m]`.
        radius_m: f64,
    },
    /// Infinite static half-space `{ x : n . x <= offset_m }` with unit outward
    /// normal `normal` pointing into free space.
    HalfSpace {
        /// Unit outward normal pointing into free space.
        normal: [f64; 3],
        /// Plane offset `n . x_plane` `[m]`.
        offset_m: f64,
    },
    /// Axis-aligned box with strictly positive half-extents `[hx, hy, hz]` `[m]`.
    AlignedBox {
        /// Half-extents along world X, Y, Z `[m]`.
        half_extents_m: [f64; 3],
    },
    /// Smooth capsule (Minkowski sum of a line segment along `axis` with
    /// `half_length_m >= 0` and a sphere of radius `radius_m > 0`).
    Capsule {
        /// Half-length of internal spine segment `[m]`.
        half_length_m: f64,
        /// Unit spine axis direction in world coordinates.
        axis: [f64; 3],
        /// Capsule radius `[m]`.
        radius_m: f64,
    },
}

impl IpcBodyShape {
    /// Validate shape invariants.
    pub fn validate(&self) -> Result<(), IpcBarrierError> {
        match *self {
            Self::Sphere { radius_m } => {
                if !(radius_m.is_finite() && radius_m > 0.0) {
                    return Err(IpcBarrierError::InvalidParameter {
                        field: "sphere.radius_m",
                        detail: format!("must be finite and > 0, got {radius_m}"),
                    });
                }
            }
            Self::HalfSpace { normal, offset_m } => {
                if !vec3_is_finite(normal) || !offset_m.is_finite() {
                    return Err(IpcBarrierError::InvalidParameter {
                        field: "half_space",
                        detail: "normal and offset must be finite".to_owned(),
                    });
                }
                let n = vec3_norm(normal);
                if (n - 1.0).abs() > 1.0e-6 {
                    return Err(IpcBarrierError::InvalidParameter {
                        field: "half_space.normal",
                        detail: format!("normal must be unit length, got norm {n}"),
                    });
                }
            }
            Self::AlignedBox { half_extents_m } => {
                if !vec3_is_finite(half_extents_m)
                    || half_extents_m[0] <= 0.0
                    || half_extents_m[1] <= 0.0
                    || half_extents_m[2] <= 0.0
                {
                    return Err(IpcBarrierError::InvalidParameter {
                        field: "aligned_box.half_extents_m",
                        detail: format!("all half-extents must be finite and > 0, got {half_extents_m:?}"),
                    });
                }
            }
            Self::Capsule {
                half_length_m,
                axis,
                radius_m,
            } => {
                if !(half_length_m.is_finite() && half_length_m >= 0.0) {
                    return Err(IpcBarrierError::InvalidParameter {
                        field: "capsule.half_length_m",
                        detail: format!("must be finite and >= 0, got {half_length_m}"),
                    });
                }
                if !(radius_m.is_finite() && radius_m > 0.0) {
                    return Err(IpcBarrierError::InvalidParameter {
                        field: "capsule.radius_m",
                        detail: format!("must be finite and > 0, got {radius_m}"),
                    });
                }
                if !vec3_is_finite(axis) || (vec3_norm(axis) - 1.0).abs() > 1.0e-6 {
                    return Err(IpcBarrierError::InvalidParameter {
                        field: "capsule.axis",
                        detail: "capsule axis must be finite unit vector".to_owned(),
                    });
                }
            }
        }
        Ok(())
    }

    /// Whether this shape is inherently unbounded (requires `is_static`).
    #[must_use]
    pub const fn is_unbounded(&self) -> bool {
        matches!(self, Self::HalfSpace { .. })
    }

    /// World-space bounding box `[min, max]` around `pos` (or `None` for an
    /// unbounded half-space, which is always included in candidate pairs).
    #[must_use]
    pub fn world_aabb(&self, pos: [f64; 3]) -> Option<([f64; 3], [f64; 3])> {
        match *self {
            Self::Sphere { radius_m } => Some((
                [pos[0] - radius_m, pos[1] - radius_m, pos[2] - radius_m],
                [pos[0] + radius_m, pos[1] + radius_m, pos[2] + radius_m],
            )),
            Self::HalfSpace { .. } => None,
            Self::AlignedBox { half_extents_m } => Some((
                [
                    pos[0] - half_extents_m[0],
                    pos[1] - half_extents_m[1],
                    pos[2] - half_extents_m[2],
                ],
                [
                    pos[0] + half_extents_m[0],
                    pos[1] + half_extents_m[1],
                    pos[2] + half_extents_m[2],
                ],
            )),
            Self::Capsule {
                half_length_m,
                axis,
                radius_m,
            } => {
                let ex = [
                    axis[0].abs() * half_length_m + radius_m,
                    axis[1].abs() * half_length_m + radius_m,
                    axis[2].abs() * half_length_m + radius_m,
                ];
                Some((
                    [pos[0] - ex[0], pos[1] - ex[1], pos[2] - ex[2]],
                    [pos[0] + ex[0], pos[1] + ex[1], pos[2] + ex[2]],
                ))
            }
        }
    }
}

/// One translational rigid body (dynamic or static) participating in the IPC
/// smooth barrier lane.
#[derive(Clone, Debug, PartialEq)]
pub struct IpcBody {
    /// Stable unique body identifier (for deterministic permutation-invariant logs).
    pub id: u64,
    /// Body shape.
    pub shape: IpcBodyShape,
    /// World-frame center position `[m]`.
    pub position_m: [f64; 3],
    /// World-frame linear velocity `[m/s]`.
    pub velocity_m_s: [f64; 3],
    /// Mass `[kg]` (`> 0` for dynamic bodies; ignored when `is_static == true`).
    pub mass_kg: f64,
    /// Static/fixed obstacle flag.
    pub is_static: bool,
    /// Body Coulomb friction coefficient `mu >= 0` (pair `mu` uses geometric mean or min; see config).
    pub friction_mu: f64,
    /// Constant external force applied over the step `[N]` (e.g., gravity `[0, 0, -m*g]`).
    pub external_force_n: [f64; 3],
}

impl IpcBody {
    /// Construct a dynamic body.
    #[must_use]
    pub fn dynamic(
        id: u64,
        shape: IpcBodyShape,
        position_m: [f64; 3],
        velocity_m_s: [f64; 3],
        mass_kg: f64,
        friction_mu: f64,
        external_force_n: [f64; 3],
    ) -> Self {
        Self {
            id,
            shape,
            position_m,
            velocity_m_s,
            mass_kg,
            is_static: false,
            friction_mu,
            external_force_n,
        }
    }

    /// Construct a static obstacle body.
    #[must_use]
    pub fn static_obstacle(
        id: u64,
        shape: IpcBodyShape,
        position_m: [f64; 3],
        friction_mu: f64,
    ) -> Self {
        Self {
            id,
            shape,
            position_m,
            velocity_m_s: [0.0; 3],
            mass_kg: 0.0,
            is_static: true,
            friction_mu,
            external_force_n: [0.0; 3],
        }
    }

    /// Validate body fields.
    pub fn validate(&self) -> Result<(), IpcBarrierError> {
        self.shape.validate()?;
        if !vec3_is_finite(self.position_m) {
            return Err(IpcBarrierError::InvalidParameter {
                field: "body.position_m",
                detail: format!("body {} has non-finite position", self.id),
            });
        }
        if !vec3_is_finite(self.velocity_m_s) {
            return Err(IpcBarrierError::InvalidParameter {
                field: "body.velocity_m_s",
                detail: format!("body {} has non-finite velocity", self.id),
            });
        }
        if !vec3_is_finite(self.external_force_n) {
            return Err(IpcBarrierError::InvalidParameter {
                field: "body.external_force_n",
                detail: format!("body {} has non-finite external force", self.id),
            });
        }
        if !(self.friction_mu.is_finite() && self.friction_mu >= 0.0) {
            return Err(IpcBarrierError::InvalidParameter {
                field: "body.friction_mu",
                detail: format!("body {} has invalid friction_mu {}", self.id, self.friction_mu),
            });
        }
        if self.is_static {
            if self.velocity_m_s != [0.0; 3] {
                return Err(IpcBarrierError::InvalidParameter {
                    field: "body.velocity_m_s",
                    detail: format!("static body {} must have zero velocity", self.id),
                });
            }
        } else {
            if self.shape.is_unbounded() {
                return Err(IpcBarrierError::InvalidParameter {
                    field: "body.shape",
                    detail: format!("unbounded HalfSpace body {} must be static", self.id),
                });
            }
            if !(self.mass_kg.is_finite() && self.mass_kg > 0.0) {
                return Err(IpcBarrierError::InvalidParameter {
                    field: "body.mass_kg",
                    detail: format!("dynamic body {} must have finite mass > 0", self.id),
                });
            }
        }
        Ok(())
    }
}

/// Pairwise friction combining rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairFrictionCombine {
    /// Geometric mean `sqrt(mu_a * mu_b)`.
    GeometricMean,
    /// Minimum `min(mu_a, mu_b)`.
    Minimum,
    /// Arithmetic mean `0.5 * (mu_a + mu_b)`.
    ArithmeticMean,
}

impl PairFrictionCombine {
    /// Combine two non-negative friction coefficients symmetrically.
    #[must_use]
    pub fn combine(self, mu_a: f64, mu_b: f64) -> f64 {
        match self {
            Self::GeometricMean => det::sqrt(mu_a * mu_b),
            Self::Minimum => mu_a.min(mu_b),
            Self::ArithmeticMean => 0.5 * (mu_a + mu_b),
        }
    }
}

/// Feature classification of a contact pair witness (used to detect feature
/// transitions and medial-axis proximity for honest local-sensitivity scoping).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PairFeatureTag {
    /// Smooth sphere-sphere separation.
    SphereSphere,
    /// Smooth sphere-halfspace separation.
    SphereHalfSpace,
    /// Box against halfspace (corner/edge/face support).
    BoxHalfSpace,
    /// Capsule against halfspace.
    CapsuleHalfSpace,
    /// Sphere against box interior face (`axis_sign_code` in `0..6`).
    SphereBoxFace(u8),
    /// Sphere against box edge (`edge_mask` bitmask of active clamped axes).
    SphereBoxEdge(u8),
    /// Sphere against box corner (`corner_mask` sign bits).
    SphereBoxCorner(u8),
    /// Axis-aligned box against axis-aligned box (`clamped_axes_mask`).
    BoxBox(u8),
    /// Smooth capsule-sphere separation (`0 = interior`, `1 = cap`).
    CapsuleSphere(u8),
    /// Smooth capsule-capsule separation (`0 = interior`, `1 = endpoint`).
    CapsuleCapsule(u8),
    /// Capsule against axis-aligned box.
    CapsuleBox,
}

/// Exact pointwise separation evaluation for an ordered body pair `(a, b)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairDistanceEval {
    /// Signed Euclidean gap `[m]` (`> 0` strictly separated, `<= 0` touching/penetrating).
    pub gap_m: f64,
    /// Unit normal pointing from body `a` toward body `b`: `grad_{x_a} d = -n`, `grad_{x_b} d = +n`.
    pub normal_a_to_b: [f64; 3],
    /// Closest witness point on body `a` `[m]`.
    pub witness_a_m: [f64; 3],
    /// Closest witness point on body `b` `[m]`.
    pub witness_b_m: [f64; 3],
    /// Geometric feature classification at the witness.
    pub feature_tag: PairFeatureTag,
    /// True when the witness lies near a non-smooth feature crease, medial axis,
    /// or degenerate co-located center where second-order smoothness fails.
    pub near_medial_axis: bool,
}

/// Compute exact pointwise separation, unit normal, witnesses, and feature tag
/// between two shapes placed at `xa` and `xb`.
pub fn pair_distance(
    shape_a: IpcBodyShape,
    xa: [f64; 3],
    shape_b: IpcBodyShape,
    xb: [f64; 3],
) -> Result<PairDistanceEval, IpcBarrierError> {
    shape_a.validate()?;
    shape_b.validate()?;
    if !vec3_is_finite(xa) {
        return Err(IpcBarrierError::InvalidParameter {
            field: "xa",
            detail: format!("must be finite, got {xa:?}"),
        });
    }
    if !vec3_is_finite(xb) {
        return Err(IpcBarrierError::InvalidParameter {
            field: "xb",
            detail: format!("must be finite, got {xb:?}"),
        });
    }
    match (shape_a, shape_b) {
        (IpcBodyShape::Sphere { radius_m: ra }, IpcBodyShape::Sphere { radius_m: rb }) => {
            let d = vec3_sub(xb, xa);
            let dist = vec3_norm(d);
            let (n, near_medial) = if dist > 1.0e-12 {
                (vec3_scale(d, 1.0 / dist), false)
            } else {
                ([0.0, 0.0, 1.0], true)
            };
            Ok(PairDistanceEval {
                gap_m: dist - (ra + rb),
                normal_a_to_b: n,
                witness_a_m: vec3_add(xa, vec3_scale(n, ra)),
                witness_b_m: vec3_sub(xb, vec3_scale(n, rb)),
                feature_tag: PairFeatureTag::SphereSphere,
                near_medial_axis: near_medial,
            })
        }
        (
            IpcBodyShape::Sphere { radius_m: ra },
            IpcBodyShape::HalfSpace { normal, offset_m },
        ) => {
            // `normal` points out of half-space B toward free space (i.e. B -> A).
            // Therefore `normal_a_to_b = -normal`.
            let signed = vec3_dot(normal, xa) - offset_m;
            let gap_m = signed - ra;
            let n_ab = vec3_neg(normal);
            Ok(PairDistanceEval {
                gap_m,
                normal_a_to_b: n_ab,
                witness_a_m: vec3_add(xa, vec3_scale(n_ab, ra)),
                witness_b_m: vec3_sub(xa, vec3_scale(normal, signed)),
                feature_tag: PairFeatureTag::SphereHalfSpace,
                near_medial_axis: false,
            })
        }
        (IpcBodyShape::HalfSpace { .. }, IpcBodyShape::Sphere { .. }) => {
            Ok(swap_pair_eval(pair_distance(shape_b, xb, shape_a, xa)?))
        }
        (
            IpcBodyShape::AlignedBox { half_extents_m: ha },
            IpcBodyShape::HalfSpace { normal, offset_m },
        ) => {
            let support = ha[0] * normal[0].abs()
                + ha[1] * normal[1].abs()
                + ha[2] * normal[2].abs();
            let signed_center = vec3_dot(normal, xa) - offset_m;
            let gap_m = signed_center - support;
            let n_ab = vec3_neg(normal);
            // Support point on box closest to half-space.
            let mut wa = xa;
            for k in 0..3 {
                if normal[k] > 1.0e-9 {
                    wa[k] -= ha[k];
                } else if normal[k] < -1.0e-9 {
                    wa[k] += ha[k];
                }
            }
            let wb = vec3_sub(wa, vec3_scale(normal, vec3_dot(normal, wa) - offset_m));
            Ok(PairDistanceEval {
                gap_m,
                normal_a_to_b: n_ab,
                witness_a_m: wa,
                witness_b_m: wb,
                feature_tag: PairFeatureTag::BoxHalfSpace,
                near_medial_axis: false,
            })
        }
        (IpcBodyShape::HalfSpace { .. }, IpcBodyShape::AlignedBox { .. }) => {
            Ok(swap_pair_eval(pair_distance(shape_b, xb, shape_a, xa)?))
        }
        (
            IpcBodyShape::Capsule {
                half_length_m,
                axis,
                radius_m,
            },
            IpcBodyShape::HalfSpace { normal, offset_m },
        ) => {
            let proj = vec3_dot(axis, normal);
            let s = if proj >= 0.0 {
                -half_length_m
            } else {
                half_length_m
            };
            let spine_pt = vec3_add(xa, vec3_scale(axis, s));
            let signed = vec3_dot(normal, spine_pt) - offset_m;
            let gap_m = signed - radius_m;
            let n_ab = vec3_neg(normal);
            Ok(PairDistanceEval {
                gap_m,
                normal_a_to_b: n_ab,
                witness_a_m: vec3_add(spine_pt, vec3_scale(n_ab, radius_m)),
                witness_b_m: vec3_sub(spine_pt, vec3_scale(normal, signed)),
                feature_tag: PairFeatureTag::CapsuleHalfSpace,
                near_medial_axis: proj.abs() < 1.0e-7 && half_length_m > 0.0,
            })
        }
        (IpcBodyShape::HalfSpace { .. }, IpcBodyShape::Capsule { .. }) => {
            Ok(swap_pair_eval(pair_distance(shape_b, xb, shape_a, xa)?))
        }
        (
            IpcBodyShape::AlignedBox { half_extents_m: ha },
            IpcBodyShape::Sphere { radius_m: rb },
        ) => Ok(eval_box_sphere(xa, ha, xb, rb)),
        (IpcBodyShape::Sphere { .. }, IpcBodyShape::AlignedBox { .. }) => {
            Ok(swap_pair_eval(pair_distance(shape_b, xb, shape_a, xa)?))
        }
        (
            IpcBodyShape::AlignedBox { half_extents_m: ha },
            IpcBodyShape::AlignedBox { half_extents_m: hb },
        ) => Ok(eval_box_box(xa, ha, xb, hb)),
        (
            IpcBodyShape::Capsule {
                half_length_m,
                axis,
                radius_m: ra,
            },
            IpcBodyShape::Sphere { radius_m: rb },
        ) => {
            let rel = vec3_sub(xb, xa);
            let raw_s = vec3_dot(rel, axis);
            let s = raw_s.clamp(-half_length_m, half_length_m);
            let spine = vec3_add(xa, vec3_scale(axis, s));
            let diff = vec3_sub(xb, spine);
            let dist = vec3_norm(diff);
            let (n, near_center) = if dist > 1.0e-12 {
                (vec3_scale(diff, 1.0 / dist), false)
            } else {
                ([0.0, 0.0, 1.0], true)
            };
            let on_cap = u8::from(raw_s.abs() >= half_length_m && half_length_m > 0.0);
            let near_cap_seam = half_length_m > 0.0
                && (raw_s.abs() - half_length_m).abs() < 1.0e-7 * (1.0 + half_length_m);
            Ok(PairDistanceEval {
                gap_m: dist - (ra + rb),
                normal_a_to_b: n,
                witness_a_m: vec3_add(spine, vec3_scale(n, ra)),
                witness_b_m: vec3_sub(xb, vec3_scale(n, rb)),
                feature_tag: PairFeatureTag::CapsuleSphere(on_cap),
                near_medial_axis: near_center || near_cap_seam,
            })
        }
        (IpcBodyShape::Sphere { .. }, IpcBodyShape::Capsule { .. }) => {
            Ok(swap_pair_eval(pair_distance(shape_b, xb, shape_a, xa)?))
        }
        (
            IpcBodyShape::Capsule {
                half_length_m: la,
                axis: ua,
                radius_m: ra,
            },
            IpcBodyShape::Capsule {
                half_length_m: lb,
                axis: ub,
                radius_m: rb,
            },
        ) => Ok(eval_capsule_capsule(xa, la, ua, ra, xb, lb, ub, rb)),
        (
            IpcBodyShape::Capsule {
                half_length_m: la,
                axis: ua,
                radius_m: ra,
            },
            IpcBodyShape::AlignedBox { half_extents_m: hb },
        ) => Ok(eval_capsule_box(xa, la, ua, ra, xb, hb)),
        (IpcBodyShape::AlignedBox { .. }, IpcBodyShape::Capsule { .. }) => {
            Ok(swap_pair_eval(pair_distance(shape_b, xb, shape_a, xa)?))
        }
        (IpcBodyShape::HalfSpace { .. }, IpcBodyShape::HalfSpace { .. }) => {
            Err(IpcBarrierError::InvalidParameter {
                field: "pair",
                detail: "HalfSpace-HalfSpace pair is static-static and unsupported".to_owned(),
            })
        }
    }
}

fn swap_pair_eval(e: PairDistanceEval) -> PairDistanceEval {
    PairDistanceEval {
        gap_m: e.gap_m,
        normal_a_to_b: vec3_neg(e.normal_a_to_b),
        witness_a_m: e.witness_b_m,
        witness_b_m: e.witness_a_m,
        feature_tag: e.feature_tag,
        near_medial_axis: e.near_medial_axis,
    }
}

fn eval_box_sphere(xa: [f64; 3], ha: [f64; 3], xb: [f64; 3], rb: f64) -> PairDistanceEval {
    let rel = vec3_sub(xb, xa);
    let mut clamped = [0.0; 3];
    let mut active_axes = 0u8;
    let mut active_mask = 0u8;
    let mut near_crease = false;
    for k in 0..3 {
        let c = rel[k].clamp(-ha[k], ha[k]);
        clamped[k] = c;
        let diff_edge = rel[k].abs() - ha[k];
        if diff_edge > 0.0 {
            active_axes += 1;
            active_mask |= 1 << k;
        }
        if diff_edge.abs() < 1.0e-7 * (1.0 + ha[k]) {
            near_crease = true;
        }
    }
    let diff = vec3_sub(rel, clamped);
    let dist = vec3_norm(diff);
    if dist > 1.0e-12 {
        let n = vec3_scale(diff, 1.0 / dist);
        let tag = match active_axes {
            1 => {
                let axis = active_mask.trailing_zeros() as u8;
                let sign_bit = u8::from(rel[axis as usize] >= 0.0);
                PairFeatureTag::SphereBoxFace(axis * 2 + sign_bit)
            }
            2 => PairFeatureTag::SphereBoxEdge(active_mask),
            _ => {
                let mut cm = 0u8;
                for k in 0..3 {
                    if rel[k] >= 0.0 {
                        cm |= 1 << k;
                    }
                }
                PairFeatureTag::SphereBoxCorner(cm)
            }
        };
        PairDistanceEval {
            gap_m: dist - rb,
            normal_a_to_b: n,
            witness_a_m: vec3_add(xa, clamped),
            witness_b_m: vec3_sub(xb, vec3_scale(n, rb)),
            feature_tag: tag,
            near_medial_axis: near_crease,
        }
    } else {
        // Sphere center lies on or inside box: find shallowest face exit.
        let mut best_axis = 0usize;
        let mut best_pen = f64::INFINITY;
        for k in 0..3 {
            let pen = ha[k] - rel[k].abs();
            if pen < best_pen {
                best_pen = pen;
                best_axis = k;
            }
        }
        let mut n = [0.0; 3];
        n[best_axis] = if rel[best_axis] >= 0.0 { 1.0 } else { -1.0 };
        let mut wa = vec3_add(xa, rel);
        wa[best_axis] = xa[best_axis] + n[best_axis] * ha[best_axis];
        PairDistanceEval {
            gap_m: -best_pen - rb,
            normal_a_to_b: n,
            witness_a_m: wa,
            witness_b_m: vec3_sub(xb, vec3_scale(n, rb)),
            feature_tag: PairFeatureTag::SphereBoxFace(
                (best_axis as u8) * 2 + u8::from(n[best_axis] > 0.0),
            ),
            near_medial_axis: true,
        }
    }
}

fn eval_box_box(xa: [f64; 3], ha: [f64; 3], xb: [f64; 3], hb: [f64; 3]) -> PairDistanceEval {
    let sum_h = [ha[0] + hb[0], ha[1] + hb[1], ha[2] + hb[2]];
    let rel = vec3_sub(xb, xa);
    let mut ex = [0.0; 3];
    let mut mask = 0u8;
    let mut near_crease = false;
    for k in 0..3 {
        let gap_k = rel[k].abs() - sum_h[k];
        if gap_k > 0.0 {
            ex[k] = if rel[k] >= 0.0 { gap_k } else { -gap_k };
            mask |= 1 << k;
        }
        if gap_k.abs() < 1.0e-7 * (1.0 + sum_h[k]) {
            near_crease = true;
        }
    }
    let dist = vec3_norm(ex);
    if dist > 1.0e-12 {
        let n = vec3_scale(ex, 1.0 / dist);
        let mut wa = xa;
        let mut wb = xb;
        for k in 0..3 {
            if ex[k] > 0.0 {
                wa[k] += ha[k];
                wb[k] -= hb[k];
            } else if ex[k] < 0.0 {
                wa[k] -= ha[k];
                wb[k] += hb[k];
            } else {
                let lo = (xa[k] - ha[k]).max(xb[k] - hb[k]);
                let hi = (xa[k] + ha[k]).min(xb[k] + hb[k]);
                let mid = 0.5 * (lo + hi);
                wa[k] = mid;
                wb[k] = mid;
            }
        }
        PairDistanceEval {
            gap_m: dist,
            normal_a_to_b: n,
            witness_a_m: wa,
            witness_b_m: wb,
            feature_tag: PairFeatureTag::BoxBox(mask),
            near_medial_axis: near_crease,
        }
    } else {
        let mut best_axis = 0usize;
        let mut best_pen = f64::INFINITY;
        for k in 0..3 {
            let pen = sum_h[k] - rel[k].abs();
            if pen < best_pen {
                best_pen = pen;
                best_axis = k;
            }
        }
        let mut n = [0.0; 3];
        n[best_axis] = if rel[best_axis] >= 0.0 { 1.0 } else { -1.0 };
        let mut wa = xa;
        let mut wb = xb;
        wa[best_axis] += n[best_axis] * ha[best_axis];
        wb[best_axis] -= n[best_axis] * hb[best_axis];
        PairDistanceEval {
            gap_m: -best_pen,
            normal_a_to_b: n,
            witness_a_m: wa,
            witness_b_m: wb,
            feature_tag: PairFeatureTag::BoxBox(1 << best_axis),
            near_medial_axis: true,
        }
    }
}

fn eval_capsule_capsule(
    xa: [f64; 3],
    la: f64,
    ua: [f64; 3],
    ra: f64,
    xb: [f64; 3],
    lb: f64,
    ub: [f64; 3],
    rb: f64,
) -> PairDistanceEval {
    // Exact closest points between segments xa + s*ua (s in [-la, la]) and
    // xb + t*ub (t in [-lb, lb]). Because Q(s, t) = ||r + s*ua - t*ub||^2 is a
    // convex quadratic on the box [-la, la] x [-lb, lb], its global minimum is
    // attained either at the unconstrained stationary point (when feasible) or
    // on one of the four box boundary edges (exact for ALL angles, including
    // nearly-parallel and parallel segments).
    let r = vec3_sub(xa, xb);
    let b = vec3_dot(ua, ub);
    let c = vec3_dot(ua, r);
    let f = vec3_dot(ub, r);
    let denom = 1.0 - b * b;
    let parallel = denom <= 1.0e-12;

    let mut best_s = 0.0_f64;
    let mut best_t = 0.0_f64;
    let mut best_d2 = f64::INFINITY;
    let mut consider = |sc: f64, tc: f64| {
        let pa = vec3_add(xa, vec3_scale(ua, sc));
        let pb = vec3_add(xb, vec3_scale(ub, tc));
        let diff = vec3_sub(pb, pa);
        let d2 = vec3_dot(diff, diff);
        if d2 < best_d2 {
            best_d2 = d2;
            best_s = sc;
            best_t = tc;
        }
    };

    if !parallel {
        let s_unc = (b * f - c) / denom;
        let t_unc = b * s_unc + f;
        if s_unc >= -la && s_unc <= la && t_unc >= -lb && t_unc <= lb {
            consider(s_unc, t_unc);
        }
    }
    // Four box boundary edges: s = ±la (optimal clamped t), t = ±lb (optimal clamped s).
    for sc in [-la, la] {
        let tc = (b * sc + f).clamp(-lb, lb);
        consider(sc, tc);
    }
    for tc in [-lb, lb] {
        let sc = (b * tc - c).clamp(-la, la);
        consider(sc, tc);
    }
    let s = best_s;
    let t = best_t;
    let pa = vec3_add(xa, vec3_scale(ua, s));
    let pb = vec3_add(xb, vec3_scale(ub, t));
    let diff = vec3_sub(pb, pa);
    let dist = vec3_norm(diff);
    let (n, near_center) = if dist > 1.0e-12 {
        (vec3_scale(diff, 1.0 / dist), false)
    } else {
        ([0.0, 0.0, 1.0], true)
    };
    let on_end = u8::from((la > 0.0 && s.abs() >= la) || (lb > 0.0 && t.abs() >= lb));
    PairDistanceEval {
        gap_m: dist - (ra + rb),
        normal_a_to_b: n,
        witness_a_m: vec3_add(pa, vec3_scale(n, ra)),
        witness_b_m: vec3_sub(pb, vec3_scale(n, rb)),
        feature_tag: PairFeatureTag::CapsuleCapsule(on_end),
        near_medial_axis: near_center || parallel,
    }
}

fn eval_capsule_box(
    xa: [f64; 3],
    la: f64,
    ua: [f64; 3],
    ra: f64,
    xb: [f64; 3],
    hb: [f64; 3],
) -> PairDistanceEval {
    // 1D unimodal minimization of dist^2(xa + s*ua, box(xb, hb)) on s in [-la, la]
    // using deterministic golden-section search (exact because squared distance
    // to a convex set along a line is convex!).
    let f_eval = |s: f64| -> f64 {
        let p = vec3_add(xa, vec3_scale(ua, s));
        let mut sq = 0.0;
        for k in 0..3 {
            let d = (p[k] - xb[k]).abs() - hb[k];
            if d > 0.0 {
                sq += d * d;
            }
        }
        sq
    };
    let s_star = if la == 0.0 {
        0.0
    } else {
        let mut lo = -la;
        let mut hi = la;
        let inv_phi = 0.618_033_988_749_894_9_f64;
        let mut c = hi - inv_phi * (hi - lo);
        let mut d = lo + inv_phi * (hi - lo);
        let mut fc = f_eval(c);
        let mut fd = f_eval(d);
        for _ in 0..64 {
            if fc <= fd {
                hi = d;
                d = c;
                fd = fc;
                c = hi - inv_phi * (hi - lo);
                fc = f_eval(c);
            } else {
                lo = c;
                c = d;
                fc = fd;
                d = lo + inv_phi * (hi - lo);
                fd = f_eval(d);
            }
        }
        let mid = 0.5 * (lo + hi);
        let mut best_s = mid;
        let mut best_f = f_eval(mid);
        for endpoint in [-la, la] {
            let fe = f_eval(endpoint);
            if fe < best_f {
                best_f = fe;
                best_s = endpoint;
            }
        }
        best_s
    };
    let spine = vec3_add(xa, vec3_scale(ua, s_star));
    let mut box_eval = swap_pair_eval(eval_box_sphere(xb, hb, spine, ra));
    box_eval.feature_tag = PairFeatureTag::CapsuleBox;
    box_eval
}

/// Rigorous outward-rounded interval enclosure of the continuous pair distance
/// `d(x_a(alpha), x_b(alpha))` for all `alpha in [alpha_lo, alpha_hi]`, where
/// `x_i(alpha) = x_i_start + alpha * dx_i`.
///
/// Soundness guarantee (G0): for every `alpha in [alpha_lo, alpha_hi]`, the
/// exact mathematical signed distance `d_exact(alpha)` lies in the returned
/// `Interval`. Thus `returned.lo() > 0.0` is a computer-verified proof of strict
/// non-intersection across the entire continuous subinterval `[alpha_lo, alpha_hi]`.
pub fn pair_distance_interval(
    shape_a: IpcBodyShape,
    xa0: [f64; 3],
    dxa: [f64; 3],
    shape_b: IpcBodyShape,
    xb0: [f64; 3],
    dxb: [f64; 3],
    alpha_lo: f64,
    alpha_hi: f64,
) -> Result<Interval, IpcBarrierError> {
    shape_a.validate()?;
    shape_b.validate()?;
    if !vec3_is_finite(xa0) || !vec3_is_finite(dxa) {
        return Err(IpcBarrierError::InvalidParameter {
            field: "xa",
            detail: "start position and displacement for body A must be finite".to_owned(),
        });
    }
    if !vec3_is_finite(xb0) || !vec3_is_finite(dxb) {
        return Err(IpcBarrierError::InvalidParameter {
            field: "xb",
            detail: "start position and displacement for body B must be finite".to_owned(),
        });
    }
    if !(alpha_lo.is_finite() && alpha_hi.is_finite() && alpha_lo <= alpha_hi) {
        return Err(IpcBarrierError::InvalidParameter {
            field: "alpha",
            detail: format!("invalid interval [{alpha_lo}, {alpha_hi}]"),
        });
    }
    let alpha = Interval::new(alpha_lo, alpha_hi);
    let pa = [
        Interval::point(xa0[0]) + alpha * Interval::point(dxa[0]),
        Interval::point(xa0[1]) + alpha * Interval::point(dxa[1]),
        Interval::point(xa0[2]) + alpha * Interval::point(dxa[2]),
    ];
    let pb = [
        Interval::point(xb0[0]) + alpha * Interval::point(dxb[0]),
        Interval::point(xb0[1]) + alpha * Interval::point(dxb[1]),
        Interval::point(xb0[2]) + alpha * Interval::point(dxb[2]),
    ];

    // Direct analytic tight interval formulas for core pairs, plus certified
    // dual separating-hyperplane + 1-Lipschitz enclosure for general convex pairs.
    let direct = match (shape_a, shape_b) {
        (IpcBodyShape::Sphere { radius_m: ra }, IpcBodyShape::Sphere { radius_m: rb }) => {
            let dx = pb[0] - pa[0];
            let dy = pb[1] - pa[1];
            let dz = pb[2] - pa[2];
            let d2 = ivl_sqr(dx) + ivl_sqr(dy) + ivl_sqr(dz);
            let dist = Interval::new(d2.lo().max(0.0), d2.hi()).sqrt();
            Some(dist - (Interval::point(ra) + Interval::point(rb)))
        }
        (
            IpcBodyShape::Sphere { radius_m: ra },
            IpcBodyShape::HalfSpace { normal, offset_m },
        ) => {
            let signed = ivl_dot_const(pa, normal) - Interval::point(offset_m);
            Some(signed - Interval::point(ra))
        }
        (IpcBodyShape::HalfSpace { .. }, IpcBodyShape::Sphere { .. }) => {
            return pair_distance_interval(
                shape_b, xb0, dxb, shape_a, xa0, dxa, alpha_lo, alpha_hi,
            );
        }
        (
            IpcBodyShape::AlignedBox { half_extents_m: ha },
            IpcBodyShape::HalfSpace { normal, offset_m },
        ) => {
            let support = Interval::point(ha[0]) * Interval::point(normal[0]).abs()
                + Interval::point(ha[1]) * Interval::point(normal[1]).abs()
                + Interval::point(ha[2]) * Interval::point(normal[2]).abs();
            let signed = ivl_dot_const(pa, normal) - Interval::point(offset_m);
            Some(signed - support)
        }
        (IpcBodyShape::HalfSpace { .. }, IpcBodyShape::AlignedBox { .. }) => {
            return pair_distance_interval(
                shape_b, xb0, dxb, shape_a, xa0, dxa, alpha_lo, alpha_hi,
            );
        }
        (
            IpcBodyShape::Capsule {
                half_length_m,
                axis,
                radius_m,
            },
            IpcBodyShape::HalfSpace { normal, offset_m },
        ) => {
            let proj_abs = (Interval::point(axis[0]) * Interval::point(normal[0])
                + Interval::point(axis[1]) * Interval::point(normal[1])
                + Interval::point(axis[2]) * Interval::point(normal[2]))
            .abs();
            let support = proj_abs * Interval::point(half_length_m) + Interval::point(radius_m);
            let signed = ivl_dot_const(pa, normal) - Interval::point(offset_m);
            Some(signed - support)
        }
        (IpcBodyShape::HalfSpace { .. }, IpcBodyShape::Capsule { .. }) => {
            return pair_distance_interval(
                shape_b, xb0, dxb, shape_a, xa0, dxa, alpha_lo, alpha_hi,
            );
        }
        (
            IpcBodyShape::AlignedBox { half_extents_m: ha },
            IpcBodyShape::Sphere { radius_m: rb },
        ) => Some(interval_box_point_minus_radius(
            pa,
            [
                Interval::point(ha[0]),
                Interval::point(ha[1]),
                Interval::point(ha[2]),
            ],
            pb,
            Interval::point(rb),
        )),
        (IpcBodyShape::Sphere { .. }, IpcBodyShape::AlignedBox { .. }) => {
            return pair_distance_interval(
                shape_b, xb0, dxb, shape_a, xa0, dxa, alpha_lo, alpha_hi,
            );
        }
        (
            IpcBodyShape::AlignedBox { half_extents_m: ha },
            IpcBodyShape::AlignedBox { half_extents_m: hb },
        ) => {
            let hsum = [
                Interval::point(ha[0]) + Interval::point(hb[0]),
                Interval::point(ha[1]) + Interval::point(hb[1]),
                Interval::point(ha[2]) + Interval::point(hb[2]),
            ];
            Some(interval_box_point_minus_radius(pa, hsum, pb, Interval::point(0.0)))
        }
        (
            IpcBodyShape::Capsule {
                half_length_m,
                axis,
                radius_m: ra,
            },
            IpcBodyShape::Sphere { radius_m: rb },
        ) => {
            let (v1, v2) = orthonormal_basis(axis);
            let rel = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let c0 = ivl_dot_const(rel, axis);
            let c1 = ivl_dot_const(rel, v1);
            let c2 = ivl_dot_const(rel, v2);
            let raw0 = c0.abs() - Interval::point(half_length_m);
            let ex0 = Interval::new(raw0.lo().max(0.0), raw0.hi().max(0.0));
            let d2 = ivl_sqr(ex0) + ivl_sqr(c1) + ivl_sqr(c2);
            let dist = Interval::new(d2.lo().max(0.0), d2.hi()).sqrt();
            Some(dist - (Interval::point(ra) + Interval::point(rb)))
        }
        (IpcBodyShape::Sphere { .. }, IpcBodyShape::Capsule { .. }) => {
            return pair_distance_interval(
                shape_b, xb0, dxb, shape_a, xa0, dxa, alpha_lo, alpha_hi,
            );
        }
        (IpcBodyShape::HalfSpace { .. }, IpcBodyShape::HalfSpace { .. }) => {
            return Err(IpcBarrierError::InvalidParameter {
                field: "pair",
                detail: "HalfSpace-HalfSpace pair unsupported".to_owned(),
            });
        }
        _ => None,
    };

    // Also compute the certified separating-hyperplane dual lower bound at the
    // midpoint witness normal (valid for EVERY convex pair, including
    // Capsule-Capsule and Capsule-Box, and can further tighten direct bounds!).
    let alpha_mid = 0.5 * (alpha_lo + alpha_hi);
    let xa_mid = vec3_add(xa0, vec3_scale(dxa, alpha_mid));
    let xb_mid = vec3_add(xb0, vec3_scale(dxb, alpha_mid));
    let mid_eval = pair_distance(shape_a, xa_mid, shape_b, xb_mid)?;
    let dual = certified_dual_separating_enclosure(
        shape_a,
        pa,
        shape_b,
        pb,
        mid_eval.normal_a_to_b,
        mid_eval.gap_m,
        dxa,
        dxb,
        alpha_lo,
        alpha_hi,
    );

    match (direct, dual) {
        (Some(d), Some(u)) => {
            // Both `d` and `u` are mathematically certified enclosures of the
            // same exact value set, so their intersection is also certified and
            // at least as tight as either alone.
            if let Some(inter) = d.intersect(u) {
                Ok(inter)
            } else {
                Ok(d)
            }
        }
        (Some(d), None) => Ok(d),
        (None, Some(u)) => Ok(u),
        (None, None) => {
            // Pure 1-Lipschitz fallback around midpoint witness.
            let dr = vec3_sub(dxb, dxa);
            let dr_norm = (ivl_sqr(Interval::point(dr[0]))
                + ivl_sqr(Interval::point(dr[1]))
                + ivl_sqr(Interval::point(dr[2])))
            .sqrt();
            let half_w = (Interval::point(alpha_hi) - Interval::point(alpha_lo))
                * Interval::point(0.5);
            let lip = half_w * dr_norm;
            let mid_ivl = Interval::point(mid_eval.gap_m);
            Ok(Interval::new(
                (mid_ivl - lip).lo(),
                (mid_ivl + lip).hi(),
            ))
        }
    }
}

fn interval_box_point_minus_radius(
    pa: [Interval; 3],
    ha: [Interval; 3],
    pb: [Interval; 3],
    rb: Interval,
) -> Interval {
    let mut ex_sq = Interval::point(0.0);
    let mut raw_max_lo = f64::NEG_INFINITY;
    for k in 0..3 {
        let raw = (pb[k] - pa[k]).abs() - ha[k];
        if raw.lo() > raw_max_lo {
            raw_max_lo = raw.lo();
        }
        let ex = Interval::new(raw.lo().max(0.0), raw.hi().max(0.0));
        ex_sq = ex_sq + ivl_sqr(ex);
    }
    let ext_dist = Interval::new(ex_sq.lo().max(0.0), ex_sq.hi()).sqrt();
    let hi = (ext_dist - rb).hi();
    let lo = if ex_sq.lo() > 0.0 {
        (ext_dist - rb).lo()
    } else {
        (Interval::point(raw_max_lo.min(0.0)) - rb).lo()
    };
    Interval::new(lo.min(hi), hi)
}

#[allow(clippy::too_many_arguments)]
fn certified_dual_separating_enclosure(
    shape_a: IpcBodyShape,
    pa: [Interval; 3],
    shape_b: IpcBodyShape,
    pb: [Interval; 3],
    dir_a_to_b: [f64; 3],
    mid_gap_m: f64,
    dxa: [f64; 3],
    dxb: [f64; 3],
    alpha_lo: f64,
    alpha_hi: f64,
) -> Option<Interval> {
    let u_norm_sq = ivl_sqr(Interval::point(dir_a_to_b[0]))
        + ivl_sqr(Interval::point(dir_a_to_b[1]))
        + ivl_sqr(Interval::point(dir_a_to_b[2]));
    if u_norm_sq.lo() <= 1.0e-24 {
        return None;
    }
    let u_norm = u_norm_sq.sqrt();
    let max_a = shape_support_max_interval(shape_a, pa, dir_a_to_b, u_norm)?;
    let min_b = shape_support_min_interval(shape_b, pb, dir_a_to_b, u_norm)?;
    let sep = min_b - max_a;
    // Upper bound via 1-Lipschitz translation bound from the midpoint gap.
    let dr = vec3_sub(dxb, dxa);
    let dr_norm = (ivl_sqr(Interval::point(dr[0]))
        + ivl_sqr(Interval::point(dr[1]))
        + ivl_sqr(Interval::point(dr[2])))
    .sqrt();
    let half_w = (Interval::point(alpha_hi) - Interval::point(alpha_lo)) * Interval::point(0.5);
    let lip = half_w * dr_norm;
    let hi = (Interval::point(mid_gap_m) + lip).hi();
    // Always use the pure outward-rounded dual hyperplane lower bound so
    // `lo > 0.0` can NEVER rely on non-interval floating-point `mid_gap_m`.
    let lo = (sep / u_norm).lo();
    Some(Interval::new(lo.min(hi), hi.max(lo)))
}

fn shape_support_max_interval(
    shape: IpcBodyShape,
    p: [Interval; 3],
    u: [f64; 3],
    u_norm: Interval,
) -> Option<Interval> {
    let base = ivl_dot_const(p, u);
    match shape {
        IpcBodyShape::Sphere { radius_m } => Some(base + Interval::point(radius_m) * u_norm),
        IpcBodyShape::AlignedBox { half_extents_m } => {
            let ext = Interval::point(half_extents_m[0]) * Interval::point(u[0]).abs()
                + Interval::point(half_extents_m[1]) * Interval::point(u[1]).abs()
                + Interval::point(half_extents_m[2]) * Interval::point(u[2]).abs();
            Some(base + ext)
        }
        IpcBodyShape::Capsule {
            half_length_m,
            axis,
            radius_m,
        } => {
            let ax = (Interval::point(axis[0]) * Interval::point(u[0])
                + Interval::point(axis[1]) * Interval::point(u[1])
                + Interval::point(axis[2]) * Interval::point(u[2]))
            .abs();
            Some(base + ax * Interval::point(half_length_m) + Interval::point(radius_m) * u_norm)
        }
        IpcBodyShape::HalfSpace { .. } => None,
    }
}

fn shape_support_min_interval(
    shape: IpcBodyShape,
    p: [Interval; 3],
    u: [f64; 3],
    u_norm: Interval,
) -> Option<Interval> {
    let base = ivl_dot_const(p, u);
    match shape {
        IpcBodyShape::Sphere { radius_m } => Some(base - Interval::point(radius_m) * u_norm),
        IpcBodyShape::AlignedBox { half_extents_m } => {
            let ext = Interval::point(half_extents_m[0]) * Interval::point(u[0]).abs()
                + Interval::point(half_extents_m[1]) * Interval::point(u[1]).abs()
                + Interval::point(half_extents_m[2]) * Interval::point(u[2]).abs();
            Some(base - ext)
        }
        IpcBodyShape::Capsule {
            half_length_m,
            axis,
            radius_m,
        } => {
            let ax = (Interval::point(axis[0]) * Interval::point(u[0])
                + Interval::point(axis[1]) * Interval::point(u[1])
                + Interval::point(axis[2]) * Interval::point(u[2]))
            .abs();
            Some(base - ax * Interval::point(half_length_m) - Interval::point(radius_m) * u_norm)
        }
        IpcBodyShape::HalfSpace { .. } => None,
    }
}

/// Configuration for a body-body IPC smooth barrier step.
#[derive(Clone, Debug, PartialEq)]
pub struct IpcBarrierStepConfig {
    /// Log-barrier stiffness and activation distance.
    pub barrier: LogBarrier,
    /// Step size `dt > 0` `[s]`.
    pub dt_s: f64,
    /// Enable lagged smoothed Coulomb friction (`mu > 0` pairs).
    pub enable_friction: bool,
    /// Friction velocity smoothing threshold `eps_v_m_s > 0` `[m/s]`
    /// (converted to displacement threshold `eps_x = eps_v_m_s * dt_s`).
    pub friction_eps_v_m_s: f64,
    /// Maximum lagged-friction outer rounds (`>= 1`).
    pub max_friction_rounds: u32,
    /// Friction combining rule across pairs.
    pub friction_combine: PairFrictionCombine,
    /// Maximum Newton iterations per friction round (`>= 1`).
    pub max_newton_iters: u32,
    /// Newton force-residual convergence tolerance `[N]`.
    pub newton_tol_n: f64,
    /// Maximum Armijo line-search halvings per Newton iteration.
    pub max_line_search_steps: u32,
    /// Armijo sufficient-decrease parameter `c1 in (0, 0.5)`.
    pub armijo_c1: f64,
    /// Maximum candidate pairs admitted by the conservative broad phase.
    pub max_candidate_pairs: usize,
    /// Maximum interval-CCD bisections per pair per line search.
    pub ccd_max_subdivisions: usize,
    /// Safety factor applied to a detected CCD impact bound `alpha_toi` in `(0, 1)`.
    pub ccd_safety_factor: f64,
    /// If true, return `Err(CandidateBudgetExhausted)` instead of running with a
    /// truncated set and withholding the non-intersection certificate.
    pub fail_closed_on_candidate_budget: bool,
    /// Diagnostic toggle: if false, skips CCD clamping so precondition-violation
    /// fixtures can verify that non-intersection claims are honestly withheld.
    pub enable_ccd_filter: bool,
}

impl Default for IpcBarrierStepConfig {
    fn default() -> Self {
        Self {
            barrier: LogBarrier {
                kappa: 1.0e5,
                dhat: 1.0e-2,
            },
            dt_s: 1.0e-3,
            enable_friction: true,
            friction_eps_v_m_s: 1.0e-3,
            max_friction_rounds: 20,
            friction_combine: PairFrictionCombine::GeometricMean,
            max_newton_iters: 40,
            newton_tol_n: 1.0e-8,
            max_line_search_steps: 32,
            armijo_c1: 1.0e-4,
            max_candidate_pairs: 4096,
            ccd_max_subdivisions: 48,
            ccd_safety_factor: 0.8,
            fail_closed_on_candidate_budget: false,
            enable_ccd_filter: true,
        }
    }
}

impl IpcBarrierStepConfig {
    /// Validate configuration parameters.
    pub fn validate(&self) -> Result<(), IpcBarrierError> {
        self.barrier.validate()?;
        if !(self.dt_s.is_finite() && self.dt_s > 0.0) {
            return Err(IpcBarrierError::InvalidParameter {
                field: "dt_s",
                detail: format!("must be finite and > 0, got {}", self.dt_s),
            });
        }
        if self.enable_friction {
            if !(self.friction_eps_v_m_s.is_finite() && self.friction_eps_v_m_s > 0.0) {
                return Err(IpcBarrierError::InvalidParameter {
                    field: "friction_eps_v_m_s",
                    detail: format!("must be finite and > 0, got {}", self.friction_eps_v_m_s),
                });
            }
            if self.max_friction_rounds == 0 {
                return Err(IpcBarrierError::InvalidParameter {
                    field: "max_friction_rounds",
                    detail: "must be >= 1 when friction is enabled".to_owned(),
                });
            }
        }
        if self.max_newton_iters == 0 {
            return Err(IpcBarrierError::InvalidParameter {
                field: "max_newton_iters",
                detail: "must be >= 1".to_owned(),
            });
        }
        if !(self.newton_tol_n.is_finite() && self.newton_tol_n > 0.0) {
            return Err(IpcBarrierError::InvalidParameter {
                field: "newton_tol_n",
                detail: format!("must be finite and > 0, got {}", self.newton_tol_n),
            });
        }
        if self.max_line_search_steps == 0 {
            return Err(IpcBarrierError::InvalidParameter {
                field: "max_line_search_steps",
                detail: "must be >= 1".to_owned(),
            });
        }
        if !(self.armijo_c1.is_finite() && self.armijo_c1 > 0.0 && self.armijo_c1 < 0.5) {
            return Err(IpcBarrierError::InvalidParameter {
                field: "armijo_c1",
                detail: format!("must lie in (0, 0.5), got {}", self.armijo_c1),
            });
        }
        if self.ccd_max_subdivisions == 0 {
            return Err(IpcBarrierError::InvalidParameter {
                field: "ccd_max_subdivisions",
                detail: "must be >= 1".to_owned(),
            });
        }
        if !(self.ccd_safety_factor.is_finite()
            && self.ccd_safety_factor > 0.0
            && self.ccd_safety_factor < 1.0)
        {
            return Err(IpcBarrierError::InvalidParameter {
                field: "ccd_safety_factor",
                detail: format!("must lie in (0, 1), got {}", self.ccd_safety_factor),
            });
        }
        Ok(())
    }
}

/// Frozen lagged friction data captured at the start of an outer friction round.
#[derive(Clone, Debug, PartialEq)]
pub struct LaggedPairFriction {
    /// First body index (`a < b`).
    pub body_a: usize,
    /// Second body index.
    pub body_b: usize,
    /// Combined Coulomb coefficient `mu >= 0`.
    pub mu: f64,
    /// Lagged normal barrier force magnitude `lambda = -b'(d) >= 0` `[N]`.
    pub normal_force_n: f64,
    /// Unit contact normal pointing `a -> b`.
    pub normal_a_to_b: [f64; 3],
    /// Orthonormal tangent basis vector 1.
    pub tangent_1: [f64; 3],
    /// Orthonormal tangent basis vector 2.
    pub tangent_2: [f64; 3],
}

impl LaggedPairFriction {
    /// Relative tangential displacement `[u1, u2]` `[m]` of `b` relative to `a`
    /// with respect to `ref_pos`.
    #[must_use]
    pub fn relative_tangent_slip(
        &self,
        pos: &[[f64; 3]],
        ref_pos: &[[f64; 3]],
    ) -> [f64; 2] {
        let da = vec3_sub(pos[self.body_a], ref_pos[self.body_a]);
        let db = vec3_sub(pos[self.body_b], ref_pos[self.body_b]);
        let rel = vec3_sub(db, da);
        [
            vec3_dot(rel, self.tangent_1),
            vec3_dot(rel, self.tangent_2),
        ]
    }
}

/// Snapshot of one active barrier/friction pair for differentiability tracking
/// and structured audit logs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActiveFeatureSnapshot {
    /// First body ID.
    pub body_a_id: u64,
    /// Second body ID.
    pub body_b_id: u64,
    /// Pointwise gap `[m]`.
    pub gap_m: f64,
    /// Geometric feature tag at witness.
    pub feature_tag: PairFeatureTag,
    /// Near medial axis / non-smooth crease indicator.
    pub near_medial_axis: bool,
    /// Whether lagged friction is sticking (`Some(true)`), sliding (`Some(false)`),
    /// or inactive (`None`).
    pub friction_sticking: Option<bool>,
}

/// Reason a local smooth sensitivity claim must be withheld.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SensitivityNoClaimReason {
    /// Active barrier contact set changed (contact entered or exited `(0, dhat)`).
    ContactTopologyChanged,
    /// Closest-point geometric feature changed (e.g., face to edge/corner).
    FeatureTransitioned,
    /// Witness lies near a medial axis or non-smooth geometric crease.
    NearMedialAxis,
    /// Frictional pair switched between stick and slip regimes.
    FrictionModeChanged,
    /// Step did not converge within Newton / friction budgets.
    OptimizationUnconverged,
}

/// Honest local differentiability classification for a step or state evaluation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SensitivityDisposition {
    /// Active features and friction modes stayed fixed inside their smooth
    /// interior; analytic gradients match finite differences locally.
    LocalSmoothVerified,
    /// Generalized / set-valued sensitivities are required; smooth local claim
    /// is explicitly withheld.
    NoClaimGeneralizedNeeded {
        /// Sorted list of concrete regime-change reasons.
        reasons: Vec<SensitivityNoClaimReason>,
    },
}

/// Five explicit preconditions governing conditional non-intersection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NonIntersectionPreconditions {
    /// Every pair satisfied interval-verified `d_lo > 0` at step entry.
    pub initially_admissible: bool,
    /// Conservative broad-phase candidate set completed without budget truncation.
    pub conservative_candidate_set: bool,
    /// Interval-checked CCD line-search filter was enabled and respected on every accepted iterate.
    pub ccd_limited_steps_accepted: bool,
    /// Newton and lagged-friction optimization converged within tolerances and budgets.
    pub optimization_converged: bool,
    /// Independent post-step outward-rounded interval check over ALL pairs confirmed `d_lo > 0`.
    pub post_step_interval_verified: bool,
}

impl NonIntersectionPreconditions {
    /// Collect all unsatisfied precondition names in deterministic order.
    #[must_use]
    pub fn failed_names(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if !self.initially_admissible {
            out.push("initially_admissible");
        }
        if !self.conservative_candidate_set {
            out.push("conservative_candidate_set");
        }
        if !self.ccd_limited_steps_accepted {
            out.push("ccd_limited_steps_accepted");
        }
        if !self.optimization_converged {
            out.push("optimization_converged");
        }
        if !self.post_step_interval_verified {
            out.push("post_step_interval_verified");
        }
        out
    }

    /// True iff all five preconditions hold.
    #[must_use]
    pub const fn all_satisfied(&self) -> bool {
        self.initially_admissible
            && self.conservative_candidate_set
            && self.ccd_limited_steps_accepted
            && self.optimization_converged
            && self.post_step_interval_verified
    }
}

/// Disposition of the conditional non-intersection claim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NonIntersectionDisposition {
    /// Non-intersection is certified conditionally under all five checked preconditions.
    ConditionalVerified,
    /// Non-intersection claim is explicitly withheld because one or more
    /// preconditions did not hold.
    Withheld {
        /// Deterministic list of failed preconditions.
        failed_preconditions: Vec<&'static str>,
    },
}

/// Conditional non-intersection certificate produced by every IPC barrier step.
#[derive(Clone, Debug, PartialEq)]
pub struct NonIntersectionCertificate {
    /// Honest disposition (`ConditionalVerified` vs `Withheld`).
    pub disposition: NonIntersectionDisposition,
    /// Individual precondition flags.
    pub preconditions: NonIntersectionPreconditions,
    /// Minimum pointwise gap across all pairs at the end of the step `[m]`.
    pub min_pointwise_gap_m: f64,
    /// Minimum outward-rounded interval lower bound across all pairs over the
    /// continuous step segment `[x_n, x_{n+1}]` `[m]`.
    pub min_interval_gap_lo_m: f64,
    /// Number of all-pairs independent interval checks executed at post-step verification.
    pub verified_pair_count: usize,
}

/// Measured energy behavior receipt for one IPC barrier step.
///
/// The smooth log-barrier lane is nearly elastic by construction in the absence
/// of friction (subject only to Backward-Euler numerical dissipation
/// `0.5 * m * ||v_{n+1} - v_n||^2` and barrier energy storage); this receipt
/// measures each term directly rather than assuming exact elasticity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IpcEnergyReceipt {
    /// Initial kinetic energy `sum 0.5 m ||v_n||^2` `[J]`.
    pub kinetic_before_j: f64,
    /// Final kinetic energy `sum 0.5 m ||v_{n+1}||^2` `[J]`.
    pub kinetic_after_j: f64,
    /// Initial barrier potential energy `sum b(d_n)` `[J]`.
    pub barrier_before_j: f64,
    /// Final barrier potential energy `sum b(d_{n+1})` `[J]`.
    pub barrier_after_j: f64,
    /// External force work `sum f_ext . (x_{n+1} - x_n)` `[J]`.
    pub external_work_j: f64,
    /// Non-negative endpoint frictional dissipation work `sum F_fric . u_t` `[J]`.
    pub friction_dissipation_j: f64,
    /// Implicit Backward-Euler algorithmic dissipation `sum 0.5 m ||v_{n+1} - v_n||^2` `[J]`.
    pub backward_euler_dissipation_j: f64,
}

impl IpcEnergyReceipt {
    /// Net mechanical + barrier energy change minus external work `[J]`.
    #[must_use]
    pub fn net_energy_change_j(&self) -> f64 {
        (self.kinetic_after_j + self.barrier_after_j)
            - (self.kinetic_before_j + self.barrier_before_j)
            - self.external_work_j
    }
}

/// Per-iteration structured trace entry (for auditing barrier gaps, CCD clamps,
/// and active features).
#[derive(Clone, Debug, PartialEq)]
pub struct IpcNewtonTraceRow {
    /// Outer lagged-friction round index (0-based).
    pub friction_round: u32,
    /// Inner Newton iteration index (0-based).
    pub newton_iter: u32,
    /// Residual infinity-norm `[N]` before update.
    pub residual_inf_n: f64,
    /// Certified CCD step ceiling `alpha_max in (0, 1]`.
    pub ccd_alpha_max: f64,
    /// Accepted Armijo step size `alpha in (0, alpha_max]`.
    pub accepted_alpha: f64,
    /// Minimum pointwise gap across candidate pairs after this iterate `[m]`.
    pub min_gap_m: f64,
    /// Number of active barrier pairs (`d < dhat`) after this iterate.
    pub active_barrier_pairs: usize,
}

/// Full structured receipt returned by [`step_ipc_barrier`].
#[derive(Clone, Debug, PartialEq)]
pub struct IpcStepReceipt {
    /// Pinned literature provenance.
    pub reference_pins: [IpcReferencePin; 2],
    /// Conditional non-intersection certificate.
    pub non_intersection: NonIntersectionCertificate,
    /// Local differentiability / sensitivity disposition.
    pub sensitivity: SensitivityDisposition,
    /// Measured energy balance receipt.
    pub energy: IpcEnergyReceipt,
    /// Total Newton iterations executed across all friction rounds.
    pub total_newton_iters: u32,
    /// Total lagged-friction outer rounds executed.
    pub friction_rounds_executed: u32,
    /// Number of CCD line-search clamps where `ccd_alpha_max < 1.0`.
    pub ccd_clamp_count: u32,
    /// Final residual infinity-norm `[N]`.
    pub final_residual_inf_n: f64,
    /// Conservative broad-phase candidate pairs discovered.
    pub candidate_pair_count: usize,
    /// Active barrier/friction feature snapshots at step completion.
    pub active_features: Vec<ActiveFeatureSnapshot>,
    /// Per-iteration trace log (gaps, CCD clamps, residuals).
    pub trace: Vec<IpcNewtonTraceRow>,
    /// Deterministic BLAKE3 digest of key receipt fields.
    pub digest: ContentHash,
}

/// Output of [`evaluate_potential_and_gradient`], enabling direct finite-difference
/// verification of analytic barrier and friction gradients in fixed-feature regimes.
#[derive(Clone, Debug, PartialEq)]
pub struct PotentialEval {
    /// Total incremental potential `E(x)` `[J]` (inertia + barrier + lagged friction).
    pub total_energy_j: f64,
    /// Barrier potential component `sum b(d)` `[J]`.
    pub barrier_energy_j: f64,
    /// Lagged friction potential component `sum mu * lambda * f0(||u_t||)` `[J]`.
    pub friction_energy_j: f64,
    /// Analytic gradient `grad_x E` `[N]` for every body (zero for static bodies).
    pub gradient_n: Vec<[f64; 3]>,
    /// Active barrier/friction features observed at `positions`.
    pub active_features: Vec<ActiveFeatureSnapshot>,
    /// Local sensitivity disposition at this state (marks medial-axis proximity).
    pub sensitivity: SensitivityDisposition,
}

/// Evaluate exact incremental potential `E(x)` and analytic gradient `grad_x E(x)`
/// for `bodies` at trial `positions`, using `x_tilde` predictors and optional
/// frozen `lagged_friction` entries.
pub fn evaluate_potential_and_gradient(
    bodies: &[IpcBody],
    positions: &[[f64; 3]],
    reference_positions: &[[f64; 3]],
    x_tilde: &[[f64; 3]],
    pairs: &[(usize, usize)],
    barrier: LogBarrier,
    dt_s: f64,
    lagged_friction: &[LaggedPairFriction],
    friction_mollifier: Option<IpcFrictionMollifier>,
) -> Result<PotentialEval, IpcBarrierError> {
    barrier.validate()?;
    if !(dt_s.is_finite() && dt_s > 0.0) {
        return Err(IpcBarrierError::InvalidParameter {
            field: "dt_s",
            detail: format!("must be finite and > 0, got {dt_s}"),
        });
    }
    let n = bodies.len();
    if positions.len() != n || reference_positions.len() != n || x_tilde.len() != n {
        return Err(IpcBarrierError::InvalidParameter {
            field: "positions",
            detail: "positions, reference_positions, and x_tilde must match bodies.len()".to_owned(),
        });
    }
    let inv_dt2 = 1.0 / (dt_s * dt_s);
    let mut grad = vec![[0.0; 3]; n];
    let mut inertia_energy = 0.0;
    for i in 0..n {
        if bodies[i].is_static {
            continue;
        }
        let d = vec3_sub(positions[i], x_tilde[i]);
        let coef = bodies[i].mass_kg * inv_dt2;
        inertia_energy += 0.5 * coef * vec3_dot(d, d);
        grad[i] = vec3_scale(d, coef);
    }

    let mut barrier_energy = 0.0;
    let mut active_features = Vec::new();
    let mut near_medial = false;

    for &(ia, ib) in pairs {
        let ev = pair_distance(
            bodies[ia].shape,
            positions[ia],
            bodies[ib].shape,
            positions[ib],
        )?;
        if ev.gap_m <= 0.0 {
            return Err(IpcBarrierError::InitialPenetration {
                body_a: ia,
                body_b: ib,
                gap_m: ev.gap_m,
            });
        }
        if ev.gap_m < barrier.dhat {
            barrier_energy += barrier.value(ev.gap_m);
            let b1 = barrier.d1(ev.gap_m);
            // grad_{x_a} d = -n, grad_{x_b} d = +n.
            let g_a = vec3_scale(ev.normal_a_to_b, -b1);
            let g_b = vec3_scale(ev.normal_a_to_b, b1);
            if !bodies[ia].is_static {
                grad[ia] = vec3_add(grad[ia], g_a);
            }
            if !bodies[ib].is_static {
                grad[ib] = vec3_add(grad[ib], g_b);
            }
            if ev.near_medial_axis {
                near_medial = true;
            }
            active_features.push(ActiveFeatureSnapshot {
                body_a_id: bodies[ia].id,
                body_b_id: bodies[ib].id,
                gap_m: ev.gap_m,
                feature_tag: ev.feature_tag,
                near_medial_axis: ev.near_medial_axis,
                friction_sticking: None,
            });
        }
    }

    let mut friction_energy = 0.0;
    if let Some(moll) = friction_mollifier {
        for lf in lagged_friction {
            let coef = lf.mu * lf.normal_force_n;
            if coef <= 0.0 {
                continue;
            }
            let u_t = lf.relative_tangent_slip(positions, reference_positions);
            let u = det::sqrt(u_t[0] * u_t[0] + u_t[1] * u_t[1]);
            friction_energy += coef * moll.f0(u);
            let scale = coef * moll.f1_over_u(u);
            // grad_{x_b} D = scale * (u1 * t1 + u2 * t2); grad_{x_a} D = -grad_{x_b} D.
            let g_b = vec3_add(
                vec3_scale(lf.tangent_1, scale * u_t[0]),
                vec3_scale(lf.tangent_2, scale * u_t[1]),
            );
            if !bodies[lf.body_a].is_static {
                grad[lf.body_a] = vec3_sub(grad[lf.body_a], g_b);
            }
            if !bodies[lf.body_b].is_static {
                grad[lf.body_b] = vec3_add(grad[lf.body_b], g_b);
            }
            let sticking = moll.is_sticking(u);
            if let Some(slot) = active_features.iter_mut().find(|af| {
                af.body_a_id == bodies[lf.body_a].id && af.body_b_id == bodies[lf.body_b].id
            }) {
                slot.friction_sticking = Some(sticking);
            }
        }
    }

    let sensitivity = if near_medial {
        SensitivityDisposition::NoClaimGeneralizedNeeded {
            reasons: vec![SensitivityNoClaimReason::NearMedialAxis],
        }
    } else {
        SensitivityDisposition::LocalSmoothVerified
    };

    Ok(PotentialEval {
        total_energy_j: inertia_energy + barrier_energy + friction_energy,
        barrier_energy_j: barrier_energy,
        friction_energy_j: friction_energy,
        gradient_n: grad,
        active_features,
        sensitivity,
    })
}

/// Advance `bodies` by one implicit Backward-Euler IPC smooth barrier step with
/// conservative broad-phase candidate certification, interval-checked
/// CCD-limited filtered line search, lagged smoothed Coulomb friction, and an
/// independent post-step all-pairs interval non-intersection audit.
///
/// On error (validation failure, initial penetration, strict budget exhaustion,
/// linear solve failure, or cancellation), `bodies` is left untouched (atomic
/// rollback).
pub fn step_ipc_barrier(
    bodies: &mut [IpcBody],
    cfg: &IpcBarrierStepConfig,
    cx: &Cx<'_>,
) -> Result<IpcStepReceipt, IpcBarrierError> {
    cfg.validate()?;
    if cx.is_cancel_requested() {
        return Err(IpcBarrierError::Cancelled);
    }
    if bodies.len() > MAX_IPC_BARRIER_BODIES {
        return Err(IpcBarrierError::TooManyBodies {
            bodies: bodies.len(),
            max: MAX_IPC_BARRIER_BODIES,
        });
    }
    let mut seen_ids = BTreeSet::new();
    for b in bodies.iter() {
        b.validate()?;
        if !seen_ids.insert(b.id) {
            return Err(IpcBarrierError::DuplicateBodyId { id: b.id });
        }
    }

    let n = bodies.len();
    let ref_pos: Vec<[f64; 3]> = bodies.iter().map(|b| b.position_m).collect();
    let v_before: Vec<[f64; 3]> = bodies.iter().map(|b| b.velocity_m_s).collect();

    let mollifier = if cfg.enable_friction {
        Some(IpcFrictionMollifier::new(cfg.friction_eps_v_m_s * cfg.dt_s)?)
    } else {
        None
    };

    // 1. Check initial admissibility across ALL non-(static, static) pairs via
    //    outward-rounded interval arithmetic.
    let mut initial_barrier_j = 0.0;
    let initially_admissible = true;
    let mut initial_active_features = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            if bodies[i].is_static && bodies[j].is_static {
                continue;
            }
            if cx.is_cancel_requested() {
                return Err(IpcBarrierError::Cancelled);
            }
            let gap_ivl = pair_distance_interval(
                bodies[i].shape,
                ref_pos[i],
                [0.0; 3],
                bodies[j].shape,
                ref_pos[j],
                [0.0; 3],
                0.0,
                0.0,
            )?;
            let ev = pair_distance(bodies[i].shape, ref_pos[i], bodies[j].shape, ref_pos[j])?;
            if gap_ivl.lo() <= 0.0 || ev.gap_m <= 0.0 {
                return Err(IpcBarrierError::InitialPenetration {
                    body_a: i,
                    body_b: j,
                    gap_m: ev.gap_m.min(gap_ivl.lo()),
                });
            }
            if ev.gap_m < cfg.barrier.dhat {
                initial_barrier_j += cfg.barrier.value(ev.gap_m);
                let init_stick = mollifier.and_then(|moll| {
                    let mu = cfg
                        .friction_combine
                        .combine(bodies[i].friction_mu, bodies[j].friction_mu);
                    if mu <= 0.0 {
                        return None;
                    }
                    let (t1, t2) = orthonormal_basis(ev.normal_a_to_b);
                    let v_rel = vec3_sub(bodies[j].velocity_m_s, bodies[i].velocity_m_s);
                    let u1 = vec3_dot(v_rel, t1) * cfg.dt_s;
                    let u2 = vec3_dot(v_rel, t2) * cfg.dt_s;
                    let u = det::sqrt(u1 * u1 + u2 * u2);
                    Some(moll.is_sticking(u))
                });
                initial_active_features.push(ActiveFeatureSnapshot {
                    body_a_id: bodies[i].id,
                    body_b_id: bodies[j].id,
                    gap_m: ev.gap_m,
                    feature_tag: ev.feature_tag,
                    near_medial_axis: ev.near_medial_axis,
                    friction_sticking: init_stick,
                });
            }
        }
    }

    // Map dynamic bodies to contiguous dense DOF indices `0..3*n_dyn`.
    let mut dyn_indices = Vec::new();
    let mut body_to_dyn = vec![None; n];
    for (idx, b) in bodies.iter().enumerate() {
        if !b.is_static {
            body_to_dyn[idx] = Some(dyn_indices.len());
            dyn_indices.push(idx);
        }
    }
    let n_dyn = dyn_indices.len();
    let ndof = 3 * n_dyn;

    // Predictor positions x_tilde = x_n + dt * v_n + dt^2 * m^-1 * f_ext.
    let dt = cfg.dt_s;
    let dt2 = dt * dt;
    let mut x_tilde = ref_pos.clone();
    let mut kinetic_before_j = 0.0;
    for &i in &dyn_indices {
        let m = bodies[i].mass_kg;
        let v = bodies[i].velocity_m_s;
        kinetic_before_j += 0.5 * m * vec3_dot(v, v);
        let acc = vec3_scale(bodies[i].external_force_n, 1.0 / m);
        x_tilde[i] = vec3_add(
            ref_pos[i],
            vec3_add(vec3_scale(v, dt), vec3_scale(acc, dt2)),
        );
    }

    // 2. Conservative broad-phase candidate set inflated by swept motion + 2 * dhat.
    let (candidates, candidate_set_complete) =
        build_conservative_candidates(bodies, &ref_pos, &x_tilde, cfg, cx)?;

    // Fast path: zero dynamic bodies.
    if n_dyn == 0 {
        let cert = verify_post_step_non_intersection(
            bodies,
            &ref_pos,
            &ref_pos,
            &candidates,
            cfg.barrier.dhat,
            NonIntersectionPreconditions {
                initially_admissible,
                conservative_candidate_set: candidate_set_complete,
                ccd_limited_steps_accepted: cfg.enable_ccd_filter,
                optimization_converged: true,
                post_step_interval_verified: false, // filled in by verifier
            },
            cx,
        )?;
        let energy = IpcEnergyReceipt {
            kinetic_before_j: 0.0,
            kinetic_after_j: 0.0,
            barrier_before_j: initial_barrier_j,
            barrier_after_j: initial_barrier_j,
            external_work_j: 0.0,
            friction_dissipation_j: 0.0,
            backward_euler_dissipation_j: 0.0,
        };
        let digest = compute_receipt_digest(&cert, &energy, 0, 0, 0.0);
        return Ok(IpcStepReceipt {
            reference_pins: IPC_REFERENCE_PINS,
            non_intersection: cert,
            sensitivity: SensitivityDisposition::LocalSmoothVerified,
            energy,
            total_newton_iters: 0,
            friction_rounds_executed: 0,
            ccd_clamp_count: 0,
            final_residual_inf_n: 0.0,
            candidate_pair_count: candidates.len(),
            active_features: initial_active_features,
            trace: Vec::new(),
            digest,
        });
    }

    // 3. Outer lagged-friction loop + inner damped/projected Newton with
    //    interval-checked CCD-limited filtered line search.
    let outer_rounds = if cfg.enable_friction {
        cfg.max_friction_rounds
    } else {
        1
    };

    let mut pos = ref_pos.clone();
    let mut lagged_friction: Vec<LaggedPairFriction> = Vec::new();
    let mut trace = Vec::new();
    let mut total_newton_iters = 0u32;
    let mut friction_rounds_executed = 0u32;
    let mut ccd_clamp_count = 0u32;
    let mut all_ccd_steps_certified = cfg.enable_ccd_filter;
    let mut converged = false;
    let mut final_residual_inf_n = f64::INFINITY;

    let inv_dt2 = 1.0 / dt2;
    let mut hessian = vec![0.0; ndof * ndof];
    let mut rhs = vec![0.0; ndof];
    let mut dx_flat = vec![0.0; ndof];
    let mut dx_bodies = vec![[0.0; 3]; n];

    let mut prev_ref_res_inf = f64::INFINITY;
    let mut next_lagged: Option<Vec<LaggedPairFriction>> = None;

    for round in 0..outer_rounds {
        if cx.is_cancel_requested() {
            return Err(IpcBarrierError::Cancelled);
        }
        friction_rounds_executed = round + 1;
        // Capture frozen friction basis & normal forces from current admissible state.
        if cfg.enable_friction {
            lagged_friction = if let Some(prev) = next_lagged.take() {
                prev
            } else {
                capture_lagged_friction(
                    bodies,
                    &pos,
                    &candidates,
                    cfg.barrier,
                    cfg.friction_combine,
                )?
            };
        }

        let mut inner_converged = false;
        for iter in 0..cfg.max_newton_iters {
            if cx.is_cancel_requested() {
                return Err(IpcBarrierError::Cancelled);
            }
            let eval = evaluate_potential_and_gradient(
                bodies,
                &pos,
                &ref_pos,
                &x_tilde,
                &candidates,
                cfg.barrier,
                dt,
                &lagged_friction,
                mollifier,
            )?;
            let mut res_inf = 0.0_f64;
            for &bi in &dyn_indices {
                for k in 0..3 {
                    let a = eval.gradient_n[bi][k].abs();
                    if a > res_inf {
                        res_inf = a;
                    }
                }
            }
            final_residual_inf_n = res_inf;
            if res_inf <= cfg.newton_tol_n {
                inner_converged = true;
                break;
            }

            // Assemble SPD-projected global Hessian H (inertia + PSD barrier + PSD friction).
            hessian.fill(0.0);
            for (di, &bi) in dyn_indices.iter().enumerate() {
                let diag_m = bodies[bi].mass_kg * inv_dt2;
                for k in 0..3 {
                    let row = 3 * di + k;
                    hessian[row * ndof + row] = diag_m;
                    rhs[row] = -eval.gradient_n[bi][k];
                }
            }
            // Add PSD barrier Hessian terms: b''(d) * n * n^T (exact for planes,
            // standard IPC PSD projection for curved surfaces).
            for &(ia, ib) in &candidates {
                let ev = pair_distance(bodies[ia].shape, pos[ia], bodies[ib].shape, pos[ib])?;
                if ev.gap_m < cfg.barrier.dhat {
                    let b2 = cfg.barrier.d2(ev.gap_m).max(0.0);
                    let n_vec = ev.normal_a_to_b;
                    let mut block = [[0.0; 3]; 3];
                    for r in 0..3 {
                        for c in 0..3 {
                            block[r][c] = b2 * n_vec[r] * n_vec[c];
                        }
                    }
                    scatter_pair_hessian(
                        &mut hessian,
                        ndof,
                        body_to_dyn[ia],
                        body_to_dyn[ib],
                        &block,
                    );
                }
            }
            // Add exact PSD 2x2 tangent friction Hessian.
            if let Some(moll) = mollifier {
                for lf in &lagged_friction {
                    let coef = lf.mu * lf.normal_force_n;
                    if coef <= 0.0 {
                        continue;
                    }
                    let u_t = lf.relative_tangent_slip(&pos, &ref_pos);
                    let h2 = moll.tangent_hessian_2x2(u_t);
                    let mut block = [[0.0; 3]; 3];
                    for r in 0..3 {
                        for c in 0..3 {
                            block[r][c] = coef
                                * (h2[0][0] * lf.tangent_1[r] * lf.tangent_1[c]
                                    + h2[0][1]
                                        * (lf.tangent_1[r] * lf.tangent_2[c]
                                            + lf.tangent_2[r] * lf.tangent_1[c])
                                    + h2[1][1] * lf.tangent_2[r] * lf.tangent_2[c]);
                        }
                    }
                    scatter_pair_hessian(
                        &mut hessian,
                        ndof,
                        body_to_dyn[lf.body_a],
                        body_to_dyn[lf.body_b],
                        &block,
                    );
                }
            }

            solve_spd_with_regularization(&hessian, &rhs, &mut dx_flat)?;

            // Check strict descent condition g . dx < 0; fall back to -g if numerical noise flips sign.
            let mut g_dot_dx = 0.0;
            for k in 0..ndof {
                g_dot_dx += -rhs[k] * dx_flat[k];
            }
            if !g_dot_dx.is_finite() || g_dot_dx >= 0.0 {
                // Steepest-descent fallback scaled by diagonal inertia.
                g_dot_dx = 0.0;
                for (di, &bi) in dyn_indices.iter().enumerate() {
                    let inv_diag = 1.0 / (bodies[bi].mass_kg * inv_dt2);
                    for k in 0..3 {
                        let row = 3 * di + k;
                        dx_flat[row] = rhs[row] * inv_diag;
                        g_dot_dx += -rhs[row] * dx_flat[row];
                    }
                }
            }

            for slot in &mut dx_bodies {
                *slot = [0.0; 3];
            }
            for (di, &bi) in dyn_indices.iter().enumerate() {
                dx_bodies[bi] = [
                    dx_flat[3 * di],
                    dx_flat[3 * di + 1],
                    dx_flat[3 * di + 2],
                ];
            }

            // Compute interval-certified CCD ceiling alpha_max in (0, 1].
            let ccd_alpha_max = if cfg.enable_ccd_filter {
                let amax = compute_interval_ccd_alpha_max(
                    bodies,
                    &pos,
                    &dx_bodies,
                    &candidates,
                    cfg.ccd_max_subdivisions,
                    cfg.ccd_safety_factor,
                    cx,
                )?;
                if amax < 1.0 {
                    ccd_clamp_count = ccd_clamp_count.saturating_add(1);
                }
                amax
            } else {
                all_ccd_steps_certified = false;
                1.0
            };

            // Filtered Armijo backtracking line search inside (0, ccd_alpha_max].
            let mut alpha = ccd_alpha_max;
            let mut accepted = None;
            let mut trial_pos = pos.clone();
            for _ls in 0..cfg.max_line_search_steps {
                if cx.is_cancel_requested() {
                    return Err(IpcBarrierError::Cancelled);
                }
                for i in 0..n {
                    trial_pos[i] = vec3_add(pos[i], vec3_scale(dx_bodies[i], alpha));
                }
                // Check strict positivity (and interval non-intersection if CCD enabled).
                let mut admissible = true;
                let mut min_gap = f64::INFINITY;
                let mut active_cnt = 0usize;
                for &(ia, ib) in &candidates {
                    if cfg.enable_ccd_filter {
                        let ivl = pair_distance_interval(
                            bodies[ia].shape,
                            pos[ia],
                            dx_bodies[ia],
                            bodies[ib].shape,
                            pos[ib],
                            dx_bodies[ib],
                            0.0,
                            alpha,
                        )?;
                        if ivl.lo() <= 0.0 {
                            admissible = false;
                            break;
                        }
                    }
                    let ev = pair_distance(
                        bodies[ia].shape,
                        trial_pos[ia],
                        bodies[ib].shape,
                        trial_pos[ib],
                    )?;
                    if ev.gap_m <= 0.0 {
                        admissible = false;
                        break;
                    }
                    if ev.gap_m < min_gap {
                        min_gap = ev.gap_m;
                    }
                    if ev.gap_m < cfg.barrier.dhat {
                        active_cnt += 1;
                    }
                }
                if admissible
                    && let Ok(trial_eval) = evaluate_potential_and_gradient(
                        bodies,
                        &trial_pos,
                        &ref_pos,
                        &x_tilde,
                        &candidates,
                        cfg.barrier,
                        dt,
                        &lagged_friction,
                        mollifier,
                    )
                {
                    let energy_ok = trial_eval.total_energy_j
                        <= eval.total_energy_j + cfg.armijo_c1 * alpha * g_dot_dx;
                    let roundoff_res_ok = !energy_ok && {
                        let mut trial_res_inf = 0.0_f64;
                        for &bi in &dyn_indices {
                            for k in 0..3 {
                                let a = trial_eval.gradient_n[bi][k].abs();
                                if a > trial_res_inf {
                                    trial_res_inf = a;
                                }
                            }
                        }
                        trial_res_inf < res_inf
                            && trial_eval.total_energy_j
                                <= eval.total_energy_j + 1.0e-12 * (1.0 + eval.total_energy_j.abs())
                    };
                    if energy_ok || roundoff_res_ok {
                        accepted = Some((alpha, min_gap, active_cnt));
                        break;
                    }
                }
                alpha *= 0.5;
            }

            let Some((acc_alpha, min_gap, active_cnt)) = accepted else {
                break;
            };
            pos.copy_from_slice(&trial_pos);
            total_newton_iters = total_newton_iters.saturating_add(1);
            trace.push(IpcNewtonTraceRow {
                friction_round: round,
                newton_iter: iter,
                residual_inf_n: res_inf,
                ccd_alpha_max,
                accepted_alpha: acc_alpha,
                min_gap_m: min_gap,
                active_barrier_pairs: active_cnt,
            });
        }

        if !inner_converged {
            converged = false;
            break;
        }
        if !cfg.enable_friction {
            converged = true;
            break;
        }
        // Check refreshed friction residual against unrelaxed current normal forces.
        let refreshed = capture_lagged_friction(
            bodies,
            &pos,
            &candidates,
            cfg.barrier,
            cfg.friction_combine,
        )?;
        let refreshed_eval = evaluate_potential_and_gradient(
            bodies,
            &pos,
            &ref_pos,
            &x_tilde,
            &candidates,
            cfg.barrier,
            dt,
            &refreshed,
            mollifier,
        )?;
        let mut ref_res_inf = 0.0_f64;
        for &bi in &dyn_indices {
            for k in 0..3 {
                let a = refreshed_eval.gradient_n[bi][k].abs();
                if a > ref_res_inf {
                    ref_res_inf = a;
                }
            }
        }
        final_residual_inf_n = ref_res_inf;
        if ref_res_inf <= cfg.newton_tol_n {
            lagged_friction = refreshed;
            converged = true;
            break;
        }
        // If raw Picard outer updates stall or oscillate on steep oblique impacts,
        // apply gentle 0.5 under-relaxation on normal force for the next inner solve
        // (convergence is still verified strictly against unrelaxed `refreshed`).
        let mut damped = refreshed;
        if round >= 1 && ref_res_inf >= 0.5 * prev_ref_res_inf {
            for entry in &mut damped {
                if let Some(old) = lagged_friction
                    .iter()
                    .find(|o| o.body_a == entry.body_a && o.body_b == entry.body_b)
                {
                    entry.normal_force_n = 0.5 * (old.normal_force_n + entry.normal_force_n);
                }
            }
        }
        prev_ref_res_inf = ref_res_inf;
        next_lagged = Some(damped);
    }

    // 4. Independent post-step all-pairs interval verification over the full
    //    step segment `[ref_pos, pos]` (also checking that no non-candidate pair
    //    entered the barrier activation zone `(0, dhat)` under multi-body deflection).
    let cert = verify_post_step_non_intersection(
        bodies,
        &ref_pos,
        &pos,
        &candidates,
        cfg.barrier.dhat,
        NonIntersectionPreconditions {
            initially_admissible,
            conservative_candidate_set: candidate_set_complete,
            ccd_limited_steps_accepted: all_ccd_steps_certified,
            optimization_converged: converged,
            post_step_interval_verified: false, // filled in by verifier
        },
        cx,
    )?;

    // 5. Evaluate final state, sensitivity disposition, and energy receipt.
    let final_eval = evaluate_potential_and_gradient(
        bodies,
        &pos,
        &ref_pos,
        &x_tilde,
        &candidates,
        cfg.barrier,
        dt,
        &lagged_friction,
        mollifier,
    )?;

    let sensitivity = classify_step_sensitivity(
        &initial_active_features,
        &final_eval.active_features,
        converged,
    );

    let mut kinetic_after_j = 0.0;
    let mut external_work_j = 0.0;
    let mut be_dissipation_j = 0.0;
    let mut v_after = v_before.clone();
    for &i in &dyn_indices {
        let disp = vec3_sub(pos[i], ref_pos[i]);
        let v_new = vec3_scale(disp, 1.0 / dt);
        v_after[i] = v_new;
        let m = bodies[i].mass_kg;
        kinetic_after_j += 0.5 * m * vec3_dot(v_new, v_new);
        external_work_j += vec3_dot(bodies[i].external_force_n, disp);
        let dv = vec3_sub(v_new, v_before[i]);
        be_dissipation_j += 0.5 * m * vec3_dot(dv, dv);
    }

    let mut friction_dissipation_j = 0.0;
    if let Some(moll) = mollifier {
        for lf in &lagged_friction {
            let coef = lf.mu * lf.normal_force_n;
            if coef <= 0.0 {
                continue;
            }
            let u_t = lf.relative_tangent_slip(&pos, &ref_pos);
            let u = det::sqrt(u_t[0] * u_t[0] + u_t[1] * u_t[1]);
            // Endpoint work F_fric . u_t = coef * f1(u) * u >= 0.
            friction_dissipation_j += coef * moll.f1(u) * u;
        }
    }

    let energy = IpcEnergyReceipt {
        kinetic_before_j,
        kinetic_after_j,
        barrier_before_j: initial_barrier_j,
        barrier_after_j: final_eval.barrier_energy_j,
        external_work_j,
        friction_dissipation_j,
        backward_euler_dissipation_j: be_dissipation_j,
    };

    // Commit atomically to `bodies` only after every check and evaluation succeeds.
    for i in 0..n {
        if !bodies[i].is_static {
            bodies[i].position_m = pos[i];
            bodies[i].velocity_m_s = v_after[i];
        }
    }

    let digest = compute_receipt_digest(
        &cert,
        &energy,
        total_newton_iters,
        ccd_clamp_count,
        final_residual_inf_n,
    );

    Ok(IpcStepReceipt {
        reference_pins: IPC_REFERENCE_PINS,
        non_intersection: cert,
        sensitivity,
        energy,
        total_newton_iters,
        friction_rounds_executed,
        ccd_clamp_count,
        final_residual_inf_n,
        candidate_pair_count: candidates.len(),
        active_features: final_eval.active_features,
        trace,
        digest,
    })
}

fn build_conservative_candidates(
    bodies: &[IpcBody],
    ref_pos: &[[f64; 3]],
    x_tilde: &[[f64; 3]],
    cfg: &IpcBarrierStepConfig,
    cx: &Cx<'_>,
) -> Result<(Vec<(usize, usize)>, bool), IpcBarrierError> {
    let n = bodies.len();
    let inflate = 2.0 * cfg.barrier.dhat;
    let mut swept: Vec<Option<([f64; 3], [f64; 3])>> = Vec::with_capacity(n);
    for i in 0..n {
        let b0 = bodies[i].shape.world_aabb(ref_pos[i]);
        let b1 = bodies[i].shape.world_aabb(x_tilde[i]);
        match (b0, b1) {
            (Some((lo0, hi0)), Some((lo1, hi1))) => {
                // Add an extra displacement margin equal to the predictor step length
                // so rebound deflections cannot leave the candidate set.
                let step_len = vec3_norm(vec3_sub(x_tilde[i], ref_pos[i]));
                let pad = inflate + step_len;
                swept.push(Some((
                    [
                        lo0[0].min(lo1[0]) - pad,
                        lo0[1].min(lo1[1]) - pad,
                        lo0[2].min(lo1[2]) - pad,
                    ],
                    [
                        hi0[0].max(hi1[0]) + pad,
                        hi0[1].max(hi1[1]) + pad,
                        hi0[2].max(hi1[2]) + pad,
                    ],
                )));
            }
            _ => swept.push(None),
        }
    }

    let mut pairs = Vec::new();
    let mut discovered = 0usize;
    let mut complete = true;
    for i in 0..n {
        for j in (i + 1)..n {
            if bodies[i].is_static && bodies[j].is_static {
                continue;
            }
            if cx.is_cancel_requested() {
                return Err(IpcBarrierError::Cancelled);
            }
            let overlap = match (swept[i], swept[j]) {
                (Some((lo_a, hi_a)), Some((lo_b, hi_b))) => {
                    lo_a[0] <= hi_b[0]
                        && hi_a[0] >= lo_b[0]
                        && lo_a[1] <= hi_b[1]
                        && hi_a[1] >= lo_b[1]
                        && lo_a[2] <= hi_b[2]
                        && hi_a[2] >= lo_b[2]
                }
                _ => true,
            };
            if overlap {
                discovered += 1;
                if pairs.len() < cfg.max_candidate_pairs {
                    pairs.push((i, j));
                } else {
                    complete = false;
                }
            }
        }
    }
    if !complete && cfg.fail_closed_on_candidate_budget {
        return Err(IpcBarrierError::CandidateBudgetExhausted {
            max_pairs: cfg.max_candidate_pairs,
            discovered_pairs: discovered,
        });
    }
    Ok((pairs, complete))
}

fn capture_lagged_friction(
    bodies: &[IpcBody],
    pos: &[[f64; 3]],
    candidates: &[(usize, usize)],
    barrier: LogBarrier,
    combine: PairFrictionCombine,
) -> Result<Vec<LaggedPairFriction>, IpcBarrierError> {
    let mut out = Vec::new();
    for &(ia, ib) in candidates {
        let mu = combine.combine(bodies[ia].friction_mu, bodies[ib].friction_mu);
        if mu <= 0.0 {
            continue;
        }
        let ev = pair_distance(bodies[ia].shape, pos[ia], bodies[ib].shape, pos[ib])?;
        if ev.gap_m < barrier.dhat && ev.gap_m > 0.0 {
            let lambda = -barrier.d1(ev.gap_m);
            if lambda > 0.0 {
                let (t1, t2) = orthonormal_basis(ev.normal_a_to_b);
                out.push(LaggedPairFriction {
                    body_a: ia,
                    body_b: ib,
                    mu,
                    normal_force_n: lambda,
                    normal_a_to_b: ev.normal_a_to_b,
                    tangent_1: t1,
                    tangent_2: t2,
                });
            }
        }
    }
    Ok(out)
}

fn compute_interval_ccd_alpha_max(
    bodies: &[IpcBody],
    pos: &[[f64; 3]],
    dx: &[[f64; 3]],
    candidates: &[(usize, usize)],
    max_subdivisions: usize,
    safety_factor: f64,
    cx: &Cx<'_>,
) -> Result<f64, IpcBarrierError> {
    let mut alpha_max = 1.0_f64;
    for &(ia, ib) in candidates {
        if cx.is_cancel_requested() {
            return Err(IpcBarrierError::Cancelled);
        }
        let pair_alpha = pair_interval_ccd_upper_bound(
            bodies[ia].shape,
            pos[ia],
            dx[ia],
            bodies[ib].shape,
            pos[ib],
            dx[ib],
            alpha_max,
            max_subdivisions,
            safety_factor,
            ia,
            ib,
        )?;
        if pair_alpha < alpha_max {
            alpha_max = pair_alpha;
        }
    }
    Ok(alpha_max)
}

#[allow(clippy::too_many_arguments)]
fn pair_interval_ccd_upper_bound(
    shape_a: IpcBodyShape,
    xa0: [f64; 3],
    dxa: [f64; 3],
    shape_b: IpcBodyShape,
    xb0: [f64; 3],
    dxb: [f64; 3],
    hi_limit: f64,
    max_subdivisions: usize,
    safety_factor: f64,
    ia: usize,
    ib: usize,
) -> Result<f64, IpcBarrierError> {
    if hi_limit <= 0.0 {
        return Ok(0.0);
    }
    // Fast path: whole interval `[0, hi_limit]` has certified positive lower bound.
    let full = pair_distance_interval(shape_a, xa0, dxa, shape_b, xb0, dxb, 0.0, hi_limit)?;
    if full.lo() > 0.0 {
        return Ok(hi_limit);
    }

    // Conservative bisection from `alpha = 0` to find the largest certified safe
    // prefix `[0, safe_hi]` such that `pair_distance_interval(0, safe_hi).lo() > 0`.
    let mut lo = 0.0_f64;
    let mut hi = hi_limit;
    let mut certified_safe = 0.0_f64;
    for _ in 0..max_subdivisions {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        // Check `[lo, mid]` (since `[0, lo]` is already certified safe).
        let ivl = pair_distance_interval(shape_a, xa0, dxa, shape_b, xb0, dxb, lo, mid)?;
        if ivl.lo() > 0.0 {
            lo = mid;
            certified_safe = mid;
        } else {
            hi = mid;
        }
    }
    if certified_safe <= 0.0 {
        return Err(IpcBarrierError::CcdBudgetExhausted {
            body_a: ia,
            body_b: ib,
            max_subdivisions,
        });
    }
    Ok((certified_safe * safety_factor).min(hi_limit))
}

fn verify_post_step_non_intersection(
    bodies: &[IpcBody],
    start_pos: &[[f64; 3]],
    end_pos: &[[f64; 3]],
    candidates: &[(usize, usize)],
    barrier_dhat: f64,
    mut preconditions: NonIntersectionPreconditions,
    cx: &Cx<'_>,
) -> Result<NonIntersectionCertificate, IpcBarrierError> {
    let n = bodies.len();
    let mut min_pt = f64::INFINITY;
    let mut min_ivl_lo = f64::INFINITY;
    let mut all_positive = true;
    let mut missed_active_candidate = false;
    let mut verified_pair_count = 0usize;

    for i in 0..n {
        for j in (i + 1)..n {
            if bodies[i].is_static && bodies[j].is_static {
                continue;
            }
            if cx.is_cancel_requested() {
                return Err(IpcBarrierError::Cancelled);
            }
            verified_pair_count += 1;
            let dxi = vec3_sub(end_pos[i], start_pos[i]);
            let dxj = vec3_sub(end_pos[j], start_pos[j]);
            let ev_end = pair_distance(bodies[i].shape, end_pos[i], bodies[j].shape, end_pos[j])?;
            if ev_end.gap_m < min_pt {
                min_pt = ev_end.gap_m;
            }
            // Subdivide `[0, 1]` adaptively (up to 64 splits if needed)
            // so even curved/close grazing trajectories are verified tightly.
            let seg_lo = verify_segment_min_interval_lo(
                bodies[i].shape,
                start_pos[i],
                dxi,
                bodies[j].shape,
                start_pos[j],
                dxj,
            )?;
            if seg_lo < min_ivl_lo {
                min_ivl_lo = seg_lo;
            }
            if ev_end.gap_m <= 0.0 || seg_lo <= 0.0 {
                all_positive = false;
            }
            if (ev_end.gap_m < barrier_dhat || seg_lo < barrier_dhat)
                && !candidates.contains(&(i, j))
            {
                missed_active_candidate = true;
            }
        }
    }
    if verified_pair_count == 0 {
        min_pt = f64::INFINITY;
        min_ivl_lo = f64::INFINITY;
    }
    if missed_active_candidate {
        preconditions.conservative_candidate_set = false;
    }
    preconditions.post_step_interval_verified = all_positive;
    let disposition = if preconditions.all_satisfied() {
        NonIntersectionDisposition::ConditionalVerified
    } else {
        NonIntersectionDisposition::Withheld {
            failed_preconditions: preconditions.failed_names(),
        }
    };
    Ok(NonIntersectionCertificate {
        disposition,
        preconditions,
        min_pointwise_gap_m: min_pt,
        min_interval_gap_lo_m: min_ivl_lo,
        verified_pair_count,
    })
}

fn verify_segment_min_interval_lo(
    shape_a: IpcBodyShape,
    xa0: [f64; 3],
    dxa: [f64; 3],
    shape_b: IpcBodyShape,
    xb0: [f64; 3],
    dxb: [f64; 3],
) -> Result<f64, IpcBarrierError> {
    let whole = pair_distance_interval(shape_a, xa0, dxa, shape_b, xb0, dxb, 0.0, 1.0)?;
    if whole.lo() > 0.0 {
        return Ok(whole.lo());
    }
    // Refine into small adaptive subintervals (bounded work = 32 leaves max) to
    // eliminate interval overestimation when passing closely past a corner/curved body.
    let mut stack = vec![(0.0_f64, 1.0_f64, 0u8)];
    let mut min_lo = f64::INFINITY;
    let mut splits = 0usize;
    while let Some((a, b, depth)) = stack.pop() {
        let ivl = pair_distance_interval(shape_a, xa0, dxa, shape_b, xb0, dxb, a, b)?;
        if ivl.lo() > 0.0 {
            if ivl.lo() < min_lo {
                min_lo = ivl.lo();
            }
        } else if depth < 6 && splits < 64 && ivl.hi() > 0.0 {
            let mid = 0.5 * (a + b);
            splits += 1;
            stack.push((mid, b, depth + 1));
            stack.push((a, mid, depth + 1));
        } else {
            return Ok(ivl.lo());
        }
    }
    Ok(min_lo)
}

fn classify_step_sensitivity(
    before: &[ActiveFeatureSnapshot],
    after: &[ActiveFeatureSnapshot],
    converged: bool,
) -> SensitivityDisposition {
    let mut reasons = BTreeSet::new();
    if !converged {
        reasons.insert(SensitivityNoClaimReason::OptimizationUnconverged);
    }
    if before.len() != after.len() {
        reasons.insert(SensitivityNoClaimReason::ContactTopologyChanged);
    }
    for bf in before {
        if bf.near_medial_axis {
            reasons.insert(SensitivityNoClaimReason::NearMedialAxis);
        }
    }
    for af in after {
        if af.near_medial_axis {
            reasons.insert(SensitivityNoClaimReason::NearMedialAxis);
        }
        let key_a = (af.body_a_id.min(af.body_b_id), af.body_a_id.max(af.body_b_id));
        match before
            .iter()
            .find(|bf| (bf.body_a_id.min(bf.body_b_id), bf.body_a_id.max(bf.body_b_id)) == key_a)
        {
            None => {
                reasons.insert(SensitivityNoClaimReason::ContactTopologyChanged);
            }
            Some(bf) => {
                if bf.feature_tag != af.feature_tag {
                    reasons.insert(SensitivityNoClaimReason::FeatureTransitioned);
                }
                if let (Some(sb), Some(sa)) = (bf.friction_sticking, af.friction_sticking)
                    && sb != sa
                {
                    reasons.insert(SensitivityNoClaimReason::FrictionModeChanged);
                }
            }
        }
    }
    if reasons.is_empty() {
        SensitivityDisposition::LocalSmoothVerified
    } else {
        SensitivityDisposition::NoClaimGeneralizedNeeded {
            reasons: reasons.into_iter().collect(),
        }
    }
}

fn scatter_pair_hessian(
    h: &mut [f64],
    ndof: usize,
    dyn_a: Option<usize>,
    dyn_b: Option<usize>,
    block: &[[f64; 3]; 3],
) {
    if let Some(da) = dyn_a {
        for r in 0..3 {
            for c in 0..3 {
                h[(3 * da + r) * ndof + (3 * da + c)] += block[r][c];
            }
        }
    }
    if let Some(db) = dyn_b {
        for r in 0..3 {
            for c in 0..3 {
                h[(3 * db + r) * ndof + (3 * db + c)] += block[r][c];
            }
        }
    }
    if let (Some(da), Some(db)) = (dyn_a, dyn_b) {
        for r in 0..3 {
            for c in 0..3 {
                h[(3 * da + r) * ndof + (3 * db + c)] -= block[r][c];
                h[(3 * db + r) * ndof + (3 * da + c)] -= block[r][c];
            }
        }
    }
}

fn solve_spd_with_regularization(
    a: &[f64],
    b: &[f64],
    x: &mut [f64],
) -> Result<(), IpcBarrierError> {
    let n = b.len();
    let mut l = vec![0.0; n * n];
    let mut reg = 0.0_f64;
    let mut max_diag = 1.0_f64;
    for i in 0..n {
        let d = a[i * n + i].abs();
        if d > max_diag {
            max_diag = d;
        }
    }
    for attempt in 0..8 {
        if attempt > 0 {
            reg = if reg == 0.0 {
                1.0e-12 * max_diag
            } else {
                reg * 100.0
            };
        }
        l.fill(0.0);
        let mut ok = true;
        for i in 0..n {
            for j in 0..=i {
                let mut sum = a[i * n + j];
                if i == j {
                    sum += reg;
                }
                for k in 0..j {
                    sum -= l[i * n + k] * l[j * n + k];
                }
                if i == j {
                    if !(sum.is_finite() && sum > 0.0) {
                        ok = false;
                        break;
                    }
                    l[i * n + j] = det::sqrt(sum);
                } else {
                    l[i * n + j] = sum / l[j * n + j];
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            // Forward substitution L y = b.
            let mut y = vec![0.0; n];
            for i in 0..n {
                let mut sum = b[i];
                for k in 0..i {
                    sum -= l[i * n + k] * y[k];
                }
                y[i] = sum / l[i * n + i];
            }
            // Backward substitution L^T x = y.
            for i in (0..n).rev() {
                let mut sum = y[i];
                for k in (i + 1)..n {
                    sum -= l[k * n + i] * x[k];
                }
                let val = sum / l[i * n + i];
                if !val.is_finite() {
                    return Err(IpcBarrierError::LinearSolveFailed {
                        detail: "non-finite solution from Cholesky backsolve",
                    });
                }
                x[i] = val;
            }
            return Ok(());
        }
    }
    Err(IpcBarrierError::LinearSolveFailed {
        detail: "Hessian remained indefinite after diagonal regularization",
    })
}

fn compute_receipt_digest(
    cert: &NonIntersectionCertificate,
    energy: &IpcEnergyReceipt,
    iters: u32,
    clamps: u32,
    residual: f64,
) -> ContentHash {
    let mut bytes = Vec::with_capacity(128);
    bytes.extend_from_slice(b"fs-contact:ipc_barrier:v1:");
    bytes.push(u8::from(
        cert.disposition == NonIntersectionDisposition::ConditionalVerified,
    ));
    bytes.extend_from_slice(&canonical_f64_bits(cert.min_pointwise_gap_m).to_le_bytes());
    bytes.extend_from_slice(&canonical_f64_bits(cert.min_interval_gap_lo_m).to_le_bytes());
    bytes.extend_from_slice(&canonical_f64_bits(energy.kinetic_after_j).to_le_bytes());
    bytes.extend_from_slice(&canonical_f64_bits(energy.barrier_after_j).to_le_bytes());
    bytes.extend_from_slice(&canonical_f64_bits(energy.friction_dissipation_j).to_le_bytes());
    bytes.extend_from_slice(&iters.to_le_bytes());
    bytes.extend_from_slice(&clamps.to_le_bytes());
    bytes.extend_from_slice(&canonical_f64_bits(residual).to_le_bytes());
    fs_blake3::hash_bytes(&bytes)
}

// ---------------------------------------------------------------------------
// Rep-Router-style Explainable Lane Selection (IPC vs Nonsmooth)
// ---------------------------------------------------------------------------

/// Input physical and numerical regime query for selecting between the IPC
/// smooth barrier lane and the nonsmooth Moreau-Jean impulse lane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactLaneQuery {
    /// Physical contact compliance / duration scale `[s]`.
    pub contact_duration_s: f64,
    /// Step size budget `[s]`.
    pub dt_s: f64,
    /// Characteristic pre-impact closing speed `[m/s]`.
    pub impact_speed_m_s: f64,
    /// Target coefficient of restitution `e in [0, 1]` (`0` = inelastic plastic
    /// arrest, `1` = elastic bounce).
    pub target_restitution: f64,
    /// Effective reduced pair mass `[kg]`.
    pub effective_mass_kg: f64,
    /// Candidate barrier stiffness `kappa` `[N/m^2]`.
    pub barrier_kappa: f64,
    /// Barrier activation distance `dhat` `[m]`.
    pub barrier_dhat_m: f64,
    /// Whether the downstream study requires smooth local sensitivities / adjoints.
    pub requires_smooth_gradients: bool,
    /// Whether the initial configuration satisfies strict `gap > 0` admissibility.
    pub initially_admissible: bool,
    /// Upper cap on dimensionless barrier stiffness number `kappa * dhat * dt^2 / m`
    /// admitted by the Newton budget.
    pub max_stiffness_number: f64,
}

/// Selected contact solver lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContactLaneChoice {
    /// Smooth IPC log-barrier lane (nearly elastic unless friction/damping declared,
    /// interval-checked CCD non-intersection, local smooth gradients).
    IpcSmoothBarrier,
    /// Nonsmooth Moreau-Jean / complementarity impulse lane (inelastic impacts,
    /// unresolved contact duration `contact_duration_s << dt_s`, or already-touching
    /// rigid-contact states).
    NonsmoothMoreauJean,
    /// Neither lane can honestly satisfy the conflicting requirements (e.g.
    /// smooth gradients demanded on an inadmissible penetrating initial state).
    Refused,
}

/// One deterministic criterion row recorded in [`ContactLaneDecision`].
#[derive(Clone, Debug, PartialEq)]
pub struct LaneRationaleRow {
    /// Criterion name.
    pub criterion: &'static str,
    /// Observed numerical metric or boolean indicator.
    pub value: f64,
    /// Threshold against which `value` was judged.
    pub threshold: f64,
    /// Human-readable decision impact.
    pub note: &'static str,
}

/// Explainable ledger record emitted by [`select_contact_lane`].
#[derive(Clone, Debug, PartialEq)]
pub struct ContactLaneDecision {
    /// Chosen lane or refusal.
    pub choice: ContactLaneChoice,
    /// Dimensionless stiffness number `kappa * dhat * dt^2 / m`.
    pub stiffness_number: f64,
    /// Ratio `contact_duration_s / dt_s`.
    pub duration_to_step_ratio: f64,
    /// Ordered explainable rationale rows.
    pub rationale: Vec<LaneRationaleRow>,
    /// Deterministic content hash of the decision record.
    pub digest: ContentHash,
}

/// Rep-Router-style explainable lane selector choosing between
/// [`ContactLaneChoice::IpcSmoothBarrier`] and
/// [`ContactLaneChoice::NonsmoothMoreauJean`].
pub fn select_contact_lane(q: &ContactLaneQuery) -> Result<ContactLaneDecision, IpcBarrierError> {
    if !(q.contact_duration_s.is_finite() && q.contact_duration_s >= 0.0) {
        return Err(IpcBarrierError::InvalidParameter {
            field: "contact_duration_s",
            detail: format!("must be finite and >= 0, got {}", q.contact_duration_s),
        });
    }
    if !(q.dt_s.is_finite() && q.dt_s > 0.0) {
        return Err(IpcBarrierError::InvalidParameter {
            field: "dt_s",
            detail: format!("must be finite and > 0, got {}", q.dt_s),
        });
    }
    if !(q.impact_speed_m_s.is_finite() && q.impact_speed_m_s >= 0.0) {
        return Err(IpcBarrierError::InvalidParameter {
            field: "impact_speed_m_s",
            detail: format!("must be finite and >= 0, got {}", q.impact_speed_m_s),
        });
    }
    if !(q.target_restitution.is_finite()
        && (0.0..=1.0).contains(&q.target_restitution))
    {
        return Err(IpcBarrierError::InvalidParameter {
            field: "target_restitution",
            detail: format!("must lie in [0, 1], got {}", q.target_restitution),
        });
    }
    if !(q.effective_mass_kg.is_finite() && q.effective_mass_kg > 0.0) {
        return Err(IpcBarrierError::InvalidParameter {
            field: "effective_mass_kg",
            detail: format!("must be finite and > 0, got {}", q.effective_mass_kg),
        });
    }
    if !(q.barrier_kappa.is_finite() && q.barrier_kappa > 0.0) {
        return Err(IpcBarrierError::InvalidParameter {
            field: "barrier_kappa",
            detail: format!("must be finite and > 0, got {}", q.barrier_kappa),
        });
    }
    if !(q.barrier_dhat_m.is_finite() && q.barrier_dhat_m > 0.0) {
        return Err(IpcBarrierError::InvalidParameter {
            field: "barrier_dhat_m",
            detail: format!("must be finite and > 0, got {}", q.barrier_dhat_m),
        });
    }
    if !(q.max_stiffness_number.is_finite() && q.max_stiffness_number > 0.0) {
        return Err(IpcBarrierError::InvalidParameter {
            field: "max_stiffness_number",
            detail: format!("must be finite and > 0, got {}", q.max_stiffness_number),
        });
    }

    let duration_ratio = q.contact_duration_s / q.dt_s;
    let stiffness_number =
        (q.barrier_kappa * q.barrier_dhat_m * q.dt_s * q.dt_s) / q.effective_mass_kg;
    let cfl_travel_ratio = (q.impact_speed_m_s * q.dt_s) / q.barrier_dhat_m;

    let mut rationale = Vec::new();
    let mut ipc_disqualified = false;

    if !q.initially_admissible {
        ipc_disqualified = true;
        rationale.push(LaneRationaleRow {
            criterion: "initial_admissibility",
            value: 0.0,
            threshold: 1.0,
            note: "initial geometry is not strictly separated; IPC log-barrier domain violated",
        });
    } else {
        rationale.push(LaneRationaleRow {
            criterion: "initial_admissibility",
            value: 1.0,
            threshold: 1.0,
            note: "initial geometry strictly separated (admissible for IPC barrier)",
        });
    }

    if q.target_restitution < 0.5 && q.impact_speed_m_s > 1.0e-6 {
        ipc_disqualified = true;
        rationale.push(LaneRationaleRow {
            criterion: "inelastic_impact_restitution",
            value: q.target_restitution,
            threshold: 0.5,
            note: "low-restitution impact requires nonsmooth impulse dissipation (IPC barrier is nearly elastic)",
        });
    } else {
        rationale.push(LaneRationaleRow {
            criterion: "inelastic_impact_restitution",
            value: q.target_restitution,
            threshold: 0.5,
            note: "restitution regime compatible with smooth barrier lane",
        });
    }

    if duration_ratio < 0.25 {
        ipc_disqualified = true;
        rationale.push(LaneRationaleRow {
            criterion: "contact_duration_resolution",
            value: duration_ratio,
            threshold: 0.25,
            note: "contact duration unresolved by dt; route to nonsmooth impulse lane",
        });
    } else {
        rationale.push(LaneRationaleRow {
            criterion: "contact_duration_resolution",
            value: duration_ratio,
            threshold: 0.25,
            note: "contact compliance scale resolved by timestep",
        });
    }

    if stiffness_number > q.max_stiffness_number {
        ipc_disqualified = true;
        rationale.push(LaneRationaleRow {
            criterion: "stiffness_budget",
            value: stiffness_number,
            threshold: q.max_stiffness_number,
            note: "dimensionless barrier stiffness exceeds conditioning/step budget",
        });
    } else {
        rationale.push(LaneRationaleRow {
            criterion: "stiffness_budget",
            value: stiffness_number,
            threshold: q.max_stiffness_number,
            note: "dimensionless barrier stiffness within Newton conditioning budget",
        });
    }

    rationale.push(LaneRationaleRow {
        criterion: "impact_cfl_over_dhat",
        value: cfl_travel_ratio,
        threshold: 10.0,
        note: if cfl_travel_ratio > 10.0 {
            "high closing travel per step relative to dhat; CCD filtering will clamp heavily"
        } else {
            "closing travel per step compatible with smooth barrier activation width"
        },
    });

    let choice = if !ipc_disqualified {
        ContactLaneChoice::IpcSmoothBarrier
    } else if q.requires_smooth_gradients {
        rationale.push(LaneRationaleRow {
            criterion: "smooth_gradient_conflict",
            value: 1.0,
            threshold: 0.0,
            note: "smooth gradients required, but IPC preconditions/budgets disqualified; refusing rather than laundering nonsmooth impulses as smooth",
        });
        ContactLaneChoice::Refused
    } else {
        ContactLaneChoice::NonsmoothMoreauJean
    };

    let mut bytes = Vec::with_capacity(64);
    bytes.extend_from_slice(b"fs-contact:lane_decision:v1:");
    bytes.push(match choice {
        ContactLaneChoice::IpcSmoothBarrier => 1,
        ContactLaneChoice::NonsmoothMoreauJean => 2,
        ContactLaneChoice::Refused => 3,
    });
    bytes.extend_from_slice(&canonical_f64_bits(stiffness_number).to_le_bytes());
    bytes.extend_from_slice(&canonical_f64_bits(duration_ratio).to_le_bytes());
    bytes.extend_from_slice(&(rationale.len() as u64).to_le_bytes());
    let digest = fs_blake3::hash_bytes(&bytes);

    Ok(ContactLaneDecision {
        choice,
        stiffness_number,
        duration_to_step_ratio: duration_ratio,
        rationale,
        digest,
    })
}

// ---------------------------------------------------------------------------
// Deterministic vector & interval helpers (no `.mul_add` for cross-ISA parity)
// ---------------------------------------------------------------------------

#[inline]
fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 { 0.0_f64.to_bits() } else { v.to_bits() }
}

#[inline]
fn vec3_is_finite(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn vec3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn vec3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn vec3_neg(a: [f64; 3]) -> [f64; 3] {
    [-a[0], -a[1], -a[2]]
}

#[inline]
fn vec3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn vec3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn vec3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn vec3_norm(a: [f64; 3]) -> f64 {
    det::sqrt(vec3_dot(a, a))
}

#[inline]
fn ivl_sqr(x: Interval) -> Interval {
    if x.lo() >= 0.0 {
        Interval::new((x * x).lo().max(0.0), (x * x).hi())
    } else if x.hi() <= 0.0 {
        let p = x * x;
        Interval::new(p.lo().max(0.0), p.hi())
    } else {
        let a = Interval::point(x.lo());
        let b = Interval::point(x.hi());
        let hi = (a * a).hi().max((b * b).hi());
        Interval::new(0.0, hi)
    }
}

#[inline]
fn ivl_dot_const(p: [Interval; 3], c: [f64; 3]) -> Interval {
    p[0] * Interval::point(c[0]) + p[1] * Interval::point(c[1]) + p[2] * Interval::point(c[2])
}

fn orthonormal_basis(n: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ref_axis = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let t1_raw = vec3_cross(n, ref_axis);
    let t1_len = vec3_norm(t1_raw);
    let t1 = vec3_scale(t1_raw, 1.0 / t1_len);
    let t2 = vec3_cross(n, t1);
    (t1, t2)
}
