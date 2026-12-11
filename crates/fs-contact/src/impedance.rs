//! MuJoCo-inspired contact impedance (`solref` / `solimp` / `diagApprox`),
//! material combination (`priority` / `solmix` / 5-tuple friction / `margin` /
//! `gap` / explicit `<pair>` overrides), contact manifold culling, and
//! deterministic constraint-island discovery.
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`), `wasm32`-clean, zero `.mul_add`
//! / FMA, deterministic `fs_math::det::{sqrt, pow}`, zero `HashMap`/`HashSet`.
//!
//! # Physics & Authority
//! These helpers parameterize MuJoCo-class regularized soft-constraint models
//! (`mj_makeImpedance`, `mj_assignContact`, `mj_island`, and farthest-point
//! manifold reduction). All outputs carry `Estimate`-class regularized
//! constraint semantics — they never replace certified contact theorems or
//! exact non-associated Signorini–Coulomb referee solvers.

#![forbid(unsafe_code)]

use core::cmp::Ordering;
use core::fmt;

use fs_math::det;
use fs_query::primitives::ContactPoint;

use crate::primal_proximal::{ContactDim, FrictionTuple};

/// Minimum admissible MuJoCo impedance value (`mjMINIMP = 1e-4`).
pub const IMPEDANCE_MIN: f64 = 1.0e-4;

/// Maximum admissible MuJoCo impedance value (`mjMAXIMP = 1 - 1e-4`).
pub const IMPEDANCE_MAX: f64 = 1.0 - 1.0e-4;

/// Default lower floor for compliance regularization `R` (`>= 1e-12`).
pub const MIN_COMPLIANCE: f64 = 1.0e-12;

/// Minimum admissible scalar denominator matching MuJoCo `mjMINVAL`.
pub const MIN_IMPEDANCE_DENOM: f64 = 1.0e-15;

/// Default MuJoCo `solref` time constant `[s]` (`20 ms`).
pub const DEFAULT_SOLREF_TIMECONST_S: f64 = 0.02;

/// Default MuJoCo `solref` damping ratio (critically damped `1.0`).
pub const DEFAULT_SOLREF_DAMPRATIO: f64 = 1.0;

/// Default MuJoCo `solimp[0]` minimum impedance (`0.90`).
pub const DEFAULT_SOLIMP_DMIN: f64 = 0.90;

/// Default MuJoCo `solimp[1]` maximum impedance (`0.95`).
pub const DEFAULT_SOLIMP_DMAX: f64 = 0.95;

/// Default MuJoCo `solimp[2]` transition width `[m]` (`1 mm`).
pub const DEFAULT_SOLIMP_WIDTH_M: f64 = 0.001;

/// Default MuJoCo `solimp[3]` sigmoid inflection midpoint (`0.5`).
pub const DEFAULT_SOLIMP_MIDPOINT: f64 = 0.5;

/// Default MuJoCo `solimp[4]` sigmoid power (`2.0`).
pub const DEFAULT_SOLIMP_POWER: f64 = 2.0;

/// Default per-pair contact manifold cap for [`cull_contact_manifold`].
pub const DEFAULT_MAX_CONTACTS_PER_PAIR: usize = 8;

/// Default contact-point deduplication tolerance `[m]` (`0.1 mm`).
pub const DEFAULT_MANIFOLD_DEDUP_TOL_M: f64 = 1.0e-4;

/// Normal cosine alignment threshold above which two near-coincident contacts
/// are treated as duplicates on the same surface face.
const DEDUP_NORMAL_DOT_THRESHOLD: f64 = 0.99;

/// Typed refusal returned by contact impedance, material, culling, or island helpers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImpedanceError {
    /// Invalid `solref` parameter.
    InvalidSolverRef {
        /// Short machine-stable reason.
        reason: &'static str,
    },
    /// Invalid `solimp` parameter.
    InvalidSolverImp {
        /// Short machine-stable reason.
        reason: &'static str,
    },
    /// Invalid kinematic/inertial scalar passed to [`make_impedance`] or `diag_approx`.
    InvalidInput {
        /// Short machine-stable reason.
        reason: &'static str,
    },
    /// Invalid [`ContactMaterial`] or [`ContactPairOverride`] field.
    InvalidMaterial {
        /// Short machine-stable reason.
        reason: &'static str,
    },
    /// Invalid contact or tolerance passed to [`cull_contact_manifold`].
    InvalidManifold {
        /// Short machine-stable reason.
        reason: &'static str,
    },
    /// Tree index exceeded `tree_count` in [`discover_contact_islands`].
    TreeOutOfRange {
        /// Offending tree index.
        tree: usize,
        /// Declared tree count.
        tree_count: usize,
    },
}

impl fmt::Display for ImpedanceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSolverRef { reason } => write!(f, "invalid solref: {reason}"),
            Self::InvalidSolverImp { reason } => write!(f, "invalid solimp: {reason}"),
            Self::InvalidInput { reason } => write!(f, "invalid impedance input: {reason}"),
            Self::InvalidMaterial { reason } => write!(f, "invalid contact material: {reason}"),
            Self::InvalidManifold { reason } => write!(f, "invalid contact manifold: {reason}"),
            Self::TreeOutOfRange { tree, tree_count } => {
                write!(
                    f,
                    "island edge tree index {tree} out of range for tree_count {tree_count}"
                )
            }
        }
    }
}

impl core::error::Error for ImpedanceError {}

/// MuJoCo constraint reference acceleration parameterization (`solref`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SolverRef {
    /// Standard spring-damper parameterization `(timeconst_s > 0, dampratio > 0)`.
    ///
    /// Yields `b = 2 / (dmax * tc_eff)` and
    /// `k = 1 / (dmax^2 * tc_eff^2 * dampratio^2)`, where
    /// `tc_eff = timeconst_s.max(2 * dt)` when `refsafe` is enabled.
    Standard {
        /// Constraint relaxation time constant `[s]` (`> 0`, default `0.02`).
        timeconst_s: f64,
        /// Damping ratio (`> 0`, default `1.0` critically damped).
        dampratio: f64,
    },
    /// Direct stiffness-damping parameterization matching negative MuJoCo
    /// `solref = [-stiffness, -damping]` (`stiffness >= 0`, `damping >= 0`).
    Direct {
        /// Direct stiffness `k >= 0` `[1/s^2]`.
        stiffness: f64,
        /// Direct damping `b >= 0` `[1/s]`.
        damping: f64,
    },
}

impl Default for SolverRef {
    fn default() -> Self {
        Self::Standard {
            timeconst_s: DEFAULT_SOLREF_TIMECONST_S,
            dampratio: DEFAULT_SOLREF_DAMPRATIO,
        }
    }
}

impl SolverRef {
    /// Parse MuJoCo's 2-element `solref` array: both `> 0` selects
    /// [`Self::Standard`], both `<= 0` selects [`Self::Direct`] with negated
    /// entries, and mixed signs refuse explicitly.
    pub fn from_mj_array(solref: [f64; 2]) -> Result<Self, ImpedanceError> {
        if !solref[0].is_finite() || !solref[1].is_finite() {
            return Err(ImpedanceError::InvalidSolverRef {
                reason: "solref entries must be finite",
            });
        }
        if solref[0] > 0.0 && solref[1] > 0.0 {
            let sr = Self::Standard {
                timeconst_s: solref[0],
                dampratio: solref[1],
            };
            sr.validate()?;
            Ok(sr)
        } else if solref[0] <= 0.0 && solref[1] <= 0.0 {
            let sr = Self::Direct {
                stiffness: -solref[0],
                damping: -solref[1],
            };
            sr.validate()?;
            Ok(sr)
        } else {
            Err(ImpedanceError::InvalidSolverRef {
                reason: "solref entries must both be positive (standard) or both nonpositive (direct)",
            })
        }
    }

    /// Validate all fields.
    pub fn validate(&self) -> Result<(), ImpedanceError> {
        match *self {
            Self::Standard {
                timeconst_s,
                dampratio,
            } => {
                if !(timeconst_s.is_finite() && timeconst_s > 0.0) {
                    return Err(ImpedanceError::InvalidSolverRef {
                        reason: "timeconst_s must be finite and > 0",
                    });
                }
                if !(dampratio.is_finite() && dampratio > 0.0) {
                    return Err(ImpedanceError::InvalidSolverRef {
                        reason: "dampratio must be finite and > 0",
                    });
                }
                Ok(())
            }
            Self::Direct { stiffness, damping } => {
                if !(stiffness.is_finite() && stiffness >= 0.0) {
                    return Err(ImpedanceError::InvalidSolverRef {
                        reason: "direct stiffness must be finite and >= 0",
                    });
                }
                if !(damping.is_finite() && damping >= 0.0) {
                    return Err(ImpedanceError::InvalidSolverRef {
                        reason: "direct damping must be finite and >= 0",
                    });
                }
                Ok(())
            }
        }
    }
}

/// MuJoCo 5-parameter depth-dependent impedance sigmoid (`solimp`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolverImp {
    /// Impedance at zero penetration (`|r| = 0`), in `(0, 1)` (default `0.90`).
    pub dmin: f64,
    /// Impedance at full penetration (`|r| >= width_m`), in `(0, 1)` (default `0.95`).
    pub dmax: f64,
    /// Penetration width `[m]` over which impedance transitions (`>= 0`, default `0.001`).
    pub width_m: f64,
    /// Sigmoid inflection midpoint in `(0, 1)` (default `0.5`).
    pub midpoint: f64,
    /// Sigmoid exponent `>= 1.0` (default `2.0`).
    pub power: f64,
}

impl Default for SolverImp {
    fn default() -> Self {
        Self {
            dmin: DEFAULT_SOLIMP_DMIN,
            dmax: DEFAULT_SOLIMP_DMAX,
            width_m: DEFAULT_SOLIMP_WIDTH_M,
            midpoint: DEFAULT_SOLIMP_MIDPOINT,
            power: DEFAULT_SOLIMP_POWER,
        }
    }
}

impl SolverImp {
    /// Construct a constant-impedance profile (`dmin = dmax = d`).
    #[must_use]
    pub const fn constant(d: f64) -> Self {
        Self {
            dmin: d,
            dmax: d,
            width_m: DEFAULT_SOLIMP_WIDTH_M,
            midpoint: DEFAULT_SOLIMP_MIDPOINT,
            power: DEFAULT_SOLIMP_POWER,
        }
    }

    /// Construct from MuJoCo's 5-element `[dmin, dmax, width, midpoint, power]` array.
    pub fn from_mj_array(solimp: [f64; 5]) -> Result<Self, ImpedanceError> {
        let imp = Self {
            dmin: solimp[0],
            dmax: solimp[1],
            width_m: solimp[2],
            midpoint: solimp[3],
            power: solimp[4],
        };
        imp.validate()?;
        Ok(imp)
    }

    /// Validate all 5 parameters.
    pub fn validate(&self) -> Result<(), ImpedanceError> {
        if !(self.dmin.is_finite() && self.dmin > 0.0 && self.dmin < 1.0) {
            return Err(ImpedanceError::InvalidSolverImp {
                reason: "dmin must be finite and strictly in (0, 1)",
            });
        }
        if !(self.dmax.is_finite() && self.dmax > 0.0 && self.dmax < 1.0) {
            return Err(ImpedanceError::InvalidSolverImp {
                reason: "dmax must be finite and strictly in (0, 1)",
            });
        }
        if !(self.width_m.is_finite() && self.width_m >= 0.0) {
            return Err(ImpedanceError::InvalidSolverImp {
                reason: "width_m must be finite and >= 0",
            });
        }
        if !(self.midpoint.is_finite() && self.midpoint > 0.0 && self.midpoint < 1.0) {
            return Err(ImpedanceError::InvalidSolverImp {
                reason: "midpoint must be finite and strictly in (0, 1)",
            });
        }
        if !(self.power.is_finite() && self.power >= 1.0) {
            return Err(ImpedanceError::InvalidSolverImp {
                reason: "power must be finite and >= 1.0",
            });
        }
        Ok(())
    }

    /// Clamped asymptotic impedance `dmax` in `[IMPEDANCE_MIN, IMPEDANCE_MAX]`.
    #[inline]
    #[must_use]
    pub fn dmax_clamped(&self) -> f64 {
        self.dmax.clamp(IMPEDANCE_MIN, IMPEDANCE_MAX)
    }

    /// Evaluate MuJoCo's exact `C^1` piecewise power-sigmoid impedance `d(|r|)`
    /// clamped to `[IMPEDANCE_MIN, IMPEDANCE_MAX]`.
    #[must_use]
    pub fn impedance_at(&self, violation_abs: f64) -> f64 {
        let d0 = self.dmin.clamp(IMPEDANCE_MIN, IMPEDANCE_MAX);
        let d_width = self.dmax.clamp(IMPEDANCE_MIN, IMPEDANCE_MAX);
        if (d0 - d_width).abs() == 0.0 {
            return d0;
        }
        let r = if violation_abs.is_finite() {
            violation_abs.abs()
        } else {
            f64::INFINITY
        };
        let x = if self.width_m <= MIN_IMPEDANCE_DENOM {
            1.0
        } else {
            (r / self.width_m).clamp(0.0, 1.0)
        };
        let y = if x <= 0.0 {
            0.0
        } else if x >= 1.0 {
            1.0
        } else if (self.power - 1.0).abs() == 0.0 {
            x
        } else {
            let mid = self.midpoint.clamp(IMPEDANCE_MIN, IMPEDANCE_MAX);
            if x <= mid {
                let a = 1.0 / det_pow_pos(mid, self.power - 1.0);
                a * det_pow_pos(x, self.power)
            } else {
                let one_minus_mid = 1.0 - mid;
                let b = 1.0 / det_pow_pos(one_minus_mid, self.power - 1.0);
                1.0 - b * det_pow_pos(1.0 - x, self.power)
            }
        };
        (d0 + y * (d_width - d0)).clamp(IMPEDANCE_MIN, IMPEDANCE_MAX)
    }
}

#[inline]
fn det_pow_pos(base: f64, exp: f64) -> f64 {
    if exp == 0.0 {
        1.0
    } else if exp == 1.0 {
        base
    } else if exp == 2.0 {
        base * base
    } else if exp == 3.0 {
        base * base * base
    } else {
        det::pow(base, exp)
    }
}

/// Output of [`make_impedance`] matching MuJoCo `mj_makeImpedance`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpedanceResult {
    /// Depth-dependent impedance `d(|r|) in [IMPEDANCE_MIN, IMPEDANCE_MAX]`.
    pub impedance_d: f64,
    /// Mass-scaled normal compliance regularization `R = max(min_r, ((1 - d) / d) * diag_approx)`.
    pub compliance_r: f64,
    /// Spring stiffness coefficient `k` `[1/s^2]`.
    pub stiffness_k: f64,
    /// Damper coefficient `b` `[1/s]`.
    pub damping_b: f64,
    /// Normal reference acceleration `aref_n` `[m/s^2]`.
    pub aref_normal: f64,
    /// Effective time constant `[s]` (post-`refsafe` for `Standard`, `0.0` for `Direct`).
    pub effective_timeconst_s: f64,
}

impl ImpedanceResult {
    /// Tangential/spin/roll reference acceleration `aref_t = -b * vel_t`.
    #[inline]
    #[must_use]
    pub fn aref_tangent(&self, tangent_vel: f64) -> f64 {
        -self.damping_b * tangent_vel
    }
}

/// Compute tangential/spin/roll friction damping coefficient `b_f` `[1/s]` from an
/// explicit pair `solreffriction` override (MuJoCo `engine_core_constraint.c`),
/// matching `make_impedance` (`b = 2 / (dmax * tc)` for `Standard`, or `damping` for `Direct`).
pub fn make_friction_damping_b(
    solref_friction: SolverRef,
    solimp: SolverImp,
    dt_s: f64,
    refsafe: bool,
) -> Result<f64, ImpedanceError> {
    solref_friction.validate()?;
    solimp.validate()?;
    if !(dt_s.is_finite() && dt_s > 0.0) {
        return Err(ImpedanceError::InvalidInput {
            reason: "dt_s must be finite and > 0",
        });
    }
    let dmax = solimp.dmax_clamped();
    let b = match solref_friction {
        SolverRef::Standard { timeconst_s, .. } => {
            let tc = if refsafe {
                timeconst_s.max(2.0 * dt_s)
            } else {
                timeconst_s
            };
            2.0 / (dmax * tc)
        }
        SolverRef::Direct { damping, .. } => damping,
    };
    if !b.is_finite() {
        return Err(ImpedanceError::InvalidInput {
            reason: "computed friction damping coefficient overflowed finite f64 range",
        });
    }
    Ok(b)
}

/// Compute MuJoCo depth-dependent impedance `d(r)`, mass-scaled compliance `R`,
/// spring-damper `(k, b)`, and normal reference acceleration `aref_n`.
///
/// Sign convention: `signed_distance < 0` is penetration; `signed_distance > 0`
/// is a speculative pre-contact gap where `aref_n = (-signed_distance / dt - normal_vel) / dt`
/// enforces a velocity barrier without premature spring repulsion.
#[allow(clippy::too_many_arguments)]
pub fn make_impedance(
    solref: SolverRef,
    solimp: SolverImp,
    signed_distance: f64,
    normal_vel: f64,
    dt_s: f64,
    diag_approx: f64,
    refsafe: bool,
    min_compliance: f64,
) -> Result<ImpedanceResult, ImpedanceError> {
    solref.validate()?;
    solimp.validate()?;
    if !signed_distance.is_finite() || !normal_vel.is_finite() {
        return Err(ImpedanceError::InvalidInput {
            reason: "signed_distance and normal_vel must be finite",
        });
    }
    if !(dt_s.is_finite() && dt_s > 0.0) {
        return Err(ImpedanceError::InvalidInput {
            reason: "dt_s must be finite and > 0",
        });
    }
    if !(diag_approx.is_finite() && diag_approx > 0.0) {
        return Err(ImpedanceError::InvalidInput {
            reason: "diag_approx must be finite and > 0",
        });
    }
    if !(min_compliance.is_finite() && min_compliance > 0.0) {
        return Err(ImpedanceError::InvalidInput {
            reason: "min_compliance must be finite and > 0",
        });
    }

    let violation_abs = if signed_distance < 0.0 {
        -signed_distance
    } else {
        0.0
    };
    let impedance_d = solimp.impedance_at(violation_abs);
    let dmax = solimp.dmax_clamped();

    let (stiffness_k, damping_b, effective_timeconst_s) = match solref {
        SolverRef::Standard {
            timeconst_s,
            dampratio,
        } => {
            let tc = if refsafe {
                timeconst_s.max(2.0 * dt_s)
            } else {
                timeconst_s
            };
            let b = 2.0 / (dmax * tc);
            let denom = dmax * tc * dampratio;
            let k = 1.0 / (denom * denom);
            (k, b, tc)
        }
        SolverRef::Direct { stiffness, damping } => (stiffness, damping, 0.0),
    };

    let compliance_r = (((1.0 - impedance_d) / impedance_d) * diag_approx).max(min_compliance);
    if !compliance_r.is_finite() || !stiffness_k.is_finite() || !damping_b.is_finite() {
        return Err(ImpedanceError::InvalidInput {
            reason: "computed impedance parameters overflowed finite f64 range",
        });
    }

    let aref_normal = if signed_distance > 0.0 {
        // Divide by `impedance_d` so the regularized solver's realized
        // acceleration `d * aref_normal` hits the exact zero-overshoot velocity
        // barrier `(-gap / dt - vn) / dt` (matching the `1 / dmax` scaling in
        // `stiffness_k` and `damping_b` for penetrating contacts).
        (-signed_distance / dt_s - normal_vel) / (dt_s * impedance_d)
    } else {
        -damping_b * normal_vel - stiffness_k * impedance_d * signed_distance
    };

    Ok(ImpedanceResult {
        impedance_d,
        compliance_r,
        stiffness_k,
        damping_b,
        aref_normal,
        effective_timeconst_s,
    })
}

/// Exact unconstrained rigid-body inverse inertia scalar `J_n M^{-1} J_n^T`
/// for a point contact between bodies `A` and `B` along unit `normal`.
///
/// Pass `inv_mass = 0.0` and zero `inv_inertia_world` for a static fixture.
/// `inv_inertia_world` is a symmetric 3×3 matrix in row-major `[3][3]` order,
/// and `arm = contact_pos - body_com_world`.
#[allow(clippy::too_many_arguments)]
pub fn point_contact_diag_approx(
    inv_mass_a: f64,
    inv_inertia_world_a: &[[f64; 3]; 3],
    arm_a: [f64; 3],
    inv_mass_b: f64,
    inv_inertia_world_b: &[[f64; 3]; 3],
    arm_b: [f64; 3],
    normal: [f64; 3],
) -> Result<f64, ImpedanceError> {
    if !(inv_mass_a.is_finite() && inv_mass_a >= 0.0 && inv_mass_b.is_finite() && inv_mass_b >= 0.0)
    {
        return Err(ImpedanceError::InvalidInput {
            reason: "inverse masses must be finite and >= 0",
        });
    }
    if !is_finite3(arm_a) || !is_finite3(arm_b) || !is_finite3(normal) {
        return Err(ImpedanceError::InvalidInput {
            reason: "lever arms and normal must be finite",
        });
    }
    let n2 = dot3(normal, normal);
    if n2 < MIN_IMPEDANCE_DENOM {
        return Err(ImpedanceError::InvalidInput {
            reason: "contact normal must be nonzero",
        });
    }
    let mut diag = inv_mass_a + inv_mass_b;
    let rxn_a = cross3(arm_a, normal);
    let rxn_b = cross3(arm_b, normal);
    let rot_a = quad_form3(inv_inertia_world_a, rxn_a)?;
    let rot_b = quad_form3(inv_inertia_world_b, rxn_b)?;
    if rot_a < -1.0e-12 || rot_b < -1.0e-12 {
        return Err(ImpedanceError::InvalidInput {
            reason: "inverse inertia tensor produced negative quadratic form",
        });
    }
    diag += rot_a.max(0.0) + rot_b.max(0.0);
    if !(diag.is_finite() && diag > 0.0) {
        return Err(ImpedanceError::InvalidInput {
            reason: "combined point_contact_diag_approx must be finite and > 0",
        });
    }
    Ok(diag)
}

/// Diagonal joint-space inverse inertia `sum_i jac[i]^2 * inv_mass_diag[i]`.
pub fn joint_space_diag_approx(
    jacobian_row: &[f64],
    inv_mass_diag: &[f64],
) -> Result<f64, ImpedanceError> {
    if jacobian_row.len() != inv_mass_diag.len() {
        return Err(ImpedanceError::InvalidInput {
            reason: "jacobian_row and inv_mass_diag length mismatch",
        });
    }
    let mut sum = 0.0_f64;
    for (&j, &w) in jacobian_row.iter().zip(inv_mass_diag.iter()) {
        if !j.is_finite() || !w.is_finite() || w < 0.0 {
            return Err(ImpedanceError::InvalidInput {
                reason: "jacobian entries must be finite and inv_mass_diag >= 0",
            });
        }
        sum += (j * j) * w;
    }
    if !sum.is_finite() {
        return Err(ImpedanceError::InvalidInput {
            reason: "joint_space_diag_approx overflowed finite f64 range",
        });
    }
    Ok(sum)
}

/// Rule for combining equal-priority geom friction coefficients.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FrictionMix {
    /// Elementwise maximum `max(mu_a, mu_b)` (MuJoCo default).
    #[default]
    Max,
    /// Elementwise minimum `min(mu_a, mu_b)` (MuJoCo 4.1.0+ `FrictionMixRule::Min`).
    Min,
    /// Elementwise geometric mean `sqrt(mu_a * mu_b)` (lets low-friction surfaces
    /// such as ice or oil slip without raising geom priority).
    Geometric,
}

/// Rule for combining equal-priority `solref` and `solimp` compliance parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SolMixRule {
    /// Legacy MuJoCo 3.x per-geom `solmix`-weighted arithmetic average.
    #[default]
    WeightedAverage,
    /// MuJoCo 4.1.0+ `mjSOLMIX_SERIES` physical series-spring compliance &
    /// harmonic-mean `dmin`/`dmax` mixing (matches `interface_binding::pair_mixing`).
    Series,
}

/// Convention governing `margin`, `gap`, `includemargin`, and `adhesion` combination.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ContactMixConvention {
    /// Legacy MuJoCo 3.x: `margin = max(a, b)`, `gap = max(a, b)`,
    /// `includemargin = margin - gap`, `adhesion = max(a, b)`.
    #[default]
    LegacyMuJoCo3,
    /// MuJoCo 4.1.0+ / `interface_binding::pair_mixing`: additive
    /// `margin = a + b` (or global `o_margin`), additive `gap = a + b`,
    /// `includemargin = margin`, `detection_reach = margin + gap`,
    /// additive `adhesion = a + b`.
    AdditiveMuJoCo4,
}

/// Full contact-surface mixing policy combining friction, compliance, margin/gap
/// convention, and optional global `<option o_margin="..."><flag override="enable"/></option>`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactMixPolicy {
    /// Friction combination rule for equal-priority geoms.
    pub friction_mix: FrictionMix,
    /// Compliance (`solref` / `solimp`) mixing rule for equal-priority geoms.
    pub sol_mix: SolMixRule,
    /// Margin/gap/adhesion combination convention.
    pub convention: ContactMixConvention,
    /// Optional global `o_margin` override `[m]` (`>= 0`). Preserves per-geom
    /// and per-pair `gap_m` even when set to `Some(0.0)` (MuJoCo `30ab43a`).
    pub margin_override_m: Option<f64>,
}

impl Default for ContactMixPolicy {
    fn default() -> Self {
        Self::legacy_mujoco3(FrictionMix::Max)
    }
}

impl ContactMixPolicy {
    /// Legacy MuJoCo 3.x policy (`max` margin/gap/adhesion, weighted `solmix`).
    #[must_use]
    pub const fn legacy_mujoco3(friction_mix: FrictionMix) -> Self {
        Self {
            friction_mix,
            sol_mix: SolMixRule::WeightedAverage,
            convention: ContactMixConvention::LegacyMuJoCo3,
            margin_override_m: None,
        }
    }

    /// Canonical MuJoCo 4.1.0+ policy (additive margin/gap/adhesion, `mjSOLMIX_SERIES`).
    #[must_use]
    pub const fn mujoco4_series(friction_mix: FrictionMix) -> Self {
        Self {
            friction_mix,
            sol_mix: SolMixRule::Series,
            convention: ContactMixConvention::AdditiveMuJoCo4,
            margin_override_m: None,
        }
    }

    /// Attach a global `<option o_margin>` contact override `[m]` (`>= 0`).
    #[must_use]
    pub const fn with_margin_override_m(mut self, margin_override_m: Option<f64>) -> Self {
        self.margin_override_m = margin_override_m;
        self
    }
}

/// MuJoCo-style per-geom contact surface material properties.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactMaterial {
    /// Contact dimensionality (`1`, `3`, `4`, or `6`; default `Slide3`).
    pub condim: ContactDim,
    /// 5-tuple friction `[slide1, slide2, spin, roll1, roll2]`, all `>= 0`.
    pub friction: FrictionTuple,
    /// Material combination priority (strictly higher priority dominates `condim`,
    /// `friction`, `solref`, and `solimp`).
    pub priority: i32,
    /// Solver-parameter blending weight when priorities tie (`>= 0`, default `1.0`).
    pub solmix: f64,
    /// Constraint reference spring-damper parameterization.
    pub solref: SolverRef,
    /// Depth-dependent impedance sigmoid parameterization.
    pub solimp: SolverImp,
    /// Detection inclusion margin `[m]` (`>= 0`, default `0.0`).
    pub margin_m: f64,
    /// Non-forcing proximity buffer `[m]` (`>= 0`, default `0.0`); active
    /// constraint threshold is `includemargin = margin_m - gap_m`.
    pub gap_m: f64,
    /// Nonnegative translated-cone contact adhesion pull `[N]` (default `0.0`),
    /// shifting the friction cone budget to `||f_T / mu||_2 <= f_n + adhesion_n`.
    pub adhesion_n: f64,
}

impl Default for ContactMaterial {
    fn default() -> Self {
        Self::from_sliding_mu(1.0)
    }
}

impl ContactMaterial {
    /// Construct a `Slide3` contact material from isotropic sliding friction `mu`,
    /// using MuJoCo's canonical torsional (`0.005 * mu`) and rolling (`1e-4 * mu`) ratios.
    #[must_use]
    pub const fn from_sliding_mu(mu: f64) -> Self {
        Self {
            condim: ContactDim::Slide3,
            friction: [mu, mu, 0.005 * mu, 1.0e-4 * mu, 1.0e-4 * mu],
            priority: 0,
            solmix: 1.0,
            solref: SolverRef::Standard {
                timeconst_s: DEFAULT_SOLREF_TIMECONST_S,
                dampratio: DEFAULT_SOLREF_DAMPRATIO,
            },
            solimp: SolverImp {
                dmin: DEFAULT_SOLIMP_DMIN,
                dmax: DEFAULT_SOLIMP_DMAX,
                width_m: DEFAULT_SOLIMP_WIDTH_M,
                midpoint: DEFAULT_SOLIMP_MIDPOINT,
                power: DEFAULT_SOLIMP_POWER,
            },
            margin_m: 0.0,
            gap_m: 0.0,
            adhesion_n: 0.0,
        }
    }

    /// Set contact dimensionality (`1`, `3`, `4`, or `6`).
    #[must_use]
    pub const fn with_condim(mut self, condim: ContactDim) -> Self {
        self.condim = condim;
        self
    }

    /// Set the explicit 5-tuple friction `[slide1, slide2, spin, roll1, roll2]`.
    #[must_use]
    pub const fn with_friction(mut self, friction: FrictionTuple) -> Self {
        self.friction = friction;
        self
    }

    /// Set priority for asymmetric material dominance.
    #[must_use]
    pub const fn with_priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }

    /// Set `solmix` blending weight (`>= 0`).
    #[must_use]
    pub const fn with_solmix(mut self, solmix: f64) -> Self {
        self.solmix = solmix;
        self
    }

    /// Set `solref` spring-damper reference parameters.
    #[must_use]
    pub const fn with_solref(mut self, solref: SolverRef) -> Self {
        self.solref = solref;
        self
    }

    /// Set `solimp` depth-dependent impedance parameters.
    #[must_use]
    pub const fn with_solimp(mut self, solimp: SolverImp) -> Self {
        self.solimp = solimp;
        self
    }

    /// Set detection margin `[m]` (`>= 0`).
    #[must_use]
    pub const fn with_margin_m(mut self, margin_m: f64) -> Self {
        self.margin_m = margin_m;
        self
    }

    /// Set non-forcing proximity buffer `gap_m` `[m]` (`>= 0`).
    #[must_use]
    pub const fn with_gap_m(mut self, gap_m: f64) -> Self {
        self.gap_m = gap_m;
        self
    }

    /// Set nonnegative translated-cone contact adhesion pull `adhesion_n` `[N]`.
    #[must_use]
    pub const fn with_adhesion_n(mut self, adhesion_n: f64) -> Self {
        self.adhesion_n = adhesion_n;
        self
    }

    /// Validate all material parameters.
    pub fn validate(&self) -> Result<(), ImpedanceError> {
        validate_friction_tuple(&self.friction)?;
        if !(self.solmix.is_finite() && self.solmix >= 0.0) {
            return Err(ImpedanceError::InvalidMaterial {
                reason: "solmix must be finite and >= 0",
            });
        }
        self.solref.validate()?;
        self.solimp.validate()?;
        if !(self.margin_m.is_finite() && self.margin_m >= 0.0) {
            return Err(ImpedanceError::InvalidMaterial {
                reason: "margin_m must be finite and >= 0",
            });
        }
        if !(self.gap_m.is_finite() && self.gap_m >= 0.0) {
            return Err(ImpedanceError::InvalidMaterial {
                reason: "gap_m must be finite and >= 0",
            });
        }
        if !(self.adhesion_n.is_finite() && self.adhesion_n >= 0.0) {
            return Err(ImpedanceError::InvalidMaterial {
                reason: "adhesion_n must be finite and >= 0",
            });
        }
        Ok(())
    }
}

/// Explicit geom-pair contact override (MuJoCo `<pair>`).
///
/// Bypasses `contype`/`conaffinity`, `<exclude>`, and parent-child filters when
/// wired into [`crate::broad_phase::filter::CollisionFilter`], and supplies
/// exact pair-level material parameters directly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactPairOverride {
    /// Pair contact dimensionality (`1`, `3`, `4`, or `6`).
    pub condim: ContactDim,
    /// Explicit 5-tuple friction `[slide1, slide2, spin, roll1, roll2]`.
    pub friction: FrictionTuple,
    /// Explicit pair `solref` (normal contact spring-damper).
    pub solref: SolverRef,
    /// Optional explicit pair tangential/spin/roll friction `solreffriction` override.
    pub solref_friction: Option<SolverRef>,
    /// Explicit pair `solimp`.
    pub solimp: SolverImp,
    /// Explicit pair detection margin `[m]` (`>= 0`).
    pub margin_m: f64,
    /// Explicit pair proximity gap `[m]` (`>= 0`).
    pub gap_m: f64,
    /// Explicit pair translated-cone contact adhesion pull `[N]` (`>= 0`).
    pub adhesion_n: f64,
}

impl Default for ContactPairOverride {
    fn default() -> Self {
        Self::from_sliding_mu(1.0)
    }
}

impl ContactPairOverride {
    /// Construct a `Slide3` pair override from sliding friction `mu`.
    #[must_use]
    pub const fn from_sliding_mu(mu: f64) -> Self {
        let m = ContactMaterial::from_sliding_mu(mu);
        Self {
            condim: m.condim,
            friction: m.friction,
            solref: m.solref,
            solref_friction: None,
            solimp: m.solimp,
            margin_m: m.margin_m,
            gap_m: m.gap_m,
            adhesion_n: m.adhesion_n,
        }
    }

    /// Set pair contact dimensionality.
    #[must_use]
    pub const fn with_condim(mut self, condim: ContactDim) -> Self {
        self.condim = condim;
        self
    }

    /// Set explicit pair 5-tuple friction.
    #[must_use]
    pub const fn with_friction(mut self, friction: FrictionTuple) -> Self {
        self.friction = friction;
        self
    }

    /// Set explicit pair `solref`.
    #[must_use]
    pub const fn with_solref(mut self, solref: SolverRef) -> Self {
        self.solref = solref;
        self
    }

    /// Set explicit pair tangential/spin/roll `solreffriction` override.
    #[must_use]
    pub const fn with_solref_friction(mut self, solref_friction: SolverRef) -> Self {
        self.solref_friction = Some(solref_friction);
        self
    }

    /// Set explicit pair `solimp`.
    #[must_use]
    pub const fn with_solimp(mut self, solimp: SolverImp) -> Self {
        self.solimp = solimp;
        self
    }

    /// Set explicit pair detection margin `[m]`.
    #[must_use]
    pub const fn with_margin_m(mut self, margin_m: f64) -> Self {
        self.margin_m = margin_m;
        self
    }

    /// Set explicit pair proximity gap `[m]`.
    #[must_use]
    pub const fn with_gap_m(mut self, gap_m: f64) -> Self {
        self.gap_m = gap_m;
        self
    }

    /// Set explicit pair translated-cone contact adhesion pull `[N]`.
    #[must_use]
    pub const fn with_adhesion_n(mut self, adhesion_n: f64) -> Self {
        self.adhesion_n = adhesion_n;
        self
    }

    /// Validate all override parameters.
    pub fn validate(&self) -> Result<(), ImpedanceError> {
        validate_friction_tuple(&self.friction)?;
        self.solref.validate()?;
        if let Some(srf) = self.solref_friction {
            srf.validate()?;
        }
        self.solimp.validate()?;
        if !(self.margin_m.is_finite() && self.margin_m >= 0.0) {
            return Err(ImpedanceError::InvalidMaterial {
                reason: "pair override margin_m must be finite and >= 0",
            });
        }
        if !(self.gap_m.is_finite() && self.gap_m >= 0.0) {
            return Err(ImpedanceError::InvalidMaterial {
                reason: "pair override gap_m must be finite and >= 0",
            });
        }
        if !(self.adhesion_n.is_finite() && self.adhesion_n >= 0.0) {
            return Err(ImpedanceError::InvalidMaterial {
                reason: "pair override adhesion_n must be finite and >= 0",
            });
        }
        Ok(())
    }
}

/// Effective combined contact parameters ready for narrowphase and constraint assembly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedContactParams {
    /// Combined contact dimensionality.
    pub condim: ContactDim,
    /// Combined 5-tuple friction `[slide1, slide2, spin, roll1, roll2]`.
    pub friction: FrictionTuple,
    /// Combined normal `solref`.
    pub solref: SolverRef,
    /// Optional explicit pair tangential/spin/roll `solreffriction` override.
    pub solref_friction: Option<SolverRef>,
    /// Combined `solimp`.
    pub solimp: SolverImp,
    /// Combined detection margin `[m]`.
    pub margin_m: f64,
    /// Combined non-forcing proximity gap `[m]`.
    pub gap_m: f64,
    /// Constraint activation threshold `[m]` (`margin_m - gap_m` under
    /// `LegacyMuJoCo3`; `margin_m` under `AdditiveMuJoCo4`).
    pub includemargin_m: f64,
    /// Narrowphase detection reach `[m]` (`margin_m + gap_m` under
    /// `AdditiveMuJoCo4`; `margin_m.max(gap_m)` under `LegacyMuJoCo3` so
    /// setting `o_margin = 0.0` never drops per-geom `gap_m`).
    pub detection_reach_m: f64,
    /// Combined translated-cone contact adhesion pull `[N]` (`>= 0`).
    pub adhesion_n: f64,
    /// `true` when produced by an explicit [`ContactPairOverride`].
    pub from_explicit_pair: bool,
}

/// Mix two `SolverRef` values in series (MuJoCo 4.1.0+ `mj_mixSolRef` `mjSOLMIX_SERIES`).
fn mix_solref_series(a: SolverRef, b: SolverRef) -> SolverRef {
    let (std_a, k_zero_a, s_a, z_a, b_dir_a) = match a {
        SolverRef::Standard {
            timeconst_s,
            dampratio,
        } => (true, false, timeconst_s * dampratio, dampratio, 0.0),
        SolverRef::Direct { stiffness, damping } => {
            if stiffness <= 0.0 {
                (false, true, 0.0, 0.0, damping)
            } else {
                let s = 1.0 / det::sqrt(stiffness);
                (false, false, s, 0.5 * damping * s, damping)
            }
        }
    };
    let (std_b, k_zero_b, s_b, z_b, b_dir_b) = match b {
        SolverRef::Standard {
            timeconst_s,
            dampratio,
        } => (true, false, timeconst_s * dampratio, dampratio, 0.0),
        SolverRef::Direct { stiffness, damping } => {
            if stiffness <= 0.0 {
                (false, true, 0.0, 0.0, damping)
            } else {
                let s = 1.0 / det::sqrt(stiffness);
                (false, false, s, 0.5 * damping * s, damping)
            }
        }
    };
    if k_zero_a || k_zero_b {
        let damp = if k_zero_a && k_zero_b {
            if b_dir_a > 0.0 && b_dir_b > 0.0 {
                let lo = b_dir_a.min(b_dir_b);
                let hi = b_dir_a.max(b_dir_b);
                2.0 * lo / (1.0 + lo / hi)
            } else {
                0.0
            }
        } else if k_zero_a {
            b_dir_a
        } else {
            b_dir_b
        };
        return SolverRef::Direct {
            stiffness: 0.0,
            damping: damp.max(0.0),
        };
    }
    let smax = s_a.max(s_b);
    if smax <= 0.0 {
        return a;
    }
    let u_a = s_a / smax;
    let u_b = s_b / smax;
    let c_a = u_a * u_a;
    let c_b = u_b * u_b;
    let c_sum = c_a + c_b;
    let zeta = (c_a * z_a + c_b * z_b) / c_sum;
    let s = smax * det::sqrt(0.5 * c_sum);
    if std_a && std_b {
        SolverRef::Standard {
            timeconst_s: s / zeta,
            dampratio: zeta,
        }
    } else {
        let inv_s = 1.0 / s;
        SolverRef::Direct {
            stiffness: inv_s * inv_s,
            damping: (2.0 * inv_s * zeta).max(0.0),
        }
    }
}

/// Mix two `SolverImp` values in series (MuJoCo 4.1.0+ `mj_mixSolImp` `mjSOLMIX_SERIES`).
fn mix_solimp_series(a: SolverImp, b: SolverImp) -> SolverImp {
    let harmonic = |d1: f64, d2: f64| -> f64 {
        if d1 > 0.0 && d2 > 0.0 {
            let lo = d1.min(d2);
            let hi = d1.max(d2);
            2.0 * lo / (1.0 + lo / hi)
        } else {
            0.0
        }
    };
    SolverImp {
        dmin: harmonic(a.dmin, b.dmin),
        dmax: harmonic(a.dmax, b.dmax),
        width_m: 0.5 * (a.width_m + b.width_m),
        midpoint: 0.5 * (a.midpoint + b.midpoint),
        power: 0.5 * (a.power + b.power),
    }
}

/// Combine two [`ContactMaterial`] surfaces (or apply an explicit `<pair>`
/// override) using the legacy MuJoCo 3.x convention.
pub fn combine_contact_materials(
    a: &ContactMaterial,
    b: &ContactMaterial,
    pair_override: Option<&ContactPairOverride>,
    friction_mix: FrictionMix,
) -> Result<ResolvedContactParams, ImpedanceError> {
    combine_contact_materials_with_policy(
        a,
        b,
        pair_override,
        ContactMixPolicy::legacy_mujoco3(friction_mix),
    )
}

/// Combine two [`ContactMaterial`] surfaces (or apply an explicit `<pair>`
/// override) under an explicit [`ContactMixPolicy`] (MuJoCo 3.x legacy or
/// MuJoCo 4.1.0+ additive `margin`/`gap`/`adhesion` + `mjSOLMIX_SERIES` +
/// gap-preserving global `o_margin` override).
pub fn combine_contact_materials_with_policy(
    a: &ContactMaterial,
    b: &ContactMaterial,
    pair_override: Option<&ContactPairOverride>,
    policy: ContactMixPolicy,
) -> Result<ResolvedContactParams, ImpedanceError> {
    if let Some(om) = policy.margin_override_m
        && !(om.is_finite() && om >= 0.0)
    {
        return Err(ImpedanceError::InvalidMaterial {
            reason: "global contact margin override must be finite and >= 0",
        });
    }
    if let Some(p) = pair_override {
        p.validate()?;
        let margin_m = policy.margin_override_m.unwrap_or(p.margin_m);
        let gap_m = p.gap_m;
        let (includemargin_m, detection_reach_m) = match policy.convention {
            ContactMixConvention::LegacyMuJoCo3 => (margin_m - gap_m, margin_m.max(gap_m)),
            ContactMixConvention::AdditiveMuJoCo4 => (margin_m, margin_m + gap_m),
        };
        return Ok(ResolvedContactParams {
            condim: p.condim,
            friction: p.friction,
            solref: p.solref,
            solref_friction: p.solref_friction,
            solimp: p.solimp,
            margin_m,
            gap_m,
            includemargin_m,
            detection_reach_m,
            adhesion_n: p.adhesion_n,
            from_explicit_pair: true,
        });
    }

    a.validate()?;
    b.validate()?;

    let (margin_m, gap_m, includemargin_m, detection_reach_m) = match policy.convention {
        ContactMixConvention::LegacyMuJoCo3 => {
            let m = policy.margin_override_m.unwrap_or_else(|| a.margin_m.max(b.margin_m));
            let g = a.gap_m.max(b.gap_m);
            (m, g, m - g, m.max(g))
        }
        ContactMixConvention::AdditiveMuJoCo4 => {
            let m = policy.margin_override_m.unwrap_or(a.margin_m + b.margin_m);
            let g = a.gap_m + b.gap_m;
            (m, g, m, m + g)
        }
    };

    if a.priority != b.priority {
        let dom = if a.priority > b.priority { a } else { b };
        return Ok(ResolvedContactParams {
            condim: dom.condim,
            friction: dom.friction,
            solref: dom.solref,
            solref_friction: None,
            solimp: dom.solimp,
            margin_m,
            gap_m,
            includemargin_m,
            detection_reach_m,
            adhesion_n: dom.adhesion_n,
            from_explicit_pair: false,
        });
    }

    let condim = if (a.condim as usize) >= (b.condim as usize) {
        a.condim
    } else {
        b.condim
    };

    let mut friction = [0.0_f64; 5];
    for k in 0..5 {
        friction[k] = match policy.friction_mix {
            FrictionMix::Max => a.friction[k].max(b.friction[k]),
            FrictionMix::Min => a.friction[k].min(b.friction[k]),
            FrictionMix::Geometric => {
                let lo = a.friction[k].min(b.friction[k]);
                let hi = a.friction[k].max(b.friction[k]);
                det::sqrt(lo) * det::sqrt(hi)
            }
        };
    }

    let (solref, solimp) = match policy.sol_mix {
        SolMixRule::Series => (
            mix_solref_series(a.solref, b.solref),
            mix_solimp_series(a.solimp, b.solimp),
        ),
        SolMixRule::WeightedAverage => {
            let w_sum = a.solmix + b.solmix;
            let mix = if w_sum >= MIN_IMPEDANCE_DENOM {
                (a.solmix / w_sum).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let one_minus_mix = 1.0 - mix;

            let solimp = SolverImp {
                dmin: mix * a.solimp.dmin + one_minus_mix * b.solimp.dmin,
                dmax: mix * a.solimp.dmax + one_minus_mix * b.solimp.dmax,
                width_m: mix * a.solimp.width_m + one_minus_mix * b.solimp.width_m,
                midpoint: mix * a.solimp.midpoint + one_minus_mix * b.solimp.midpoint,
                power: mix * a.solimp.power + one_minus_mix * b.solimp.power,
            };

            let solref = match (a.solref, b.solref) {
                (
                    SolverRef::Standard {
                        timeconst_s: tc_a,
                        dampratio: dr_a,
                    },
                    SolverRef::Standard {
                        timeconst_s: tc_b,
                        dampratio: dr_b,
                    },
                ) => SolverRef::Standard {
                    timeconst_s: mix * tc_a + one_minus_mix * tc_b,
                    dampratio: mix * dr_a + one_minus_mix * dr_b,
                },
                (
                    SolverRef::Direct {
                        stiffness: k_a,
                        damping: b_a,
                    },
                    SolverRef::Direct {
                        stiffness: k_b,
                        damping: b_b,
                    },
                ) => SolverRef::Direct {
                    stiffness: mix * k_a + one_minus_mix * k_b,
                    damping: mix * b_a + one_minus_mix * b_b,
                },
                (sr_a, sr_b) => {
                    // MuJoCo rule for mixed Standard vs Direct: dominant solmix wins;
                    // on exact tie prefer Standard deterministically.
                    if a.solmix > b.solmix {
                        sr_a
                    } else if b.solmix > a.solmix {
                        sr_b
                    } else if matches!(sr_a, SolverRef::Standard { .. }) {
                        sr_a
                    } else {
                        sr_b
                    }
                }
            };
            (solref, solimp)
        }
    };

    let adhesion_n = match policy.convention {
        ContactMixConvention::LegacyMuJoCo3 => a.adhesion_n.max(b.adhesion_n),
        ContactMixConvention::AdditiveMuJoCo4 => a.adhesion_n + b.adhesion_n,
    };

    Ok(ResolvedContactParams {
        condim,
        friction,
        solref,
        solref_friction: None,
        solimp,
        margin_m,
        gap_m,
        includemargin_m,
        detection_reach_m,
        adhesion_n,
        from_explicit_pair: false,
    })
}

/// Output of [`cull_contact_manifold`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifoldCullReport {
    /// Indices into the input contact slice retained after deduplication and
    /// deepest + farthest-point reduction (strictly sorted ascending).
    pub kept_indices: Vec<usize>,
    /// Number of redundant or excess contacts discarded (`input.len() - kept_indices.len()`).
    pub culled_count: usize,
}

/// Deterministically deduplicate near-coincident contacts (keeping deepest per
/// cluster on matching face normals) and reduce a pair's contact manifold to at
/// most `max_contacts` well-spread support points via deepest + farthest-point
/// sampling.
///
/// Passing `max_contacts == 0` disables the upper cap while still running
/// near-coincident deduplication.
pub fn cull_contact_manifold(
    contacts: &[ContactPoint],
    max_contacts: usize,
    dedup_tol_m: f64,
) -> Result<ManifoldCullReport, ImpedanceError> {
    if !(dedup_tol_m.is_finite() && dedup_tol_m >= 0.0) {
        return Err(ImpedanceError::InvalidManifold {
            reason: "dedup_tol_m must be finite and >= 0",
        });
    }
    for c in contacts {
        if !c.distance.is_finite() || !is_finite3(c.position) || !is_finite3(c.normal) {
            return Err(ImpedanceError::InvalidManifold {
                reason: "contact position, normal, and distance must be finite",
            });
        }
    }
    if contacts.is_empty() {
        return Ok(ManifoldCullReport {
            kept_indices: Vec::new(),
            culled_count: 0,
        });
    }

    // Step 1: Sort indices deterministically by deepest distance first, then position, then index.
    let mut order: Vec<usize> = (0..contacts.len()).collect();
    order.sort_by(|&i, &j| {
        let ci = &contacts[i];
        let cj = &contacts[j];
        ci.distance
            .total_cmp(&cj.distance)
            .then_with(|| ci.position[0].total_cmp(&cj.position[0]))
            .then_with(|| ci.position[1].total_cmp(&cj.position[1]))
            .then_with(|| ci.position[2].total_cmp(&cj.position[2]))
            .then_with(|| i.cmp(&j))
    });

    // Step 2: Deduplicate near-coincident points with aligned normals (deepest wins).
    let tol2 = dedup_tol_m * dedup_tol_m;
    let mut deduped: Vec<usize> = Vec::with_capacity(order.len());
    for idx in order {
        let cand = &contacts[idx];
        let mut duplicate = false;
        if dedup_tol_m > 0.0 {
            for &kept_idx in &deduped {
                let kept = &contacts[kept_idx];
                if dot3(cand.normal, kept.normal) >= DEDUP_NORMAL_DOT_THRESHOLD
                    && dist2(cand.position, kept.position) <= tol2
                {
                    duplicate = true;
                    break;
                }
            }
        }
        if !duplicate {
            deduped.push(idx);
        }
    }

    // Step 3: Deepest + greedy farthest-point spread down to `max_contacts`.
    let mut selected = if max_contacts == 0 || deduped.len() <= max_contacts {
        deduped
    } else {
        let mut chosen = Vec::with_capacity(max_contacts);
        let mut used = vec![false; deduped.len()];
        // Slot 0 is always the deepest contact (`deduped[0]`).
        chosen.push(deduped[0]);
        used[0] = true;

        while chosen.len() < max_contacts {
            let mut best_pos: Option<usize> = None;
            let mut best_min_d2 = -1.0_f64;
            for (pos, &cand_idx) in deduped.iter().enumerate() {
                if used[pos] {
                    continue;
                }
                let p = contacts[cand_idx].position;
                let mut min_d2 = f64::INFINITY;
                for &sel_idx in &chosen {
                    let d2 = dist2(p, contacts[sel_idx].position);
                    if d2 < min_d2 {
                        min_d2 = d2;
                    }
                }
                let better = match best_pos {
                    None => true,
                    Some(prev_pos) => match min_d2.total_cmp(&best_min_d2) {
                        Ordering::Greater => true,
                        Ordering::Less => false,
                        Ordering::Equal => {
                            let prev_idx = deduped[prev_pos];
                            contacts[cand_idx]
                                .distance
                                .total_cmp(&contacts[prev_idx].distance)
                                .then_with(|| cand_idx.cmp(&prev_idx))
                                == Ordering::Less
                        }
                    },
                };
                if better {
                    best_min_d2 = min_d2;
                    best_pos = Some(pos);
                }
            }
            if let Some(pos) = best_pos {
                used[pos] = true;
                chosen.push(deduped[pos]);
            } else {
                break;
            }
        }
        chosen
    };

    selected.sort_unstable();
    let culled_count = contacts.len() - selected.len();
    Ok(ManifoldCullReport {
        kept_indices: selected,
        culled_count,
    })
}

/// One independent connected component of dynamic trees coupled by contacts,
/// grasps, or other constraints (MuJoCo `mj_island` style).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConstraintIsland {
    /// Sorted ascending tree indices belonging to this island.
    pub trees: Vec<usize>,
    /// Sorted ascending indices into the caller's edge slice touching this island.
    pub edge_indices: Vec<usize>,
}

/// Deterministically partition constrained dynamic trees and constraint edges
/// into independent [`ConstraintIsland`] components via union-find.
///
/// Each edge `(tree_a, tree_b)` represents a contact, grasp, or equality row
/// (`None` denotes the static world). Unconstrained trees with no incident
/// edges are omitted; edges between two static endpoints `(None, None)` are
/// ignored.
pub fn discover_contact_islands(
    tree_count: usize,
    edges: &[(Option<usize>, Option<usize>)],
) -> Result<Vec<ConstraintIsland>, ImpedanceError> {
    for &(ta, tb) in edges {
        if let Some(t) = ta
            && t >= tree_count
        {
            return Err(ImpedanceError::TreeOutOfRange {
                tree: t,
                tree_count,
            });
        }
        if let Some(t) = tb
            && t >= tree_count
        {
            return Err(ImpedanceError::TreeOutOfRange {
                tree: t,
                tree_count,
            });
        }
    }
    if tree_count == 0 || edges.is_empty() {
        return Ok(Vec::new());
    }

    let mut parent: Vec<usize> = (0..tree_count).collect();
    let mut touched = vec![false; tree_count];

    for &(ta, tb) in edges {
        if let Some(a) = ta {
            touched[a] = true;
        }
        if let Some(b) = tb {
            touched[b] = true;
        }
        if let (Some(a), Some(b)) = (ta, tb)
            && a != b
        {
            uf_union(&mut parent, a, b);
        }
    }

    // Assign compact island slot to each active root in ascending tree order.
    let mut root_to_slot: Vec<Option<usize>> = vec![None; tree_count];
    let mut islands: Vec<ConstraintIsland> = Vec::new();
    for t in 0..tree_count {
        if !touched[t] {
            continue;
        }
        let root = uf_find(&mut parent, t);
        let slot = if let Some(s) = root_to_slot[root] {
            s
        } else {
            let s = islands.len();
            root_to_slot[root] = Some(s);
            islands.push(ConstraintIsland {
                trees: Vec::new(),
                edge_indices: Vec::new(),
            });
            s
        };
        islands[slot].trees.push(t);
    }

    for (edge_idx, &(ta, tb)) in edges.iter().enumerate() {
        let rep = ta.or(tb);
        if let Some(t) = rep {
            let root = uf_find(&mut parent, t);
            if let Some(slot) = root_to_slot[root] {
                islands[slot].edge_indices.push(edge_idx);
            }
        }
    }

    Ok(islands)
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn uf_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra < rb {
        parent[rb] = ra;
    } else if rb < ra {
        parent[ra] = rb;
    }
}

fn validate_friction_tuple(friction: &FrictionTuple) -> Result<(), ImpedanceError> {
    for &f in friction {
        if !(f.is_finite() && f >= 0.0) {
            return Err(ImpedanceError::InvalidMaterial {
                reason: "friction tuple entries must be finite and >= 0",
            });
        }
    }
    Ok(())
}

#[inline]
fn is_finite3(a: [f64; 3]) -> bool {
    a[0].is_finite() && a[1].is_finite() && a[2].is_finite()
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dist2(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

fn quad_form3(m: &[[f64; 3]; 3], v: [f64; 3]) -> Result<f64, ImpedanceError> {
    for row in m {
        if !is_finite3(*row) {
            return Err(ImpedanceError::InvalidInput {
                reason: "inverse inertia tensor entries must be finite",
            });
        }
    }
    let mv0 = m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2];
    let mv1 = m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2];
    let mv2 = m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2];
    Ok(v[0] * mv0 + v[1] * mv1 + v[2] * mv2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_cp(pos: [f64; 3], normal: [f64; 3], distance: f64) -> ContactPoint {
        ContactPoint {
            position: pos,
            normal,
            tangent1: [1.0, 0.0, 0.0],
            tangent2: [0.0, 1.0, 0.0],
            distance,
        }
    }

    #[test]
    fn solimp_sigmoid_matches_exact_mujoco_endpoints_midpoint_and_monotonicity() {
        let imp = SolverImp::default();
        assert!((imp.impedance_at(0.0) - 0.90).abs() < 1e-15);
        assert!((imp.impedance_at(0.0005) - 0.925).abs() < 1e-15);
        assert!((imp.impedance_at(0.001) - 0.95).abs() < 1e-15);
        assert!((imp.impedance_at(0.05) - 0.95).abs() < 1e-15);

        // Strict C^1 monotonicity across the width with asymmetric midpoint and cubic power.
        let asym = SolverImp {
            dmin: 0.80,
            dmax: 0.98,
            width_m: 0.01,
            midpoint: 0.3,
            power: 3.0,
        };
        assert!((asym.impedance_at(0.003) - (0.80 + 0.3 * 0.18)).abs() < 1e-14);
        let mut prev = asym.impedance_at(0.0);
        for k in 1..=20 {
            let cur = asym.impedance_at(0.01 * (k as f64) / 20.0);
            assert!(cur >= prev - 1e-15);
            prev = cur;
        }
        assert!((prev - 0.98).abs() < 1e-14);
    }

    #[test]
    fn make_impedance_scales_r_by_diag_approx_for_mass_invariant_equilibrium_sag() {
        let solref = SolverRef::Standard {
            timeconst_s: 0.02,
            dampratio: 1.0,
        };
        let solimp = SolverImp::default();
        let dt = 0.002;
        let g = 9.81;

        // Compare a 0.1 kg cup and a 200 kg industrial robot (2000x mass ratio).
        let cup = make_impedance(solref, solimp, -0.001, 0.0, dt, 1.0 / 0.1, true, 1e-12)
            .expect("cup impedance");
        let robot = make_impedance(solref, solimp, -0.001, 0.0, dt, 1.0 / 200.0, true, 1e-12)
            .expect("robot impedance");

        assert!((cup.compliance_r / robot.compliance_r - 2000.0).abs() < 1e-9);
        // Equilibrium sag: f = m*g = (-k * d * pos) / R  =>  -pos = m*g*R / (k*d)
        let sag_cup = (0.1 * g * cup.compliance_r) / (cup.stiffness_k * cup.impedance_d);
        let sag_robot = (200.0 * g * robot.compliance_r) / (robot.stiffness_k * robot.impedance_d);
        assert!(
            (sag_cup - sag_robot).abs() < 1e-15,
            "equilibrium sag must be mass-invariant: cup={sag_cup} robot={sag_robot}"
        );
        assert!(sag_cup > 1e-4 && sag_cup < 3e-4);

        // Refsafe clamps timeconst < 2 * dt up to 2 * dt.
        let stiff = SolverRef::Standard {
            timeconst_s: 0.001,
            dampratio: 1.0,
        };
        let clamped = make_impedance(stiff, solimp, -0.001, 0.0, 0.005, 1.0, true, 1e-12)
            .expect("refsafe");
        assert!((clamped.effective_timeconst_s - 0.010).abs() < 1e-15);

        // Direct mode matches [-stiffness, -damping] verbatim.
        let direct = SolverRef::from_mj_array([-5000.0, -80.0]).expect("direct");
        let res_dir = make_impedance(direct, solimp, -0.002, -0.5, dt, 1.0, true, 1e-12)
            .expect("direct imp");
        assert!((res_dir.stiffness_k - 5000.0).abs() < 1e-15);
        assert!((res_dir.damping_b - 80.0).abs() < 1e-15);
        assert!((res_dir.aref_tangent(0.25) - (-20.0)).abs() < 1e-15);

        // Speculative gap branch produces exact `d * aref_normal = (-gap/dt - vn)/dt` velocity barrier.
        let spec = make_impedance(solref, solimp, 0.004, -1.0, 0.002, 1.0, true, 1e-12)
            .expect("speculative");
        let realized_accel = spec.impedance_d * spec.aref_normal;
        assert!((realized_accel - ((-0.004 / 0.002 - (-1.0)) / 0.002)).abs() < 1e-12);
    }

    #[test]
    fn point_contact_diag_approx_matches_translation_plus_lever_arm_rotation() {
        let inv_i = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]];
        let zero_i = [[0.0; 3]; 3];
        // Mass 2 kg (inv_m = 0.5), lever arm [0.2, 0, 0], normal [0, 0, 1] -> r x n = [0, -0.2, 0]
        // diag = 0.5 + 10 * 0.04 = 0.9
        let d = point_contact_diag_approx(
            0.5,
            &inv_i,
            [0.2, 0.0, 0.0],
            0.0,
            &zero_i,
            [0.0; 3],
            [0.0, 0.0, 1.0],
        )
        .expect("diag");
        assert!((d - 0.9).abs() < 1e-14);
    }

    #[test]
    fn combine_contact_materials_enforces_priority_solmix_friction_mix_and_pair_override() {
        let rubber = ContactMaterial::from_sliding_mu(0.9)
            .with_condim(ContactDim::Slide3)
            .with_solmix(3.0)
            .with_margin_m(0.002)
            .with_gap_m(0.0005);
        let oil = ContactMaterial::from_sliding_mu(0.04)
            .with_condim(ContactDim::Roll6)
            .with_priority(2)
            .with_solmix(1.0)
            .with_margin_m(0.005)
            .with_gap_m(0.002);

        // Higher priority oil dominates condim & friction while margin/gap still take max.
        let p_res = combine_contact_materials(&rubber, &oil, None, FrictionMix::Max)
            .expect("priority combine");
        assert_eq!(p_res.condim, ContactDim::Roll6);
        assert!((p_res.friction[0] - 0.04).abs() < 1e-15);
        assert!((p_res.margin_m - 0.005).abs() < 1e-15);
        assert!((p_res.gap_m - 0.002).abs() < 1e-15);
        assert!((p_res.includemargin_m - 0.003).abs() < 1e-15);

        // Equal priority with FrictionMix::Geometric blends friction via sqrt and solref via solmix.
        let oil_eq = oil
            .with_priority(0)
            .with_solref(SolverRef::Standard {
                timeconst_s: 0.04,
                dampratio: 2.0,
            });
        let g_res = combine_contact_materials(&rubber, &oil_eq, None, FrictionMix::Geometric)
            .expect("geometric combine");
        assert!((g_res.friction[0] - det::sqrt(0.9 * 0.04)).abs() < 1e-14);
        match g_res.solref {
            SolverRef::Standard {
                timeconst_s,
                dampratio,
            } => {
                // mix = 3 / (3 + 1) = 0.75
                assert!((timeconst_s - (0.75 * 0.02 + 0.25 * 0.04)).abs() < 1e-15);
                assert!((dampratio - (0.75 * 1.0 + 0.25 * 2.0)).abs() < 1e-15);
            }
            SolverRef::Direct { .. } => panic!("expected Standard solref"),
        }

        // Explicit <pair> override supersedes both geoms completely.
        let fric_sr = SolverRef::Standard {
            timeconst_s: 0.005,
            dampratio: 1.0,
        };
        let ov = ContactPairOverride::from_sliding_mu(0.25)
            .with_condim(ContactDim::Spin4)
            .with_solref_friction(fric_sr)
            .with_margin_m(0.01)
            .with_gap_m(0.004)
            .with_adhesion_n(12.5);
        let o_res = combine_contact_materials(&rubber, &oil, Some(&ov), FrictionMix::Max)
            .expect("override combine");
        assert!(o_res.from_explicit_pair);
        assert_eq!(o_res.condim, ContactDim::Spin4);
        assert_eq!(o_res.solref_friction, Some(fric_sr));
        assert!((o_res.friction[0] - 0.25).abs() < 1e-15);
        assert!((o_res.includemargin_m - 0.006).abs() < 1e-15);
        assert!((o_res.adhesion_n - 12.5).abs() < 1e-15);

        // make_friction_damping_b matches make_impedance's damping_b for Standard (with refsafe) & Direct.
        let b_std = make_friction_damping_b(fric_sr, SolverImp::default(), 0.004, true)
            .expect("std friction b");
        let b_std_expected = 2.0 / (SolverImp::default().dmax_clamped() * 0.008);
        assert!((b_std - b_std_expected).abs() < 1e-12);
        let b_std_nosafe = make_friction_damping_b(fric_sr, SolverImp::default(), 0.004, false)
            .expect("std friction b no refsafe");
        let b_std_nosafe_expected = 2.0 / (SolverImp::default().dmax_clamped() * 0.005);
        assert!((b_std_nosafe - b_std_nosafe_expected).abs() < 1e-12);
        let b_dir = make_friction_damping_b(
            SolverRef::Direct {
                stiffness: 100.0,
                damping: 42.5,
            },
            SolverImp::default(),
            0.004,
            true,
        )
        .expect("direct friction b");
        assert!((b_dir - 42.5).abs() < 1e-15);
        assert!(
            ov.with_solref_friction(SolverRef::Standard {
                timeconst_s: -1.0,
                dampratio: 1.0,
            })
            .validate()
            .is_err()
        );

        // Adhesion precedence without override: higher priority dominates, equal priority takes max.
        let sticky = rubber.with_adhesion_n(4.0);
        let oily = oil.with_adhesion_n(0.5);
        let prio_adh = combine_contact_materials(&sticky, &oily, None, FrictionMix::Max)
            .expect("priority adhesion");
        assert!((prio_adh.adhesion_n - 0.5).abs() < 1e-15);
        let tie_adh = combine_contact_materials(
            &sticky,
            &oily.with_priority(0),
            None,
            FrictionMix::Max,
        )
        .expect("tie adhesion");
        assert!((tie_adh.adhesion_n - 4.0).abs() < 1e-15);

        // Invalid adhesion_n (< 0 or NaN) fails closed.
        assert!(rubber.with_adhesion_n(-0.1).validate().is_err());
        assert!(rubber.with_adhesion_n(f64::NAN).validate().is_err());
        assert!(ov.with_adhesion_n(-1.0).validate().is_err());
    }

    #[test]
    fn combine_contact_materials_v4_matches_series_additive_and_o_margin_gap_preservation() {
        let a = ContactMaterial::from_sliding_mu(0.9)
            .with_margin_m(0.005)
            .with_gap_m(0.01)
            .with_adhesion_n(4.0)
            .with_solref(SolverRef::Standard {
                timeconst_s: 0.02,
                dampratio: 1.0,
            })
            .with_solimp(SolverImp {
                dmin: 0.8,
                dmax: 0.95,
                width_m: 0.002,
                midpoint: 0.5,
                power: 2.0,
            });
        let b = ContactMaterial::from_sliding_mu(0.2)
            .with_margin_m(0.003)
            .with_gap_m(0.015)
            .with_adhesion_n(2.5)
            .with_solref(SolverRef::Standard {
                timeconst_s: 0.04,
                dampratio: 0.5,
            })
            .with_solimp(SolverImp {
                dmin: 0.4,
                dmax: 0.9,
                width_m: 0.004,
                midpoint: 0.3,
                power: 3.0,
            });

        let pol_min = ContactMixPolicy::mujoco4_series(FrictionMix::Min);
        let res = combine_contact_materials_with_policy(&a, &b, None, pol_min)
            .expect("v4 series combine");
        assert!((res.margin_m - 0.008).abs() < 1e-15);
        assert!((res.gap_m - 0.025).abs() < 1e-15);
        assert!((res.includemargin_m - 0.008).abs() < 1e-15);
        assert!((res.detection_reach_m - 0.033).abs() < 1e-15);
        assert!((res.adhesion_n - 6.5).abs() < 1e-15);
        assert!((res.friction[0] - 0.2).abs() < 1e-15);
        // Harmonic mean of dmin = 2*0.4*0.8/(0.4+0.8) = 0.64/1.2 = 8/15.
        assert!((res.solimp.dmin - (8.0 / 15.0)).abs() < 1e-14);
        assert!((res.solimp.width_m - 0.003).abs() < 1e-15);
        // Cross-check exact parity with `interface_binding::pair_mixing::series`!
        let s1 = 0.02_f64 * 1.0;
        let s2 = 0.04_f64 * 0.5; // both s1=s2=0.02 -> c1=c2=1 -> s=0.02, zeta=0.75, tc=0.02/0.75
        let _ = (s1, s2);
        match res.solref {
            SolverRef::Standard {
                timeconst_s,
                dampratio,
            } => {
                assert!((dampratio - 0.75).abs() < 1e-14);
                assert!((timeconst_s - (0.02 / 0.75)).abs() < 1e-14);
            }
            other => panic!("expected Standard series solref, got {other:?}"),
        }

        // Global o_margin = 0.0 override MUST preserve additive gap_m & detection_reach_m (30ab43a)!
        let pol_zero = pol_min.with_margin_override_m(Some(0.0));
        let res_ov = combine_contact_materials_with_policy(&a, &b, None, pol_zero)
            .expect("v4 o_margin=0 combine");
        assert!((res_ov.margin_m - 0.0).abs() < 1e-15);
        assert!((res_ov.includemargin_m - 0.0).abs() < 1e-15);
        assert!((res_ov.gap_m - 0.025).abs() < 1e-15);
        assert!((res_ov.detection_reach_m - 0.025).abs() < 1e-15);
    }

    #[test]
    fn cull_contact_manifold_deduplicates_coincident_and_preserves_patch_corners() {
        let n = [0.0, 0.0, 1.0];
        let contacts = vec![
            mk_cp([0.0, 0.0, 0.0], n, -0.001),       // 0: corner A
            mk_cp([0.00002, 0.0, 0.0], n, -0.005),   // 1: deeper near-duplicate of corner A -> wins
            mk_cp([1.0, 0.0, 0.0], n, -0.002),       // 2: corner B
            mk_cp([1.0, 1.0, 0.0], n, -0.002),       // 3: corner C
            mk_cp([0.0, 1.0, 0.0], n, -0.002),       // 4: corner D
            mk_cp([0.5, 0.5, 0.0], n, -0.0015),      // 5: interior (culled when capped at 4)
            mk_cp([0.5, 0.2, 0.0], n, -0.0012),      // 6: interior (culled)
            mk_cp([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], -0.003), // 7: perpendicular wall face at corner A
        ];
        // With cap 5, we keep all 4 corners + the perpendicular wall contact; interior & duplicate culled.
        let rep = cull_contact_manifold(&contacts, 5, 1e-4).expect("cull");
        assert_eq!(rep.kept_indices.len(), 5);
        assert_eq!(rep.culled_count, 3);
        assert!(rep.kept_indices.contains(&1), "deeper duplicate must survive");
        assert!(!rep.kept_indices.contains(&0), "shallower duplicate must be culled");
        assert!(rep.kept_indices.contains(&2));
        assert!(rep.kept_indices.contains(&3));
        assert!(rep.kept_indices.contains(&4));
    }

    #[test]
    fn discover_contact_islands_partitions_multi_robot_clusters_deterministically() {
        // Trees 0 & 1 collide and touch floor; Tree 2 touches floor alone; Tree 3 is free;
        // Trees 4 & 5 are coupled by grasp.
        let edges = [
            (None, Some(0)),    // 0: robot 0 on floor
            (Some(0), Some(1)), // 1: robot 0 <-> robot 1
            (None, Some(2)),    // 2: robot 2 on floor
            (Some(5), Some(4)), // 3: robot 4 <-> robot 5
            (None, None),       // 4: ignored static-static
        ];
        let islands = discover_contact_islands(6, &edges).expect("islands");
        assert_eq!(islands.len(), 3);
        assert_eq!(islands[0].trees, vec![0, 1]);
        assert_eq!(islands[0].edge_indices, vec![0, 1]);
        assert_eq!(islands[1].trees, vec![2]);
        assert_eq!(islands[1].edge_indices, vec![2]);
        assert_eq!(islands[2].trees, vec![4, 5]);
        assert_eq!(islands[2].edge_indices, vec![3]);
    }

    #[test]
    fn refuses_invalid_parameters_atomically() {
        assert!(SolverRef::from_mj_array([0.02, -10.0]).is_err());
        assert!(SolverRef::from_mj_array([f64::NAN, 1.0]).is_err());
        assert!(SolverImp::from_mj_array([0.0, 0.95, 0.001, 0.5, 2.0]).is_err());
        assert!(SolverImp::from_mj_array([0.90, 0.95, 0.001, 0.5, 0.5]).is_err());
        assert!(
            make_impedance(
                SolverRef::default(),
                SolverImp::default(),
                -0.001,
                0.0,
                0.0,
                1.0,
                true,
                1e-12
            )
            .is_err()
        );
        assert!(discover_contact_islands(2, &[(Some(2), None)]).is_err());
    }
}
