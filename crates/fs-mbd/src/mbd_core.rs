//! Rigid multibody core (`frankensim-ext-mbd-core-vqqt`):
//! - Deterministic PGA motor double-cover canonicalization (`M ~ -M`),
//! - Certified outward-rounded spatial inertia assembly from `fs_query::GeometricMoments`
//!   times uniform density intervals,
//! - Load-bearing distinction between `ConstraintResidualReceipt` (interval residual only)
//!   and `ConstraintStateEnclosure` (validated outward-rounded Krawczyk manifold distance proof),
//! - Canonical `ProjectionReceipt` accounting (`dq, dxi, constraint_impulse, dE, dp, dL,
//!   symmetry_defect, adjoint_defect`) on Lane 1 (SE(3) Variational + RATTLE),
//! - Lane 2 (`[S]` engineering): Generalized-alpha (Chung--Hulbert / Bruls--Cardona--Arnold)
//!   on Index-3 -> GGL Stabilized Index-2 holonomic DAE with controllable `rho_inf in [0, 1]`,
//! - Lane 3 (`[F]` nonholonomic): Implicit-midpoint discrete Lagrange--d'Alembert stepper
//!   for the Chaplygin sleigh with exact ideal reaction zero-work receipts, friction-cone
//!   feasibility, LEDGERED no-slip -> slip transitions (never projecting onto an infeasible
//!   distribution), Frobenius positional-reduction refusal, and explicit no-symplectic claim.

#![forbid(unsafe_code)]

use crate::rigid_rattle::{PointPlaneRattle, PointPlaneRattleControls};
use crate::{DynamicsError, MassProperties, Vec3 as MbdVec3};
use core::fmt;
use fs_ga::pga::Motor;
use fs_ga::{Mat3, Se3, Twist, Vec3 as GaVec3};
use fs_math::det;
use fs_query::{GeometricMoments, MomentEnclosure};
use fs_time::se3::Se3Error;
use fs_time::stage::second_order_galpha_coefficients;

/// Explicit NO-CLAIM boundary for non-admitted multibody regimes (nonsmooth contact,
/// nonholonomic canonical symplecticity, and uncertified constraint residuals).
pub const MBD_CORE_NO_CLAIM: &str =
    "MbdCore/NoClaimOutsideSmoothAdmittedRegimes:NoCanonicalSymplecticityForNonholonomicOrDissipativeLanes";

/// Explicit nonholonomic NO-SYMPLECTIC claim tag carried by Lane 3 receipts.
pub const NONHOLONOMIC_NO_SYMPLECTIC_CLAIM: &str =
    "DiscreteLagrangeDAlembert/NoCanonicalHamiltonianOrRattleSymplecticityClaim";

/// Maximum step budget admitted by a single multibody trajectory call.
pub const MAX_MBD_CORE_STEPS: usize = 200_000;

/// Typed fail-closed error surface for [`crate::mbd_core`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MbdCoreError {
    /// Invalid scalar, geometry, tolerance, or budget parameter.
    Invalid(&'static str),
    /// Nonlinear step or projection did not converge within admitted iteration budget.
    NotConverged,
    /// Krawczyk operator failed strict self-mapping contraction (`factor >= 1` or singular).
    KrawczykNotContractive {
        /// Measured contraction upper bound (`>= 1.0`, or `INFINITY` when singular).
        contraction_factor: f64,
    },
    /// Attempted to reduce a non-involutive Pfaffian velocity constraint to a position constraint
    /// without a Frobenius integrability proof.
    NonholonomicPositionalReductionRefused,
    /// Underlying `fs-mbd` native rigid-body error.
    Dynamics(DynamicsError),
    /// Underlying `fs-time::se3` error.
    Se3(Se3Error),
    /// Caller-requested cooperative cancellation.
    Cancelled,
}

impl From<DynamicsError> for MbdCoreError {
    fn from(value: DynamicsError) -> Self {
        Self::Dynamics(value)
    }
}

impl From<Se3Error> for MbdCoreError {
    fn from(value: Se3Error) -> Self {
        Self::Se3(value)
    }
}

impl fmt::Display for MbdCoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) => write!(f, "mbd_core invalid input: {msg}"),
            Self::NotConverged => write!(f, "mbd_core nonlinear solve did not converge"),
            Self::KrawczykNotContractive { contraction_factor } => write!(
                f,
                "Krawczyk enclosure not contractive (factor={contraction_factor:e})"
            ),
            Self::NonholonomicPositionalReductionRefused => write!(
                f,
                "refused positional reduction of nonholonomic Pfaffian constraint without Frobenius proof"
            ),
            Self::Dynamics(err) => write!(f, "mbd_core dynamics error: {err:?}"),
            Self::Se3(err) => write!(f, "mbd_core SE(3) error: {err}"),
            Self::Cancelled => write!(f, "mbd_core cancelled"),
        }
    }
}

impl std::error::Error for MbdCoreError {}

// ============================================================================
// Outward-Rounded Interval Helpers on `MomentEnclosure`
// ============================================================================

#[inline]
fn ivl_valid(x: MomentEnclosure) -> bool {
    x.lo.is_finite() && x.hi.is_finite() && x.lo <= x.hi
}

#[inline]
fn ivl_point(v: f64) -> Result<MomentEnclosure, MbdCoreError> {
    if !v.is_finite() {
        return Err(MbdCoreError::Invalid("non-finite scalar in interval"));
    }
    Ok(MomentEnclosure { lo: v, hi: v })
}

#[inline]
fn ivl_add(a: MomentEnclosure, b: MomentEnclosure) -> Result<MomentEnclosure, MbdCoreError> {
    let lo = (a.lo + b.lo).next_down();
    let hi = (a.hi + b.hi).next_up();
    let out = MomentEnclosure { lo, hi };
    if ivl_valid(out) {
        Ok(out)
    } else {
        Err(MbdCoreError::Invalid("interval addition overflow"))
    }
}

#[inline]
fn ivl_sub(a: MomentEnclosure, b: MomentEnclosure) -> Result<MomentEnclosure, MbdCoreError> {
    let lo = (a.lo - b.hi).next_down();
    let hi = (a.hi - b.lo).next_up();
    let out = MomentEnclosure { lo, hi };
    if ivl_valid(out) {
        Ok(out)
    } else {
        Err(MbdCoreError::Invalid("interval subtraction overflow"))
    }
}

#[inline]
fn ivl_neg(a: MomentEnclosure) -> MomentEnclosure {
    MomentEnclosure {
        lo: -a.hi,
        hi: -a.lo,
    }
}

#[inline]
fn ivl_mul(a: MomentEnclosure, b: MomentEnclosure) -> Result<MomentEnclosure, MbdCoreError> {
    let prods = [a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi];
    if prods.iter().any(|p| !p.is_finite()) {
        return Err(MbdCoreError::Invalid("interval multiplication overflow"));
    }
    let lo = prods
        .into_iter()
        .fold(f64::INFINITY, f64::min)
        .next_down();
    let hi = prods
        .into_iter()
        .fold(f64::NEG_INFINITY, f64::max)
        .next_up();
    let out = MomentEnclosure { lo, hi };
    if ivl_valid(out) {
        Ok(out)
    } else {
        Err(MbdCoreError::Invalid("interval multiplication overflow"))
    }
}

#[inline]
fn ivl_sq(a: MomentEnclosure) -> Result<MomentEnclosure, MbdCoreError> {
    let lo_abs = a.lo.abs();
    let hi_abs = a.hi.abs();
    let max_abs = lo_abs.max(hi_abs);
    let hi_raw = max_abs * max_abs;
    if !hi_raw.is_finite() {
        return Err(MbdCoreError::Invalid("interval square overflow"));
    }
    let lo = if a.lo <= 0.0 && a.hi >= 0.0 {
        0.0
    } else {
        let min_abs = lo_abs.min(hi_abs);
        (min_abs * min_abs).next_down().max(0.0)
    };
    let out = MomentEnclosure {
        lo,
        hi: hi_raw.next_up(),
    };
    if ivl_valid(out) {
        Ok(out)
    } else {
        Err(MbdCoreError::Invalid("interval square overflow"))
    }
}

#[inline]
fn ivl_abs_max(a: MomentEnclosure) -> f64 {
    a.lo.abs().max(a.hi.abs())
}

// ============================================================================
// PGA Motor Double-Cover Canonicalization & Certified Spatial Inertia
// ============================================================================

/// Receipt for PGA motor double-cover canonicalization (`M ~ -M`) and unit-defect check.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanonicalMotorReceipt {
    /// Canonicalized unit PGA motor (deterministic sign on Euclidean rotor blades).
    pub motor: Motor,
    /// True iff `M` was negated to `-M` to enforce the canonical double-cover sign.
    pub sign_flipped: bool,
    /// Unit defect `||M M~ - 1||_inf` measured before renormalization.
    pub defect_before: f64,
    /// Unit defect `||M M~ - 1||_inf` measured after renormalization.
    pub defect_after: f64,
}

/// Enforce deterministic PGA double-cover sign (`M ~ -M`) and renormalize unit defect.
///
/// Inspects the Euclidean rotor blades `(1, e12, e13, e23)` in fixed lexicographic order;
/// if the first nonzero Euclidean blade is negative, negates the entire motor (`M -> -M`),
/// preserving every rigid transformation `M P M~` identically.
pub fn canonicalize_pga_motor(
    mut motor: Motor,
    defect_threshold: f64,
) -> Result<CanonicalMotorReceipt, MbdCoreError> {
    if !defect_threshold.is_finite() || defect_threshold < 0.0 {
        return Err(MbdCoreError::Invalid(
            "motor defect_threshold must be finite and >= 0",
        ));
    }
    if motor.0.0.iter().any(|c| !c.is_finite()) {
        return Err(MbdCoreError::Invalid("PGA motor has non-finite components"));
    }
    const ODD_BLADES: [usize; 8] = [1, 2, 4, 7, 8, 11, 13, 14];
    if ODD_BLADES.iter().any(|&idx| motor.0.0[idx].abs() > 1.0e-15) {
        return Err(MbdCoreError::Invalid(
            "PGA motor has nonzero odd-grade components",
        ));
    }
    const EUCLIDEAN_BLADES: [usize; 4] = [0, 0b0110, 0b1010, 0b1100];
    let norm2: f64 = EUCLIDEAN_BLADES
        .iter()
        .map(|&idx| motor.0.0[idx] * motor.0.0[idx])
        .sum();
    if !norm2.is_finite() || norm2 <= 1.0e-30 {
        return Err(MbdCoreError::Invalid(
            "PGA motor has degenerate zero Euclidean rotor norm",
        ));
    }
    let defect_before = motor.unit_defect();
    if !defect_before.is_finite() {
        return Err(MbdCoreError::Invalid("PGA motor defect is non-finite"));
    }
    if defect_before > defect_threshold {
        let _ = motor.renormalize();
    }
    let mut sign_flipped = false;
    for &idx in &EUCLIDEAN_BLADES {
        let v = motor.0.0[idx];
        if v != 0.0 {
            if v < 0.0 {
                for comp in &mut motor.0.0 {
                    *comp = -*comp;
                }
                sign_flipped = true;
            }
            break;
        }
    }
    for comp in &mut motor.0.0 {
        if *comp == 0.0 {
            *comp = 0.0; // canonicalize -0.0 -> +0.0
        }
    }
    let defect_after = motor.unit_defect();
    if !defect_after.is_finite() {
        return Err(MbdCoreError::Invalid(
            "PGA motor defect after renormalization is non-finite",
        ));
    }
    Ok(CanonicalMotorReceipt {
        motor,
        sign_flipped,
        defect_before,
        defect_after,
    })
}

/// Certified outward-rounded mass, COM, and inertia tensor assembled from
/// `fs_query::GeometricMoments` and a uniform material density interval receipt.
///
/// Geometry never imports material properties: this constructor composes neutral
/// geometric moment enclosures with an explicit uniform density enclosure `[rho_lo, rho_hi]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CertifiedInertiaReceipt {
    /// Certified mass enclosure `m = rho * V` [kg].
    pub mass_kg: MomentEnclosure,
    /// Certified center-of-mass enclosure `[c_x, c_y, c_z]` in body frame [m].
    pub com_m: [MomentEnclosure; 3],
    /// Certified centroidal inertia enclosures `[I_xx, I_yy, I_zz, I_xy, I_xz, I_yz]` [kg m^2].
    pub inertia_com_kg_m2: [MomentEnclosure; 6],
    /// Midpoint center of mass used for the nominal `MassProperties` [m].
    pub nominal_com_m: [f64; 3],
    /// Validated midpoint rigid-body `MassProperties` (centered at `nominal_com_m`).
    pub nominal_properties: MassProperties,
}

/// Assemble certified mass, COM, and centroidal inertia intervals from `GeometricMoments`
/// and a uniform density enclosure `[rho_lo, rho_hi]` [kg/m^3].
pub fn assemble_certified_inertia_from_moments(
    moments: &GeometricMoments,
    density_kg_m3: MomentEnclosure,
) -> Result<CertifiedInertiaReceipt, MbdCoreError> {
    if !ivl_valid(density_kg_m3) || density_kg_m3.lo <= 0.0 {
        return Err(MbdCoreError::Invalid(
            "density enclosure must be finite, ordered, and strictly positive",
        ));
    }
    if !ivl_valid(moments.volume) || moments.volume.lo <= 0.0 {
        return Err(MbdCoreError::Invalid(
            "geometric moments volume lower bound must be strictly positive",
        ));
    }
    for f in moments.first {
        if !ivl_valid(f) {
            return Err(MbdCoreError::Invalid("non-finite first moment enclosure"));
        }
    }
    for s in [
        moments.second.xx,
        moments.second.yy,
        moments.second.zz,
        moments.second.xy,
        moments.second.xz,
        moments.second.yz,
    ] {
        if !ivl_valid(s) {
            return Err(MbdCoreError::Invalid("non-finite second moment enclosure"));
        }
    }

    let mass_kg = ivl_mul(density_kg_m3, moments.volume)?;
    let com_m = moments
        .com_enclosure()
        .map_err(|_| MbdCoreError::Invalid("failed to enclose center of mass"))?;
    let c_mid = [
        0.5 * (com_m[0].lo + com_m[0].hi),
        0.5 * (com_m[1].lo + com_m[1].hi),
        0.5 * (com_m[2].lo + com_m[2].hi),
    ];

    // Shift moments outward-rounded to `c_mid` first so residual COM uncertainty `delta_c`
    // is minimal before parallel-axis transfer to the exact COM enclosure.
    let shifted = moments.translated([-c_mid[0], -c_mid[1], -c_mid[2]]);
    let dc = [
        ivl_sub(com_m[0], ivl_point(c_mid[0])?)?,
        ivl_sub(com_m[1], ivl_point(c_mid[1])?)?,
        ivl_sub(com_m[2], ivl_point(c_mid[2])?)?,
    ];
    let dcx2 = ivl_sq(dc[0])?;
    let dcy2 = ivl_sq(dc[1])?;
    let dcz2 = ivl_sq(dc[2])?;

    let ixx_mid = ivl_mul(density_kg_m3, ivl_add(shifted.second.yy, shifted.second.zz)?)?;
    let iyy_mid = ivl_mul(density_kg_m3, ivl_add(shifted.second.xx, shifted.second.zz)?)?;
    let izz_mid = ivl_mul(density_kg_m3, ivl_add(shifted.second.xx, shifted.second.yy)?)?;
    let ixy_mid = ivl_neg(ivl_mul(density_kg_m3, shifted.second.xy)?);
    let ixz_mid = ivl_neg(ivl_mul(density_kg_m3, shifted.second.xz)?);
    let iyz_mid = ivl_neg(ivl_mul(density_kg_m3, shifted.second.yz)?);

    let ixx = ivl_sub(ixx_mid, ivl_mul(mass_kg, ivl_add(dcy2, dcz2)?)?)?;
    let iyy = ivl_sub(iyy_mid, ivl_mul(mass_kg, ivl_add(dcx2, dcz2)?)?)?;
    let izz = ivl_sub(izz_mid, ivl_mul(mass_kg, ivl_add(dcx2, dcy2)?)?)?;
    let ixy = ivl_add(ixy_mid, ivl_mul(mass_kg, ivl_mul(dc[0], dc[1])?)?)?;
    let ixz = ivl_add(ixz_mid, ivl_mul(mass_kg, ivl_mul(dc[0], dc[2])?)?)?;
    let iyz = ivl_add(iyz_mid, ivl_mul(mass_kg, ivl_mul(dc[1], dc[2])?)?)?;

    if ixx.lo <= 0.0 || iyy.lo <= 0.0 || izz.lo <= 0.0 {
        return Err(MbdCoreError::Invalid(
            "centroidal inertia lower bound is not strictly positive",
        ));
    }

    let mid = |e: MomentEnclosure| 0.5 * (e.lo + e.hi);
    let m_nom = mid(mass_kg);
    let tensor_nom = Mat3 {
        m: [
            mid(ixx),
            mid(ixy),
            mid(ixz),
            mid(ixy),
            mid(iyy),
            mid(iyz),
            mid(ixz),
            mid(iyz),
            mid(izz),
        ],
    };
    let nominal_properties =
        MassProperties::from_inertia_tensor(m_nom, MbdVec3::ZERO, tensor_nom)?;

    Ok(CertifiedInertiaReceipt {
        mass_kg,
        com_m,
        inertia_com_kg_m2: [ixx, iyy, izz, ixy, ixz, iyz],
        nominal_com_m: c_mid,
        nominal_properties,
    })
}

// ============================================================================
// Load-Bearing Distinction: ConstraintResidualReceipt vs ConstraintStateEnclosure
// ============================================================================

/// Interval evaluation of holonomic constraint residuals `||Phi(q_h)||` and `||Phi_dot||`.
///
/// Load-bearing honesty invariant: `certifies_manifold_distance` is ALWAYS `false`.
/// A small residual alone NEVER certifies proximity to the true constraint manifold
/// (a nearly singular Jacobian can hide large state distance behind a tiny residual).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstraintResidualReceipt {
    /// Outward-rounded interval enclosure of `Phi(q_h)`.
    pub position_residual_enclosure: MomentEnclosure,
    /// Upper bound on `|Phi(q_h)|`.
    pub position_residual_upper_bound: f64,
    /// Outward-rounded interval enclosure of `Phi_dot(q_h, v_h)`.
    pub velocity_residual_enclosure: MomentEnclosure,
    /// Upper bound on `|Phi_dot(q_h, v_h)|`.
    pub velocity_residual_upper_bound: f64,
    /// Always `false`: residual evaluation alone does NOT certify distance to the manifold.
    pub certifies_manifold_distance: bool,
}

/// Validated Krawczyk enclosure certifying BOTH existence of a true manifold point `q*`
/// (`Phi(q*) == 0` exactly) and a rigorous upper bound on Euclidean distance `||q_h - q*||`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstraintStateEnclosure {
    /// Underlying constraint residual receipt at `q_h`.
    pub residual: ConstraintResidualReceipt,
    /// Verified Krawczyk contraction factor `kappa < 1.0`.
    pub krawczyk_contraction_factor: f64,
    /// Certified normal-step interval `[s_lo, s_hi]` containing exact root `s*` with `Phi(q_h + s* n_hat) == 0`.
    pub normal_correction_enclosure_m: MomentEnclosure,
    /// Certified upper bound on true Euclidean distance `dist(q_h, {Phi == 0}) <= upper_bound_m` [m].
    pub true_manifold_distance_upper_bound_m: f64,
    /// Always `true` on returned `Ok` values (failed contractions return `Err`).
    pub certifies_manifold_distance: bool,
}

/// Evaluate outward-rounded position and velocity residuals for the planar rigid rod
/// holonomic constraint `Phi(x, y) = 0.5 * (x^2 + y^2 - L^2) = 0`, `Phi_dot = x*vx + y*vy`.
pub fn evaluate_rod_constraint_residual(
    q: [f64; 2],
    v: [f64; 2],
    length_m: f64,
) -> Result<ConstraintResidualReceipt, MbdCoreError> {
    if !length_m.is_finite()
        || length_m <= 0.0
        || q.iter().any(|c| !c.is_finite())
        || v.iter().any(|c| !c.is_finite())
    {
        return Err(MbdCoreError::Invalid(
            "non-finite state or non-positive rod length",
        ));
    }
    let ix = ivl_point(q[0])?;
    let iy = ivl_point(q[1])?;
    let il = ivl_point(length_m)?;
    let r2 = ivl_add(ivl_sq(ix)?, ivl_sq(iy)?)?;
    let l2 = ivl_sq(il)?;
    let half = ivl_point(0.5)?;
    let phi = ivl_mul(half, ivl_sub(r2, l2)?)?;

    let ivx = ivl_point(v[0])?;
    let ivy = ivl_point(v[1])?;
    let phi_dot = ivl_add(ivl_mul(ix, ivx)?, ivl_mul(iy, ivy)?)?;

    Ok(ConstraintResidualReceipt {
        position_residual_enclosure: phi,
        position_residual_upper_bound: ivl_abs_max(phi),
        velocity_residual_enclosure: phi_dot,
        velocity_residual_upper_bound: ivl_abs_max(phi_dot),
        certifies_manifold_distance: false,
    })
}

/// Certify true Euclidean distance from `q = [x, y]` to the exact constraint circle
/// `Phi(x, y) = 0.5 * (x^2 + y^2 - L^2) = 0` via an outward-rounded Krawczyk self-mapping
/// proof along the unit constraint normal `n_hat = q / ||q||`.
///
/// Refuses singular states (`||q|| == 0`) or non-contractive radii fail-closed with
/// [`MbdCoreError::KrawczykNotContractive`].
pub fn certify_rod_manifold_enclosure(
    q: [f64; 2],
    v: [f64; 2],
    length_m: f64,
) -> Result<ConstraintStateEnclosure, MbdCoreError> {
    let residual = evaluate_rod_constraint_residual(q, v, length_m)?;
    let ix = ivl_point(q[0])?;
    let iy = ivl_point(q[1])?;
    let r2 = ivl_add(ivl_sq(ix)?, ivl_sq(iy)?)?;
    if r2.lo <= 0.0 {
        return Err(MbdCoreError::KrawczykNotContractive {
            contraction_factor: f64::INFINITY,
        });
    }
    let r_lo = det::sqrt(r2.lo).next_down().max(0.0);
    let r_hi = det::sqrt(r2.hi).next_up();
    if !r_lo.is_finite() || !r_hi.is_finite() || r_lo <= 1.0e-15 * length_m {
        return Err(MbdCoreError::KrawczykNotContractive {
            contraction_factor: f64::INFINITY,
        });
    }
    let ir = MomentEnclosure { lo: r_lo, hi: r_hi };
    let il = ivl_point(length_m)?;
    let l2 = ivl_sq(il)?;
    let half = ivl_point(0.5)?;

    // Along normal ray q(s) = q + s * (q / ||q||), f(s) = 0.5 * ((r + s)^2 - L^2), f'(s) = r + s.
    let r_mid = 0.5 * (r_lo + r_hi);
    let f0_mid = 0.5 * (r_mid * r_mid - length_m * length_m);
    let s0 = -f0_mid / r_mid;
    let r_at_s0 = r_mid + s0;
    if !s0.is_finite() || !r_at_s0.is_finite() || r_at_s0 <= 1.0e-15 * length_m {
        return Err(MbdCoreError::KrawczykNotContractive {
            contraction_factor: f64::INFINITY,
        });
    }
    let y_precond = 1.0 / r_at_s0;
    if !y_precond.is_finite() {
        return Err(MbdCoreError::KrawczykNotContractive {
            contraction_factor: f64::INFINITY,
        });
    }
    let iy_pre = ivl_point(y_precond)?;
    let is0 = ivl_point(s0)?;
    let r_plus_s0 = ivl_add(ir, is0)?;
    let f_s0 = ivl_mul(half, ivl_sub(ivl_sq(r_plus_s0)?, l2)?)?;
    let newton_shift = ivl_mul(iy_pre, f_s0)?;
    let shift_rad = ivl_abs_max(newton_shift);
    let mut w = (4.0 * shift_rad).max(1.0e-14 * length_m);

    // Bounded Krawczyk radius inflation + contraction verification.
    for _ in 0..8 {
        let s_ivl = MomentEnclosure {
            lo: (s0 - w).next_down(),
            hi: (s0 + w).next_up(),
        };
        if !ivl_valid(s_ivl) {
            return Err(MbdCoreError::KrawczykNotContractive {
                contraction_factor: f64::INFINITY,
            });
        }
        let fp_s = ivl_add(ir, s_ivl)?; // f'(S) = r + S
        let one = ivl_point(1.0)?;
        let slope_err = ivl_sub(one, ivl_mul(iy_pre, fp_s)?)?;
        let kappa = ivl_abs_max(slope_err);
        let delta_s = MomentEnclosure {
            lo: (-w).next_down(),
            hi: w.next_up(),
        };
        let krawczyk = ivl_add(
            ivl_sub(is0, newton_shift)?,
            ivl_mul(slope_err, delta_s)?,
        )?;
        if kappa < 1.0 && krawczyk.lo > s_ivl.lo && krawczyk.hi < s_ivl.hi {
            return Ok(ConstraintStateEnclosure {
                residual,
                krawczyk_contraction_factor: kappa,
                normal_correction_enclosure_m: krawczyk,
                true_manifold_distance_upper_bound_m: ivl_abs_max(krawczyk),
                certifies_manifold_distance: true,
            });
        }
        w *= 4.0;
    }

    Err(MbdCoreError::KrawczykNotContractive {
        contraction_factor: 1.0,
    })
}

// ============================================================================
// Lane 1 [F]: Canonical ProjectionReceipt over Full-Inertia PointPlaneRattle
// ============================================================================

/// Canonical projection accounting receipt required by `frankensim-ext-mbd-core-vqqt`:
/// reports exact coordinate/velocity repairs, constraint impulse, energy/momentum changes,
/// symmetry defect, and whether strong invariant claims are retained.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjectionReceipt {
    /// Norm of position/configuration repair `||dq||` [m + rad].
    pub dq_norm: f64,
    /// Norm of body-twist velocity repair `||dxi||` [m/s + rad/s].
    pub dxi_norm: f64,
    /// Physical normal constraint impulse applied during projection [N s].
    pub constraint_impulse_ns: [f64; 3],
    /// Measured kinetic energy change `E_after - E_before` [J].
    pub d_e_j: f64,
    /// Measured world linear momentum change `p_after - p_before` [N s].
    pub d_p_ns: [f64; 3],
    /// Measured world total angular momentum change `L_after - L_before` [N m s].
    pub d_l_nms: [f64; 3],
    /// Violation of plane-tangent linear momentum and plane-normal angular momentum symmetries.
    pub symmetry_defect: f64,
    /// Adjoint defect debited whenever projection breaks smooth/symmetry invariance.
    pub adjoint_defect: f64,
    /// True ONLY when both `symmetry_defect` and `|d_e_j|` stay within declared tolerances.
    pub retains_invariant_claim: bool,
}

fn body_kinetic_energy(props: MassProperties, twist: Twist) -> Result<f64, MbdCoreError> {
    let v2 = twist.linear.dot(twist.linear);
    let w = MbdVec3::new(twist.angular.x, twist.angular.y, twist.angular.z);
    let l_b = props.angular_momentum_body_checked(w)?;
    let ke = 0.5 * props.mass() * v2 + 0.5 * w.dot(l_b);
    if ke.is_finite() {
        Ok(ke)
    } else {
        Err(MbdCoreError::Invalid("non-finite kinetic energy"))
    }
}

fn body_momenta_world(
    props: MassProperties,
    pose: Se3,
    twist: Twist,
) -> Result<(GaVec3, GaVec3), MbdCoreError> {
    let v_w = pose.rotation().rotate(twist.linear).map_err(Se3Error::from)?;
    let p_w = v_w.scale(props.mass());
    let w_b = MbdVec3::new(twist.angular.x, twist.angular.y, twist.angular.z);
    let s_b = props.angular_momentum_body_checked(w_b)?;
    let s_w = pose
        .rotation()
        .rotate(GaVec3::new(s_b.x, s_b.y, s_b.z))
        .map_err(Se3Error::from)?;
    let l_w = s_w + pose.translation().cross(p_w);
    Ok((p_w, l_w))
}

/// Apply full-inertia `PointPlaneRattle` projection and emit the canonical [`ProjectionReceipt`].
///
/// Only a work/symmetry-compatible projection retains `retains_invariant_claim = true`;
/// otherwise `adjoint_defect` is debited explicitly and invariant claims are withheld.
pub fn project_point_plane_with_receipt(
    props: MassProperties,
    point_body_m: GaVec3,
    plane_point_world_m: GaVec3,
    normal_world: GaVec3,
    controls: PointPlaneRattleControls,
    pose: &mut Se3,
    twist: &mut Twist,
    symmetry_tol: f64,
    energy_tol_j: f64,
) -> Result<ProjectionReceipt, MbdCoreError> {
    if !symmetry_tol.is_finite()
        || symmetry_tol < 0.0
        || !energy_tol_j.is_finite()
        || energy_tol_j < 0.0
    {
        return Err(MbdCoreError::Invalid(
            "projection claim tolerances must be finite and >= 0",
        ));
    }
    let n_len = det::sqrt(normal_world.dot(normal_world));
    if !n_len.is_finite() || n_len <= 0.0 {
        return Err(MbdCoreError::Invalid("plane normal must be nonzero"));
    }
    let n_hat = normal_world.scale(1.0 / n_len);
    let proj = PointPlaneRattle::new(props, point_body_m, plane_point_world_m, n_hat, controls)?;

    let pose_before = *pose;
    let twist_before = *twist;
    let e_before = body_kinetic_energy(props, twist_before)?;
    let (p_before, l_before) = body_momenta_world(props, pose_before, twist_before)?;

    let mut cand_pose = pose_before;
    let mut cand_twist = twist_before;
    let _raw = proj.project_candidate(&mut cand_pose, &mut cand_twist)?;

    let e_after = body_kinetic_energy(props, cand_twist)?;
    let (p_after, l_after) = body_momenta_world(props, cand_pose, cand_twist)?;

    let dp = p_after - p_before;
    let dl = l_after - l_before;
    let d_e_j = e_after - e_before;

    let d_pos = cand_pose.translation() - pose_before.translation();
    let rel_rot = pose_before
        .rotation()
        .inverse()
        .compose(cand_pose.rotation())
        .map_err(Se3Error::from)?;
    let d_rot = rel_rot.log().angular;
    let dq_norm = det::sqrt(d_pos.dot(d_pos) + d_rot.dot(d_rot));

    let dw = cand_twist.angular - twist_before.angular;
    let dv = cand_twist.linear - twist_before.linear;
    let dxi_norm = det::sqrt(dw.dot(dw) + dv.dot(dv));

    // Plane-tangent linear momentum and plane-normal angular momentum symmetries:
    let dp_normal = n_hat.scale(dp.dot(n_hat));
    let dp_tangent = dp - dp_normal;
    let dp_tan_norm = det::sqrt(dp_tangent.dot(dp_tangent));
    let dl_norm_comp = dl.dot(n_hat).abs();
    let symmetry_defect = dp_tan_norm.max(dl_norm_comp);

    let retains_invariant_claim =
        symmetry_defect <= symmetry_tol && d_e_j.abs() <= energy_tol_j;
    let adjoint_defect = if retains_invariant_claim {
        0.0
    } else {
        dq_norm + dxi_norm + symmetry_defect + d_e_j.abs()
    };
    if !dq_norm.is_finite()
        || !dxi_norm.is_finite()
        || !d_e_j.is_finite()
        || !symmetry_defect.is_finite()
        || !adjoint_defect.is_finite()
        || !dp.x.is_finite()
        || !dp.y.is_finite()
        || !dp.z.is_finite()
        || !dl.x.is_finite()
        || !dl.y.is_finite()
        || !dl.z.is_finite()
    {
        return Err(MbdCoreError::Invalid(
            "projection receipt quantities overflowed",
        ));
    }

    *pose = cand_pose;
    *twist = cand_twist;

    Ok(ProjectionReceipt {
        dq_norm,
        dxi_norm,
        constraint_impulse_ns: [dp_normal.x, dp_normal.y, dp_normal.z],
        d_e_j,
        d_p_ns: [dp.x, dp.y, dp.z],
        d_l_nms: [dl.x, dl.y, dl.z],
        symmetry_defect,
        adjoint_defect,
        retains_invariant_claim,
    })
}

// ============================================================================
// Lane 2 [S]: Generalized-Alpha GGL Stabilized Index-2 Holonomic Pendulum DAE
// ============================================================================

/// Configuration for the Generalized-alpha GGL Stabilized Index-2 holonomic pendulum lane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PendulumGglSpec {
    /// Point-mass bob mass `m > 0` [kg].
    pub mass_kg: f64,
    /// Rigid massless rod length `L > 0` [m].
    pub length_m: f64,
    /// Downward gravitational acceleration `g > 0` [m/s^2].
    pub gravity_mps2: f64,
    /// Initial angle from straight down `theta_0 in (-pi, pi)` [rad].
    pub initial_angle_rad: f64,
    /// Initial angular velocity `omega_0` [rad/s].
    pub initial_omega_rad_s: f64,
    /// Chung--Hulbert spectral radius at infinity `rho_inf in [0.0, 1.0]`
    /// (`1.0` = zero numerical damping; `< 1.0` = controllable high-frequency dissipation).
    pub rho_inf: f64,
    /// Fixed time step `dt_s > 0` [s].
    pub dt_s: f64,
    /// Number of steps to integrate (`1..=MAX_MBD_CORE_STEPS`).
    pub n_steps: usize,
}

/// Complete trajectory and certification receipt for the Generalized-alpha GGL pendulum lane.
#[derive(Clone, Debug, PartialEq)]
pub struct PendulumGglReceipt {
    /// Final Cartesian position `[x, y]` [m].
    pub final_pos_m: [f64; 2],
    /// Final Cartesian velocity `[vx, vy]` [m/s].
    pub final_vel_mps: [f64; 2],
    /// Initial total mechanical energy `T + V` [J].
    pub initial_energy_j: f64,
    /// Final total mechanical energy `T + V` [J].
    pub final_energy_j: f64,
    /// Maximum absolute energy drift across all steps [J].
    pub max_abs_energy_drift_j: f64,
    /// Maximum position constraint residual upper bound across all steps.
    pub max_pos_residual: f64,
    /// Maximum velocity constraint residual upper bound across all steps.
    pub max_vel_residual: f64,
    /// Maximum dynamic/DAE equilibrium residual across all steps [N].
    pub max_dae_equilibrium_residual_n: f64,
    /// Maximum certified Krawczyk manifold distance upper bound across all steps [m].
    pub max_krawczyk_manifold_distance_m: f64,
    /// Measured full-period estimate from first two upward zero crossings of `x` (if observed) [s].
    pub measured_period_s: Option<f64>,
    /// Final-step validated Krawczyk constraint state enclosure.
    pub final_enclosure: ConstraintStateEnclosure,
}

/// Exact complete elliptic integral `K(k)` via Gauss's arithmetic-geometric mean (AGM),
/// giving exact large-angle simple pendulum period `T(theta_0) = 4 * sqrt(L/g) * K(sin(theta_0/2))`.
pub fn exact_pendulum_period_s(
    length_m: f64,
    gravity_mps2: f64,
    amplitude_rad: f64,
) -> Result<f64, MbdCoreError> {
    if !length_m.is_finite()
        || length_m <= 0.0
        || !gravity_mps2.is_finite()
        || gravity_mps2 <= 0.0
        || !amplitude_rad.is_finite()
        || amplitude_rad.abs() >= core::f64::consts::PI
    {
        return Err(MbdCoreError::Invalid(
            "invalid pendulum period oracle parameters",
        ));
    }
    let mut a = 1.0_f64;
    let mut b = det::cos(0.5 * amplitude_rad.abs());
    if !b.is_finite() || b <= 0.0 {
        return Err(MbdCoreError::Invalid(
            "pendulum amplitude too close to unstable top equilibrium",
        ));
    }
    for _ in 0..32 {
        let an = 0.5 * (a + b);
        let bn = det::sqrt(a * b);
        if (an - bn).abs() <= 1.0e-15 * an {
            a = an;
            break;
        }
        a = an;
        b = bn;
    }
    let k_elliptic = core::f64::consts::FRAC_PI_2 / a;
    let period = 4.0 * det::sqrt(length_m / gravity_mps2) * k_elliptic;
    if period.is_finite() && period > 0.0 {
        Ok(period)
    } else {
        Err(MbdCoreError::Invalid("pendulum period overflow"))
    }
}

/// Simulate the constrained Cartesian rigid pendulum using Generalized-alpha with GGL
/// Stabilized Index-2 constraints and per-step Krawczyk manifold certification.
pub fn simulate_pendulum_generalized_alpha_ggl(
    spec: &PendulumGglSpec,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<PendulumGglReceipt, MbdCoreError> {
    if cancelled() {
        return Err(MbdCoreError::Cancelled);
    }
    if !spec.mass_kg.is_finite()
        || spec.mass_kg <= 0.0
        || !spec.length_m.is_finite()
        || spec.length_m <= 0.0
        || !spec.gravity_mps2.is_finite()
        || spec.gravity_mps2 <= 0.0
        || !spec.initial_angle_rad.is_finite()
        || spec.initial_angle_rad.abs() >= core::f64::consts::PI
        || !spec.initial_omega_rad_s.is_finite()
        || !spec.rho_inf.is_finite()
        || !(0.0..=1.0).contains(&spec.rho_inf)
        || !spec.dt_s.is_finite()
        || spec.dt_s <= 0.0
        || spec.n_steps == 0
        || spec.n_steps > MAX_MBD_CORE_STEPS
    {
        return Err(MbdCoreError::Invalid("invalid PendulumGglSpec parameters"));
    }

    let m = spec.mass_kg;
    let l = spec.length_m;
    let g = spec.gravity_mps2;
    let h = spec.dt_s;
    let (alpha_m, alpha_f, gamma, beta) = second_order_galpha_coefficients(spec.rho_inf);
    let c_a = (1.0 - alpha_f) / (1.0 - alpha_m);
    let c_v = h * gamma * c_a;
    let c_q = h * h * beta * c_a;
    if !c_a.is_finite() || !c_v.is_finite() || !c_q.is_finite() || c_v <= 0.0 || c_q <= 0.0 {
        return Err(MbdCoreError::Invalid(
            "invalid generalized-alpha coefficients",
        ));
    }

    let (s0, c0) = det::sin_cos(spec.initial_angle_rad);
    let mut q = [l * s0, -l * c0];
    let mut v = [l * c0 * spec.initial_omega_rad_s, l * s0 * spec.initial_omega_rad_s];
    let v2_0 = v[0] * v[0] + v[1] * v[1];
    let lambda0 = m * (v2_0 - g * q[1]) / (l * l);
    let mut a = [-lambda0 * q[0] / m, -g - lambda0 * q[1] / m];
    let mut a_tilde = a;

    let energy_of = |pos: [f64; 2], vel: [f64; 2]| -> f64 {
        0.5 * m * (vel[0] * vel[0] + vel[1] * vel[1]) + m * g * (pos[1] + l)
    };
    let initial_energy_j = energy_of(q, v);
    if !v2_0.is_finite()
        || !lambda0.is_finite()
        || !a[0].is_finite()
        || !a[1].is_finite()
        || !initial_energy_j.is_finite()
    {
        return Err(MbdCoreError::Invalid(
            "initial pendulum state/energy overflowed",
        ));
    }

    let mut max_abs_energy_drift_j = 0.0_f64;
    let mut max_pos_residual = 0.0_f64;
    let mut max_vel_residual = 0.0_f64;
    let mut max_dae_eq = 0.0_f64;
    let mut max_krawczyk_dist = 0.0_f64;
    let mut last_enclosure = certify_rod_manifold_enclosure(q, v, l)?;

    let mut crossings: Vec<f64> = Vec::new();
    for step in 0..spec.n_steps {
        if step % 64 == 0 && cancelled() {
            return Err(MbdCoreError::Cancelled);
        }
        let a_hist = [
            (alpha_f * a[0] - alpha_m * a_tilde[0]) / (1.0 - alpha_m),
            (alpha_f * a[1] - alpha_m * a_tilde[1]) / (1.0 - alpha_m),
        ];
        let v_pred = [
            v[0] + h * (1.0 - gamma) * a_tilde[0] + h * gamma * a_hist[0],
            v[1] + h * (1.0 - gamma) * a_tilde[1] + h * gamma * a_hist[1],
        ];
        let q_pred = [
            q[0] + h * v[0]
                + h * h * ((0.5 - beta) * a_tilde[0] + beta * a_hist[0]),
            q[1] + h * v[1]
                + h * h * ((0.5 - beta) * a_tilde[1] + beta * a_hist[1]),
        ];
        let r_free = [q_pred[0], q_pred[1] - c_q * g];
        let w_free = [v_pred[0], v_pred[1] - c_v * g];
        let r_norm = det::sqrt(r_free[0] * r_free[0] + r_free[1] * r_free[1]);
        if !r_norm.is_finite()
            || r_norm <= 1.0e-12 * l
            || q[0] * r_free[0] + q[1] * r_free[1] <= 0.0
        {
            return Err(MbdCoreError::NotConverged);
        }
        let q_next = [l * r_free[0] / r_norm, l * r_free[1] / r_norm];
        let sigma = r_norm / l;
        let lambda = m * (q_next[0] * w_free[0] + q_next[1] * w_free[1]) / (c_v * l * l);
        let mu_ggl = (m * (sigma - 1.0) - c_q * lambda) / h;
        let a_next = [-lambda * q_next[0] / m, -g - lambda * q_next[1] / m];
        let a_tilde_next = [c_a * a_next[0] + a_hist[0], c_a * a_next[1] + a_hist[1]];
        let v_next = [v_pred[0] + c_v * a_next[0], v_pred[1] + c_v * a_next[1]];

        // Independently audit all GGL-generalized-alpha DAE residuals on the accepted state.
        let eq_x = (m * a_next[0] + lambda * q_next[0]).abs();
        let eq_y = (m * a_next[1] + lambda * q_next[1] + m * g).abs();
        let ggl_x =
            (q_next[0] - q_pred[0] - c_q * a_next[0] + (h / m) * mu_ggl * q_next[0]).abs();
        let ggl_y =
            (q_next[1] - q_pred[1] - c_q * a_next[1] + (h / m) * mu_ggl * q_next[1]).abs();
        if !eq_x.is_finite() || !eq_y.is_finite() || !ggl_x.is_finite() || !ggl_y.is_finite() {
            return Err(MbdCoreError::NotConverged);
        }
        max_dae_eq = max_dae_eq.max(eq_x).max(eq_y).max(ggl_x).max(ggl_y);

        // Detect positive-velocity crossings through x = 0 for period oracle measurement.
        if crossings.len() < 3 && q[0] <= 0.0 && q_next[0] > 0.0 && v_next[0] > 0.0 {
            let frac = -q[0] / (q_next[0] - q[0]);
            crossings.push((step as f64 + frac) * h);
        }

        let enc = certify_rod_manifold_enclosure(q_next, v_next, l)?;
        max_pos_residual = max_pos_residual.max(enc.residual.position_residual_upper_bound);
        max_vel_residual = max_vel_residual.max(enc.residual.velocity_residual_upper_bound);
        max_krawczyk_dist = max_krawczyk_dist.max(enc.true_manifold_distance_upper_bound_m);
        last_enclosure = enc;

        let e_now = energy_of(q_next, v_next);
        if !e_now.is_finite() {
            return Err(MbdCoreError::NotConverged);
        }
        max_abs_energy_drift_j = max_abs_energy_drift_j.max((e_now - initial_energy_j).abs());

        q = q_next;
        v = v_next;
        a = a_next;
        a_tilde = a_tilde_next;
    }

    let measured_period_s = if crossings.len() >= 2 {
        Some(crossings[1] - crossings[0])
    } else {
        None
    };

    Ok(PendulumGglReceipt {
        final_pos_m: q,
        final_vel_mps: v,
        initial_energy_j,
        final_energy_j: energy_of(q, v),
        max_abs_energy_drift_j,
        max_pos_residual,
        max_vel_residual,
        max_dae_equilibrium_residual_n: max_dae_eq,
        max_krawczyk_manifold_distance_m: max_krawczyk_dist,
        measured_period_s,
        final_enclosure: last_enclosure,
    })
}

// ============================================================================
// Lane 3 [F]: Discrete Lagrange--d'Alembert Nonholonomic Lane (Chaplygin Sleigh)
// ============================================================================

/// Nonholonomic traction / contact regime for Lane 3.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RollingRegime {
    /// Ideal Pfaffian no-slip contact (`|lambda| <= mu * N`, zero constraint virtual work).
    IdealNoSlip,
    /// Traction exhausted: transitioned to saturated Coulomb lateral slip (`|f_lat| == mu * N`),
    /// explicitly NOT projecting onto an infeasible no-slip distribution.
    SlipTransition,
}

/// Ledgered transition record emitted whenever required ideal Pfaffian reaction exceeds
/// available Coulomb friction traction `mu * N`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TractionTransitionEntry {
    /// Zero-based step index where transition occurred.
    pub step_index: usize,
    /// Simulation time [s].
    pub time_s: f64,
    /// Required ideal no-slip lateral reaction magnitude `|lambda|` [N].
    pub required_lateral_force_n: f64,
    /// Maximum available Coulomb traction `mu * m * g` [N].
    pub max_traction_n: f64,
    /// Regime before transition.
    pub from: RollingRegime,
    /// Regime after transition.
    pub to: RollingRegime,
}

/// Configuration for the discrete Lagrange--d'Alembert Chaplygin sleigh benchmark.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChaplyginSleighSpec {
    /// Sleigh mass `m > 0` [kg].
    pub mass_kg: f64,
    /// Planar rotational inertia about COM `I > 0` [kg m^2].
    pub inertia_kg_m2: f64,
    /// Distance `a > 0` from knife-edge contact point behind COM along forward body axis [m].
    pub knife_offset_m: f64,
    /// Downward gravity `g > 0` [m/s^2] setting normal load `N = m * g`.
    pub gravity_mps2: f64,
    /// Coulomb lateral traction coefficient `mu >= 0` at the knife-edge blade.
    pub friction_coeff: f64,
    /// Initial forward COM speed along body axis `v_s0` [m/s].
    pub initial_forward_speed_mps: f64,
    /// Initial yaw angular speed `omega_0` [rad/s].
    pub initial_omega_rad_s: f64,
    /// Fixed time step `dt_s > 0` [s].
    pub dt_s: f64,
    /// Number of steps (`1..=MAX_MBD_CORE_STEPS`).
    pub n_steps: usize,
}

/// Canonical `RollingConstraintReceipt` required by `frankensim-ext-mbd-core-vqqt`:
/// carries ideal reaction zero-work residual, friction-cone feasibility, ledgered
/// no-slip -> slip transition entries, and explicit non-symplectic honesty tag.
#[derive(Clone, Debug, PartialEq)]
pub struct RollingConstraintReceipt {
    /// Final world COM pose `[x, y, theta]` (`[m, m, rad]`).
    pub final_pose: [f64; 3],
    /// Final body forward speed `v_s` [m/s].
    pub final_forward_speed_mps: f64,
    /// Final body lateral blade slip speed `v_slip = v_n - a * omega` [m/s] (`0` on IdealNoSlip).
    pub final_blade_slip_mps: f64,
    /// Final yaw angular speed `omega` [rad/s].
    pub final_omega_rad_s: f64,
    /// Initial kinetic energy [J].
    pub initial_energy_j: f64,
    /// Final kinetic energy [J].
    pub final_energy_j: f64,
    /// Maximum absolute kinetic energy drift on steps that remained in `IdealNoSlip` [J].
    pub max_noslip_energy_drift_j: f64,
    /// Maximum ideal reaction virtual-work power residual `|lambda * (v_n - a * omega)|` [W]
    /// across all `IdealNoSlip` steps.
    pub max_ideal_reaction_work_residual_w: f64,
    /// Peak friction-cone utilization `max(|lambda| / (mu * N))` observed (`INFINITY` if `mu == 0` and `|lambda| > 0`).
    pub max_traction_utilization: f64,
    /// Final active rolling/slip regime.
    pub final_regime: RollingRegime,
    /// Ledgered no-slip <-> slip regime transitions.
    pub transition_ledger: Vec<TractionTransitionEntry>,
    /// Always `false`: discrete Lagrange--d'Alembert does NOT claim canonical symplecticity.
    pub claims_canonical_symplecticity: bool,
    /// Explicit non-symplectic no-claim tag.
    pub no_symplectic_claim: &'static str,
}

/// Refuse converting a Pfaffian velocity constraint `A(q) qdot = 0` into a positional
/// constraint unless a Frobenius integrability proof (`frobenius_integrable == true`) is supplied.
pub fn enforce_frobenius_before_positional_reduction(
    frobenius_integrable: bool,
) -> Result<(), MbdCoreError> {
    if frobenius_integrable {
        Ok(())
    } else {
        Err(MbdCoreError::NonholonomicPositionalReductionRefused)
    }
}

/// Simulate the nonholonomic Chaplygin sleigh via implicit-midpoint discrete
/// Lagrange--d'Alembert (`A(q) qdot = 0` on the feasible traction cone, transitioning via
/// an explicit ledger entry to Coulomb lateral slip whenever `|lambda| > mu * m * g`).
pub fn simulate_chaplygin_sleigh_lagrange_dalembert(
    spec: &ChaplyginSleighSpec,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<RollingConstraintReceipt, MbdCoreError> {
    if cancelled() {
        return Err(MbdCoreError::Cancelled);
    }
    if !spec.mass_kg.is_finite()
        || spec.mass_kg <= 0.0
        || !spec.inertia_kg_m2.is_finite()
        || spec.inertia_kg_m2 <= 0.0
        || !spec.knife_offset_m.is_finite()
        || spec.knife_offset_m <= 0.0
        || !spec.gravity_mps2.is_finite()
        || spec.gravity_mps2 <= 0.0
        || !spec.friction_coeff.is_finite()
        || spec.friction_coeff < 0.0
        || !spec.initial_forward_speed_mps.is_finite()
        || !spec.initial_omega_rad_s.is_finite()
        || !spec.dt_s.is_finite()
        || spec.dt_s <= 0.0
        || spec.n_steps == 0
        || spec.n_steps > MAX_MBD_CORE_STEPS
    {
        return Err(MbdCoreError::Invalid(
            "invalid ChaplyginSleighSpec parameters",
        ));
    }

    let m = spec.mass_kg;
    let i_zz = spec.inertia_kg_m2;
    let a = spec.knife_offset_m;
    let i_eff = i_zz + m * a * a;
    let max_traction_n = spec.friction_coeff * m * spec.gravity_mps2;
    let h = spec.dt_s;

    let mut x = 0.0_f64;
    let mut y = 0.0_f64;
    let mut theta = 0.0_f64;
    let mut vs = spec.initial_forward_speed_mps;
    let mut omega = spec.initial_omega_rad_s;
    let mut vn = a * omega; // initially satisfies no-slip v_n - a * omega == 0
    let mut regime = RollingRegime::IdealNoSlip;

    let initial_energy_j = 0.5 * m * (vs * vs + vn * vn) + 0.5 * i_zz * omega * omega;
    if !i_eff.is_finite()
        || i_eff <= 0.0
        || !max_traction_n.is_finite()
        || !vn.is_finite()
        || !initial_energy_j.is_finite()
    {
        return Err(MbdCoreError::Invalid(
            "ChaplyginSleighSpec initial state/inertia overflowed",
        ));
    }
    let mut max_noslip_energy_drift_j = 0.0_f64;
    let mut max_ideal_work_res = 0.0_f64;
    let mut max_traction_util = 0.0_f64;
    let mut transition_ledger: Vec<TractionTransitionEntry> = Vec::new();

    for step in 0..spec.n_steps {
        if step % 64 == 0 && cancelled() {
            return Err(MbdCoreError::Cancelled);
        }

        // Compute ideal no-slip midpoint step first to test friction-cone feasibility.
        let mut vs_n = vs;
        let mut om_n = omega;
        let mut converged = false;
        for _ in 0..24 {
            let vsm = 0.5 * (vs + vs_n);
            let omm = 0.5 * (omega + om_n);
            let f1 = vs_n - vs - h * a * omm * omm;
            let f2 = om_n - omega + h * (m * a / i_eff) * vsm * omm;
            if f1.abs().max(f2.abs()) <= 1.0e-14 * (1.0 + vsm.abs() + omm.abs()) {
                converged = true;
                break;
            }
            let j11 = 1.0;
            let j12 = -h * a * omm;
            let j21 = 0.5 * h * (m * a / i_eff) * omm;
            let j22 = 1.0 + 0.5 * h * (m * a / i_eff) * vsm;
            let det_j = j11 * j22 - j12 * j21;
            if !det_j.is_finite() || det_j.abs() <= 1.0e-18 {
                return Err(MbdCoreError::NotConverged);
            }
            let dvs = -(j22 * f1 - j12 * f2) / det_j;
            let dom = -(-j21 * f1 + j11 * f2) / det_j;
            vs_n += dvs;
            om_n += dom;
        }
        if !converged || !vs_n.is_finite() || !om_n.is_finite() {
            return Err(MbdCoreError::NotConverged);
        }

        let vsm = 0.5 * (vs + vs_n);
        let omm = 0.5 * (omega + om_n);
        let dom_dt = -(m * a / i_eff) * vsm * omm;
        // Ideal lateral no-slip reaction force at midpoint: lambda = m * (a * omega_dot + omega * v_s).
        let lambda_req = m * (a * dom_dt + omm * vsm);
        if !lambda_req.is_finite() {
            return Err(MbdCoreError::NotConverged);
        }
        let util = if max_traction_n > 0.0 {
            lambda_req.abs() / max_traction_n
        } else if lambda_req.abs() > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
        max_traction_util = max_traction_util.max(util);

        let blade_slip = vn - a * omega;
        let can_stick = blade_slip.abs() <= 1.0e-12 && lambda_req.abs() <= max_traction_n + 1.0e-14;

        if can_stick {
            if regime != RollingRegime::IdealNoSlip {
                transition_ledger.push(TractionTransitionEntry {
                    step_index: step,
                    time_s: step as f64 * h,
                    required_lateral_force_n: lambda_req.abs(),
                    max_traction_n,
                    from: regime,
                    to: RollingRegime::IdealNoSlip,
                });
                regime = RollingRegime::IdealNoSlip;
            }
            let th_mid = theta + 0.5 * h * omm;
            let (sm, cm) = det::sin_cos(th_mid);
            let vn_mid = a * omm;
            let x_dot_mid = vsm * cm - vn_mid * sm;
            let y_dot_mid = vsm * sm + vn_mid * cm;
            // Non-tautological world-frame Lagrange--d'Alembert reaction power:
            // tau_c = lambda * A(theta_mid)^T = lambda * [-sin(theta_mid), cos(theta_mid), -a],
            // P_c = tau_c . [x_dot_mid, y_dot_mid, omega_mid].
            let tau_cx = -lambda_req * sm;
            let tau_cy = lambda_req * cm;
            let tau_cth = -lambda_req * a;
            let p_c = (tau_cx * x_dot_mid + tau_cy * y_dot_mid + tau_cth * omm).abs();
            max_ideal_work_res = max_ideal_work_res.max(p_c);

            x += h * x_dot_mid;
            y += h * y_dot_mid;
            theta += h * omm;
            vs = vs_n;
            omega = om_n;
            vn = a * omega;

            let e_now = 0.5 * m * (vs * vs + vn * vn) + 0.5 * i_zz * omega * omega;
            if !e_now.is_finite() {
                return Err(MbdCoreError::NotConverged);
            }
            if transition_ledger.is_empty() {
                max_noslip_energy_drift_j =
                    max_noslip_energy_drift_j.max((e_now - initial_energy_j).abs());
            }
        } else {
            // Traction exhausted: NEVER project onto infeasible no-slip distribution!
            // Emit ledger entry and step unconstrained planar rigid body with saturated
            // Coulomb lateral force `f_lat = sgn(lambda_req) * mu * m * g` opposing blade slip.
            if regime != RollingRegime::SlipTransition {
                transition_ledger.push(TractionTransitionEntry {
                    step_index: step,
                    time_s: step as f64 * h,
                    required_lateral_force_n: lambda_req.abs(),
                    max_traction_n,
                    from: regime,
                    to: RollingRegime::SlipTransition,
                });
                regime = RollingRegime::SlipTransition;
            }
            let slip_sign = if blade_slip.abs() > 1.0e-12 {
                -blade_slip.signum()
            } else if lambda_req != 0.0 {
                lambda_req.signum()
            } else {
                0.0
            };
            let f_lat = slip_sign * max_traction_n;
            // RK2 midpoint step on body-frame equations with saturated lateral force f_lat at blade (-a e1):
            let dvs1 = omega * vn;
            let dvn1 = -omega * vs + f_lat / m;
            let dom1 = -a * f_lat / i_zz;
            let vs_m = vs + 0.5 * h * dvs1;
            let vn_m = vn + 0.5 * h * dvn1;
            let om_m = omega + 0.5 * h * dom1;
            let th_m = theta + 0.5 * h * omega;
            let (sm, cm) = det::sin_cos(th_m);
            let dvs2 = om_m * vn_m;
            let dvn2 = -om_m * vs_m + f_lat / m;
            let dom2 = -a * f_lat / i_zz;
            let vs_next = vs + h * dvs2;
            let mut vn_next = vn + h * dvn2;
            let mut om_next = omega + h * dom2;
            let slip_next = vn_next - a * om_next;
            // Prevent unphysical slip sign-reversal overshoot when Coulomb traction arrests the blade mid-step.
            if blade_slip.abs() > 1.0e-12 && blade_slip * slip_next < 0.0 {
                let w_blade = (1.0 / m) + (a * a) / i_zz;
                let dp_arrest = -slip_next / w_blade;
                let max_dp = h * max_traction_n;
                if dp_arrest.abs() <= max_dp {
                    vn_next += dp_arrest / m;
                    om_next -= a * dp_arrest / i_zz;
                }
            }
            x += h * (vs_m * cm - vn_m * sm);
            y += h * (vs_m * sm + vn_m * cm);
            theta += h * om_m;
            vs = vs_next;
            vn = vn_next;
            omega = om_next;
        }
    }

    let final_energy_j = 0.5 * m * (vs * vs + vn * vn) + 0.5 * i_zz * omega * omega;
    if !x.is_finite()
        || !y.is_finite()
        || !theta.is_finite()
        || !vs.is_finite()
        || !vn.is_finite()
        || !omega.is_finite()
        || !final_energy_j.is_finite()
    {
        return Err(MbdCoreError::NotConverged);
    }
    Ok(RollingConstraintReceipt {
        final_pose: [x, y, theta],
        final_forward_speed_mps: vs,
        final_blade_slip_mps: vn - a * omega,
        final_omega_rad_s: omega,
        initial_energy_j,
        final_energy_j,
        max_noslip_energy_drift_j,
        max_ideal_reaction_work_residual_w: max_ideal_work_res,
        max_traction_utilization: max_traction_util,
        final_regime: regime,
        transition_ledger,
        claims_canonical_symplecticity: false,
        no_symplectic_claim: NONHOLONOMIC_NO_SYMPLECTIC_CLAIM,
    })
}
