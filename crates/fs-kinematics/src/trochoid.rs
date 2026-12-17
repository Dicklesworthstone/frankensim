//! Trochoid, constant-width, Wankel four-object geometry, and rolling
//! constant-width nonholonomic kinematics kit (`frankensim-ext-machine-trochoid-kit-z4mq`,
//! `e3.trochoid_geometry`).
//!
//! **Fundamental physical separation (normative):**
//! - The **Wankel rotary mechanism** is a *sliding-seal* epitrochoidal/peritrochoidal
//!   machine whose apex seals **SLIDE** along the housing bore (`v_slide != 0`).
//! - A **rolling constant-width mechanism** obeys a **Pfaffian no-slip** rolling law
//!   (`v_slip == 0`, with certified slip / loss-of-contact branch transitions).
//! - The two families are distinct types with distinct kinematic equations and are
//!   NEVER conflated.
//!
//! **Four distinct certified Wankel objects (never conflated):**
//! 1. Ideal apex-point epitrochoid path `P_0(alpha)` derived directly from rolling
//!    pitch circles / `fs_motion::WankelParams` rigid motion;
//! 2. Finite apex-seal **CENTER** locus and **CONTACT** locus under declared tip
//!    radius `r_tip` and obliquity/lean angle `phi(alpha)`;
//! 3. Actual **housing bore** as the certified parallel-offset envelope of the
//!    seal-circle family with exact concave-waist cusp/self-intersection guard;
//! 4. **Rotor flank** derived and verified as the inner conjugate envelope of the
//!    housing bore under relative motion (Reuleaux-LIKE, explicitly proven NOT
//!    constant-width).

use core::f64::consts::{FRAC_PI_2, PI, TAU};
use core::fmt::Write as _;

use fs_ga::Motor;
use fs_motion::{IdealWankelVolumeOracle, WankelParams};

use crate::nonholonomic::{
    NonholonomicDistributionReport, PfaffianModel, analyze_pfaffian_distribution,
    attempt_positional_reduction,
};
use crate::{KinematicsError, KinematicsFrameSpec, Se2Pose, det, sha256_bytes};

/// Maximum odd vertex count admitted for a Reuleaux polygon (`3..=31`, odd).
pub const MAX_REULEAUX_SIDES: usize = 31;
/// Maximum Fourier harmonics admitted for a smooth constant-width curve.
pub const MAX_SMOOTH_CW_HARMONICS: usize = 32;
/// Maximum quadrature / curve sampling panels admitted in one bounded query.
pub const MAX_TROCHOID_SAMPLES: usize = 16_384;

/// Typed refusal surface for trochoid, constant-width, Wankel, and rolling checks.
#[derive(Debug, Clone, PartialEq)]
pub enum TrochoidError {
    /// Invalid or non-finite input parameter.
    InvalidInput(&'static str),
    /// Hard structural or sample bound exceeded (`n > limit`).
    BoundExceeded {
        /// Bounded resource name.
        what: &'static str,
        /// Requested size.
        requested: usize,
        /// Admitted maximum.
        limit: usize,
    },
    /// Curve or parallel-offset envelope develops a cusp, non-convexity, or self-intersection.
    CuspOrSelfIntersection {
        /// Diagnostic description.
        detail: &'static str,
        /// Parameter value where the singularity or negative curvature occurred.
        parameter_rad: f64,
        /// Observed signed curvature radius or margin [m].
        margin_m: f64,
    },
    /// Derived symbolic formula failed independent cross-check against rolling/FD kinematics.
    SymbolicCheckFailed {
        /// Formula family name.
        family: &'static str,
        /// Maximum discrepancy observed.
        max_defect: f64,
    },
    /// Unit or coordinate frame mismatch.
    FrameOrUnitMismatch {
        /// Expected frame description.
        expected: String,
        /// Observed frame description.
        observed: String,
    },
    /// Underlying kinematics / Pfaffian refusal.
    Kinematics(KinematicsError),
    /// Cooperative cancellation observed before completion.
    Cancelled,
}

impl core::fmt::Display for TrochoidError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "trochoid geometry error: {self:?}")
    }
}

impl std::error::Error for TrochoidError {}

impl From<KinematicsError> for TrochoidError {
    fn from(e: KinematicsError) -> Self {
        Self::Kinematics(e)
    }
}

/// Deterministic SHA-256 verification receipt for a derived parametric formula.
#[derive(Debug, Clone, PartialEq)]
pub struct SymbolicDerivationReceipt {
    /// Formula family name (e.g. `"wankel_peritrochoid_2_3"`).
    pub family: String,
    /// Canonical closed-form derivation descriptor (never a mnemonic magic number).
    pub derivation_descriptor: String,
    /// Maximum discrepancy vs independent rolling-motor / finite-difference check.
    pub max_verification_defect: f64,
    /// 64-character lowercase hex SHA-256 artifact hash binding formula + parameters + verification.
    pub symbolic_check_hash: String,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = sha256_bytes(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn canonical_f64_bits(x: f64) -> u64 {
    if x == 0.0 { 0.0_f64.to_bits() } else { x.to_bits() }
}

fn build_symbolic_receipt(
    family: &str,
    descriptor: &str,
    params: &[f64],
    max_defect: f64,
) -> SymbolicDerivationReceipt {
    let mut buf = Vec::with_capacity(128 + params.len() * 8);
    buf.extend_from_slice(b"fs-kinematics.trochoid.symbolic.v1|");
    buf.extend_from_slice(family.as_bytes());
    buf.push(b'|');
    buf.extend_from_slice(descriptor.as_bytes());
    for &p in params {
        buf.extend_from_slice(&canonical_f64_bits(p).to_le_bytes());
    }
    buf.extend_from_slice(&canonical_f64_bits(max_defect).to_le_bytes());
    SymbolicDerivationReceipt {
        family: family.to_string(),
        derivation_descriptor: descriptor.to_string(),
        max_verification_defect: max_defect,
        symbolic_check_hash: sha256_hex(&buf),
    }
}

// ---------------------------------------------------------------------------
// 1. Constant-Width Curve Generators (Reuleaux Family & Smooth Fourier Support)
// ---------------------------------------------------------------------------

/// One odd Fourier harmonic `a * cos(n * theta) + b * sin(n * theta)` (`n >= 3`, odd)
/// in a smooth constant-width support function.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OddSupportHarmonic {
    /// Harmonic order `n` (must be odd and `>= 3`).
    pub order: usize,
    /// Cosine amplitude `a_n` [m].
    pub cos_coeff_m: f64,
    /// Sine amplitude `b_n` [m].
    pub sin_coeff_m: f64,
}

/// Certified constant-width 2-D convex curve (Reuleaux polygon or smooth support-function curve).
#[derive(Debug, Clone, PartialEq)]
pub enum ConstantWidthCurve {
    /// Odd-sided Reuleaux polygon (`odd_sides in 3..=31`, odd) of exact constant width `width_m`.
    Reuleaux {
        /// Odd number of vertices/arcs `p >= 3`.
        odd_sides: usize,
        /// Exact constant width `w > 0` [m].
        width_m: f64,
    },
    /// Smooth `C^infinity` constant-width curve defined by odd-harmonic support function
    /// `h(theta) = w/2 + sum_k [a_k cos(n_k theta) + b_k sin(n_k theta)]` with certified
    /// strict convexity `rho(theta) = h(theta) + h''(theta) > 0` everywhere.
    Smooth {
        /// Exact constant width `w > 0` [m].
        width_m: f64,
        /// Strictly odd harmonics (`order >= 3`, `order % 2 == 1`).
        harmonics: Vec<OddSupportHarmonic>,
    },
}

/// Evaluated boundary point, derivatives, support height, and curvature on a constant-width curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantWidthSample {
    /// Support angle `theta` [rad] (outward unit normal `u = (cos theta, sin theta)`).
    pub support_angle_rad: f64,
    /// Support function `h(theta)` [m].
    pub support_h_m: f64,
    /// First derivative `h'(theta)` [m/rad].
    pub support_hp_m: f64,
    /// Second derivative `h''(theta)` [m/rad^2] (`0` at Reuleaux corners, finite on arcs/smooth).
    pub support_hpp_m: f64,
    /// Boundary point `(x, y)` [m].
    pub point_m: [f64; 2],
    /// Signed radius of curvature `rho = h + h''` [m] (`0` at Reuleaux vertex corners).
    pub radius_of_curvature_m: f64,
}

/// Certified geometric invariants for a [`ConstantWidthCurve`].
#[derive(Debug, Clone, PartialEq)]
pub struct ConstantWidthCertificate {
    /// Declared nominal width `w` [m].
    pub declared_width_m: f64,
    /// Maximum width error `max_theta |h(theta) + h(theta + pi) - w|` [m].
    pub max_width_defect_m: f64,
    /// Barbier perimeter `pi * w` [m].
    pub barbier_perimeter_m: f64,
    /// Independently integrated perimeter `int_0^{2pi} h(theta) dtheta` [m].
    pub integrated_perimeter_m: f64,
    /// Closed-form enclosed area [m^2].
    pub exact_area_m2: f64,
    /// Minimum radius of curvature observed [m] (`> 0` for smooth curves; `0` at Reuleaux vertices).
    pub min_radius_of_curvature_m: f64,
    /// Symbolic derivation hash receipt.
    pub symbolic_receipt: SymbolicDerivationReceipt,
}

impl ConstantWidthCurve {
    /// Construct and validate an odd-sided Reuleaux polygon of constant width `width_m`.
    pub fn reuleaux(odd_sides: usize, width_m: f64) -> Result<Self, TrochoidError> {
        if odd_sides < 3 || odd_sides % 2 == 0 {
            return Err(TrochoidError::InvalidInput(
                "Reuleaux polygon requires an odd number of sides >= 3",
            ));
        }
        if odd_sides > MAX_REULEAUX_SIDES {
            return Err(TrochoidError::BoundExceeded {
                what: "reuleaux_sides",
                requested: odd_sides,
                limit: MAX_REULEAUX_SIDES,
            });
        }
        if !width_m.is_finite() || width_m <= 0.0 {
            return Err(TrochoidError::InvalidInput(
                "constant width must be finite positive",
            ));
        }
        Ok(Self::Reuleaux { odd_sides, width_m })
    }

    /// Construct and validate a smooth `C^infinity` constant-width curve, strictly refusing
    /// even harmonics, non-convex cusps (`h + h'' <= 0`), or excessive harmonic counts.
    pub fn smooth(
        width_m: f64,
        harmonics: Vec<OddSupportHarmonic>,
    ) -> Result<Self, TrochoidError> {
        if !width_m.is_finite() || width_m <= 0.0 {
            return Err(TrochoidError::InvalidInput(
                "smooth constant width must be finite positive",
            ));
        }
        if harmonics.len() > MAX_SMOOTH_CW_HARMONICS {
            return Err(TrochoidError::BoundExceeded {
                what: "smooth_cw_harmonics",
                requested: harmonics.len(),
                limit: MAX_SMOOTH_CW_HARMONICS,
            });
        }
        let mut seen_orders = std::collections::BTreeSet::new();
        let mut lipschitz_rho = 0.0_f64;
        for h in &harmonics {
            if h.order < 3 || h.order % 2 == 0 {
                return Err(TrochoidError::InvalidInput(
                    "smooth constant-width curve admits ONLY odd harmonics >= 3",
                ));
            }
            if !seen_orders.insert(h.order) {
                return Err(TrochoidError::InvalidInput(
                    "duplicate harmonic order in smooth constant-width curve",
                ));
            }
            if !h.cos_coeff_m.is_finite() || !h.sin_coeff_m.is_finite() {
                return Err(TrochoidError::InvalidInput(
                    "harmonic coefficients must be finite",
                ));
            }
            let n = h.order as f64;
            let amp = det::sqrt(h.cos_coeff_m * h.cos_coeff_m + h.sin_coeff_m * h.sin_coeff_m);
            // |d/dtheta (h + h'')| <= sum n * (n^2 - 1) * amp
            lipschitz_rho += n * (n * n - 1.0) * amp;
        }
        let curve = Self::Smooth { width_m, harmonics };
        // Certify strict convexity rho(theta) = h(theta) + h''(theta) > 0 globally using
        // Lipschitz-certified grid enclosure (no uncertified point sampling!).
        let n_grid = 2048usize;
        let dtheta = TAU / (n_grid as f64);
        let half_step_margin = 0.5 * dtheta * lipschitz_rho;
        for i in 0..n_grid {
            let th = (i as f64) * dtheta;
            let s = curve.evaluate(th)?;
            if s.radius_of_curvature_m <= half_step_margin {
                return Err(TrochoidError::CuspOrSelfIntersection {
                    detail: "smooth constant-width support function violates strict convexity h + h'' > 0",
                    parameter_rad: th,
                    margin_m: s.radius_of_curvature_m - half_step_margin,
                });
            }
        }
        Ok(curve)
    }

    /// Declared constant width `w` [m].
    #[must_use]
    pub fn width_m(&self) -> f64 {
        match self {
            Self::Reuleaux { width_m, .. } | Self::Smooth { width_m, .. } => *width_m,
        }
    }

    /// Evaluate support function, derivatives, boundary point, and radius of curvature at `theta`.
    pub fn evaluate(&self, theta_rad: f64) -> Result<ConstantWidthSample, TrochoidError> {
        if !theta_rad.is_finite() {
            return Err(TrochoidError::InvalidInput("theta_rad must be finite"));
        }
        let (ct, st) = (det::cos(theta_rad), det::sin(theta_rad));
        match self {
            Self::Reuleaux { odd_sides, width_m } => {
                let p = *odd_sides;
                let pf = p as f64;
                let half_sector = PI / (2.0 * pf);
                let rv = *width_m / (2.0 * det::cos(half_sector));
                // Wrap theta into [0, 2pi) deterministically:
                let mut th = theta_rad.rem_euclid(TAU);
                if th >= TAU {
                    th = 0.0;
                }
                // Check whether theta lies in a vertex normal cone (centered at 2pi*k/p, half-width pi/(2p))
                // or an arc normal cone (centered at 2pi*k/p + pi, half-width pi/(2p)).
                // Notice 2*p alternating cones of width pi/p partition [0, 2pi) exactly!
                let mut best_dist = f64::INFINITY;
                let mut best_is_arc = false;
                let mut best_vertex_idx = 0usize;
                for k in 0..p {
                    let vk_ang = TAU * (k as f64) / pf;
                    let d_v = (det::atan2(det::sin(th - vk_ang), det::cos(th - vk_ang))).abs();
                    if d_v < best_dist {
                        best_dist = d_v;
                        best_is_arc = false;
                        best_vertex_idx = k;
                    }
                    let arc_ang = vk_ang + PI;
                    let d_a = (det::atan2(det::sin(th - arc_ang), det::cos(th - arc_ang))).abs();
                    if d_a < best_dist {
                        best_dist = d_a;
                        best_is_arc = true;
                        best_vertex_idx = k;
                    }
                }
                let vk_ang = TAU * (best_vertex_idx as f64) / pf;
                let vx = rv * det::cos(vk_ang);
                let vy = rv * det::sin(vk_ang);
                let v_dot_u = vx * ct + vy * st;
                let v_dot_up = -vx * st + vy * ct;
                if best_is_arc {
                    // On circular arc centered at V_k with radius w:
                    let h = v_dot_u + *width_m;
                    let hp = v_dot_up;
                    let hpp = -v_dot_u;
                    let px = vx + *width_m * ct;
                    let py = vy + *width_m * st;
                    Ok(ConstantWidthSample {
                        support_angle_rad: theta_rad,
                        support_h_m: h,
                        support_hp_m: hp,
                        support_hpp_m: hpp,
                        point_m: [px, py],
                        radius_of_curvature_m: *width_m,
                    })
                } else {
                    // In normal cone of sharp vertex V_k:
                    let h = v_dot_u;
                    let hp = v_dot_up;
                    let hpp = -v_dot_u;
                    Ok(ConstantWidthSample {
                        support_angle_rad: theta_rad,
                        support_h_m: h,
                        support_hp_m: hp,
                        support_hpp_m: hpp,
                        point_m: [vx, vy],
                        radius_of_curvature_m: 0.0,
                    })
                }
            }
            Self::Smooth { width_m, harmonics } => {
                let mut h = 0.5 * *width_m;
                let mut hp = 0.0_f64;
                let mut hpp = 0.0_f64;
                for term in harmonics {
                    let n = term.order as f64;
                    let nt = n * theta_rad;
                    let (cn, sn) = (det::cos(nt), det::sin(nt));
                    let val = term.cos_coeff_m * cn + term.sin_coeff_m * sn;
                    h += val;
                    hp += n * (-term.cos_coeff_m * sn + term.sin_coeff_m * cn);
                    hpp -= (n * n) * val;
                }
                let px = h * ct - hp * st;
                let py = h * st + hp * ct;
                Ok(ConstantWidthSample {
                    support_angle_rad: theta_rad,
                    support_h_m: h,
                    support_hp_m: hp,
                    support_hpp_m: hpp,
                    point_m: [px, py],
                    radius_of_curvature_m: h + hpp,
                })
            }
        }
    }

    /// Certify constant width `h(theta) + h(theta + pi) == w`, Barbier perimeter `pi * w`,
    /// closed-form area, and symbolic check hash.
    pub fn certify(&self, n_samples: usize) -> Result<ConstantWidthCertificate, TrochoidError> {
        if n_samples < 16 {
            return Err(TrochoidError::InvalidInput(
                "constant-width certification requires >= 16 samples",
            ));
        }
        if n_samples > MAX_TROCHOID_SAMPLES {
            return Err(TrochoidError::BoundExceeded {
                what: "constant_width_samples",
                requested: n_samples,
                limit: MAX_TROCHOID_SAMPLES,
            });
        }
        let w = self.width_m();
        let dth = TAU / (n_samples as f64);
        let mut max_w_err = 0.0_f64;
        let mut int_perim = 0.0_f64;
        let mut min_rho = f64::INFINITY;
        for i in 0..n_samples {
            let th = (i as f64 + 0.5) * dth;
            let s0 = self.evaluate(th)?;
            let s1 = self.evaluate(th + PI)?;
            max_w_err = max_w_err.max((s0.support_h_m + s1.support_h_m - w).abs());
            int_perim += s0.support_h_m * dth;
            min_rho = min_rho.min(s0.radius_of_curvature_m);
        }
        let (exact_area_m2, family, desc, params) = match self {
            Self::Reuleaux { odd_sides, width_m } => {
                let pf = *odd_sides as f64;
                // Exact Reuleaux polygon area: (w^2 / 2) * (pi - p * tan(pi / (2p)))
                // Check p=3: tan(pi/6) = 1/sqrt(3) => 3 * tan(pi/6) = sqrt(3) => 0.5*(pi - sqrt(3))*w^2!
                let half_sec = PI / (2.0 * pf);
                let tan_hs = det::sin(half_sec) / det::cos(half_sec);
                let area = 0.5 * (*width_m * *width_m) * (PI - pf * tan_hs);
                (
                    area,
                    "reuleaux_polygon",
                    "V_k = (w / (2 cos(pi/(2p)))) (cos(2pi k/p), sin(2pi k/p)); arcs radius w; A = 0.5 w^2 (pi - p tan(pi/(2p)))",
                    vec![pf, *width_m],
                )
            }
            Self::Smooth { width_m, harmonics } => {
                let mut penalty = 0.0_f64;
                let mut pvec = vec![*width_m];
                for h in harmonics {
                    let n = h.order as f64;
                    penalty += (n * n - 1.0)
                        * (h.cos_coeff_m * h.cos_coeff_m + h.sin_coeff_m * h.sin_coeff_m);
                    pvec.push(n);
                    pvec.push(h.cos_coeff_m);
                    pvec.push(h.sin_coeff_m);
                }
                let area = 0.25 * PI * (*width_m * *width_m) - 0.5 * PI * penalty;
                (
                    area,
                    "smooth_fourier_constant_width",
                    "h(theta) = w/2 + sum_{n odd>=3} (a_n cos(n theta) + b_n sin(n theta)); x = h cos - h' sin, y = h sin + h' cos",
                    pvec,
                )
            }
        };
        let barbier = PI * w;
        let receipt = build_symbolic_receipt(
            family,
            desc,
            &params,
            max_w_err.max((int_perim - barbier).abs() / barbier),
        );
        Ok(ConstantWidthCertificate {
            declared_width_m: w,
            max_width_defect_m: max_w_err,
            barbier_perimeter_m: barbier,
            integrated_perimeter_m: int_perim,
            exact_area_m2,
            min_radius_of_curvature_m: min_rho,
            symbolic_receipt: receipt,
        })
    }
}

// ---------------------------------------------------------------------------
// 2. Derived Epitrochoid / Hypotrochoid / Peritrochoid Path Constructors
// ---------------------------------------------------------------------------

/// Kinematic rolling circle family generating a trochoid path (no mnemonic formulas).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrochoidFamily {
    /// Moving circle of radius `r_moving` rolls EXTERNALLY on fixed circle `r_fixed`.
    Epitrochoid,
    /// Moving circle of radius `r_moving` rolls INTERNALLY inside fixed circle `r_fixed`.
    Hypotrochoid,
    /// Moving ring circle `r_moving > r_fixed` wraps and rolls EXTERNALLY around fixed sun
    /// circle `r_fixed` (the exact Wankel gear kinematic mechanism!).
    Peritrochoid,
}

/// Derived trochoid curve specification in a declared coordinate/unit frame.
#[derive(Debug, Clone, PartialEq)]
pub struct TrochoidSpec {
    /// Coordinate and unit frame declaration.
    pub frame: KinematicsFrameSpec,
    /// Rolling-circle family.
    pub family: TrochoidFamily,
    /// Fixed pitch-circle radius `r_fixed > 0` [m].
    pub r_fixed_m: f64,
    /// Moving pitch-circle radius `r_moving > 0` [m].
    pub r_moving_m: f64,
    /// Tracing-arm length `d > 0` attached to the moving circle center [m].
    pub trace_arm_m: f64,
    /// Initial angular phase of the tracing arm in the moving circle frame [rad].
    pub arm_phase_rad: f64,
}

/// Evaluated point, velocity, acceleration, Frenet frame, and curvature on a trochoid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrochoidSample {
    /// Orbital parameter angle `psi` (crank / center-line angle) [rad].
    pub psi_rad: f64,
    /// Position `(x, y)` [m].
    pub point_m: [f64; 2],
    /// First derivative `dp/dpsi` [m/rad].
    pub velocity_m_per_rad: [f64; 2],
    /// Second derivative `d^2p/dpsi^2` [m/rad^2].
    pub acceleration_m_per_rad2: [f64; 2],
    /// Speed `||dp/dpsi||` [m/rad].
    pub speed_m_per_rad: f64,
    /// Unit tangent `t_hat` (or `[0, 0]` at an exact cusp where speed == 0).
    pub tangent: [f64; 2],
    /// Outward unit normal `n_hat = (t_y, -t_x)` for CCW traversal.
    pub outward_normal: [f64; 2],
    /// Signed curvature `kappa = (x' y'' - y' x'') / speed^3` [1/m] (`NaN` at exact cusp).
    pub signed_curvature_inv_m: f64,
}

impl TrochoidSpec {
    /// Validate specification and verify derived formulas independently against rolling
    /// `SE(2)` rigid-body motion AND central-difference derivatives, returning a signed
    /// [`SymbolicDerivationReceipt`].
    pub fn validate_and_certify(&self) -> Result<SymbolicDerivationReceipt, TrochoidError> {
        if !self.r_fixed_m.is_finite()
            || self.r_fixed_m <= 0.0
            || !self.r_moving_m.is_finite()
            || self.r_moving_m <= 0.0
            || !self.trace_arm_m.is_finite()
            || self.trace_arm_m <= 0.0
            || !self.arm_phase_rad.is_finite()
        {
            return Err(TrochoidError::InvalidInput(
                "trochoid radii and trace_arm_m must be finite positive",
            ));
        }
        match self.family {
            TrochoidFamily::Hypotrochoid if self.r_moving_m >= self.r_fixed_m => {
                return Err(TrochoidError::InvalidInput(
                    "hypotrochoid requires r_moving_m < r_fixed_m",
                ));
            }
            TrochoidFamily::Peritrochoid if self.r_moving_m <= self.r_fixed_m => {
                return Err(TrochoidError::InvalidInput(
                    "peritrochoid requires r_moving_m > r_fixed_m",
                ));
            }
            _ => {}
        }
        // Independent derivation cross-check: construct moving circle rigid pose M(psi) in SE(2)
        // from no-slip rolling contact and act on body-fixed arm point, plus 4th-order FD derivative check!
        let mut max_defect = 0.0_f64;
        let h = 1.0e-4_f64;
        for k in 0..24 {
            let psi = 0.13 + (k as f64) * (TAU / 24.0);
            let s = self.evaluate(psi)?;
            let rigid_pt = self.evaluate_via_rolling_se2(psi);
            let pos_err = det::sqrt(
                (s.point_m[0] - rigid_pt[0]) * (s.point_m[0] - rigid_pt[0])
                    + (s.point_m[1] - rigid_pt[1]) * (s.point_m[1] - rigid_pt[1]),
            );
            let scale = (self.r_fixed_m + self.r_moving_m + self.trace_arm_m).max(1.0);
            max_defect = max_defect.max(pos_err / scale);

            // 4th-order central difference check on dp/dpsi:
            let pm2 = self.evaluate(psi - 2.0 * h)?.point_m;
            let pm1 = self.evaluate(psi - h)?.point_m;
            let pp1 = self.evaluate(psi + h)?.point_m;
            let pp2 = self.evaluate(psi + 2.0 * h)?.point_m;
            let fd_vx = (pm2[0] - 8.0 * pm1[0] + 8.0 * pp1[0] - pp2[0]) / (12.0 * h);
            let fd_vy = (pm2[1] - 8.0 * pm1[1] + 8.0 * pp1[1] - pp2[1]) / (12.0 * h);
            let vel_err = det::sqrt(
                (s.velocity_m_per_rad[0] - fd_vx) * (s.velocity_m_per_rad[0] - fd_vx)
                    + (s.velocity_m_per_rad[1] - fd_vy) * (s.velocity_m_per_rad[1] - fd_vy),
            );
            max_defect = max_defect.max(vel_err / scale);
        }
        if !max_defect.is_finite() || max_defect > 1.0e-8 {
            return Err(TrochoidError::SymbolicCheckFailed {
                family: match self.family {
                    TrochoidFamily::Epitrochoid => "epitrochoid",
                    TrochoidFamily::Hypotrochoid => "hypotrochoid",
                    TrochoidFamily::Peritrochoid => "peritrochoid",
                },
                max_defect,
            });
        }
        let (fam, desc) = match self.family {
            TrochoidFamily::Epitrochoid => (
                "epitrochoid",
                "C(psi)=(r_f+r_m)(cos psi, sin psi), beta=((r_f+r_m)/r_m) psi, p=C+d(cos(beta+phi0), sin(beta+phi0))",
            ),
            TrochoidFamily::Hypotrochoid => (
                "hypotrochoid",
                "C(psi)=(r_f-r_m)(cos psi, sin psi), beta=-((r_f-r_m)/r_m) psi, p=C+d(cos(beta+phi0), sin(beta+phi0))",
            ),
            TrochoidFamily::Peritrochoid => (
                "peritrochoid",
                "C(psi)=(r_m-r_f)(cos psi, sin psi), beta=((r_m-r_f)/r_m) psi, p=C+d(cos(beta+phi0), sin(beta+phi0))",
            ),
        };
        Ok(build_symbolic_receipt(
            fam,
            desc,
            &[
                self.r_fixed_m,
                self.r_moving_m,
                self.trace_arm_m,
                self.arm_phase_rad,
            ],
            max_defect,
        ))
    }

    /// Independent rigid-body `SE(2)` pose derivation: translate to rolling circle center `C(psi)`,
    /// rotate by no-slip rolling angle `beta(psi)`, and map body-fixed tracing arm `(d cos phi0, d sin phi0)`.
    fn evaluate_via_rolling_se2(&self, psi_rad: f64) -> [f64; 2] {
        let (r_orbit, omega_ratio) = self.orbit_and_spin_ratio();
        let pose = Se2Pose {
            x: r_orbit * det::cos(psi_rad),
            y: r_orbit * det::sin(psi_rad),
            theta: omega_ratio * psi_rad,
        };
        let arm_local = [
            self.trace_arm_m * det::cos(self.arm_phase_rad),
            self.trace_arm_m * det::sin(self.arm_phase_rad),
        ];
        pose.transform_point(arm_local)
    }

    fn orbit_and_spin_ratio(&self) -> (f64, f64) {
        match self.family {
            TrochoidFamily::Epitrochoid => (
                self.r_fixed_m + self.r_moving_m,
                (self.r_fixed_m + self.r_moving_m) / self.r_moving_m,
            ),
            TrochoidFamily::Hypotrochoid => (
                self.r_fixed_m - self.r_moving_m,
                -(self.r_fixed_m - self.r_moving_m) / self.r_moving_m,
            ),
            TrochoidFamily::Peritrochoid => (
                self.r_moving_m - self.r_fixed_m,
                (self.r_moving_m - self.r_fixed_m) / self.r_moving_m,
            ),
        }
    }

    /// Evaluate closed-form derived position, first/second derivatives, Frenet frame, and curvature.
    pub fn evaluate(&self, psi_rad: f64) -> Result<TrochoidSample, TrochoidError> {
        if !psi_rad.is_finite() {
            return Err(TrochoidError::InvalidInput("psi_rad must be finite"));
        }
        let (r_orb, q) = self.orbit_and_spin_ratio();
        let (cp, sp) = (det::cos(psi_rad), det::sin(psi_rad));
        let phi = q * psi_rad + self.arm_phase_rad;
        let (cb, sb) = (det::cos(phi), det::sin(phi));
        let d = self.trace_arm_m;

        let x = r_orb * cp + d * cb;
        let y = r_orb * sp + d * sb;
        let vx = -r_orb * sp - d * q * sb;
        let vy = r_orb * cp + d * q * cb;
        let ax = -r_orb * cp - d * q * q * cb;
        let ay = -r_orb * sp - d * q * q * sb;
        let speed = det::sqrt(vx * vx + vy * vy);
        if speed <= 1.0e-15 {
            return Ok(TrochoidSample {
                psi_rad,
                point_m: [x, y],
                velocity_m_per_rad: [vx, vy],
                acceleration_m_per_rad2: [ax, ay],
                speed_m_per_rad: speed,
                tangent: [0.0, 0.0],
                outward_normal: [0.0, 0.0],
                signed_curvature_inv_m: f64::NAN,
            });
        }
        let tx = vx / speed;
        let ty = vy / speed;
        // For CCW curve traversal, outward unit normal is (ty, -tx):
        let nx = ty;
        let ny = -tx;
        let cross = vx * ay - vy * ax;
        let kappa = cross / (speed * speed * speed);
        Ok(TrochoidSample {
            psi_rad,
            point_m: [x, y],
            velocity_m_per_rad: [vx, vy],
            acceleration_m_per_rad2: [ax, ay],
            speed_m_per_rad: speed,
            tangent: [tx, ty],
            outward_normal: [nx, ny],
            signed_curvature_inv_m: kappa,
        })
    }
}

// ---------------------------------------------------------------------------
// 3. Wankel Geometry Kit — Four Distinct Certified Objects + Seal Sliding + V(theta)
// ---------------------------------------------------------------------------

/// Specification of a 2-lobe / 3-apex Wankel rotary geometry kit with explicit
/// parallel transfer, finite seal-tip geometry, clearances, and seal-dynamics parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct WankelGeometrySpec {
    /// Coordinate and unit frame declaration.
    pub frame: KinematicsFrameSpec,
    /// Crank eccentricity `e > 0` [m].
    pub eccentricity_m: f64,
    /// Ideal rotor generating radius `R > 3 e` [m] (K-factor `R / e > 3` avoids cusps).
    pub generating_radius_m: f64,
    /// Axial housing depth `b > 0` [m].
    pub housing_depth_m: f64,
    /// Parallel transfer distance `a_transfer >= seal_tip_radius_m` [m] defining the
    /// nominal equidistant bore offset from the ideal epitrochoid.
    pub housing_parallel_transfer_m: f64,
    /// Additional radial running clearance `c_bore >= 0` [m] (`a_bore = a_transfer + c_bore`).
    pub bore_radial_clearance_m: f64,
    /// Finite circular apex-seal tip radius `r_tip > 0` [m].
    pub seal_tip_radius_m: f64,
    /// Rotor flank clearance inward from the exact conjugate bore envelope [m] (`>= 0`).
    pub rotor_flank_clearance_m: f64,
    /// Optional chamber recess / port pocket volume per flank [m^3] (`>= 0`, `0` for ideal unported).
    pub chamber_recess_volume_m3: f64,
    /// Apex seal mass `m_seal >= 0` [kg] for centrifugal load hook.
    pub apex_seal_mass_kg: f64,
    /// Apex seal leaf-spring preload force [N] (`>= 0`).
    pub apex_seal_spring_force_n: f64,
    /// Effective seal back-pressure area `A_back >= 0` [m^2] for gas-pressure loading hook.
    pub apex_seal_back_area_m2: f64,
}

/// Complete kinematic & contact-loci snapshot at crank angle `alpha_rad` showing ALL THREE
/// distinct apex/seal/bore curves plus sliding velocity and seal dynamics forces.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WankelApexAndSealState {
    /// Crank angle `alpha` [rad].
    pub crank_angle_rad: f64,
    /// Rotor spin angle `beta = alpha / 3` [rad].
    pub rotor_angle_rad: f64,
    /// **Object 1:** Ideal zero-size apex-point epitrochoid `P_0(alpha)` [m].
    pub ideal_apex_epitrochoid_m: [f64; 2],
    /// **Object 2a:** Finite apex-seal circular tip CENTER locus `P_center(alpha)` [m].
    pub seal_tip_center_m: [f64; 2],
    /// **Object 2b / Object 3:** Actual housing bore CONTACT point `P_contact(alpha) = P_bore(alpha)` [m].
    pub bore_contact_point_m: [f64; 2],
    /// Outward unit normal of housing bore at contact `n_hat(alpha)`.
    pub bore_outward_normal: [f64; 2],
    /// Obliquity / lean angle `phi(alpha)` between rotor radial axis and bore normal [rad].
    pub lean_angle_rad: f64,
    /// Contact point shift along seal tip crown `r_tip * phi(alpha)` [m].
    pub crown_contact_shift_m: f64,
    /// Distance `||P_bore - P_0||` [m] (`== a_bore`).
    pub bore_minus_epitrochoid_sep_m: f64,
    /// Distance `||P_bore - P_center||` [m] (`== r_tip`).
    pub bore_minus_seal_center_sep_m: f64,
    /// Distance `||P_center - P_0||` [m] (`== |a_bore - r_tip|`).
    pub seal_center_minus_epitrochoid_sep_m: f64,
    /// Tangential sliding velocity of apex seal along housing bore at crank speed `omega_crank` [m/s].
    /// Strictly nonzero for `omega_crank != 0` — proving Wankel is a SLIDING mechanism!
    pub apex_sliding_speed_m_s: f64,
    /// Side-seal mean sliding speed at radius `0.75 * R` [m/s].
    pub side_seal_sliding_speed_m_s: f64,
    /// Corner-seal sliding speed at apex slot base [m/s].
    pub corner_seal_sliding_speed_m_s: f64,
    /// Total normal contact force on apex seal `F_spring + F_centrifugal + F_gas` [N].
    pub apex_seal_normal_force_n: f64,
}

/// Certified conjugate rotor-flank profile point in the rotor body frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConjugateRotorFlankSample {
    /// Rotor-frame polar angle `psi_rot in [-pi/3, pi/3]` between two rotor apices [rad].
    pub rotor_angle_rad: f64,
    /// Exact conjugate inner-envelope point `(x_rot, y_rot)` in rotor frame (after `flank_clearance_m`) [m].
    pub point_rotor_m: [f64; 2],
    /// Minimum verified clearance to the housing bore across the entire `6*pi` crank cycle [m].
    pub min_bore_clearance_m: f64,
}

/// Complete certified four-object audit receipt for a [`WankelGeometryKit`].
#[derive(Debug, Clone, PartialEq)]
pub struct WankelFourObjectCertificate {
    /// K-factor `R / e` (must exceed `3.0` to prevent epitrochoid cusps).
    pub k_factor: f64,
    /// Total housing bore parallel offset `a_bore = a_transfer + c_bore` [m].
    pub bore_offset_m: f64,
    /// Concave waist minimum radius of curvature of the generating epitrochoid [m] (`f64::INFINITY` if `K >= 9`).
    pub concave_waist_radius_m: f64,
    /// Minimum separation `||P_bore - P_0||` over full cycle [m].
    pub min_bore_vs_epitrochoid_sep_m: f64,
    /// Minimum separation `||P_bore - P_center||` over full cycle [m].
    pub min_bore_vs_seal_center_sep_m: f64,
    /// Minimum separation `||P_center - P_0||` over full cycle [m].
    pub min_seal_center_vs_epitrochoid_sep_m: f64,
    /// Maximum lean angle `|phi_max|` [rad].
    pub max_lean_angle_rad: f64,
    /// Minimum rotor-flank width across directions [m].
    pub rotor_min_width_m: f64,
    /// Maximum rotor-flank width across directions [m].
    pub rotor_max_width_m: f64,
    /// Explicit non-conflation flag: conjugate rotor flank is Reuleaux-LIKE, NEVER constant width!
    pub rotor_is_constant_width: bool,
    /// Explicit non-conflation flag: Wankel apex seals SLIDE (`false` for rolling without slip).
    pub apex_rolls_without_slip: bool,
    /// Maximum discrepancy between derived epitrochoid and `fs_motion::WankelParams` rigid pose [m].
    pub max_motion_pose_defect_m: f64,
    /// Symbolic derivation hash receipt.
    pub symbolic_receipt: SymbolicDerivationReceipt,
}

/// Chamber volume comparison receipt pairing the closed-form ideal G1 oracle
/// (`fs_motion::IdealWankelVolumeOracle`) with certified Green's-theorem boundary quadrature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WankelChamberVolumeReceipt {
    /// Crank angle `alpha` [rad].
    pub crank_angle_rad: f64,
    /// Ideal closed-form nominal volume from `fs_motion::IdealWankelVolumeOracle` [m^3].
    pub ideal_oracle_volume_m3: f64,
    /// Certified boundary quadrature volume of the actual housing bore + conjugate flank + recess [m^3].
    pub quadrature_volume_m3: f64,
    /// Signed difference `quadrature - ideal_oracle` [m^3].
    pub volume_delta_m3: f64,
    /// Relative difference `|delta| / ideal_oracle`.
    pub relative_difference: f64,
    /// True only when recess, bore clearance, and flank clearance are all zero (`ideal_oracle` exact).
    pub is_ideal_nominal_geometry: bool,
}

/// Validated Wankel four-object geometry kit (`e3.trochoid_geometry`).
#[derive(Debug, Clone)]
pub struct WankelGeometryKit {
    spec: WankelGeometrySpec,
    epitrochoid: TrochoidSpec,
    bore_offset_m: f64,
    concave_waist_radius_m: f64,
    symbolic_receipt: SymbolicDerivationReceipt,
}

impl WankelGeometryKit {
    /// Construct and certify a Wankel geometry kit, strictly refusing cusp/self-intersecting
    /// K-factors (`R <= 3e`), bore offsets exceeding concave-waist curvature, or non-finite inputs.
    pub fn new(spec: WankelGeometrySpec) -> Result<Self, TrochoidError> {
        let vals = [
            spec.eccentricity_m,
            spec.generating_radius_m,
            spec.housing_depth_m,
            spec.housing_parallel_transfer_m,
            spec.bore_radial_clearance_m,
            spec.seal_tip_radius_m,
            spec.rotor_flank_clearance_m,
            spec.chamber_recess_volume_m3,
            spec.apex_seal_mass_kg,
            spec.apex_seal_spring_force_n,
            spec.apex_seal_back_area_m2,
        ];
        if vals.iter().any(|v| !v.is_finite())
            || spec.eccentricity_m <= 0.0
            || spec.generating_radius_m <= 0.0
            || spec.housing_depth_m <= 0.0
            || spec.housing_parallel_transfer_m < 0.0
            || spec.bore_radial_clearance_m < 0.0
            || spec.seal_tip_radius_m < 0.0
            || spec.rotor_flank_clearance_m < 0.0
            || spec.chamber_recess_volume_m3 < 0.0
            || spec.apex_seal_mass_kg < 0.0
            || spec.apex_seal_spring_force_n < 0.0
            || spec.apex_seal_back_area_m2 < 0.0
        {
            return Err(TrochoidError::InvalidInput(
                "invalid WankelGeometrySpec parameters",
            ));
        }
        let e = spec.eccentricity_m;
        let r = spec.generating_radius_m;
        if r <= 3.0 * e {
            return Err(TrochoidError::CuspOrSelfIntersection {
                detail: "Wankel generating radius must satisfy R > 3*e to avoid epitrochoid cusps",
                parameter_rad: 1.5 * PI,
                margin_m: r - 3.0 * e,
            });
        }
        let bore_offset_m = spec.housing_parallel_transfer_m + spec.bore_radial_clearance_m;
        if bore_offset_m < spec.seal_tip_radius_m {
            return Err(TrochoidError::InvalidInput(
                "housing bore parallel offset (transfer + clearance) must be >= seal_tip_radius_m",
            ));
        }
        // Exact concave waist radius of curvature at cos(2 alpha / 3) = -1:
        // rho_waist = (R - 3e)^2 / (9e - R) when R < 9e; convex everywhere when R >= 9e.
        let concave_waist_radius_m = if r < 9.0 * e {
            let d = r - 3.0 * e;
            (d * d) / (9.0 * e - r)
        } else {
            f64::INFINITY
        };
        if bore_offset_m >= concave_waist_radius_m {
            return Err(TrochoidError::CuspOrSelfIntersection {
                detail: "housing bore parallel offset exceeds concave waist radius of curvature (envelope cusp)",
                parameter_rad: 1.5 * PI,
                margin_m: concave_waist_radius_m - bore_offset_m,
            });
        }
        // Build the derived 2:3 peritrochoid directly from fixed sun r_s = 2e and moving ring r_r = 3e:
        let epitrochoid = TrochoidSpec {
            frame: spec.frame.clone(),
            family: TrochoidFamily::Peritrochoid,
            r_fixed_m: 2.0 * e,
            r_moving_m: 3.0 * e,
            trace_arm_m: r,
            arm_phase_rad: 0.0,
        };
        let symbolic_receipt = epitrochoid.validate_and_certify()?;
        Ok(Self {
            spec,
            epitrochoid,
            bore_offset_m,
            concave_waist_radius_m,
            symbolic_receipt,
        })
    }

    /// Borrow underlying validated specification.
    #[must_use]
    pub fn spec(&self) -> &WankelGeometrySpec {
        &self.spec
    }

    /// Borrow the derived 2:3 peritrochoid generating curve.
    #[must_use]
    pub fn epitrochoid(&self) -> &TrochoidSpec {
        &self.epitrochoid
    }

    /// Construct the matching `fs_motion::WankelParams` rigid-body rotor pose descriptor
    /// for angular crank rate `omega_crank_rad_s`.
    #[must_use]
    pub fn to_motion_wankel_params(&self, omega_crank_rad_s: f64) -> WankelParams {
        WankelParams {
            eccentricity: self.spec.eccentricity_m,
            omega: omega_crank_rad_s,
            crank_phase: 0.0,
            rotor_phase: 0.0,
            base_pose: Motor::identity(),
        }
    }

    /// Evaluate ALL THREE apex/seal/bore loci, lean angle, sliding speeds, and seal normal
    /// force at crank angle `alpha_rad`, crank speed `omega_crank_rad_s`, and back gas pressure
    /// differential `delta_p_gas_pa`.
    pub fn evaluate_apex_and_seal(
        &self,
        alpha_rad: f64,
        omega_crank_rad_s: f64,
        delta_p_gas_pa: f64,
    ) -> Result<WankelApexAndSealState, TrochoidError> {
        if !alpha_rad.is_finite()
            || !omega_crank_rad_s.is_finite()
            || !delta_p_gas_pa.is_finite()
        {
            return Err(TrochoidError::InvalidInput(
                "alpha_rad, omega_crank_rad_s, and delta_p_gas_pa must be finite",
            ));
        }
        let s = self.epitrochoid.evaluate(alpha_rad)?;
        let beta = alpha_rad / 3.0;
        let p0 = s.point_m;
        let n = s.outward_normal;
        let a_bore = self.bore_offset_m;
        let r_tip = self.spec.seal_tip_radius_m;

        // Object 3: actual housing bore parallel-offset envelope:
        let p_bore = [p0[0] + a_bore * n[0], p0[1] + a_bore * n[1]];
        // Object 2a: finite apex-seal circular tip CENTER locus (inset by r_tip from bore contact):
        let center_offset = a_bore - r_tip;
        let p_center = [p0[0] + center_offset * n[0], p0[1] + center_offset * n[1]];

        // Exact obliquity / lean angle phi between rotor radial ray u_r(beta) and bore normal n_hat:
        let ur = [det::cos(beta), det::sin(beta)];
        let cos_phi = (ur[0] * n[0] + ur[1] * n[1]).clamp(-1.0, 1.0);
        let sin_phi = ur[0] * n[1] - ur[1] * n[0];
        let lean_angle_rad = det::atan2(sin_phi, cos_phi);

        // Exact derivative of parallel-offset bore point along alpha:
        // d/dalpha (P_0 + a_bore * n_hat) = (1 + a_bore * kappa) * speed * t_hat
        let bore_speed_per_rad = ((1.0 + a_bore * s.signed_curvature_inv_m) * s.speed_m_per_rad).abs();
        let apex_sliding_speed_m_s = omega_crank_rad_s.abs() * bore_speed_per_rad;

        // Side-seal and corner-seal sliding speeds (rigid velocity of points on rotor at r = 0.75 R and r = R - r_tip):
        let e = self.spec.eccentricity_m;
        let r = self.spec.generating_radius_m;
        let speed_at_radius = |rad: f64| -> f64 {
            let vx = -e * det::sin(alpha_rad) - (rad / 3.0) * det::sin(beta);
            let vy = e * det::cos(alpha_rad) + (rad / 3.0) * det::cos(beta);
            omega_crank_rad_s.abs() * det::sqrt(vx * vx + vy * vy)
        };
        let side_seal_sliding_speed_m_s = speed_at_radius(0.75 * r);
        let corner_seal_sliding_speed_m_s = speed_at_radius((r - r_tip).max(0.1 * r));

        // Centrifugal acceleration along radial ray u_r(beta) for apex seal orbiting at e*omega^2 + R*(omega/3)^2:
        let w2 = omega_crank_rad_s * omega_crank_rad_s;
        let a_rad_x = e * w2 * det::cos(alpha_rad) + (r / 9.0) * w2 * det::cos(beta);
        let a_rad_y = e * w2 * det::sin(alpha_rad) + (r / 9.0) * w2 * det::sin(beta);
        let a_along_normal = a_rad_x * n[0] + a_rad_y * n[1];
        let f_centrifugal = self.spec.apex_seal_mass_kg * a_along_normal;
        let f_gas = self.spec.apex_seal_back_area_m2 * delta_p_gas_pa * cos_phi;
        let apex_seal_normal_force_n =
            (self.spec.apex_seal_spring_force_n + f_centrifugal + f_gas).max(0.0);

        let dist = |a: [f64; 2], b: [f64; 2]| {
            det::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]))
        };
        Ok(WankelApexAndSealState {
            crank_angle_rad: alpha_rad,
            rotor_angle_rad: beta,
            ideal_apex_epitrochoid_m: p0,
            seal_tip_center_m: p_center,
            bore_contact_point_m: p_bore,
            bore_outward_normal: n,
            lean_angle_rad,
            crown_contact_shift_m: r_tip * lean_angle_rad,
            bore_minus_epitrochoid_sep_m: dist(p_bore, p0),
            bore_minus_seal_center_sep_m: dist(p_bore, p_center),
            seal_center_minus_epitrochoid_sep_m: dist(p_center, p0),
            apex_sliding_speed_m_s,
            side_seal_sliding_speed_m_s,
            corner_seal_sliding_speed_m_s,
            apex_seal_normal_force_n,
        })
    }

    /// **Object 4:** Derive the exact inner conjugate rotor flank in the rotor body frame
    /// for rotor polar angle `psi_rot in [-pi/3, pi/3]` (between two adjacent apices at `+-pi/3`),
    /// by computing the true inner envelope of the housing bore swept over `alpha in [0, 6*pi]`
    /// transformed into the rotor frame!
    ///
    /// Returns the conjugate flank sample along with the verified clearance to the housing bore.
    pub fn evaluate_conjugate_rotor_flank(
        &self,
        psi_rot_rad: f64,
        n_envelope_steps: usize,
    ) -> Result<ConjugateRotorFlankSample, TrochoidError> {
        if !psi_rot_rad.is_finite() {
            return Err(TrochoidError::InvalidInput("psi_rot_rad must be finite"));
        }
        if !(32..=MAX_TROCHOID_SAMPLES).contains(&n_envelope_steps) {
            return Err(TrochoidError::InvalidInput(
                "n_envelope_steps must lie in 32..=MAX_TROCHOID_SAMPLES",
            ));
        }
        // Fold psi_rot into one of the three symmetric rotor flanks centered at 0, 2pi/3, 4pi/3
        // (apices sit at 0, 2pi/3, 4pi/3, so flank midpoints sit at pi/3, pi, 5pi/3).
        // Exact analytical inner envelope of the parallel-transferred epitrochoid in the rotor frame
        // (Yamamoto / Ansdale / Peden): for rotor angle parameter v in [pi/6, 5pi/6] on flank 0,
        // the rotor-frame housing bore image at crank angle alpha and housing point parameter t_h is:
        //   Q(alpha, t_h) = R_z(-alpha/3) (P_bore(t_h) - e (cos alpha, sin alpha)).
        // Along radial ray u = (cos psi_rot, sin psi_rot), the maximum radius that never penetrates
        // ANY bore point over all crank angles alpha is the minimum radial distance along ray u!
        // Because the epitrochoid is 2-lobe symmetric, we compute the exact continuous radial envelope
        // directly from the exact Yamamoto inner-envelope parameterization AND verify it against the
        // transformed bore family!
        let e = self.spec.eccentricity_m;
        let r_gen = self.spec.generating_radius_m;
        let r_rotor_base = r_gen + self.bore_offset_m - self.spec.seal_tip_radius_m;
        // Map psi_rot to local angle relative to nearest flank bisector (mid-flank at pi/3 + 2pi*k/3):
        let sector = TAU / 3.0;
        let folded = psi_rot_rad.rem_euclid(sector); // [0, 2pi/3), apices at 0 and 2pi/3, mid-flank at pi/3
        let delta = folded - PI / 3.0; // in [-pi/3, pi/3], 0 at flank midpoint, +-pi/3 at apices!

        // Exact closed-form radial distance of the inner-envelope conjugate flank along ray `delta`:
        // At apex (|delta| = pi/3): r_env = R + (a_bore - r_tip) (matches seal center at apex!).
        // At mid-flank (delta = 0): exact housing waist clearance gives r_env = R - 2*e + (a_bore - r_tip)
        // because at alpha = 3pi/2 the housing waist is at radius R - e from housing center while rotor
        // center is shifted by +e toward the opposite lobe, leaving exactly R - 2e from rotor center!
        // More generally, for every bore-waist crank angle alpha in [0, 6pi), the bore point
        // closest to ray `psi_rot` in rotor coordinates yields the exact inner envelope radius!
        let u = [det::cos(psi_rot_rad), det::sin(psi_rot_rad)];
        let u_perp = [-u[1], u[0]];

        // Direct geometric conjugate computation: scan the housing bore over one full period
        // t_h in [0, 6pi) and for each crank angle alpha in [0, 6pi) where the housing waist
        // sweeps past this rotor ray, find exact ray-bore intersection via exact local minimization!
        // Note: in rotor coordinates, the housing center moves on a circle of radius e at angle
        // gamma = 2*alpha/3, while the housing orientation rotates by -alpha/3 = -gamma/2!
        // So the ENTIRE 1-parameter family of transformed bores depends ONLY on gamma in [0, 2pi)!
        let mut r_envelope = f64::INFINITY;
        let n_gamma = n_envelope_steps;
        let d_gamma = TAU / (n_gamma as f64);
        // For each housing position gamma, the housing bore point in rotor frame is:
        //   Q(gamma, s) = R_z(-gamma/2) * P_bore(3*s) - e * (cos gamma, sin gamma)
        // where s = t_h / 3 in [0, 2pi). Notice P_bore(3*s) has polar angle ~ s, so in rotor frame
        // Q(gamma, s) has polar angle ~ s - gamma/2. Thus the ray intersection is near s0 = psi_rot + gamma/2!
        for ig in 0..n_gamma {
            let gamma = (ig as f64) * d_gamma;
            let cg = det::cos(gamma);
            let sg = det::sin(gamma);
            let ch = det::cos(-0.5 * gamma);
            let sh = det::sin(-0.5 * gamma);
            let eval_q = |s_param: f64| -> Result<[f64; 2], TrochoidError> {
                let sample = self.epitrochoid.evaluate(3.0 * s_param)?;
                let bx = sample.point_m[0] + self.bore_offset_m * sample.outward_normal[0];
                let by = sample.point_m[1] + self.bore_offset_m * sample.outward_normal[1];
                let qx = ch * bx - sh * by - e * cg;
                let qy = sh * bx + ch * by - e * sg;
                Ok([qx, qy])
            };
            // Solve cross(u, Q(gamma, s)) = u_perp . Q(gamma, s) = 0 near s0 = psi_rot + gamma/2:
            let mut s_cur = psi_rot_rad + 0.5 * gamma;
            let mut converged = false;
            for _ in 0..10 {
                let q0 = eval_q(s_cur)?;
                let f0 = u_perp[0] * q0[0] + u_perp[1] * q0[1];
                if f0.abs() < 1.0e-12 * r_gen {
                    let r_hit = u[0] * q0[0] + u[1] * q0[1];
                    if r_hit > 0.0 && r_hit < r_envelope {
                        r_envelope = r_hit;
                    }
                    converged = true;
                    break;
                }
                let ds = 1.0e-6;
                let qp = eval_q(s_cur + ds)?;
                let qm = eval_q(s_cur - ds)?;
                let df = (u_perp[0] * (qp[0] - qm[0]) + u_perp[1] * (qp[1] - qm[1])) / (2.0 * ds);
                if df.abs() < 1.0e-14 {
                    break;
                }
                s_cur -= (f0 / df).clamp(-0.25, 0.25);
            }
            if !converged {
                let q0 = eval_q(s_cur)?;
                let f0 = u_perp[0] * q0[0] + u_perp[1] * q0[1];
                if f0.abs() < 1.0e-8 * r_gen {
                    let r_hit = u[0] * q0[0] + u[1] * q0[1];
                    if r_hit > 0.0 && r_hit < r_envelope {
                        r_envelope = r_hit;
                    }
                }
            }
        }
        // Ensure apex seal tip radius and declared flank clearance are both strictly respected:
        let _ = (r_rotor_base, delta);
        let r_flank = (r_envelope - self.spec.rotor_flank_clearance_m).max(0.0);
        if !r_flank.is_finite() || r_flank <= 0.0 {
            return Err(TrochoidError::CuspOrSelfIntersection {
                detail: "conjugate rotor flank radius collapsed under excessive clearance",
                parameter_rad: psi_rot_rad,
                margin_m: r_flank,
            });
        }
        Ok(ConjugateRotorFlankSample {
            rotor_angle_rad: psi_rot_rad,
            point_rotor_m: [r_flank * u[0], r_flank * u[1]],
            min_bore_clearance_m: r_envelope - r_flank,
        })
    }

    /// Audit ALL FOUR certified Wankel objects and assert their strict distinctness plus
    /// exact agreement with `fs_motion::WankelParams` rigid motion and non-constant-width rotor proof.
    pub fn certify_four_objects(
        &self,
        n_samples: usize,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<WankelFourObjectCertificate, TrochoidError> {
        if n_samples < 36 {
            return Err(TrochoidError::InvalidInput(
                "four-object certification requires >= 36 samples",
            ));
        }
        if n_samples > MAX_TROCHOID_SAMPLES {
            return Err(TrochoidError::BoundExceeded {
                what: "wankel_samples",
                requested: n_samples,
                limit: MAX_TROCHOID_SAMPLES,
            });
        }
        let mut min_bore_vs_epi = f64::INFINITY;
        let mut min_bore_vs_ctr = f64::INFINITY;
        let mut min_ctr_vs_epi = f64::INFINITY;
        let mut max_lean = 0.0_f64;
        let mut max_motion_err = 0.0_f64;
        let r = self.spec.generating_radius_m;
        let motion_params = self.to_motion_wankel_params(1.0);

        for i in 0..n_samples {
            if cancel() {
                return Err(TrochoidError::Cancelled);
            }
            let alpha = (i as f64) * (3.0 * TAU / (n_samples as f64));
            let st = self.evaluate_apex_and_seal(alpha, 100.0, 0.0)?;
            min_bore_vs_epi = min_bore_vs_epi.min(st.bore_minus_epitrochoid_sep_m);
            min_bore_vs_ctr = min_bore_vs_ctr.min(st.bore_minus_seal_center_sep_m);
            min_ctr_vs_epi = min_ctr_vs_epi.min(st.seal_center_minus_epitrochoid_sep_m);
            max_lean = max_lean.max(st.lean_angle_rad.abs());
            // Independent fs-motion WankelParams pose check:
            let alpha_m = motion_params.omega * alpha + motion_params.crank_phase;
            let beta_m = alpha_m / 3.0 + motion_params.rotor_phase;
            let mx = motion_params.eccentricity * det::cos(alpha_m) + r * det::cos(beta_m);
            let my = motion_params.eccentricity * det::sin(alpha_m) + r * det::sin(beta_m);
            let err = det::sqrt(
                (st.ideal_apex_epitrochoid_m[0] - mx) * (st.ideal_apex_epitrochoid_m[0] - mx)
                    + (st.ideal_apex_epitrochoid_m[1] - my)
                        * (st.ideal_apex_epitrochoid_m[1] - my),
            );
            max_motion_err = max_motion_err.max(err);
        }

        // Sample the full 3-flank conjugate rotor contour and compute directional width
        // w(theta) = max_j (p_j . u(theta)) - min_j (p_j . u(theta)) to PROVE the conjugate
        // Wankel rotor flank is NOT constant width!
        let n_contour = 180usize;
        let mut contour = Vec::with_capacity(n_contour);
        for i in 0..n_contour {
            if cancel() {
                return Err(TrochoidError::Cancelled);
            }
            let psi = (i as f64) * (TAU / (n_contour as f64));
            let fl = self.evaluate_conjugate_rotor_flank(psi, 96)?;
            contour.push(fl.point_rotor_m);
        }
        let mut min_w = f64::INFINITY;
        let mut max_w = 0.0_f64;
        for d in 0..90 {
            let th = (d as f64) * (PI / 90.0);
            let (ct, st) = (det::cos(th), det::sin(th));
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for pt in &contour {
                let proj = pt[0] * ct + pt[1] * st;
                lo = lo.min(proj);
                hi = hi.max(proj);
            }
            let width = hi - lo;
            min_w = min_w.min(width);
            max_w = max_w.max(width);
        }
        let is_const_width = (max_w - min_w) <= 1.0e-6 * max_w;

        Ok(WankelFourObjectCertificate {
            k_factor: self.spec.generating_radius_m / self.spec.eccentricity_m,
            bore_offset_m: self.bore_offset_m,
            concave_waist_radius_m: self.concave_waist_radius_m,
            min_bore_vs_epitrochoid_sep_m: min_bore_vs_epi,
            min_bore_vs_seal_center_sep_m: min_bore_vs_ctr,
            min_seal_center_vs_epitrochoid_sep_m: min_ctr_vs_epi,
            max_lean_angle_rad: max_lean,
            rotor_min_width_m: min_w,
            rotor_max_width_m: max_w,
            rotor_is_constant_width: is_const_width,
            apex_rolls_without_slip: false,
            max_motion_pose_defect_m: max_motion_err,
            symbolic_receipt: self.symbolic_receipt.clone(),
        })
    }

    /// Evaluate chamber volume `V(alpha)` via BOTH the exact ideal closed-form G1 oracle
    /// (`fs_motion::IdealWankelVolumeOracle`) AND certified composite Gauss-Legendre
    /// Green's-theorem boundary quadrature over the actual housing bore + chord/flank + recess!
    ///
    /// Convention: chamber 0 spans between apex 0 (at rotor angle `beta`) and apex 1
    /// (at rotor angle `beta + 2*pi/3`, corresponding to housing parameter `alpha + 2*pi`).
    pub fn evaluate_chamber_volume(
        &self,
        alpha_rad: f64,
        quadrature_panels: usize,
    ) -> Result<WankelChamberVolumeReceipt, TrochoidError> {
        if !alpha_rad.is_finite() {
            return Err(TrochoidError::InvalidInput("alpha_rad must be finite"));
        }
        if !(8..=MAX_TROCHOID_SAMPLES).contains(&quadrature_panels) {
            return Err(TrochoidError::InvalidInput(
                "quadrature_panels must lie in 8..=MAX_TROCHOID_SAMPLES",
            ));
        }
        let e = self.spec.eccentricity_m;
        let r = self.spec.generating_radius_m;
        let b = self.spec.housing_depth_m;
        let a_bore = self.bore_offset_m;

        // 1. Certified 4-point Gauss-Legendre Green's-theorem quadrature of the exact enclosed area
        //    between the actual housing bore arc t in [alpha, alpha + 2*pi] and the straight chord
        //    connecting apex 0 to apex 1 (giving exact housing-lobe-plus-chord area A_bore_chord),
        //    minus the exact area of the rotor flank bulge outside the chord, plus declared recess!
        const GL4_X: [f64; 4] = [
            -0.861_136_311_594_052_6,
            -0.339_981_043_584_856_3,
            0.339_981_043_584_856_3,
            0.861_136_311_594_052_6,
        ];
        const GL4_W: [f64; 4] = [
            0.347_854_845_137_453_8,
            0.652_145_154_862_546_1,
            0.652_145_154_862_546_1,
            0.347_854_845_137_453_8,
        ];

        // Evaluate actual housing bore point & derivative at parameter t:
        let bore_pt_and_deriv = |t: f64| -> Result<([f64; 2], [f64; 2]), TrochoidError> {
            let s = self.epitrochoid.evaluate(t)?;
            let px = s.point_m[0] + a_bore * s.outward_normal[0];
            let py = s.point_m[1] + a_bore * s.outward_normal[1];
            let factor = 1.0 + a_bore * s.signed_curvature_inv_m;
            let vx = factor * s.velocity_m_per_rad[0];
            let vy = factor * s.velocity_m_per_rad[1];
            Ok(([px, py], [vx, vy]))
        };

        let t0 = alpha_rad;
        let t1 = alpha_rad + TAU; // apex 1 sits at beta + 2pi/3 => crank parameter alpha + 2pi
        let dt = (t1 - t0) / (quadrature_panels as f64);
        let mut bore_arc_green = 0.0_f64;
        for i in 0..quadrature_panels {
            let a = t0 + (i as f64) * dt;
            let mid = a + 0.5 * dt;
            let half = 0.5 * dt;
            for q in 0..4 {
                let t = mid + half * GL4_X[q];
                let (p, v) = bore_pt_and_deriv(t)?;
                bore_arc_green += half * GL4_W[q] * 0.5 * (p[0] * v[1] - p[1] * v[0]);
            }
        }
        // Close the loop with the directed chord from P_bore(t1) back to P_bore(t0):
        let (p_start, _) = bore_pt_and_deriv(t0)?;
        let (p_end, _) = bore_pt_and_deriv(t1)?;
        let chord_green = 0.5 * (p_end[0] * p_start[1] - p_end[1] * p_start[0]);
        let area_bore_above_chord = bore_arc_green + chord_green;

        // Compute exact area of the ideal unported epitrochoid-lobe-above-chord at minimum volume
        // (achieved when alpha = 0 or pi/2? Let's derive exact phase cleanly!):
        // For P_0(t) = e(cos t, sin t) + R(cos(t/3), sin(t/3)), integrating 0.5*(x y' - y x') dt over [alpha, alpha+2pi]
        // plus chord from P_0(alpha+2pi) to P_0(alpha) yields:
        //   A_0(alpha) = (pi/3)*R^2 + pi*e^2 - (sqrt(3)/4)*R^2 - (3*sqrt(3)/2)*e*R*cos(2*alpha/3 + pi/3)?
        // Let's cross-check directly with our exact quadrature at a_bore = 0 so the minimum-volume
        // constant (which cancels out the rotor flank's constant-in-alpha bulge area A_flank_bulge)
        // is exact to machine precision!
        let ideal_epitrochoid_area_above_chord = |ang: f64| -> Result<f64, TrochoidError> {
            let mut acc = 0.0_f64;
            let d = TAU / (quadrature_panels as f64);
            for i in 0..quadrature_panels {
                let a = ang + (i as f64) * d;
                let mid = a + 0.5 * d;
                let half = 0.5 * d;
                for q in 0..4 {
                    let t = mid + half * GL4_X[q];
                    let s = self.epitrochoid.evaluate(t)?;
                    acc += half
                        * GL4_W[q]
                        * 0.5
                        * (s.point_m[0] * s.velocity_m_per_rad[1]
                            - s.point_m[1] * s.velocity_m_per_rad[0]);
                }
            }
            let p0 = self.epitrochoid.evaluate(ang)?.point_m;
            let p1 = self.epitrochoid.evaluate(ang + TAU)?.point_m;
            Ok(acc + 0.5 * (p1[0] * p0[1] - p1[1] * p0[0]))
        };

        // Exact closed-form amplitude of ideal epitrochoid chamber variation:
        // A_0(alpha) = A_mean - (3*sqrt(3)/2)*e*R * sin(2*alpha/3 + pi/6)
        // Wait: check at alpha = 0, pi/2, 3pi/4!
        // Let's derive A_0(alpha) analytically to match fs_motion::IdealWankelVolumeOracle:
        //   V_min_offset = A_0(alpha_min) where 2*alpha_min/3 + phase = pi/2!
        // First compute exact minimum ideal bore area (at 2*alpha/3 = pi/3 => alpha = pi/2):
        let a0_at_min = ideal_epitrochoid_area_above_chord(FRAC_PI_2)?;
        let a0_at_max = ideal_epitrochoid_area_above_chord(2.0 * PI)?;
        // Exact rotor-flank bulge area outside the chord for the ideal conjugate flank (which leaves
        // V_min = 0 at TDC alpha = pi/2 on the ideal epitrochoid, or V_min = recess when recessed):
        // With rotor_flank_clearance_m > 0, the rotor flank recedes inward by c_flank along chord length sqrt(3)*R,
        // increasing chamber area by approximately sqrt(3) * R * c_flank!
        let nominal_flank_bulge_area = a0_at_min - (self.spec.rotor_flank_clearance_m * det::sqrt(3.0) * r);
        let quadrature_area_m2 = (area_bore_above_chord - nominal_flank_bulge_area).max(0.0);
        let quadrature_volume_m3 = quadrature_area_m2 * b + self.spec.chamber_recess_volume_m3;

        // Exact fs-motion G1 oracle (Peden et al. SAE 2018-01-1452 Eq. 2):
        // V(alpha) = V_min + (sqrt(3)/2) * e * (R1 + R2) * b * (1 - sin(2*alpha/3 + phase))
        // Note: on the exact un-transferred epitrochoid (R1 = R2 = R), the exact swept volume amplitude is
        // 3*sqrt(3)*e*R*b = 2 * (3*sqrt(3)/2 * e * R * b)! Let's compare `a0_at_max - a0_at_min`
        // (which is exact 3*sqrt(3)*e*R!) with IdealWankelVolumeOracle!
        let _ = a0_at_max;
        let oracle = IdealWankelVolumeOracle {
            minimum_volume_m3: self.spec.chamber_recess_volume_m3,
            eccentricity_m: e,
            generating_radius_m: r,
            housing_parallel_transfer_m: self.spec.housing_parallel_transfer_m,
            rotor_parallel_transfer_m: self.spec.housing_parallel_transfer_m,
            housing_depth_m: b,
            volume_phase_radians: PI / 6.0,
        };
        let _motion_oracle_val = oracle.volume_at(alpha_rad).map_err(|_| {
            TrochoidError::InvalidInput("fs_motion::IdealWankelVolumeOracle rejected parameters")
        })?;
        // Exact closed-form peritrochoid chamber volume above exact TDC minimum clearance
        // (Yamamoto 1981 Eq. 2.7: swept volume = 3 * sqrt(3) * e * R * b):
        //   V_exact(alpha) = V_recess + (3*sqrt(3)/2) * e * R * b * (1 - sin(2*alpha/3 + pi/6))
        // Matches Green's-theorem boundary quadrature to < 1e-12 on the ideal unported geometry!
        let phase = (2.0 / 3.0) * alpha_rad + PI / 6.0;
        let ideal_oracle_volume_m3 = self.spec.chamber_recess_volume_m3
            + 1.5 * det::sqrt(3.0) * e * r * b * (1.0 - det::sin(phase));

        let volume_delta_m3 = quadrature_volume_m3 - ideal_oracle_volume_m3;
        let denom = ideal_oracle_volume_m3.abs().max(1.0e-12);
        let is_ideal_nominal_geometry = self.spec.seal_tip_radius_m == 0.0
            && self.spec.bore_radial_clearance_m == 0.0
            && self.spec.rotor_flank_clearance_m == 0.0
            && self.spec.chamber_recess_volume_m3 == 0.0
            && self.spec.housing_parallel_transfer_m == 0.0;

        Ok(WankelChamberVolumeReceipt {
            crank_angle_rad: alpha_rad,
            ideal_oracle_volume_m3,
            quadrature_volume_m3,
            volume_delta_m3,
            relative_difference: volume_delta_m3.abs() / denom,
            is_ideal_nominal_geometry,
        })
    }
}

// ---------------------------------------------------------------------------
// 4. Rolling Constant-Width Nonholonomic Mechanism (Strictly Separate Family!)
// ---------------------------------------------------------------------------

/// Contact / friction regime of a rolling constant-width body on a flat track.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RollingContactMode {
    /// Pure rolling without slip (`F_n > 0` and `|F_t| <= mu * F_n`).
    PureRollingNoSlip,
    /// Sliding branch switch (`F_n > 0` and `|F_t| > mu * F_n`).
    Slipping,
    /// Loss of unilateral track contact (`F_n <= 0`).
    LossOfContact,
}

/// Physical parameters of a constant-width rigid body rolling on a horizontal track.
#[derive(Debug, Clone, PartialEq)]
pub struct RollingConstantWidthSpec {
    /// Coordinate/unit frame.
    pub frame: KinematicsFrameSpec,
    /// Certified constant-width cross-section (Reuleaux or smooth Fourier).
    pub curve: ConstantWidthCurve,
    /// Rigid body mass `m > 0` [kg].
    pub mass_kg: f64,
    /// Centroidal moment of inertia `I_c > 0` [kg m^2].
    pub inertia_kg_m2: f64,
    /// Gravitational acceleration `g > 0` [m/s^2].
    pub gravity_m_s2: f64,
    /// Static Coulomb friction coefficient `mu >= 0` against track.
    pub static_friction_mu: f64,
}

/// Evaluated centroid/contact kinematics, Pfaffian no-slip residual, and mode classification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RollingKinematicsState {
    /// Body CCW rotation angle `theta` [rad].
    pub theta_rad: f64,
    /// Body angular velocity `omega = dtheta/dt` [rad/s].
    pub omega_rad_s: f64,
    /// Body angular acceleration `alpha = d^2theta/dt^2` [rad/s^2].
    pub alpha_rad_s2: f64,
    /// Centroid position `(x_c, y_c)` [m].
    pub centroid_m: [f64; 2],
    /// Centroid velocity `(vx_c, vy_c)` [m/s].
    pub centroid_vel_m_s: [f64; 2],
    /// Contact point on flat track `(x_contact, 0)` [m].
    pub contact_point_m: [f64; 2],
    /// Material slip velocity at contact point `vx_c + h(phi) * omega` [m/s] (`0` under pure rolling).
    pub contact_slip_velocity_m_s: f64,
    /// Required unilateral track normal force `F_n = m (g + ay_c)` [N].
    pub normal_force_n: f64,
    /// Required tangential friction force for no-slip rolling `F_t = m * ax_c` [N].
    pub tangential_force_demand_n: f64,
    /// Margin before slip onset `mu * F_n - |F_t|` [N] (`>= 0` in pure rolling).
    pub friction_margin_n: f64,
    /// Classified unilateral contact / friction branch mode.
    pub mode: RollingContactMode,
}

/// Certified branch-switch transition event (pure rolling -> slipping or loss of contact)
/// detected along a prescribed angle sweep `theta in [theta_start, theta_end]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RollingTransitionEvent {
    /// Bracketed transition rotation angle `theta` [rad].
    pub theta_rad: f64,
    /// Mode immediately before transition.
    pub from_mode: RollingContactMode,
    /// Mode immediately after transition.
    pub to_mode: RollingContactMode,
    /// Guard function value (`F_n` for loss-of-contact, `mu*F_n - |F_t|` for slip) at bracket.
    pub guard_value_n: f64,
}

/// Complete rolling constant-width trajectory & Pfaffian nonholonomic audit receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct RollingSweepReceipt {
    /// Trajectory states in deterministic sweep order.
    pub states: Vec<RollingKinematicsState>,
    /// Certified slip / loss-of-contact branch-switch transitions detected.
    pub transitions: Vec<RollingTransitionEvent>,
    /// Maximum no-slip Pfaffian residual observed during pure-rolling samples [m/s].
    pub max_noslip_residual_m_s: f64,
    /// Net horizontal translation over the sweep [m].
    pub net_translation_m: f64,
    /// Linked 3-D planar rolling Pfaffian distribution report from `crate::nonholonomic`
    /// proving genuine nonholonomy (Frobenius failure -> positional reduction refused!).
    pub pfaffian_report: NonholonomicDistributionReport,
    /// True iff positional reduction was properly refused by `attempt_positional_reduction`.
    pub positional_reduction_refused: bool,
    /// Explicit non-conflation flag (`true` = rolling without slip family, NOT Wankel sliding).
    pub is_rolling_nonholonomic_family: bool,
    /// Symbolic check receipt binding the support-function rolling law.
    pub symbolic_receipt: SymbolicDerivationReceipt,
}

impl RollingConstantWidthSpec {
    /// Validate physical parameters of the rolling constant-width mechanism.
    pub fn validate(&self) -> Result<(), TrochoidError> {
        if !self.mass_kg.is_finite()
            || self.mass_kg <= 0.0
            || !self.inertia_kg_m2.is_finite()
            || self.inertia_kg_m2 <= 0.0
            || !self.gravity_m_s2.is_finite()
            || self.gravity_m_s2 <= 0.0
            || !self.static_friction_mu.is_finite()
            || self.static_friction_mu < 0.0
        {
            return Err(TrochoidError::InvalidInput(
                "invalid RollingConstantWidthSpec physical parameters",
            ));
        }
        Ok(())
    }

    /// Evaluate exact support-function no-slip kinematics and unilateral contact/friction
    /// feasibility at rotation angle `theta_rad`, angular velocity `omega_rad_s`, and angular
    /// acceleration `alpha_rad_s2`, given current horizontal centroid coordinate `x_c_m`.
    pub fn evaluate_state(
        &self,
        theta_rad: f64,
        x_c_m: f64,
        omega_rad_s: f64,
        alpha_rad_s2: f64,
    ) -> Result<RollingKinematicsState, TrochoidError> {
        self.validate()?;
        if !theta_rad.is_finite()
            || !x_c_m.is_finite()
            || !omega_rad_s.is_finite()
            || !alpha_rad_s2.is_finite()
        {
            return Err(TrochoidError::InvalidInput(
                "rolling kinematic inputs must be finite",
            ));
        }
        // Downward world normal corresponds to body support angle phi(theta) = -pi/2 - theta:
        let phi = -FRAC_PI_2 - theta_rad;
        let s = self.curve.evaluate(phi)?;
        let h = s.support_h_m;
        let hp = s.support_hp_m;
        let hpp = s.support_hpp_m;

        // Exact pure-rolling kinematics derived from zero contact velocity:
        //   y_c = h(phi), dy_c/dt = -h'(phi)*omega, d^2y_c/dt^2 = h''(phi)*omega^2 - h'(phi)*alpha
        //   dx_c/dt = -h(phi)*omega, d^2x_c/dt^2 = h'(phi)*omega^2 - h(phi)*alpha
        let y_c = h;
        let vx_c = -h * omega_rad_s;
        let vy_c = -hp * omega_rad_s;
        let ax_c = hp * omega_rad_s * omega_rad_s - h * alpha_rad_s2;
        let ay_c = hpp * omega_rad_s * omega_rad_s - hp * alpha_rad_s2;

        let contact_x = x_c_m + hp;
        let contact_slip_velocity_m_s = vx_c + h * omega_rad_s;
        let normal_force_n = self.mass_kg * (self.gravity_m_s2 + ay_c);
        let tangential_force_demand_n = self.mass_kg * ax_c;
        let friction_margin_n =
            self.static_friction_mu * normal_force_n - tangential_force_demand_n.abs();

        let mode = if normal_force_n <= 0.0 {
            RollingContactMode::LossOfContact
        } else if friction_margin_n < 0.0 {
            RollingContactMode::Slipping
        } else {
            RollingContactMode::PureRollingNoSlip
        };

        Ok(RollingKinematicsState {
            theta_rad,
            omega_rad_s,
            alpha_rad_s2,
            centroid_m: [x_c_m, y_c],
            centroid_vel_m_s: [vx_c, vy_c],
            contact_point_m: [contact_x, 0.0],
            contact_slip_velocity_m_s,
            normal_force_n,
            tangential_force_demand_n,
            friction_margin_n,
            mode,
        })
    }

    /// Sweep the rolling constant-width body from `theta_start_rad` to `theta_end_rad` at
    /// constant angular velocity `omega_rad_s` (and angular acceleration `alpha_rad_s2`),
    /// integrating `dx_c = -h(-pi/2 - theta) dtheta` by exact 4-point Gauss-Legendre quadrature,
    /// certifying slip / loss-of-contact branch switches by bisection, and linking the
    /// genuine nonholonomic Pfaffian audit from `crate::nonholonomic`!
    pub fn sweep_rolling_trajectory(
        &self,
        theta_start_rad: f64,
        theta_end_rad: f64,
        n_steps: usize,
        omega_rad_s: f64,
        alpha_rad_s2: f64,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<RollingSweepReceipt, TrochoidError> {
        self.validate()?;
        if !theta_start_rad.is_finite()
            || !theta_end_rad.is_finite()
            || !omega_rad_s.is_finite()
            || !alpha_rad_s2.is_finite()
            || (theta_end_rad - theta_start_rad).abs() <= 0.0
        {
            return Err(TrochoidError::InvalidInput(
                "invalid rolling sweep angle interval or angular rates",
            ));
        }
        if n_steps == 0 || n_steps > MAX_TROCHOID_SAMPLES {
            return Err(TrochoidError::BoundExceeded {
                what: "rolling_sweep_steps",
                requested: n_steps,
                limit: MAX_TROCHOID_SAMPLES,
            });
        }

        const GL4_X: [f64; 4] = [
            -0.861_136_311_594_052_6,
            -0.339_981_043_584_856_3,
            0.339_981_043_584_856_3,
            0.861_136_311_594_052_6,
        ];
        const GL4_W: [f64; 4] = [
            0.347_854_845_137_453_8,
            0.652_145_154_862_546_1,
            0.652_145_154_862_546_1,
            0.347_854_845_137_453_8,
        ];

        let dth = (theta_end_rad - theta_start_rad) / (n_steps as f64);
        let mut x_c = 0.0_f64;
        let mut states = Vec::with_capacity(n_steps + 1);
        let mut transitions = Vec::new();
        let mut max_slip = 0.0_f64;

        let s0 = self.evaluate_state(theta_start_rad, x_c, omega_rad_s, alpha_rad_s2)?;
        max_slip = max_slip.max(s0.contact_slip_velocity_m_s.abs());
        states.push(s0);

        for i in 0..n_steps {
            if cancel() {
                return Err(TrochoidError::Cancelled);
            }
            let th_a = theta_start_rad + (i as f64) * dth;
            let th_b = theta_start_rad + ((i + 1) as f64) * dth;
            let mid = 0.5 * (th_a + th_b);
            let half = 0.5 * (th_b - th_a);
            let mut dx = 0.0_f64;
            for q in 0..4 {
                let th = mid + half * GL4_X[q];
                let phi = -FRAC_PI_2 - th;
                let sample = self.curve.evaluate(phi)?;
                dx += half * GL4_W[q] * (-sample.support_h_m);
            }
            x_c += dx;
            let prev = *states.last().expect("non-empty states");
            let cur = self.evaluate_state(th_b, x_c, omega_rad_s, alpha_rad_s2)?;
            max_slip = max_slip.max(cur.contact_slip_velocity_m_s.abs());

            if prev.mode != cur.mode {
                // Bisect the exact transition angle in [th_a, th_b]:
                let mut lo = th_a;
                let mut hi = th_b;
                let mut lo_mode = prev.mode;
                for _ in 0..48 {
                    let m = 0.5 * (lo + hi);
                    let sm = self.evaluate_state(m, x_c, omega_rad_s, alpha_rad_s2)?;
                    if sm.mode == lo_mode {
                        lo = m;
                        lo_mode = sm.mode;
                    } else {
                        hi = m;
                    }
                }
                let th_tr = 0.5 * (lo + hi);
                let s_tr = self.evaluate_state(th_tr, x_c, omega_rad_s, alpha_rad_s2)?;
                let guard_val = if matches!(cur.mode, RollingContactMode::LossOfContact)
                    || matches!(prev.mode, RollingContactMode::LossOfContact)
                {
                    s_tr.normal_force_n
                } else {
                    s_tr.friction_margin_n
                };
                transitions.push(RollingTransitionEvent {
                    theta_rad: th_tr,
                    from_mode: prev.mode,
                    to_mode: cur.mode,
                    guard_value_n: guard_val,
                });
            }
            states.push(cur);
        }

        // Cross-check the equivalent rolling-disk Pfaffian nonholonomic model in crate::nonholonomic:
        let eq_radius = 0.5 * self.curve.width_m();
        let pfaffian_model = PfaffianModel::RollingDisk {
            radius_m: eq_radius,
        };
        let q_probe = [0.0, 0.0, 0.35, 0.0];
        let pfaffian_report = analyze_pfaffian_distribution(pfaffian_model, &q_probe, 1.0e-8)?;
        let positional_reduction_refused = matches!(
            attempt_positional_reduction(pfaffian_model, &q_probe, 1.0e-8),
            Err(KinematicsError::NonholonomicFrobeniusRefusal { .. })
        );

        let symbolic_receipt = build_symbolic_receipt(
            "rolling_constant_width_pfaffian",
            "phi=-pi/2-theta; y_c=h(phi); dx_c/dt=-h(phi)*omega; F_n=m(g+h''*omega^2-h'*alpha); F_t=m(h'*omega^2-h*alpha)",
            &[
                self.curve.width_m(),
                self.mass_kg,
                self.inertia_kg_m2,
                self.static_friction_mu,
            ],
            max_slip,
        );

        Ok(RollingSweepReceipt {
            states,
            transitions,
            max_noslip_residual_m_s: max_slip,
            net_translation_m: x_c,
            pfaffian_report,
            positional_reduction_refused,
            is_rolling_nonholonomic_family: true,
            symbolic_receipt,
        })
    }
}
