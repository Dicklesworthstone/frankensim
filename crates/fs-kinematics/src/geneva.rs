//! Parametric external Geneva (Maltese cross) mechanism with TWO honest,
//! non-confusable dwell-retention certificates (`frankensim-ext-kinematics-geneva-retention-48i4`,
//! `e2.geneva_retention`):
//!
//! 1. **Ideal zero-clearance active boundary mode (`IdealFormClosureCertificate`):**
//!    Farkas/conic duality witness in outward-rounded `fs_ivl::Interval` arithmetic proving
//!    `{xi : A xi = 0, C xi >= 0} = {0}` (gauge-only), paired with whitened spectral margin
//!    `lambda_{m+1}(N_V) >= gamma^2` from [`crate::rigidity`]. Refuses nonzero clearance,
//!    degenerate one-sided modes, and transition singularities!
//! 2. **Real manufactured clearance (`DwellRetentionCertificate`):**
//!    Certified dwell-play reachable set `play_set` (`Interval` [rad]) and `nonescape`
//!    invariance over the FULL declared tolerance, wear, compliance, load, impulse, friction,
//!    and active-arc uncertainty box (global interval enclosure, NEVER corner sampling!).

use core::f64::consts::{FRAC_PI_2, PI, TAU};

use fs_ga::{Se3, So3, Vec3};
use fs_ivl::Interval;
use crate::det;

use crate::graph::{BodyNode, ConfigurationConstraintGraph};
use crate::joints::{JointKind, JointSpec};
use crate::rigidity::{
    RankDisposition, SpectralHealthConvention, analyze_tangent_rigidity,
};
use crate::{KinematicsError, KinematicsFrameSpec};

/// Parametric external Geneva drive geometry (closed-form ideal geometry + manufacturing clearances).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GenevaSpec {
    /// Number of wheel stations `n in 3..=16`.
    pub stations: usize,
    /// Driving crank radius `R > 0` [m].
    pub crank_radius_m: f64,
    /// Driving pin radius `r_p > 0` [m].
    pub pin_radius_m: f64,
    /// Locking disk outer radius `r_lock > 0` [m].
    pub locking_disk_radius_m: f64,
    /// Half-angle of locking crescent engagement arc at nominal mid-dwell [rad] (`in (0, pi/2)`).
    pub crescent_half_angle_rad: f64,
    /// Radial clearance between locking disk and wheel crescent cutout [m] (`0.0` = ideal; `> 0.0` = real).
    pub crescent_clearance_m: f64,
    /// Radial clearance between drive pin and wheel slot [m] (`>= 0.0`).
    pub slot_clearance_m: f64,
    /// Angular guard band around pin entry/exit transition `alpha = +-alpha_0` [rad] (`> 0`).
    pub transition_guard_rad: f64,
}

/// Closed-form ideal Geneva geometric constants (G1 oracle).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GenevaIdealGeometry {
    /// Station count `n`.
    pub stations: usize,
    /// Half wheel index angle `beta_0 = pi / n` [rad].
    pub half_index_angle_rad: f64,
    /// Full wheel index angle per crank revolution `2 * pi / n` [rad].
    pub full_index_angle_rad: f64,
    /// Half crank engagement angle `alpha_0 = pi/2 - pi/n` [rad].
    pub half_engagement_angle_rad: f64,
    /// Center-to-center distance `C = R / sin(pi / n)` [m].
    pub center_distance_m: f64,
    /// Dimensionless ratio `k = R / C = sin(pi / n)`.
    pub radius_ratio_k: f64,
    /// Ideal driven wheel outer radius `R_w = sqrt(C^2 - R^2)` [m].
    pub wheel_outer_radius_m: f64,
    /// Minimum pin radial depth inside slot `C - R` [m].
    pub min_pin_radius_in_slot_m: f64,
    /// Exact peak wheel angular velocity ratio `|dbeta / dalpha|_max = k / (1 - k)` at `alpha = 0`.
    pub peak_velocity_ratio: f64,
    /// Exact entry/exit angular acceleration jump `|d^2 beta / dalpha^2|_{alpha_0} = k / sqrt(1 - k^2)`.
    pub entry_acceleration_ratio: f64,
}

/// Exact ideal kinematic state of a Geneva wheel at crank angle `alpha_rad`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GenevaKinematicState {
    /// Crank angle wrapped to `[-pi, pi]` [rad] (`0` = line of centers / mid-index).
    pub crank_angle_rad: f64,
    /// True during pin-in-slot indexing (`|alpha| <= alpha_0`), false during crescent dwell.
    pub engaged: bool,
    /// Driven wheel angle `beta(alpha)` [rad].
    pub wheel_angle_rad: f64,
    /// First geometric derivative `dbeta / dalpha` [rad/rad] (`0` at entry/exit and during dwell).
    pub velocity_ratio: f64,
    /// Second geometric derivative `d^2 beta / dalpha^2` [rad/rad^2].
    pub acceleration_ratio: f64,
    /// Distance from wheel center `O_2` to pin center `P` [m].
    pub pin_radial_pos_m: f64,
}

/// Kind of discrete kinematic transition in a Geneva cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenevaTransitionKind {
    /// Pin enters slot (`alpha = -alpha_0`, dwell -> indexing).
    EngagementEntry,
    /// Pin exits slot (`alpha = +alpha_0`, indexing -> dwell).
    DisengagementExit,
}

/// Interval-certified engagement or disengagement crank-angle event on a prescribed path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GenevaTransitionEvent {
    /// Entry or exit transition.
    pub kind: GenevaTransitionKind,
    /// Certified outward-rounded crank-angle enclosure `[alpha_lo, alpha_hi]` containing exact transition.
    pub crank_angle_enclosure_rad: Interval,
    /// Signed tangency residual `g(alpha) = cos(alpha) - k` at lower bracket endpoint.
    pub g_at_lo: f64,
    /// Signed tangency residual `g(alpha) = cos(alpha) - k` at upper bracket endpoint.
    pub g_at_hi: f64,
}

/// Typed refusal reasons specific to Geneva dwell-retention certification.
#[derive(Debug, Clone, PartialEq)]
pub enum GenevaRefusal {
    /// Invalid geometric parameters or uncertainty box.
    InvalidSpec(&'static str),
    /// **Two-case honesty refusal:** nonzero clearance exists (`crescent_clearance_m > 0`),
    /// so claiming first-order zero-motion form-closure would be a FALSE certificate!
    /// Caller must request [`certify_dwell_retention`] instead.
    NonzeroClearanceRefusesFormClosure {
        /// Observed radial crescent clearance [m].
        crescent_clearance_m: f64,
    },
    /// Crank angle lies inside the transition singularity band `|alpha +- alpha_0| <= guard`
    /// or inside the indexing phase where the locking crescent is disengaged!
    TransitionSingularity {
        /// Crank angle [rad].
        crank_angle_rad: f64,
        /// Distance to nearest engagement/disengagement transition [rad].
        distance_to_transition_rad: f64,
        /// Required guard margin [rad].
        guard_rad: f64,
    },
    /// Boundary contact mode is degenerate (e.g. one-sided contact or zero moment arm),
    /// so first-order form-closure is strictly refused (requires second-order/global proof).
    DegenerateBoundaryMode(&'static str),
    /// Underlying kinematics / tangent-rigidity failure or cancellation.
    Kinematics(KinematicsError),
}

impl core::fmt::Display for GenevaRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Geneva certification refusal: {self:?}")
    }
}

impl std::error::Error for GenevaRefusal {}

impl From<KinematicsError> for GenevaRefusal {
    fn from(e: KinematicsError) -> Self {
        Self::Kinematics(e)
    }
}

/// Active boundary mode contact declaration for the ideal zero-clearance dwell lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveBoundaryMode {
    /// Both symmetric crescent lock flanks (`-psi_c` and `+psi_c`) active simultaneously.
    BilateralCrescentLock,
    /// Degenerate one-sided contact (`+psi_c` only) — CANNOT earn first-order form-closure!
    OneSidedDegenerate,
}

/// Certificate #1: IDEAL zero-clearance first-order form-closure certificate.
///
/// Non-confusable with [`DwellRetentionCertificate`]: can ONLY be minted when
/// `crescent_clearance_m == 0.0`, active mode is non-degenerate bilateral, Farkas conic duality
/// holds in outward-rounded interval arithmetic, AND whitened spectral margin `lambda_1(N_V) > 0`
/// is certified by [`crate::rigidity`].
#[derive(Debug, Clone, PartialEq)]
pub struct IdealFormClosureCertificate {
    /// Verified zero crescent clearance (`0.0`).
    pub certified_zero_clearance_m: f64,
    /// Crank angle at which dwell lock was certified [rad].
    pub crank_angle_rad: f64,
    /// Active contact moment arms `[tau_neg_ivl, tau_pos_ivl]` [m] enclosing `+-C * sin(psi_c)`.
    pub contact_moment_arm_intervals_m: [Interval; 2],
    /// Strictly positive Farkas dual weights `[y_1, y_2]` witnessing `y_1 * tau_1 + y_2 * tau_2 == 0`
    /// and blocking both `+omega_z` and `-omega_z`.
    pub farkas_dual_witness: [f64; 2],
    /// Certified outward-rounded dual balance residual enclosure (contains `0.0`).
    pub farkas_balance_enclosure: Interval,
    /// Whitened spectral margin `lambda_{m+1}(N_V)` (`m = 0`) from [`crate::rigidity`].
    pub whitened_spectral_margin_lambda: Interval,
    /// Whitened singular-value lower bound `gamma = sqrt(lambda_lo) > 0`.
    pub spectral_margin_gamma_lower: f64,
    /// Distance to nearest engagement/disengagement transition singularity [rad].
    pub transition_margin_rad: f64,
    /// Always `true` on this type: strictly non-confusable with real-clearance retention.
    pub ideal_zero_clearance_only: bool,
}

/// Declared uncertainty box for real manufactured Geneva dwell retention (global box reachability,
/// NEVER corner sampling!).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DwellUncertaintyBox {
    /// Radial crescent clearance interval `[c_min, c_max]` [m] (`lo >= 0`, `hi > 0`).
    pub crescent_clearance_m: Interval,
    /// Cumulative radial wear growth box `[0, w_max]` [m] (`lo >= 0`).
    pub wear_growth_m: Interval,
    /// Local contact elastic compliance box `[k_inv_min, k_inv_max]` [m/N] (`lo >= 0`).
    pub elastic_compliance_m_per_n: Interval,
    /// Bounded external disturbance torque on wheel during dwell `[-T_max, +T_max]` [N·m].
    pub disturbance_torque_nm: Interval,
    /// Bounded shock impulse magnitude during dwell `[0, J_max]` [N·m·s] (converted via impact stiffness).
    pub disturbance_impulse_nms: Interval,
    /// Characteristic impact duration [s] (`> 0`) converting impulse to peak force (`T_imp = J / dt_imp`).
    pub impact_duration_s: f64,
    /// Dry Coulomb friction coefficient interval `[mu_min, mu_max]` (`lo >= 0`).
    pub friction_coeff: Interval,
    /// Engaged crescent arc half-angle interval `[psi_min, psi_max]` [rad] (`lo > 0`).
    pub active_arc_half_angle_rad: Interval,
}

/// Per-boundary contact margin diagnostics inside [`DwellRetentionCertificate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundaryModeMargins {
    /// Minimum active moment arm `C * sin(psi_min)` over the uncertainty box [m].
    pub min_moment_arm_m: f64,
    /// Maximum effective radial clearance `c_max + wear_max + elastic_deflection_max` [m].
    pub max_effective_clearance_m: f64,
    /// Peak contact normal force upper bound under worst torque + impulse [N].
    pub peak_contact_normal_force_n: f64,
    /// Friction-assisted holding torque capacity `mu_min * F_n * r_lock` (conservative lower bound) [N·m].
    pub min_friction_holding_torque_nm: f64,
    /// Remaining angular margin before crescent tip escape `psi_min - play_upper` [rad].
    pub nonescape_angle_margin_rad: f64,
    /// Distance to nearest transition singularity [rad].
    pub transition_margin_rad: f64,
}

/// Certificate #2: Real-clearance manufactured Geneva dwell-retention certificate.
///
/// Explicitly measures and encloses bounded local angular play (`play_set`) over the ENTIRE
/// [`DwellUncertaintyBox`], certifies or refutes non-escape invariance, and NEVER falsely
/// claims zero local motion when clearance exists!
#[derive(Debug, Clone, PartialEq)]
pub struct DwellRetentionCertificate {
    /// Crank angle audited [rad].
    pub crank_angle_rad: f64,
    /// Certified outward-rounded reachable dwell angular play set `[-delta_beta_max, +delta_beta_max]` [rad].
    pub play_set: Interval,
    /// True iff the wheel CANNOT escape dwell retention anywhere in the declared uncertainty box.
    pub nonescape: bool,
    /// Boundary-mode geometric, wear, load, compliance, and friction margins across the full box.
    pub boundary_mode_margins: BoundaryModeMargins,
    /// True iff nonzero clearance or wear is present (confirms bounded play is measured, never denied).
    pub nonzero_play_measured: bool,
    /// Always `false`: real-clearance retention NEVER claims ideal zero-motion form-closure!
    pub ideal_form_closure_claimed: bool,
}

/// Flagship-ready index-accuracy and contact-stress summary feeding `fs-geneva-e2e`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GenevaIndexAndContactSummary {
    /// Ideal index step `2*pi/n` [rad].
    pub ideal_index_step_rad: f64,
    /// Worst-case angular index accuracy bound `+-delta_beta_max` from dwell play + slot clearance [rad].
    pub worst_case_index_error_rad: f64,
    /// Peak driven acceleration `|alpha_wheel|_max` at nominal crank speed `omega_crank_rad_s` [rad/s^2].
    pub peak_wheel_accel_rad_s2: f64,
    /// Peak inertial torque on driven wheel `I_wheel * |alpha_wheel|_max` [N·m].
    pub peak_indexing_torque_nm: f64,
    /// Peak normal pin-to-slot contact force `T_peak / r_min` [N].
    pub peak_pin_contact_force_n: f64,
    /// Nominal Hertzian line-contact pressure proxy `sqrt(F * E* / (pi * L * r_p))` [Pa].
    pub nominal_hertz_contact_stress_pa: f64,
}

impl GenevaSpec {
    /// Validate geometry and compute closed-form ideal G1 Geneva parameters.
    pub fn ideal_geometry(&self) -> Result<GenevaIdealGeometry, GenevaRefusal> {
        if !(3..=16).contains(&self.stations) {
            return Err(GenevaRefusal::InvalidSpec("Geneva stations must be in 3..=16"));
        }
        if !self.crank_radius_m.is_finite()
            || self.crank_radius_m <= 0.0
            || !self.pin_radius_m.is_finite()
            || self.pin_radius_m <= 0.0
            || !self.locking_disk_radius_m.is_finite()
            || self.locking_disk_radius_m <= 0.0
            || !self.crescent_half_angle_rad.is_finite()
            || self.crescent_half_angle_rad <= 0.0
            || self.crescent_half_angle_rad >= FRAC_PI_2
            || !self.crescent_clearance_m.is_finite()
            || self.crescent_clearance_m < 0.0
            || !self.slot_clearance_m.is_finite()
            || self.slot_clearance_m < 0.0
            || !self.transition_guard_rad.is_finite()
            || self.transition_guard_rad <= 0.0
        {
            return Err(GenevaRefusal::InvalidSpec("invalid GenevaSpec parameter"));
        }

        let beta0 = PI / (self.stations as f64);
        let alpha0 = FRAC_PI_2 - beta0;
        let k = det::sin(beta0);
        let c = self.crank_radius_m / k;
        let r_w = det::sqrt((c * c - self.crank_radius_m * self.crank_radius_m).max(0.0));
        let r_min = c - self.crank_radius_m;

        if self.pin_radius_m >= 0.45 * r_min
            || self.locking_disk_radius_m >= c - 1.0e-6
            || self.locking_disk_radius_m + self.crescent_clearance_m >= c - 1.0e-6
        {
            return Err(GenevaRefusal::InvalidSpec(
                "pin or locking disk radius violates Geneva geometric clearances",
            ));
        }

        let peak_vel = k / (1.0 - k);
        let entry_acc = k / det::sqrt(1.0 - k * k);

        Ok(GenevaIdealGeometry {
            stations: self.stations,
            half_index_angle_rad: beta0,
            full_index_angle_rad: 2.0 * beta0,
            half_engagement_angle_rad: alpha0,
            center_distance_m: c,
            radius_ratio_k: k,
            wheel_outer_radius_m: r_w,
            min_pin_radius_in_slot_m: r_min,
            peak_velocity_ratio: peak_vel,
            entry_acceleration_ratio: entry_acc,
        })
    }

    /// Evaluate exact closed-form ideal Geneva kinematics at crank angle `crank_angle_rad`.
    pub fn evaluate_ideal_kinematics(
        &self,
        crank_angle_rad: f64,
    ) -> Result<GenevaKinematicState, GenevaRefusal> {
        if !crank_angle_rad.is_finite() {
            return Err(GenevaRefusal::InvalidSpec("crank_angle_rad must be finite"));
        }
        let geom = self.ideal_geometry()?;
        let alpha = crate::wrap_angle_pi(crank_angle_rad);
        let k = geom.radius_ratio_k;
        let c = geom.center_distance_m;

        if alpha.abs() <= geom.half_engagement_angle_rad {
            let ca = det::cos(alpha);
            let sa = det::sin(alpha);
            let denom = 1.0 - 2.0 * k * ca + k * k;
            let beta = det::atan2(k * sa, 1.0 - k * ca);
            let dbeta = k * (ca - k) / denom;
            let d2beta = -k * (1.0 - k * k) * sa / (denom * denom);
            let rho = c * det::sqrt(denom);
            Ok(GenevaKinematicState {
                crank_angle_rad: alpha,
                engaged: true,
                wheel_angle_rad: beta,
                velocity_ratio: dbeta,
                acceleration_ratio: d2beta,
                pin_radial_pos_m: rho,
            })
        } else {
            let beta_dwell = if alpha > 0.0 {
                geom.half_index_angle_rad
            } else {
                -geom.half_index_angle_rad
            };
            let ca = det::cos(alpha);
            let denom = 1.0 - 2.0 * k * ca + k * k;
            Ok(GenevaKinematicState {
                crank_angle_rad: alpha,
                engaged: false,
                wheel_angle_rad: beta_dwell,
                velocity_ratio: 0.0,
                acceleration_ratio: 0.0,
                pin_radial_pos_m: c * det::sqrt(denom),
            })
        }
    }

    /// Distance from crank angle `alpha` to the nearest engagement/disengagement transition `+-alpha_0`.
    pub fn transition_distance_rad(&self, crank_angle_rad: f64) -> Result<f64, GenevaRefusal> {
        if !crank_angle_rad.is_finite() {
            return Err(GenevaRefusal::InvalidSpec("crank_angle_rad must be finite"));
        }
        let geom = self.ideal_geometry()?;
        let alpha = crate::wrap_angle_pi(crank_angle_rad);
        let d_pos = crate::wrap_angle_pi(alpha - geom.half_engagement_angle_rad).abs();
        let d_neg = crate::wrap_angle_pi(alpha + geom.half_engagement_angle_rad).abs();
        Ok(d_pos.min(d_neg))
    }

    /// Detect and interval-certify engagement (`-alpha_0`) and disengagement (`+alpha_0`)
    /// transition events over crank sweep `[alpha_start, alpha_end]` via exact sign-change
    /// bracketing and bisection of `g(alpha) = cos(alpha) - sin(pi / n)`.
    pub fn detect_geneva_transitions(
        &self,
        alpha_start: f64,
        alpha_end: f64,
        samples: usize,
        bracket_tol: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Vec<GenevaTransitionEvent>, GenevaRefusal> {
        if cancelled() {
            return Err(GenevaRefusal::Kinematics(KinematicsError::Cancelled));
        }
        if !alpha_start.is_finite()
            || !alpha_end.is_finite()
            || alpha_end <= alpha_start
            || samples < 8
            || samples > 4096
            || !bracket_tol.is_finite()
            || bracket_tol <= 0.0
        {
            return Err(GenevaRefusal::InvalidSpec("invalid event detection sweep parameters"));
        }
        let geom = self.ideal_geometry()?;
        let k = geom.radius_ratio_k;
        let g = |a: f64| det::cos(a) - k;

        let mut events = Vec::new();
        let da = (alpha_end - alpha_start) / (samples as f64);
        for i in 0..samples {
            if cancelled() {
                return Err(GenevaRefusal::Kinematics(KinematicsError::Cancelled));
            }
            let mut lo = alpha_start + (i as f64) * da;
            let mut hi = alpha_start + ((i + 1) as f64) * da;
            let mut glo = g(lo);
            let mut ghi = g(hi);
            if glo == 0.0 {
                let kind = if det::sin(lo) < 0.0 {
                    GenevaTransitionKind::EngagementEntry
                } else {
                    GenevaTransitionKind::DisengagementExit
                };
                let lo_w = det::next_down(lo);
                let hi_w = det::next_up(lo);
                events.push(GenevaTransitionEvent {
                    kind,
                    crank_angle_enclosure_rad: Interval::new(lo_w, hi_w),
                    g_at_lo: g(lo_w),
                    g_at_hi: g(hi_w),
                });
                continue;
            }
            if glo * ghi < 0.0 {
                for _ in 0..64 {
                    if hi - lo <= bracket_tol {
                        break;
                    }
                    let mid = 0.5 * (lo + hi);
                    let gmid = g(mid);
                    if gmid == 0.0 {
                        lo = det::next_down(mid);
                        hi = det::next_up(mid);
                        glo = g(lo);
                        ghi = g(hi);
                        break;
                    }
                    if glo * gmid < 0.0 {
                        hi = mid;
                        ghi = gmid;
                    } else {
                        lo = mid;
                        glo = gmid;
                    }
                }
                let kind = if glo < 0.0 && ghi > 0.0 {
                    GenevaTransitionKind::EngagementEntry
                } else {
                    GenevaTransitionKind::DisengagementExit
                };
                events.push(GenevaTransitionEvent {
                    kind,
                    crank_angle_enclosure_rad: Interval::new(
                        det::next_down(lo),
                        det::next_up(hi),
                    ),
                    g_at_lo: glo,
                    g_at_hi: ghi,
                });
            }
        }
        Ok(events)
    }

    /// Compute flagship-ready index-accuracy and pin-to-slot Hertz contact-stress summary.
    pub fn index_and_contact_summary(
        &self,
        dwell_play_rad: f64,
        crank_omega_rad_s: f64,
        wheel_inertia_kg_m2: f64,
        effective_modulus_pa: f64,
        slot_face_width_m: f64,
    ) -> Result<GenevaIndexAndContactSummary, GenevaRefusal> {
        let geom = self.ideal_geometry()?;
        if !dwell_play_rad.is_finite()
            || dwell_play_rad < 0.0
            || !crank_omega_rad_s.is_finite()
            || crank_omega_rad_s <= 0.0
            || !wheel_inertia_kg_m2.is_finite()
            || wheel_inertia_kg_m2 <= 0.0
            || !effective_modulus_pa.is_finite()
            || effective_modulus_pa <= 0.0
            || !slot_face_width_m.is_finite()
            || slot_face_width_m <= 0.0
        {
            return Err(GenevaRefusal::InvalidSpec("invalid index/contact summary inputs"));
        }
        // Scan peak angular acceleration over engaged half-stroke [0, alpha_0]:
        let mut peak_acc_ratio = geom.entry_acceleration_ratio;
        let n_scan = 200usize;
        for i in 0..=n_scan {
            let a = geom.half_engagement_angle_rad * (i as f64) / (n_scan as f64);
            let st = self.evaluate_ideal_kinematics(a)?;
            peak_acc_ratio = peak_acc_ratio.max(st.acceleration_ratio.abs());
        }
        let peak_wheel_accel = peak_acc_ratio * crank_omega_rad_s * crank_omega_rad_s;
        let peak_torque = wheel_inertia_kg_m2 * peak_wheel_accel;
        let peak_force = peak_torque / geom.min_pin_radius_in_slot_m;
        // Hertzian line-contact pressure proxy: p_0 = sqrt(F * E* / (pi * L * r_p)):
        let hertz = det::sqrt(
            (peak_force * effective_modulus_pa) / (PI * slot_face_width_m * self.pin_radius_m),
        );
        // Angular play from slot clearance at wheel outer radius:
        let slot_angle_err = self.slot_clearance_m / geom.wheel_outer_radius_m;
        let worst_err = dwell_play_rad + slot_angle_err;

        Ok(GenevaIndexAndContactSummary {
            ideal_index_step_rad: geom.full_index_angle_rad,
            worst_case_index_error_rad: worst_err,
            peak_wheel_accel_rad_s2: peak_wheel_accel,
            peak_indexing_torque_nm: peak_torque,
            peak_pin_contact_force_n: peak_force,
            nominal_hertz_contact_stress_pa: hertz,
        })
    }
}

/// Certificate #1: Attempt to mint an IDEAL zero-clearance first-order form-closure certificate
/// at `crank_angle_rad` under `mode`.
///
/// **Normative honesty refusals:**
/// - REFUSES with [`GenevaRefusal::NonzeroClearanceRefusesFormClosure`] whenever `crescent_clearance_m > 0`!
/// - REFUSES with [`GenevaRefusal::TransitionSingularity`] if crank is engaged or inside transition guard!
/// - REFUSES with [`GenevaRefusal::DegenerateBoundaryMode`] if only one-sided contact is active!
pub fn certify_ideal_form_closure(
    spec: &GenevaSpec,
    crank_angle_rad: f64,
    mode: ActiveBoundaryMode,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<IdealFormClosureCertificate, GenevaRefusal> {
    if cancelled() {
        return Err(GenevaRefusal::Kinematics(KinematicsError::Cancelled));
    }
    let geom = spec.ideal_geometry()?;
    if spec.crescent_clearance_m > 0.0 {
        return Err(GenevaRefusal::NonzeroClearanceRefusesFormClosure {
            crescent_clearance_m: spec.crescent_clearance_m,
        });
    }
    let alpha = crate::wrap_angle_pi(crank_angle_rad);
    let dist_trans = spec.transition_distance_rad(alpha)?;
    if alpha.abs() <= geom.half_engagement_angle_rad || dist_trans <= spec.transition_guard_rad {
        return Err(GenevaRefusal::TransitionSingularity {
            crank_angle_rad: alpha,
            distance_to_transition_rad: dist_trans,
            guard_rad: spec.transition_guard_rad,
        });
    }
    if mode == ActiveBoundaryMode::OneSidedDegenerate {
        return Err(GenevaRefusal::DegenerateBoundaryMode(
            "one-sided crescent contact leaves an unblocked half-ray in the feasible twist cone",
        ));
    }

    // 1. Farkas / conic duality witness in outward-rounded `fs_ivl::Interval` arithmetic:
    //    Moment arm at contact angle `phi` is `tau_z(phi) = -C * sin(phi)`.
    //    Contact 1 (`-psi_c`): tau_1 = +C * sin(psi_c) > 0 (blocks -omega_z).
    //    Contact 2 (`+psi_c`): tau_2 = -C * sin(psi_c) < 0 (blocks +omega_z).
    let c_ivl = Interval::new(
        det::next_down(geom.center_distance_m),
        det::next_up(geom.center_distance_m),
    );
    let s_psi = det::sin(spec.crescent_half_angle_rad);
    let s_ivl = Interval::new(
        det::next_down(s_psi).max(0.0),
        det::next_up(s_psi),
    );
    let tau_pos_lo = det::next_down(c_ivl.lo() * s_ivl.lo());
    let tau_pos_hi = det::next_up(c_ivl.hi() * s_ivl.hi());
    if tau_pos_lo <= 0.0 {
        return Err(GenevaRefusal::DegenerateBoundaryMode(
            "crescent contact moment arm is not strictly bounded away from zero",
        ));
    }
    let tau_1 = Interval::new(tau_pos_lo, tau_pos_hi);
    let tau_2 = Interval::new(-tau_pos_hi, -tau_pos_lo);

    // Strictly positive Farkas dual vector y = [1.0, 1.0]:
    // y_1 * tau_1 + y_2 * tau_2 encloses 0.0, AND tau_1.lo() > 0, tau_2.hi() < 0
    // => {omega_z : tau_1 * omega_z >= 0, tau_2 * omega_z >= 0} = {0}!
    let bal_lo = det::next_down(tau_1.lo() + tau_2.lo());
    let bal_hi = det::next_up(tau_1.hi() + tau_2.hi());
    let balance = Interval::new(bal_lo, bal_hi);
    if !(balance.lo() <= 0.0 && balance.hi() >= 0.0) {
        return Err(GenevaRefusal::DegenerateBoundaryMode(
            "Farkas conic duality enclosure failed to bracket zero",
        ));
    }

    // 2. Whitened spectral margin `lambda_{m+1}(N_V)` (`m = 0`) via `rigidity::analyze_tangent_rigidity`:
    //    Build the active zero-clearance locked wheel graph: grounded frame + wheel hub revolute
    //    (5 constraints) + active crescent boundary lock modeled as a second non-coaxial bilateral
    //    constraint at the crescent contact point `(r_lock cos psi, r_lock sin psi)` locking `omega_z`!
    let c = geom.center_distance_m;
    let r_l = spec.locking_disk_radius_m;
    let cx = r_l * det::cos(spec.crescent_half_angle_rad);
    let cy = r_l * det::sin(spec.crescent_half_angle_rad);
    let locked_graph = ConfigurationConstraintGraph {
        frame: KinematicsFrameSpec::default(),
        bodies: vec![
            BodyNode {
                id: "ground".into(),
                grounded: true,
                pose: Se3::identity(),
            },
            BodyNode {
                id: "geneva_wheel".into(),
                grounded: false,
                pose: Se3::from_parts(So3::identity(), Vec3::new(c, 0.0, 0.0))
                    .map_err(KinematicsError::from)?,
            },
        ],
        joints: vec![
            JointSpec {
                id: "wheel_hub".into(),
                body_i: "ground".into(),
                body_j: "geneva_wheel".into(),
                frame_i: Se3::from_parts(So3::identity(), Vec3::new(c, 0.0, 0.0))
                    .map_err(KinematicsError::from)?,
                frame_j: Se3::identity(),
                kind: JointKind::Revolute,
            },
            // Active bilateral crescent-flank boundary mode at contact point Q(+psi_c):
            // Constraining wheel contact point Q in radial normal direction via spherical/pin-in-slot
            // active normal constraint (PinInSlot aligned along tangent blocks normal motion!).
            JointSpec {
                id: "crescent_lock_pos".into(),
                body_i: "ground".into(),
                body_j: "geneva_wheel".into(),
                frame_i: Se3::from_parts(
                    So3::exp(fs_ga::So3Tangent::new(Vec3::new(
                        0.0,
                        0.0,
                        spec.crescent_half_angle_rad + FRAC_PI_2,
                    )))
                    .map_err(KinematicsError::from)?,
                    Vec3::new(cx, cy, 0.0),
                )
                .map_err(KinematicsError::from)?,
                frame_j: Se3::from_parts(
                    So3::exp(fs_ga::So3Tangent::new(Vec3::new(
                        0.0,
                        0.0,
                        spec.crescent_half_angle_rad + FRAC_PI_2,
                    )))
                    .map_err(KinematicsError::from)?,
                    Vec3::new(cx - c, cy, 0.0),
                )
                .map_err(KinematicsError::from)?,
                kind: JointKind::PinInSlot {
                    slot_min_m: -0.05,
                    slot_max_m: 0.05,
                },
            },
        ],
    };

    let conv = SpectralHealthConvention::standard(c)?;
    let rig = analyze_tangent_rigidity(&locked_graph, &conv, None, cancelled)?;
    if rig.mobility_disposition != (RankDisposition::Certified { dimension: 0 }) {
        return Err(GenevaRefusal::DegenerateBoundaryMode(
            "active locked-wheel Jacobian failed certified m=0 tangent rigidity check",
        ));
    }
    let Some(margin_enc) = rig.health_margin_lambda else {
        return Err(GenevaRefusal::DegenerateBoundaryMode(
            "missing certified lambda_1(N_V) spectral margin",
        ));
    };
    let gamma_lo = det::next_down(det::sqrt(margin_enc.interval.lo().max(0.0))).max(0.0);
    if gamma_lo <= 0.0 {
        return Err(GenevaRefusal::DegenerateBoundaryMode(
            "non-positive spectral margin lower bound",
        ));
    }

    Ok(IdealFormClosureCertificate {
        certified_zero_clearance_m: 0.0,
        crank_angle_rad: alpha,
        contact_moment_arm_intervals_m: [tau_1, tau_2],
        farkas_dual_witness: [1.0, 1.0],
        farkas_balance_enclosure: balance,
        whitened_spectral_margin_lambda: margin_enc.interval,
        spectral_margin_gamma_lower: gamma_lo,
        transition_margin_rad: dist_trans,
        ideal_zero_clearance_only: true,
    })
}

/// Exact nonlinear signed crescent penetration function `F(db; C, r_lock, c_eff, psi)`:
/// returns `||P_disk(psi) - O_1'(db)|| - (r_lock + c_eff)` (`<= 0` while admissible, `> 0` on penetration!).
#[must_use]
pub fn exact_crescent_contact_residual(
    delta_beta_rad: f64,
    center_distance_m: f64,
    locking_disk_radius_m: f64,
    effective_clearance_m: f64,
    crescent_half_angle_rad: f64,
) -> f64 {
    let px = locking_disk_radius_m * det::cos(crescent_half_angle_rad);
    let py = locking_disk_radius_m * det::sin(crescent_half_angle_rad);
    let ox = center_distance_m * (1.0 - det::cos(delta_beta_rad));
    let oy = -center_distance_m * det::sin(delta_beta_rad);
    let dx = px - ox;
    let dy = py - oy;
    det::sqrt(dx * dx + dy * dy) - (locking_disk_radius_m + effective_clearance_m)
}

/// Certificate #2: Compute a global box-certified [`DwellRetentionCertificate`] over the ENTIRE
/// [`DwellUncertaintyBox`] (NOT corner sampling!), using outward-rounded interval enclosures and
/// monotonic exact nonlinear contact reachability!
pub fn certify_dwell_retention(
    spec: &GenevaSpec,
    crank_angle_rad: f64,
    uncertainty_box: &DwellUncertaintyBox,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<DwellRetentionCertificate, GenevaRefusal> {
    if cancelled() {
        return Err(GenevaRefusal::Kinematics(KinematicsError::Cancelled));
    }
    let geom = spec.ideal_geometry()?;
    let b = uncertainty_box;
    if !b.crescent_clearance_m.lo().is_finite()
        || !b.crescent_clearance_m.hi().is_finite()
        || b.crescent_clearance_m.lo() < 0.0
        || !b.wear_growth_m.lo().is_finite()
        || !b.wear_growth_m.hi().is_finite()
        || b.wear_growth_m.lo() < 0.0
        || !b.elastic_compliance_m_per_n.lo().is_finite()
        || !b.elastic_compliance_m_per_n.hi().is_finite()
        || b.elastic_compliance_m_per_n.lo() < 0.0
        || !b.disturbance_torque_nm.lo().is_finite()
        || !b.disturbance_torque_nm.hi().is_finite()
        || !b.disturbance_impulse_nms.lo().is_finite()
        || !b.disturbance_impulse_nms.hi().is_finite()
        || b.disturbance_impulse_nms.lo() < 0.0
        || !b.impact_duration_s.is_finite()
        || b.impact_duration_s <= 0.0
        || !b.friction_coeff.lo().is_finite()
        || !b.friction_coeff.hi().is_finite()
        || b.friction_coeff.lo() < 0.0
        || !b.active_arc_half_angle_rad.lo().is_finite()
        || !b.active_arc_half_angle_rad.hi().is_finite()
        || b.active_arc_half_angle_rad.lo() <= 0.0
        || b.active_arc_half_angle_rad.hi() >= FRAC_PI_2
    {
        return Err(GenevaRefusal::InvalidSpec("invalid DwellUncertaintyBox"));
    }

    let alpha = crate::wrap_angle_pi(crank_angle_rad);
    let dist_trans = spec.transition_distance_rad(alpha)?;
    if alpha.abs() <= geom.half_engagement_angle_rad || dist_trans <= spec.transition_guard_rad {
        return Err(GenevaRefusal::TransitionSingularity {
            crank_angle_rad: alpha,
            distance_to_transition_rad: dist_trans,
            guard_rad: spec.transition_guard_rad,
        });
    }

    // Global worst-case monotonic enclosure over ALL variables in the full uncertainty box:
    // 1. Minimum active contact moment arm: arm_min = C * sin(psi_min) (outward-rounded down).
    let psi_min = b.active_arc_half_angle_rad.lo();
    let arm_min = det::next_down(geom.center_distance_m * det::sin(psi_min)).max(1.0e-12);

    // 2. Worst-case disturbance torque magnitude over the box:
    //    T_max = max(|T_lo|, |T_hi|) + J_max / dt_imp (outward-rounded up).
    let t_static_max = b
        .disturbance_torque_nm
        .lo()
        .abs()
        .max(b.disturbance_torque_nm.hi().abs());
    let t_imp_max = det::next_up(b.disturbance_impulse_nms.hi() / b.impact_duration_s);
    let t_total_max = det::next_up(t_static_max + t_imp_max);

    // 3. Peak contact normal force upper bound F_n_max = T_total_max / arm_min (conservative:
    //    ignoring helpful friction when upper-bounding contact deflection & play!).
    let f_n_max = det::next_up(t_total_max / arm_min);

    // 4. Conservative minimum friction holding torque:
    let min_fric_hold =
        det::next_down(b.friction_coeff.lo() * f_n_max * spec.locking_disk_radius_m).max(0.0);

    // 5. Global upper bound on effective radial clearance over the full box:
    //    c_eff_max = c_clear_max + wear_max + compliance_max * F_n_max (all outward-rounded up!).
    let elastic_max = det::next_up(b.elastic_compliance_m_per_n.hi() * f_n_max);
    let c_eff_max = det::next_up(
        det::next_up(b.crescent_clearance_m.hi() + b.wear_growth_m.hi()) + elastic_max,
    );

    // 6. Solve exact nonlinear contact boundary `exact_crescent_contact_residual(db, C, r_lock, c_eff_max, psi_min) = 0`
    //    over `[0, escape_cap]` by bisection, taking the outward-rounded UPPER bracket `db_hi`!
    //    Monotonicity proof: for `db in [0, psi_min]` and `psi in [psi_min, psi_max]`,
    //    `d(F)/d(c_eff) = -1 < 0` and `d(F)/d(psi) > 0` for `db > 0`, so `(c_eff_max, psi_min)`
    //    strictly dominates EVERY point in the entire uncertainty box!
    let escape_limit = psi_min.min(geom.half_index_angle_rad);
    let f_at_escape = exact_crescent_contact_residual(
        escape_limit,
        geom.center_distance_m,
        spec.locking_disk_radius_m,
        c_eff_max,
        psi_min,
    );

    let (play_upper, nonescape) = if c_eff_max == 0.0 {
        (0.0, true)
    } else if f_at_escape <= 0.0 {
        // Even at the crescent tip `escape_limit`, contact does NOT stop the wheel -> ESCAPE!
        (det::next_up(escape_limit), false)
    } else {
        let mut lo = 0.0_f64;
        let mut hi = escape_limit;
        for _ in 0..80 {
            if cancelled() {
                return Err(GenevaRefusal::Kinematics(KinematicsError::Cancelled));
            }
            let mid = 0.5 * (lo + hi);
            let fmid = exact_crescent_contact_residual(
                mid,
                geom.center_distance_m,
                spec.locking_disk_radius_m,
                c_eff_max,
                psi_min,
            );
            if fmid <= 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
            if hi - lo <= 1.0e-14 {
                break;
            }
        }
        // Outward-round slightly upward to enclose IEEE evaluation error of F:
        let db_upper = det::next_up(hi * (1.0 + 1.0e-12) + 1.0e-14);
        let safe = db_upper < escape_limit;
        (db_upper, safe)
    };

    let play_set = Interval::new(-play_upper, play_upper);
    let nonescape_margin = escape_limit - play_upper;

    Ok(DwellRetentionCertificate {
        crank_angle_rad: alpha,
        play_set,
        nonescape,
        boundary_mode_margins: BoundaryModeMargins {
            min_moment_arm_m: arm_min,
            max_effective_clearance_m: c_eff_max,
            peak_contact_normal_force_n: f_n_max,
            min_friction_holding_torque_nm: min_fric_hold,
            nonescape_angle_margin_rad: nonescape_margin,
            transition_margin_rad: dist_trans,
        },
        nonzero_play_measured: play_upper > 0.0,
        ideal_form_closure_claimed: false,
    })
}

/// Check whether a sampled wheel angle `delta_beta_rad` is geometrically admissible (non-penetrating)
/// at a specific realization `(clearance_m, wear_m, compliance_deflection_m, psi_rad)` inside the box.
#[must_use]
pub fn is_sampled_dwell_angle_admissible(
    spec: &GenevaSpec,
    delta_beta_rad: f64,
    clearance_m: f64,
    wear_m: f64,
    elastic_deflection_m: f64,
    psi_rad: f64,
) -> bool {
    let Ok(geom) = spec.ideal_geometry() else {
        return false;
    };
    let c_eff = clearance_m + wear_m + elastic_deflection_m;
    // Check BOTH `+psi` (stops `+db`) and `-psi` (stops `-db`):
    let r_pos = exact_crescent_contact_residual(
        delta_beta_rad,
        geom.center_distance_m,
        spec.locking_disk_radius_m,
        c_eff,
        psi_rad,
    );
    let r_neg = exact_crescent_contact_residual(
        -delta_beta_rad,
        geom.center_distance_m,
        spec.locking_disk_radius_m,
        c_eff,
        psi_rad,
    );
    r_pos <= 0.0 && r_neg <= 0.0
}

/// Convert crank angle `alpha` into `[0, 2*pi)` for periodic dwell/index sweeps.
#[must_use]
pub fn wrap_crank_tau(alpha_rad: f64) -> f64 {
    alpha_rad.rem_euclid(TAU)
}
