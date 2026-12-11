//! First-principles electromechanical drivetrain and gearbox models for realistic
//! humanoid and industrial robotics actuators (harmonic / strain-wave drives,
//! quasi-direct-drive planetary gearboxes, planetary roller & ball screws with
//! triangle-law crank-slider linkages, cycloidal reducers, and series-elastic /
//! Capstan-wrap tendon drives).
//!
//! # Physics Modeled
//!
//! Every [`DrivetrainSpec`] couples a rotor-side PMSM/BLDC electrical-thermal
//! actuator ([`PmsmMotorParams`]) to a compliant, lossy mechanical transmission
//! ([`TransmissionKind`]) in a retry-pure two-inertia state ([`DrivetrainState`]):
//!
//! 1. **Harmonic / strain-wave drives** (`TransmissionKind::HarmonicDrive`,
//!    Harmonic Drive AG CSF/SHD & Tesla Optimus rotary actuator class):
//!    - 3-stage catalog piecewise or nonlinear cubic flexspline torsional compliance
//!      ([`ComplianceLaw`]),
//!    - twice-per-motor-revolution (`2 * theta_m`) and higher-order **kinematic
//!      transmission error (KTE)** with virtual-work-consistent motor reflection
//!      `g(theta_m) = 1/N + d(KTE)/d(theta_m)`,
//!    - rate-independent **Dahl structural flexspline hysteresis** (exact passive
//!      exponential update with stored elastic energy `0.5 * sigma_h * z_h²`),
//!    - asymmetric forward vs. back-driving efficiency, Stribeck + temperature-dependent
//!      grease viscous drag, and ratcheting overload clipping.
//! 2. **Quasi-direct-drive (QDD) planetary gearboxes** (`TransmissionKind::PlanetaryQdd`,
//!    Unitree G1 / H1 / Go2 actuator class):
//!    - low gear ratios (`N = 5..12`), high bidirectional efficiency & low backdrive drag,
//!    - true **backlash deadzone** (`|delta| <= backlash_half_rad`) with smooth tooth
//!      re-engagement, gear-mesh ripple, cogging torque, and 48 V–class PMSM
//!      voltage-limited torque-speed envelope + thermal derating.
//! 3. **Planetary roller screws & ball screws** (`TransmissionKind::RollerOrBallScrew`,
//!    Tesla Optimus linear hip/knee/ankle/torso/forearm actuator class):
//!    - first-principles screw mechanics from lead pitch `l`, pitch diameter `d_m`, and
//!      thread friction `mu` (`eta_fwd = tan(alpha) / tan(alpha + phi)`,
//!      `eta_back = max(0, tan(alpha - phi) / tan(alpha))`, automatically self-locking
//!      when `tan(alpha) <= mu`),
//!    - nut preload drag, axial nut compliance, and optional **triangle-law crank-slider
//!      linkage kinematics** ([`LinkageKinematics::TriangleCrank`]) producing exact
//!      configuration-dependent moment arm `r(q) = dL/dq` and reflected inertia `∝ r(q)²`.
//! 4. **Cycloidal reducers** (`TransmissionKind::CycloidalDrive`):
//!    - Hertzian cubic pin-roller compliance, eccentric-cam kinematic ripple, tight
//!      backlash, asymmetric efficiency, and high shock-load rating.
//! 5. **Series elastic & dexterous-hand tendon drives**
//!    (`TransmissionKind::SeriesElasticTendon`):
//!    - pre-stage reduction + pulley drum, series compliance, optional pull-only
//!      unilateral cable slack, and exact Capstan wrap attenuation `exp(-mu * theta_wrap)`.
//!
//! # Safety & Determinism
//!
//! - `#![forbid(unsafe_code)]`.
//! - Zero `.mul_add` / FMA; all transcendentals route through `fs_math::det`.
//! - Zero `HashMap` / `HashSet` / heap allocations during stepping; `Copy` state for
//!   0-ULP checkpointing and retry purity.

#![forbid(unsafe_code)]

use core::f64::consts::{PI, TAU};

use fs_math::det;

use crate::ControlError;
use crate::dcmotor::{COPPER_ALPHA_PER_K, KELVIN_AT_20C, KELVIN_AT_25C};

/// Maximum number of Fourier modes in a kinematic transmission error (KTE) model.
pub const MAX_KTE_HARMONICS: usize = 4;

/// Maximum number of cogging torque harmonics on the motor rotor.
pub const MAX_COGGING_HARMONICS: usize = 2;

/// Default maximum internal stability substeps per outer `step` call.
pub const DEFAULT_MAX_DRIVETRAIN_SUBSTEPS: usize = 64;

/// Floor for velocity/power regularization in Stribeck and power-flow transitions.
const MIN_REG_EPS: f64 = 1.0e-12;

/// One Fourier harmonic of kinematic transmission error (KTE):
/// `amplitude * sin(order * theta_m + phase_rad)` in output units (`[rad]` or `[m]`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KteHarmonic {
    /// Spatial harmonic order per motor shaft radian (e.g. `2.0` for twice-per-motor-rev
    /// wave-generator ripple in a harmonic drive). Must be finite and `>= 0`.
    pub order: f64,
    /// Peak output-side angular (`[rad]`) or linear (`[m]`) error amplitude (`>= 0`).
    pub amplitude: f64,
    /// Initial phase `[rad]`.
    pub phase_rad: f64,
}

/// One spatial harmonic of rotor cogging torque:
/// `amplitude_nm * sin(order * theta_m + phase_rad)` (`[N·m]` on motor shaft).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CoggingHarmonic {
    /// Cycles per mechanical motor revolution (typically `lcm(slots, poles)`). Must be `>= 0`.
    pub order: f64,
    /// Peak cogging torque on motor shaft `[N·m]` (`>= 0`).
    pub amplitude_nm: f64,
    /// Phase offset `[rad]`.
    pub phase_rad: f64,
}

/// Nonlinear elastic compliance curve mapping engaged transmission deflection `delta_e`
/// (`[rad]` or `[m]`) to restoring effort (`[N·m]` or `[N]`), strictly monotone with
/// exact nonnegative stored elastic energy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ComplianceLaw {
    /// Progressive cubic law `F(d) = k1 * d + k3 * d³` (Taghirad–Belanger harmonic-drive
    /// and Hertzian cycloidal compliance). Requires `k1 > 0`, `k3 >= 0`.
    Cubic {
        /// Linear stiffness at zero load `[N·m/rad]` or `[N/m]` (`> 0`).
        k1: f64,
        /// Cubic stiffening coefficient `[N·m/rad³]` or `[N/m³]` (`>= 0`).
        k3: f64,
    },
    /// Harmonic Drive AG catalog three-segment piecewise torsional stiffness curve:
    /// slope `k1` for `|d| <= theta1`, `k2` for `theta1 < |d| <= theta2`, and `k3`
    /// for `|d| > theta2`. Requires `k1, k2, k3 > 0` and `0 < theta1 < theta2`.
    PiecewiseThreeStage {
        /// Low-torque stiffness `K1` `[N·m/rad]` (`> 0`).
        k1: f64,
        /// Mid-torque stiffness `K2` `[N·m/rad]` (`> 0`).
        k2: f64,
        /// High-torque stiffness `K3` `[N·m/rad]` (`> 0`).
        k3: f64,
        /// First breakaway deflection `theta_1` `[rad]` (`> 0`).
        theta1: f64,
        /// Second breakaway deflection `theta_2` `[rad]` (`> theta1`).
        theta2: f64,
    },
}

impl ComplianceLaw {
    /// Validate stiffness and breakpoint parameters.
    pub fn validate(&self) -> Result<(), ControlError> {
        match *self {
            Self::Cubic { k1, k3 } => {
                if !(k1.is_finite() && k1 > 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "compliance k1 must be finite and > 0",
                    });
                }
                if !(k3.is_finite() && k3 >= 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "compliance k3 must be finite and >= 0",
                    });
                }
                Ok(())
            }
            Self::PiecewiseThreeStage {
                k1,
                k2,
                k3,
                theta1,
                theta2,
            } => {
                if !(k1.is_finite() && k1 > 0.0 && k2.is_finite() && k2 > 0.0 && k3.is_finite() && k3 > 0.0)
                {
                    return Err(ControlError::InvalidParameter {
                        what: "piecewise compliance k1, k2, k3 must be finite and > 0",
                    });
                }
                if !(theta1.is_finite() && theta1 > 0.0 && theta2.is_finite() && theta2 > theta1) {
                    return Err(ControlError::InvalidParameter {
                        what: "piecewise compliance requires 0 < theta1 < theta2",
                    });
                }
                Ok(())
            }
        }
    }

    /// Evaluate `(force_or_torque, tangent_stiffness, stored_energy_j)` at engaged deflection `d`.
    #[must_use]
    pub fn eval(&self, d: f64) -> (f64, f64, f64) {
        match *self {
            Self::Cubic { k1, k3 } => {
                let d2 = d * d;
                let f = k1 * d + k3 * d2 * d;
                let k = k1 + 3.0 * k3 * d2;
                let u = 0.5 * k1 * d2 + 0.25 * k3 * d2 * d2;
                (f, k, u)
            }
            Self::PiecewiseThreeStage {
                k1,
                k2,
                k3,
                theta1,
                theta2,
            } => {
                let s = if d < 0.0 { -1.0 } else { 1.0 };
                let u = d.abs();
                if u <= theta1 {
                    (s * k1 * u, k1, 0.5 * k1 * u * u)
                } else if u <= theta2 {
                    let f1 = k1 * theta1;
                    let du = u - theta1;
                    let f = f1 + k2 * du;
                    let e = 0.5 * k1 * theta1 * theta1 + f1 * du + 0.5 * k2 * du * du;
                    (s * f, k2, e)
                } else {
                    let f1 = k1 * theta1;
                    let d12 = theta2 - theta1;
                    let f2 = f1 + k2 * d12;
                    let e2 = 0.5 * k1 * theta1 * theta1 + f1 * d12 + 0.5 * k2 * d12 * d12;
                    let du = u - theta2;
                    let f = f2 + k3 * du;
                    let e = e2 + f2 * du + 0.5 * k3 * du * du;
                    (s * f, k3, e)
                }
            }
        }
    }

    /// Reference low-deflection linear stiffness.
    #[must_use]
    pub fn base_stiffness(&self) -> f64 {
        match *self {
            Self::Cubic { k1, .. } | Self::PiecewiseThreeStage { k1, .. } => k1,
        }
    }
}

/// Kinematic mapping between the joint coordinate `q_out` and the linear actuator coordinate.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum LinkageKinematics {
    /// Direct 1:1 coupling (`x_act = q_out`, moment arm `r = 1.0`).
    #[default]
    Direct,
    /// Exact triangle-law crank-slider linkage connecting a linear screw actuator across a
    /// revolute joint (e.g. Tesla Optimus knee, hip pitch/roll, ankle, and elbow linkages):
    ///
    /// `psi = sign * q_out + neutral_angle_rad`
    /// `L(q) = sqrt(a² + b² - 2 a b cos(psi))`
    /// `x_act = L(q) - L(0)`
    /// `r(q) = dL/dq = sign * a * b * sin(psi) / L(q)`
    TriangleCrank {
        /// Distance `a` from joint pivot to chassis anchor pin `[m]` (`> 0`).
        pivot_to_base_m: f64,
        /// Lever arm `b` from joint pivot to clevis pin on moving link `[m]` (`> 0`).
        pivot_to_clevis_m: f64,
        /// Included triangle angle `theta_0` at `q_out = 0` `[rad]`, strictly in `(0, pi)`.
        neutral_angle_rad: f64,
        /// Direction sign (`+1.0` or `-1.0`) mapping `+q_out` to increasing/decreasing `psi`.
        sign: f64,
    },
}

impl LinkageKinematics {
    /// Validate linkage geometry.
    pub fn validate(&self) -> Result<(), ControlError> {
        match *self {
            Self::Direct => Ok(()),
            Self::TriangleCrank {
                pivot_to_base_m: a,
                pivot_to_clevis_m: b,
                neutral_angle_rad: th0,
                sign,
            } => {
                if !(a.is_finite() && a > 0.0 && b.is_finite() && b > 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "triangle crank lever lengths must be finite and > 0",
                    });
                }
                if !(th0.is_finite() && th0 > 1.0e-4 && th0 < PI - 1.0e-4) {
                    return Err(ControlError::InvalidParameter {
                        what: "triangle crank neutral_angle_rad must lie strictly in (0, pi)",
                    });
                }
                if sign != 1.0 && sign != -1.0 {
                    return Err(ControlError::InvalidParameter {
                        what: "triangle crank sign must be +1.0 or -1.0",
                    });
                }
                Ok(())
            }
        }
    }

    /// Evaluate `(x_act, moment_arm_r, d_moment_arm_dq)` at joint position `q_out`.
    pub fn eval(&self, q_out: f64) -> Result<(f64, f64, f64), ControlError> {
        if !q_out.is_finite() {
            return Err(ControlError::InvalidSample {
                what: "q_out must be finite",
            });
        }
        match *self {
            Self::Direct => Ok((q_out, 1.0, 0.0)),
            Self::TriangleCrank {
                pivot_to_base_m: a,
                pivot_to_clevis_m: b,
                neutral_angle_rad: th0,
                sign,
            } => {
                let ab = a * b;
                let a2_b2 = a * a + b * b;
                let l0_sq = a2_b2 - 2.0 * ab * det::cos(th0);
                if !(l0_sq.is_finite() && l0_sq > 1.0e-12) {
                    return Err(ControlError::NumericalRange {
                        what: "degenerate triangle crank neutral length",
                    });
                }
                let l0 = det::sqrt(l0_sq);
                let psi = sign * q_out + th0;
                let c = det::cos(psi);
                let s = det::sin(psi);
                let l_sq = a2_b2 - 2.0 * ab * c;
                if !(l_sq.is_finite() && l_sq > 1.0e-12) {
                    return Err(ControlError::NumericalRange {
                        what: "triangle crank reached singular zero-length pin overlap",
                    });
                }
                let l = det::sqrt(l_sq);
                let r = sign * ab * s / l;
                let dr_dq = (ab * c - r * r) / l;
                Ok((l - l0, r, dr_dq))
            }
        }
    }
}

/// Mechanical transmission architecture attached to the motor shaft.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TransmissionKind {
    /// Harmonic / strain-wave gear (e.g. Harmonic Drive AG CSF/SHD, Tesla Optimus
    /// rotary shoulder/elbow/wrist/waist actuators): nonlinear progressive flexspline
    /// compliance, Dahl structural hysteresis, wave-generator KTE ripple, asymmetric
    /// forward/backdrive efficiency, and ratcheting peak torque guard.
    HarmonicDrive {
        /// Gear reduction ratio `N` (typically `50..160`, must be `>= 1.0`).
        ratio: f64,
        /// Output-side flexspline torsional compliance law.
        compliance: ComplianceLaw,
        /// Flexspline structural viscous damping `[N·m·s/rad]` (`>= 0`).
        structural_damping: f64,
        /// Dahl structural hysteresis stiffness `sigma_h` `[N·m/rad]` (`0` disables hysteresis).
        hysteresis_stiffness: f64,
        /// Dahl structural hysteresis saturation torque `tau_h` `[N·m]` (`> 0` if `sigma_h > 0`).
        hysteresis_torque: f64,
        /// Kinematic transmission error (KTE) Fourier harmonics (output `[rad]`).
        kte: [KteHarmonic; MAX_KTE_HARMONICS],
        /// Active count in `kte[..kte_count]` (`0..=MAX_KTE_HARMONICS`).
        kte_count: usize,
        /// Forward driving efficiency `eta_fwd` in `(0, 1]`.
        efficiency_fwd: f64,
        /// Back-driving efficiency `eta_back` in `[0, 1]` (`0` = self-locking).
        efficiency_back: f64,
        /// Optional flexspline tooth-ratcheting overload torque `[N·m]` (`> 0`).
        ratcheting_torque_nm: Option<f64>,
    },
    /// Quasi-direct-drive (QDD) low-ratio planetary gearbox (e.g. Unitree G1 / H1 / Go2
    /// hip, knee, ankle, shoulder actuators): low ratio, high bidirectional efficiency,
    /// true tooth backlash deadzone, and subtle gear-mesh torque ripple.
    PlanetaryQdd {
        /// Planetary reduction ratio `N` (typically `5..12`, must be `>= 1.0`).
        ratio: f64,
        /// Output-side tooth-mesh torsional compliance law.
        compliance: ComplianceLaw,
        /// Mesh contact damping `[N·m·s/rad]` (`>= 0`).
        structural_damping: f64,
        /// Half-width of output-side angular backlash deadzone `[rad]` (`>= 0`).
        backlash_half_rad: f64,
        /// Forward driving efficiency `eta_fwd` in `(0, 1]`.
        efficiency_fwd: f64,
        /// Back-driving efficiency `eta_back` in `[0, 1]`.
        efficiency_back: f64,
        /// Gear-mesh spatial order per motor radian (typically sun-gear tooth count, `>= 0`).
        mesh_ripple_order: f64,
        /// Fractional mesh-stiffness ripple amplitude in `[0, 0.25]`.
        mesh_ripple_fraction: f64,
        /// Optional peak mechanical gear-tooth torque limit `[N·m]` (`> 0`).
        peak_torque_nm: Option<f64>,
    },
    /// Planetary roller screw, ball screw, or trapezoidal lead screw linear actuator
    /// (e.g. Tesla Optimus linear hip/knee/ankle/torso/forearm actuators), optionally
    /// coupled to a revolute joint through a triangle-law crank-slider linkage.
    RollerOrBallScrew {
        /// Screw lead pitch `l` `[m/rev]` (`> 0`; linear ratio `N = 2*pi / l` `[rad/m]`).
        lead_m_per_rev: f64,
        /// Screw pitch diameter `d_m` `[m]` (`> 0`, sets lead angle `tan(alpha) = l / (pi * d_m)`).
        pitch_diameter_m: f64,
        /// Effective rolling/sliding thread friction coefficient `mu` (`>= 0`; typical
        /// `0.005..0.025` for ball/roller screws, `0.10..0.20` for self-locking lead screws).
        thread_friction_mu: f64,
        /// Internal nut preload force `[N]` (`>= 0`, adds baseline preload drag to eliminate backlash).
        preload_force_n: f64,
        /// Axial nut + screw + clevis stiffness `[N/m]` (`> 0`).
        axial_stiffness_n_per_m: f64,
        /// Axial structural damping `[N·s/m]` (`>= 0`).
        axial_damping_ns_per_m: f64,
        /// Half-width of axial backlash deadzone `[m]` (`0` for preloaded roller screws).
        axial_backlash_half_m: f64,
        /// Direct prismatic or triangle-law crank-slider linkage to a revolute joint.
        linkage: LinkageKinematics,
        /// Optional peak structural axial load limit `[N]` (`> 0`).
        peak_force_n: Option<f64>,
    },
    /// Cycloidal reducer (heavy humanoid legs & industrial robots): Hertzian cubic
    /// pin-roller compliance, eccentric-cam ripple, tight backlash, high shock rating.
    CycloidalDrive {
        /// Reduction ratio `N` (cycloidal lobe count, `>= 1.0`).
        ratio: f64,
        /// Pin-roller torsional compliance law.
        compliance: ComplianceLaw,
        /// Structural viscous damping `[N·m·s/rad]` (`>= 0`).
        structural_damping: f64,
        /// Half-width of output-side backlash deadzone `[rad]` (`>= 0`).
        backlash_half_rad: f64,
        /// Eccentric-cam kinematic ripple harmonics (output `[rad]`).
        kte: [KteHarmonic; MAX_KTE_HARMONICS],
        /// Active count in `kte[..kte_count]`.
        kte_count: usize,
        /// Forward driving efficiency `eta_fwd` in `(0, 1]`.
        efficiency_fwd: f64,
        /// Back-driving efficiency `eta_back` in `[0, 1]`.
        efficiency_back: f64,
        /// Optional shock overload torque clip `[N·m]` (`> 0`).
        shock_torque_nm: Option<f64>,
    },
    /// Series elastic actuator (SEA) or dexterous-hand tendon/cable drive (e.g. Optimus
    /// hand finger actuators): pre-stage reducer + drum pulley + compliant element with
    /// optional unilateral pull-only slack and Capstan pulley wrap attenuation.
    SeriesElasticTendon {
        /// Pre-stage gearbox/worm reduction ratio `N_pre` (`>= 1.0`).
        pre_ratio: f64,
        /// Drum / output pulley radius `r_p` `[m]` (`> 0`; `1.0` for rotary SEA torque spring).
        pulley_radius_m: f64,
        /// Output-side series elastic stiffness `[N·m/rad]` or `[N/m]` (`> 0`).
        spring_stiffness: f64,
        /// Series elastic damping `[N·m·s/rad]` or `[N·s/m]` (`>= 0`).
        spring_damping: f64,
        /// When `true`, behaves as a unilateral pull-only cable (`force = 0` when slack `delta <= 0`).
        tension_only: bool,
        /// Capstan pulley friction coefficient `mu_cap` (`>= 0`; `0` disables wrap attenuation).
        capstan_mu: f64,
        /// Total tendon wrap angle around guide pulleys `[rad]` (`>= 0`).
        capstan_wrap_rad: f64,
        /// Pre-stage forward driving efficiency `eta_fwd` in `(0, 1]`.
        efficiency_fwd: f64,
        /// Pre-stage back-driving efficiency `eta_back` in `[0, 1]` (`0` = self-locking worm).
        efficiency_back: f64,
        /// Optional maximum cable tension / SEA torque limit (`> 0`).
        max_tension_n: Option<f64>,
    },
}

/// Motor-shaft no-load friction, Stribeck breakaway, and temperature-dependent grease
/// viscosity parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotorFrictionParams {
    /// Motor-side Coulomb sliding friction `[N·m]` (`>= 0`).
    pub coulomb_nm: f64,
    /// Motor-side static breakaway friction `[N·m]` (`>= coulomb_nm`).
    pub static_nm: f64,
    /// Stribeck characteristic velocity `[rad/s]` (`> 0` when `static_nm > coulomb_nm`).
    pub stribeck_vel_rad_s: f64,
    /// Motor-side viscous damping at `t_ref_k` `[N·m·s/rad]` (`>= 0`).
    pub viscous_nms_rad: f64,
    /// Exponential grease viscosity sensitivity `beta` `[1/K]` (`>= 0`):
    /// `mu_grease(T) = exp(-beta * (T - t_ref_k))` clamped to `[0.1, 10.0]`.
    pub grease_temp_beta_per_k: f64,
    /// Reference temperature for `viscous_nms_rad` `[K]` (`> 0`).
    pub t_ref_k: f64,
}

impl Default for MotorFrictionParams {
    fn default() -> Self {
        Self {
            coulomb_nm: 0.0,
            static_nm: 0.0,
            stribeck_vel_rad_s: 1.0,
            viscous_nms_rad: 0.0,
            grease_temp_beta_per_k: 0.0,
            t_ref_k: KELVIN_AT_25C,
        }
    }
}

impl MotorFrictionParams {
    /// Validate friction parameters.
    pub fn validate(&self) -> Result<(), ControlError> {
        if !(self.coulomb_nm.is_finite() && self.coulomb_nm >= 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "motor friction coulomb_nm must be finite and >= 0",
            });
        }
        if !(self.static_nm.is_finite() && self.static_nm >= self.coulomb_nm) {
            return Err(ControlError::InvalidParameter {
                what: "motor friction static_nm must be finite and >= coulomb_nm",
            });
        }
        if !(self.stribeck_vel_rad_s.is_finite() && self.stribeck_vel_rad_s > 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "motor friction stribeck_vel_rad_s must be finite and > 0",
            });
        }
        if !(self.viscous_nms_rad.is_finite() && self.viscous_nms_rad >= 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "motor friction viscous_nms_rad must be finite and >= 0",
            });
        }
        if !(self.grease_temp_beta_per_k.is_finite() && self.grease_temp_beta_per_k >= 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "motor friction grease_temp_beta_per_k must be finite and >= 0",
            });
        }
        if !(self.t_ref_k.is_finite() && self.t_ref_k > 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "motor friction t_ref_k must be finite and > 0",
            });
        }
        Ok(())
    }

    /// Evaluate grease viscosity multiplier `mu_grease(T)` in `[0.1, 10.0]`.
    #[must_use]
    pub fn grease_viscosity_scale(&self, temp_k: f64) -> f64 {
        if self.grease_temp_beta_per_k == 0.0 {
            return 1.0;
        }
        let arg = (-self.grease_temp_beta_per_k * (temp_k - self.t_ref_k)).clamp(-4.0, 4.0);
        det::exp(arg).clamp(0.1, 10.0)
    }

    /// Evaluate no-load Stribeck Coulomb torque magnitude at rotor speed `omega_m`.
    #[must_use]
    pub fn stribeck_torque(&self, omega_m: f64) -> f64 {
        let excess = self.static_nm - self.coulomb_nm;
        if excess <= 0.0 {
            return self.coulomb_nm;
        }
        let r = omega_m / self.stribeck_vel_rad_s;
        self.coulomb_nm + excess * det::exp(-(r * r))
    }
}

/// Frameless PMSM / BLDC electromagnetic, cogging, core-loss, and lumped thermal parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PmsmMotorParams {
    /// Motor rotor + wave-generator/sun-gear polar inertia `J_m` `[kg·m²]` (`> 0`).
    pub rotor_inertia_kg_m2: f64,
    /// Motor torque constant `K_t` `[N·m/A]` (`> 0`).
    pub torque_constant_nm_per_a: f64,
    /// Motor back-EMF constant `K_e` `[V·s/rad]` (`> 0`; equals `K_t` in SI for ideal PMSM).
    pub back_emf_v_s_per_rad: f64,
    /// Line-to-line / effective q-axis phase resistance `R_0` at `t_ref_k` `[Ohm]` (`> 0`).
    pub phase_resistance_ohm: f64,
    /// Effective q-axis inductance `L_q` `[H]` (`>= 0`, reduces high-speed voltage headroom).
    pub q_inductance_h: f64,
    /// Magnetic pole pairs `p` (`>= 1.0`, electrical speed `omega_e = p * omega_m`).
    pub pole_pairs: f64,
    /// Available DC bus voltage `V_bus` `[V]` (`> 0`).
    pub bus_voltage_v: f64,
    /// Peak short-duration q-axis current limit `I_peak` `[A]` (`> 0`).
    pub peak_current_a: f64,
    /// Continuous rated current `I_cont` `[A]` (`> 0`, `<= peak_current_a`).
    pub continuous_current_a: f64,
    /// Magnetic hysteresis core-loss drag torque `k_iron` `[N·m]` (`>= 0`).
    pub iron_loss_nm: f64,
    /// Eddy-current core-loss damping `k_eddy` `[N·m·s/rad]` (`>= 0`).
    pub eddy_loss_nms_rad: f64,
    /// Rotor cogging torque harmonics `[N·m]`.
    pub cogging: [CoggingHarmonic; MAX_COGGING_HARMONICS],
    /// Active count in `cogging[..cogging_count]`.
    pub cogging_count: usize,
    /// Winding copper resistance temperature coefficient `[1/K]` (`>= 0`).
    pub copper_alpha_per_k: f64,
    /// Reference temperature for `phase_resistance_ohm` `[K]` (`> 0`).
    pub t_ref_k: f64,
    /// Lumped thermal resistance winding-to-ambient `R_th` `[K/W]` (`0` disables self-heating).
    pub r_th_k_per_w: f64,
    /// Lumped winding thermal capacitance `C_th` `[J/K]` (`> 0` when `r_th_k_per_w > 0`).
    pub c_th_j_per_k: f64,
    /// Ambient / housing sink temperature `T_amb` `[K]` (`> 0`).
    pub t_amb_k: f64,
    /// Winding temperature where thermal current derating begins `[K]`.
    pub t_derate_start_k: f64,
    /// Winding temperature where current limit reaches zero `[K]` (`> t_derate_start_k`).
    pub t_shutdown_k: f64,
    /// Fraction in `[0, 1]` of gearbox mechanical friction heat entering the actuator thermal mass.
    pub gear_heat_fraction: f64,
}

impl PmsmMotorParams {
    /// Validate all motor electrical, mechanical, and thermal parameters.
    pub fn validate(&self) -> Result<(), ControlError> {
        if !(self.rotor_inertia_kg_m2.is_finite() && self.rotor_inertia_kg_m2 > 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "rotor_inertia_kg_m2 must be finite and > 0",
            });
        }
        if !(self.torque_constant_nm_per_a.is_finite() && self.torque_constant_nm_per_a > 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "torque_constant_nm_per_a must be finite and > 0",
            });
        }
        if !(self.back_emf_v_s_per_rad.is_finite() && self.back_emf_v_s_per_rad > 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "back_emf_v_s_per_rad must be finite and > 0",
            });
        }
        if !(self.phase_resistance_ohm.is_finite() && self.phase_resistance_ohm > 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "phase_resistance_ohm must be finite and > 0",
            });
        }
        if !(self.q_inductance_h.is_finite() && self.q_inductance_h >= 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "q_inductance_h must be finite and >= 0",
            });
        }
        if !(self.pole_pairs.is_finite() && self.pole_pairs >= 1.0) {
            return Err(ControlError::InvalidParameter {
                what: "pole_pairs must be finite and >= 1.0",
            });
        }
        if !(self.bus_voltage_v.is_finite() && self.bus_voltage_v > 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "bus_voltage_v must be finite and > 0",
            });
        }
        if !(self.peak_current_a.is_finite()
            && self.peak_current_a > 0.0
            && self.continuous_current_a.is_finite()
            && self.continuous_current_a > 0.0
            && self.continuous_current_a <= self.peak_current_a)
        {
            return Err(ControlError::InvalidParameter {
                what: "motor currents must satisfy 0 < continuous_current_a <= peak_current_a",
            });
        }
        if !(self.iron_loss_nm.is_finite()
            && self.iron_loss_nm >= 0.0
            && self.eddy_loss_nms_rad.is_finite()
            && self.eddy_loss_nms_rad >= 0.0)
        {
            return Err(ControlError::InvalidParameter {
                what: "iron_loss_nm and eddy_loss_nms_rad must be finite and >= 0",
            });
        }
        if self.cogging_count > MAX_COGGING_HARMONICS {
            return Err(ControlError::InvalidParameter {
                what: "cogging_count exceeds MAX_COGGING_HARMONICS",
            });
        }
        for c in &self.cogging[..self.cogging_count] {
            if !(c.order.is_finite()
                && c.order >= 0.0
                && c.amplitude_nm.is_finite()
                && c.amplitude_nm >= 0.0
                && c.phase_rad.is_finite())
            {
                return Err(ControlError::InvalidParameter {
                    what: "invalid cogging harmonic parameter",
                });
            }
        }
        if !(self.copper_alpha_per_k.is_finite()
            && self.copper_alpha_per_k >= 0.0
            && self.t_ref_k.is_finite()
            && self.t_ref_k > 0.0
            && self.t_amb_k.is_finite()
            && self.t_amb_k > 0.0)
        {
            return Err(ControlError::InvalidParameter {
                what: "invalid motor thermal reference parameters",
            });
        }
        if !(self.r_th_k_per_w.is_finite() && self.r_th_k_per_w >= 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "r_th_k_per_w must be finite and >= 0",
            });
        }
        if self.r_th_k_per_w > 0.0 && !(self.c_th_j_per_k.is_finite() && self.c_th_j_per_k > 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "c_th_j_per_k must be finite and > 0 when r_th_k_per_w > 0",
            });
        }
        if !(self.t_derate_start_k.is_finite()
            && self.t_shutdown_k.is_finite()
            && self.t_shutdown_k > self.t_derate_start_k)
        {
            return Err(ControlError::InvalidParameter {
                what: "thermal derating requires t_shutdown_k > t_derate_start_k",
            });
        }
        if !(self.gear_heat_fraction.is_finite()
            && self.gear_heat_fraction >= 0.0
            && self.gear_heat_fraction <= 1.0)
        {
            return Err(ControlError::InvalidParameter {
                what: "gear_heat_fraction must lie in [0, 1]",
            });
        }
        Ok(())
    }

    /// Temperature-dependent winding resistance `R(T)` `[Ohm]`.
    #[must_use]
    pub fn resistance_at(&self, temp_k: f64) -> f64 {
        let scale = (1.0 + self.copper_alpha_per_k * (temp_k - self.t_ref_k)).max(0.1);
        self.phase_resistance_ohm * scale
    }

    /// Thermal current-derating factor in `[0.0, 1.0]` at winding temperature `temp_k`.
    #[must_use]
    pub fn thermal_derating(&self, temp_k: f64) -> f64 {
        if temp_k <= self.t_derate_start_k {
            1.0
        } else if temp_k >= self.t_shutdown_k {
            0.0
        } else {
            (self.t_shutdown_k - temp_k) / (self.t_shutdown_k - self.t_derate_start_k)
        }
    }

    /// Feasible motor electromagnetic torque interval `(tau_min_nm, tau_max_nm)` at rotor
    /// speed `omega_m` `[rad/s]` and winding temperature `temp_k` `[K]`, accounting for
    /// DC bus voltage limit, back-EMF, q-axis inductive impedance, and thermal derating.
    #[must_use]
    pub fn torque_bounds(&self, omega_m: f64, temp_k: f64) -> (f64, f64) {
        let derate = self.thermal_derating(temp_k);
        let i_lim = self.peak_current_a * derate;
        if i_lim <= 0.0 {
            return (0.0, 0.0);
        }
        let r_t = self.resistance_at(temp_k);
        let x_q = self.pole_pairs * omega_m * self.q_inductance_h;
        let z_eff = det::sqrt(r_t * r_t + x_q * x_q);
        let bemf = self.back_emf_v_s_per_rad * omega_m;
        let i_hi = ((self.bus_voltage_v - bemf) / z_eff).clamp(-i_lim, i_lim);
        let i_lo = ((-self.bus_voltage_v - bemf) / z_eff).clamp(-i_lim, i_lim);
        let (lo, hi) = if i_lo <= i_hi { (i_lo, i_hi) } else { (i_hi, i_lo) };
        (
            lo * self.torque_constant_nm_per_a,
            hi * self.torque_constant_nm_per_a,
        )
    }

    /// Evaluate post-clamp rotor cogging torque at rotor angle `theta_m` `[rad]`.
    #[must_use]
    pub fn cogging_torque(&self, theta_m: f64) -> f64 {
        let mut tau = 0.0;
        for c in &self.cogging[..self.cogging_count] {
            if c.amplitude_nm > 0.0 && c.order > 0.0 {
                tau += c.amplitude_nm * det::sin(c.order * theta_m + c.phase_rad);
            }
        }
        tau
    }
}

/// Command mode supplied to [`DrivetrainSpec::step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DrivetrainCommand {
    /// Requested output-side joint torque `[N·m]` (or linear force `[N]` for direct prismatic),
    /// converted to motor-side torque via `1 / (N * r(q))` and clamped by the PMSM envelope.
    JointTorque(f64),
    /// Direct motor-shaft electromagnetic torque request `[N·m]`.
    MotorTorqueNm(f64),
    /// Direct motor q-axis current request `[A]`.
    MotorCurrentA(f64),
    /// Link/joint-side PD + feedforward impedance command evaluated on `(q_out, qd_out)`.
    JointPd {
        /// Desired joint position `[rad]` or `[m]`.
        target_q: f64,
        /// Desired joint velocity `[rad/s]` or `[m/s]`.
        target_qd: f64,
        /// Joint-side proportional stiffness `[N·m/rad]` or `[N/m]`.
        kp: f64,
        /// Joint-side derivative damping `[N·m·s/rad]` or `[N·s/m]`.
        kd: f64,
        /// Feedforward joint torque/force `[N·m]` or `[N]`.
        ff_torque: f64,
    },
    /// Motor-encoder-side PD + feedforward servo (classic harmonic-drive / servo architecture
    /// where the position encoder sits on the motor shaft ahead of flexspline compliance
    /// and KTE ripple).
    MotorEncoderPd {
        /// Desired output joint position `[rad]` or `[m]` (mapped through ideal gear ratio).
        target_q: f64,
        /// Desired output joint velocity `[rad/s]` or `[m/s]`.
        target_qd: f64,
        /// Effective output-referred proportional gain `[N·m/rad]` or `[N/m]`.
        kp_joint: f64,
        /// Effective output-referred derivative gain `[N·m·s/rad]` or `[N·s/m]`.
        kd_joint: f64,
        /// Feedforward output-referred torque/force `[N·m]` or `[N]`.
        ff_torque: f64,
    },
}

/// Complete specification of an electromechanical robotic joint drivetrain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrivetrainSpec {
    /// Motor electromagnetic, rotor inertia, core-loss, cogging, and thermal parameters.
    pub motor: PmsmMotorParams,
    /// Motor-side Stribeck + viscous + thermal-grease drag parameters.
    pub friction: MotorFrictionParams,
    /// Mechanical reducer / screw / linkage / tendon transmission stage.
    pub transmission: TransmissionKind,
    /// Maximum internal stability substeps per outer `step` (`1..=256`).
    pub max_substeps: usize,
}

/// Fixed-size, `Copy`, zero-allocation dynamic state of one [`DrivetrainSpec`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrivetrainState {
    /// Motor rotor mechanical angle `theta_m` `[rad]`.
    pub motor_pos_rad: f64,
    /// Motor rotor angular velocity `omega_m` `[rad/s]`.
    pub motor_vel_rad_s: f64,
    /// Dahl structural flexspline hysteresis internal deflection state `z_h` (`[rad]` or `[m]`).
    pub hysteresis_z: f64,
    /// Lumped winding / actuator temperature `T` `[K]`.
    pub winding_temp_k: f64,
}

/// Non-mutating instantaneous evaluation of a drivetrain's transmission output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrivetrainOutputEval {
    /// Output generalized torque `[N·m]` (or force `[N]` for direct prismatic).
    pub output_torque_nm: f64,
    /// Actuator-side internal transmitted force/torque before linkage moment arm.
    pub transmitted_force: f64,
    /// Raw transmission deflection `delta = x_kin(theta_m) - x_act` (`[rad]` or `[m]`).
    pub deflection: f64,
    /// Kinematic transmission error contribution `x_kte(theta_m)` (`[rad]` or `[m]`).
    pub kte_error: f64,
    /// Instantaneous linkage moment arm `r(q_out) = dL/dq` (`1.0` for direct).
    pub moment_arm: f64,
    /// Effective output-side tangent stiffness `k_out >= 0` for implicit folding.
    pub output_tangent_stiffness: f64,
    /// Effective output-side tangent damping `d_out >= 0` for implicit folding.
    pub output_tangent_damping: f64,
    /// Stored elastic potential energy `U_el >= 0` `[J]`.
    pub elastic_stored_j: f64,
    /// Stored Dahl hysteresis elastic energy `U_hyst >= 0` `[J]`.
    pub hysteresis_stored_j: f64,
    /// `true` when deflection lies in a backlash deadzone or slack pull-only tendon.
    pub in_backlash_or_slack: bool,
    /// `true` when output force/torque exceeded ratcheting or peak mechanical clip.
    pub ratcheting_or_overload_clipped: bool,
}

/// Complete step telemetry and physical energy ledger returned by [`DrivetrainSpec::step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrivetrainStepReceipt {
    /// Substep-averaged generalized output torque/force applied to the joint `[N·m]` or `[N]`.
    pub output_torque_nm: f64,
    /// Instantaneous output torque/force at the end of the step `[N·m]` or `[N]`.
    pub end_output_torque_nm: f64,
    /// Substep-averaged motor electromagnetic torque `[N·m]`.
    pub motor_em_torque_nm: f64,
    /// Substep-averaged motor q-axis current `[A]`.
    pub motor_current_a: f64,
    /// End-of-step transmission deflection `delta` (`[rad]` or `[m]`).
    pub transmission_deflection: f64,
    /// End-of-step kinematic transmission error (`[rad]` or `[m]`).
    pub kte_error: f64,
    /// Linkage moment arm `r(q_out)` at end of step (`1.0` for direct).
    pub moment_arm: f64,
    /// End-of-step output-side tangent stiffness `k_out >= 0` for implicit `DiscreteMetric` folding.
    pub output_tangent_stiffness: f64,
    /// End-of-step output-side tangent damping `d_out >= 0` for implicit `DiscreteMetric` folding.
    pub output_tangent_damping: f64,
    /// End-of-step motor rotor kinetic energy `0.5 * J_m * omega_m²` `[J]`.
    pub motor_kinetic_j: f64,
    /// End-of-step stored elastic energy `[J]`.
    pub elastic_stored_j: f64,
    /// End-of-step stored Dahl hysteresis elastic energy `[J]`.
    pub hysteresis_stored_j: f64,
    /// Winding resistive copper loss over the step `[J]` (`>= 0`).
    pub copper_loss_j: f64,
    /// Rotor magnetic iron + eddy-current core loss over the step `[J]` (`>= 0`).
    pub core_loss_j: f64,
    /// Mechanical Coulomb/Stribeck + viscous + load-mesh friction dissipation `[J]` (`>= 0`).
    pub friction_dissipated_j: f64,
    /// Dahl structural flexspline hysteresis dissipation `[J]` (`>= 0`).
    pub hysteresis_dissipated_j: f64,
    /// Structural viscous damping dissipation `[J]` (`>= 0`).
    pub structural_damping_dissipated_j: f64,
    /// Electrical energy supplied by inverter (`P_elec * dt = (i² R + tau_em * omega_m) * dt`) `[J]`.
    pub electrical_input_j: f64,
    /// Mechanical work delivered to the output joint (`tau_out * qd_out * dt`) `[J]`.
    pub output_mechanical_work_j: f64,
    /// End-of-step thermal derating factor in `[0, 1]`.
    pub thermal_derating_factor: f64,
    /// Internal stability substeps executed.
    pub substeps: usize,
    /// `true` if the transmission ended inside a backlash deadzone or slack tendon.
    pub in_backlash_or_slack: bool,
    /// `true` if net power flowed from output link back toward the motor during the step.
    pub is_backdriving: bool,
    /// `true` if the motor rotor ended in static friction stick (`omega_m == 0`).
    pub is_sticking: bool,
    /// `true` if the motor command hit the voltage/current/thermal envelope during the step.
    pub voltage_limited: bool,
    /// `true` if transmission force hit the ratcheting or mechanical overload limit.
    pub ratcheting_or_overload_clipped: bool,
}

impl DrivetrainStepReceipt {
    /// Total physical mechanical + electrical energy dissipated during the step `[J]`.
    #[must_use]
    pub fn total_dissipated_j(&self) -> f64 {
        self.copper_loss_j
            + self.core_loss_j
            + self.friction_dissipated_j
            + self.hysteresis_dissipated_j
            + self.structural_damping_dissipated_j
    }

    /// Total end-of-step mechanical stored energy (`rotor KE + elastic + hysteresis`) `[J]`.
    #[must_use]
    pub fn total_mechanical_stored_j(&self) -> f64 {
        self.motor_kinetic_j + self.elastic_stored_j + self.hysteresis_stored_j
    }
}

/// First-principles screw forward and reverse efficiencies from lead pitch `l`, pitch
/// diameter `d_m`, and thread friction coefficient `mu`:
/// `tan(alpha) = l / (pi * d_m)`,
/// `eta_fwd = tan(alpha) * (1 - mu * tan(alpha)) / (tan(alpha) + mu)`,
/// `eta_back = max(0, (tan(alpha) - mu) / (tan(alpha) * (1 + mu * tan(alpha))))`.
#[must_use]
pub fn screw_thread_efficiencies(
    lead_m_per_rev: f64,
    pitch_diameter_m: f64,
    thread_friction_mu: f64,
) -> (f64, f64) {
    let tan_a = lead_m_per_rev / (PI * pitch_diameter_m);
    let mu = thread_friction_mu.max(0.0);
    if mu == 0.0 {
        return (1.0, 1.0);
    }
    let eta_fwd = (tan_a * (1.0 - mu * tan_a) / (tan_a + mu)).clamp(1.0e-4, 1.0);
    let eta_back = if tan_a <= mu {
        0.0
    } else {
        ((tan_a - mu) / (tan_a * (1.0 + mu * tan_a))).clamp(0.0, 1.0)
    };
    (eta_fwd, eta_back)
}

impl TransmissionKind {
    /// Effective transmission ratio `N` from motor shaft `[rad]` to actuator coordinate
    /// (`[rad/rad]` for rotary gears, `2*pi / lead` `[rad/m]` for screws, `pre_ratio / r_p`
    /// for tendon drums).
    #[must_use]
    pub fn ratio(&self) -> f64 {
        match *self {
            Self::HarmonicDrive { ratio, .. }
            | Self::PlanetaryQdd { ratio, .. }
            | Self::CycloidalDrive { ratio, .. } => ratio,
            Self::RollerOrBallScrew { lead_m_per_rev, .. } => TAU / lead_m_per_rev,
            Self::SeriesElasticTendon {
                pre_ratio,
                pulley_radius_m,
                ..
            } => pre_ratio / pulley_radius_m,
        }
    }

    /// Linkage mapping from joint coordinate `q_out` to actuator coordinate.
    #[must_use]
    pub fn linkage(&self) -> LinkageKinematics {
        match *self {
            Self::RollerOrBallScrew { linkage, .. } => linkage,
            _ => LinkageKinematics::Direct,
        }
    }

    /// Effective `(efficiency_fwd, efficiency_back)` including thread angle and Capstan wrap.
    #[must_use]
    pub fn effective_efficiencies(&self) -> (f64, f64) {
        match *self {
            Self::HarmonicDrive {
                efficiency_fwd,
                efficiency_back,
                ..
            }
            | Self::PlanetaryQdd {
                efficiency_fwd,
                efficiency_back,
                ..
            }
            | Self::CycloidalDrive {
                efficiency_fwd,
                efficiency_back,
                ..
            } => (efficiency_fwd, efficiency_back),
            Self::RollerOrBallScrew {
                lead_m_per_rev,
                pitch_diameter_m,
                thread_friction_mu,
                ..
            } => screw_thread_efficiencies(lead_m_per_rev, pitch_diameter_m, thread_friction_mu),
            Self::SeriesElasticTendon {
                capstan_mu,
                capstan_wrap_rad,
                efficiency_fwd,
                efficiency_back,
                ..
            } => {
                let cap = if capstan_mu > 0.0 && capstan_wrap_rad > 0.0 {
                    det::exp(-(capstan_mu * capstan_wrap_rad)).clamp(1.0e-4, 1.0)
                } else {
                    1.0
                };
                ((efficiency_fwd * cap).clamp(1.0e-4, 1.0), (efficiency_back * cap).clamp(0.0, 1.0))
            }
        }
    }

    /// Validate all transmission parameters, checking strict virtual-work monotonicity
    /// `1/N + d(KTE)/d(theta_m) > 0.5 / N`.
    pub fn validate(&self) -> Result<(), ControlError> {
        let check_eff = |fwd: f64, back: f64| -> Result<(), ControlError> {
            if !(fwd.is_finite() && fwd > 0.0 && fwd <= 1.0) {
                return Err(ControlError::InvalidParameter {
                    what: "efficiency_fwd must lie in (0, 1]",
                });
            }
            if !(back.is_finite() && back >= 0.0 && back <= 1.0) {
                return Err(ControlError::InvalidParameter {
                    what: "efficiency_back must lie in [0, 1]",
                });
            }
            Ok(())
        };
        let check_kte = |ratio: f64, kte: &[KteHarmonic; MAX_KTE_HARMONICS], count: usize| -> Result<(), ControlError> {
            if count > MAX_KTE_HARMONICS {
                return Err(ControlError::InvalidParameter {
                    what: "kte_count exceeds MAX_KTE_HARMONICS",
                });
            }
            let mut max_slope = 0.0;
            for h in &kte[..count] {
                if !(h.order.is_finite()
                    && h.order >= 0.0
                    && h.amplitude.is_finite()
                    && h.amplitude >= 0.0
                    && h.phase_rad.is_finite())
                {
                    return Err(ControlError::InvalidParameter {
                        what: "invalid KTE harmonic parameter",
                    });
                }
                max_slope += h.order * h.amplitude;
            }
            if max_slope >= 0.5 / ratio {
                return Err(ControlError::InvalidParameter {
                    what: "KTE derivative amplitude exceeds 0.5 / ratio (non-monotone kinematic map)",
                });
            }
            Ok(())
        };

        match *self {
            Self::HarmonicDrive {
                ratio,
                compliance,
                structural_damping,
                hysteresis_stiffness,
                hysteresis_torque,
                kte,
                kte_count,
                efficiency_fwd,
                efficiency_back,
                ratcheting_torque_nm,
            } => {
                if !(ratio.is_finite() && ratio >= 1.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "harmonic drive ratio must be finite and >= 1.0",
                    });
                }
                compliance.validate()?;
                if !(structural_damping.is_finite() && structural_damping >= 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "structural_damping must be finite and >= 0",
                    });
                }
                if !(hysteresis_stiffness.is_finite() && hysteresis_stiffness >= 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "hysteresis_stiffness must be finite and >= 0",
                    });
                }
                if hysteresis_stiffness > 0.0
                    && !(hysteresis_torque.is_finite() && hysteresis_torque > 0.0)
                {
                    return Err(ControlError::InvalidParameter {
                        what: "hysteresis_torque must be finite and > 0 when hysteresis_stiffness > 0",
                    });
                }
                check_kte(ratio, &kte, kte_count)?;
                check_eff(efficiency_fwd, efficiency_back)?;
                if let Some(r) = ratcheting_torque_nm
                    && !(r.is_finite() && r > 0.0)
                {
                    return Err(ControlError::InvalidParameter {
                        what: "ratcheting_torque_nm must be finite and > 0",
                    });
                }
                Ok(())
            }
            Self::PlanetaryQdd {
                ratio,
                compliance,
                structural_damping,
                backlash_half_rad,
                efficiency_fwd,
                efficiency_back,
                mesh_ripple_order,
                mesh_ripple_fraction,
                peak_torque_nm,
            } => {
                if !(ratio.is_finite() && ratio >= 1.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "planetary QDD ratio must be finite and >= 1.0",
                    });
                }
                compliance.validate()?;
                if !(structural_damping.is_finite() && structural_damping >= 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "structural_damping must be finite and >= 0",
                    });
                }
                if !(backlash_half_rad.is_finite() && backlash_half_rad >= 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "backlash_half_rad must be finite and >= 0",
                    });
                }
                check_eff(efficiency_fwd, efficiency_back)?;
                if !(mesh_ripple_order.is_finite() && mesh_ripple_order >= 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "mesh_ripple_order must be finite and >= 0",
                    });
                }
                if !(mesh_ripple_fraction.is_finite()
                    && mesh_ripple_fraction >= 0.0
                    && mesh_ripple_fraction <= 0.25)
                {
                    return Err(ControlError::InvalidParameter {
                        what: "mesh_ripple_fraction must lie in [0, 0.25]",
                    });
                }
                if let Some(p) = peak_torque_nm
                    && !(p.is_finite() && p > 0.0)
                {
                    return Err(ControlError::InvalidParameter {
                        what: "peak_torque_nm must be finite and > 0",
                    });
                }
                Ok(())
            }
            Self::RollerOrBallScrew {
                lead_m_per_rev,
                pitch_diameter_m,
                thread_friction_mu,
                preload_force_n,
                axial_stiffness_n_per_m,
                axial_damping_ns_per_m,
                axial_backlash_half_m,
                linkage,
                peak_force_n,
            } => {
                if !(lead_m_per_rev.is_finite() && lead_m_per_rev > 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "lead_m_per_rev must be finite and > 0",
                    });
                }
                if !(pitch_diameter_m.is_finite() && pitch_diameter_m > 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "pitch_diameter_m must be finite and > 0",
                    });
                }
                if !(thread_friction_mu.is_finite() && thread_friction_mu >= 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "thread_friction_mu must be finite and >= 0",
                    });
                }
                if !(preload_force_n.is_finite() && preload_force_n >= 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "preload_force_n must be finite and >= 0",
                    });
                }
                if !(axial_stiffness_n_per_m.is_finite() && axial_stiffness_n_per_m > 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "axial_stiffness_n_per_m must be finite and > 0",
                    });
                }
                if !(axial_damping_ns_per_m.is_finite() && axial_damping_ns_per_m >= 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "axial_damping_ns_per_m must be finite and >= 0",
                    });
                }
                if !(axial_backlash_half_m.is_finite() && axial_backlash_half_m >= 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "axial_backlash_half_m must be finite and >= 0",
                    });
                }
                linkage.validate()?;
                if let Some(p) = peak_force_n
                    && !(p.is_finite() && p > 0.0)
                {
                    return Err(ControlError::InvalidParameter {
                        what: "peak_force_n must be finite and > 0",
                    });
                }
                Ok(())
            }
            Self::CycloidalDrive {
                ratio,
                compliance,
                structural_damping,
                backlash_half_rad,
                kte,
                kte_count,
                efficiency_fwd,
                efficiency_back,
                shock_torque_nm,
            } => {
                if !(ratio.is_finite() && ratio >= 1.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "cycloidal drive ratio must be finite and >= 1.0",
                    });
                }
                compliance.validate()?;
                if !(structural_damping.is_finite() && structural_damping >= 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "structural_damping must be finite and >= 0",
                    });
                }
                if !(backlash_half_rad.is_finite() && backlash_half_rad >= 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "backlash_half_rad must be finite and >= 0",
                    });
                }
                check_kte(ratio, &kte, kte_count)?;
                check_eff(efficiency_fwd, efficiency_back)?;
                if let Some(s) = shock_torque_nm
                    && !(s.is_finite() && s > 0.0)
                {
                    return Err(ControlError::InvalidParameter {
                        what: "shock_torque_nm must be finite and > 0",
                    });
                }
                Ok(())
            }
            Self::SeriesElasticTendon {
                pre_ratio,
                pulley_radius_m,
                spring_stiffness,
                spring_damping,
                capstan_mu,
                capstan_wrap_rad,
                efficiency_fwd,
                efficiency_back,
                max_tension_n,
                ..
            } => {
                if !(pre_ratio.is_finite() && pre_ratio >= 1.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "pre_ratio must be finite and >= 1.0",
                    });
                }
                if !(pulley_radius_m.is_finite() && pulley_radius_m > 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "pulley_radius_m must be finite and > 0",
                    });
                }
                if !(spring_stiffness.is_finite() && spring_stiffness > 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "spring_stiffness must be finite and > 0",
                    });
                }
                if !(spring_damping.is_finite() && spring_damping >= 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "spring_damping must be finite and >= 0",
                    });
                }
                if !(capstan_mu.is_finite()
                    && capstan_mu >= 0.0
                    && capstan_wrap_rad.is_finite()
                    && capstan_wrap_rad >= 0.0)
                {
                    return Err(ControlError::InvalidParameter {
                        what: "capstan_mu and capstan_wrap_rad must be finite and >= 0",
                    });
                }
                check_eff(efficiency_fwd, efficiency_back)?;
                if let Some(m) = max_tension_n
                    && !(m.is_finite() && m > 0.0)
                {
                    return Err(ControlError::InvalidParameter {
                        what: "max_tension_n must be finite and > 0",
                    });
                }
                Ok(())
            }
        }
    }

    /// Evaluate kinematic transmission error `(x_kte, dx_kte_dtheta_m)` at rotor angle `theta_m`.
    #[must_use]
    fn eval_kte(&self, theta_m: f64) -> (f64, f64) {
        let (harmonics, count) = match *self {
            Self::HarmonicDrive { kte, kte_count, .. }
            | Self::CycloidalDrive { kte, kte_count, .. } => (kte, kte_count),
            _ => return (0.0, 0.0),
        };
        let mut x = 0.0;
        let mut dx = 0.0;
        for h in &harmonics[..count] {
            if h.amplitude > 0.0 && h.order > 0.0 {
                let arg = h.order * theta_m + h.phase_rad;
                x += h.amplitude * det::sin(arg);
                dx += h.order * h.amplitude * det::cos(arg);
            }
        }
        (x, dx)
    }

    /// Evaluate `(x_kin, g_jac = dx_kin / dtheta_m, x_kte)` at rotor angle `theta_m`.
    #[must_use]
    fn kinematic_map(&self, theta_m: f64) -> (f64, f64, f64) {
        let inv_n = 1.0 / self.ratio();
        let (kte, dkte) = self.eval_kte(theta_m);
        (theta_m * inv_n + kte, inv_n + dkte, kte)
    }

    /// Solve `x_kin(theta_m) == x_target` via safeguarded Newton iterations (guaranteed unique
    /// since `g_jac > 0.5 / ratio > 0`).
    fn invert_kinematic_map(&self, x_target: f64) -> f64 {
        let ratio = self.ratio();
        let mut th = x_target * ratio;
        for _ in 0..8 {
            let (xk, g, _) = self.kinematic_map(th);
            let err = xk - x_target;
            if err.abs() <= 1.0e-15 * (1.0 + x_target.abs()) {
                break;
            }
            th -= err / g;
        }
        th
    }

    /// Evaluate elastic + structural damping + preload + overload clip for given `(delta, ddelta, theta_m, hyst_z)`.
    /// Returns `(f_el, k_el, u_el, c_eff, hyst_f, hyst_k, hyst_u, in_deadzone, overload_limit, preload_drag_motor)`.
    #[allow(clippy::too_many_arguments)]
    fn eval_stage_mechanics(
        &self,
        delta: f64,
        theta_m: f64,
        hyst_z: f64,
    ) -> StageMechanics {
        match *self {
            Self::HarmonicDrive {
                compliance,
                structural_damping,
                hysteresis_stiffness,
                hysteresis_torque,
                ratcheting_torque_nm,
                ..
            } => {
                let (f_el, k_el, u_el) = compliance.eval(delta);
                let (hyst_f, hyst_k, hyst_u) = if hysteresis_stiffness > 0.0 {
                    let z_max = hysteresis_torque / hysteresis_stiffness;
                    let zc = hyst_z.clamp(-z_max, z_max);
                    (
                        hysteresis_stiffness * zc,
                        hysteresis_stiffness,
                        0.5 * hysteresis_stiffness * zc * zc,
                    )
                } else {
                    (0.0, 0.0, 0.0)
                };
                StageMechanics {
                    f_el,
                    k_el,
                    u_el,
                    c_eff: structural_damping,
                    hyst_f,
                    hyst_k,
                    hyst_u,
                    in_deadzone: false,
                    overload_limit: ratcheting_torque_nm,
                    preload_motor_nm: 0.0,
                    tension_only: false,
                }
            }
            Self::PlanetaryQdd {
                compliance,
                structural_damping,
                backlash_half_rad,
                mesh_ripple_order,
                mesh_ripple_fraction,
                peak_torque_nm,
                ..
            } => {
                let (de, dead) = apply_deadzone(delta, backlash_half_rad);
                if dead {
                    StageMechanics {
                        f_el: 0.0,
                        k_el: 0.0,
                        u_el: 0.0,
                        c_eff: 0.0,
                        hyst_f: 0.0,
                        hyst_k: 0.0,
                        hyst_u: 0.0,
                        in_deadzone: true,
                        overload_limit: peak_torque_nm,
                        preload_motor_nm: 0.0,
                        tension_only: false,
                    }
                } else {
                    let ripple = if mesh_ripple_fraction > 0.0 && mesh_ripple_order > 0.0 {
                        1.0 + mesh_ripple_fraction * det::sin(mesh_ripple_order * theta_m)
                    } else {
                        1.0
                    };
                    let (f0, k0, u0) = compliance.eval(de);
                    StageMechanics {
                        f_el: f0 * ripple,
                        k_el: k0 * ripple,
                        u_el: u0 * ripple,
                        c_eff: structural_damping,
                        hyst_f: 0.0,
                        hyst_k: 0.0,
                        hyst_u: 0.0,
                        in_deadzone: false,
                        overload_limit: peak_torque_nm,
                        preload_motor_nm: 0.0,
                        tension_only: false,
                    }
                }
            }
            Self::RollerOrBallScrew {
                lead_m_per_rev,
                pitch_diameter_m,
                thread_friction_mu,
                preload_force_n,
                axial_stiffness_n_per_m,
                axial_damping_ns_per_m,
                axial_backlash_half_m,
                peak_force_n,
                ..
            } => {
                let (de, dead) = apply_deadzone(delta, axial_backlash_half_m);
                // Nut preload produces baseline motor drag `preload_force * (l / (2*pi)) * (1/eta_fwd - 1)`.
                let (eta_fwd, _) =
                    screw_thread_efficiencies(lead_m_per_rev, pitch_diameter_m, thread_friction_mu);
                let inv_n = lead_m_per_rev / TAU;
                let preload_motor_nm = preload_force_n * inv_n * ((1.0 / eta_fwd) - 1.0).max(0.0);
                if dead {
                    StageMechanics {
                        f_el: 0.0,
                        k_el: 0.0,
                        u_el: 0.0,
                        c_eff: 0.0,
                        hyst_f: 0.0,
                        hyst_k: 0.0,
                        hyst_u: 0.0,
                        in_deadzone: true,
                        overload_limit: peak_force_n,
                        preload_motor_nm,
                        tension_only: false,
                    }
                } else {
                    StageMechanics {
                        f_el: axial_stiffness_n_per_m * de,
                        k_el: axial_stiffness_n_per_m,
                        u_el: 0.5 * axial_stiffness_n_per_m * de * de,
                        c_eff: axial_damping_ns_per_m,
                        hyst_f: 0.0,
                        hyst_k: 0.0,
                        hyst_u: 0.0,
                        in_deadzone: false,
                        overload_limit: peak_force_n,
                        preload_motor_nm,
                        tension_only: false,
                    }
                }
            }
            Self::CycloidalDrive {
                compliance,
                structural_damping,
                backlash_half_rad,
                shock_torque_nm,
                ..
            } => {
                let (de, dead) = apply_deadzone(delta, backlash_half_rad);
                if dead {
                    StageMechanics {
                        f_el: 0.0,
                        k_el: 0.0,
                        u_el: 0.0,
                        c_eff: 0.0,
                        hyst_f: 0.0,
                        hyst_k: 0.0,
                        hyst_u: 0.0,
                        in_deadzone: true,
                        overload_limit: shock_torque_nm,
                        preload_motor_nm: 0.0,
                        tension_only: false,
                    }
                } else {
                    let (f_el, k_el, u_el) = compliance.eval(de);
                    StageMechanics {
                        f_el,
                        k_el,
                        u_el,
                        c_eff: structural_damping,
                        hyst_f: 0.0,
                        hyst_k: 0.0,
                        hyst_u: 0.0,
                        in_deadzone: false,
                        overload_limit: shock_torque_nm,
                        preload_motor_nm: 0.0,
                        tension_only: false,
                    }
                }
            }
            Self::SeriesElasticTendon {
                spring_stiffness,
                spring_damping,
                tension_only,
                max_tension_n,
                ..
            } => {
                if tension_only && delta <= 0.0 {
                    StageMechanics {
                        f_el: 0.0,
                        k_el: 0.0,
                        u_el: 0.0,
                        c_eff: 0.0,
                        hyst_f: 0.0,
                        hyst_k: 0.0,
                        hyst_u: 0.0,
                        in_deadzone: true,
                        overload_limit: max_tension_n,
                        preload_motor_nm: 0.0,
                        tension_only: true,
                    }
                } else {
                    StageMechanics {
                        f_el: spring_stiffness * delta,
                        k_el: spring_stiffness,
                        u_el: 0.5 * spring_stiffness * delta * delta,
                        c_eff: spring_damping,
                        hyst_f: 0.0,
                        hyst_k: 0.0,
                        hyst_u: 0.0,
                        in_deadzone: false,
                        overload_limit: max_tension_n,
                        preload_motor_nm: 0.0,
                        tension_only,
                    }
                }
            }
        }
    }

    /// Signed backdriving efficiency before clamping to `0.0`: positive for backdrivable
    /// transmissions, negative for self-locking screws (where `-eta_back_signed * g * F` is
    /// the exact Shigley lowering torque `T_lower = (F d_m / 2) * (mu - tan(a)) / (1 + mu tan(a))`).
    #[must_use]
    fn signed_backdrive_efficiency(&self) -> f64 {
        match *self {
            Self::RollerOrBallScrew {
                lead_m_per_rev,
                pitch_diameter_m,
                thread_friction_mu,
                ..
            } => {
                let mu = thread_friction_mu.max(0.0);
                if mu == 0.0 {
                    return 1.0;
                }
                let tan_a = lead_m_per_rev / (PI * pitch_diameter_m);
                (tan_a - mu) / (tan_a * (1.0 + mu * tan_a))
            }
            _ => {
                let (eta_fwd, eta_back) = self.effective_efficiencies();
                if eta_back > 0.0 {
                    eta_back
                } else {
                    // Self-locking non-screw stage (e.g. worm pre-stage): friction ratio >= 1.25.
                    -(((1.0 / eta_fwd) - 1.0).max(0.25))
                }
            }
        }
    }
    /// Reference output-side stiffness for substep natural-frequency sizing.
    #[must_use]
    fn nominal_stiffness(&self) -> f64 {
        match *self {
            Self::HarmonicDrive {
                compliance,
                hysteresis_stiffness,
                ..
            } => compliance.base_stiffness() + hysteresis_stiffness,
            Self::PlanetaryQdd { compliance, .. } | Self::CycloidalDrive { compliance, .. } => {
                compliance.base_stiffness()
            }
            Self::RollerOrBallScrew {
                axial_stiffness_n_per_m,
                ..
            } => axial_stiffness_n_per_m,
            Self::SeriesElasticTendon {
                spring_stiffness, ..
            } => spring_stiffness,
        }
    }
}

#[derive(Clone, Copy)]
struct StageMechanics {
    f_el: f64,
    k_el: f64,
    u_el: f64,
    c_eff: f64,
    hyst_f: f64,
    hyst_k: f64,
    hyst_u: f64,
    in_deadzone: bool,
    overload_limit: Option<f64>,
    preload_motor_nm: f64,
    tension_only: bool,
}

#[inline]
fn apply_deadzone(delta: f64, half_width: f64) -> (f64, bool) {
    if half_width <= 0.0 {
        (delta, false)
    } else if delta > half_width {
        (delta - half_width, false)
    } else if delta < -half_width {
        (delta + half_width, false)
    } else {
        (0.0, true)
    }
}

#[inline]
fn clip_force(raw: f64, limit: Option<f64>, tension_only: bool) -> (f64, bool) {
    let mut f = if tension_only && raw < 0.0 { 0.0 } else { raw };
    let mut clipped = false;
    if let Some(lim) = limit {
        if f > lim {
            f = lim;
            clipped = true;
        } else if f < -lim {
            f = -lim;
            clipped = true;
        }
    }
    (f, clipped)
}

impl DrivetrainSpec {
    /// Validate all motor, friction, transmission, and integration parameters.
    pub fn validate(&self) -> Result<(), ControlError> {
        self.motor.validate()?;
        self.friction.validate()?;
        self.transmission.validate()?;
        if self.max_substeps == 0 || self.max_substeps > 256 {
            return Err(ControlError::InvalidParameter {
                what: "max_substeps must lie in 1..=256",
            });
        }
        Ok(())
    }

    /// Construct a matched zero-deflection initial [`DrivetrainState`] for joint state
    /// `(q_out, qd_out)` at ambient temperature `self.motor.t_amb_k`.
    pub fn initial_state(&self, q_out: f64, qd_out: f64) -> Result<DrivetrainState, ControlError> {
        self.validate()?;
        if !qd_out.is_finite() {
            return Err(ControlError::InvalidSample {
                what: "qd_out must be finite",
            });
        }
        let (x_act, r, _) = self.transmission.linkage().eval(q_out)?;
        let motor_pos_rad = self.transmission.invert_kinematic_map(x_act);
        let (_, g, _) = self.transmission.kinematic_map(motor_pos_rad);
        let motor_vel_rad_s = (r * qd_out) / g;
        Ok(DrivetrainState {
            motor_pos_rad,
            motor_vel_rad_s,
            hysteresis_z: 0.0,
            winding_temp_k: self.motor.t_amb_k,
        })
    }

    /// Validate a caller-supplied [`DrivetrainState`].
    pub fn validate_state(&self, state: &DrivetrainState) -> Result<(), ControlError> {
        if !(state.motor_pos_rad.is_finite()
            && state.motor_vel_rad_s.is_finite()
            && state.hysteresis_z.is_finite()
            && state.winding_temp_k.is_finite()
            && state.winding_temp_k > 0.0)
        {
            return Err(ControlError::InvalidSample {
                what: "drivetrain state fields must be finite with winding_temp_k > 0",
            });
        }
        Ok(())
    }

    /// Configuration-dependent reflected rotor inertia on the output joint
    /// `J_ref(q) = J_m * (N * r(q))²` (`[kg·m²]` for rotary joints, `[kg]` for direct linear).
    pub fn reflected_inertia_at(&self, q_out: f64) -> Result<f64, ControlError> {
        let (_, r, _) = self.transmission.linkage().eval(q_out)?;
        let eff_ratio = self.transmission.ratio() * r;
        Ok(self.motor.rotor_inertia_kg_m2 * eff_ratio * eff_ratio)
    }

    /// Effective `(efficiency_fwd, efficiency_back)` of the mechanical transmission.
    #[must_use]
    pub fn effective_efficiencies(&self) -> (f64, f64) {
        self.transmission.effective_efficiencies()
    }

    /// Feasible motor electromagnetic torque bounds `(tau_min_nm, tau_max_nm)` at rotor
    /// speed `omega_m` and winding temperature `temp_k`.
    #[must_use]
    pub fn motor_torque_bounds(&self, omega_m: f64, temp_k: f64) -> (f64, f64) {
        self.motor.torque_bounds(omega_m, temp_k)
    }

    /// Non-mutating evaluation of transmission force, output torque, moment arm, tangent
    /// stiffness/damping, and stored energies at `(state, q_out, qd_out)`.
    pub fn evaluate_output(
        &self,
        state: &DrivetrainState,
        q_out: f64,
        qd_out: f64,
    ) -> Result<DrivetrainOutputEval, ControlError> {
        self.validate_state(state)?;
        if !qd_out.is_finite() {
            return Err(ControlError::InvalidSample {
                what: "qd_out must be finite",
            });
        }
        let (x_act, r, _) = self.transmission.linkage().eval(q_out)?;
        let xd_act = r * qd_out;
        let (x_kin, g, kte) = self.transmission.kinematic_map(state.motor_pos_rad);
        let delta = x_kin - x_act;
        let ddelta = g * state.motor_vel_rad_s - xd_act;
        let sm = self
            .transmission
            .eval_stage_mechanics(delta, state.motor_pos_rad, state.hysteresis_z);
        let f_raw = sm.f_el + sm.hyst_f + sm.c_eff * ddelta;
        let (f_trans, clipped) = clip_force(f_raw, sm.overload_limit, sm.tension_only);
        let r2 = r * r;
        let (k_out, d_out) = if sm.in_deadzone || clipped {
            (0.0, 0.0)
        } else {
            ((sm.k_el + sm.hyst_k) * r2, sm.c_eff * r2)
        };
        Ok(DrivetrainOutputEval {
            output_torque_nm: r * f_trans,
            transmitted_force: f_trans,
            deflection: delta,
            kte_error: kte,
            moment_arm: r,
            output_tangent_stiffness: k_out,
            output_tangent_damping: d_out,
            elastic_stored_j: sm.u_el,
            hysteresis_stored_j: sm.hyst_u,
            in_backlash_or_slack: sm.in_deadzone,
            ratcheting_or_overload_clipped: clipped,
        })
    }

    /// Retry-pure two-inertia electromechanical step over `dt_s > 0` holding joint state
    /// `(q_out, qd_out)` linearly over internal stability substeps.
    ///
    /// Uses backward-Euler implicit linearization on the stiff motor-rotor + flexspline
    /// dynamics with exact proximal stick-slip friction projection (supporting true
    /// self-locking when `eta_back == 0`), exact exponential Dahl hysteresis updates,
    /// and exact exponential lumped thermal integration.
    pub fn step(
        &self,
        state: &DrivetrainState,
        command: DrivetrainCommand,
        q_out: f64,
        qd_out: f64,
        dt_s: f64,
    ) -> Result<(DrivetrainState, DrivetrainStepReceipt), ControlError> {
        self.validate()?;
        self.validate_state(state)?;
        if !(q_out.is_finite() && qd_out.is_finite()) {
            return Err(ControlError::InvalidSample {
                what: "q_out and qd_out must be finite",
            });
        }
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(ControlError::InvalidSample {
                what: "dt_s must be finite and > 0",
            });
        }
        validate_command(&command)?;

        // Size internal stability substeps from rotor-side natural frequency.
        let ratio = self.transmission.ratio();
        let k_nom = self.transmission.nominal_stiffness();
        let omega_n = det::sqrt(k_nom / (ratio * ratio * self.motor.rotor_inertia_kg_m2));
        let desired_sub = (dt_s * omega_n * 2.0).ceil();
        let n_sub = if desired_sub.is_finite() && desired_sub >= 1.0 {
            (desired_sub as usize).clamp(1, self.max_substeps)
        } else {
            self.max_substeps
        };
        let h = dt_s / (n_sub as f64);

        let (eta_fwd, _) = self.transmission.effective_efficiencies();
        let eta_back_signed = self.transmission.signed_backdrive_efficiency();
        let mut cur = *state;

        let mut sum_tau_out = 0.0;
        let mut sum_tau_em = 0.0;
        let mut sum_current = 0.0;
        let mut copper_loss_j = 0.0;
        let mut core_loss_j = 0.0;
        let mut friction_dissipated_j = 0.0;
        let mut hysteresis_dissipated_j = 0.0;
        let mut structural_damping_dissipated_j = 0.0;
        let mut electrical_input_j = 0.0;
        let mut output_mechanical_work_j = 0.0;
        let mut any_voltage_limited = false;
        let mut any_clipped = false;
        let mut end_sticking = false;
        let mut net_output_power_acc = 0.0;

        for sub in 0..n_sub {
            // Advance joint position linearly across substeps so motor & joint track cleanly.
            let q_start_sub = q_out + qd_out * ((sub as f64) * h);
            let q_mid = q_out + qd_out * ((sub as f64 + 0.5) * h);
            let q_end_sub = q_out + qd_out * ((sub as f64 + 1.0) * h);
            let (x_act_0, r_start, _) = self.transmission.linkage().eval(q_start_sub)?;
            let (_, r_mid, _) = self.transmission.linkage().eval(q_mid)?;
            let (x_act_1, r_end, _) = self.transmission.linkage().eval(q_end_sub)?;
            let dq_sub = q_end_sub - q_start_sub;
            let r_sec = if dq_sub.abs() > MIN_REG_EPS {
                (x_act_1 - x_act_0) / dq_sub
            } else {
                r_mid
            };
            let xd_act = r_sec * qd_out;

            let (x_kin_0, g_0, _) = self.transmission.kinematic_map(cur.motor_pos_rad);
            let delta_0 = x_kin_0 - x_act_0;
            let ddelta_0 = g_0 * cur.motor_vel_rad_s - xd_act;
            let sm_0 = self
                .transmission
                .eval_stage_mechanics(delta_0, cur.motor_pos_rad, cur.hysteresis_z);

            // 1. Evaluate requested motor electromagnetic torque and clamp to PMSM voltage/thermal envelope.
            let inv_n = 1.0 / ratio;
            let tau_req = requested_motor_torque(
                command,
                &self.motor,
                &self.transmission,
                ratio,
                r_mid,
                q_mid,
                qd_out,
                cur.motor_pos_rad * inv_n,
                cur.motor_vel_rad_s * inv_n,
            )?;
            let (tau_lo, tau_hi) = self.motor.torque_bounds(cur.motor_vel_rad_s, cur.winding_temp_k);
            let tau_em = tau_req.clamp(tau_lo, tau_hi);
            if (tau_em - tau_req).abs() > 1.0e-12 * (1.0 + tau_req.abs()) {
                any_voltage_limited = true;
            }
            let current_a = tau_em / self.motor.torque_constant_nm_per_a;

            let b_grease = self.friction.viscous_nms_rad
                * self.friction.grease_viscosity_scale(cur.winding_temp_k);
            let b_eff = b_grease + self.motor.eddy_loss_nms_rad;

            // 2. Energy-conserving Gonzalez discrete-gradient implicit midpoint predictor-corrector
            //    for the frictionless trial velocity `omega_star`, preserving exact virtual work
            //    across nonlinear cubic compliance, KTE ripple, and crank-slider linkages.
            let mut omega_guess = cur.motor_vel_rad_s;
            let mut a_mat = self.motor.rotor_inertia_kg_m2;
            let mut g_eff = g_0;
            let mut f_trans_eff = 0.0;
            let mut preload_eff = sm_0.preload_motor_nm;
            let mut any_iter_clipped = false;

            for _iter in 0..4 {
                let omega_avg_g = 0.5 * (cur.motor_vel_rad_s + omega_guess);
                let theta_1_g = cur.motor_pos_rad + h * omega_avg_g;
                let theta_mid_g = 0.5 * (cur.motor_pos_rad + theta_1_g);
                let (x_kin_1_g, g_1_g, _) = self.transmission.kinematic_map(theta_1_g);
                let dtheta = theta_1_g - cur.motor_pos_rad;
                g_eff = if dtheta.abs() > MIN_REG_EPS {
                    (x_kin_1_g - x_kin_0) / dtheta
                } else {
                    0.5 * (g_0 + g_1_g)
                };
                let delta_1_g = x_kin_1_g - x_act_1;
                let delta_mid_g = 0.5 * (delta_0 + delta_1_g);
                let ddelta_mid_g = g_eff * omega_avg_g - xd_act;

                let sm_1 = self
                    .transmission
                    .eval_stage_mechanics(delta_1_g, theta_1_g, cur.hysteresis_z);
                let sm_mid = self
                    .transmission
                    .eval_stage_mechanics(delta_mid_g, theta_mid_g, cur.hysteresis_z);
                preload_eff = sm_mid.preload_motor_nm;

                // Discrete-gradient elastic force `dU / ddelta` gives exact energy conservation
                // for both cubic and 3-stage piecewise nonlinear springs!
                let ddelta_step = delta_1_g - delta_0;
                let f_el_dg = if ddelta_step.abs() > 1.0e-13 {
                    (sm_1.u_el - sm_0.u_el) / ddelta_step
                } else {
                    sm_mid.f_el
                };
                let f_raw = f_el_dg + sm_mid.hyst_f + sm_mid.c_eff * ddelta_mid_g;
                let (f_clamped, clipped) =
                    clip_force(f_raw, sm_mid.overload_limit, sm_mid.tension_only);
                any_iter_clipped = clipped;
                f_trans_eff = f_clamped;

                let (k_imp, c_imp) = if sm_mid.in_deadzone || clipped {
                    (0.0, 0.0)
                } else {
                    (sm_mid.k_el + sm_mid.hyst_k, sm_mid.c_eff)
                };
                let g2 = g_eff * g_eff;
                a_mat = self.motor.rotor_inertia_kg_m2
                    + 0.5 * h * (b_eff + c_imp * g2)
                    + 0.25 * h * h * k_imp * g2;

                let tau_cog_mid = self.motor.cogging_torque(theta_mid_g);
                let residual = self.motor.rotor_inertia_kg_m2 * (omega_guess - cur.motor_vel_rad_s)
                    - h * (tau_em + tau_cog_mid - g_eff * f_clamped - b_eff * omega_avg_g);
                let delta_w = -residual / a_mat;
                omega_guess += delta_w;
                if delta_w.abs() <= 1.0e-13 * (1.0 + omega_guess.abs()) {
                    break;
                }
            }
            let omega_star = omega_guess;
            let _ = r_start;

            // 3. Asymmetric forward vs. backdriving load-dependent friction + Stribeck + core hysteresis.
            //    Using exact signed backdriving efficiency `eta_back_signed`:
            //    - when backdrivable (`> 0`): friction = `(1 - eta_back) * g * |F|`
            //    - when self-locking (`<= 0`): friction = `(1 - eta_back_signed) * g * |F| = g * |F| + T_lower`
            //      (exact Shigley screw-lowering equation: sticks at 0 power, releases at `|tau_em| > T_lower`!).
            let trial_out_power = f_trans_eff * (g_eff * omega_star);
            let is_backdriving_sub = trial_out_power < -MIN_REG_EPS
                || (trial_out_power.abs() <= MIN_REG_EPS && f_trans_eff * xd_act < -MIN_REG_EPS);
            let load_torque_m = g_eff * f_trans_eff.abs();
            let tau_load_fric = if is_backdriving_sub {
                (1.0 - eta_back_signed).max(0.0) * load_torque_m
            } else {
                ((1.0 / eta_fwd) - 1.0).max(0.0) * load_torque_m
            };

            let tau_noload = self.friction.stribeck_torque(cur.motor_vel_rad_s)
                + self.motor.iron_loss_nm
                + preload_eff;
            let tau_fric_cap = (tau_noload + tau_load_fric).max(0.0);

            // 4. Exact Moreau proximal stick-slip projection onto `[-tau_fric_cap, +tau_fric_cap]`.
            let stop_impulse = a_mat * omega_star.abs();
            let max_fric_impulse = h * tau_fric_cap;
            let (omega_next, tau_fric_applied, sticking) = if stop_impulse <= max_fric_impulse {
                (0.0, a_mat * omega_star / h, true)
            } else {
                let s = if omega_star >= 0.0 { 1.0 } else { -1.0 };
                (
                    omega_star - s * (max_fric_impulse / a_mat),
                    s * tau_fric_cap,
                    false,
                )
            };
            end_sticking = sticking;

            // 5. Advance rotor angle (midpoint) and exact exponential Dahl hysteresis state.
            let omega_avg = 0.5 * (cur.motor_vel_rad_s + omega_next);
            let theta_next = cur.motor_pos_rad + h * omega_avg;
            let (x_kin_next, g_next, _) = self.transmission.kinematic_map(theta_next);
            let dtheta_final = theta_next - cur.motor_pos_rad;
            let g_final = if dtheta_final.abs() > MIN_REG_EPS {
                (x_kin_next - x_kin_0) / dtheta_final
            } else {
                0.5 * (g_0 + g_next)
            };
            let ddelta_mid = g_final * omega_avg - xd_act;
            let (z_next, hyst_diss_sub) = match self.transmission {
                TransmissionKind::HarmonicDrive {
                    hysteresis_stiffness,
                    hysteresis_torque,
                    ..
                } if hysteresis_stiffness > 0.0 => {
                    let z_max = hysteresis_torque / hysteresis_stiffness;
                    let rate = hysteresis_stiffness * ddelta_mid.abs() / hysteresis_torque;
                    let alpha = rate * h;
                    let z_ss = if ddelta_mid > 0.0 {
                        z_max
                    } else if ddelta_mid < 0.0 {
                        -z_max
                    } else {
                        cur.hysteresis_z
                    };
                    let z_new = if alpha > 0.0 {
                        let exp_m = det::exp(-alpha);
                        let one_minus_exp = -det::expm1(-alpha);
                        (cur.hysteresis_z * exp_m + z_ss * one_minus_exp).clamp(-z_max, z_max)
                    } else {
                        cur.hysteresis_z.clamp(-z_max, z_max)
                    };
                    // Exact continuous-time nonnegative dissipation integral over substep.
                    let z_mid = 0.5 * (cur.hysteresis_z + z_new);
                    let diss = (hysteresis_stiffness * rate * z_mid * z_mid * h).max(0.0);
                    (z_new, diss)
                }
                _ => (0.0, 0.0),
            };

            // 6. Post-substep discrete-gradient transmitted force & energy accounting.
            let delta_next = x_kin_next - x_act_1;
            let theta_mid_final = 0.5 * (cur.motor_pos_rad + theta_next);
            let delta_mid_final = 0.5 * (delta_0 + delta_next);
            let z_mid_final = 0.5 * (cur.hysteresis_z + z_next);
            let sm_next = self
                .transmission
                .eval_stage_mechanics(delta_next, theta_next, z_next);
            let sm_mid_final = self
                .transmission
                .eval_stage_mechanics(delta_mid_final, theta_mid_final, z_mid_final);
            let ddelta_final = delta_next - delta_0;
            let f_el_final = if ddelta_final.abs() > 1.0e-13 {
                (sm_next.u_el - sm_0.u_el) / ddelta_final
            } else {
                sm_mid_final.f_el
            };
            let f_final_raw = f_el_final + sm_mid_final.hyst_f + sm_mid_final.c_eff * ddelta_mid;
            let (f_final, clipped_next) =
                clip_force(f_final_raw, sm_mid_final.overload_limit, sm_mid_final.tension_only);
            if any_iter_clipped || clipped_next {
                any_clipped = true;
            }
            let _ = r_end;
            let tau_out_sub = r_sec * f_final;

            let r_t = self.motor.resistance_at(cur.winding_temp_k);
            let p_copper = r_t * current_a * current_a;
            let p_core = self.motor.iron_loss_nm * omega_avg.abs()
                + self.motor.eddy_loss_nms_rad * omega_avg * omega_avg;
            // Mechanical friction excludes iron_loss_nm portion already counted in p_core.
            let mech_fric_share = if tau_fric_cap > MIN_REG_EPS {
                ((tau_fric_cap - self.motor.iron_loss_nm).max(0.0)) / tau_fric_cap
            } else {
                0.0
            };
            let p_fric_mech = (tau_fric_applied * omega_avg).abs() * mech_fric_share
                + b_grease * omega_avg * omega_avg;
            let p_struct_damp = sm_mid_final.c_eff * ddelta_mid * ddelta_mid;
            let _ = ddelta_0;

            // 7. Exact exponential lumped winding thermal update.
            let temp_next = if self.motor.r_th_k_per_w > 0.0 {
                let p_heat = p_copper
                    + p_core
                    + self.motor.gear_heat_fraction * (p_fric_mech + p_struct_damp + hyst_diss_sub / h);
                let tau_th = self.motor.r_th_k_per_w * self.motor.c_th_j_per_k;
                let t_eq = self.motor.t_amb_k + self.motor.r_th_k_per_w * p_heat;
                let ratio_th = h / tau_th;
                let t_new = cur.winding_temp_k * det::exp(-ratio_th) + t_eq * (-det::expm1(-ratio_th));
                t_new.max(1.0)
            } else {
                cur.winding_temp_k
            };

            sum_tau_out += tau_out_sub;
            sum_tau_em += tau_em;
            sum_current += current_a;
            copper_loss_j += p_copper * h;
            core_loss_j += p_core * h;
            friction_dissipated_j += p_fric_mech * h;
            hysteresis_dissipated_j += hyst_diss_sub;
            structural_damping_dissipated_j += p_struct_damp * h;
            electrical_input_j += (p_copper + tau_em * omega_avg) * h;
            let out_work_sub = tau_out_sub * qd_out * h;
            output_mechanical_work_j += out_work_sub;
            net_output_power_acc += out_work_sub;

            cur = DrivetrainState {
                motor_pos_rad: theta_next,
                motor_vel_rad_s: omega_next,
                hysteresis_z: z_next,
                winding_temp_k: temp_next,
            };
        }

        let q_end = q_out + qd_out * dt_s;
        let end_eval = self.evaluate_output(&cur, q_end, qd_out)?;
        let inv_n_sub = 1.0 / (n_sub as f64);
        let receipt = DrivetrainStepReceipt {
            output_torque_nm: sum_tau_out * inv_n_sub,
            end_output_torque_nm: end_eval.output_torque_nm,
            motor_em_torque_nm: sum_tau_em * inv_n_sub,
            motor_current_a: sum_current * inv_n_sub,
            transmission_deflection: end_eval.deflection,
            kte_error: end_eval.kte_error,
            moment_arm: end_eval.moment_arm,
            output_tangent_stiffness: end_eval.output_tangent_stiffness,
            output_tangent_damping: end_eval.output_tangent_damping,
            motor_kinetic_j: 0.5
                * self.motor.rotor_inertia_kg_m2
                * cur.motor_vel_rad_s
                * cur.motor_vel_rad_s,
            elastic_stored_j: end_eval.elastic_stored_j,
            hysteresis_stored_j: end_eval.hysteresis_stored_j,
            copper_loss_j,
            core_loss_j,
            friction_dissipated_j,
            hysteresis_dissipated_j,
            structural_damping_dissipated_j,
            electrical_input_j,
            output_mechanical_work_j,
            thermal_derating_factor: self.motor.thermal_derating(cur.winding_temp_k),
            substeps: n_sub,
            in_backlash_or_slack: end_eval.in_backlash_or_slack,
            is_backdriving: net_output_power_acc < -MIN_REG_EPS,
            is_sticking: end_sticking,
            voltage_limited: any_voltage_limited,
            ratcheting_or_overload_clipped: any_clipped || end_eval.ratcheting_or_overload_clipped,
        };
        Ok((cur, receipt))
    }

    // -------------------------------------------------------------------------
    // Representative real-world robotics actuator presets (public catalog &
    // robotics-literature parameter classes; honest Estimate authority).
    // -------------------------------------------------------------------------

    /// Representative Harmonic Drive AG CSF-20-100-2UH class strain-wave actuator
    /// (`N = 100`, 3-stage catalog flexspline stiffness `1.6e4 / 2.2e4 / 2.9e4 N·m/rad`,
    /// `2x` & `4x` KTE ripple, Dahl hysteresis, asymmetric 80%/65% efficiency,
    /// cold-grease viscosity sensitivity, 147 N·m ratcheting torque limit).
    #[must_use]
    pub fn harmonic_drive_csf_20_100() -> Self {
        Self {
            motor: PmsmMotorParams {
                rotor_inertia_kg_m2: 3.5e-5,
                torque_constant_nm_per_a: 0.095,
                back_emf_v_s_per_rad: 0.095,
                phase_resistance_ohm: 0.42,
                q_inductance_h: 3.2e-4,
                pole_pairs: 10.0,
                bus_voltage_v: 48.0,
                peak_current_a: 18.0,
                continuous_current_a: 7.5,
                iron_loss_nm: 0.008,
                eddy_loss_nms_rad: 1.5e-5,
                cogging: [
                    CoggingHarmonic {
                        order: 20.0,
                        amplitude_nm: 0.006,
                        phase_rad: 0.0,
                    },
                    CoggingHarmonic::default(),
                ],
                cogging_count: 1,
                copper_alpha_per_k: COPPER_ALPHA_PER_K,
                t_ref_k: KELVIN_AT_20C,
                r_th_k_per_w: 2.2,
                c_th_j_per_k: 95.0,
                t_amb_k: KELVIN_AT_25C,
                t_derate_start_k: 373.15, // 100 °C
                t_shutdown_k: 408.15,     // 135 °C
                gear_heat_fraction: 0.35,
            },
            friction: MotorFrictionParams {
                coulomb_nm: 0.035,
                static_nm: 0.055,
                stribeck_vel_rad_s: 4.0,
                viscous_nms_rad: 1.4e-4,
                grease_temp_beta_per_k: 0.025,
                t_ref_k: KELVIN_AT_25C,
            },
            transmission: TransmissionKind::HarmonicDrive {
                ratio: 100.0,
                compliance: ComplianceLaw::PiecewiseThreeStage {
                    k1: 16_000.0,
                    k2: 22_000.0,
                    k3: 29_000.0,
                    theta1: 4.5e-4,
                    theta2: 1.6e-3,
                },
                structural_damping: 3.5,
                hysteresis_stiffness: 1_800.0,
                hysteresis_torque: 1.6,
                kte: [
                    // ~1.0 arcmin (~2.91e-4 rad) dominant 2x wave-generator ripple + 4x harmonic.
                    KteHarmonic {
                        order: 2.0,
                        amplitude: 2.91e-4,
                        phase_rad: 0.0,
                    },
                    KteHarmonic {
                        order: 4.0,
                        amplitude: 6.5e-5,
                        phase_rad: 0.4,
                    },
                    KteHarmonic::default(),
                    KteHarmonic::default(),
                ],
                kte_count: 2,
                efficiency_fwd: 0.80,
                efficiency_back: 0.65,
                ratcheting_torque_nm: Some(147.0),
            },
            max_substeps: DEFAULT_MAX_DRIVETRAIN_SUBSTEPS,
        }
    }

    /// Representative Tesla Optimus–class rotary shoulder/waist strain-wave actuator
    /// (`N = 100`, high-torque-density frameless PMSM on 52 V bus, progressive cubic
    /// flexspline stiffness, 2x KTE ripple, Dahl hysteresis, ~110–180 N·m peak class).
    #[must_use]
    pub fn optimus_rotary_shoulder_class() -> Self {
        Self {
            motor: PmsmMotorParams {
                rotor_inertia_kg_m2: 4.8e-5,
                torque_constant_nm_per_a: 0.11,
                back_emf_v_s_per_rad: 0.11,
                phase_resistance_ohm: 0.28,
                q_inductance_h: 2.6e-4,
                pole_pairs: 14.0,
                bus_voltage_v: 52.0,
                peak_current_a: 20.0,
                continuous_current_a: 8.5,
                iron_loss_nm: 0.01,
                eddy_loss_nms_rad: 1.8e-5,
                cogging: [
                    CoggingHarmonic {
                        order: 28.0,
                        amplitude_nm: 0.008,
                        phase_rad: 0.0,
                    },
                    CoggingHarmonic::default(),
                ],
                cogging_count: 1,
                copper_alpha_per_k: COPPER_ALPHA_PER_K,
                t_ref_k: KELVIN_AT_20C,
                r_th_k_per_w: 1.8,
                c_th_j_per_k: 130.0,
                t_amb_k: KELVIN_AT_25C,
                t_derate_start_k: 373.15,
                t_shutdown_k: 413.15,
                gear_heat_fraction: 0.4,
            },
            friction: MotorFrictionParams {
                coulomb_nm: 0.04,
                static_nm: 0.062,
                stribeck_vel_rad_s: 3.5,
                viscous_nms_rad: 1.6e-4,
                grease_temp_beta_per_k: 0.022,
                t_ref_k: KELVIN_AT_25C,
            },
            transmission: TransmissionKind::HarmonicDrive {
                ratio: 100.0,
                compliance: ComplianceLaw::Cubic {
                    k1: 20_000.0,
                    k3: 4.5e9,
                },
                structural_damping: 4.2,
                hysteresis_stiffness: 2_200.0,
                hysteresis_torque: 2.0,
                kte: [
                    KteHarmonic {
                        order: 2.0,
                        amplitude: 2.4e-4,
                        phase_rad: 0.0,
                    },
                    KteHarmonic {
                        order: 4.0,
                        amplitude: 5.5e-5,
                        phase_rad: 0.3,
                    },
                    KteHarmonic::default(),
                    KteHarmonic::default(),
                ],
                kte_count: 2,
                efficiency_fwd: 0.82,
                efficiency_back: 0.68,
                ratcheting_torque_nm: Some(180.0),
            },
            max_substeps: DEFAULT_MAX_DRIVETRAIN_SUBSTEPS,
        }
    }

    /// Representative Tesla Optimus–class inverted planetary roller screw linear knee
    /// actuator coupled through a triangle-law crank-slider linkage (`lead = 2.0 mm/rev`,
    /// `d_m = 12 mm`, rolling thread `mu = 0.012` -> ~82%/78% forward/backdrive efficiency,
    /// `8 kN` peak force, `280 mm / 55 mm` knee linkage lever geometry).
    #[must_use]
    pub fn optimus_linear_knee_roller_screw_class() -> Self {
        Self {
            motor: PmsmMotorParams {
                rotor_inertia_kg_m2: 6.5e-5,
                torque_constant_nm_per_a: 0.085,
                back_emf_v_s_per_rad: 0.085,
                phase_resistance_ohm: 0.16,
                q_inductance_h: 1.8e-4,
                pole_pairs: 14.0,
                bus_voltage_v: 52.0,
                peak_current_a: 38.0,
                continuous_current_a: 14.0,
                iron_loss_nm: 0.012,
                eddy_loss_nms_rad: 2.0e-5,
                cogging: [
                    CoggingHarmonic {
                        order: 28.0,
                        amplitude_nm: 0.01,
                        phase_rad: 0.0,
                    },
                    CoggingHarmonic::default(),
                ],
                cogging_count: 1,
                copper_alpha_per_k: COPPER_ALPHA_PER_K,
                t_ref_k: KELVIN_AT_20C,
                r_th_k_per_w: 1.5,
                c_th_j_per_k: 180.0,
                t_amb_k: KELVIN_AT_25C,
                t_derate_start_k: 373.15,
                t_shutdown_k: 413.15,
                gear_heat_fraction: 0.45,
            },
            friction: MotorFrictionParams {
                coulomb_nm: 0.028,
                static_nm: 0.04,
                stribeck_vel_rad_s: 5.0,
                viscous_nms_rad: 9.0e-5,
                grease_temp_beta_per_k: 0.015,
                t_ref_k: KELVIN_AT_25C,
            },
            transmission: TransmissionKind::RollerOrBallScrew {
                lead_m_per_rev: 0.002,
                pitch_diameter_m: 0.012,
                thread_friction_mu: 0.010,
                preload_force_n: 120.0,
                axial_stiffness_n_per_m: 1.8e7,
                axial_damping_ns_per_m: 2_500.0,
                axial_backlash_half_m: 0.0,
                linkage: LinkageKinematics::TriangleCrank {
                    pivot_to_base_m: 0.28,
                    pivot_to_clevis_m: 0.055,
                    neutral_angle_rad: 1.35,
                    sign: 1.0,
                },
                peak_force_n: Some(8_000.0),
            },
            max_substeps: DEFAULT_MAX_DRIVETRAIN_SUBSTEPS,
        }
    }

    /// Representative Unitree G1 / M107-class quasi-direct-drive (QDD) planetary knee/hip
    /// actuator (`N = 9.0`, 48 V frameless BLDC, ~120 N·m peak torque, 95%/93% bidirectional
    /// efficiency, ultra-low backdrive drag, 0.12° half-backlash, 21-tooth mesh ripple).
    #[must_use]
    pub fn unitree_g1_qdd_knee_class() -> Self {
        Self {
            motor: PmsmMotorParams {
                rotor_inertia_kg_m2: 1.4e-4,
                torque_constant_nm_per_a: 0.145,
                back_emf_v_s_per_rad: 0.145,
                phase_resistance_ohm: 0.14,
                q_inductance_h: 1.4e-4,
                pole_pairs: 21.0,
                bus_voltage_v: 48.0,
                peak_current_a: 95.0,
                continuous_current_a: 32.0,
                iron_loss_nm: 0.015,
                eddy_loss_nms_rad: 2.5e-5,
                cogging: [
                    CoggingHarmonic {
                        order: 42.0,
                        amplitude_nm: 0.018,
                        phase_rad: 0.0,
                    },
                    CoggingHarmonic::default(),
                ],
                cogging_count: 1,
                copper_alpha_per_k: COPPER_ALPHA_PER_K,
                t_ref_k: KELVIN_AT_20C,
                r_th_k_per_w: 1.4,
                c_th_j_per_k: 160.0,
                t_amb_k: KELVIN_AT_25C,
                t_derate_start_k: 368.15, // 95 °C
                t_shutdown_k: 403.15,     // 130 °C
                gear_heat_fraction: 0.25,
            },
            friction: MotorFrictionParams {
                coulomb_nm: 0.012,
                static_nm: 0.018,
                stribeck_vel_rad_s: 2.5,
                viscous_nms_rad: 4.5e-5,
                grease_temp_beta_per_k: 0.008,
                t_ref_k: KELVIN_AT_25C,
            },
            transmission: TransmissionKind::PlanetaryQdd {
                ratio: 9.0,
                compliance: ComplianceLaw::Cubic {
                    k1: 14_000.0,
                    k3: 0.0,
                },
                structural_damping: 1.8,
                backlash_half_rad: 0.00105, // ~0.06 deg half-deadzone (0.12 deg total)
                efficiency_fwd: 0.95,
                efficiency_back: 0.93,
                mesh_ripple_order: 21.0,
                mesh_ripple_fraction: 0.015,
                peak_torque_nm: Some(120.0),
            },
            max_substeps: DEFAULT_MAX_DRIVETRAIN_SUBSTEPS,
        }
    }

    /// Representative Unitree Go2 / A1-class compact quadruped QDD hip/thigh actuator
    /// (`N = 6.33`, 28.8 V bus, ~45 N·m peak torque, 96%/94% bidirectional efficiency,
    /// `< 0.2 N·m` unpowered backdrive torque).
    #[must_use]
    pub fn unitree_go2_qdd_hip_class() -> Self {
        Self {
            motor: PmsmMotorParams {
                rotor_inertia_kg_m2: 6.8e-5,
                torque_constant_nm_per_a: 0.118,
                back_emf_v_s_per_rad: 0.118,
                phase_resistance_ohm: 0.18,
                q_inductance_h: 1.2e-4,
                pole_pairs: 21.0,
                bus_voltage_v: 28.8,
                peak_current_a: 62.0,
                continuous_current_a: 20.0,
                iron_loss_nm: 0.008,
                eddy_loss_nms_rad: 1.5e-5,
                cogging: [
                    CoggingHarmonic {
                        order: 42.0,
                        amplitude_nm: 0.010,
                        phase_rad: 0.0,
                    },
                    CoggingHarmonic::default(),
                ],
                cogging_count: 1,
                copper_alpha_per_k: COPPER_ALPHA_PER_K,
                t_ref_k: KELVIN_AT_20C,
                r_th_k_per_w: 2.0,
                c_th_j_per_k: 95.0,
                t_amb_k: KELVIN_AT_25C,
                t_derate_start_k: 363.15,
                t_shutdown_k: 398.15,
                gear_heat_fraction: 0.20,
            },
            friction: MotorFrictionParams {
                coulomb_nm: 0.007,
                static_nm: 0.011,
                stribeck_vel_rad_s: 2.0,
                viscous_nms_rad: 2.8e-5,
                grease_temp_beta_per_k: 0.006,
                t_ref_k: KELVIN_AT_25C,
            },
            transmission: TransmissionKind::PlanetaryQdd {
                ratio: 6.33,
                compliance: ComplianceLaw::Cubic {
                    k1: 9_500.0,
                    k3: 0.0,
                },
                structural_damping: 1.2,
                backlash_half_rad: 0.0014,
                efficiency_fwd: 0.96,
                efficiency_back: 0.94,
                mesh_ripple_order: 18.0,
                mesh_ripple_fraction: 0.012,
                peak_torque_nm: Some(45.0),
            },
            max_substeps: DEFAULT_MAX_DRIVETRAIN_SUBSTEPS,
        }
    }

    /// Representative heavy humanoid / industrial cycloidal reducer (`N = 35`, Hertzian
    /// cubic pin-roller compliance, `1x` eccentric-cam ripple, 86%/74% efficiency,
    /// `260 N·m` shock-load rating).
    #[must_use]
    pub fn cycloidal_hip_class() -> Self {
        Self {
            motor: PmsmMotorParams {
                rotor_inertia_kg_m2: 1.1e-4,
                torque_constant_nm_per_a: 0.13,
                back_emf_v_s_per_rad: 0.13,
                phase_resistance_ohm: 0.20,
                q_inductance_h: 2.0e-4,
                pole_pairs: 14.0,
                bus_voltage_v: 48.0,
                peak_current_a: 55.0,
                continuous_current_a: 20.0,
                iron_loss_nm: 0.012,
                eddy_loss_nms_rad: 2.0e-5,
                cogging: [CoggingHarmonic::default(); MAX_COGGING_HARMONICS],
                cogging_count: 0,
                copper_alpha_per_k: COPPER_ALPHA_PER_K,
                t_ref_k: KELVIN_AT_20C,
                r_th_k_per_w: 1.5,
                c_th_j_per_k: 175.0,
                t_amb_k: KELVIN_AT_25C,
                t_derate_start_k: 373.15,
                t_shutdown_k: 408.15,
                gear_heat_fraction: 0.30,
            },
            friction: MotorFrictionParams {
                coulomb_nm: 0.032,
                static_nm: 0.048,
                stribeck_vel_rad_s: 3.0,
                viscous_nms_rad: 1.1e-4,
                grease_temp_beta_per_k: 0.015,
                t_ref_k: KELVIN_AT_25C,
            },
            transmission: TransmissionKind::CycloidalDrive {
                ratio: 35.0,
                compliance: ComplianceLaw::Cubic {
                    k1: 28_000.0,
                    k3: 8.0e9,
                },
                structural_damping: 5.0,
                backlash_half_rad: 3.0e-4,
                kte: [
                    KteHarmonic {
                        order: 1.0,
                        amplitude: 1.8e-4,
                        phase_rad: 0.0,
                    },
                    KteHarmonic::default(),
                    KteHarmonic::default(),
                    KteHarmonic::default(),
                ],
                kte_count: 1,
                efficiency_fwd: 0.86,
                efficiency_back: 0.74,
                shock_torque_nm: Some(260.0),
            },
            max_substeps: DEFAULT_MAX_DRIVETRAIN_SUBSTEPS,
        }
    }

    /// Representative dexterous-hand tendon actuator (Tesla Optimus–class finger drive:
    /// micro-BLDC + high-ratio self-locking worm/lead pre-stage + Capstan guide wrap +
    /// unilateral pull-only compliant UHMWPE tendon).
    #[must_use]
    pub fn optimus_hand_tendon_class() -> Self {
        Self {
            motor: PmsmMotorParams {
                rotor_inertia_kg_m2: 1.2e-6,
                torque_constant_nm_per_a: 0.016,
                back_emf_v_s_per_rad: 0.016,
                phase_resistance_ohm: 1.4,
                q_inductance_h: 1.5e-4,
                pole_pairs: 4.0,
                bus_voltage_v: 24.0,
                peak_current_a: 4.5,
                continuous_current_a: 1.8,
                iron_loss_nm: 0.0005,
                eddy_loss_nms_rad: 1.0e-6,
                cogging: [CoggingHarmonic::default(); MAX_COGGING_HARMONICS],
                cogging_count: 0,
                copper_alpha_per_k: COPPER_ALPHA_PER_K,
                t_ref_k: KELVIN_AT_20C,
                r_th_k_per_w: 8.5,
                c_th_j_per_k: 18.0,
                t_amb_k: KELVIN_AT_25C,
                t_derate_start_k: 363.15,
                t_shutdown_k: 398.15,
                gear_heat_fraction: 0.4,
            },
            friction: MotorFrictionParams {
                coulomb_nm: 0.0012,
                static_nm: 0.0020,
                stribeck_vel_rad_s: 6.0,
                viscous_nms_rad: 5.0e-6,
                grease_temp_beta_per_k: 0.01,
                t_ref_k: KELVIN_AT_25C,
            },
            transmission: TransmissionKind::SeriesElasticTendon {
                pre_ratio: 20.0,
                pulley_radius_m: 0.006,
                spring_stiffness: 18_000.0,
                spring_damping: 12.0,
                tension_only: true,
                capstan_mu: 0.12,
                capstan_wrap_rad: 1.2,
                efficiency_fwd: 0.62,
                efficiency_back: 0.0, // self-locking worm pre-stage holds finger grip at 0 power
                max_tension_n: Some(120.0),
            },
            max_substeps: DEFAULT_MAX_DRIVETRAIN_SUBSTEPS,
        }
    }
}

fn validate_command(command: &DrivetrainCommand) -> Result<(), ControlError> {
    match *command {
        DrivetrainCommand::JointTorque(v)
        | DrivetrainCommand::MotorTorqueNm(v)
        | DrivetrainCommand::MotorCurrentA(v) => {
            if !v.is_finite() {
                return Err(ControlError::InvalidSample {
                    what: "drivetrain scalar command must be finite",
                });
            }
            Ok(())
        }
        DrivetrainCommand::JointPd {
            target_q,
            target_qd,
            kp,
            kd,
            ff_torque,
        }
        | DrivetrainCommand::MotorEncoderPd {
            target_q,
            target_qd,
            kp_joint: kp,
            kd_joint: kd,
            ff_torque,
        } => {
            if !(target_q.is_finite()
                && target_qd.is_finite()
                && kp.is_finite()
                && kp >= 0.0
                && kd.is_finite()
                && kd >= 0.0
                && ff_torque.is_finite())
            {
                return Err(ControlError::InvalidSample {
                    what: "PD command requires finite targets/ff and nonnegative kp, kd",
                });
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn requested_motor_torque(
    command: DrivetrainCommand,
    motor: &PmsmMotorParams,
    transmission: &TransmissionKind,
    ratio: f64,
    moment_arm: f64,
    q_out: f64,
    qd_out: f64,
    x_enc: f64,
    xd_enc: f64,
) -> Result<f64, ControlError> {
    let eff_ratio = if moment_arm.abs() > 1.0e-9 {
        ratio * moment_arm
    } else {
        ratio
    };
    let tau = match command {
        DrivetrainCommand::JointTorque(tau_j) => tau_j / eff_ratio,
        DrivetrainCommand::MotorTorqueNm(tau_m) => tau_m,
        DrivetrainCommand::MotorCurrentA(i_a) => i_a * motor.torque_constant_nm_per_a,
        DrivetrainCommand::JointPd {
            target_q,
            target_qd,
            kp,
            kd,
            ff_torque,
        } => {
            let tau_j = kp * (target_q - q_out) + kd * (target_qd - qd_out) + ff_torque;
            tau_j / eff_ratio
        }
        DrivetrainCommand::MotorEncoderPd {
            target_q,
            target_qd,
            kp_joint,
            kd_joint,
            ff_torque,
        } => {
            // Motor encoder measures ideal `theta_m / N` (blind to downstream flexspline twist
            // and KTE ripple). Map `target_q`/`target_qd` through linkage kinematics when present.
            let (x_target, r_target, _) = transmission.linkage().eval(target_q)?;
            let xd_target = r_target * target_qd;
            let inv_r = if moment_arm.abs() > 1.0e-9 {
                1.0 / moment_arm
            } else {
                1.0
            };
            let q_err = (x_target - x_enc) * inv_r;
            let qd_err = (xd_target - xd_enc) * inv_r;
            let tau_j = kp_joint * q_err + kd_joint * qd_err + ff_torque;
            tau_j / eff_ratio
        }
    };
    Ok(tau)
}
