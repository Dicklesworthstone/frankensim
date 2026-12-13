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

#[cfg(feature = "component")]
use core::num::NonZeroUsize;
#[cfg(feature = "component")]
use fs_exec::Cx;
#[cfg(feature = "component")]
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
#[cfg(feature = "component")]
use fs_ports::component::{Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt};
#[cfg(feature = "component")]
use fs_ports::{PortKind, StableId};

/// Maximum number of Fourier modes in a kinematic transmission error (KTE) model.
pub const MAX_KTE_HARMONICS: usize = 4;

/// Maximum number of cogging torque harmonics on the motor rotor.
pub const MAX_COGGING_HARMONICS: usize = 2;

/// Default maximum internal stability substeps per outer `step` call.
pub const DEFAULT_MAX_DRIVETRAIN_SUBSTEPS: usize = 64;

/// Reversible temperature coefficient of remanent flux density `B_r(T)` for sintered
/// NdFeB permanent magnets (N48H/N52SH class: `-0.11 %/K`).
pub const NDFEB_MAGNET_ALPHA_PER_K: f64 = 0.0011;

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

    /// Maximum piecewise/linear stiffness segment for conservative stability substep sizing.
    #[must_use]
    pub fn max_linear_stiffness(&self) -> f64 {
        match *self {
            Self::Cubic { k1, .. } => k1,
            Self::PiecewiseThreeStage { k1, k2, k3, .. } => k1.max(k2).max(k3),
        }
    }

    /// Exact positive deflection `d_lim > 0` where `self.eval(d_lim).0 == limit` (`limit > 0`).
    #[must_use]
    pub fn deflection_at_limit(&self, limit: f64) -> f64 {
        let lim = limit.max(0.0);
        if lim == 0.0 {
            return 0.0;
        }
        match *self {
            Self::Cubic { k1, k3 } => {
                let mut x = lim / k1;
                if k3 <= 0.0 {
                    return x;
                }
                while k1 * x + k3 * x * x * x > 4.0 * lim && x > 0.0 {
                    x *= 0.5;
                }
                for _ in 0..12 {
                    let x2 = x * x;
                    let res = k1 * x + k3 * x2 * x - lim;
                    if res.abs() <= 1.0e-15 * lim {
                        break;
                    }
                    let df = k1 + 3.0 * k3 * x2;
                    x -= res / df;
                    if x < 0.0 {
                        x = 0.0;
                    }
                }
                x
            }
            Self::PiecewiseThreeStage {
                k1,
                k2,
                k3,
                theta1,
                theta2,
            } => {
                let f1 = k1 * theta1;
                if lim <= f1 {
                    lim / k1
                } else {
                    let f2 = f1 + k2 * (theta2 - theta1);
                    if lim <= f2 {
                        theta1 + (lim - f1) / k2
                    } else {
                        theta2 + (lim - f2) / k3
                    }
                }
            }
        }
    }

    /// Evaluate `(force_or_torque, tangent_stiffness, stored_energy_j, elastic_capped)` with an
    /// optional `C¹` elastic-plastic / ratcheting overload plateau at `±limit` (`dU/dd == F`
    /// identically everywhere). Bit-identical to [`Self::eval`] whenever `|F(d)| <= limit`.
    #[must_use]
    pub fn eval_capped(&self, d: f64, limit: Option<f64>) -> (f64, f64, f64, bool) {
        let (f, k, u) = self.eval(d);
        let Some(lim) = limit else {
            return (f, k, u, false);
        };
        if f.abs() <= lim {
            return (f, k, u, false);
        }
        let s = if d < 0.0 { -1.0 } else { 1.0 };
        let d_lim = self.deflection_at_limit(lim);
        let (_, _, u_lim) = self.eval(d_lim);
        let u_cap = u_lim + lim * (d.abs() - d_lim);
        (s * lim, 0.0, u_cap, true)
    }
}

/// Kinematic mapping between the joint coordinate `q_out` and the linear actuator coordinate.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum LinkageKinematics {
    /// Direct 1:1 coupling (`x_act = q_out`, moment arm `r = 1.0`).
    #[default]
    Direct,
    /// Constant-radius pulley / tendon drum coupling a linear cable to a revolute joint
    /// (`x_act = sign * radius_m * q_out`, `r = sign * radius_m`, `dr/dq = 0`).
    ///
    /// Use `sign = +1.0` for a flexor tendon pulling `+q_out` and `sign = -1.0` for an
    /// antagonistic extensor tendon pulling `-q_out` on the same joint.
    Pulley {
        /// Joint pulley / tendon moment-arm radius `[m]` (`> 0`).
        radius_m: f64,
        /// Pull direction sign (`+1.0` flexor or `-1.0` extensor).
        sign: f64,
    },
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
            Self::Pulley { radius_m, sign } => {
                if !(radius_m.is_finite() && radius_m > 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "pulley linkage radius_m must be finite and > 0",
                    });
                }
                if sign != 1.0 && sign != -1.0 {
                    return Err(ControlError::InvalidParameter {
                        what: "pulley linkage sign must be +1.0 or -1.0",
                    });
                }
                Ok(())
            }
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
            Self::Pulley { radius_m, sign } => {
                let r = sign * radius_m;
                Ok((r * q_out, r, 0.0))
            }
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
        /// Output-side linkage (`Direct` for prismatic cable/rotary SEA, `Pulley` for revolute
        /// finger joints including antagonistic flexor/extensor pairs).
        linkage: LinkageKinematics,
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
    /// Optional d-axis inductance `L_d` `[H]` (`0.0` = isotropic SPM fallback `L_d = L_q`;
    /// `> 0.0` with `L_d < L_q` models Interior Permanent Magnet (IPM) magnetic saliency,
    /// enabling reluctance torque `p * (L_d - L_q) * i_d * i_q`, closed-form MTPA, and
    /// exact tilted `dq` voltage ellipses).
    pub d_inductance_h: f64,
    /// Magnetic pole pairs `p` (`>= 1.0`, electrical speed `omega_e = p * omega_m`).
    pub pole_pairs: f64,
    /// Available DC bus voltage `V_bus` `[V]` (`> 0`).
    pub bus_voltage_v: f64,
    /// Peak short-duration q-axis current limit `I_peak` `[A]` (`> 0`).
    pub peak_current_a: f64,
    /// Continuous rated current `I_cont` `[A]` (`> 0`, `<= peak_current_a`). In every preset of
    /// this module it is the q-axis current a stalled joint can hold in still air at `t_amb_k`
    /// with the winding at or below `t_derate_start_k` ([`Self::steady_winding_temp_k`]); a
    /// nameplate figure that needs forced cooling belongs with the lower `r_th_k_per_w` of that
    /// cooling. No dynamics read it: the winding temperature alone derates the current.
    pub continuous_current_a: f64,
    /// Soft magnetic iron-saturation scale current `I_sat` `[A]` (`0.0` = ideal linear
    /// `tau_em = K_t * i`; `> 0.0` applies smooth saturation
    /// `tau_em = K_t * i / sqrt(1 + (i / I_sat)²)`).
    pub magnetic_saturation_current_a: f64,
    /// Closed-loop FOC q-axis current bandwidth `f_c` `[Hz]` (`0.0` = instantaneous
    /// algebraic current; `> 0.0` integrates dynamic RL current `L_q di/dt + R(T) i = v_q - E`
    /// subject to exact `dq` DC-bus voltage headroom).
    pub current_loop_bandwidth_hz: f64,
    /// Maximum negative d-axis FOC field-weakening current magnitude `I_fw_max` `[A]`
    /// (`0.0` = pure MTPA `i_d = 0`; `> 0.0`, `<= peak_current_a` allows exact SPM
    /// `dq` flux weakening `i_d in [-I_fw_max, 0]` to extend high-speed torque beyond
    /// `V_bus / K_e` at the exact copper-loss cost `i_d² R(T)`).
    pub max_field_weakening_current_a: f64,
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
    /// Permanent-magnet reversible thermal remanence coefficient `alpha_Br` `[1/K]`
    /// (`>= 0`, `<= 0.01`; `0.0` = temperature-invariant `K_t`/`K_e`; typical NdFeB
    /// N48H/N52SH is `0.0011` `[1/K]`, scaling both `K_t(T)` and `K_e(T)` identically
    /// while preserving exact SI reciprocity and First-Law energy closure).
    pub magnet_alpha_per_k: f64,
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
        if !(self.d_inductance_h.is_finite() && self.d_inductance_h >= 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "d_inductance_h must be finite and >= 0",
            });
        }
        if self.d_inductance_h > 0.0 && self.q_inductance_h <= 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "d_inductance_h > 0 requires q_inductance_h > 0",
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
        if !(self.magnetic_saturation_current_a.is_finite()
            && self.magnetic_saturation_current_a >= 0.0)
        {
            return Err(ControlError::InvalidParameter {
                what: "magnetic_saturation_current_a must be finite and >= 0",
            });
        }
        if !(self.current_loop_bandwidth_hz.is_finite() && self.current_loop_bandwidth_hz >= 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "current_loop_bandwidth_hz must be finite and >= 0",
            });
        }
        if !(self.max_field_weakening_current_a.is_finite()
            && self.max_field_weakening_current_a >= 0.0
            && self.max_field_weakening_current_a <= self.peak_current_a)
        {
            return Err(ControlError::InvalidParameter {
                what: "max_field_weakening_current_a must satisfy 0 <= I_fw <= peak_current_a",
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
            && self.magnet_alpha_per_k.is_finite()
            && self.magnet_alpha_per_k >= 0.0
            && self.magnet_alpha_per_k <= 0.01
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

    /// Reversible permanent-magnet thermal flux scale factor `B_r(T) / B_r(T_ref)` in `[0.25, 1.25]`.
    #[must_use]
    pub fn magnet_flux_scale(&self, temp_k: f64) -> f64 {
        if self.magnet_alpha_per_k <= 0.0 {
            1.0
        } else {
            (1.0 - self.magnet_alpha_per_k * (temp_k - self.t_ref_k)).clamp(0.25, 1.25)
        }
    }

    /// Temperature-dependent motor torque constant `K_t(T)` `[N·m/A]`.
    #[must_use]
    pub fn torque_constant_at(&self, temp_k: f64) -> f64 {
        self.torque_constant_nm_per_a * self.magnet_flux_scale(temp_k)
    }

    /// Temperature-dependent motor back-EMF constant `K_e(T)` `[V·s/rad]`.
    #[must_use]
    pub fn back_emf_at(&self, temp_k: f64) -> f64 {
        self.back_emf_v_s_per_rad * self.magnet_flux_scale(temp_k)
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

    /// Winding temperature `[K]` a constant phase current settles at, from copper loss alone:
    /// `T = T_amb + R_th I² R(T)`, with `R(T)` rising linearly from `t_ref_k`. This is the steady
    /// state of a stalled joint; core and gear losses of a moving one come on top.
    ///
    /// `None` is thermal runaway: `R_th I² R_0 alpha >= 1`, where each kelvin adds more copper
    /// loss than the path to ambient sheds.
    #[must_use]
    pub fn steady_winding_temp_k(&self, current_a: f64) -> Option<f64> {
        let rise_at_ref = self.r_th_k_per_w * current_a * current_a * self.phase_resistance_ohm;
        let shed = 1.0 - rise_at_ref * self.copper_alpha_per_k;
        if shed > 0.0 {
            let ref_share = 1.0 - self.copper_alpha_per_k * self.t_ref_k;
            Some((self.t_amb_k + rise_at_ref * ref_share) / shed)
        } else {
            None
        }
    }

    /// Electromagnetic torque `tau_em(i_q)` `[N·m]` accounting for optional soft magnetic
    /// stator-tooth saturation (`tau = K_t * i / sqrt(1 + (i / I_sat)²)`).
    #[must_use]
    pub fn em_torque_from_current(&self, current_a: f64) -> f64 {
        if self.magnetic_saturation_current_a <= 0.0 {
            self.torque_constant_nm_per_a * current_a
        } else {
            let r = current_a / self.magnetic_saturation_current_a;
            self.torque_constant_nm_per_a * current_a / det::sqrt(1.0 + r * r)
        }
    }

    /// Exact analytical inverse of [`Self::em_torque_from_current`], mapping requested
    /// electromagnetic torque `[N·m]` to q-axis current `[A]` (saturated smoothly at
    /// `±peak_current_a` when `|tau_nm|` exceeds saturated peak capability).
    #[must_use]
    pub fn current_from_em_torque(&self, tau_nm: f64) -> f64 {
        if self.magnetic_saturation_current_a <= 0.0 {
            tau_nm / self.torque_constant_nm_per_a
        } else {
            let max_tau = self.em_torque_from_current(self.peak_current_a);
            if tau_nm >= max_tau {
                return self.peak_current_a;
            }
            if tau_nm <= -max_tau {
                return -self.peak_current_a;
            }
            let tau_asym = self.torque_constant_nm_per_a * self.magnetic_saturation_current_a;
            let u = tau_nm / tau_asym;
            let denom_sq = (1.0 - u * u).max(1.0e-12);
            (tau_nm / self.torque_constant_nm_per_a) / det::sqrt(denom_sq)
        }
    }

    /// Effective d-axis inductance `L_d` `[H]` (`self.d_inductance_h` when `> 0`,
    /// otherwise isotropic SPM `self.q_inductance_h`).
    #[must_use]
    pub fn effective_d_inductance_h(&self) -> f64 {
        if self.d_inductance_h > 0.0 {
            self.d_inductance_h
        } else {
            self.q_inductance_h
        }
    }

    /// Total `dq` electromagnetic torque `tau_em(i_d, i_q)` `[N·m]` at reference temperature
    /// `t_ref_k`, combining permanent-magnet torque (with optional iron saturation) and
    /// power-invariant IPM reluctance torque `p * (L_d - L_q) * i_d * i_q`.
    #[must_use]
    pub fn em_torque_from_dq(&self, i_d: f64, i_q: f64) -> f64 {
        self.em_torque_from_dq_at(i_d, i_q, self.t_ref_k)
    }

    /// Temperature-dependent permanent-magnet torque `tau_pm(i_q, T)` `[N·m]`.
    #[must_use]
    pub fn em_torque_from_current_at(&self, current_a: f64, temp_k: f64) -> f64 {
        self.em_torque_from_current(current_a) * self.magnet_flux_scale(temp_k)
    }

    /// Temperature-dependent total `dq` electromagnetic torque `tau_em(i_d, i_q, T)` `[N·m]`:
    /// permanent-magnet torque scales by `B_r(T) / B_r(T_ref)` while stator inductance
    /// reluctance torque `p * (L_d - L_q) * i_d * i_q` remains flux-independent.
    #[must_use]
    pub fn em_torque_from_dq_at(&self, i_d: f64, i_q: f64, temp_k: f64) -> f64 {
        let l_d = self.effective_d_inductance_h();
        let tau_pm = self.em_torque_from_current_at(i_q, temp_k);
        if (l_d - self.q_inductance_h).abs() <= 1.0e-18 || i_d == 0.0 {
            tau_pm
        } else {
            tau_pm + self.pole_pairs * (l_d - self.q_inductance_h) * i_d * i_q
        }
    }

    /// Temperature-dependent analytical inverse of [`Self::em_torque_from_current_at`].
    #[must_use]
    pub fn current_from_em_torque_at(&self, tau_nm: f64, temp_k: f64) -> f64 {
        let scale = self.magnet_flux_scale(temp_k);
        self.current_from_em_torque(tau_nm / scale)
    }

    /// Optimal IPM Maximum-Torque-Per-Ampere (MTPA) negative d-axis current `i_d <= 0` `[A]`
    /// for q-axis current `i_q` at temperature `temp_k`, bounded by
    /// `min(max_fw_a * derate, sqrt(I_lim² - i_q²))`.
    /// Returns `0.0` identically for isotropic SPM machines (`L_d >= L_q`) or `max_fw_a == 0`.
    #[must_use]
    pub fn mtpa_d_current_with_cap(
        &self,
        i_q: f64,
        temp_k: f64,
        max_fw_a: f64,
    ) -> f64 {
        let l_d = self.effective_d_inductance_h();
        let delta_l = self.q_inductance_h - l_d;
        if max_fw_a <= 0.0 || delta_l <= 1.0e-15 || i_q == 0.0 {
            return 0.0;
        }
        let derate = self.thermal_derating(temp_k);
        let i_lim = self.peak_current_a * derate;
        let i_fw_cap = (max_fw_a * derate).min(i_lim);
        let i_d_circle_max = det::sqrt((i_lim * i_lim - i_q * i_q).max(0.0)).min(i_fw_cap);
        if i_d_circle_max <= 0.0 {
            return 0.0;
        }
        let psi_m = self.torque_constant_at(temp_k) / (self.pole_pairs * delta_l);
        let iq2 = i_q * i_q;
        let i_d_opt = -2.0 * iq2 / (psi_m + det::sqrt(psi_m * psi_m + 4.0 * iq2));
        i_d_opt.clamp(-i_d_circle_max, 0.0)
    }

    /// Exact peak-torque operating point `(i_q_star >= 0, tau_max >= 0)` along the IPM MTPA +
    /// current-circle boundary `i_d² + i_q² <= i_rad²`, `i_d in [-i_fw_cap, 0]`.
    #[must_use]
    fn ipm_peak_torque_on_disk(
        &self,
        temp_k: f64,
        max_fw_a: f64,
        i_rad: f64,
    ) -> (f64, f64) {
        if i_rad <= 0.0 {
            return (0.0, 0.0);
        }
        let l_d = self.effective_d_inductance_h();
        let delta_l = self.q_inductance_h - l_d;
        let derate = self.thermal_derating(temp_k);
        let i_fw_cap = (max_fw_a * derate).min(i_rad);
        if i_fw_cap <= 0.0 || delta_l <= 1.0e-15 {
            return (i_rad, self.em_torque_from_current_at(i_rad, temp_k));
        }
        let eval_disk_tau = |iq_pos: f64| -> f64 {
            let iq = iq_pos.clamp(0.0, i_rad);
            let id_disk = det::sqrt((i_rad * i_rad - iq * iq).max(0.0)).min(i_fw_cap);
            // Peak torque on a fixed `i_q` slice always takes the most negative feasible `i_d`.
            self.em_torque_from_dq_at(-id_disk, iq, temp_k)
        };
        // Exact analytical unsaturated MTPA intersection with `i_d² + i_q² = i_rad²`:
        // `2 i_d² - psi_m i_d - i_rad² = 0`.
        let psi_m = self.torque_constant_at(temp_k) / (self.pole_pairs * delta_l);
        let id_peak =
            (-2.0 * i_rad * i_rad / (psi_m + det::sqrt(psi_m * psi_m + 8.0 * i_rad * i_rad)))
                .clamp(-i_fw_cap, 0.0);
        let iq_seed = det::sqrt((i_rad * i_rad - id_peak * id_peak).max(0.0));
        let mut best_iq = iq_seed;
        let mut best_tau = eval_disk_tau(iq_seed);
        let iq_min_cap = det::sqrt((i_rad * i_rad - i_fw_cap * i_fw_cap).max(0.0));
        for cand in [iq_min_cap, i_rad] {
            let t = eval_disk_tau(cand);
            if t > best_tau {
                best_tau = t;
                best_iq = cand;
            }
        }
        // Golden-section polish on `[iq_min_cap, i_rad]` to capture soft magnetic saturation too.
        let phi = 0.618_033_988_749_894_9_f64;
        let mut lo = iq_min_cap;
        let mut hi = i_rad;
        for _ in 0..20 {
            let c1 = hi - phi * (hi - lo);
            let c2 = lo + phi * (hi - lo);
            let f1 = eval_disk_tau(c1);
            let f2 = eval_disk_tau(c2);
            if f1 > best_tau {
                best_tau = f1;
                best_iq = c1;
            }
            if f2 > best_tau {
                best_tau = f2;
                best_iq = c2;
            }
            if f1 >= f2 {
                hi = c2;
            } else {
                lo = c1;
            }
        }
        (best_iq, best_tau)
    }

    /// Map requested electromagnetic torque `tau_nm` `[N·m]` to q-axis current `i_q` `[A]`
    /// along the exact IPM MTPA trajectory when `L_d < L_q` and `max_fw_a > 0`, falling back
    /// bit-identically to [`Self::current_from_em_torque_at`] for isotropic SPM machines.
    #[must_use]
    pub fn current_from_em_torque_mtpa(
        &self,
        tau_nm: f64,
        temp_k: f64,
        max_fw_a: f64,
    ) -> f64 {
        let l_d = self.effective_d_inductance_h();
        if max_fw_a <= 0.0 || self.q_inductance_h - l_d <= 1.0e-15 {
            return self.current_from_em_torque_at(tau_nm, temp_k);
        }
        let derate = self.thermal_derating(temp_k);
        let i_lim = self.peak_current_a * derate;
        if i_lim <= 0.0 || tau_nm == 0.0 {
            return 0.0;
        }
        let sgn = if tau_nm >= 0.0 { 1.0 } else { -1.0 };
        let target = tau_nm.abs();
        let eval_tau = |iq_pos: f64| -> f64 {
            let id = self.mtpa_d_current_with_cap(iq_pos, temp_k, max_fw_a);
            self.em_torque_from_dq_at(id, iq_pos, temp_k)
        };
        let (peak_iq, peak_tau) = self.ipm_peak_torque_on_disk(temp_k, max_fw_a, i_lim);
        // `mtpa_d_current_with_cap` can differ slightly from the disk boundary only if
        // `iq < peak_iq`; evaluate `eval_tau(peak_iq)` and check the exact MTPA curve peak.
        let mut best_iq = peak_iq;
        let mut best_tau = eval_tau(peak_iq);
        if peak_tau > best_tau {
            // Check slightly past `peak_iq` where `mtpa_d_current_with_cap` hits the circle boundary.
            let phi = 0.618_033_988_749_894_9_f64;
            let mut a = peak_iq;
            let mut b = i_lim;
            for _ in 0..16 {
                let c1 = b - phi * (b - a);
                let c2 = a + phi * (b - a);
                let f1 = eval_tau(c1);
                let f2 = eval_tau(c2);
                if f1 > best_tau {
                    best_tau = f1;
                    best_iq = c1;
                }
                if f2 > best_tau {
                    best_tau = f2;
                    best_iq = c2;
                }
                if f1 >= f2 {
                    b = c2;
                } else {
                    a = c1;
                }
            }
        }
        if target >= best_tau {
            return sgn * best_iq;
        }
        let mut lo = 0.0_f64;
        let mut hi = best_iq;
        for _ in 0..36 {
            let mid = 0.5 * (lo + hi);
            let tm = eval_tau(mid);
            if tm < target {
                lo = mid;
            } else {
                hi = mid;
            }
            if (hi - lo) <= 1.0e-12 * (1.0 + hi) {
                break;
            }
        }
        sgn * 0.5 * (lo + hi)
    }

    /// Exact minimum-loss negative d-axis FOC current `i_d <= 0` `[A]` satisfying the
    /// general IPM/SPM `dq` voltage ellipse
    /// `(R i_d - X_q i_q)² + (R i_q + E + X_d i_d)² <= V_bus²` (starting from the MTPA
    /// optimum when `L_d < L_q`, or `0.0` for isotropic SPM `L_d == L_q`), bounded by
    /// `|i_d| <= min(max_fw_a * derate, sqrt(I_lim² - i_q²))`.
    #[must_use]
    pub fn field_weakening_current_with_bus(
        &self,
        omega_m: f64,
        temp_k: f64,
        v_bus: f64,
        i_q: f64,
    ) -> f64 {
        self.field_weakening_current_with_bus_and_cap(
            omega_m,
            temp_k,
            v_bus,
            i_q,
            self.max_field_weakening_current_a,
        )
    }

    #[must_use]
    fn field_weakening_current_with_bus_and_cap(
        &self,
        omega_m: f64,
        temp_k: f64,
        v_bus: f64,
        i_q: f64,
        max_fw_a: f64,
    ) -> f64 {
        if max_fw_a <= 0.0 {
            return 0.0;
        }
        let i_d_base = self.mtpa_d_current_with_cap(i_q, temp_k, max_fw_a);
        let l_d = self.effective_d_inductance_h();
        if l_d <= 0.0 || omega_m == 0.0 {
            return i_d_base;
        }
        let derate = self.thermal_derating(temp_k);
        let i_lim = self.peak_current_a * derate;
        let i_fw_cap = (max_fw_a * derate).min(i_lim);
        let i_d_circle_max = det::sqrt((i_lim * i_lim - i_q * i_q).max(0.0)).min(i_fw_cap);
        if i_d_circle_max <= 0.0 {
            return 0.0;
        }
        let v_cap = v_bus.max(0.0);
        let r_t = self.resistance_at(temp_k);
        let x_q = self.pole_pairs * omega_m * self.q_inductance_h;
        let x_d = self.pole_pairs * omega_m * l_d;
        let bemf = self.back_emf_at(temp_k) * omega_m;
        let v_d0 = r_t * i_d_base - x_q * i_q;
        let v_q0 = r_t * i_q + bemf + x_d * i_d_base;
        if v_d0 * v_d0 + v_q0 * v_q0 <= v_cap * v_cap {
            return i_d_base;
        }
        let a = r_t * r_t + x_d * x_d;
        let b_half = x_d * bemf + r_t * (x_d - x_q) * i_q;
        let c = (r_t * i_q + bemf) * (r_t * i_q + bemf) + (x_q * i_q) * (x_q * i_q) - v_cap * v_cap;
        let disc = b_half * b_half - a * c;
        let i_d_req = if disc >= 0.0 {
            let sd = det::sqrt(disc);
            let i_lo_v = if b_half < 0.0 && c > 0.0 {
                // Cancellation-free Citardauq root when `-b_half > 0` and `c > 0`.
                c / (-b_half + sd)
            } else {
                (-b_half - sd) / a
            };
            let i_hi_v = if b_half > 0.0 && c > 0.0 {
                // Cancellation-free Citardauq root for small voltage-circle excess `c`.
                -c / (b_half + sd)
            } else {
                (-b_half + sd) / a
            };
            i_d_base.clamp(i_lo_v, i_hi_v)
        } else {
            -b_half / a
        };
        i_d_req.clamp(-i_d_circle_max, 0.0)
    }

    /// Feasible motor q-axis current interval `(i_min_a, i_max_a)` at rotor speed `omega_m`
    /// `[rad/s]`, winding temperature `temp_k` `[K]`, and DC bus voltage `v_bus` `[V]`,
    /// solving the exact `dq`-axis PMSM/IPM voltage ellipse (including optional FOC field
    /// weakening `i_d in [-max_field_weakening_current_a, 0]`).
    #[must_use]
    pub fn current_bounds_with_bus(&self, omega_m: f64, temp_k: f64, v_bus: f64) -> (f64, f64) {
        self.current_bounds_with_bus_and_fw(
            omega_m,
            temp_k,
            v_bus,
            self.max_field_weakening_current_a,
        )
    }

    #[must_use]
    fn current_bounds_with_bus_and_fw(
        &self,
        omega_m: f64,
        temp_k: f64,
        v_bus: f64,
        max_fw_a: f64,
    ) -> (f64, f64) {
        let derate = self.thermal_derating(temp_k);
        let i_lim = self.peak_current_a * derate;
        if i_lim <= 0.0 {
            return (0.0, 0.0);
        }
        let v_cap = v_bus.max(0.0);
        let r_t = self.resistance_at(temp_k);
        let l_d = self.effective_d_inductance_h();
        let x_q = self.pole_pairs * omega_m * self.q_inductance_h;
        let x_d = self.pole_pairs * omega_m * l_d;
        let bemf = self.back_emf_at(temp_k) * omega_m;
        let z2 = r_t * r_t + x_q * x_q;
        let i_fw_cap = (max_fw_a * derate).min(i_lim);
        if i_fw_cap <= 0.0 || l_d <= 0.0 || omega_m == 0.0 {
            let disc = r_t * r_t * v_cap * v_cap + x_q * x_q * (v_cap * v_cap - bemf * bemf);
            if disc >= 0.0 {
                let sd = det::sqrt(disc);
                let i_a = ((-r_t * bemf - sd) / z2).clamp(-i_lim, i_lim);
                let i_b = ((-r_t * bemf + sd) / z2).clamp(-i_lim, i_lim);
                return if i_a <= i_b { (i_a, i_b) } else { (i_b, i_a) };
            }
            // Overspeed beyond voltage-circle feasibility: uncontrolled body-diode regen clamp.
            let i_clamp = (-r_t * bemf / z2).clamp(-i_lim, i_lim);
            return (i_clamp, i_clamp);
        }

        // General salient IPM voltage ellipse `(R i_d - X_q i_q)^2 + (R i_q + E + X_d i_d)^2 <= V_bus^2`
        // intersected with the current disk `i_d^2 + i_q^2 <= I_lim^2` over `i_d in [-i_fw_cap, 0]`.
        if (l_d - self.q_inductance_h).abs() > 1.0e-15 {
            let slice_iq = |id: f64| -> Option<(f64, f64)> {
                let b_q = r_t * (bemf + (x_d - x_q) * id);
                let e_eff = bemf + x_d * id;
                let c_q = (r_t * id) * (r_t * id) + e_eff * e_eff - v_cap * v_cap;
                let disc = b_q * b_q - z2 * c_q;
                if disc < 0.0 {
                    return None;
                }
                let sd = det::sqrt(disc);
                let dy_i = det::sqrt((i_lim * i_lim - id * id).max(0.0));
                let lo = ((-b_q - sd) / z2).max(-dy_i);
                let hi = ((-b_q + sd) / z2).min(dy_i);
                if lo <= hi + 1.0e-12 {
                    Some((lo.min(hi), hi.max(lo)))
                } else {
                    None
                }
            };
            const N_GRID: usize = 16;
            let mut found = false;
            let mut best_lo = f64::INFINITY;
            let mut best_lo_id = 0.0_f64;
            let mut best_hi = f64::NEG_INFINITY;
            let mut best_hi_id = 0.0_f64;
            let id_min_v = (-x_d * bemf / (r_t * r_t + x_d * x_d)).clamp(-i_fw_cap, 0.0);
            for k in 0..=N_GRID {
                let id = -i_fw_cap * (k as f64 / N_GRID as f64);
                if let Some((lo, hi)) = slice_iq(id) {
                    if !found || lo < best_lo {
                        best_lo = lo;
                        best_lo_id = id;
                    }
                    if !found || hi > best_hi {
                        best_hi = hi;
                        best_hi_id = id;
                    }
                    found = true;
                }
            }
            if let Some((lo, hi)) = slice_iq(id_min_v) {
                if !found || lo < best_lo {
                    best_lo = lo;
                    best_lo_id = id_min_v;
                }
                if !found || hi > best_hi {
                    best_hi = hi;
                    best_hi_id = id_min_v;
                }
                found = true;
            }
            if found {
                let step = i_fw_cap / N_GRID as f64;
                // Deterministic golden-section refinement around maximizing/minimizing `i_d`.
                let phi = 0.618_033_988_749_894_9_f64;
                let mut a_hi = (best_hi_id - step).max(-i_fw_cap);
                let mut b_hi = (best_hi_id + step).min(0.0);
                for _ in 0..14 {
                    let c1 = b_hi - phi * (b_hi - a_hi);
                    let c2 = a_hi + phi * (b_hi - a_hi);
                    let f1 = slice_iq(c1).map_or(f64::NEG_INFINITY, |(_, h)| h);
                    let f2 = slice_iq(c2).map_or(f64::NEG_INFINITY, |(_, h)| h);
                    if f1 > best_hi {
                        best_hi = f1;
                    }
                    if f2 > best_hi {
                        best_hi = f2;
                    }
                    if f1 >= f2 {
                        b_hi = c2;
                    } else {
                        a_hi = c1;
                    }
                }
                let mut a_lo = (best_lo_id - step).max(-i_fw_cap);
                let mut b_lo = (best_lo_id + step).min(0.0);
                for _ in 0..14 {
                    let c1 = b_lo - phi * (b_lo - a_lo);
                    let c2 = a_lo + phi * (b_lo - a_lo);
                    let f1 = slice_iq(c1).map_or(f64::INFINITY, |(l, _)| l);
                    let f2 = slice_iq(c2).map_or(f64::INFINITY, |(l, _)| l);
                    if f1 < best_lo {
                        best_lo = f1;
                    }
                    if f2 < best_lo {
                        best_lo = f2;
                    }
                    if f1 <= f2 {
                        b_lo = c2;
                    } else {
                        a_lo = c1;
                    }
                }
                return (best_lo.clamp(-i_lim, i_lim), best_hi.clamp(-i_lim, i_lim));
            }
            let dy_i = det::sqrt((i_lim * i_lim - id_min_v * id_min_v).max(0.0));
            let b_q = r_t * (bemf + (x_d - x_q) * id_min_v);
            let i_clamp = (-b_q / z2).clamp(-dy_i, dy_i);
            return (i_clamp, i_clamp);
        }

        // Exact Euclidean intersection of current disk (center (0, 0), radius `i_lim`,
        // strip `i_d in [-i_fw_cap, 0]`) and SPM voltage disk (center `(id_c, iq_c)`,
        // radius `r_v = V_cap / sqrt(R² + X²)`).
        let id_c = -x_q * bemf / z2;
        let iq_c = -r_t * bemf / z2;
        let r_v2 = (v_cap * v_cap) / z2;
        let r_v = det::sqrt(r_v2);
        let d_c = det::sqrt(id_c * id_c + iq_c * iq_c);
        let mut cands = [0.0_f64; 5];
        let mut n_cands = 3usize;
        cands[0] = 0.0;
        cands[1] = -i_fw_cap;
        cands[2] = id_c.clamp(-i_fw_cap, 0.0);
        if d_c > 1.0e-12 && d_c < i_lim + r_v && d_c > (i_lim - r_v).abs() {
            let a_cc = (i_lim * i_lim - r_v2 + d_c * d_c) / (2.0 * d_c);
            let h_cc = det::sqrt((i_lim * i_lim - a_cc * a_cc).max(0.0));
            let ux = id_c / d_c;
            let uy = iq_c / d_c;
            cands[3] = (a_cc * ux - h_cc * uy).clamp(-i_fw_cap, 0.0);
            cands[4] = (a_cc * ux + h_cc * uy).clamp(-i_fw_cap, 0.0);
            n_cands = 5;
        }
        let mut found = false;
        let mut best_lo = f64::INFINITY;
        let mut best_hi = f64::NEG_INFINITY;
        for &id in &cands[..n_cands] {
            let dx = id - id_c;
            let rem_v = r_v2 - dx * dx;
            if rem_v < 0.0 {
                continue;
            }
            let dy_v = det::sqrt(rem_v);
            let dy_i = det::sqrt((i_lim * i_lim - id * id).max(0.0));
            let lo = (iq_c - dy_v).max(-dy_i);
            let hi = (iq_c + dy_v).min(dy_i);
            if lo <= hi + 1.0e-12 {
                let lo_c = lo.min(hi);
                let hi_c = hi.max(lo);
                best_lo = best_lo.min(lo_c);
                best_hi = best_hi.max(hi_c);
                found = true;
            }
        }
        if found {
            (best_lo.clamp(-i_lim, i_lim), best_hi.clamp(-i_lim, i_lim))
        } else {
            let id_opt = id_c.clamp(-i_fw_cap, 0.0);
            let dy_i = det::sqrt((i_lim * i_lim - id_opt * id_opt).max(0.0));
            let i_clamp = iq_c.clamp(-dy_i, dy_i);
            (i_clamp, i_clamp)
        }
    }

    /// Feasible motor q-axis current interval `(i_min_a, i_max_a)` at nominal `self.bus_voltage_v`.
    #[must_use]
    pub fn current_bounds(&self, omega_m: f64, temp_k: f64) -> (f64, f64) {
        self.current_bounds_with_bus(omega_m, temp_k, self.bus_voltage_v)
    }

    /// Feasible motor electromagnetic torque interval `(tau_min_nm, tau_max_nm)` at rotor
    /// speed `omega_m` `[rad/s]` and winding temperature `temp_k` `[K]`, accounting for
    /// exact `dq` DC bus voltage ellipse, temperature-dependent `K_t(T)`/`K_e(T)`, `dq`
    /// inductive cross-coupling, IPM reluctance torque, magnetic saturation, and thermal derating.
    #[must_use]
    pub fn torque_bounds(&self, omega_m: f64, temp_k: f64) -> (f64, f64) {
        let derate = self.thermal_derating(temp_k);
        let i_lim = self.peak_current_a * derate;
        if i_lim <= 0.0 {
            return (0.0, 0.0);
        }
        let l_d = self.effective_d_inductance_h();
        let i_fw_cap = (self.max_field_weakening_current_a * derate).min(i_lim);
        if i_fw_cap <= 0.0 || (self.q_inductance_h - l_d).abs() <= 1.0e-15 {
            let (i_lo, i_hi) = self.current_bounds(omega_m, temp_k);
            return (
                self.em_torque_from_current_at(i_lo, temp_k),
                self.em_torque_from_current_at(i_hi, temp_k),
            );
        }
        let v_cap = self.bus_voltage_v.max(0.0);
        let r_t = self.resistance_at(temp_k);
        if omega_m == 0.0 || l_d <= 0.0 {
            let i_rad = i_lim.min(v_cap / r_t);
            let (_, tau_peak) =
                self.ipm_peak_torque_on_disk(temp_k, self.max_field_weakening_current_a, i_rad);
            return (-tau_peak, tau_peak);
        }
        // Maximize & minimize `em_torque_from_dq_at(id, iq, temp_k)` directly over the exact
        // tilted IPM voltage ellipse ∩ current disk on `i_d in [-i_fw_cap, 0]`.
        let x_q = self.pole_pairs * omega_m * self.q_inductance_h;
        let x_d = self.pole_pairs * omega_m * l_d;
        let bemf = self.back_emf_at(temp_k) * omega_m;
        let z2 = r_t * r_t + x_q * x_q;
        let slice_tau = |id: f64| -> Option<(f64, f64)> {
            let b_q = r_t * (bemf + (x_d - x_q) * id);
            let e_eff = bemf + x_d * id;
            let c_q = (r_t * id) * (r_t * id) + e_eff * e_eff - v_cap * v_cap;
            let disc = b_q * b_q - z2 * c_q;
            if disc < 0.0 {
                return None;
            }
            let sd = det::sqrt(disc);
            let dy_i = det::sqrt((i_lim * i_lim - id * id).max(0.0));
            let iq_lo = ((-b_q - sd) / z2).max(-dy_i);
            let iq_hi = ((-b_q + sd) / z2).min(dy_i);
            if iq_lo <= iq_hi + 1.0e-12 {
                let t_lo = self.em_torque_from_dq_at(id, iq_lo.min(iq_hi), temp_k);
                let t_hi = self.em_torque_from_dq_at(id, iq_hi.max(iq_lo), temp_k);
                Some((t_lo.min(t_hi), t_hi.max(t_lo)))
            } else {
                None
            }
        };
        const N_GRID: usize = 16;
        let mut found = false;
        let mut best_lo = f64::INFINITY;
        let mut best_lo_id = 0.0_f64;
        let mut best_hi = f64::NEG_INFINITY;
        let mut best_hi_id = 0.0_f64;
        let id_min_v = (-x_d * bemf / (r_t * r_t + x_d * x_d)).clamp(-i_fw_cap, 0.0);
        for k in 0..=N_GRID {
            let id = -i_fw_cap * (k as f64 / N_GRID as f64);
            if let Some((tl, th)) = slice_tau(id) {
                if !found || tl < best_lo {
                    best_lo = tl;
                    best_lo_id = id;
                }
                if !found || th > best_hi {
                    best_hi = th;
                    best_hi_id = id;
                }
                found = true;
            }
        }
        if let Some((tl, th)) = slice_tau(id_min_v) {
            if !found || tl < best_lo {
                best_lo = tl;
                best_lo_id = id_min_v;
            }
            if !found || th > best_hi {
                best_hi = th;
                best_hi_id = id_min_v;
            }
            found = true;
        }
        if found {
            let step = i_fw_cap / N_GRID as f64;
            let phi = 0.618_033_988_749_894_9_f64;
            let mut a_hi = (best_hi_id - step).max(-i_fw_cap);
            let mut b_hi = (best_hi_id + step).min(0.0);
            for _ in 0..14 {
                let c1 = b_hi - phi * (b_hi - a_hi);
                let c2 = a_hi + phi * (b_hi - a_hi);
                let f1 = slice_tau(c1).map_or(f64::NEG_INFINITY, |(_, h)| h);
                let f2 = slice_tau(c2).map_or(f64::NEG_INFINITY, |(_, h)| h);
                if f1 > best_hi {
                    best_hi = f1;
                }
                if f2 > best_hi {
                    best_hi = f2;
                }
                if f1 >= f2 {
                    b_hi = c2;
                } else {
                    a_hi = c1;
                }
            }
            let mut a_lo = (best_lo_id - step).max(-i_fw_cap);
            let mut b_lo = (best_lo_id + step).min(0.0);
            for _ in 0..14 {
                let c1 = b_lo - phi * (b_lo - a_lo);
                let c2 = a_lo + phi * (b_lo - a_lo);
                let f1 = slice_tau(c1).map_or(f64::INFINITY, |(l, _)| l);
                let f2 = slice_tau(c2).map_or(f64::INFINITY, |(l, _)| l);
                if f1 < best_lo {
                    best_lo = f1;
                }
                if f2 < best_lo {
                    best_lo = f2;
                }
                if f1 <= f2 {
                    b_lo = c2;
                } else {
                    a_lo = c1;
                }
            }
            (best_lo, best_hi)
        } else {
            let dy_i = det::sqrt((i_lim * i_lim - id_min_v * id_min_v).max(0.0));
            let b_q = r_t * (bemf + (x_d - x_q) * id_min_v);
            let i_clamp = (-b_q / z2).clamp(-dy_i, dy_i);
            let t = self.em_torque_from_dq_at(id_min_v, i_clamp, temp_k);
            (t, t)
        }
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

    /// Nonnegative magnetic cogging detent potential energy `U_cog(theta_m) >= 0` `[J]`
    /// satisfying `-dU_cog / dtheta_m == cogging_torque(theta_m)` identically.
    #[must_use]
    pub fn cogging_potential_j(&self, theta_m: f64) -> f64 {
        let mut u = 0.0;
        for c in &self.cogging[..self.cogging_count] {
            if c.amplitude_nm > 0.0 && c.order > 0.0 {
                u += (c.amplitude_nm / c.order) * (1.0 + det::cos(c.order * theta_m + c.phase_rad));
            }
        }
        u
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
    /// Closed-loop dual-encoder / strain-gauge joint torque-feedback impedance servo
    /// (Tesla Optimus / KUKA LBR iiwa / DLR Albu-Schäffer passivity-based harmonic-drive
    /// active backdrivability, friction/KTE-ripple rejection, and flexspline resonance
    /// damping). Computes desired impedance torque
    /// `tau_des = kp * (target_q - q_meas) + kd * (target_qd - qd_out) + ff_torque`,
    /// estimates live joint torque `tau_meas` and flexspline torque rate `tau_dot` from
    /// quantized dual-encoder twist `x_kin(theta_meas) - x_act(q_meas)` through the
    /// calibrated transmission compliance law, and commands motor torque proportional to
    /// `tau_des + torque_fb_gain * (tau_des - tau_meas) - torque_damp_s * tau_dot`.
    TorqueFeedbackPd {
        /// Desired joint position `[rad]` or `[m]`.
        target_q: f64,
        /// Desired joint velocity `[rad/s]` or `[m/s]`.
        target_qd: f64,
        /// Joint-side proportional stiffness `[N·m/rad]` or `[N/m]` (`>= 0`).
        kp: f64,
        /// Joint-side derivative damping `[N·m·s/rad]` or `[N·s/m]` (`>= 0`).
        kd: f64,
        /// Feedforward joint torque/force `[N·m]` or `[N]`.
        ff_torque: f64,
        /// Dimensionless inner joint-torque error feedback gain `K_tau >= 0`
        /// (`0.0` disables proportional torque feedback; typical harmonic-drive values `0.5..=2.5`).
        torque_fb_gain: f64,
        /// Active flexspline torque-derivative damping time constant `K_s >= 0` `[s]`
        /// (`0.0` = undamped; typical KUKA iiwa / DLR values `0.002..=0.008 s` to damp the
        /// ~15 Hz flexspline & 2x/4x KTE harmonic resonance).
        torque_damp_s: f64,
    },
    /// Engage the actuator's power-off spring-applied electromagnetic mechanical holding
    /// brake on the motor shaft (`holding_brake_torque_nm`) with zero electrical command
    /// (`0 W` electrical draw; slips deterministically under exact Moreau stick-slip if
    /// external load exceeds `N * r(q) * holding_brake_torque_nm`).
    BrakeHold,
}

impl DrivetrainCommand {
    /// Validate finiteness and nonnegative PD gains for any [`DrivetrainCommand`].
    pub fn validate(&self) -> Result<(), ControlError> {
        validate_command(self)
    }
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
    /// Rated motor-shaft mechanical holding torque `[N·m]` (`>= 0`) of an optional
    /// spring-applied power-off failsafe brake engaged under [`DrivetrainCommand::BrakeHold`].
    pub holding_brake_torque_nm: f64,
    /// Motor-shaft encoder resolution in bits per revolution (`0` = ideal continuous;
    /// e.g. `14` = 16,384 counts/rev magnetic, `19` = BiSS-C optical). Max `24`.
    pub motor_encoder_bits: u8,
    /// Output-shaft encoder resolution in bits per revolution (`0` = ideal continuous;
    /// e.g. `14`–`19` on dual-encoder harmonic drives). Max `24`.
    pub output_encoder_bits: u8,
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
    /// Live q-axis winding current `i_q` `[A]` (tracks FOC RL dynamics when
    /// `current_loop_bandwidth_hz > 0`, or equals algebraic command current when `0`).
    pub motor_current_a: f64,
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
    /// Dual-encoder virtual joint torque estimate `[N·m]` or `[N]` computed from the
    /// quantized motor/output encoder twist `x_kin(theta_m_meas) - x_act(q_out_meas)`
    /// through the calibrated transmission compliance law (exposes real-world 14-bit vs
    /// 19-bit BiSS-C dual-encoder torque quantization on stiff harmonic drives).
    pub dual_encoder_estimated_torque_nm: f64,
    /// Substep-averaged motor electromagnetic torque `[N·m]`.
    pub motor_em_torque_nm: f64,
    /// Substep-averaged motor q-axis current `[A]`.
    pub motor_current_a: f64,
    /// Substep-averaged negative d-axis FOC field-weakening current `i_d <= 0` `[A]`.
    pub field_weakening_current_a: f64,
    /// End-of-step transmission deflection `delta` (`[rad]` or `[m]`).
    pub transmission_deflection: f64,
    /// End-of-step kinematic transmission error (`[rad]` or `[m]`).
    pub kte_error: f64,
    /// Linkage moment arm `r(q_out)` at end of step (`1.0` for direct).
    pub moment_arm: f64,
    /// End-of-step kinematic joint velocity reflected from rotor (`g(theta_m) * omega_m / r`)
    /// `[rad/s]` or `[m/s]` (includes KTE derivative).
    pub kinematic_joint_vel: f64,
    /// End-of-step output-side tangent stiffness `k_out >= 0` for implicit `DiscreteMetric` folding.
    pub output_tangent_stiffness: f64,
    /// End-of-step output-side tangent damping `d_out >= 0` for implicit `DiscreteMetric` folding.
    pub output_tangent_damping: f64,
    /// End-of-step motor rotor kinetic energy `0.5 * J_m * omega_m²` `[J]`.
    pub motor_kinetic_j: f64,
    /// End-of-step conservative magnetic cogging detent potential energy `U_cog(theta_m) >= 0` `[J]`.
    pub cogging_potential_j: f64,
    /// End-of-step q-axis winding inductor magnetic energy `0.5 * L_q * i_q²` `[J]`
    /// (`0.0` when `current_loop_bandwidth_hz == 0.0` or `q_inductance_h == 0.0`).
    pub inductor_magnetic_j: f64,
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
    /// End-of-step winding temperature increment `T_end - T_start` `[K]` (accumulated
    /// cancellation-free across substeps for full 16-digit thermal energy accounting).
    pub delta_temp_k: f64,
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

    /// Total end-of-step mechanical stored energy (`rotor KE + cogging + elastic + hysteresis`) `[J]`.
    #[must_use]
    pub fn total_mechanical_stored_j(&self) -> f64 {
        self.motor_kinetic_j
            + self.cogging_potential_j
            + self.elastic_stored_j
            + self.hysteresis_stored_j
    }

    /// Total end-of-step electromechanical stored energy
    /// (`rotor KE + elastic + hysteresis + inductor magnetic`) `[J]`.
    #[must_use]
    pub fn total_stored_j(&self) -> f64 {
        self.total_mechanical_stored_j() + self.inductor_magnetic_j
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
            Self::RollerOrBallScrew { linkage, .. } | Self::SeriesElasticTendon { linkage, .. } => {
                linkage
            }
            _ => LinkageKinematics::Direct,
        }
    }

    /// Dahl structural hysteresis parameters `(sigma_h, tau_h)` when active, else `(0.0, 0.0)`.
    #[must_use]
    fn dahl_params(&self) -> (f64, f64) {
        match *self {
            Self::HarmonicDrive {
                hysteresis_stiffness,
                hysteresis_torque,
                ..
            } if hysteresis_stiffness > 0.0 => (hysteresis_stiffness, hysteresis_torque),
            _ => (0.0, 0.0),
        }
    }

    /// Deflection limit `d_lim > 0` at which harmonic-drive flexspline elastic twist enters
    /// the ratcheting plateau (freezing elastic fiber hysteresis strain during tooth slip).
    #[must_use]
    fn harmonic_fiber_limit_deflection(&self) -> Option<f64> {
        match *self {
            Self::HarmonicDrive {
                compliance,
                ratcheting_torque_nm: Some(lim),
                ..
            } => Some(compliance.deflection_at_limit(lim)),
            _ => None,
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
                linkage,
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
                linkage.validate()?;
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

    /// Evaluate elastic + structural damping + preload + overload clip for given `(delta, theta_m, hyst_z)`.
    /// Separates pure compliance `u0_el(delta)` from rotor-angle-dependent `ripple(theta_m)` so the
    /// Gonzalez discrete product rule `r_bar * dU0/ddelta` + `-U0_bar * dr/dtheta_m` is strictly
    /// singularity-free and exact to machine precision even at constant deflection and high speed.
    fn eval_stage_mechanics(&self, delta: f64, theta_m: f64, hyst_z: f64) -> StageMechanics {
        match *self {
            Self::HarmonicDrive {
                compliance,
                structural_damping,
                hysteresis_stiffness,
                hysteresis_torque,
                ratcheting_torque_nm,
                ..
            } => {
                let (f_el, k_el, u_el, elastic_capped) =
                    compliance.eval_capped(delta, ratcheting_torque_nm);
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
                    f0_el: f_el,
                    k_el,
                    u_el,
                    u0_el: u_el,
                    ripple: 1.0,
                    dr_dtheta: 0.0,
                    c_eff: structural_damping,
                    hyst_f,
                    hyst_k,
                    hyst_u,
                    in_deadzone: false,
                    elastic_capped,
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
                let (ripple, dr_dtheta) = if mesh_ripple_fraction > 0.0 && mesh_ripple_order > 0.0 {
                    let arg = mesh_ripple_order * theta_m;
                    (
                        1.0 + mesh_ripple_fraction * det::sin(arg),
                        mesh_ripple_fraction * mesh_ripple_order * det::cos(arg),
                    )
                } else {
                    (1.0, 0.0)
                };
                let (de, dead) = apply_deadzone(delta, backlash_half_rad);
                if dead {
                    StageMechanics {
                        f_el: 0.0,
                        f0_el: 0.0,
                        k_el: 0.0,
                        u_el: 0.0,
                        u0_el: 0.0,
                        ripple,
                        dr_dtheta,
                        c_eff: 0.0,
                        hyst_f: 0.0,
                        hyst_k: 0.0,
                        hyst_u: 0.0,
                        in_deadzone: true,
                        elastic_capped: false,
                        overload_limit: peak_torque_nm,
                        preload_motor_nm: 0.0,
                        tension_only: false,
                    }
                } else {
                    let (f0, k0, u0, elastic_capped) =
                        compliance.eval_capped(de, peak_torque_nm);
                    StageMechanics {
                        f_el: f0 * ripple,
                        f0_el: f0,
                        k_el: k0 * ripple,
                        u_el: u0 * ripple,
                        u0_el: u0,
                        ripple,
                        dr_dtheta,
                        c_eff: structural_damping,
                        hyst_f: 0.0,
                        hyst_k: 0.0,
                        hyst_u: 0.0,
                        in_deadzone: false,
                        elastic_capped,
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
                        f0_el: 0.0,
                        k_el: 0.0,
                        u_el: 0.0,
                        u0_el: 0.0,
                        ripple: 1.0,
                        dr_dtheta: 0.0,
                        c_eff: 0.0,
                        hyst_f: 0.0,
                        hyst_k: 0.0,
                        hyst_u: 0.0,
                        in_deadzone: true,
                        elastic_capped: false,
                        overload_limit: peak_force_n,
                        preload_motor_nm,
                        tension_only: false,
                    }
                } else {
                    let (f_el, k_el, u_el, elastic_capped) =
                        eval_linear_capped(de, axial_stiffness_n_per_m, peak_force_n);
                    StageMechanics {
                        f_el,
                        f0_el: f_el,
                        k_el,
                        u_el,
                        u0_el: u_el,
                        ripple: 1.0,
                        dr_dtheta: 0.0,
                        c_eff: axial_damping_ns_per_m,
                        hyst_f: 0.0,
                        hyst_k: 0.0,
                        hyst_u: 0.0,
                        in_deadzone: false,
                        elastic_capped,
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
                        f0_el: 0.0,
                        k_el: 0.0,
                        u_el: 0.0,
                        u0_el: 0.0,
                        ripple: 1.0,
                        dr_dtheta: 0.0,
                        c_eff: 0.0,
                        hyst_f: 0.0,
                        hyst_k: 0.0,
                        hyst_u: 0.0,
                        in_deadzone: true,
                        elastic_capped: false,
                        overload_limit: shock_torque_nm,
                        preload_motor_nm: 0.0,
                        tension_only: false,
                    }
                } else {
                    let (f_el, k_el, u_el, elastic_capped) =
                        compliance.eval_capped(de, shock_torque_nm);
                    StageMechanics {
                        f_el,
                        f0_el: f_el,
                        k_el,
                        u_el,
                        u0_el: u_el,
                        ripple: 1.0,
                        dr_dtheta: 0.0,
                        c_eff: structural_damping,
                        hyst_f: 0.0,
                        hyst_k: 0.0,
                        hyst_u: 0.0,
                        in_deadzone: false,
                        elastic_capped,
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
                        f0_el: 0.0,
                        k_el: 0.0,
                        u_el: 0.0,
                        u0_el: 0.0,
                        ripple: 1.0,
                        dr_dtheta: 0.0,
                        c_eff: 0.0,
                        hyst_f: 0.0,
                        hyst_k: 0.0,
                        hyst_u: 0.0,
                        in_deadzone: true,
                        elastic_capped: false,
                        overload_limit: max_tension_n,
                        preload_motor_nm: 0.0,
                        tension_only: true,
                    }
                } else {
                    let (f_el, k_el, u_el, elastic_capped) =
                        eval_linear_capped(delta, spring_stiffness, max_tension_n);
                    StageMechanics {
                        f_el,
                        f0_el: f_el,
                        k_el,
                        u_el,
                        u0_el: u_el,
                        ripple: 1.0,
                        dr_dtheta: 0.0,
                        c_eff: spring_damping,
                        hyst_f: 0.0,
                        hyst_k: 0.0,
                        hyst_u: 0.0,
                        in_deadzone: false,
                        elastic_capped,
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
            } => compliance.max_linear_stiffness() + hysteresis_stiffness,
            Self::PlanetaryQdd { compliance, .. } | Self::CycloidalDrive { compliance, .. } => {
                compliance.max_linear_stiffness()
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
    f0_el: f64,
    k_el: f64,
    u_el: f64,
    u0_el: f64,
    ripple: f64,
    dr_dtheta: f64,
    c_eff: f64,
    hyst_f: f64,
    hyst_k: f64,
    hyst_u: f64,
    in_deadzone: bool,
    elastic_capped: bool,
    overload_limit: Option<f64>,
    preload_motor_nm: f64,
    tension_only: bool,
}

#[derive(Clone, Copy)]
struct MidpointBalance {
    omega_avg: f64,
    theta_1: f64,
    g_eff: f64,
    ddelta_mid: f64,
    sm_1: StageMechanics,
    sm_mid: StageMechanics,
    z_next: f64,
    hyst_k: f64,
    hyst_diss: f64,
    c_eff: f64,
    f_damp_eff: f64,
    f_clamped: f64,
    clipped: bool,
    tension_clipped: bool,
    a_mat: f64,
    res_no_fric: f64,
}

#[derive(Default)]
struct SubstepAccum {
    sum_tau_out_dt: f64,
    sum_tau_em_dt: f64,
    sum_current_dt: f64,
    sum_id_dt: f64,
    sum_k_out_dt: f64,
    sum_d_out_dt: f64,
    copper_loss_j: f64,
    core_loss_j: f64,
    friction_dissipated_j: f64,
    hysteresis_dissipated_j: f64,
    structural_damping_dissipated_j: f64,
    electrical_input_j: f64,
    output_mechanical_work_j: f64,
    delta_temp_k: f64,
    any_voltage_limited: bool,
    any_clipped: bool,
    end_sticking: bool,
    net_output_power_acc: f64,
}

/// Exact exponential ZOH Dahl structural hysteresis update over substep `h` at constant
/// deflection rate `ddelta_mid`. Returns `(z_next, z_avg, hyst_k_eff, diss_j)` with:
/// - `z_avg = (1/h) * integral_0^h z(t) dt` (consistent substep-averaged force `sigma_h * z_avg`),
/// - `hyst_k_eff >= 0` (exact Newton midpoint stiffness vanishing smoothly at saturation `|z| == z_max`),
/// - `diss_j = (sigma_h * z_avg * ddelta_mid * h - 0.5 * sigma_h * (z_next² - z0²)).max(0.0)`
///   (exact continuous-time nonnegative dissipation closing first-law thermodynamics to machine epsilon).
#[inline]
fn eval_dahl_substep(
    z_old: f64,
    ddelta_mid: f64,
    h: f64,
    sigma_h: f64,
    tau_h: f64,
) -> (f64, f64, f64, f64) {
    if sigma_h <= 0.0 || tau_h <= 0.0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let z_max = tau_h / sigma_h;
    let z0 = z_old.clamp(-z_max, z_max);
    if ddelta_mid == 0.0 || h <= 0.0 {
        return (z0, z0, sigma_h, 0.0);
    }
    let sgn = if ddelta_mid > 0.0 { 1.0 } else { -1.0 };
    let z_ss = sgn * z_max;
    let alpha = (ddelta_mid.abs() / z_max) * h;
    let (z_next, z_avg, neg_dphi1) = if alpha <= 1.0e-7 {
        let a2 = alpha * alpha;
        let phi1 = 1.0 - 0.5 * alpha + a2 / 6.0 - (a2 * alpha) / 24.0;
        let neg_dp = 0.5 - alpha / 3.0 + a2 / 8.0;
        let one_minus_exp = alpha * phi1;
        let zn = (z0 + (z_ss - z0) * one_minus_exp).clamp(-z_max, z_max);
        let za = z_ss + (z0 - z_ss) * phi1;
        (zn, za, neg_dp)
    } else {
        let exp_m = det::exp(-alpha);
        let one_minus_exp = -det::expm1(-alpha);
        let phi1 = one_minus_exp / alpha;
        let neg_dp = ((one_minus_exp - alpha * exp_m) / (alpha * alpha)).max(0.0);
        let zn = (z0 * exp_m + z_ss * one_minus_exp).clamp(-z_max, z_max);
        let za = z_ss + (z0 - z_ss) * phi1;
        (zn, za, neg_dp)
    };
    let sat_slope = (1.0 - sgn * z0 / z_max).max(0.0);
    let hyst_k_eff = (sigma_h * sat_slope * (2.0 * neg_dphi1)).max(0.0);
    let w_hyst = sigma_h * z_avg * (ddelta_mid * h);
    let du_hyst = 0.5 * sigma_h * (z_next * z_next - z0 * z0);
    let diss_j = (w_hyst - du_hyst).max(0.0);
    (z_next, z_avg, hyst_k_eff, diss_j)
}

/// Quantize a shaft angle in `[rad]` to an `n_bits`-per-revolution encoder (`0` = continuous).
#[inline]
fn quantize_angle(angle_rad: f64, bits: u8) -> f64 {
    if bits == 0 {
        return angle_rad;
    }
    let ticks = (1u64 << (bits as u32)) as f64;
    let step = TAU / ticks;
    (angle_rad / step).round() * step
}

/// Cancellation-free evaluation of `u - ln(1 + u) >= 0` for `u >= 0` (used in exact
/// closed-form body-diode freewheeling current integrals when `u = |i_0| / |i_ss| << 1`).
#[inline]
fn u_minus_ln1p(u: f64) -> f64 {
    if u <= 0.0 {
        0.0
    } else if u < 1.0e-3 {
        u * u
            * (0.5
                - u * (1.0 / 3.0
                    - u * (0.25 - u * (0.2 - u * (1.0 / 6.0 - u / 7.0)))))
    } else {
        (u - det::ln(1.0 + u)).max(0.0)
    }
}

/// Cancellation-free evaluation of `0.5 * u² - (u - ln(1 + u)) >= 0` for `u >= 0`
/// (exact continuous-time mean-square current integral `integral_0^{t_zero} i(t)² dt`
/// during passive body-diode freewheeling).
#[inline]
fn half_u2_minus_u_plus_ln1p(u: f64) -> f64 {
    if u <= 0.0 {
        0.0
    } else if u < 1.0e-3 {
        u * u
            * u
            * (1.0 / 3.0 - u * (0.25 - u * (0.2 - u * (1.0 / 6.0 - u / 7.0))))
    } else {
        (0.5 * u * u - (u - det::ln(1.0 + u))).max(0.0)
    }
}

/// Cancellation-free exponential average kernel `phi1(a) = (1 - exp(-a)) / a` for `a >= 0`.
#[inline]
fn exp_phi1(a: f64) -> f64 {
    if a > 1.0e-7 {
        -det::expm1(-a) / a
    } else {
        1.0 - a * (0.5 - a * (1.0 / 6.0 - a / 24.0))
    }
}

/// Exact continuous-time `(mean(i), mean(i²))` over `[0, h]` for the exponential trajectory
/// `i(t) = i_ss + (i0 - i_ss) * exp(-a * t / h)` (`a >= 0`).
#[inline]
fn exp_mean_and_msq(i0: f64, i_ss: f64, a: f64) -> (f64, f64) {
    let di = i0 - i_ss;
    let p1 = exp_phi1(a);
    let p2 = exp_phi1(2.0 * a);
    let mean = i_ss + di * p1;
    let msq = (i_ss * i_ss + 2.0 * i_ss * di * p1 + di * di * p2).max(mean * mean);
    (mean, msq)
}

/// Virtual joint torque `[N·m]` (or linear force `[N]`) and its elastic rate `[N·m/s]`
/// estimated from quantized dual-encoder twist `x_kin(theta_meas) - x_act(q_meas)` and
/// shaft velocities `(omega_m, qd_out)` through the calibrated transmission compliance law.
#[inline]
fn dual_encoder_measured_torque_and_rate(
    transmission: &TransmissionKind,
    theta_meas: f64,
    omega_m: f64,
    q_meas: f64,
    qd_out: f64,
) -> Result<(f64, f64), ControlError> {
    let (x_kin_meas, g_meas, _) = transmission.kinematic_map(theta_meas);
    let (x_act_meas, r_meas, _) = transmission.linkage().eval(q_meas)?;
    let sm_meas = transmission.eval_stage_mechanics(x_kin_meas - x_act_meas, theta_meas, 0.0);
    let (f_meas, clipped) = clip_force(sm_meas.f_el, sm_meas.overload_limit, sm_meas.tension_only);
    let tau_meas = r_meas * f_meas;
    let tau_dot = if sm_meas.in_deadzone || clipped {
        0.0
    } else {
        let ddelta = g_meas * omega_m - r_meas * qd_out;
        r_meas * sm_meas.k_el * ddelta
    };
    Ok((tau_meas, tau_dot))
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
fn eval_linear_capped(d: f64, k: f64, limit: Option<f64>) -> (f64, f64, f64, bool) {
    let f = k * d;
    let u = 0.5 * k * d * d;
    let Some(lim) = limit else {
        return (f, k, u, false);
    };
    if f.abs() <= lim {
        return (f, k, u, false);
    }
    let s = if d < 0.0 { -1.0 } else { 1.0 };
    let d_lim = lim / k;
    let u_cap = 0.5 * k * d_lim * d_lim + lim * (d.abs() - d_lim);
    (s * lim, 0.0, u_cap, true)
}

#[inline]
fn clamp_stage_damping(
    f_conserv: f64,
    f_damp_raw: f64,
    limit: Option<f64>,
    tension_only: bool,
    elastic_capped: bool,
) -> (f64, f64, bool, bool) {
    let mut f = f_conserv + f_damp_raw;
    let mut overload_clipped = elastic_capped;
    let mut tension_clipped = false;
    if tension_only && f < 0.0 {
        f = 0.0_f64.min(f_conserv);
        tension_clipped = true;
    }
    if let Some(lim) = limit {
        if f > lim {
            f = lim.max(f_conserv);
            overload_clipped = true;
        } else if f < -lim {
            f = (-lim).min(f_conserv);
            overload_clipped = true;
        }
    }
    (f, f - f_conserv, overload_clipped, tension_clipped)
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
    /// Validate all motor, friction, transmission, encoder, and integration parameters.
    pub fn validate(&self) -> Result<(), ControlError> {
        self.motor.validate()?;
        self.friction.validate()?;
        self.transmission.validate()?;
        if !(self.holding_brake_torque_nm.is_finite() && self.holding_brake_torque_nm >= 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "holding_brake_torque_nm must be finite and >= 0",
            });
        }
        if self.motor_encoder_bits > 24 || self.output_encoder_bits > 24 {
            return Err(ControlError::InvalidParameter {
                what: "encoder resolution bits must lie in 0..=24",
            });
        }
        if self.max_substeps == 0 || self.max_substeps > 256 {
            return Err(ControlError::InvalidParameter {
                what: "max_substeps must lie in 1..=256",
            });
        }
        Ok(())
    }

    /// Return a copy of this specification with explicit motor-shaft and output-shaft
    /// encoder resolutions in bits per revolution (`0` = ideal continuous; `14..=19` =
    /// typical magnetic/BiSS-C humanoid joint encoders).
    #[must_use]
    pub const fn with_encoder_bits(mut self, motor_bits: u8, output_bits: u8) -> Self {
        self.motor_encoder_bits = motor_bits;
        self.output_encoder_bits = output_bits;
        self
    }

    /// Return a copy enabling SPM/IPM FOC d-axis field weakening (and MTPA when `L_d < L_q`)
    /// up to `max_fw_a` `[A]` (`0.0` = pure `i_d = 0`; `<= motor.peak_current_a`).
    #[must_use]
    pub const fn with_field_weakening_current_a(mut self, max_fw_a: f64) -> Self {
        self.motor.max_field_weakening_current_a = max_fw_a;
        self
    }

    /// Return a copy with explicit d-axis inductance `L_d` `[H]` (`0.0` = isotropic SPM
    /// `L_d = L_q`; `0 < L_d < L_q` models salient-pole IPM reluctance torque & MTPA).
    #[must_use]
    pub const fn with_d_inductance_h(mut self, d_inductance_h: f64) -> Self {
        self.motor.d_inductance_h = d_inductance_h;
        self
    }

    /// Return a copy with motor-shaft spring-applied power-off holding brake rating `[N·m]`
    /// (`>= 0`, engaged under [`DrivetrainCommand::BrakeHold`]).
    #[must_use]
    pub const fn with_holding_brake_torque_nm(mut self, holding_brake_torque_nm: f64) -> Self {
        self.holding_brake_torque_nm = holding_brake_torque_nm;
        self
    }

    /// Return a copy with reversible permanent-magnet thermal flux coefficient
    /// `magnet_alpha_per_k` `[1/K]` (`0.0` = temperature-invariant magnets; `0.0011` =
    /// sintered NdFeB N48H/N52SH `-0.11 %/K`; valid in `[0.0, 0.01]`).
    #[must_use]
    pub const fn with_magnet_temp_coeff(mut self, magnet_alpha_per_k: f64) -> Self {
        self.motor.magnet_alpha_per_k = magnet_alpha_per_k;
        self
    }

    /// Construct a matched zero-deflection initial [`DrivetrainState`] for joint state
    /// `(q_out, qd_out)` at ambient temperature `self.motor.t_amb_k` and zero current.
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
            motor_current_a: 0.0,
            hysteresis_z: 0.0,
            winding_temp_k: self.motor.t_amb_k,
        })
    }

    /// Validate a caller-supplied [`DrivetrainState`].
    pub fn validate_state(&self, state: &DrivetrainState) -> Result<(), ControlError> {
        if !(state.motor_pos_rad.is_finite()
            && state.motor_vel_rad_s.is_finite()
            && state.motor_current_a.is_finite()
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

    /// Returns `true` when this drivetrain drives a direct linear/prismatic output coordinate
    /// (`[m]`, `[m/s]`, `[N]`), i.e. a direct-coupled planetary roller/ball screw without a
    /// revolute crank-slider linkage. Note that `SeriesElasticTendon { linkage: Direct, .. }`
    /// also covers rotary SEA torque springs (`pulley_radius_m == 1.0`) and therefore stays
    /// rotary unless explicitly wrapped as linear.
    #[must_use]
    pub const fn is_linear_output(&self) -> bool {
        matches!(
            self.transmission,
            TransmissionKind::RollerOrBallScrew {
                linkage: LinkageKinematics::Direct,
                ..
            }
        )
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
        let f_conserv = if sm.elastic_capped {
            sm.f_el
        } else {
            sm.f_el + sm.hyst_f
        };
        let (f_trans, _, overload_clipped, tension_clipped) = clamp_stage_damping(
            f_conserv,
            sm.c_eff * ddelta,
            sm.overload_limit,
            sm.tension_only,
            sm.elastic_capped,
        );
        let r2 = r * r;
        let (k_out, d_out) = if sm.in_deadzone || overload_clipped || tension_clipped {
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
            in_backlash_or_slack: sm.in_deadzone || tension_clipped,
            ratcheting_or_overload_clipped: overload_clipped,
        })
    }

    /// Retry-pure two-inertia electromechanical step over `dt_s > 0` holding joint state
    /// `(q_out, qd_out)` linearly over internal stability substeps.
    ///
    /// Uses an unconditionally A-stable Gonzalez discrete-gradient implicit midpoint
    /// integrator with exact discrete product rule for QDD mesh-stiffness ripple, coupled
    /// exact-exponential Dahl structural hysteresis, exact `dq` PMSM voltage-circle and
    /// RL current-loop dynamics, exact Moreau proximal stick-slip projection (supporting
    /// exact Shigley self-locking when `eta_back == 0`), and exact-exponential thermal integration.
    pub fn step(
        &self,
        state: &DrivetrainState,
        command: DrivetrainCommand,
        q_out: f64,
        qd_out: f64,
        dt_s: f64,
    ) -> Result<(DrivetrainState, DrivetrainStepReceipt), ControlError> {
        self.step_with_bus_and_sink(state, command, q_out, qd_out, dt_s, None, None)
    }

    /// Same as [`Self::step`] with optional live DC-bus voltage (`v_bus_override > 0`)
    /// and external thermal sink temperature (`t_sink_override > 0`), used by
    /// [`DrivetrainComponent`] when coupled to battery/inverter and thermal networks.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_bus_and_sink(
        &self,
        state: &DrivetrainState,
        command: DrivetrainCommand,
        q_out: f64,
        qd_out: f64,
        dt_s: f64,
        v_bus_override: Option<f64>,
        t_sink_override: Option<f64>,
    ) -> Result<(DrivetrainState, DrivetrainStepReceipt), ControlError> {
        self.step_with_bus_sink_and_throttle(
            state,
            command,
            q_out,
            qd_out,
            dt_s,
            v_bus_override,
            t_sink_override,
            1.0,
        )
    }

    /// Same as [`Self::step_with_bus_and_sink`] with an explicit BMS motoring throttle
    /// `motoring_throttle` in `[0.0, 1.0]` (`1.0` = unthrottled; `< 1.0` scales positive
    /// battery-drawing current requests and field-weakening headroom while leaving passive
    /// regenerative braking untouched so pack-to-motor first-law energy closes under BMS
    /// brownout and dead-battery `SoC == 0` conditions).
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_bus_sink_and_throttle(
        &self,
        state: &DrivetrainState,
        command: DrivetrainCommand,
        q_out: f64,
        qd_out: f64,
        dt_s: f64,
        v_bus_override: Option<f64>,
        t_sink_override: Option<f64>,
        motoring_throttle: f64,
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
        if !(motoring_throttle.is_finite() && (0.0..=1.0).contains(&motoring_throttle)) {
            return Err(ControlError::InvalidSample {
                what: "motoring_throttle must be finite and lie in [0, 1]",
            });
        }
        let v_bus = match v_bus_override {
            Some(v) => {
                if !(v.is_finite() && v > 0.0) {
                    return Err(ControlError::InvalidSample {
                        what: "v_bus_override must be finite and > 0",
                    });
                }
                v
            }
            None => self.motor.bus_voltage_v,
        };
        let t_sink = match t_sink_override {
            Some(t) => {
                if !(t.is_finite() && t > 0.0) {
                    return Err(ControlError::InvalidSample {
                        what: "t_sink_override must be finite and > 0",
                    });
                }
                t
            }
            None => self.motor.t_amb_k,
        };
        validate_command(&command)?;

        // Size internal stability substeps from rotor-side natural frequency (and active
        // joint torque-feedback closed-loop bandwidth when `TorqueFeedbackPd` is active).
        let ratio = self.transmission.ratio();
        let k_nom = self.transmission.nominal_stiffness();
        let omega_n = det::sqrt(k_nom / (ratio * ratio * self.motor.rotor_inertia_kg_m2));
        let sub_factor = match command {
            DrivetrainCommand::TorqueFeedbackPd {
                torque_fb_gain,
                torque_damp_s,
                ..
            } if torque_fb_gain > 0.0 || torque_damp_s > 0.0 => {
                (2.0 + 10.0 * torque_fb_gain).max(4.0 * omega_n * torque_damp_s)
            }
            _ => 2.0,
        };
        let desired_sub = (dt_s * omega_n * sub_factor).ceil();
        let n_sub = if desired_sub.is_finite() && desired_sub >= 1.0 {
            (desired_sub as usize).clamp(1, self.max_substeps)
        } else {
            self.max_substeps
        };
        let h = dt_s / (n_sub as f64);

        let (eta_fwd, _) = self.transmission.effective_efficiencies();
        let eta_back_signed = self.transmission.signed_backdrive_efficiency();
        let (dahl_sigma, dahl_tau) = self.transmission.dahl_params();
        let has_dynamic_current = self.motor.current_loop_bandwidth_hz > 0.0;
        let has_inductor_energy = has_dynamic_current && self.motor.q_inductance_h > 0.0;
        let mut cur = *state;
        let mut acc = SubstepAccum::default();

        for sub in 0..n_sub {
            // Advance joint position linearly across substeps so motor & joint track cleanly.
            let q_start_sub = q_out + qd_out * ((sub as f64) * h);
            let q_end_sub = q_out + qd_out * ((sub as f64 + 1.0) * h);
            cur = self.step_subinterval(
                cur,
                command,
                q_start_sub,
                q_end_sub,
                qd_out,
                h,
                v_bus,
                t_sink,
                motoring_throttle,
                eta_fwd,
                eta_back_signed,
                dahl_sigma,
                dahl_tau,
                has_dynamic_current,
                has_inductor_energy,
                16,
                &mut acc,
            )?;
        }

        let q_end = q_out + qd_out * dt_s;
        let end_eval = self.evaluate_output(&cur, q_end, qd_out)?;
        let theta_end_meas = quantize_angle(cur.motor_pos_rad, self.motor_encoder_bits);
        let q_end_meas = quantize_angle(q_end, self.output_encoder_bits);
        let (dual_encoder_estimated_torque_nm, _) = dual_encoder_measured_torque_and_rate(
            &self.transmission,
            theta_end_meas,
            cur.motor_vel_rad_s,
            q_end_meas,
            qd_out,
        )?;
        let (_, g_end, _) = self.transmission.kinematic_map(cur.motor_pos_rad);
        let kinematic_joint_vel = if end_eval.moment_arm.abs() > 1.0e-9 {
            (g_end * cur.motor_vel_rad_s) / end_eval.moment_arm
        } else {
            0.0
        };
        let inductor_magnetic_j = if has_inductor_energy {
            0.5 * self.motor.q_inductance_h * cur.motor_current_a * cur.motor_current_a
        } else {
            0.0
        };
        let inv_dt = 1.0 / dt_s;
        let receipt = DrivetrainStepReceipt {
            output_torque_nm: acc.sum_tau_out_dt * inv_dt,
            end_output_torque_nm: end_eval.output_torque_nm,
            dual_encoder_estimated_torque_nm,
            motor_em_torque_nm: acc.sum_tau_em_dt * inv_dt,
            motor_current_a: acc.sum_current_dt * inv_dt,
            field_weakening_current_a: acc.sum_id_dt * inv_dt,
            transmission_deflection: end_eval.deflection,
            kte_error: end_eval.kte_error,
            moment_arm: end_eval.moment_arm,
            kinematic_joint_vel,
            output_tangent_stiffness: end_eval
                .output_tangent_stiffness
                .max(acc.sum_k_out_dt * inv_dt),
            output_tangent_damping: end_eval
                .output_tangent_damping
                .max(acc.sum_d_out_dt * inv_dt),
            motor_kinetic_j: 0.5
                * self.motor.rotor_inertia_kg_m2
                * cur.motor_vel_rad_s
                * cur.motor_vel_rad_s,
            cogging_potential_j: self.motor.cogging_potential_j(cur.motor_pos_rad),
            inductor_magnetic_j,
            elastic_stored_j: end_eval.elastic_stored_j,
            hysteresis_stored_j: end_eval.hysteresis_stored_j,
            copper_loss_j: acc.copper_loss_j,
            core_loss_j: acc.core_loss_j,
            friction_dissipated_j: acc.friction_dissipated_j,
            hysteresis_dissipated_j: acc.hysteresis_dissipated_j,
            structural_damping_dissipated_j: acc.structural_damping_dissipated_j,
            electrical_input_j: acc.electrical_input_j,
            output_mechanical_work_j: acc.output_mechanical_work_j,
            delta_temp_k: acc.delta_temp_k,
            thermal_derating_factor: self.motor.thermal_derating(cur.winding_temp_k),
            substeps: n_sub,
            in_backlash_or_slack: end_eval.in_backlash_or_slack,
            is_backdriving: acc.net_output_power_acc < -MIN_REG_EPS,
            is_sticking: acc.end_sticking,
            voltage_limited: acc.any_voltage_limited,
            ratcheting_or_overload_clipped: acc.any_clipped
                || end_eval.ratcheting_or_overload_clipped,
        };
        Ok((cur, receipt))
    }

    #[allow(clippy::too_many_arguments)]
    fn step_subinterval(
        &self,
        cur: DrivetrainState,
        command: DrivetrainCommand,
        q_start_sub: f64,
        q_end_sub: f64,
        qd_out: f64,
        h: f64,
        v_bus: f64,
        t_sink: f64,
        motoring_throttle: f64,
        eta_fwd: f64,
        eta_back_signed: f64,
        dahl_sigma: f64,
        dahl_tau: f64,
        has_dynamic_current: bool,
        has_inductor_energy: bool,
        split_depth: u8,
        acc: &mut SubstepAccum,
    ) -> Result<DrivetrainState, ControlError> {
        let ratio = self.transmission.ratio();
        let q_mid = 0.5 * (q_start_sub + q_end_sub);
        let (x_act_0, _, _) = self.transmission.linkage().eval(q_start_sub)?;
        let (_, r_mid, _) = self.transmission.linkage().eval(q_mid)?;
        let (x_act_1, _, _) = self.transmission.linkage().eval(q_end_sub)?;
        let dq_sub = q_end_sub - q_start_sub;
        let r_sec = if dq_sub.abs() > MIN_REG_EPS {
            (x_act_1 - x_act_0) / dq_sub
        } else {
            r_mid
        };
        let xd_act = r_sec * qd_out;

        let (x_kin_0, g_0, _) = self.transmission.kinematic_map(cur.motor_pos_rad);
        let delta_0 = x_kin_0 - x_act_0;
        let sm_0 = self
            .transmission
            .eval_stage_mechanics(delta_0, cur.motor_pos_rad, cur.hysteresis_z);
        let u_cog_0 = self.motor.cogging_potential_j(cur.motor_pos_rad);

        // 1. Evaluate requested q-axis current (respecting encoder quantization & magnetic
        //    saturation) and step exact dq-axis voltage-limited FOC RL current dynamics
        //    without teleporting across sudden bus-voltage or speed envelope shifts.
        let inv_n = 1.0 / ratio;
        let brake_engaged = matches!(command, DrivetrainCommand::BrakeHold);
        let eff_throttle = if brake_engaged { 0.0 } else { motoring_throttle };
        let max_fw_eff = self.motor.max_field_weakening_current_a * eff_throttle;
        let theta_meas = quantize_angle(cur.motor_pos_rad, self.motor_encoder_bits);
        let q_meas = quantize_angle(q_mid, self.output_encoder_bits);
        let (i_req_raw, req_clipped_mag) = requested_motor_current(
            command,
            &self.motor,
            &self.transmission,
            ratio,
            r_mid,
            q_meas,
            qd_out,
            theta_meas,
            cur.motor_vel_rad_s,
            theta_meas * inv_n,
            cur.motor_vel_rad_s * inv_n,
            cur.winding_temp_k,
            max_fw_eff,
        )?;
        let r_t = self.motor.resistance_at(cur.winding_temp_k);
        let mut local_voltage_limited = req_clipped_mag;
        let i_req = if eff_throttle < 1.0 {
            let id_raw = self.motor.mtpa_d_current_with_cap(
                i_req_raw,
                cur.winding_temp_k,
                self.motor.max_field_weakening_current_a,
            );
            let p_req = r_t * (i_req_raw * i_req_raw + id_raw * id_raw)
                + self
                    .motor
                    .em_torque_from_dq_at(id_raw, i_req_raw, cur.winding_temp_k)
                    * cur.motor_vel_rad_s;
            if p_req > 0.0 {
                if !brake_engaged && i_req_raw.abs() > 1.0e-12 {
                    local_voltage_limited = true;
                }
                i_req_raw * eff_throttle
            } else {
                i_req_raw
            }
        } else {
            i_req_raw
        };
        let (i_lo, i_hi) = self.motor.current_bounds_with_bus_and_fw(
            cur.motor_vel_rad_s,
            cur.winding_temp_k,
            v_bus,
            max_fw_eff,
        );
        let i_ref = i_req.clamp(i_lo, i_hi);
        if (i_ref - i_req).abs() > 1.0e-12 * (1.0 + i_req.abs()) {
            local_voltage_limited = true;
        }
        let derate = self.motor.thermal_derating(cur.winding_temp_k);
        let eff_throttle_dyn = if derate <= 0.0 { 0.0 } else { eff_throttle };
        let i_hw_lim = self.motor.peak_current_a * derate;
        // Dynamic current envelope always contains the starting physical inductor current
        // `cur.motor_current_a` so crossing `t_derate_start_k` or `t_shutdown_k` decays
        // smoothly via physical `L/R` dynamics instead of teleporting `motor_current_a`.
        let i_cap_dyn = i_hw_lim.max(cur.motor_current_a.abs());
        let lo_dyn = i_lo.min(cur.motor_current_a).max(-i_cap_dyn);
        let hi_dyn = i_hi.max(cur.motor_current_a).min(i_cap_dyn);
        let i_d_ref = self.motor.field_weakening_current_with_bus_and_cap(
            cur.motor_vel_rad_s,
            cur.winding_temp_k,
            v_bus,
            i_ref,
            max_fw_eff,
        );
        let mut passive_zero_voltage_freewheel = false;
        let (i_next, i_avg, i_q_sq_avg) = if has_dynamic_current {
            let omega_c = TAU * self.motor.current_loop_bandwidth_hz;
            if self.motor.q_inductance_h > 0.0 {
                let l_d = self.motor.effective_d_inductance_h();
                let x_q = self.motor.pole_pairs * cur.motor_vel_rad_s * self.motor.q_inductance_h;
                let x_d = self.motor.pole_pairs * cur.motor_vel_rad_s * l_d;
                let bemf =
                    self.motor.back_emf_at(cur.winding_temp_k) * cur.motor_vel_rad_s + x_d * i_d_ref;
                let v_d = r_t * i_d_ref - x_q * cur.motor_current_a;
                let v_q_max = det::sqrt((v_bus * v_bus - v_d * v_d).max(0.0));
                let v_q_des = r_t * cur.motor_current_a
                    + bemf
                    + self.motor.q_inductance_h * omega_c * (i_ref - cur.motor_current_a);
                let freewheel_block = eff_throttle_dyn <= 0.0
                    && i_ref.abs() <= 1.0e-12
                    && cur.motor_current_a.abs() > 1.0e-12
                    && (v_q_des * cur.motor_current_a > 0.0 || bemf * cur.motor_current_a >= 0.0);
                if !freewheel_block && v_q_des.abs() <= v_q_max {
                    let a_c = omega_c * h;
                    let exp_c = det::exp(-a_c);
                    let one_m = -det::expm1(-a_c);
                    let i_raw_next = cur.motor_current_a * exp_c + i_ref * one_m;
                    let in_next = i_raw_next.clamp(lo_dyn, hi_dyn);
                    if (in_next - i_raw_next).abs() > 1.0e-12 {
                        let in_avg = 0.5 * (cur.motor_current_a + in_next);
                        let in_msq = (cur.motor_current_a * cur.motor_current_a
                            + cur.motor_current_a * in_next
                            + in_next * in_next)
                            / 3.0;
                        (in_next, in_avg, in_msq)
                    } else {
                        let (in_avg, in_msq) = exp_mean_and_msq(cur.motor_current_a, i_ref, a_c);
                        (in_next, in_avg.clamp(lo_dyn, hi_dyn), in_msq)
                    }
                } else {
                    if !brake_engaged {
                        local_voltage_limited = true;
                    }
                    let mut v_q_app = v_q_des.clamp(-v_q_max, v_q_max);
                    if freewheel_block {
                        // Unpowered / dead-battery / thermal-shutdown / brake-engaged inverter
                        // cannot source positive DC-bus power (`v_q * i_q <= 0`): freewheel at
                        // `v_q = 0` so inductor magnetic energy dissipates/returns passively with
                        // zero free pack draw.
                        v_q_app = 0.0;
                        passive_zero_voltage_freewheel = true;
                    }
                    let i_ss = (v_q_app - bemf) / r_t;
                    let a_e = (r_t / self.motor.q_inductance_h) * h;
                    let exp_e = det::exp(-a_e);
                    let one_m = -det::expm1(-a_e);
                    let i_raw_next = cur.motor_current_a * exp_e + i_ss * one_m;
                    if freewheel_block
                        && cur.motor_current_a != 0.0
                        && i_ss * cur.motor_current_a < 0.0
                        && i_raw_next * cur.motor_current_a <= 0.0
                    {
                        // Body diodes block once inductor freewheel current reaches zero
                        // (`i(t) = 0` on `[t_zero, h]`); cancellation-free closed-form mean and
                        // mean-square integrals over `[0, t_zero]`.
                        let sgn = if cur.motor_current_a >= 0.0 { 1.0 } else { -1.0 };
                        let i_ss_abs = i_ss.abs();
                        let u = cur.motor_current_a.abs() / i_ss_abs;
                        let tau_rl = self.motor.q_inductance_h / r_t;
                        let in_avg_fw =
                            ((sgn * tau_rl * i_ss_abs * u_minus_ln1p(u)) / h).clamp(lo_dyn, hi_dyn);
                        let in_msq_fw = ((tau_rl
                            * i_ss_abs
                            * i_ss_abs
                            * half_u2_minus_u_plus_ln1p(u))
                            / h)
                        .max(in_avg_fw * in_avg_fw);
                        (0.0, in_avg_fw, in_msq_fw)
                    } else {
                        let in_next = i_raw_next.clamp(lo_dyn, hi_dyn);
                        if (in_next - i_raw_next).abs() > 1.0e-12 {
                            let in_avg = 0.5 * (cur.motor_current_a + in_next);
                            let in_msq = (cur.motor_current_a * cur.motor_current_a
                                + cur.motor_current_a * in_next
                                + in_next * in_next)
                                / 3.0;
                            (in_next, in_avg, in_msq)
                        } else {
                            let (in_avg, in_msq) = exp_mean_and_msq(cur.motor_current_a, i_ss, a_e);
                            (in_next, in_avg.clamp(lo_dyn, hi_dyn), in_msq)
                        }
                    }
                }
            } else {
                let a_c = omega_c * h;
                let exp_c = det::exp(-a_c);
                let one_m = -det::expm1(-a_c);
                let i_raw_next = cur.motor_current_a * exp_c + i_ref * one_m;
                let in_next = i_raw_next.clamp(lo_dyn, hi_dyn);
                let (in_avg, in_msq) = if (in_next - i_raw_next).abs() > 1.0e-12 {
                    let m = 0.5 * (cur.motor_current_a + in_next);
                    let q = (cur.motor_current_a * cur.motor_current_a
                        + cur.motor_current_a * in_next
                        + in_next * in_next)
                        / 3.0;
                    (m, q)
                } else {
                    let (m, q) = exp_mean_and_msq(cur.motor_current_a, i_ref, a_c);
                    (m.clamp(lo_dyn, hi_dyn), q)
                };
                if eff_throttle_dyn <= 0.0
                    && r_t * in_msq
                        + self
                            .motor
                            .em_torque_from_current_at(in_avg, cur.winding_temp_k)
                            * cur.motor_vel_rad_s
                        > 0.0
                {
                    (0.0, 0.0, 0.0)
                } else {
                    (in_next, in_avg, in_msq)
                }
            }
        } else {
            (i_ref, i_ref, i_ref * i_ref)
        };
        let i_d_avg = self.motor.field_weakening_current_with_bus_and_cap(
            cur.motor_vel_rad_s,
            cur.winding_temp_k,
            v_bus,
            i_avg,
            max_fw_eff,
        );
        let tau_em = self
            .motor
            .em_torque_from_dq_at(i_d_avg, i_avg, cur.winding_temp_k);

        let b_grease = self.friction.viscous_nms_rad
            * self.friction.grease_viscosity_scale(cur.winding_temp_k);
        let b_eff = b_grease + self.motor.eddy_loss_nms_rad;

        // Closure evaluating the exact energy-conserving Gonzalez discrete-gradient midpoint
        // balance at any candidate post-substep rotor velocity `omega_cand`.
        let eval_balance = |omega_cand: f64| -> MidpointBalance {
            let omega_avg = 0.5 * (cur.motor_vel_rad_s + omega_cand);
            let theta_1 = cur.motor_pos_rad + h * omega_avg;
            let theta_mid = 0.5 * (cur.motor_pos_rad + theta_1);
            let (x_kin_1, g_1, _) = self.transmission.kinematic_map(theta_1);
            let dtheta = theta_1 - cur.motor_pos_rad;
            let g_eff = if dtheta.abs() > MIN_REG_EPS {
                (x_kin_1 - x_kin_0) / dtheta
            } else {
                0.5 * (g_0 + g_1)
            };
            let delta_1 = x_kin_1 - x_act_1;
            let delta_mid = 0.5 * (delta_0 + delta_1);
            let ddelta_mid = g_eff * omega_avg - xd_act;

            let sm_1 = self
                .transmission
                .eval_stage_mechanics(delta_1, theta_1, cur.hysteresis_z);
            let sm_mid =
                self.transmission
                    .eval_stage_mechanics(delta_mid, theta_mid, cur.hysteresis_z);

            // Exact discrete product rule for U(delta, theta_m) = ripple(theta_m) * U0(delta):
            let ddelta_step = delta_1 - delta_0;
            let r_bar = 0.5 * (sm_0.ripple + sm_1.ripple);
            let u0_bar = 0.5 * (sm_0.u0_el + sm_1.u0_el);
            let f_el_dg = if sm_0.in_deadzone && sm_1.in_deadzone {
                0.0
            } else if ddelta_step.abs() > 1.0e-13 {
                r_bar * (sm_1.u0_el - sm_0.u0_el) / ddelta_step
            } else {
                r_bar * sm_mid.f0_el
            };
            let tau_mesh_dg = if sm_0.ripple == sm_1.ripple && sm_mid.dr_dtheta == 0.0 {
                0.0
            } else if dtheta.abs() > 1.0e-12 {
                -u0_bar * (sm_1.ripple - sm_0.ripple) / dtheta
            } else {
                -u0_bar * sm_mid.dr_dtheta
            };

            // Exact Gonzalez discrete gradient of conservative cogging detent potential U_cog(theta):
            let tau_cog_dg = if self.motor.cogging_count == 0 {
                0.0
            } else if dtheta.abs() > 1.0e-12 {
                let u_cog_1 = self.motor.cogging_potential_j(theta_1);
                -(u_cog_1 - u_cog_0) / dtheta
            } else {
                self.motor.cogging_torque(theta_mid)
            };

            // Coupled exact-exponential Dahl hysteresis force & saturation-aware tangent.
            // During harmonic-drive ratcheting (`|delta| > d_lim`), elastic fiber strain freezes
            // at `±d_lim` while teeth slip so Dahl hysteresis stays strictly energy-conserving.
            let (ddelta_fib_mid, fiber_ratio) =
                if let Some(d_lim) = self.transmission.harmonic_fiber_limit_deflection() {
                    let df0 = delta_0.clamp(-d_lim, d_lim);
                    let df1 = delta_1.clamp(-d_lim, d_lim);
                    let df_step = df1 - df0;
                    let ratio_f = if ddelta_step.abs() > MIN_REG_EPS {
                        (df_step / ddelta_step).clamp(0.0, 1.0)
                    } else if delta_mid.abs() >= d_lim {
                        0.0
                    } else {
                        1.0
                    };
                    (df_step / h, ratio_f)
                } else {
                    (ddelta_mid, 1.0)
                };
            let (z_next, z_avg, hyst_k_raw, hyst_diss) =
                eval_dahl_substep(cur.hysteresis_z, ddelta_fib_mid, h, dahl_sigma, dahl_tau);
            let f_hyst = fiber_ratio * (dahl_sigma * z_avg);
            let hyst_k = fiber_ratio * fiber_ratio * hyst_k_raw;
            let c_eff = if sm_mid.in_deadzone && !sm_1.in_deadzone {
                0.5 * sm_1.c_eff
            } else {
                sm_mid.c_eff
            };
            let f_conserv = f_el_dg + f_hyst;
            let elastic_capped = sm_0.elastic_capped || sm_1.elastic_capped || sm_mid.elastic_capped;
            let (f_clamped, f_damp_eff, clipped, tension_clipped) = clamp_stage_damping(
                f_conserv,
                c_eff * ddelta_mid,
                sm_mid.overload_limit,
                sm_mid.tension_only,
                elastic_capped,
            );

            let (k_imp, c_imp) = if clipped || tension_clipped {
                (0.0, 0.0)
            } else if sm_mid.in_deadzone && sm_1.in_deadzone {
                (hyst_k, 0.0)
            } else if sm_mid.in_deadzone {
                (0.5 * sm_1.k_el + hyst_k, 0.5 * sm_1.c_eff)
            } else {
                (sm_mid.k_el + hyst_k, sm_mid.c_eff)
            };
            let g2 = g_eff * g_eff;
            let a_mat = self.motor.rotor_inertia_kg_m2
                + 0.5 * h * (b_eff + c_imp * g2)
                + 0.25 * h * h * k_imp * g2;

            let res_no_fric = self.motor.rotor_inertia_kg_m2 * (omega_cand - cur.motor_vel_rad_s)
                - h * (tau_em + tau_cog_dg + tau_mesh_dg - g_eff * f_clamped - b_eff * omega_avg);

            MidpointBalance {
                omega_avg,
                theta_1,
                g_eff,
                ddelta_mid,
                sm_1,
                sm_mid,
                z_next,
                hyst_k,
                hyst_diss,
                c_eff,
                f_damp_eff,
                f_clamped,
                clipped,
                tension_clipped,
                a_mat,
                res_no_fric,
            }
        };

        // 2. Solve frictionless trial velocity `omega_star`.
        let mut omega_star = cur.motor_vel_rad_s;
        let mut bal_star = eval_balance(omega_star);
        for _iter in 0..6 {
            let delta_w = -bal_star.res_no_fric / bal_star.a_mat;
            omega_star += delta_w;
            bal_star = eval_balance(omega_star);
            if delta_w.abs() <= 1.0e-13 * (1.0 + omega_star.abs()) {
                break;
            }
        }

        // 3. Asymmetric forward vs. backdriving load-dependent friction + Stribeck + core hysteresis.
        let trial_out_power = bal_star.f_clamped * (bal_star.g_eff * omega_star);
        let is_backdriving_sub = trial_out_power < -MIN_REG_EPS
            || (trial_out_power.abs() <= MIN_REG_EPS && bal_star.f_clamped * xd_act < -MIN_REG_EPS);
        let load_torque_m = bal_star.g_eff * bal_star.f_clamped.abs();
        let tau_load_fric = if is_backdriving_sub {
            (1.0 - eta_back_signed).max(0.0) * load_torque_m
        } else {
            ((1.0 / eta_fwd) - 1.0).max(0.0) * load_torque_m
        };
        let tau_noload = self.friction.stribeck_torque(cur.motor_vel_rad_s)
            + self.motor.iron_loss_nm
            + bal_star.sm_mid.preload_motor_nm
            + if brake_engaged {
                self.holding_brake_torque_nm
            } else {
                0.0
            };
        let tau_fric_cap = (tau_noload + tau_load_fric).max(0.0);

        // 4. Exact nonlinear Moreau stick-slip complementarity with exact zero-crossing event split
        //    (guaranteeing `tau_fric_applied * omega_avg >= 0` and `< 1e-11` first-law closure
        //    even under full nonlinear compliance, backlash impacts, Dahl hysteresis, cogging, and
        //    heavy asymmetric friction).
        let (omega_next, tau_fric_applied, sticking, bal_final) = if tau_fric_cap <= 0.0 {
            (omega_star, 0.0, false, bal_star)
        } else {
            let bal_zero = eval_balance(0.0);
            let tau_f_stick = -bal_zero.res_no_fric / h;
            if tau_f_stick.abs() <= tau_fric_cap * (1.0 + 1.0e-12) {
                (0.0, tau_f_stick, true, bal_zero)
            } else {
                let s = if tau_f_stick >= 0.0 { 1.0 } else { -1.0 };
                let mut omega_s = omega_star - s * (h * tau_fric_cap / bal_star.a_mat);
                if s * omega_s < 0.0 {
                    omega_s = 0.0;
                }
                let mut bal_s = eval_balance(omega_s);
                let mut stuck = false;
                for _ in 0..8 {
                    let r_s = bal_s.res_no_fric + h * s * tau_fric_cap;
                    let dw = -r_s / bal_s.a_mat;
                    omega_s += dw;
                    if s * omega_s <= 0.0 {
                        stuck = true;
                        break;
                    }
                    bal_s = eval_balance(omega_s);
                    if dw.abs() <= 1.0e-13 * (1.0 + omega_s.abs()) {
                        break;
                    }
                }
                if stuck {
                    (0.0, tau_f_stick, true, bal_zero)
                } else {
                    // Use exact discrete momentum-balance friction (matches `s * tau_fric_cap` to ~1e-13).
                    let tau_f_exact = -bal_s.res_no_fric / h;
                    (omega_s, tau_f_exact, false, bal_s)
                }
            }
        };

        // If the rotor reversed across zero inside this substep (so midpoint friction work
        // `tau_fric_applied * omega_avg < 0`), split directly at the exact braking zero-crossing
        // time so `[0, h1]` decelerates monotonically to `0` (`tau_fric * omega_avg > 0`) and
        // `[h1, h]` starts from `omega = 0` (`tau_fric * omega_avg >= 0` identically).
        if split_depth > 0
            && cur.motor_vel_rad_s.abs() > MIN_REG_EPS
            && tau_fric_applied * bal_final.omega_avg
                < -1.0e-15 * (1.0 + tau_fric_cap * bal_final.omega_avg.abs())
        {
            let s0 = if cur.motor_vel_rad_s >= 0.0 { 1.0 } else { -1.0 };
            let p0 = self.motor.rotor_inertia_kg_m2 * cur.motor_vel_rad_s.abs();
            // Exact stopping time fraction `t_stop / h = J_m |w0| / (h * (-s0*tau_drive + tau_fric_cap))`,
            // using `bal_zero.res_no_fric = -J_m * w0 - h * tau_drive` when sticking or secant when sliding.
            let frac = if split_depth % 2 == 1 {
                0.5
            } else if cur.motor_vel_rad_s * omega_next < 0.0 {
                (cur.motor_vel_rad_s.abs() / (cur.motor_vel_rad_s.abs() + omega_next.abs()))
                    .clamp(1.0e-6, 0.8)
            } else {
                let denom = h * tau_fric_cap + s0 * bal_final.res_no_fric + p0;
                if denom > p0 {
                    (p0 / denom).clamp(1.0e-6, 0.8)
                } else {
                    0.5
                }
            };
            let h1 = frac * h;
            let h2 = h - h1;
            let q_split = q_start_sub + dq_sub * frac;
            let mid_st = self.step_subinterval(
                cur,
                command,
                q_start_sub,
                q_split,
                qd_out,
                h1,
                v_bus,
                t_sink,
                motoring_throttle,
                eta_fwd,
                eta_back_signed,
                dahl_sigma,
                dahl_tau,
                has_dynamic_current,
                has_inductor_energy,
                split_depth - 1,
                acc,
            )?;
            return self.step_subinterval(
                mid_st,
                command,
                q_split,
                q_end_sub,
                qd_out,
                h2,
                v_bus,
                t_sink,
                motoring_throttle,
                eta_fwd,
                eta_back_signed,
                dahl_sigma,
                dahl_tau,
                has_dynamic_current,
                has_inductor_energy,
                split_depth - 1,
                acc,
            );
        }

        acc.end_sticking = sticking;
        if local_voltage_limited {
            acc.any_voltage_limited = true;
        }
        if bal_final.clipped {
            acc.any_clipped = true;
        }
        let tau_out_sub = r_sec * bal_final.f_clamped;
        let r_sec2 = r_sec * r_sec;
        if !(sm_0.in_deadzone && bal_final.sm_1.in_deadzone)
            && !(bal_final.clipped || bal_final.tension_clipped)
        {
            let k_sub_stage = if bal_final.sm_mid.in_deadzone {
                0.5 * bal_final.sm_1.k_el
            } else {
                bal_final.sm_mid.k_el
            };
            acc.sum_k_out_dt += (k_sub_stage + bal_final.hyst_k) * r_sec2 * h;
            acc.sum_d_out_dt += bal_final.c_eff * r_sec2 * h;
        }

        let du_ind = if has_inductor_energy {
            0.5 * self.motor.q_inductance_h
                * (i_next * i_next - cur.motor_current_a * cur.motor_current_a)
        } else {
            0.0
        };

        let omega_avg = bal_final.omega_avg;
        let mut p_copper = r_t * (i_q_sq_avg + i_d_avg * i_d_avg);
        if passive_zero_voltage_freewheel && has_inductor_energy {
            // Exact passive zero-vector / body-diode Kirchhoff closure (`v_q == 0`):
            // aligns copper dissipation with the post-step midpoint rotor speed `omega_avg`
            // so a disconnected inverter draws strictly <= 0 J while preserving exact First Law.
            let max_passive_cu = (-du_ind / h - tau_em * omega_avg).max(0.0);
            if p_copper > max_passive_cu {
                p_copper = max_passive_cu;
            }
        }
        let iron_share = if tau_fric_cap > MIN_REG_EPS {
            (self.motor.iron_loss_nm / tau_fric_cap).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let dry_power = (tau_fric_applied * omega_avg).max(0.0);
        let p_core = dry_power * iron_share + self.motor.eddy_loss_nms_rad * omega_avg * omega_avg;
        let p_fric_mech = dry_power * (1.0 - iron_share) + b_grease * omega_avg * omega_avg;
        let p_struct_damp = (bal_final.f_damp_eff * bal_final.ddelta_mid).max(0.0);

        // 5. Cancellation-free exact exponential lumped winding thermal update.
        let (temp_next, dtemp_sub) = if self.motor.r_th_k_per_w > 0.0 {
            let p_heat = p_copper
                + p_core
                + self.motor.gear_heat_fraction
                    * (p_fric_mech + p_struct_damp + bal_final.hyst_diss / h);
            let tau_th = self.motor.r_th_k_per_w * self.motor.c_th_j_per_k;
            let ratio_th = h / tau_th;
            let one_minus_exp = -det::expm1(-ratio_th);
            let dt_raw = ((t_sink - cur.winding_temp_k) + self.motor.r_th_k_per_w * p_heat)
                * one_minus_exp;
            let t_raw = cur.winding_temp_k + dt_raw;
            if t_raw >= 1.0 {
                (t_raw, dt_raw)
            } else {
                (1.0, 1.0 - cur.winding_temp_k)
            }
        } else {
            (cur.winding_temp_k, 0.0)
        };
        acc.delta_temp_k += dtemp_sub;

        acc.sum_tau_out_dt += tau_out_sub * h;
        acc.sum_tau_em_dt += tau_em * h;
        acc.sum_current_dt += i_avg * h;
        acc.sum_id_dt += i_d_avg * h;
        acc.copper_loss_j += p_copper * h;
        acc.core_loss_j += p_core * h;
        acc.friction_dissipated_j += p_fric_mech * h;
        acc.hysteresis_dissipated_j += bal_final.hyst_diss;
        acc.structural_damping_dissipated_j += p_struct_damp * h;
        acc.electrical_input_j += (p_copper + tau_em * omega_avg) * h + du_ind;
        let out_work_sub = tau_out_sub * qd_out * h;
        acc.output_mechanical_work_j += out_work_sub;
        acc.net_output_power_acc += out_work_sub;

        Ok(DrivetrainState {
            motor_pos_rad: bal_final.theta_1,
            motor_vel_rad_s: omega_next,
            motor_current_a: i_next,
            hysteresis_z: bal_final.z_next,
            winding_temp_k: temp_next,
        })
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
                d_inductance_h: 0.0,
                pole_pairs: 10.0,
                bus_voltage_v: 48.0,
                peak_current_a: 18.0,
                continuous_current_a: 7.5,
                magnetic_saturation_current_a: 32.0,
                current_loop_bandwidth_hz: 1_200.0,
                max_field_weakening_current_a: 0.0,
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
                magnet_alpha_per_k: NDFEB_MAGNET_ALPHA_PER_K,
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
            holding_brake_torque_nm: 0.60,
            motor_encoder_bits: 0,
            output_encoder_bits: 0,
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
                d_inductance_h: 0.0,
                pole_pairs: 14.0,
                bus_voltage_v: 52.0,
                peak_current_a: 20.0,
                continuous_current_a: 8.5,
                magnetic_saturation_current_a: 35.0,
                current_loop_bandwidth_hz: 1_500.0,
                max_field_weakening_current_a: 0.0,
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
                magnet_alpha_per_k: NDFEB_MAGNET_ALPHA_PER_K,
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
            holding_brake_torque_nm: 0.85,
            motor_encoder_bits: 0,
            output_encoder_bits: 0,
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
                d_inductance_h: 0.0,
                pole_pairs: 14.0,
                bus_voltage_v: 52.0,
                peak_current_a: 38.0,
                continuous_current_a: 14.0,
                magnetic_saturation_current_a: 65.0,
                current_loop_bandwidth_hz: 1_500.0,
                max_field_weakening_current_a: 0.0,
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
                magnet_alpha_per_k: NDFEB_MAGNET_ALPHA_PER_K,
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
            holding_brake_torque_nm: 1.20,
            motor_encoder_bits: 0,
            output_encoder_bits: 0,
            max_substeps: DEFAULT_MAX_DRIVETRAIN_SUBSTEPS,
        }
    }

    /// Representative single-stage quasi-direct-drive (QDD) planetary humanoid leg actuator
    /// (`N = 9.0`, 48 V frameless BLDC, ~120 N·m peak torque, 95%/93% bidirectional efficiency,
    /// ultra-low backdrive drag, 0.12° backlash, 21-tooth mesh ripple).
    ///
    /// The name is historical: this is the generic 120 N·m class, not a G1 joint. Its reflected
    /// inertia is 0.0113 kg·m² where the G1's knee has 0.0251, and the G1 uses two-stage trains.
    /// For the robot itself use [`Self::unitree_g1_7520_22_class`] (knee, hip roll) and
    /// [`Self::unitree_g1_7520_14_class`] (hip pitch, hip yaw, waist yaw).
    #[must_use]
    pub fn unitree_g1_qdd_knee_class() -> Self {
        Self {
            motor: PmsmMotorParams {
                rotor_inertia_kg_m2: 1.4e-4,
                torque_constant_nm_per_a: 0.145,
                back_emf_v_s_per_rad: 0.145,
                phase_resistance_ohm: 0.14,
                q_inductance_h: 1.4e-4,
                d_inductance_h: 0.0,
                pole_pairs: 21.0,
                bus_voltage_v: 48.0,
                peak_current_a: 95.0,
                continuous_current_a: 16.0,
                magnetic_saturation_current_a: 140.0,
                current_loop_bandwidth_hz: 1_500.0,
                max_field_weakening_current_a: 0.0,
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
                magnet_alpha_per_k: NDFEB_MAGNET_ALPHA_PER_K,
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
            holding_brake_torque_nm: 0.0,
            motor_encoder_bits: 0,
            output_encoder_bits: 0,
            max_substeps: DEFAULT_MAX_DRIVETRAIN_SUBSTEPS,
        }
    }

    /// Unitree G1 knee and hip-roll actuator, the 7520 motor behind its 22.5:1 two-stage
    /// planetary train: 139 N·m, 20 rad/s, reflected inertia 0.0251 kg·m².
    ///
    /// See [`Self::unitree_g1_7520_14_class`] for which numbers are published and which are not.
    #[must_use]
    pub fn unitree_g1_7520_22_class() -> Self {
        // 4.5 x 5; 0.025101925 kg·m² at the joint.
        Self::unitree_g1_7520(22.5, 0.025_101_925, 139.0)
    }

    /// Unitree G1 hip-pitch, hip-yaw and waist-yaw actuator, the same 7520 motor behind a
    /// 14.3:1 two-stage planetary train: 88 N·m, 32 rad/s, reflected inertia 0.0102 kg·m².
    ///
    /// Published (Unitree's motor table, as carried by mjlab's `g1_constants.py` and BeyondMimic's
    /// `whole_body_tracking`; the efforts also stand in MuJoCo Menagerie's `unitree_g1`): both
    /// stage ratios, the inertias of the three rotating stages, the effort limit and the speed
    /// limit. The two joints agree on one motor: 6.2 N·m of rotor torque before gear losses and
    /// 450-458 rad/s of rotor speed each.
    ///
    /// Derived: `K_t = K_e` puts the no-load speed on a 48 V bus at the published speed limit,
    /// and the peak current reaches the published effort through the assumed gear efficiency.
    ///
    /// Not published, assumed here for a frameless motor of this size: phase resistance
    /// (a motor constant of 0.26 N·m/√W), inductance, saturation, friction, gear efficiency,
    /// compliance, backlash and the whole thermal path. The continuous current follows from the
    /// assumed thermal path, so the continuous torque (about 20 N·m here, 32 N·m at the knee) is
    /// an estimate of the class and not a rating by Unitree.
    #[must_use]
    pub fn unitree_g1_7520_14_class() -> Self {
        // 4.5 x (1 + 48/22); 0.010177520 kg·m² at the joint.
        Self::unitree_g1_7520(4.5 * (1.0 + 48.0 / 22.0), 0.010_177_520, 88.0)
    }

    /// The G1's 7520 motor behind a two-stage planetary of the given total ratio. The inertia of
    /// both stages is lumped at the rotor, so that the joint sees the published armature.
    fn unitree_g1_7520(ratio: f64, joint_inertia_kg_m2: f64, effort_nm: f64) -> Self {
        Self {
            motor: PmsmMotorParams {
                rotor_inertia_kg_m2: joint_inertia_kg_m2 / (ratio * ratio),
                torque_constant_nm_per_a: 0.105,
                back_emf_v_s_per_rad: 0.105,
                phase_resistance_ohm: 0.16,
                q_inductance_h: 1.4e-4,
                d_inductance_h: 0.0,
                pole_pairs: 21.0,
                bus_voltage_v: 48.0,
                peak_current_a: 76.0,
                continuous_current_a: 15.5,
                magnetic_saturation_current_a: 120.0,
                current_loop_bandwidth_hz: 1_500.0,
                max_field_weakening_current_a: 0.0,
                iron_loss_nm: 0.012,
                eddy_loss_nms_rad: 2.0e-5,
                cogging: [
                    CoggingHarmonic {
                        order: 42.0,
                        amplitude_nm: 0.015,
                        phase_rad: 0.0,
                    },
                    CoggingHarmonic::default(),
                ],
                cogging_count: 1,
                copper_alpha_per_k: COPPER_ALPHA_PER_K,
                magnet_alpha_per_k: NDFEB_MAGNET_ALPHA_PER_K,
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
                ratio,
                compliance: ComplianceLaw::Cubic {
                    k1: 14_000.0,
                    k3: 0.0,
                },
                structural_damping: 1.8,
                backlash_half_rad: 0.00105,
                efficiency_fwd: 0.92,
                efficiency_back: 0.89,
                mesh_ripple_order: 21.0,
                mesh_ripple_fraction: 0.015,
                peak_torque_nm: Some(effort_nm),
            },
            holding_brake_torque_nm: 0.0,
            motor_encoder_bits: 0,
            output_encoder_bits: 0,
            max_substeps: DEFAULT_MAX_DRIVETRAIN_SUBSTEPS,
        }
    }

    /// Unitree G1 shoulder, elbow, wrist-roll, waist-roll/pitch, and ankle-pitch/roll actuator,
    /// the 5020 motor behind its 16:1 two-stage planetary train (`(1 + 46/18) * (1 + 56/16) = 16`):
    /// 25 N·m, 37 rad/s, reflected inertia 0.003609725 kg·m² per motor.
    ///
    /// Published (Unitree's motor table as carried by `mjlab`'s `g1_constants.py` and
    /// `fs_mbd::robot_models::unitree_g1_29dof`): both stage ratios, the inertias of the three
    /// rotating stages `(0.139e-4, 0.017e-4, 0.169e-4)`, effort limit `25 N·m`, and speed limit
    /// `37 rad/s`. Note: G1 ankle and waist pitch/roll axes couple two parallel 5020 motors via
    /// closed-chain linkages for 50 N·m combined axis torque (see
    /// [`DifferentialDrivetrainPair::unitree_g1_parallel_ankle_pair`] and
    /// [`DifferentialDrivetrainPair::unitree_g1_parallel_waist_pair`]); this preset models one
    /// 5020 unit.
    ///
    /// Derived: `K_t = K_e` puts the no-load speed on a 48 V bus at `37 rad/s`, and `peak_current_a`
    /// reaches `25 N·m` through the assumed gear efficiency and magnetic saturation.
    ///
    /// Not published, assumed here for a frameless motor of this class: phase resistance,
    /// inductance, saturation scale, cogging, friction, gear efficiency, compliance, backlash,
    /// and lumped thermal path (`continuous_current_a` follows from the assumed thermal path and
    /// is an estimate of the class, not a rating by Unitree).
    #[must_use]
    pub fn unitree_g1_5020_class() -> Self {
        // (1 + 46/18) * (1 + 56/16) = (32/9) * (9/2) = 16.0; armature 0.003609725 kg·m².
        let ratio = (1.0 + 46.0 / 18.0) * (1.0 + 56.0 / 16.0);
        let joint_inertia_kg_m2 = 0.003_609_725;
        Self {
            motor: PmsmMotorParams {
                rotor_inertia_kg_m2: joint_inertia_kg_m2 / (ratio * ratio),
                torque_constant_nm_per_a: 0.081,
                back_emf_v_s_per_rad: 0.081,
                phase_resistance_ohm: 0.36,
                q_inductance_h: 1.8e-4,
                d_inductance_h: 0.0,
                pole_pairs: 14.0,
                bus_voltage_v: 48.0,
                peak_current_a: 23.8,
                continuous_current_a: 7.5,
                magnetic_saturation_current_a: 45.0,
                current_loop_bandwidth_hz: 1_500.0,
                max_field_weakening_current_a: 0.0,
                iron_loss_nm: 0.005,
                eddy_loss_nms_rad: 8.0e-6,
                cogging: [
                    CoggingHarmonic {
                        order: 28.0,
                        amplitude_nm: 0.006,
                        phase_rad: 0.0,
                    },
                    CoggingHarmonic::default(),
                ],
                cogging_count: 1,
                copper_alpha_per_k: COPPER_ALPHA_PER_K,
                magnet_alpha_per_k: NDFEB_MAGNET_ALPHA_PER_K,
                t_ref_k: KELVIN_AT_20C,
                r_th_k_per_w: 2.4,
                c_th_j_per_k: 85.0,
                t_amb_k: KELVIN_AT_25C,
                t_derate_start_k: 368.15, // 95 °C
                t_shutdown_k: 403.15,     // 130 °C
                gear_heat_fraction: 0.25,
            },
            friction: MotorFrictionParams {
                coulomb_nm: 0.006,
                static_nm: 0.009,
                stribeck_vel_rad_s: 3.0,
                viscous_nms_rad: 2.0e-5,
                grease_temp_beta_per_k: 0.008,
                t_ref_k: KELVIN_AT_25C,
            },
            transmission: TransmissionKind::PlanetaryQdd {
                ratio,
                compliance: ComplianceLaw::Cubic {
                    k1: 6_500.0,
                    k3: 0.0,
                },
                structural_damping: 0.9,
                backlash_half_rad: 0.0012,
                efficiency_fwd: 0.92,
                efficiency_back: 0.89,
                mesh_ripple_order: 18.0,
                mesh_ripple_fraction: 0.015,
                peak_torque_nm: Some(25.0),
            },
            holding_brake_torque_nm: 0.0,
            motor_encoder_bits: 0,
            output_encoder_bits: 0,
            max_substeps: DEFAULT_MAX_DRIVETRAIN_SUBSTEPS,
        }
    }

    /// Unitree G1 wrist-pitch and wrist-yaw actuator, the 4010 motor behind its 25:1 two-stage
    /// planetary train (`5 x 5`): 5 N·m, 22 rad/s, reflected inertia 0.00425 kg·m².
    ///
    /// Published (Unitree's motor table as carried by `mjlab`'s `g1_constants.py` and
    /// `fs_mbd::robot_models::unitree_g1_29dof`): both stage ratios `(5, 5)`, rotor inertia
    /// `0.068e-4 kg·m²`, effort limit `5 N·m`, and speed limit `22 rad/s`.
    ///
    /// Derived: `K_t = K_e` puts the no-load speed on a 48 V bus at `22 rad/s`, and `peak_current_a`
    /// reaches `5 N·m` through the assumed gear efficiency and magnetic saturation.
    ///
    /// Not published, assumed here for a compact frameless motor of this class: phase resistance,
    /// inductance, saturation scale, cogging, friction, gear efficiency, compliance, backlash,
    /// and lumped thermal path (`continuous_current_a` follows from the assumed thermal path and
    /// is an estimate of the class, not a rating by Unitree).
    #[must_use]
    pub fn unitree_g1_4010_class() -> Self {
        let ratio = 25.0;
        let joint_inertia_kg_m2 = 0.004_25;
        Self {
            motor: PmsmMotorParams {
                rotor_inertia_kg_m2: joint_inertia_kg_m2 / (ratio * ratio),
                torque_constant_nm_per_a: 0.087,
                back_emf_v_s_per_rad: 0.087,
                phase_resistance_ohm: 1.6,
                q_inductance_h: 2.8e-4,
                d_inductance_h: 0.0,
                pole_pairs: 12.0,
                bus_voltage_v: 48.0,
                peak_current_a: 2.84,
                continuous_current_a: 2.2,
                magnetic_saturation_current_a: 6.0,
                current_loop_bandwidth_hz: 1_800.0,
                max_field_weakening_current_a: 0.0,
                iron_loss_nm: 0.0015,
                eddy_loss_nms_rad: 2.5e-6,
                cogging: [
                    CoggingHarmonic {
                        order: 24.0,
                        amplitude_nm: 0.002,
                        phase_rad: 0.0,
                    },
                    CoggingHarmonic::default(),
                ],
                cogging_count: 1,
                copper_alpha_per_k: COPPER_ALPHA_PER_K,
                magnet_alpha_per_k: NDFEB_MAGNET_ALPHA_PER_K,
                t_ref_k: KELVIN_AT_20C,
                r_th_k_per_w: 5.5,
                c_th_j_per_k: 32.0,
                t_amb_k: KELVIN_AT_25C,
                t_derate_start_k: 368.15, // 95 °C
                t_shutdown_k: 403.15,     // 130 °C
                gear_heat_fraction: 0.25,
            },
            friction: MotorFrictionParams {
                coulomb_nm: 0.0015,
                static_nm: 0.0024,
                stribeck_vel_rad_s: 3.5,
                viscous_nms_rad: 5.0e-6,
                grease_temp_beta_per_k: 0.008,
                t_ref_k: KELVIN_AT_25C,
            },
            transmission: TransmissionKind::PlanetaryQdd {
                ratio,
                compliance: ComplianceLaw::Cubic {
                    k1: 1_800.0,
                    k3: 0.0,
                },
                structural_damping: 0.3,
                backlash_half_rad: 0.0015,
                efficiency_fwd: 0.90,
                efficiency_back: 0.86,
                mesh_ripple_order: 15.0,
                mesh_ripple_fraction: 0.015,
                peak_torque_nm: Some(5.0),
            },
            holding_brake_torque_nm: 0.0,
            motor_encoder_bits: 0,
            output_encoder_bits: 0,
            max_substeps: DEFAULT_MAX_DRIVETRAIN_SUBSTEPS,
        }
    }

    /// Map any canonical Unitree G1 29-DoF joint name (`fs_mbd::robot_models::unitree_g1_29dof`)
    /// to its published motor class (`7520_22`, `7520_14`, `5020`, or `4010`).
    #[must_use]
    pub fn for_unitree_g1_joint(joint_name: &str) -> Option<Self> {
        match joint_name.trim() {
            "left_knee_joint"
            | "right_knee_joint"
            | "left_hip_roll_joint"
            | "right_hip_roll_joint" => Some(Self::unitree_g1_7520_22_class()),
            "left_hip_pitch_joint"
            | "right_hip_pitch_joint"
            | "left_hip_yaw_joint"
            | "right_hip_yaw_joint"
            | "waist_yaw_joint" => Some(Self::unitree_g1_7520_14_class()),
            "left_ankle_pitch_joint"
            | "right_ankle_pitch_joint"
            | "left_ankle_roll_joint"
            | "right_ankle_roll_joint"
            | "waist_roll_joint"
            | "waist_pitch_joint"
            | "left_shoulder_pitch_joint"
            | "right_shoulder_pitch_joint"
            | "left_shoulder_roll_joint"
            | "right_shoulder_roll_joint"
            | "left_shoulder_yaw_joint"
            | "right_shoulder_yaw_joint"
            | "left_elbow_joint"
            | "right_elbow_joint"
            | "left_wrist_roll_joint"
            | "right_wrist_roll_joint" => Some(Self::unitree_g1_5020_class()),
            "left_wrist_pitch_joint"
            | "right_wrist_pitch_joint"
            | "left_wrist_yaw_joint"
            | "right_wrist_yaw_joint" => Some(Self::unitree_g1_4010_class()),
            _ => None,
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
                d_inductance_h: 0.0,
                pole_pairs: 21.0,
                bus_voltage_v: 28.8,
                peak_current_a: 62.0,
                continuous_current_a: 11.5,
                magnetic_saturation_current_a: 95.0,
                current_loop_bandwidth_hz: 1_500.0,
                max_field_weakening_current_a: 0.0,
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
                magnet_alpha_per_k: NDFEB_MAGNET_ALPHA_PER_K,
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
            holding_brake_torque_nm: 0.0,
            motor_encoder_bits: 0,
            output_encoder_bits: 0,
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
                d_inductance_h: 0.0,
                pole_pairs: 14.0,
                bus_voltage_v: 48.0,
                peak_current_a: 55.0,
                continuous_current_a: 13.5,
                magnetic_saturation_current_a: 90.0,
                current_loop_bandwidth_hz: 1_200.0,
                max_field_weakening_current_a: 0.0,
                iron_loss_nm: 0.012,
                eddy_loss_nms_rad: 2.0e-5,
                cogging: [CoggingHarmonic::default(); MAX_COGGING_HARMONICS],
                cogging_count: 0,
                copper_alpha_per_k: COPPER_ALPHA_PER_K,
                magnet_alpha_per_k: NDFEB_MAGNET_ALPHA_PER_K,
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
            holding_brake_torque_nm: 1.80,
            motor_encoder_bits: 0,
            output_encoder_bits: 0,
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
                d_inductance_h: 0.0,
                pole_pairs: 4.0,
                bus_voltage_v: 24.0,
                peak_current_a: 4.5,
                continuous_current_a: 1.8,
                magnetic_saturation_current_a: 8.0,
                current_loop_bandwidth_hz: 2_000.0,
                max_field_weakening_current_a: 0.0,
                iron_loss_nm: 0.0005,
                eddy_loss_nms_rad: 1.0e-6,
                cogging: [CoggingHarmonic::default(); MAX_COGGING_HARMONICS],
                cogging_count: 0,
                copper_alpha_per_k: COPPER_ALPHA_PER_K,
                magnet_alpha_per_k: NDFEB_MAGNET_ALPHA_PER_K,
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
                linkage: LinkageKinematics::Pulley {
                    radius_m: 0.010,
                    sign: 1.0,
                },
                max_tension_n: Some(120.0),
            },
            holding_brake_torque_nm: 0.0,
            motor_encoder_bits: 0,
            output_encoder_bits: 0,
            max_substeps: DEFAULT_MAX_DRIVETRAIN_SUBSTEPS,
        }
    }

    /// Antagonistic extensor twin of [`Self::optimus_hand_tendon_class`] (`sign = -1.0`),
    /// designed to be co-attached onto the same revolute finger joint for bidirectional
    /// unilateral tendon actuation and variable co-contraction stiffness.
    #[must_use]
    pub fn optimus_hand_tendon_extensor_class() -> Self {
        let mut spec = Self::optimus_hand_tendon_class();
        if let TransmissionKind::SeriesElasticTendon { ref mut linkage, .. } = spec.transmission {
            *linkage = LinkageKinematics::Pulley {
                radius_m: 0.010,
                sign: -1.0,
            };
        }
        spec
    }

    /// Representative Unitree H1 / M107-class heavy humanoid salient-pole IPM QDD knee/hip
    /// actuator (`N = 12.0`, 52 V bus, ~360 N·m peak torque, magnetic saliency
    /// `L_d = 1.35e-4 H < L_q = 2.10e-4 H` with MTPA reluctance torque & 35 A FOC field
    /// weakening, 94%/92% bidirectional efficiency, 2.5 N·m motor-side parking brake).
    #[must_use]
    pub fn unitree_h1_m107_ipm_knee_class() -> Self {
        Self {
            motor: PmsmMotorParams {
                rotor_inertia_kg_m2: 2.8e-4,
                torque_constant_nm_per_a: 0.24,
                back_emf_v_s_per_rad: 0.24,
                phase_resistance_ohm: 0.095,
                q_inductance_h: 2.1e-4,
                d_inductance_h: 1.35e-4,
                pole_pairs: 21.0,
                bus_voltage_v: 52.0,
                peak_current_a: 125.0,
                continuous_current_a: 22.0,
                magnetic_saturation_current_a: 185.0,
                current_loop_bandwidth_hz: 1_500.0,
                max_field_weakening_current_a: 35.0,
                iron_loss_nm: 0.028,
                eddy_loss_nms_rad: 4.0e-5,
                cogging: [
                    CoggingHarmonic {
                        order: 42.0,
                        amplitude_nm: 0.032,
                        phase_rad: 0.0,
                    },
                    CoggingHarmonic::default(),
                ],
                cogging_count: 1,
                copper_alpha_per_k: COPPER_ALPHA_PER_K,
                magnet_alpha_per_k: NDFEB_MAGNET_ALPHA_PER_K,
                t_ref_k: KELVIN_AT_20C,
                r_th_k_per_w: 1.1,
                c_th_j_per_k: 240.0,
                t_amb_k: KELVIN_AT_25C,
                t_derate_start_k: 368.15,
                t_shutdown_k: 408.15,
                gear_heat_fraction: 0.25,
            },
            friction: MotorFrictionParams {
                coulomb_nm: 0.022,
                static_nm: 0.032,
                stribeck_vel_rad_s: 2.2,
                viscous_nms_rad: 7.5e-5,
                grease_temp_beta_per_k: 0.008,
                t_ref_k: KELVIN_AT_25C,
            },
            transmission: TransmissionKind::PlanetaryQdd {
                ratio: 12.0,
                compliance: ComplianceLaw::Cubic {
                    k1: 26_000.0,
                    k3: 0.0,
                },
                structural_damping: 3.0,
                backlash_half_rad: 0.0009,
                efficiency_fwd: 0.94,
                efficiency_back: 0.92,
                mesh_ripple_order: 24.0,
                mesh_ripple_fraction: 0.015,
                peak_torque_nm: Some(360.0),
            },
            holding_brake_torque_nm: 2.5,
            motor_encoder_bits: 0,
            output_encoder_bits: 0,
            max_substeps: DEFAULT_MAX_DRIVETRAIN_SUBSTEPS,
        }
    }

    /// Representative Tesla Optimus–class compact inverted planetary roller screw linear
    /// ankle/forearm actuator (`lead = 1.5 mm/rev`, `d_m = 8 mm`, rolling thread `mu = 0.010`
    /// -> ~85.6%/83.2% forward/backdrive efficiency, `2.2 kN` peak force, `210 mm / 36 mm`
    /// pushrod crank-slider linkage, `0.35 N·m` holding brake, NdFeB thermal flux derating).
    #[must_use]
    pub fn optimus_linear_ankle_roller_screw_class() -> Self {
        Self {
            motor: PmsmMotorParams {
                rotor_inertia_kg_m2: 1.8e-5,
                torque_constant_nm_per_a: 0.052,
                back_emf_v_s_per_rad: 0.052,
                phase_resistance_ohm: 0.34,
                q_inductance_h: 2.0e-4,
                d_inductance_h: 0.0,
                pole_pairs: 10.0,
                bus_voltage_v: 52.0,
                peak_current_a: 18.0,
                continuous_current_a: 6.5,
                magnetic_saturation_current_a: 30.0,
                current_loop_bandwidth_hz: 1_800.0,
                max_field_weakening_current_a: 0.0,
                iron_loss_nm: 0.005,
                eddy_loss_nms_rad: 8.0e-6,
                cogging: [
                    CoggingHarmonic {
                        order: 20.0,
                        amplitude_nm: 0.004,
                        phase_rad: 0.0,
                    },
                    CoggingHarmonic::default(),
                ],
                cogging_count: 1,
                copper_alpha_per_k: COPPER_ALPHA_PER_K,
                magnet_alpha_per_k: NDFEB_MAGNET_ALPHA_PER_K,
                t_ref_k: KELVIN_AT_20C,
                r_th_k_per_w: 2.8,
                c_th_j_per_k: 72.0,
                t_amb_k: KELVIN_AT_25C,
                t_derate_start_k: 373.15,
                t_shutdown_k: 413.15,
                gear_heat_fraction: 0.40,
            },
            friction: MotorFrictionParams {
                coulomb_nm: 0.012,
                static_nm: 0.018,
                stribeck_vel_rad_s: 5.0,
                viscous_nms_rad: 4.0e-5,
                grease_temp_beta_per_k: 0.014,
                t_ref_k: KELVIN_AT_25C,
            },
            transmission: TransmissionKind::RollerOrBallScrew {
                lead_m_per_rev: 0.0015,
                pitch_diameter_m: 0.008,
                thread_friction_mu: 0.010,
                preload_force_n: 55.0,
                axial_stiffness_n_per_m: 9.5e6,
                axial_damping_ns_per_m: 1_200.0,
                axial_backlash_half_m: 0.0,
                linkage: LinkageKinematics::TriangleCrank {
                    pivot_to_base_m: 0.21,
                    pivot_to_clevis_m: 0.036,
                    neutral_angle_rad: 1.45,
                    sign: 1.0,
                },
                peak_force_n: Some(2_200.0),
            },
            holding_brake_torque_nm: 0.35,
            motor_encoder_bits: 0,
            output_encoder_bits: 0,
            max_substeps: DEFAULT_MAX_DRIVETRAIN_SUBSTEPS,
        }
    }

    /// Representative KUKA LBR iiwa 14 R820 / DLR torque-controlled Axis-1 strain-wave
    /// harmonic drive actuator (`N = 160`, 3-stage flexspline + integrated torque-sensor
    /// compliance `13,000 / 17,500 / 22,000 N·m/rad`, 2x/4x KTE ripple, Dahl structural
    /// hysteresis, `176 N·m` ratcheting rating, `1.2 N·m` power-off holding brake, and
    /// 19-bit BiSS-C dual encoders tailored for [`DrivetrainCommand::TorqueFeedbackPd`]).
    #[must_use]
    pub fn kuka_iiwa_harmonic_j1_class() -> Self {
        Self {
            motor: PmsmMotorParams {
                rotor_inertia_kg_m2: 5.5e-5,
                torque_constant_nm_per_a: 0.125,
                back_emf_v_s_per_rad: 0.125,
                phase_resistance_ohm: 0.32,
                q_inductance_h: 3.4e-4,
                d_inductance_h: 0.0,
                pole_pairs: 10.0,
                bus_voltage_v: 48.0,
                peak_current_a: 15.0,
                continuous_current_a: 6.5,
                magnetic_saturation_current_a: 28.0,
                current_loop_bandwidth_hz: 1_500.0,
                max_field_weakening_current_a: 0.0,
                iron_loss_nm: 0.009,
                eddy_loss_nms_rad: 1.8e-5,
                cogging: [
                    CoggingHarmonic {
                        order: 20.0,
                        amplitude_nm: 0.007,
                        phase_rad: 0.0,
                    },
                    CoggingHarmonic::default(),
                ],
                cogging_count: 1,
                copper_alpha_per_k: COPPER_ALPHA_PER_K,
                magnet_alpha_per_k: NDFEB_MAGNET_ALPHA_PER_K,
                t_ref_k: KELVIN_AT_20C,
                r_th_k_per_w: 1.9,
                c_th_j_per_k: 145.0,
                t_amb_k: KELVIN_AT_25C,
                t_derate_start_k: 373.15,
                t_shutdown_k: 408.15,
                gear_heat_fraction: 0.35,
            },
            friction: MotorFrictionParams {
                coulomb_nm: 0.042,
                static_nm: 0.065,
                stribeck_vel_rad_s: 3.5,
                viscous_nms_rad: 1.8e-4,
                grease_temp_beta_per_k: 0.022,
                t_ref_k: KELVIN_AT_25C,
            },
            transmission: TransmissionKind::HarmonicDrive {
                ratio: 160.0,
                compliance: ComplianceLaw::PiecewiseThreeStage {
                    k1: 13_000.0,
                    k2: 17_500.0,
                    k3: 22_000.0,
                    theta1: 5.0e-4,
                    theta2: 1.8e-3,
                },
                structural_damping: 12.0,
                hysteresis_stiffness: 1_500.0,
                hysteresis_torque: 1.4,
                kte: [
                    KteHarmonic {
                        order: 2.0,
                        amplitude: 2.2e-4,
                        phase_rad: 0.0,
                    },
                    KteHarmonic {
                        order: 4.0,
                        amplitude: 4.8e-5,
                        phase_rad: 0.35,
                    },
                    KteHarmonic::default(),
                    KteHarmonic::default(),
                ],
                kte_count: 2,
                efficiency_fwd: 0.80,
                efficiency_back: 0.64,
                ratcheting_torque_nm: Some(176.0),
            },
            holding_brake_torque_nm: 1.20,
            motor_encoder_bits: 19,
            output_encoder_bits: 19,
            max_substeps: DEFAULT_MAX_DRIVETRAIN_SUBSTEPS,
        }
    }

    /// Canonical name of every preset [`Self::from_preset_name`] builds.
    pub const PRESET_NAMES: [&'static str; 15] = [
        "harmonic_csf_20_100",
        "kuka_iiwa_harmonic_j1",
        "optimus_rotary_shoulder",
        "optimus_linear_knee",
        "optimus_linear_ankle",
        "unitree_g1_7520_22",
        "unitree_g1_7520_14",
        "unitree_g1_5020",
        "unitree_g1_4010",
        "unitree_g1_qdd_knee",
        "unitree_go2_qdd_hip",
        "unitree_h1_m107_ipm_knee",
        "cycloidal_hip",
        "optimus_hand_tendon_flexor",
        "optimus_hand_tendon_extensor",
    ];

    /// Construct a representative real-world robotics actuator preset by canonical name.
    ///
    /// Supported names:
    /// - `"harmonic_csf_20_100"` / `"csf_20_100"`
    /// - `"kuka_iiwa_harmonic_j1"` / `"iiwa_j1"`
    /// - `"optimus_rotary_shoulder"`
    /// - `"optimus_linear_knee"`
    /// - `"optimus_linear_ankle"` / `"optimus_linear_forearm"`
    /// - `"unitree_g1_7520_22"` (knee, hip roll) / `"unitree_g1_7520_14"` (hip pitch/yaw, waist yaw)
    /// - `"unitree_g1_5020"` (shoulders, elbows, wrist roll, waist roll/pitch, ankles) / `"unitree_g1_4010"` (wrist pitch/yaw)
    /// - `"unitree_g1_qdd_knee"` (generic 120 N·m class, not a G1 joint)
    /// - `"unitree_go2_qdd_hip"`
    /// - `"unitree_h1_m107_ipm_knee"` / `"unitree_h1_knee"` / `"m107_knee"`
    /// - `"cycloidal_hip"`
    /// - `"optimus_hand_tendon"` / `"optimus_hand_tendon_flexor"`
    /// - `"optimus_hand_tendon_extensor"`
    #[must_use]
    pub fn from_preset_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "harmonic_csf_20_100" | "csf_20_100" => Some(Self::harmonic_drive_csf_20_100()),
            "kuka_iiwa_harmonic_j1" | "iiwa_j1" => Some(Self::kuka_iiwa_harmonic_j1_class()),
            "optimus_rotary_shoulder" => Some(Self::optimus_rotary_shoulder_class()),
            "optimus_linear_knee" => Some(Self::optimus_linear_knee_roller_screw_class()),
            "optimus_linear_ankle" | "optimus_linear_forearm" => {
                Some(Self::optimus_linear_ankle_roller_screw_class())
            }
            "unitree_g1_7520_22" => Some(Self::unitree_g1_7520_22_class()),
            "unitree_g1_7520_14" => Some(Self::unitree_g1_7520_14_class()),
            "unitree_g1_5020" => Some(Self::unitree_g1_5020_class()),
            "unitree_g1_4010" => Some(Self::unitree_g1_4010_class()),
            "unitree_g1_qdd_knee" => Some(Self::unitree_g1_qdd_knee_class()),
            "unitree_go2_qdd_hip" => Some(Self::unitree_go2_qdd_hip_class()),
            "unitree_h1_m107_ipm_knee" | "unitree_h1_knee" | "m107_knee" => {
                Some(Self::unitree_h1_m107_ipm_knee_class())
            }
            "cycloidal_hip" => Some(Self::cycloidal_hip_class()),
            "optimus_hand_tendon" | "optimus_hand_tendon_flexor" => {
                Some(Self::optimus_hand_tendon_class())
            }
            "optimus_hand_tendon_extensor" => Some(Self::optimus_hand_tendon_extensor_class()),
            _ => None,
        }
    }

    /// Return a validated copy with motor Coulomb/static/viscous/iron/eddy friction,
    /// harmonic-drive Dahl hysteresis torque, and roller/ball-screw preload force scaled
    /// uniformly by `scale >= 0` (for sim-to-real domain randomization and system identification).
    pub fn with_scaled_friction(&self, scale: f64) -> Result<Self, ControlError> {
        if !(scale.is_finite() && scale >= 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "drivetrain friction scale must be finite and >= 0",
            });
        }
        let mut out = *self;
        out.friction.coulomb_nm *= scale;
        out.friction.static_nm *= scale;
        out.friction.viscous_nms_rad *= scale;
        out.motor.iron_loss_nm *= scale;
        out.motor.eddy_loss_nms_rad *= scale;
        match &mut out.transmission {
            TransmissionKind::HarmonicDrive {
                hysteresis_torque,
                hysteresis_stiffness,
                ..
            } => {
                if scale == 0.0 {
                    *hysteresis_stiffness = 0.0;
                    *hysteresis_torque = 0.0;
                } else {
                    *hysteresis_torque *= scale;
                }
            }
            TransmissionKind::RollerOrBallScrew {
                preload_force_n, ..
            } => {
                *preload_force_n *= scale;
            }
            TransmissionKind::PlanetaryQdd { .. }
            | TransmissionKind::CycloidalDrive { .. }
            | TransmissionKind::SeriesElasticTendon { .. } => {}
        }
        out.validate()?;
        Ok(out)
    }

    /// Return a validated copy with all transmission compliance stiffnesses (cubic/3-stage
    /// flexspline/tooth stiffness, Dahl hysteresis stiffness, screw axial stiffness, or
    /// tendon spring stiffness) scaled uniformly by `scale > 0`.
    pub fn with_scaled_stiffness(&self, scale: f64) -> Result<Self, ControlError> {
        if !(scale.is_finite() && scale > 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "drivetrain stiffness scale must be finite and > 0",
            });
        }
        let mut out = *self;
        let scale_law = |law: &mut ComplianceLaw| match law {
            ComplianceLaw::Cubic { k1, k3 } => {
                *k1 *= scale;
                *k3 *= scale;
            }
            ComplianceLaw::PiecewiseThreeStage { k1, k2, k3, .. } => {
                *k1 *= scale;
                *k2 *= scale;
                *k3 *= scale;
            }
        };
        match &mut out.transmission {
            TransmissionKind::HarmonicDrive {
                compliance,
                hysteresis_stiffness,
                ..
            } => {
                scale_law(compliance);
                *hysteresis_stiffness *= scale;
            }
            TransmissionKind::PlanetaryQdd { compliance, .. }
            | TransmissionKind::CycloidalDrive { compliance, .. } => {
                scale_law(compliance);
            }
            TransmissionKind::RollerOrBallScrew {
                axial_stiffness_n_per_m,
                ..
            } => {
                *axial_stiffness_n_per_m *= scale;
            }
            TransmissionKind::SeriesElasticTendon {
                spring_stiffness, ..
            } => {
                *spring_stiffness *= scale;
            }
        }
        out.validate()?;
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Shared DC Battery Pack / Regenerative Power Bus (Thevenin + Brake Chopper)
// ---------------------------------------------------------------------------

/// Specification of a shared humanoid/robot DC battery pack and regenerative power bus
/// supplying multiple electromechanical drivetrains simultaneously.
///
/// Models open-circuit voltage `V_oc(SoC)` across `[v_empty_v, v_full_v]`, exact Thevenin
/// pack internal resistance sag `V_bus = V_oc - R_pack * I_pack`, BMS discharge/charge
/// current ceilings, regenerative bus overvoltage clamping via an onboard braking chopper
/// resistor (`v_regen_clamp_v`), and exact first-law pack energy accounting (`Estimate`
/// authority, `#![forbid(unsafe_code)]`, zero-FMA, zero-allocation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SharedDcBusSpec {
    /// Open-circuit pack voltage at `SoC = 0.0` `[V]` (`> 0`).
    pub v_empty_v: f64,
    /// Open-circuit pack voltage at `SoC = 1.0` `[V]` (`>= v_empty_v`).
    pub v_full_v: f64,
    /// Equivalent pack + cabling internal series resistance `R_pack` `[Ohm]` (`> 0`).
    pub internal_resistance_ohm: f64,
    /// Usable electrochemical energy capacity `[Wh]` (`> 0`).
    pub capacity_wh: f64,
    /// Undervoltage brownout floor `[V]` (`> 0`, `<= v_empty_v`).
    pub v_min_cutoff_v: f64,
    /// Overvoltage brake-chopper clamp `[V]` (`>= v_full_v`).
    pub v_regen_clamp_v: f64,
    /// Maximum BMS discharge current `[A]` (`> 0`).
    pub max_discharge_current_a: f64,
    /// Maximum BMS regenerative charge current `[A]` (`>= 0`; excess dumps into brake chopper).
    pub max_charge_current_a: f64,
}

/// Fixed-size, `Copy`, zero-allocation live state of a [`SharedDcBusSpec`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SharedDcBusState {
    /// Remaining state of charge in `[0.0, 1.0]`.
    pub soc_fraction: f64,
    /// Live DC bus voltage `[V]` seen by all attached motor inverters.
    pub bus_voltage_v: f64,
}

/// Per-step electrical telemetry & first-law energy ledger for [`SharedDcBusSpec::step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SharedDcBusReceipt {
    /// Open-circuit voltage `V_oc(SoC)` at start of step `[V]`.
    pub open_circuit_voltage_v: f64,
    /// Realized loaded DC bus voltage `[V]` after Thevenin sag / regen clamp.
    pub bus_voltage_v: f64,
    /// Net pack current `[A]` (`> 0` discharging, `< 0` charging).
    pub pack_current_a: f64,
    /// Net electrical energy delivered by the bus to all attached drivetrains `[J]`
    /// (`> 0` motoring draw, `< 0` net regeneration; capped to deliverable pack energy under brownout).
    pub load_energy_j: f64,
    /// Internal pack Joule heat `I_pack² * R_pack * dt` `[J]` (`>= 0`).
    pub pack_joule_loss_j: f64,
    /// Excess regenerative braking energy dissipated in onboard brake chopper `[J]` (`>= 0`).
    pub brake_chopper_dissipated_j: f64,
    /// Net electrochemical energy change `E_chem_end - E_chem_start` `[J]` (`<= 0` discharging).
    pub pack_chemical_delta_j: f64,
    /// `true` if aggregate power draw hit Thevenin collapse, BMS current limit, or `v_min_cutoff_v`.
    pub brownout_limited: bool,
    /// `true` if regenerative braking engaged the brake-chopper clamp / charge ceiling.
    pub regen_clamped: bool,
}

impl SharedDcBusReceipt {
    /// First-law pack energy closure residual `[J]`:
    /// `pack_chemical_delta_j + load_energy_j + pack_joule_loss_j + brake_chopper_dissipated_j`.
    /// Must equal `0.0` up to floating-point rounding in both motoring and regenerative regimes.
    #[must_use]
    pub fn energy_balance_residual_j(&self) -> f64 {
        self.pack_chemical_delta_j
            + self.load_energy_j
            + self.pack_joule_loss_j
            + self.brake_chopper_dissipated_j
    }
}

impl SharedDcBusSpec {
    /// Validate all pack voltages, internal resistance, capacity, and BMS limits.
    pub fn validate(&self) -> Result<(), ControlError> {
        if !(self.v_empty_v.is_finite()
            && self.v_empty_v > 0.0
            && self.v_full_v.is_finite()
            && self.v_full_v >= self.v_empty_v)
        {
            return Err(ControlError::InvalidParameter {
                what: "SharedDcBusSpec requires 0 < v_empty_v <= v_full_v",
            });
        }
        if !(self.internal_resistance_ohm.is_finite() && self.internal_resistance_ohm > 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "SharedDcBusSpec internal_resistance_ohm must be finite and > 0",
            });
        }
        if !(self.capacity_wh.is_finite() && self.capacity_wh > 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "SharedDcBusSpec capacity_wh must be finite and > 0",
            });
        }
        if !(self.v_min_cutoff_v.is_finite()
            && self.v_min_cutoff_v > 0.0
            && self.v_min_cutoff_v <= self.v_empty_v)
        {
            return Err(ControlError::InvalidParameter {
                what: "SharedDcBusSpec requires 0 < v_min_cutoff_v <= v_empty_v",
            });
        }
        if !(self.v_regen_clamp_v.is_finite() && self.v_regen_clamp_v >= self.v_full_v) {
            return Err(ControlError::InvalidParameter {
                what: "SharedDcBusSpec requires v_regen_clamp_v >= v_full_v",
            });
        }
        if !(self.max_discharge_current_a.is_finite()
            && self.max_discharge_current_a > 0.0
            && self.max_charge_current_a.is_finite()
            && self.max_charge_current_a >= 0.0)
        {
            return Err(ControlError::InvalidParameter {
                what: "SharedDcBusSpec requires max_discharge_current_a > 0 and max_charge_current_a >= 0",
            });
        }
        Ok(())
    }

    /// Open-circuit pack voltage `V_oc(SoC)` `[V]` for `soc_fraction` in `[0, 1]`.
    #[must_use]
    pub fn open_circuit_voltage_v(&self, soc_fraction: f64) -> f64 {
        let s = soc_fraction.clamp(0.0, 1.0);
        self.v_empty_v + (self.v_full_v - self.v_empty_v) * s
    }

    /// Maximum electrical power `[W]` the pack can physically deliver at `soc_fraction`
    /// over `dt_s > 0` respecting Thevenin peak transfer, `v_min_cutoff_v`, BMS
    /// `max_discharge_current_a`, and remaining chemical SoC.
    #[must_use]
    pub fn max_deliverable_power_w(&self, soc_fraction: f64, dt_s: f64) -> f64 {
        let s = soc_fraction.clamp(0.0, 1.0);
        if s <= 0.0 || !(dt_s.is_finite() && dt_s > 0.0) {
            return 0.0;
        }
        let v_oc = self.open_circuit_voltage_v(s);
        let r_p = self.internal_resistance_ohm;
        let cap_j = self.capacity_wh * 3600.0;
        let i_thev = 0.5 * v_oc / r_p;
        let i_v = ((v_oc - self.v_min_cutoff_v) / r_p).max(0.0);
        let i_soc = (s * cap_j) / (v_oc * dt_s);
        let i_cap = self
            .max_discharge_current_a
            .min(i_thev)
            .min(i_v)
            .min(i_soc)
            .max(0.0);
        let v_bus = (v_oc - r_p * i_cap).max(self.v_min_cutoff_v);
        v_bus * i_cap
    }

    /// Construct a valid initial [`SharedDcBusState`] at `soc_fraction` in `[0, 1]`.
    pub fn initial_state(&self, soc_fraction: f64) -> Result<SharedDcBusState, ControlError> {
        self.validate()?;
        if !(soc_fraction.is_finite() && (0.0..=1.0).contains(&soc_fraction)) {
            return Err(ControlError::InvalidSample {
                what: "SharedDcBusState soc_fraction must lie in [0, 1]",
            });
        }
        Ok(SharedDcBusState {
            soc_fraction,
            bus_voltage_v: self.open_circuit_voltage_v(soc_fraction),
        })
    }

    /// Validate a caller-supplied [`SharedDcBusState`].
    pub fn validate_state(&self, state: &SharedDcBusState) -> Result<(), ControlError> {
        if !(state.soc_fraction.is_finite()
            && (0.0..=1.0).contains(&state.soc_fraction)
            && state.bus_voltage_v.is_finite()
            && state.bus_voltage_v > 0.0)
        {
            return Err(ControlError::InvalidSample {
                what: "SharedDcBusState requires soc_fraction in [0, 1] and bus_voltage_v > 0",
            });
        }
        Ok(())
    }

    /// Solve exact Thevenin bus voltage sag, regenerative braking charge/chopper split,
    /// pack Joule heating, and SoC depletion over `dt_s > 0` for total drivetrain electrical
    /// energy `total_load_energy_j` (`> 0` discharging, `< 0` regenerating).
    pub fn step(
        &self,
        state: &SharedDcBusState,
        total_load_energy_j: f64,
        dt_s: f64,
    ) -> Result<(SharedDcBusState, SharedDcBusReceipt), ControlError> {
        self.validate()?;
        self.validate_state(state)?;
        if !total_load_energy_j.is_finite() {
            return Err(ControlError::InvalidSample {
                what: "total_load_energy_j must be finite",
            });
        }
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(ControlError::InvalidSample {
                what: "dt_s must be finite and > 0",
            });
        }
        let v_oc = self.open_circuit_voltage_v(state.soc_fraction);
        let r_p = self.internal_resistance_ohm;
        let cap_j = self.capacity_wh * 3600.0;
        let e_rem_0 = state.soc_fraction * cap_j;
        let p_load = total_load_energy_j / dt_s;

        if p_load >= 0.0 {
            // Discharging: V_bus^2 - V_oc * V_bus + R_p * P_load = 0.
            // Use the Citardauq form `I = P_load / V_raw` to avoid catastrophic cancellation at small loads.
            let disc = v_oc * v_oc - 4.0 * r_p * p_load;
            let (i_raw, mut brownout) = if disc >= 0.0 {
                let v_raw = 0.5 * (v_oc + det::sqrt(disc));
                (p_load / v_raw, false)
            } else {
                (0.5 * v_oc / r_p, true)
            };
            let i_max_v = ((v_oc - self.v_min_cutoff_v) / r_p).max(0.0);
            let i_max_soc = e_rem_0 / (v_oc * dt_s);
            let i_cap = self.max_discharge_current_a.min(i_max_v).min(i_max_soc);
            let i_pack = i_raw.min(i_cap).max(0.0);
            if i_raw > i_cap + 1.0e-9 * (1.0 + i_cap) {
                brownout = true;
            }
            let v_bus = (v_oc - r_p * i_pack).max(self.v_min_cutoff_v);
            let e_chem_drawn = v_oc * i_pack * dt_s;
            let e_rem_1 = (e_rem_0 - e_chem_drawn).max(0.0);
            let soc_1 = (e_rem_1 / cap_j).clamp(0.0, 1.0);
            let pack_joule_loss_j = i_pack * i_pack * r_p * dt_s;
            let delivered_j = v_bus * i_pack * dt_s;
            let next = SharedDcBusState {
                soc_fraction: soc_1,
                bus_voltage_v: v_bus,
            };
            let rec = SharedDcBusReceipt {
                open_circuit_voltage_v: v_oc,
                bus_voltage_v: v_bus,
                pack_current_a: i_pack,
                load_energy_j: delivered_j,
                pack_joule_loss_j,
                brake_chopper_dissipated_j: 0.0,
                pack_chemical_delta_j: -e_chem_drawn,
                brownout_limited: brownout,
                regen_clamped: false,
            };
            Ok((next, rec))
        } else {
            // Regenerating (`p_regen = -p_load > 0`): V_bus^2 - V_oc * V_bus - R_p * P_regen = 0.
            // Use the Citardauq form `I_chg = P_regen / V_raw` to avoid catastrophic cancellation.
            let p_regen = -p_load;
            let disc = v_oc * v_oc + 4.0 * r_p * p_regen;
            let v_raw = 0.5 * (v_oc + det::sqrt(disc));
            let i_chg_raw = (p_regen / v_raw).max(0.0);
            let i_max_v = ((self.v_regen_clamp_v - v_oc) / r_p).max(0.0);
            let i_max_soc = (cap_j - e_rem_0).max(0.0) / (v_oc * dt_s);
            let i_cap = self.max_charge_current_a.min(i_max_v).min(i_max_soc);
            let i_chg = i_chg_raw.min(i_cap).max(0.0);
            let regen_clamped = i_chg_raw > i_cap + 1.0e-9 * (1.0 + i_cap);
            let v_bus_pack = v_oc + r_p * i_chg;
            let v_bus = if regen_clamped {
                self.v_regen_clamp_v.max(v_bus_pack)
            } else {
                v_bus_pack
            };
            let p_pack_accept = v_bus_pack * i_chg;
            let brake_chopper_dissipated_j = ((p_regen - p_pack_accept).max(0.0)) * dt_s;
            let pack_joule_loss_j = i_chg * i_chg * r_p * dt_s;
            let e_chem_stored = v_oc * i_chg * dt_s;
            let e_rem_1 = (e_rem_0 + e_chem_stored).min(cap_j);
            let soc_1 = (e_rem_1 / cap_j).clamp(0.0, 1.0);
            let next = SharedDcBusState {
                soc_fraction: soc_1,
                bus_voltage_v: v_bus,
            };
            let rec = SharedDcBusReceipt {
                open_circuit_voltage_v: v_oc,
                bus_voltage_v: v_bus,
                pack_current_a: -i_chg,
                load_energy_j: total_load_energy_j,
                pack_joule_loss_j,
                brake_chopper_dissipated_j,
                pack_chemical_delta_j: e_chem_stored,
                brownout_limited: false,
                regen_clamped,
            };
            Ok((next, rec))
        }
    }

    /// Representative Tesla Optimus–class 52 V nominal (14S Li-ion, 2.3 kWh) torso battery pack.
    #[must_use]
    pub const fn optimus_52v_pack() -> Self {
        Self {
            v_empty_v: 44.0,
            v_full_v: 58.8,
            internal_resistance_ohm: 0.045,
            capacity_wh: 2_300.0,
            v_min_cutoff_v: 40.0,
            v_regen_clamp_v: 60.0,
            max_discharge_current_a: 150.0,
            max_charge_current_a: 50.0,
        }
    }

    /// Representative Unitree G1–class 48 V nominal (13S Li-ion, 9 Ah / 432 Wh) torso battery pack.
    #[must_use]
    pub const fn unitree_g1_48v_pack() -> Self {
        Self {
            v_empty_v: 41.0,
            v_full_v: 54.6,
            internal_resistance_ohm: 0.055,
            capacity_wh: 432.0,
            v_min_cutoff_v: 38.0,
            v_regen_clamp_v: 56.0,
            max_discharge_current_a: 90.0,
            max_charge_current_a: 30.0,
        }
    }

    /// Construct a representative humanoid battery pack preset by name
    /// (`"optimus_52v_pack"`, `"unitree_g1_48v_pack"`).
    #[must_use]
    pub fn from_preset_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "optimus_52v_pack" | "optimus_52v" => Some(Self::optimus_52v_pack()),
            "unitree_g1_48v_pack" | "unitree_g1_48v" | "g1_48v" => {
                Some(Self::unitree_g1_48v_pack())
            }
            _ => None,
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
        DrivetrainCommand::TorqueFeedbackPd {
            target_q,
            target_qd,
            kp,
            kd,
            ff_torque,
            torque_fb_gain,
            torque_damp_s,
        } => {
            if !(target_q.is_finite()
                && target_qd.is_finite()
                && kp.is_finite()
                && kp >= 0.0
                && kd.is_finite()
                && kd >= 0.0
                && ff_torque.is_finite()
                && torque_fb_gain.is_finite()
                && torque_fb_gain >= 0.0
                && torque_damp_s.is_finite()
                && torque_damp_s >= 0.0)
            {
                return Err(ControlError::InvalidSample {
                    what: "TorqueFeedbackPd requires finite targets/ff and nonnegative kp, kd, torque_fb_gain, torque_damp_s",
                });
            }
            Ok(())
        }
        DrivetrainCommand::BrakeHold => Ok(()),
    }
}

#[allow(clippy::too_many_arguments)]
fn requested_motor_current(
    command: DrivetrainCommand,
    motor: &PmsmMotorParams,
    transmission: &TransmissionKind,
    ratio: f64,
    moment_arm: f64,
    q_out: f64,
    qd_out: f64,
    theta_meas: f64,
    omega_m: f64,
    x_enc: f64,
    xd_enc: f64,
    temp_k: f64,
    max_fw_a: f64,
) -> Result<(f64, bool), ControlError> {
    let eff_ratio_opt = if moment_arm.abs() > 1.0e-9 {
        Some(ratio * moment_arm)
    } else {
        None
    };
    let tau_req_opt = match command {
        DrivetrainCommand::BrakeHold => return Ok((0.0, false)),
        DrivetrainCommand::MotorCurrentA(i_a) => return Ok((i_a, false)),
        DrivetrainCommand::MotorTorqueNm(tau_m) => Some(tau_m),
        DrivetrainCommand::JointTorque(tau_j) => eff_ratio_opt.map(|er| tau_j / er),
        DrivetrainCommand::JointPd {
            target_q,
            target_qd,
            kp,
            kd,
            ff_torque,
        } => {
            let tau_j = kp * (target_q - q_out) + kd * (target_qd - qd_out) + ff_torque;
            eff_ratio_opt.map(|er| tau_j / er)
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
            eff_ratio_opt.map(|er| {
                let inv_r = 1.0 / moment_arm;
                let q_err = (x_target - x_enc) * inv_r;
                let qd_err = (xd_target - xd_enc) * inv_r;
                let tau_j = kp_joint * q_err + kd_joint * qd_err + ff_torque;
                tau_j / er
            })
        }
        DrivetrainCommand::TorqueFeedbackPd {
            target_q,
            target_qd,
            kp,
            kd,
            ff_torque,
            torque_fb_gain,
            torque_damp_s,
        } => {
            let tau_des = kp * (target_q - q_out) + kd * (target_qd - qd_out) + ff_torque;
            let tau_cmd = if torque_fb_gain > 0.0 || torque_damp_s > 0.0 {
                let (tau_meas, tau_dot) = dual_encoder_measured_torque_and_rate(
                    transmission,
                    theta_meas,
                    omega_m,
                    q_out,
                    qd_out,
                )?;
                tau_des + torque_fb_gain * (tau_des - tau_meas) - torque_damp_s * tau_dot
            } else {
                tau_des
            };
            eff_ratio_opt.map(|er| tau_cmd / er)
        }
    };
    let Some(tau_req) = tau_req_opt else {
        // Kinematic dead-center (`moment_arm == 0`): zero torque transfer capability.
        return Ok((0.0, false));
    };
    let i_req = motor.current_from_em_torque_mtpa(tau_req, temp_k, max_fw_a);
    let i_d_mtpa = motor.mtpa_d_current_with_cap(i_req, temp_k, max_fw_a);
    let achieved_tau = motor.em_torque_from_dq_at(i_d_mtpa, i_req, temp_k);
    let clipped_mag = (achieved_tau - tau_req).abs() > 1.0e-11 * (1.0 + tau_req.abs());
    Ok((i_req, clipped_mag))
}

// ---------------------------------------------------------------------------
// Frozen Component v1 bond-graph adapter (`#[cfg(feature = "component")]`)
// ---------------------------------------------------------------------------

/// Scalar command interpretation for [`DrivetrainComponent`]'s `command` signal port.
#[cfg(feature = "component")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrivetrainComponentMode {
    /// `command` signal is desired output joint torque `[N·m]` (or linear force `[N]`).
    JointTorque,
    /// `command` signal is direct motor-shaft electromagnetic torque `[N·m]`.
    MotorTorqueNm,
    /// `command` signal is direct motor q-axis current `[A]`.
    MotorCurrentA,
}

#[cfg(feature = "component")]
impl DrivetrainComponentMode {
    #[inline]
    const fn code(self) -> u64 {
        match self {
            Self::JointTorque => 0,
            Self::MotorTorqueNm => 1,
            Self::MotorCurrentA => 2,
        }
    }
}

/// Complete retry-pure state of a [`DrivetrainComponent`] on the `fs-system` composition kernel,
/// pairing [`DrivetrainState`] with the integrated output joint coordinate `output_pos`
/// so [`Component::stored_energy_j`] evaluates exact elastic + kinetic + magnetic + thermal energy.
#[cfg(feature = "component")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrivetrainComponentState {
    /// Internal rotor, current, Dahl hysteresis, and winding thermal state.
    pub drivetrain: DrivetrainState,
    /// Output joint coordinate `q_out` (`[rad]` or `[m]`).
    pub output_pos: f64,
}

/// Frozen `Component` v1 bond-graph adapter wrapping any [`DrivetrainSpec`] (harmonic drive,
/// QDD planetary gearbox, planetary roller/ball screw, cycloidal drive, or Capstan tendon).
///
/// Exposes four ports in strict power-inward `fs-system` junction convention:
/// - `electrical` (`EffortIn`, `ElectricalVoltageCurrent`): input `V_bus > 0` [V], output `i_bus` [A]
/// - `shaft` (`FlowIn`, `RotationalTorqueAngularVelocity` for rotary/linkage actuators or
///   `MechanicalForceVelocity` for direct linear roller/ball screws): input `f_in = -omega_out`
///   (matching `SystemBuilder::common_flow`), output `+tau_out` (`P_in = (-omega_out) * tau_out`)
/// - `heat` (`EffortIn`, `Heat`): input `T_sink > 0` [K], output `Q_in` [W] (`<= 0` rejects heat)
/// - `command` (`SignalIn`, width 1): scalar torque/current command per [`DrivetrainComponentMode`]
#[cfg(feature = "component")]
#[derive(Clone, Debug)]
pub struct DrivetrainComponent {
    spec: DrivetrainSpec,
    mode: DrivetrainComponentMode,
    ports: Vec<PortSpec>,
}

#[cfg(feature = "component")]
impl DrivetrainComponent {
    /// Admit a validated [`DrivetrainSpec`] onto the `fs-ports` Component v1 contract.
    ///
    /// # Errors
    /// Propagates [`DrivetrainSpec::validate`] errors.
    pub fn new(spec: DrivetrainSpec, mode: DrivetrainComponentMode) -> Result<Self, ControlError> {
        spec.validate()?;
        let shaft_kind = if spec.is_linear_output() {
            PortKind::MechanicalForceVelocity
        } else {
            PortKind::RotationalTorqueAngularVelocity
        };
        let ports = vec![
            PortSpec::power(
                StableId::new("electrical").expect("static port id"),
                PortKind::ElectricalVoltageCurrent,
                PortRole::EffortIn,
                NonZeroUsize::MIN,
            )
            .expect("valid power port"),
            PortSpec::power(
                StableId::new("shaft").expect("static port id"),
                shaft_kind,
                PortRole::FlowIn,
                NonZeroUsize::MIN,
            )
            .expect("valid power port"),
            PortSpec::heat(
                StableId::new("heat").expect("static port id"),
                PortRole::EffortIn,
            )
            .expect("valid heat port"),
            PortSpec::signal_in(
                StableId::new("command").expect("static port id"),
                NonZeroUsize::MIN,
            ),
        ];
        Ok(Self { spec, mode, ports })
    }

    /// Borrow the underlying [`DrivetrainSpec`].
    #[must_use]
    pub const fn spec(&self) -> &DrivetrainSpec {
        &self.spec
    }

    /// Configured command signal interpretation.
    #[must_use]
    pub const fn mode(&self) -> DrivetrainComponentMode {
        self.mode
    }

    /// Construct a matched zero-deflection [`DrivetrainComponentState`] at `(q_out, qd_out)`.
    pub fn initial_state(
        &self,
        q_out: f64,
        qd_out: f64,
    ) -> Result<DrivetrainComponentState, ControlError> {
        Ok(DrivetrainComponentState {
            drivetrain: self.spec.initial_state(q_out, qd_out)?,
            output_pos: q_out,
        })
    }

    fn eval_outputs(
        &self,
        old: &DrivetrainComponentState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<(f64, f64, f64, DrivetrainComponentState, DrivetrainStepReceipt, f64), ControlError>
    {
        if inputs.len() != 4 || inputs.iter().any(|x| !x.is_finite()) {
            return Err(ControlError::InvalidSample {
                what: "DrivetrainComponent expects 4 finite inputs [V_bus, omega_out, T_sink, cmd]",
            });
        }
        let v_bus = inputs[0];
        // `common_flow` passes `-omega_setter` into `FlowIn` members and routes member effort
        // directly to the setter, so `omega_out = -inputs[1]` and `shaft_out = +output_torque_nm`
        // satisfies both physical sign orientation and power-inward `f_in * e_out = -tau_out * omega_out`.
        let omega_out = -inputs[1];
        let t_sink = inputs[2];
        let cmd_val = inputs[3];
        if v_bus <= 0.0 || t_sink <= 0.0 {
            return Err(ControlError::InvalidSample {
                what: "DrivetrainComponent requires V_bus > 0 and T_sink > 0",
            });
        }
        let cmd = match self.mode {
            DrivetrainComponentMode::JointTorque => DrivetrainCommand::JointTorque(cmd_val),
            DrivetrainComponentMode::MotorTorqueNm => DrivetrainCommand::MotorTorqueNm(cmd_val),
            DrivetrainComponentMode::MotorCurrentA => DrivetrainCommand::MotorCurrentA(cmd_val),
        };
        let (next_dt, rec) = self.spec.step_with_bus_and_sink(
            &old.drivetrain,
            cmd,
            old.output_pos,
            omega_out,
            dt_s,
            Some(v_bus),
            Some(t_sink),
        )?;
        let next_state = DrivetrainComponentState {
            drivetrain: next_dt,
            output_pos: old.output_pos + dt_s * omega_out,
        };
        let i_bus = rec.electrical_input_j / (dt_s * v_bus);
        let shaft_out = rec.output_torque_nm;
        let dissipated_j = rec.total_dissipated_j().max(0.0);
        let du_th = if self.spec.motor.r_th_k_per_w > 0.0 {
            self.spec.motor.c_th_j_per_k * rec.delta_temp_k
        } else {
            0.0
        };
        let q_in_w = (du_th - dissipated_j) / dt_s;
        Ok((i_bus, shaft_out, q_in_w, next_state, rec, dissipated_j))
    }

    fn port_jacobian(
        &self,
        old: &DrivetrainComponentState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<[[f64; 4]; 3], ControlError> {
        let (b0, b1, b2, _, _, _) = self.eval_outputs(old, dt_s, inputs)?;
        let mut jac = [[0.0_f64; 4]; 3];
        let mut plus = [inputs[0], inputs[1], inputs[2], inputs[3]];
        let mut minus = plus;
        for col in 0..4 {
            let base = inputs[col];
            let mut eps = 1.0e-7 * (1.0 + base.abs());
            if (col == 0 || col == 2) && eps >= 0.5 * base {
                eps = 0.25 * base;
            }
            plus[col] = base + eps;
            minus[col] = base - eps;
            let (d0, d1, d2) = match (
                self.eval_outputs(old, dt_s, &plus),
                self.eval_outputs(old, dt_s, &minus),
            ) {
                (Ok((p0, p1, p2, _, _, _)), Ok((m0, m1, m2, _, _, _))) => {
                    let inv = 0.5 / eps;
                    ((p0 - m0) * inv, (p1 - m1) * inv, (p2 - m2) * inv)
                }
                (Ok((p0, p1, p2, _, _, _)), Err(_)) => {
                    let inv = 1.0 / eps;
                    ((p0 - b0) * inv, (p1 - b1) * inv, (p2 - b2) * inv)
                }
                (Err(_), Ok((m0, m1, m2, _, _, _))) => {
                    let inv = 1.0 / eps;
                    ((b0 - m0) * inv, (b1 - m1) * inv, (b2 - m2) * inv)
                }
                (Err(e), Err(_)) => return Err(e),
            };
            jac[0][col] = d0;
            jac[1][col] = d1;
            jac[2][col] = d2;
            plus[col] = base;
            minus[col] = base;
        }
        Ok(jac)
    }
}

#[cfg(feature = "component")]
#[inline]
fn canon_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

#[cfg(feature = "component")]
fn push_opt_word(words: &mut Vec<u64>, val: Option<f64>) {
    match val {
        None => {
            words.push(0);
            words.push(0);
        }
        Some(v) => {
            words.push(1);
            words.push(canon_zero(v).to_bits());
        }
    }
}

#[cfg(feature = "component")]
fn push_compliance_words(words: &mut Vec<u64>, law: &ComplianceLaw) {
    match *law {
        ComplianceLaw::Cubic { k1, k3 } => {
            words.push(0);
            words.push(canon_zero(k1).to_bits());
            words.push(canon_zero(k3).to_bits());
        }
        ComplianceLaw::PiecewiseThreeStage {
            k1,
            k2,
            k3,
            theta1,
            theta2,
        } => {
            words.push(1);
            words.extend([
                canon_zero(k1).to_bits(),
                canon_zero(k2).to_bits(),
                canon_zero(k3).to_bits(),
                canon_zero(theta1).to_bits(),
                canon_zero(theta2).to_bits(),
            ]);
        }
    }
}

#[cfg(feature = "component")]
fn push_linkage_words(words: &mut Vec<u64>, link: &LinkageKinematics) {
    match *link {
        LinkageKinematics::Direct => words.push(0),
        LinkageKinematics::Pulley { radius_m, sign } => {
            words.push(1);
            words.push(canon_zero(radius_m).to_bits());
            words.push(canon_zero(sign).to_bits());
        }
        LinkageKinematics::TriangleCrank {
            pivot_to_base_m,
            pivot_to_clevis_m,
            neutral_angle_rad,
            sign,
        } => {
            words.push(2);
            words.extend([
                canon_zero(pivot_to_base_m).to_bits(),
                canon_zero(pivot_to_clevis_m).to_bits(),
                canon_zero(neutral_angle_rad).to_bits(),
                canon_zero(sign).to_bits(),
            ]);
        }
    }
}

#[cfg(feature = "component")]
impl Component for DrivetrainComponent {
    type State = DrivetrainComponentState;
    type Error = ControlError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-control::drivetrain::DrivetrainComponent",
        state_family: "electromechanical-drivetrain",
        schema_grammar: "fixed 6-scalar state [motor_pos_rad, motor_vel_rad_s, motor_current_a, hysteresis_z, winding_temp_k, output_pos]",
        codec_grammar: "6 IEEE-754 f64 bit patterns (-0.0 normalized to +0.0) with finiteness and winding_temp_k > 0 check on decode",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, state: &DrivetrainComponentState) -> Result<f64, ControlError> {
        self.spec.validate_state(&state.drivetrain)?;
        if !state.output_pos.is_finite() {
            return Err(ControlError::InvalidSample {
                what: "DrivetrainComponentState output_pos must be finite",
            });
        }
        let ev = self
            .spec
            .evaluate_output(&state.drivetrain, state.output_pos, 0.0)?;
        let ke = 0.5
            * self.spec.motor.rotor_inertia_kg_m2
            * state.drivetrain.motor_vel_rad_s
            * state.drivetrain.motor_vel_rad_s;
        let u_cog = self
            .spec
            .motor
            .cogging_potential_j(state.drivetrain.motor_pos_rad);
        let u_ind = if self.spec.motor.current_loop_bandwidth_hz > 0.0
            && self.spec.motor.q_inductance_h > 0.0
        {
            0.5 * self.spec.motor.q_inductance_h
                * state.drivetrain.motor_current_a
                * state.drivetrain.motor_current_a
        } else {
            0.0
        };
        let u_th = if self.spec.motor.r_th_k_per_w > 0.0 {
            self.spec.motor.c_th_j_per_k * state.drivetrain.winding_temp_k
        } else {
            0.0
        };
        let total = ke + u_cog + ev.elastic_stored_j + ev.hysteresis_stored_j + u_ind + u_th;
        if !total.is_finite() {
            return Err(ControlError::NumericalRange {
                what: "DrivetrainComponent stored energy is non-finite",
            });
        }
        Ok(total)
    }

    fn propose(
        &self,
        old: &DrivetrainComponentState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut DrivetrainComponentState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ControlError> {
        cx.checkpoint().map_err(|_| ControlError::Cancelled)?;
        if inputs.len() != 4 || outputs.len() != 3 {
            return Err(ControlError::InvalidSample {
                what: "DrivetrainComponent expects 4 inputs [V_bus, omega_out, T_sink, cmd] and 3 outputs",
            });
        }
        if inputs.iter().any(|x| !x.is_finite()) {
            return Err(ControlError::InvalidSample {
                what: "DrivetrainComponent input contains non-finite value",
            });
        }
        let (i_bus, shaft_out, q_in_w, next_state, rec, dissipated_j) =
            self.eval_outputs(old, dt_s, inputs)?;
        let e_old = self.stored_energy_j(old)?;
        let e_new = self.stored_energy_j(&next_state)?;
        let stored_change_j = e_new - e_old;
        let _ = rec;

        let e_elec = dt_s * (inputs[0] * i_bus);
        let e_shaft = dt_s * (inputs[1] * shaft_out);
        let e_heat = dt_s * q_in_w;
        let wire_energy_in_j = e_elec + e_shaft + e_heat;
        let numerical_loss_j = wire_energy_in_j - stored_change_j;
        let entropy_generated_j_per_k = (dissipated_j / inputs[2]).max(0.0);
        if !(i_bus.is_finite()
            && shaft_out.is_finite()
            && q_in_w.is_finite()
            && numerical_loss_j.is_finite()
            && entropy_generated_j_per_k.is_finite())
        {
            return Err(ControlError::NumericalRange {
                what: "DrivetrainComponent output or receipt is non-finite",
            });
        }
        let scale = (wire_energy_in_j.abs()
            + e_elec.abs()
            + e_shaft.abs()
            + e_heat.abs()
            + stored_change_j.abs()
            + dissipated_j.abs()
            + numerical_loss_j.abs())
        .max(1.0);
        let energy_tolerance_j = 64.0 * f64::EPSILON * scale;

        cx.checkpoint().map_err(|_| ControlError::Cancelled)?;
        *new = next_state;
        outputs[0] = i_bus;
        outputs[1] = shaft_out;
        outputs[2] = q_in_w;

        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j,
            numerical_loss_j,
            entropy_generated_j_per_k,
            energy_tolerance_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }

    fn encode_state(&self, state: &DrivetrainComponentState, words: &mut Vec<u64>) -> bool {
        if self.spec.validate_state(&state.drivetrain).is_err() || !state.output_pos.is_finite() {
            return false;
        }
        words.extend([
            canon_zero(state.drivetrain.motor_pos_rad).to_bits(),
            canon_zero(state.drivetrain.motor_vel_rad_s).to_bits(),
            canon_zero(state.drivetrain.motor_current_a).to_bits(),
            canon_zero(state.drivetrain.hysteresis_z).to_bits(),
            canon_zero(state.drivetrain.winding_temp_k).to_bits(),
            canon_zero(state.output_pos).to_bits(),
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<DrivetrainComponentState> {
        if words.len() != 6 {
            return None;
        }
        let st = DrivetrainComponentState {
            drivetrain: DrivetrainState {
                motor_pos_rad: f64::from_bits(words[0]),
                motor_vel_rad_s: f64::from_bits(words[1]),
                motor_current_a: f64::from_bits(words[2]),
                hysteresis_z: f64::from_bits(words[3]),
                winding_temp_k: f64::from_bits(words[4]),
            },
            output_pos: f64::from_bits(words[5]),
        };
        if self.spec.validate_state(&st.drivetrain).is_err() || !st.output_pos.is_finite() {
            return None;
        }
        Some(st)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(self.mode.code());
        push_drivetrain_spec_words(words, &self.spec);
    }
}

#[cfg(feature = "component")]
fn push_drivetrain_spec_words(words: &mut Vec<u64>, spec: &DrivetrainSpec) {
    let m = &spec.motor;
    words.extend([
        canon_zero(spec.holding_brake_torque_nm).to_bits(),
        spec.motor_encoder_bits as u64,
        spec.output_encoder_bits as u64,
        spec.max_substeps as u64,
        canon_zero(m.rotor_inertia_kg_m2).to_bits(),
        canon_zero(m.torque_constant_nm_per_a).to_bits(),
        canon_zero(m.back_emf_v_s_per_rad).to_bits(),
        canon_zero(m.phase_resistance_ohm).to_bits(),
        canon_zero(m.q_inductance_h).to_bits(),
        canon_zero(m.d_inductance_h).to_bits(),
        canon_zero(m.pole_pairs).to_bits(),
        canon_zero(m.bus_voltage_v).to_bits(),
        canon_zero(m.peak_current_a).to_bits(),
        canon_zero(m.continuous_current_a).to_bits(),
        canon_zero(m.magnetic_saturation_current_a).to_bits(),
        canon_zero(m.current_loop_bandwidth_hz).to_bits(),
        canon_zero(m.max_field_weakening_current_a).to_bits(),
        canon_zero(m.iron_loss_nm).to_bits(),
        canon_zero(m.eddy_loss_nms_rad).to_bits(),
        m.cogging_count as u64,
    ]);
    for c in &m.cogging[..m.cogging_count] {
        words.extend([
            canon_zero(c.order).to_bits(),
            canon_zero(c.amplitude_nm).to_bits(),
            canon_zero(c.phase_rad).to_bits(),
        ]);
    }
    words.extend([
        canon_zero(m.copper_alpha_per_k).to_bits(),
        canon_zero(m.magnet_alpha_per_k).to_bits(),
        canon_zero(m.t_ref_k).to_bits(),
        canon_zero(m.r_th_k_per_w).to_bits(),
        canon_zero(m.c_th_j_per_k).to_bits(),
        canon_zero(m.t_amb_k).to_bits(),
        canon_zero(m.t_derate_start_k).to_bits(),
        canon_zero(m.t_shutdown_k).to_bits(),
        canon_zero(m.gear_heat_fraction).to_bits(),
    ]);
    let f = &spec.friction;
    words.extend([
        canon_zero(f.coulomb_nm).to_bits(),
        canon_zero(f.static_nm).to_bits(),
        canon_zero(f.stribeck_vel_rad_s).to_bits(),
        canon_zero(f.viscous_nms_rad).to_bits(),
        canon_zero(f.grease_temp_beta_per_k).to_bits(),
        canon_zero(f.t_ref_k).to_bits(),
    ]);
    match spec.transmission {
        TransmissionKind::HarmonicDrive {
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
            words.push(0);
            words.push(canon_zero(ratio).to_bits());
            push_compliance_words(words, &compliance);
            words.extend([
                canon_zero(structural_damping).to_bits(),
                canon_zero(hysteresis_stiffness).to_bits(),
                canon_zero(hysteresis_torque).to_bits(),
                kte_count as u64,
            ]);
            for h in &kte[..kte_count] {
                words.extend([
                    canon_zero(h.order).to_bits(),
                    canon_zero(h.amplitude).to_bits(),
                    canon_zero(h.phase_rad).to_bits(),
                ]);
            }
            words.push(canon_zero(efficiency_fwd).to_bits());
            words.push(canon_zero(efficiency_back).to_bits());
            push_opt_word(words, ratcheting_torque_nm);
        }
        TransmissionKind::PlanetaryQdd {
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
            words.push(1);
            words.push(canon_zero(ratio).to_bits());
            push_compliance_words(words, &compliance);
            words.extend([
                canon_zero(structural_damping).to_bits(),
                canon_zero(backlash_half_rad).to_bits(),
                canon_zero(efficiency_fwd).to_bits(),
                canon_zero(efficiency_back).to_bits(),
                canon_zero(mesh_ripple_order).to_bits(),
                canon_zero(mesh_ripple_fraction).to_bits(),
            ]);
            push_opt_word(words, peak_torque_nm);
        }
        TransmissionKind::RollerOrBallScrew {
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
            words.push(2);
            words.extend([
                canon_zero(lead_m_per_rev).to_bits(),
                canon_zero(pitch_diameter_m).to_bits(),
                canon_zero(thread_friction_mu).to_bits(),
                canon_zero(preload_force_n).to_bits(),
                canon_zero(axial_stiffness_n_per_m).to_bits(),
                canon_zero(axial_damping_ns_per_m).to_bits(),
                canon_zero(axial_backlash_half_m).to_bits(),
            ]);
            push_linkage_words(words, &linkage);
            push_opt_word(words, peak_force_n);
        }
        TransmissionKind::CycloidalDrive {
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
            words.push(3);
            words.push(canon_zero(ratio).to_bits());
            push_compliance_words(words, &compliance);
            words.extend([
                canon_zero(structural_damping).to_bits(),
                canon_zero(backlash_half_rad).to_bits(),
                kte_count as u64,
            ]);
            for h in &kte[..kte_count] {
                words.extend([
                    canon_zero(h.order).to_bits(),
                    canon_zero(h.amplitude).to_bits(),
                    canon_zero(h.phase_rad).to_bits(),
                ]);
            }
            words.push(canon_zero(efficiency_fwd).to_bits());
            words.push(canon_zero(efficiency_back).to_bits());
            push_opt_word(words, shock_torque_nm);
        }
        TransmissionKind::SeriesElasticTendon {
            pre_ratio,
            pulley_radius_m,
            spring_stiffness,
            spring_damping,
            tension_only,
            capstan_mu,
            capstan_wrap_rad,
            efficiency_fwd,
            efficiency_back,
            linkage,
            max_tension_n,
        } => {
            words.push(4);
            words.extend([
                canon_zero(pre_ratio).to_bits(),
                canon_zero(pulley_radius_m).to_bits(),
                canon_zero(spring_stiffness).to_bits(),
                canon_zero(spring_damping).to_bits(),
                u64::from(tension_only),
                canon_zero(capstan_mu).to_bits(),
                canon_zero(capstan_wrap_rad).to_bits(),
                canon_zero(efficiency_fwd).to_bits(),
                canon_zero(efficiency_back).to_bits(),
            ]);
            push_linkage_words(words, &linkage);
            push_opt_word(words, max_tension_n);
        }
    }
}

#[cfg(feature = "component")]
impl PortTangent for DrivetrainComponent {
    fn jvp(
        &self,
        old: &DrivetrainComponentState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ControlError> {
        cx.checkpoint().map_err(|_| ControlError::Cancelled)?;
        if d_inputs.len() != 4 || d_outputs.len() != 3 || d_inputs.iter().any(|x| !x.is_finite()) {
            return Err(ControlError::InvalidSample {
                what: "DrivetrainComponent JVP requires 4 finite d_inputs and 3 d_outputs",
            });
        }
        let jac = self.port_jacobian(old, dt_s, inputs)?;
        let mut out_tmp = [0.0_f64; 3];
        for r in 0..3 {
            let sum = jac[r][0] * d_inputs[0]
                + jac[r][1] * d_inputs[1]
                + jac[r][2] * d_inputs[2]
                + jac[r][3] * d_inputs[3];
            if !sum.is_finite() {
                return Err(ControlError::NumericalRange {
                    what: "DrivetrainComponent JVP overflowed",
                });
            }
            out_tmp[r] = sum;
        }
        cx.checkpoint().map_err(|_| ControlError::Cancelled)?;
        d_outputs.copy_from_slice(&out_tmp);
        Ok(())
    }

    fn vjp(
        &self,
        old: &DrivetrainComponentState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ControlError> {
        cx.checkpoint().map_err(|_| ControlError::Cancelled)?;
        if bar_outputs.len() != 3
            || bar_inputs.len() != 4
            || bar_outputs.iter().any(|x| !x.is_finite())
        {
            return Err(ControlError::InvalidSample {
                what: "DrivetrainComponent VJP requires 3 finite bar_outputs and 4 bar_inputs",
            });
        }
        let jac = self.port_jacobian(old, dt_s, inputs)?;
        let mut bar_tmp = [0.0_f64; 4];
        for c in 0..4 {
            let sum = jac[0][c] * bar_outputs[0]
                + jac[1][c] * bar_outputs[1]
                + jac[2][c] * bar_outputs[2];
            if !sum.is_finite() {
                return Err(ControlError::NumericalRange {
                    what: "DrivetrainComponent VJP overflowed",
                });
            }
            bar_tmp[c] = sum;
        }
        cx.checkpoint().map_err(|_| ControlError::Cancelled)?;
        bar_inputs.copy_from_slice(&bar_tmp);
        Ok(())
    }
}

/// Frozen `Component` v1 bond-graph adapter wrapping [`SharedDcBusSpec`] (shared humanoid
/// Li-ion battery pack + regenerative brake chopper + BMS current foldback).
///
/// Connects directly to one or more [`DrivetrainComponent`]s on a `common_effort`
/// `PortKind::ElectricalVoltageCurrent` junction and rejects pack Joule + brake-chopper heat
/// into a thermal sink on its `heat` port:
/// - `electrical` (`FlowIn`, `ElectricalVoltageCurrent`): input `i_in_a` (`> 0` charging /
///   regen into pack, `< 0` discharging to loads), output `v_bus_v > 0`
/// - `heat` (`EffortIn`, `Heat`): input `T_sink > 0` [K], output `Q_in <= 0` [W]
#[cfg(feature = "component")]
#[derive(Clone, Debug)]
pub struct SharedDcBusComponent {
    spec: SharedDcBusSpec,
    ports: Vec<PortSpec>,
}

#[cfg(feature = "component")]
impl SharedDcBusComponent {
    /// Admit a validated [`SharedDcBusSpec`] onto the `fs-ports` Component v1 contract.
    ///
    /// # Errors
    /// Propagates [`SharedDcBusSpec::validate`] errors.
    pub fn new(spec: SharedDcBusSpec) -> Result<Self, ControlError> {
        spec.validate()?;
        let ports = vec![
            PortSpec::power(
                StableId::new("electrical").expect("static port id"),
                PortKind::ElectricalVoltageCurrent,
                PortRole::FlowIn,
                NonZeroUsize::MIN,
            )
            .expect("valid power port"),
            PortSpec::heat(
                StableId::new("heat").expect("static port id"),
                PortRole::EffortIn,
            )
            .expect("valid heat port"),
        ];
        Ok(Self { spec, ports })
    }

    /// Borrow the underlying [`SharedDcBusSpec`].
    #[must_use]
    pub const fn spec(&self) -> &SharedDcBusSpec {
        &self.spec
    }

    /// Construct a valid initial [`SharedDcBusState`] at `soc_fraction` in `[0, 1]`.
    pub fn initial_state(&self, soc_fraction: f64) -> Result<SharedDcBusState, ControlError> {
        self.spec.initial_state(soc_fraction)
    }

    fn eval_step(
        &self,
        old: &SharedDcBusState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<(f64, f64, SharedDcBusState, f64), ControlError> {
        self.spec.validate_state(old)?;
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(ControlError::InvalidSample {
                what: "SharedDcBusComponent requires finite dt_s > 0",
            });
        }
        if inputs.len() != 2 || inputs.iter().any(|x| !x.is_finite()) || inputs[1] <= 0.0 {
            return Err(ControlError::InvalidSample {
                what: "SharedDcBusComponent expects 2 finite inputs [i_in_a, t_sink_k > 0]",
            });
        }
        let i_in = inputs[0];
        let v_oc = self.spec.open_circuit_voltage_v(old.soc_fraction);
        let r_p = self.spec.internal_resistance_ohm;
        let cap_j = self.spec.capacity_wh * 3600.0;
        let e_rem_0 = old.soc_fraction * cap_j;

        if i_in <= 0.0 {
            let i_load = -i_in;
            let i_max_v = ((v_oc - self.spec.v_min_cutoff_v) / r_p).max(0.0);
            let i_max_soc = e_rem_0 / (v_oc * dt_s);
            let i_cap = self
                .spec
                .max_discharge_current_a
                .min(i_max_v)
                .min(i_max_soc)
                .max(0.0);
            let (i_pack, v_bus) = if i_load <= i_cap {
                (i_load, v_oc - r_p * i_load)
            } else if i_cap > 0.0 {
                let v_cap = v_oc - r_p * i_cap;
                (i_cap, (v_cap * i_cap) / i_load)
            } else {
                return Err(ControlError::NumericalRange {
                    what: "SharedDcBusComponent depleted pack cannot source positive discharge current",
                });
            };
            let e_chem_drawn = v_oc * i_pack * dt_s;
            let e_rem_1 = (e_rem_0 - e_chem_drawn).max(0.0);
            let soc_1 = (e_rem_1 / cap_j).clamp(0.0, 1.0);
            let dissipated_j = i_pack * i_pack * r_p * dt_s;
            let q_in_w = -dissipated_j / dt_s;
            let next = SharedDcBusState {
                soc_fraction: soc_1,
                bus_voltage_v: v_bus.max(1.0e-9),
            };
            Ok((v_bus, q_in_w, next, dissipated_j))
        } else {
            let i_max_v = ((self.spec.v_regen_clamp_v - v_oc) / r_p).max(0.0);
            let i_max_soc = (cap_j - e_rem_0).max(0.0) / (v_oc * dt_s);
            let i_cap = self
                .spec
                .max_charge_current_a
                .min(i_max_v)
                .min(i_max_soc)
                .max(0.0);
            let i_chg = i_in.min(i_cap);
            let v_bus_pack = v_oc + r_p * i_chg;
            let v_bus = if i_in > i_cap {
                self.spec.v_regen_clamp_v.max(v_bus_pack)
            } else {
                v_bus_pack
            };
            let e_chem_stored = v_oc * i_chg * dt_s;
            let e_rem_1 = (e_rem_0 + e_chem_stored).min(cap_j);
            let soc_1 = (e_rem_1 / cap_j).clamp(0.0, 1.0);
            let e_elec_in = v_bus * i_in * dt_s;
            let dissipated_j = (e_elec_in - e_chem_stored).max(0.0);
            let q_in_w = -dissipated_j / dt_s;
            let next = SharedDcBusState {
                soc_fraction: soc_1,
                bus_voltage_v: v_bus,
            };
            Ok((v_bus, q_in_w, next, dissipated_j))
        }
    }

    fn port_jacobian(
        &self,
        old: &SharedDcBusState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<[[f64; 2]; 2], ControlError> {
        let (v0, q0, _, _) = self.eval_step(old, dt_s, inputs)?;
        let eps = 1.0e-7 * (1.0 + inputs[0].abs());
        let plus = [inputs[0] + eps, inputs[1]];
        let minus = [inputs[0] - eps, inputs[1]];
        let (dv, dq) = match (
            self.eval_step(old, dt_s, &plus),
            self.eval_step(old, dt_s, &minus),
        ) {
            (Ok((vp, qp, _, _)), Ok((vm, qm, _, _))) => {
                let inv = 0.5 / eps;
                ((vp - vm) * inv, (qp - qm) * inv)
            }
            (Ok((vp, qp, _, _)), Err(_)) => {
                let inv = 1.0 / eps;
                ((vp - v0) * inv, (qp - q0) * inv)
            }
            (Err(_), Ok((vm, qm, _, _))) => {
                let inv = 1.0 / eps;
                ((v0 - vm) * inv, (q0 - qm) * inv)
            }
            (Err(e), Err(_)) => return Err(e),
        };
        Ok([[dv, 0.0], [dq, 0.0]])
    }
}

#[cfg(feature = "component")]
impl Component for SharedDcBusComponent {
    type State = SharedDcBusState;
    type Error = ControlError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-control::drivetrain::SharedDcBusComponent",
        state_family: "shared-dc-battery-bus",
        schema_grammar: "fixed 2-scalar state [soc_fraction, bus_voltage_v]",
        codec_grammar: "2 IEEE-754 f64 bit patterns (-0.0 normalized to +0.0) with soc in [0, 1] and bus_voltage_v > 0 check on decode",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, state: &SharedDcBusState) -> Result<f64, ControlError> {
        self.spec.validate_state(state)?;
        let e = state.soc_fraction * self.spec.capacity_wh * 3600.0;
        if !e.is_finite() {
            return Err(ControlError::NumericalRange {
                what: "SharedDcBusComponent stored energy is non-finite",
            });
        }
        Ok(e)
    }

    fn propose(
        &self,
        old: &SharedDcBusState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut SharedDcBusState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ControlError> {
        cx.checkpoint().map_err(|_| ControlError::Cancelled)?;
        if inputs.len() != 2 || outputs.len() != 2 {
            return Err(ControlError::InvalidSample {
                what: "SharedDcBusComponent expects 2 inputs [i_in_a, t_sink_k] and 2 outputs",
            });
        }
        let (v_bus, q_in_w, next_state, dissipated_j) = self.eval_step(old, dt_s, inputs)?;
        let e_old = self.stored_energy_j(old)?;
        let e_new = self.stored_energy_j(&next_state)?;
        let stored_change_j = e_new - e_old;
        let e_elec = dt_s * (inputs[0] * v_bus);
        let e_heat = dt_s * q_in_w;
        let wire_energy_in_j = e_elec + e_heat;
        let numerical_loss_j = wire_energy_in_j - stored_change_j;
        let entropy_generated_j_per_k = (dissipated_j / inputs[1]).max(0.0);
        if !(v_bus.is_finite()
            && q_in_w.is_finite()
            && numerical_loss_j.is_finite()
            && entropy_generated_j_per_k.is_finite())
        {
            return Err(ControlError::NumericalRange {
                what: "SharedDcBusComponent output or receipt is non-finite",
            });
        }
        let scale = (e_old.abs()
            + e_new.abs()
            + wire_energy_in_j.abs()
            + e_elec.abs()
            + e_heat.abs()
            + stored_change_j.abs()
            + dissipated_j.abs())
        .max(1.0);
        let energy_tolerance_j = 64.0 * f64::EPSILON * scale;
        cx.checkpoint().map_err(|_| ControlError::Cancelled)?;
        *new = next_state;
        outputs[0] = v_bus;
        outputs[1] = q_in_w;
        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j,
            numerical_loss_j,
            entropy_generated_j_per_k,
            energy_tolerance_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }

    fn encode_state(&self, state: &SharedDcBusState, words: &mut Vec<u64>) -> bool {
        if self.spec.validate_state(state).is_err() {
            return false;
        }
        words.extend([
            canon_zero(state.soc_fraction).to_bits(),
            canon_zero(state.bus_voltage_v).to_bits(),
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<SharedDcBusState> {
        if words.len() != 2 {
            return None;
        }
        let st = SharedDcBusState {
            soc_fraction: f64::from_bits(words[0]),
            bus_voltage_v: f64::from_bits(words[1]),
        };
        self.spec.validate_state(&st).ok()?;
        Some(st)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        let s = &self.spec;
        words.extend([
            canon_zero(s.v_empty_v).to_bits(),
            canon_zero(s.v_full_v).to_bits(),
            canon_zero(s.internal_resistance_ohm).to_bits(),
            canon_zero(s.capacity_wh).to_bits(),
            canon_zero(s.v_min_cutoff_v).to_bits(),
            canon_zero(s.v_regen_clamp_v).to_bits(),
            canon_zero(s.max_discharge_current_a).to_bits(),
            canon_zero(s.max_charge_current_a).to_bits(),
        ]);
    }
}

#[cfg(feature = "component")]
impl PortTangent for SharedDcBusComponent {
    fn jvp(
        &self,
        old: &SharedDcBusState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ControlError> {
        cx.checkpoint().map_err(|_| ControlError::Cancelled)?;
        if d_inputs.len() != 2 || d_outputs.len() != 2 || d_inputs.iter().any(|x| !x.is_finite()) {
            return Err(ControlError::InvalidSample {
                what: "SharedDcBusComponent JVP requires 2 finite d_inputs and 2 d_outputs",
            });
        }
        let jac = self.port_jacobian(old, dt_s, inputs)?;
        let out_tmp = [
            jac[0][0] * d_inputs[0] + jac[0][1] * d_inputs[1],
            jac[1][0] * d_inputs[0] + jac[1][1] * d_inputs[1],
        ];
        if !out_tmp.iter().all(|x| x.is_finite()) {
            return Err(ControlError::NumericalRange {
                what: "SharedDcBusComponent JVP overflowed",
            });
        }
        cx.checkpoint().map_err(|_| ControlError::Cancelled)?;
        d_outputs.copy_from_slice(&out_tmp);
        Ok(())
    }

    fn vjp(
        &self,
        old: &SharedDcBusState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ControlError> {
        cx.checkpoint().map_err(|_| ControlError::Cancelled)?;
        if bar_outputs.len() != 2
            || bar_inputs.len() != 2
            || bar_outputs.iter().any(|x| !x.is_finite())
        {
            return Err(ControlError::InvalidSample {
                what: "SharedDcBusComponent VJP requires 2 finite bar_outputs and 2 bar_inputs",
            });
        }
        let jac = self.port_jacobian(old, dt_s, inputs)?;
        let bar_tmp = [
            jac[0][0] * bar_outputs[0] + jac[1][0] * bar_outputs[1],
            jac[0][1] * bar_outputs[0] + jac[1][1] * bar_outputs[1],
        ];
        if !bar_tmp.iter().all(|x| x.is_finite()) {
            return Err(ControlError::NumericalRange {
                what: "SharedDcBusComponent VJP overflowed",
            });
        }
        cx.checkpoint().map_err(|_| ControlError::Cancelled)?;
        bar_inputs.copy_from_slice(&bar_tmp);
        Ok(())
    }
}

// ============================================================================
// Composable `frob-actuate` Fidelity Cards (Round-3 P2, pure Rust, zero *_with_*)
// ============================================================================

/// Result of evaluating a [`GearBacklashCard`] contact engagement step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GearBacklashEval {
    /// Transmitted output torque across the gear mesh `[N·m]` (`0.0` inside deadband).
    pub torque_nm: f64,
    /// `true` iff tooth flank contact is engaged (`|delta_rad| > half_backlash_rad`).
    pub engaged: bool,
    /// Elastic strain energy stored in the engaged tooth deflection `[J]` (`>= 0`).
    pub stored_energy_j: f64,
    /// Instantaneous viscous mesh dissipation rate `[W]` (`>= 0`).
    pub power_dissipated_w: f64,
}

/// Composable pure-Rust gear tooth backlash deadband card (`frob-actuate` fidelity seam,
/// Round-3 `P2`).
///
/// Inside `|delta| <= half_backlash_rad`, teeth float freely with zero restoring torque
/// and zero stored energy. Outside the deadband, flank deflection
/// `excess = sign(delta) * (|delta| - half_backlash_rad)` transmits elastic stiffness
/// plus unilateral dissipative contact damping (never producing pulling tension on
/// unloading flanks).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GearBacklashCard {
    /// Half angular backlash clearance `b >= 0` `[rad]` (total deadband width = `2b`).
    pub half_backlash_rad: f64,
    /// Engaged tooth-mesh torsional stiffness `k > 0` `[N·m/rad]`.
    pub mesh_stiffness_nm_per_rad: f64,
    /// Engaged tooth-mesh viscous damping `c >= 0` `[N·m·s/rad]`.
    pub mesh_damping_nm_s_per_rad: f64,
}

impl GearBacklashCard {
    /// Validate card parameters.
    ///
    /// # Errors
    /// Returns [`ControlError::InvalidParameter`] if parameters are non-finite or out of range.
    pub fn validate(&self) -> Result<(), ControlError> {
        if !self.half_backlash_rad.is_finite() || self.half_backlash_rad < 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "half_backlash_rad must be finite and >= 0",
            });
        }
        if !self.mesh_stiffness_nm_per_rad.is_finite() || self.mesh_stiffness_nm_per_rad <= 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "mesh_stiffness_nm_per_rad must be finite and > 0",
            });
        }
        if !self.mesh_damping_nm_s_per_rad.is_finite() || self.mesh_damping_nm_s_per_rad < 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "mesh_damping_nm_s_per_rad must be finite and >= 0",
            });
        }
        Ok(())
    }

    /// Evaluate backlash deadband torque, elastic energy, and viscous dissipation from
    /// relative gear deflection `delta_rad = theta_in / N - theta_out` and rate `delta_dot_rad_s`.
    ///
    /// # Errors
    /// Refuses invalid card parameters or non-finite inputs.
    pub fn evaluate(
        &self,
        delta_rad: f64,
        delta_dot_rad_s: f64,
    ) -> Result<GearBacklashEval, ControlError> {
        self.validate()?;
        if !delta_rad.is_finite() || !delta_dot_rad_s.is_finite() {
            return Err(ControlError::InvalidSample {
                what: "GearBacklashCard inputs must be finite",
            });
        }
        let abs_d = delta_rad.abs();
        if abs_d <= self.half_backlash_rad {
            return Ok(GearBacklashEval::default());
        }
        let sign = if delta_rad >= 0.0 { 1.0 } else { -1.0 };
        let excess = abs_d - self.half_backlash_rad;
        let tau_el = sign * self.mesh_stiffness_nm_per_rad * excess;
        let stored_energy_j = 0.5 * self.mesh_stiffness_nm_per_rad * excess * excess;

        // Unilateral flank contact: damping cannot reverse the sign of flank compression.
        let tau_raw = tau_el + self.mesh_damping_nm_s_per_rad * delta_dot_rad_s;
        let torque_nm = if sign * tau_raw > 0.0 { tau_raw } else { 0.0 };
        let tau_damp_eff = torque_nm - tau_el;
        let power_dissipated_w = (tau_damp_eff * delta_dot_rad_s).max(0.0);

        Ok(GearBacklashEval {
            torque_nm,
            engaged: true,
            stored_energy_j,
            power_dissipated_w,
        })
    }
}

/// Result of evaluating a [`FourQuadEfficiencyCard`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FourQuadEfficiencyEval {
    /// Net output shaft torque after efficiency scaling and parasitic drag `[N·m]`.
    pub tau_output_nm: f64,
    /// Instantaneous mechanical transmission loss `[W]` (`>= 0` in all 4 quadrants).
    pub mechanical_loss_w: f64,
    /// `true` when power flows motor -> load (`tau_in * omega >= 0`); `false` when backdriving/regenerating.
    pub is_motoring: bool,
}

/// Composable 4-quadrant asymmetric motoring/backdriving transmission efficiency card
/// (`frob-actuate` fidelity seam, Round-3 `P2`).
///
/// Strictly enforces First-Law passivity (`mechanical_loss_w >= 0`) across all 4
/// `(torque, velocity)` quadrants:
/// - **Motoring (`tau_reflected * omega >= 0`)**: scales driving effort by `eta_forward ∈ (0, 1]`,
///   dissipating `(1 - eta_forward) * |tau_reflected * omega|` plus viscous/Coulomb drag.
/// - **Backdriving / regeneration (`tau_reflected * omega < 0`)**: resisting back-torque is
///   amplified by `1 / eta_backdrive` (clamped for self-locking `eta_backdrive == 0`), so
///   mechanical power delivered into the motor is strictly `<= eta_backdrive * |P_load|`
///   with nonnegative loss `>= (1 - eta_backdrive) * |P_load|`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FourQuadEfficiencyCard {
    /// Forward motoring efficiency `eta_fwd ∈ (0, 1]`.
    pub eta_forward: f64,
    /// Reverse backdriving / regeneration efficiency `eta_back ∈ [0, 1]` (`0.0` = self-locking).
    pub eta_backdrive: f64,
    /// Viscous drag coefficient at the output shaft `[N·m·s/rad]` (`>= 0`).
    pub viscous_drag_nm_s_per_rad: f64,
    /// Coulomb seal/bearing drag torque at the output shaft `[N·m]` (`>= 0`).
    pub coulomb_drag_nm: f64,
    /// Smooth tanh transition velocity scale `[rad/s]` (`> 0`).
    pub smooth_vel_eps: f64,
}

impl FourQuadEfficiencyCard {
    /// Default high-efficiency QDD planetary card (`eta_fwd = 0.94`, `eta_back = 0.91`).
    pub const QDD_DEFAULT: Self = Self {
        eta_forward: 0.94,
        eta_backdrive: 0.91,
        viscous_drag_nm_s_per_rad: 0.0,
        coulomb_drag_nm: 0.0,
        smooth_vel_eps: 1.0e-3,
    };

    /// Validate card parameters.
    ///
    /// # Errors
    /// Returns [`ControlError::InvalidParameter`] on invalid efficiency or drag bounds.
    pub fn validate(&self) -> Result<(), ControlError> {
        if !self.eta_forward.is_finite() || self.eta_forward <= 0.0 || self.eta_forward > 1.0 {
            return Err(ControlError::InvalidParameter {
                what: "eta_forward must be in (0, 1]",
            });
        }
        if !self.eta_backdrive.is_finite() || self.eta_backdrive < 0.0 || self.eta_backdrive > 1.0 {
            return Err(ControlError::InvalidParameter {
                what: "eta_backdrive must be in [0, 1]",
            });
        }
        if !self.viscous_drag_nm_s_per_rad.is_finite() || self.viscous_drag_nm_s_per_rad < 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "viscous_drag_nm_s_per_rad must be finite and >= 0",
            });
        }
        if !self.coulomb_drag_nm.is_finite() || self.coulomb_drag_nm < 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "coulomb_drag_nm must be finite and >= 0",
            });
        }
        if !self.smooth_vel_eps.is_finite() || self.smooth_vel_eps <= 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "smooth_vel_eps must be finite and > 0",
            });
        }
        Ok(())
    }

    /// Apply 4-quadrant efficiency and passive drag to motor-reflected torque
    /// `tau_motor_reflected_nm` at output joint velocity `omega_out_rad_s`.
    ///
    /// # Errors
    /// Refuses invalid card parameters or non-finite inputs.
    pub fn apply(
        &self,
        tau_motor_reflected_nm: f64,
        omega_out_rad_s: f64,
    ) -> Result<FourQuadEfficiencyEval, ControlError> {
        self.validate()?;
        if !tau_motor_reflected_nm.is_finite() || !omega_out_rad_s.is_finite() {
            return Err(ControlError::InvalidSample {
                what: "FourQuadEfficiencyCard inputs must be finite",
            });
        }
        let p_ref = tau_motor_reflected_nm * omega_out_rad_s;
        let is_motoring = p_ref >= 0.0;

        let (tau_scaled, eff_loss_w) = if is_motoring {
            let tau_s = tau_motor_reflected_nm * self.eta_forward;
            let loss = (1.0 - self.eta_forward) * p_ref.abs();
            (tau_s, loss)
        } else {
            // Backdriving: load drives shaft against motor resisting torque.
            // To deliver |tau_motor| at the motor, the shaft must overcome |tau_motor| / eta_back.
            let eff_back = self.eta_backdrive.max(1.0e-3);
            let tau_s = tau_motor_reflected_nm / eff_back;
            let loss = ((1.0 / eff_back) - 1.0) * p_ref.abs();
            (tau_s, loss)
        };

        let tanh_v = det::tanh(omega_out_rad_s / self.smooth_vel_eps);
        let tau_drag =
            self.viscous_drag_nm_s_per_rad * omega_out_rad_s + self.coulomb_drag_nm * tanh_v;
        let drag_loss_w = (tau_drag * omega_out_rad_s).max(0.0);
        let tau_output_nm = tau_scaled - tau_drag;

        Ok(FourQuadEfficiencyEval {
            tau_output_nm,
            mechanical_loss_w: eff_loss_w + drag_loss_w,
            is_motoring,
        })
    }
}

/// Composable winding/inverter thermal derating card (`frob-actuate` fidelity seam,
/// Round-3 `P2`).
///
/// Tracks lumped winding temperature `C_th dT/dt = R(T) i_rms² - (T - T_amb) / R_th`
/// with exact exponential step update and piecewise-linear torque/current derating
/// from `1.0` at `temp_derate_start_k` down to `0.0` at `temp_shutdown_k`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThermalDeratingCard {
    /// Winding temperature where thermal derating begins `[K]` (`> 0`).
    pub temp_derate_start_k: f64,
    /// Winding temperature where torque/current reaches zero shutdown `[K]` (`> temp_derate_start_k`).
    pub temp_shutdown_k: f64,
    /// Thermal resistance to ambient `R_th > 0` `[K/W]`.
    pub r_th_k_per_w: f64,
    /// Lumped thermal capacitance `C_th > 0` `[J/K]`.
    pub c_th_j_per_k: f64,
    /// Ambient sink temperature `T_amb > 0` `[K]`.
    pub t_amb_k: f64,
    /// Reference winding resistance `R0 > 0` at `t_ref_k` `[Ω]`.
    pub r0_ohm: f64,
    /// Resistance reference temperature `T_ref > 0` `[K]`.
    pub t_ref_k: f64,
    /// Linear temperature coefficient `alpha` `[1/K]` (copper ≈ `0.00393`).
    pub alpha_per_k: f64,
}

impl ThermalDeratingCard {
    /// Validate thermal derating card parameters.
    ///
    /// # Errors
    /// Returns [`ControlError::InvalidParameter`] if parameters are non-finite or inverted.
    pub fn validate(&self) -> Result<(), ControlError> {
        if !self.temp_derate_start_k.is_finite()
            || !self.temp_shutdown_k.is_finite()
            || self.temp_derate_start_k <= 0.0
            || self.temp_shutdown_k <= self.temp_derate_start_k
        {
            return Err(ControlError::InvalidParameter {
                what: "0 < temp_derate_start_k < temp_shutdown_k required",
            });
        }
        if !self.r_th_k_per_w.is_finite()
            || self.r_th_k_per_w <= 0.0
            || !self.c_th_j_per_k.is_finite()
            || self.c_th_j_per_k <= 0.0
            || !self.t_amb_k.is_finite()
            || self.t_amb_k <= 0.0
            || !self.r0_ohm.is_finite()
            || self.r0_ohm <= 0.0
            || !self.t_ref_k.is_finite()
            || self.t_ref_k <= 0.0
            || !self.alpha_per_k.is_finite()
        {
            return Err(ControlError::InvalidParameter {
                what: "ThermalDeratingCard thermal/electrical parameters must be finite and positive",
            });
        }
        Ok(())
    }

    /// Piecewise-linear thermal derating factor in `[0.0, 1.0]` at temperature `temp_k`.
    #[must_use]
    pub fn derating_factor(&self, temp_k: f64) -> f64 {
        if temp_k <= self.temp_derate_start_k {
            1.0
        } else if temp_k >= self.temp_shutdown_k {
            0.0
        } else {
            (self.temp_shutdown_k - temp_k) / (self.temp_shutdown_k - self.temp_derate_start_k)
        }
    }

    /// Derated torque limit `tau_peak_nm * derating_factor(temp_k)` `[N·m]`.
    #[must_use]
    pub fn derated_torque_limit(&self, tau_peak_nm: f64, temp_k: f64) -> f64 {
        tau_peak_nm.max(0.0) * self.derating_factor(temp_k)
    }

    /// Advance lumped winding temperature by `dt_s` under RMS phase current `i_rms_a` `[A]`,
    /// returning `(temp_next_k, joule_loss_w)`.
    ///
    /// # Errors
    /// Refuses invalid parameters, non-positive `dt_s` or `temp_k`, or `R(temp_k) <= 0`.
    pub fn step_temperature(
        &self,
        temp_k: f64,
        i_rms_a: f64,
        dt_s: f64,
    ) -> Result<(f64, f64), ControlError> {
        self.validate()?;
        if !temp_k.is_finite() || temp_k <= 0.0 || !i_rms_a.is_finite() || !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(ControlError::InvalidSample {
                what: "ThermalDeratingCard step inputs must be finite with temp_k > 0 and dt_s > 0",
            });
        }
        let r_t = self.r0_ohm * (1.0 + self.alpha_per_k * (temp_k - self.t_ref_k));
        if !(r_t.is_finite() && r_t > 0.0) {
            return Err(ControlError::InvalidSample {
                what: "temperature-adjusted resistance R(T) <= 0",
            });
        }
        let joule_loss_w = r_t * i_rms_a * i_rms_a;
        let t_eq = self.t_amb_k + self.r_th_k_per_w * joule_loss_w;
        let tau_th = self.r_th_k_per_w * self.c_th_j_per_k;
        let alpha = -det::expm1(-dt_s / tau_th);
        let temp_next_k = temp_k + alpha * (t_eq - temp_k);
        Ok((temp_next_k, joule_loss_w))
    }
}

// =============================================================================
// Coupled 2-DoF Parallel / Differential Actuator Pairs (Tesla Optimus dual
// roller-screw ankle & wrist, Unitree G1 twin-5020 parallel ankle & waist)
// =============================================================================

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
fn vec3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn vec3_norm(v: [f64; 3]) -> f64 {
    det::sqrt(vec3_dot(v, v))
}

#[inline]
fn vec3_unit(v: [f64; 3]) -> Result<[f64; 3], ControlError> {
    if !v.iter().all(|x| x.is_finite()) {
        return Err(ControlError::InvalidParameter {
            what: "differential linkage 3D vector must be finite",
        });
    }
    let n = vec3_norm(v);
    if !(n.is_finite() && n > 1.0e-12) {
        return Err(ControlError::InvalidParameter {
            what: "differential linkage axis vector must be non-zero",
        });
    }
    Ok([v[0] / n, v[1] / n, v[2] / n])
}

/// Exact deterministic Rodrigues rotation of `v` about unit axis `u` by `angle` `[rad]`
/// using `2 sin²(angle/2)` to avoid small-angle `1 - cos(angle)` cancellation.
#[inline]
fn rodrigues_rotate(u: [f64; 3], angle: f64, v: [f64; 3]) -> [f64; 3] {
    let s = det::sin(angle);
    let c = det::cos(angle);
    let sh = det::sin(0.5 * angle);
    let one_minus_c = 2.0 * sh * sh;
    let uxv = vec3_cross(u, v);
    let udotv = vec3_dot(u, v);
    [
        v[0] * c + uxv[0] * s + u[0] * udotv * one_minus_c,
        v[1] * c + uxv[1] * s + u[1] * udotv * one_minus_c,
        v[2] * c + uxv[2] * s + u[2] * udotv * one_minus_c,
    ]
}

/// Exact symmetric PSD congruence `J^T * diag(d0, d1) * J`.
#[inline]
fn jt_diag_j(j: [[f64; 2]; 2], d0: f64, d1: f64) -> [[f64; 2]; 2] {
    let m00 = d0 * j[0][0] * j[0][0] + d1 * j[1][0] * j[1][0];
    let m01 = d0 * j[0][0] * j[0][1] + d1 * j[1][0] * j[1][1];
    let m11 = d0 * j[0][1] * j[0][1] + d1 * j[1][1] * j[1][1];
    [[m00, m01], [m01, m11]]
}

/// Closed-chain 2-DoF parallel/differential kinematic transmission mapping two coupled
/// revolute joint coordinates `q = [q0, q1]` `[rad]` to two individual actuator strokes
/// `x = [x_a, x_b]` (`[rad]` for rotary parallel differentials or `[m]` for dual linear
/// roller-screw pushrods).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DifferentialKinematics {
    /// Constant nonsingular `2×2` coupling Jacobian `x = jac * q` (e.g. bevel-gear
    /// differentials or Unitree G1 twin-5020 parallel ankle/waist `[[1, 1], [1, -1]]`).
    LinearCoupling {
        /// `2×2` row-major Jacobian `J[actuator][joint] = dx_actuator / dq_joint`.
        jac: [[f64; 2]; 2],
    },
    /// Exact 3D nonlinear universal-joint (2-axis gimbal `R(axis1, q0) * R(axis2, q1)`)
    /// dual-pushrod closed-chain kinematics used by Tesla Optimus dual planetary
    /// roller-screw ankles and wrists (and spatial closed-chain humanoid ankles).
    UniversalPushrodPair {
        /// First (proximal) joint rotation axis in upper-link frame (normalized on eval).
        axis1: [f64; 3],
        /// Second (distal) joint rotation axis at neutral `q = [0, 0]` in upper-link frame.
        axis2: [f64; 3],
        /// Actuator A upper clevis / gimbal anchor in upper-link frame `[m]`.
        upper_anchor_a: [f64; 3],
        /// Actuator A lower ball-stud anchor in foot/hand frame `[m]`.
        lower_anchor_a: [f64; 3],
        /// Actuator B upper clevis / gimbal anchor in upper-link frame `[m]`.
        upper_anchor_b: [f64; 3],
        /// Actuator B lower ball-stud anchor in foot/hand frame `[m]`.
        lower_anchor_b: [f64; 3],
        /// Pushrod A neutral length `L0_a > 0` `[m]` where `x_a == 0`.
        neutral_length_a_m: f64,
        /// Pushrod B neutral length `L0_b > 0` `[m]` where `x_b == 0`.
        neutral_length_b_m: f64,
    },
}

impl DifferentialKinematics {
    /// Construct a validated [`Self::UniversalPushrodPair`] with unit axes and neutral
    /// lengths automatically computed at `q = [0, 0]`.
    pub fn universal_pushrod_from_neutral(
        axis1: [f64; 3],
        axis2: [f64; 3],
        upper_anchor_a: [f64; 3],
        lower_anchor_a: [f64; 3],
        upper_anchor_b: [f64; 3],
        lower_anchor_b: [f64; 3],
    ) -> Result<Self, ControlError> {
        let u1 = vec3_unit(axis1)?;
        let u2 = vec3_unit(axis2)?;
        for pts in [upper_anchor_a, lower_anchor_a, upper_anchor_b, lower_anchor_b] {
            if !pts.iter().all(|x| x.is_finite()) {
                return Err(ControlError::InvalidParameter {
                    what: "UniversalPushrodPair anchor coordinates must be finite",
                });
            }
        }
        let l0_a = vec3_norm(vec3_sub(lower_anchor_a, upper_anchor_a));
        let l0_b = vec3_norm(vec3_sub(lower_anchor_b, upper_anchor_b));
        let kin = Self::UniversalPushrodPair {
            axis1: u1,
            axis2: u2,
            upper_anchor_a,
            lower_anchor_a,
            upper_anchor_b,
            lower_anchor_b,
            neutral_length_a_m: l0_a,
            neutral_length_b_m: l0_b,
        };
        kin.validate()?;
        Ok(kin)
    }

    /// Validate kinematic parameters and verify non-singularity at `q = [0, 0]`.
    pub fn validate(&self) -> Result<(), ControlError> {
        match *self {
            Self::LinearCoupling { jac } => {
                if !jac.iter().flatten().all(|x| x.is_finite()) {
                    return Err(ControlError::InvalidParameter {
                        what: "DifferentialKinematics::LinearCoupling Jacobian must be finite",
                    });
                }
                let det_j = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
                if !(det_j.is_finite() && det_j.abs() > 1.0e-12) {
                    return Err(ControlError::InvalidParameter {
                        what: "DifferentialKinematics::LinearCoupling Jacobian must be nonsingular",
                    });
                }
                Ok(())
            }
            Self::UniversalPushrodPair {
                axis1,
                axis2,
                upper_anchor_a,
                lower_anchor_a,
                upper_anchor_b,
                lower_anchor_b,
                neutral_length_a_m,
                neutral_length_b_m,
            } => {
                let u1 = vec3_unit(axis1)?;
                let u2 = vec3_unit(axis2)?;
                if vec3_norm(vec3_cross(u1, u2)) <= 1.0e-6 {
                    return Err(ControlError::InvalidParameter {
                        what: "UniversalPushrodPair joint axes must not be collinear",
                    });
                }
                for pts in [upper_anchor_a, lower_anchor_a, upper_anchor_b, lower_anchor_b] {
                    if !pts.iter().all(|x| x.is_finite()) {
                        return Err(ControlError::InvalidParameter {
                            what: "UniversalPushrodPair anchors must be finite",
                        });
                    }
                }
                if !(neutral_length_a_m.is_finite()
                    && neutral_length_a_m > 1.0e-6
                    && neutral_length_b_m.is_finite()
                    && neutral_length_b_m > 1.0e-6)
                {
                    return Err(ControlError::InvalidParameter {
                        what: "UniversalPushrodPair neutral lengths must be finite and > 0",
                    });
                }
                let _ = self.eval([0.0, 0.0])?;
                Ok(())
            }
        }
    }

    /// Evaluate exact actuator strokes `x(q) = [x_a, x_b]` and analytical `2×2` kinematic
    /// Jacobian `J(q) = dx / dq` at joint angles `q = [q0, q1]`.
    pub fn eval(&self, q: [f64; 2]) -> Result<([f64; 2], [[f64; 2]; 2]), ControlError> {
        if !(q[0].is_finite() && q[1].is_finite()) {
            return Err(ControlError::InvalidSample {
                what: "DifferentialKinematics joint angles must be finite",
            });
        }
        match *self {
            Self::LinearCoupling { jac } => {
                let x = [
                    jac[0][0] * q[0] + jac[0][1] * q[1],
                    jac[1][0] * q[0] + jac[1][1] * q[1],
                ];
                let det_j = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
                if !(det_j.is_finite() && det_j.abs() > 1.0e-12) {
                    return Err(ControlError::NumericalRange {
                        what: "DifferentialKinematics::LinearCoupling Jacobian is singular",
                    });
                }
                Ok((x, jac))
            }
            Self::UniversalPushrodPair {
                axis1,
                axis2,
                upper_anchor_a,
                lower_anchor_a,
                upper_anchor_b,
                lower_anchor_b,
                neutral_length_a_m,
                neutral_length_b_m,
            } => {
                let u1 = vec3_unit(axis1)?;
                let u2 = vec3_unit(axis2)?;
                let u2_world = rodrigues_rotate(u1, q[0], u2);
                let eval_rod = |upper: [f64; 3],
                                lower: [f64; 3],
                                l0: f64|
                 -> Result<(f64, [f64; 2]), ControlError> {
                    let p_mid = rodrigues_rotate(u2, q[1], lower);
                    let p = rodrigues_rotate(u1, q[0], p_mid);
                    let d = vec3_sub(p, upper);
                    let len = vec3_norm(d);
                    if !(len.is_finite() && len > 1.0e-9) {
                        return Err(ControlError::NumericalRange {
                            what: "UniversalPushrodPair collapsed to zero rod length",
                        });
                    }
                    let d_hat = [d[0] / len, d[1] / len, d[2] / len];
                    let dp_dq0 = vec3_cross(u1, p);
                    let dp_dq1 = vec3_cross(u2_world, p);
                    Ok((len - l0, [vec3_dot(d_hat, dp_dq0), vec3_dot(d_hat, dp_dq1)]))
                };
                let (xa, ja) = eval_rod(upper_anchor_a, lower_anchor_a, neutral_length_a_m)?;
                let (xb, jb) = eval_rod(upper_anchor_b, lower_anchor_b, neutral_length_b_m)?;
                let jac = [ja, jb];
                let det_j = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
                if !(det_j.is_finite() && det_j.abs() > 1.0e-12) {
                    return Err(ControlError::NumericalRange {
                        what: "UniversalPushrodPair hit singular dead-center configuration",
                    });
                }
                Ok(([xa, xb], jac))
            }
        }
    }

    /// Evaluate exact finite-step endpoint strokes `(x_start, x_end)`, end-of-step Jacobian
    /// `j_end`, and the exact Gonzalez discrete-gradient Jacobian `j_dg` satisfying
    /// `j_dg * (q_end - q_start) == x_end - x_start` to machine precision (guaranteeing exact
    /// First-Law work transfer `(j_dg^T f) · dq == f · dx` across nonlinear 3D motion).
    pub fn eval_step(
        &self,
        q_start: [f64; 2],
        q_end: [f64; 2],
    ) -> Result<([f64; 2], [f64; 2], [[f64; 2]; 2], [[f64; 2]; 2]), ControlError> {
        let (x0, _) = self.eval(q_start)?;
        let (x1, j_end) = self.eval(q_end)?;
        let q_mid = [0.5 * (q_start[0] + q_end[0]), 0.5 * (q_start[1] + q_end[1])];
        let (_, j_mid) = self.eval(q_mid)?;
        let dq = [q_end[0] - q_start[0], q_end[1] - q_start[1]];
        let dq2 = dq[0] * dq[0] + dq[1] * dq[1];
        let j_dg = if dq2 > 1.0e-26 {
            let dx = [x1[0] - x0[0], x1[1] - x0[1]];
            let err0 = dx[0] - (j_mid[0][0] * dq[0] + j_mid[0][1] * dq[1]);
            let err1 = dx[1] - (j_mid[1][0] * dq[0] + j_mid[1][1] * dq[1]);
            let inv_dq2 = 1.0 / dq2;
            [
                [
                    j_mid[0][0] + err0 * dq[0] * inv_dq2,
                    j_mid[0][1] + err0 * dq[1] * inv_dq2,
                ],
                [
                    j_mid[1][0] + err1 * dq[0] * inv_dq2,
                    j_mid[1][1] + err1 * dq[1] * inv_dq2,
                ],
            ]
        } else {
            j_mid
        };
        let det_dg = j_dg[0][0] * j_dg[1][1] - j_dg[0][1] * j_dg[1][0];
        if !(det_dg.is_finite() && det_dg.abs() > 1.0e-12) {
            return Err(ControlError::NumericalRange {
                what: "DifferentialKinematics discrete-gradient Jacobian is singular",
            });
        }
        Ok((x0, x1, j_dg, j_end))
    }

    /// Solve static inverse-transpose allocation `J^T * f = tau_joint` for individual actuator
    /// force/torque demands `f = [f_a, f_b]`.
    pub fn allocate_actuator_efforts(
        jac: [[f64; 2]; 2],
        tau_joint: [f64; 2],
    ) -> Result<[f64; 2], ControlError> {
        if !(tau_joint[0].is_finite() && tau_joint[1].is_finite()) {
            return Err(ControlError::InvalidSample {
                what: "DifferentialDrivetrainCommand joint torques must be finite",
            });
        }
        let det_j = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
        if !(det_j.is_finite() && det_j.abs() > 1.0e-12) {
            return Err(ControlError::NumericalRange {
                what: "DifferentialKinematics Jacobian is singular during torque allocation",
            });
        }
        let inv_det = 1.0 / det_j;
        let f_a = (jac[1][1] * tau_joint[0] - jac[1][0] * tau_joint[1]) * inv_det;
        let f_b = (-jac[0][1] * tau_joint[0] + jac[0][0] * tau_joint[1]) * inv_det;
        if !(f_a.is_finite() && f_b.is_finite()) {
            return Err(ControlError::NumericalRange {
                what: "DifferentialKinematics allocated actuator efforts overflowed",
            });
        }
        Ok([f_a, f_b])
    }
}

/// Command mode for a coupled 2-DoF [`DifferentialDrivetrainPair`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DifferentialDrivetrainCommand {
    /// Desired 2-DoF generalized joint torques `[tau_0, tau_1]` `[N·m]`, statically allocated
    /// onto actuators A and B via `(J(q)^T)^{-1}` (exposing the true physical diamond torque
    /// envelope as individual motors saturate).
    JointTorques([f64; 2]),
    /// Joint-space 2-DoF PD + feedforward impedance control, allocated via `(J(q)^T)^{-1}`.
    JointPd {
        /// Desired joint positions `[q0, q1]` `[rad]`.
        target_q: [f64; 2],
        /// Desired joint velocities `[qd0, qd1]` `[rad/s]`.
        target_qd: [f64; 2],
        /// Joint-space proportional gains `[kp0, kp1]` `[N·m/rad]` (`>= 0`).
        kp: [f64; 2],
        /// Joint-space derivative gains `[kd0, kd1]` `[N·m·s/rad]` (`>= 0`).
        kd: [f64; 2],
        /// Feedforward joint torques `[ff0, ff1]` `[N·m]`.
        ff_torque: [f64; 2],
    },
    /// Independent per-actuator [`DrivetrainCommand`]s `[cmd_a, cmd_b]` (supports direct
    /// motor current/PD, torque-feedback impedance, freewheel, or asymmetric single-motor
    /// brake-hold fault simulation).
    ActuatorCommands([DrivetrainCommand; 2]),
}

impl DifferentialDrivetrainCommand {
    /// Validate finiteness and nonnegative PD gains.
    pub fn validate(&self) -> Result<(), ControlError> {
        match *self {
            Self::JointTorques(t) => {
                if !(t[0].is_finite() && t[1].is_finite()) {
                    return Err(ControlError::InvalidSample {
                        what: "DifferentialDrivetrainCommand::JointTorques must be finite",
                    });
                }
            }
            Self::JointPd {
                target_q,
                target_qd,
                kp,
                kd,
                ff_torque,
            } => {
                if !(target_q.iter().all(|x| x.is_finite())
                    && target_qd.iter().all(|x| x.is_finite())
                    && kp.iter().all(|x| x.is_finite() && *x >= 0.0)
                    && kd.iter().all(|x| x.is_finite() && *x >= 0.0)
                    && ff_torque.iter().all(|x| x.is_finite()))
                {
                    return Err(ControlError::InvalidSample {
                        what: "DifferentialDrivetrainCommand::JointPd requires finite values and kp, kd >= 0",
                    });
                }
            }
            Self::ActuatorCommands([ca, cb]) => {
                ca.validate()?;
                cb.validate()?;
            }
        }
        Ok(())
    }
}

/// Fixed-size, `Copy`, zero-allocation state of a coupled 2-DoF [`DifferentialDrivetrainPair`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DifferentialDrivetrainState {
    /// Electromechanical state of actuator A.
    pub actuator_a: DrivetrainState,
    /// Electromechanical state of actuator B.
    pub actuator_b: DrivetrainState,
}

/// Step telemetry and exact energy ledger for one [`DifferentialDrivetrainPair`] step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DifferentialDrivetrainReceipt {
    /// Substep-averaged generalized joint torques `[tau_0, tau_1]` `[N·m]` (`J_dg^T f_act`).
    pub output_torques_nm: [f64; 2],
    /// End-of-step instantaneous generalized joint torques `[tau_0, tau_1]` `[N·m]`.
    pub end_output_torques_nm: [f64; 2],
    /// End-of-step `2×2` kinematic Jacobian `J(q_end) = dx / dq`.
    pub jacobian: [[f64; 2]; 2],
    /// Symmetric PSD `2×2` output tangent stiffness matrix `J_dg^T diag(k_a, k_b) J_dg`.
    pub output_tangent_stiffness: [[f64; 2]; 2],
    /// Symmetric PSD `2×2` output tangent damping matrix `J_dg^T diag(d_a, d_b) J_dg`.
    pub output_tangent_damping: [[f64; 2]; 2],
    /// Full substep receipt of actuator A.
    pub actuator_a: DrivetrainStepReceipt,
    /// Full substep receipt of actuator B.
    pub actuator_b: DrivetrainStepReceipt,
    /// Total mechanical work delivered to the 2-DoF joint pair `[J]`
    /// (`tau_0 * qd_0 * dt + tau_1 * qd_1 * dt == W_out_a + W_out_b` to machine precision).
    pub output_mechanical_work_j: f64,
}

impl DifferentialDrivetrainReceipt {
    /// Total electrical input energy drawn by both actuators `[J]`.
    #[must_use]
    pub fn total_electrical_input_j(&self) -> f64 {
        self.actuator_a.electrical_input_j + self.actuator_b.electrical_input_j
    }

    /// Total physical electrical + mechanical dissipation across both actuators `[J]`.
    #[must_use]
    pub fn total_dissipated_j(&self) -> f64 {
        self.actuator_a.total_dissipated_j() + self.actuator_b.total_dissipated_j()
    }

    /// Total end-of-step mechanical + inductive stored energy across both actuators `[J]`.
    #[must_use]
    pub fn total_stored_j(&self) -> f64 {
        self.actuator_a.total_stored_j() + self.actuator_b.total_stored_j()
    }
}

/// Coupled 2-DoF parallel/differential electromechanical drivetrain composing two real
/// [`DrivetrainSpec`] actuators through [`DifferentialKinematics`].
///
/// Captures the true coupled diamond torque envelope, off-diagonal configuration-dependent
/// reflected rotor inertia `M_ref(q) = J(q)^T diag(J_ref_a, J_ref_b) J(q)`, single-motor
/// thermal/voltage/fault asymmetry, and exact First-Law energy closure (`< 1e-11 J`) for
/// real-world humanoid 2-DoF ankles, wrists, and waists (Tesla Optimus dual roller-screw
/// ankles/wrists, Unitree G1 twin-5020 parallel ankles/waist).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DifferentialDrivetrainPair {
    /// First actuator (must use [`LinkageKinematics::Direct`]; the coupling linkage is [`Self::kinematics`]).
    pub actuator_a: DrivetrainSpec,
    /// Second actuator (must use [`LinkageKinematics::Direct`]; the coupling linkage is [`Self::kinematics`]).
    pub actuator_b: DrivetrainSpec,
    /// 2-DoF parallel/differential kinematic transmission coupling `(q0, q1) -> (x_a, x_b)`.
    pub kinematics: DifferentialKinematics,
}

impl DifferentialDrivetrainPair {
    /// Validate both constituent [`DrivetrainSpec`]s and the 2-DoF [`DifferentialKinematics`].
    pub fn validate(&self) -> Result<(), ControlError> {
        self.actuator_a.validate()?;
        self.actuator_b.validate()?;
        if !matches!(self.actuator_a.transmission.linkage(), LinkageKinematics::Direct)
            || !matches!(self.actuator_b.transmission.linkage(), LinkageKinematics::Direct)
        {
            return Err(ControlError::InvalidParameter {
                what: "DifferentialDrivetrainPair constituent actuators must use LinkageKinematics::Direct",
            });
        }
        self.kinematics.validate()?;
        Ok(())
    }

    /// Validate a [`DifferentialDrivetrainState`] against both constituent actuators.
    pub fn validate_state(&self, state: &DifferentialDrivetrainState) -> Result<(), ControlError> {
        self.actuator_a.validate_state(&state.actuator_a)?;
        self.actuator_b.validate_state(&state.actuator_b)?;
        Ok(())
    }

    /// Construct a matched zero-deflection [`DifferentialDrivetrainState`] at joint state
    /// `(q_out, qd_out)`.
    pub fn initial_state(
        &self,
        q_out: [f64; 2],
        qd_out: [f64; 2],
    ) -> Result<DifferentialDrivetrainState, ControlError> {
        self.validate()?;
        if !(qd_out[0].is_finite() && qd_out[1].is_finite()) {
            return Err(ControlError::InvalidSample {
                what: "DifferentialDrivetrainPair initial velocities must be finite",
            });
        }
        let (x, jac) = self.kinematics.eval(q_out)?;
        let xd = [
            jac[0][0] * qd_out[0] + jac[0][1] * qd_out[1],
            jac[1][0] * qd_out[0] + jac[1][1] * qd_out[1],
        ];
        Ok(DifferentialDrivetrainState {
            actuator_a: self.actuator_a.initial_state(x[0], xd[0])?,
            actuator_b: self.actuator_b.initial_state(x[1], xd[1])?,
        })
    }

    /// Configuration-dependent `2×2` symmetric PSD reflected rotor inertia matrix
    /// `M_ref(q) = J(q)^T diag(J_ref_a, J_ref_b) J(q)` `[kg·m²]` on the coupled 2-DoF joint.
    pub fn reflected_inertia_matrix_at(
        &self,
        q_out: [f64; 2],
    ) -> Result<[[f64; 2]; 2], ControlError> {
        let (x, jac) = self.kinematics.eval(q_out)?;
        let j_a = self.actuator_a.reflected_inertia_at(x[0])?;
        let j_b = self.actuator_b.reflected_inertia_at(x[1])?;
        Ok(jt_diag_j(jac, j_a, j_b))
    }

    /// Advance both coupled actuators over `dt_s > 0` along joint motion `(q_out, qd_out)`
    /// using each motor's nominal bus voltage and ambient thermal sink.
    pub fn step(
        &self,
        state: &DifferentialDrivetrainState,
        command: DifferentialDrivetrainCommand,
        q_out: [f64; 2],
        qd_out: [f64; 2],
        dt_s: f64,
    ) -> Result<(DifferentialDrivetrainState, DifferentialDrivetrainReceipt), ControlError> {
        self.step_with_bus_sink_and_throttle(state, command, q_out, qd_out, dt_s, None, None, 1.0)
    }

    /// Advance both coupled actuators over `dt_s > 0` with optional shared DC bus voltage
    /// override, external thermal sink temperature, and BMS brownout motoring throttle in `[0, 1]`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_bus_sink_and_throttle(
        &self,
        state: &DifferentialDrivetrainState,
        command: DifferentialDrivetrainCommand,
        q_out: [f64; 2],
        qd_out: [f64; 2],
        dt_s: f64,
        v_bus_override: Option<f64>,
        t_sink_override: Option<f64>,
        motoring_throttle: f64,
    ) -> Result<(DifferentialDrivetrainState, DifferentialDrivetrainReceipt), ControlError> {
        self.validate()?;
        self.validate_state(state)?;
        command.validate()?;
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(ControlError::InvalidSample {
                what: "DifferentialDrivetrainPair dt_s must be finite and > 0",
            });
        }
        if !(q_out[0].is_finite()
            && q_out[1].is_finite()
            && qd_out[0].is_finite()
            && qd_out[1].is_finite())
        {
            return Err(ControlError::InvalidSample {
                what: "DifferentialDrivetrainPair joint kinematics must be finite",
            });
        }
        let q_end = [q_out[0] + dt_s * qd_out[0], q_out[1] + dt_s * qd_out[1]];
        let (x0, x1, j_dg, j_end) = self.kinematics.eval_step(q_out, q_end)?;
        let xd = [(x1[0] - x0[0]) / dt_s, (x1[1] - x0[1]) / dt_s];
        let [cmd_a, cmd_b] = match command {
            DifferentialDrivetrainCommand::JointTorques(tau_des) => {
                let f = DifferentialKinematics::allocate_actuator_efforts(j_dg, tau_des)?;
                [
                    DrivetrainCommand::JointTorque(f[0]),
                    DrivetrainCommand::JointTorque(f[1]),
                ]
            }
            DifferentialDrivetrainCommand::JointPd {
                target_q,
                target_qd,
                kp,
                kd,
                ff_torque,
            } => {
                let q_mid = [0.5 * (q_out[0] + q_end[0]), 0.5 * (q_out[1] + q_end[1])];
                let tau_des = [
                    kp[0] * (target_q[0] - q_mid[0])
                        + kd[0] * (target_qd[0] - qd_out[0])
                        + ff_torque[0],
                    kp[1] * (target_q[1] - q_mid[1])
                        + kd[1] * (target_qd[1] - qd_out[1])
                        + ff_torque[1],
                ];
                let f = DifferentialKinematics::allocate_actuator_efforts(j_dg, tau_des)?;
                [
                    DrivetrainCommand::JointTorque(f[0]),
                    DrivetrainCommand::JointTorque(f[1]),
                ]
            }
            DifferentialDrivetrainCommand::ActuatorCommands(cmds) => cmds,
        };

        let (next_a, rec_a) = self.actuator_a.step_with_bus_sink_and_throttle(
            &state.actuator_a,
            cmd_a,
            x0[0],
            xd[0],
            dt_s,
            v_bus_override,
            t_sink_override,
            motoring_throttle,
        )?;
        let (next_b, rec_b) = self.actuator_b.step_with_bus_sink_and_throttle(
            &state.actuator_b,
            cmd_b,
            x0[1],
            xd[1],
            dt_s,
            v_bus_override,
            t_sink_override,
            motoring_throttle,
        )?;

        let output_torques_nm = [
            j_dg[0][0] * rec_a.output_torque_nm + j_dg[1][0] * rec_b.output_torque_nm,
            j_dg[0][1] * rec_a.output_torque_nm + j_dg[1][1] * rec_b.output_torque_nm,
        ];
        let end_output_torques_nm = [
            j_end[0][0] * rec_a.end_output_torque_nm + j_end[1][0] * rec_b.end_output_torque_nm,
            j_end[0][1] * rec_a.end_output_torque_nm + j_end[1][1] * rec_b.end_output_torque_nm,
        ];
        let output_tangent_stiffness = jt_diag_j(
            j_dg,
            rec_a.output_tangent_stiffness,
            rec_b.output_tangent_stiffness,
        );
        let output_tangent_damping = jt_diag_j(
            j_dg,
            rec_a.output_tangent_damping,
            rec_b.output_tangent_damping,
        );
        let output_mechanical_work_j =
            (output_torques_nm[0] * qd_out[0] + output_torques_nm[1] * qd_out[1]) * dt_s;

        Ok((
            DifferentialDrivetrainState {
                actuator_a: next_a,
                actuator_b: next_b,
            },
            DifferentialDrivetrainReceipt {
                output_torques_nm,
                end_output_torques_nm,
                jacobian: j_end,
                output_tangent_stiffness,
                output_tangent_damping,
                actuator_a: rec_a,
                actuator_b: rec_b,
                output_mechanical_work_j,
            },
        ))
    }

    /// Canonical names of every coupled 2-DoF actuator preset in [`Self::from_preset_name`].
    pub const PRESET_NAMES: [&'static str; 4] = [
        "optimus_linear_ankle_pair",
        "optimus_linear_wrist_pair",
        "unitree_g1_parallel_ankle",
        "unitree_g1_parallel_waist",
    ];

    /// Look up a canonical coupled 2-DoF actuator preset by name (case-insensitive).
    #[must_use]
    pub fn from_preset_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "optimus_linear_ankle_pair" | "optimus_ankle_pair" => {
                Some(Self::optimus_linear_ankle_pair())
            }
            "optimus_linear_wrist_pair" | "optimus_wrist_pair" => {
                Some(Self::optimus_linear_wrist_pair())
            }
            "unitree_g1_parallel_ankle" | "g1_parallel_ankle" => {
                Some(Self::unitree_g1_parallel_ankle_pair())
            }
            "unitree_g1_parallel_waist" | "g1_parallel_waist" => {
                Some(Self::unitree_g1_parallel_waist_pair())
            }
            _ => None,
        }
    }

    /// Representative Tesla Optimus dual inverted planetary roller-screw 2-DoF ankle
    /// `(ankle_pitch, ankle_roll)`: two direct `2.2 kN` roller screws driving a 3D
    /// universal-joint shin-to-foot pushrod pair (`55 mm` pitch lever arm -> `~242 N·m` peak
    /// pure pitch, `36 mm` lateral lever arm -> `~158 N·m` peak pure roll, true nonlinear 3D
    /// Jacobian and coupled diamond torque envelope).
    #[must_use]
    pub fn optimus_linear_ankle_pair() -> Self {
        let mut screw = DrivetrainSpec::optimus_linear_ankle_roller_screw_class();
        if let TransmissionKind::RollerOrBallScrew { ref mut linkage, .. } = screw.transmission {
            *linkage = LinkageKinematics::Direct;
        }
        let kinematics = DifferentialKinematics::universal_pushrod_from_neutral(
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [-0.045, 0.036, 0.24],
            [-0.055, 0.036, 0.0],
            [-0.045, -0.036, 0.24],
            [-0.055, -0.036, 0.0],
        )
        .expect("static Optimus ankle pushrod geometry is valid");
        Self {
            actuator_a: screw,
            actuator_b: screw,
            kinematics,
        }
    }

    /// Representative Tesla Optimus–class dual 500 N forearm planetary roller-screw 2-DoF wrist
    /// `(wrist_pitch, wrist_yaw)`: two compact direct forearm roller screws (`lead = 1.0 mm/rev`,
    /// `d_m = 6 mm`, rolling thread `mu = 0.010` -> ~84.1%/81.2% forward/backdrive efficiency,
    /// `500 N` peak force each) driving a 3D universal-joint forearm-to-palm pushrod pair
    /// (`26 mm` pitch / `20 mm` yaw lever arms, `160 mm` forearm pushrods -> `~26 N·m` pure
    /// pitch, `~20 N·m` pure yaw, true coupled diamond torque envelope).
    ///
    /// Note: Tesla publishes the `500 N` forearm linear actuator force class; internal motor,
    /// screw, and pushrod dimensions below are representative engineering assumptions for that
    /// class.
    #[must_use]
    pub fn optimus_linear_wrist_pair() -> Self {
        let screw = DrivetrainSpec {
            motor: PmsmMotorParams {
                rotor_inertia_kg_m2: 4.5e-6,
                torque_constant_nm_per_a: 0.024,
                back_emf_v_s_per_rad: 0.024,
                phase_resistance_ohm: 0.95,
                q_inductance_h: 1.4e-4,
                d_inductance_h: 0.0,
                pole_pairs: 10.0,
                bus_voltage_v: 52.0,
                peak_current_a: 6.0,
                continuous_current_a: 2.4,
                magnetic_saturation_current_a: 12.0,
                current_loop_bandwidth_hz: 2_000.0,
                max_field_weakening_current_a: 0.0,
                iron_loss_nm: 0.002,
                eddy_loss_nms_rad: 3.0e-6,
                cogging: [
                    CoggingHarmonic {
                        order: 20.0,
                        amplitude_nm: 0.0015,
                        phase_rad: 0.0,
                    },
                    CoggingHarmonic::default(),
                ],
                cogging_count: 1,
                copper_alpha_per_k: COPPER_ALPHA_PER_K,
                magnet_alpha_per_k: NDFEB_MAGNET_ALPHA_PER_K,
                t_ref_k: KELVIN_AT_20C,
                r_th_k_per_w: 4.2,
                c_th_j_per_k: 32.0,
                t_amb_k: KELVIN_AT_25C,
                t_derate_start_k: 373.15,
                t_shutdown_k: 413.15,
                gear_heat_fraction: 0.40,
            },
            friction: MotorFrictionParams {
                coulomb_nm: 0.004,
                static_nm: 0.006,
                stribeck_vel_rad_s: 5.0,
                viscous_nms_rad: 1.2e-5,
                grease_temp_beta_per_k: 0.014,
                t_ref_k: KELVIN_AT_25C,
            },
            transmission: TransmissionKind::RollerOrBallScrew {
                lead_m_per_rev: 0.0010,
                pitch_diameter_m: 0.006,
                thread_friction_mu: 0.010,
                preload_force_n: 20.0,
                axial_stiffness_n_per_m: 3.5e6,
                axial_damping_ns_per_m: 550.0,
                axial_backlash_half_m: 0.0,
                linkage: LinkageKinematics::Direct,
                peak_force_n: Some(500.0),
            },
            holding_brake_torque_nm: 0.12,
            motor_encoder_bits: 0,
            output_encoder_bits: 0,
            max_substeps: DEFAULT_MAX_DRIVETRAIN_SUBSTEPS,
        };
        let kinematics = DifferentialKinematics::universal_pushrod_from_neutral(
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-0.16, 0.020, 0.026],
            [0.0, 0.020, 0.026],
            [-0.16, -0.020, 0.026],
            [0.0, -0.020, 0.026],
        )
        .expect("static Optimus wrist pushrod geometry is valid");
        Self {
            actuator_a: screw,
            actuator_b: screw,
            kinematics,
        }
    }

    /// Unitree G1 2-DoF parallel closed-chain ankle `(ankle_pitch, ankle_roll)` driven by
    /// two published [`DrivetrainSpec::unitree_g1_5020_class`] actuators coupled with
    /// `J = [[1, 1], [1, -1]]`: reproduces the published `50 N·m` peak pure pitch/roll effort,
    /// `2 * 0.003609725 = 0.00721945 kg·m²` reflected inertia along each pure axis, and the
    /// exact physical `|tau_pitch| + |tau_roll| <= 50 N·m` coupled diamond torque limit.
    #[must_use]
    pub fn unitree_g1_parallel_ankle_pair() -> Self {
        let motor = DrivetrainSpec::unitree_g1_5020_class();
        Self {
            actuator_a: motor,
            actuator_b: motor,
            kinematics: DifferentialKinematics::LinearCoupling {
                jac: [[1.0, 1.0], [1.0, -1.0]],
            },
        }
    }

    /// Unitree G1 2-DoF parallel closed-chain waist `(waist_roll, waist_pitch)` driven by
    /// two published [`DrivetrainSpec::unitree_g1_5020_class`] actuators coupled with
    /// `J = [[1, 1], [1, -1]]` (`50 N·m` pure roll/pitch, `0.00721945 kg·m²` reflected inertia,
    /// exact coupled diamond torque envelope).
    #[must_use]
    pub fn unitree_g1_parallel_waist_pair() -> Self {
        let motor = DrivetrainSpec::unitree_g1_5020_class();
        Self {
            actuator_a: motor,
            actuator_b: motor,
            kinematics: DifferentialKinematics::LinearCoupling {
                jac: [[1.0, 1.0], [1.0, -1.0]],
            },
        }
    }
}

/// Dynamic state of [`DifferentialDrivetrainComponent`] carrying both internal drivetrain states
/// and the two coupled output joint angles `[q0, q1]` `[rad]`.
#[cfg(feature = "component")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DifferentialDrivetrainComponentState {
    /// Internal rotor, current, Dahl hysteresis, and winding thermal states of both actuators.
    pub pair_state: DifferentialDrivetrainState,
    /// Coupled 2-DoF output joint coordinates `[q0, q1]` `[rad]`.
    pub output_pos: [f64; 2],
}

/// Frozen `Component` v1 bond-graph adapter wrapping a 2-DoF [`DifferentialDrivetrainPair`].
///
/// Exposes five ports in strict power-inward `fs-system` junction convention:
/// - `electrical` (`EffortIn`, `ElectricalVoltageCurrent`): input `V_bus > 0` [V], output `i_bus` [A]
/// - `joint_a` (`FlowIn`, `RotationalTorqueAngularVelocity`): input `-omega_0` [rad/s], output `+tau_0` [N·m]
/// - `joint_b` (`FlowIn`, `RotationalTorqueAngularVelocity`): input `-omega_1` [rad/s], output `+tau_1` [N·m]
/// - `heat` (`EffortIn`, `Heat`): input `T_sink > 0` [K], output `Q_in` [W] (`<= 0` rejects heat)
/// - `command` (`SignalIn`, width 2): `[cmd_0, cmd_1]` interpreted per [`DrivetrainComponentMode`]
#[cfg(feature = "component")]
#[derive(Clone, Debug)]
pub struct DifferentialDrivetrainComponent {
    pair: DifferentialDrivetrainPair,
    mode: DrivetrainComponentMode,
    ports: Vec<PortSpec>,
}

#[cfg(feature = "component")]
impl DifferentialDrivetrainComponent {
    /// Admit a validated [`DifferentialDrivetrainPair`] onto the `fs-ports` Component v1 contract.
    pub fn new(
        pair: DifferentialDrivetrainPair,
        mode: DrivetrainComponentMode,
    ) -> Result<Self, ControlError> {
        pair.validate()?;
        let ports = vec![
            PortSpec::power(
                StableId::new("electrical").expect("static port id"),
                PortKind::ElectricalVoltageCurrent,
                PortRole::EffortIn,
                NonZeroUsize::MIN,
            )
            .expect("valid power port"),
            PortSpec::power(
                StableId::new("joint_a").expect("static port id"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::FlowIn,
                NonZeroUsize::MIN,
            )
            .expect("valid power port"),
            PortSpec::power(
                StableId::new("joint_b").expect("static port id"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::FlowIn,
                NonZeroUsize::MIN,
            )
            .expect("valid power port"),
            PortSpec::heat(
                StableId::new("heat").expect("static port id"),
                PortRole::EffortIn,
            )
            .expect("valid heat port"),
            PortSpec::signal_in(
                StableId::new("command").expect("static port id"),
                NonZeroUsize::new(2).expect("2 is non-zero"),
            ),
        ];
        Ok(Self { pair, mode, ports })
    }

    /// Borrow the underlying [`DifferentialDrivetrainPair`].
    #[must_use]
    pub const fn pair(&self) -> &DifferentialDrivetrainPair {
        &self.pair
    }

    /// Configured command signal interpretation.
    #[must_use]
    pub const fn mode(&self) -> DrivetrainComponentMode {
        self.mode
    }

    /// Construct a matched zero-deflection [`DifferentialDrivetrainComponentState`].
    pub fn initial_state(
        &self,
        q_out: [f64; 2],
        qd_out: [f64; 2],
    ) -> Result<DifferentialDrivetrainComponentState, ControlError> {
        Ok(DifferentialDrivetrainComponentState {
            pair_state: self.pair.initial_state(q_out, qd_out)?,
            output_pos: q_out,
        })
    }

    fn stored_energy_single(
        spec: &DrivetrainSpec,
        st: &DrivetrainState,
        x_pos: f64,
    ) -> Result<f64, ControlError> {
        let ev = spec.evaluate_output(st, x_pos, 0.0)?;
        let ke = 0.5 * spec.motor.rotor_inertia_kg_m2 * st.motor_vel_rad_s * st.motor_vel_rad_s;
        let u_cog = spec.motor.cogging_potential_j(st.motor_pos_rad);
        let u_ind = if spec.motor.current_loop_bandwidth_hz > 0.0 && spec.motor.q_inductance_h > 0.0
        {
            0.5 * spec.motor.q_inductance_h * st.motor_current_a * st.motor_current_a
        } else {
            0.0
        };
        let u_th = if spec.motor.r_th_k_per_w > 0.0 {
            spec.motor.c_th_j_per_k * st.winding_temp_k
        } else {
            0.0
        };
        Ok(ke + u_cog + ev.elastic_stored_j + ev.hysteresis_stored_j + u_ind + u_th)
    }

    fn eval_outputs(
        &self,
        old: &DifferentialDrivetrainComponentState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<([f64; 4], DifferentialDrivetrainComponentState, f64), ControlError> {
        if inputs.len() != 6 || inputs.iter().any(|x| !x.is_finite()) {
            return Err(ControlError::InvalidSample {
                what: "DifferentialDrivetrainComponent expects 6 finite inputs [V_bus, -w0, -w1, T_sink, cmd0, cmd1]",
            });
        }
        let v_bus = inputs[0];
        let qd = [-inputs[1], -inputs[2]];
        let t_sink = inputs[3];
        if v_bus <= 0.0 || t_sink <= 0.0 {
            return Err(ControlError::InvalidSample {
                what: "DifferentialDrivetrainComponent requires V_bus > 0 and T_sink > 0",
            });
        }
        let cmd = match self.mode {
            DrivetrainComponentMode::JointTorque => {
                DifferentialDrivetrainCommand::JointTorques([inputs[4], inputs[5]])
            }
            DrivetrainComponentMode::MotorTorqueNm => {
                DifferentialDrivetrainCommand::ActuatorCommands([
                    DrivetrainCommand::MotorTorqueNm(inputs[4]),
                    DrivetrainCommand::MotorTorqueNm(inputs[5]),
                ])
            }
            DrivetrainComponentMode::MotorCurrentA => {
                DifferentialDrivetrainCommand::ActuatorCommands([
                    DrivetrainCommand::MotorCurrentA(inputs[4]),
                    DrivetrainCommand::MotorCurrentA(inputs[5]),
                ])
            }
        };
        let (next_pair, rec) = self.pair.step_with_bus_sink_and_throttle(
            &old.pair_state,
            cmd,
            old.output_pos,
            qd,
            dt_s,
            Some(v_bus),
            Some(t_sink),
            1.0,
        )?;
        let next_state = DifferentialDrivetrainComponentState {
            pair_state: next_pair,
            output_pos: [
                old.output_pos[0] + dt_s * qd[0],
                old.output_pos[1] + dt_s * qd[1],
            ],
        };
        let i_bus = rec.total_electrical_input_j() / (dt_s * v_bus);
        let dissipated_j = rec.total_dissipated_j().max(0.0);
        let du_th_a = if self.pair.actuator_a.motor.r_th_k_per_w > 0.0 {
            self.pair.actuator_a.motor.c_th_j_per_k * rec.actuator_a.delta_temp_k
        } else {
            0.0
        };
        let du_th_b = if self.pair.actuator_b.motor.r_th_k_per_w > 0.0 {
            self.pair.actuator_b.motor.c_th_j_per_k * rec.actuator_b.delta_temp_k
        } else {
            0.0
        };
        let q_in_w = (du_th_a + du_th_b - dissipated_j) / dt_s;
        Ok((
            [
                i_bus,
                rec.output_torques_nm[0],
                rec.output_torques_nm[1],
                q_in_w,
            ],
            next_state,
            dissipated_j,
        ))
    }

    fn port_jacobian(
        &self,
        old: &DifferentialDrivetrainComponentState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<[[f64; 6]; 4], ControlError> {
        let (b, _, _) = self.eval_outputs(old, dt_s, inputs)?;
        let mut jac = [[0.0_f64; 6]; 4];
        let mut plus = [
            inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5],
        ];
        let mut minus = plus;
        for col in 0..6 {
            let base = inputs[col];
            let mut eps = 1.0e-7 * (1.0 + base.abs());
            if (col == 0 || col == 3) && eps >= 0.5 * base {
                eps = 0.25 * base;
            }
            plus[col] = base + eps;
            minus[col] = base - eps;
            let d = match (
                self.eval_outputs(old, dt_s, &plus),
                self.eval_outputs(old, dt_s, &minus),
            ) {
                (Ok((p, _, _)), Ok((m, _, _))) => {
                    let inv = 0.5 / eps;
                    [
                        (p[0] - m[0]) * inv,
                        (p[1] - m[1]) * inv,
                        (p[2] - m[2]) * inv,
                        (p[3] - m[3]) * inv,
                    ]
                }
                (Ok((p, _, _)), Err(_)) => {
                    let inv = 1.0 / eps;
                    [
                        (p[0] - b[0]) * inv,
                        (p[1] - b[1]) * inv,
                        (p[2] - b[2]) * inv,
                        (p[3] - b[3]) * inv,
                    ]
                }
                (Err(_), Ok((m, _, _))) => {
                    let inv = 1.0 / eps;
                    [
                        (b[0] - m[0]) * inv,
                        (b[1] - m[1]) * inv,
                        (b[2] - m[2]) * inv,
                        (b[3] - m[3]) * inv,
                    ]
                }
                (Err(e), Err(_)) => return Err(e),
            };
            for row in 0..4 {
                jac[row][col] = d[row];
            }
            plus[col] = base;
            minus[col] = base;
        }
        Ok(jac)
    }
}

#[cfg(feature = "component")]
impl Component for DifferentialDrivetrainComponent {
    type State = DifferentialDrivetrainComponentState;
    type Error = ControlError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-control::drivetrain::DifferentialDrivetrainComponent",
        state_family: "differential-electromechanical-drivetrain",
        schema_grammar: "fixed 12-scalar state [actuator_a(5), actuator_b(5), output_pos(2)]",
        codec_grammar: "12 IEEE-754 f64 bit patterns (-0.0 normalized to +0.0) with finiteness and winding_temp_k > 0 check on decode",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(
        &self,
        state: &DifferentialDrivetrainComponentState,
    ) -> Result<f64, ControlError> {
        self.pair.validate_state(&state.pair_state)?;
        let (x, _) = self.pair.kinematics.eval(state.output_pos)?;
        let ea = Self::stored_energy_single(&self.pair.actuator_a, &state.pair_state.actuator_a, x[0])?;
        let eb = Self::stored_energy_single(&self.pair.actuator_b, &state.pair_state.actuator_b, x[1])?;
        let total = ea + eb;
        if !total.is_finite() {
            return Err(ControlError::NumericalRange {
                what: "DifferentialDrivetrainComponent stored energy is non-finite",
            });
        }
        Ok(total)
    }

    fn propose(
        &self,
        old: &DifferentialDrivetrainComponentState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut DifferentialDrivetrainComponentState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ControlError> {
        cx.checkpoint().map_err(|_| ControlError::Cancelled)?;
        if inputs.len() != 6 || outputs.len() != 4 {
            return Err(ControlError::InvalidSample {
                what: "DifferentialDrivetrainComponent expects 6 inputs and 4 outputs",
            });
        }
        let (out, next_state, dissipated_j) = self.eval_outputs(old, dt_s, inputs)?;
        let e_old = self.stored_energy_j(old)?;
        let e_new = self.stored_energy_j(&next_state)?;
        let stored_change_j = e_new - e_old;

        let e_elec = dt_s * (inputs[0] * out[0]);
        let e_ja = dt_s * (inputs[1] * out[1]);
        let e_jb = dt_s * (inputs[2] * out[2]);
        let e_heat = dt_s * out[3];
        let wire_energy_in_j = e_elec + e_ja + e_jb + e_heat;
        let numerical_loss_j = wire_energy_in_j - stored_change_j;
        let entropy_generated_j_per_k = (dissipated_j / inputs[3]).max(0.0);
        if !(out.iter().all(|x| x.is_finite())
            && numerical_loss_j.is_finite()
            && entropy_generated_j_per_k.is_finite())
        {
            return Err(ControlError::NumericalRange {
                what: "DifferentialDrivetrainComponent output or receipt is non-finite",
            });
        }
        let scale = (wire_energy_in_j.abs()
            + e_elec.abs()
            + e_ja.abs()
            + e_jb.abs()
            + e_heat.abs()
            + stored_change_j.abs()
            + dissipated_j.abs()
            + numerical_loss_j.abs())
        .max(1.0);
        let energy_tolerance_j = 64.0 * f64::EPSILON * scale;

        cx.checkpoint().map_err(|_| ControlError::Cancelled)?;
        *new = next_state;
        outputs.copy_from_slice(&out);
        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j,
            numerical_loss_j,
            entropy_generated_j_per_k,
            energy_tolerance_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }

    fn encode_state(
        &self,
        state: &DifferentialDrivetrainComponentState,
        words: &mut Vec<u64>,
    ) -> bool {
        if self.pair.validate_state(&state.pair_state).is_err()
            || self.pair.kinematics.eval(state.output_pos).is_err()
        {
            return false;
        }
        let a = &state.pair_state.actuator_a;
        let b = &state.pair_state.actuator_b;
        words.extend([
            canon_zero(a.motor_pos_rad).to_bits(),
            canon_zero(a.motor_vel_rad_s).to_bits(),
            canon_zero(a.motor_current_a).to_bits(),
            canon_zero(a.hysteresis_z).to_bits(),
            canon_zero(a.winding_temp_k).to_bits(),
            canon_zero(b.motor_pos_rad).to_bits(),
            canon_zero(b.motor_vel_rad_s).to_bits(),
            canon_zero(b.motor_current_a).to_bits(),
            canon_zero(b.hysteresis_z).to_bits(),
            canon_zero(b.winding_temp_k).to_bits(),
            canon_zero(state.output_pos[0]).to_bits(),
            canon_zero(state.output_pos[1]).to_bits(),
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<DifferentialDrivetrainComponentState> {
        if words.len() != 12 {
            return None;
        }
        let st = DifferentialDrivetrainComponentState {
            pair_state: DifferentialDrivetrainState {
                actuator_a: DrivetrainState {
                    motor_pos_rad: f64::from_bits(words[0]),
                    motor_vel_rad_s: f64::from_bits(words[1]),
                    motor_current_a: f64::from_bits(words[2]),
                    hysteresis_z: f64::from_bits(words[3]),
                    winding_temp_k: f64::from_bits(words[4]),
                },
                actuator_b: DrivetrainState {
                    motor_pos_rad: f64::from_bits(words[5]),
                    motor_vel_rad_s: f64::from_bits(words[6]),
                    motor_current_a: f64::from_bits(words[7]),
                    hysteresis_z: f64::from_bits(words[8]),
                    winding_temp_k: f64::from_bits(words[9]),
                },
            },
            output_pos: [f64::from_bits(words[10]), f64::from_bits(words[11])],
        };
        if self.pair.validate_state(&st.pair_state).is_err()
            || self.pair.kinematics.eval(st.output_pos).is_err()
        {
            return None;
        }
        Some(st)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(self.mode.code());
        push_drivetrain_spec_words(words, &self.pair.actuator_a);
        push_drivetrain_spec_words(words, &self.pair.actuator_b);
        match self.pair.kinematics {
            DifferentialKinematics::LinearCoupling { jac } => {
                words.push(0);
                words.extend([
                    canon_zero(jac[0][0]).to_bits(),
                    canon_zero(jac[0][1]).to_bits(),
                    canon_zero(jac[1][0]).to_bits(),
                    canon_zero(jac[1][1]).to_bits(),
                ]);
            }
            DifferentialKinematics::UniversalPushrodPair {
                axis1,
                axis2,
                upper_anchor_a,
                lower_anchor_a,
                upper_anchor_b,
                lower_anchor_b,
                neutral_length_a_m,
                neutral_length_b_m,
            } => {
                words.push(1);
                for v in [
                    axis1,
                    axis2,
                    upper_anchor_a,
                    lower_anchor_a,
                    upper_anchor_b,
                    lower_anchor_b,
                ] {
                    words.extend([
                        canon_zero(v[0]).to_bits(),
                        canon_zero(v[1]).to_bits(),
                        canon_zero(v[2]).to_bits(),
                    ]);
                }
                words.push(canon_zero(neutral_length_a_m).to_bits());
                words.push(canon_zero(neutral_length_b_m).to_bits());
            }
        }
    }
}

#[cfg(feature = "component")]
impl PortTangent for DifferentialDrivetrainComponent {
    fn jvp(
        &self,
        old: &DifferentialDrivetrainComponentState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ControlError> {
        cx.checkpoint().map_err(|_| ControlError::Cancelled)?;
        if d_inputs.len() != 6 || d_outputs.len() != 4 || d_inputs.iter().any(|x| !x.is_finite()) {
            return Err(ControlError::InvalidSample {
                what: "DifferentialDrivetrainComponent::jvp expects 6 finite d_inputs and 4 d_outputs",
            });
        }
        let jac = self.port_jacobian(old, dt_s, inputs)?;
        for (row, out) in d_outputs.iter_mut().enumerate() {
            let mut acc = 0.0;
            for col in 0..6 {
                acc += jac[row][col] * d_inputs[col];
            }
            *out = acc;
        }
        Ok(())
    }

    fn vjp(
        &self,
        old: &DifferentialDrivetrainComponentState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ControlError> {
        cx.checkpoint().map_err(|_| ControlError::Cancelled)?;
        if bar_outputs.len() != 4
            || bar_inputs.len() != 6
            || bar_outputs.iter().any(|x| !x.is_finite())
        {
            return Err(ControlError::InvalidSample {
                what: "DifferentialDrivetrainComponent::vjp expects 4 finite bar_outputs and 6 bar_inputs",
            });
        }
        let jac = self.port_jacobian(old, dt_s, inputs)?;
        for (col, bi) in bar_inputs.iter_mut().enumerate() {
            let mut acc = 0.0;
            for row in 0..4 {
                acc += jac[row][col] * bar_outputs[row];
            }
            *bi = acc;
        }
        Ok(())
    }
}
