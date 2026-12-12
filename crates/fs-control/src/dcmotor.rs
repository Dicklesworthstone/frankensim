//! 5-state lumped thermal DC motor model with datasheet parameterization,
//! exact-ZOH LuGre friction, exact-exponential electrical & thermal integration,
//! post-clamp cogging & LuGre mechanical torque, exact analytical derivatives,
//! and optional frozen `Component` v1 bond-graph adapter exposing `Heat`,
//! `ElectricalVoltageCurrent`, and `RotationalTorqueAngularVelocity` ports
//! (bead `frankensim-mujoco-robotics-k6d9k.23`).
//!
//! # Canonical Optional State Slots
//!
//! Mirroring MuJoCo 4.1.1's `mjDYN_DCMOTOR`, active slots are packed densely in
//! fixed canonical order (see [`DcMotorSlots`]):
//!
//! 1. `slew` (`controller.slew_max > 0`): slew-rate-limited command memory.
//! 2. `integral` (`controller.ki > 0`, `TorquePid` mode): anti-windup error integral `x_I`.
//! 3. `temperature` (`thermal.r_th_k_per_w > 0`): winding absolute temperature `T` [K].
//! 4. `bristle` (`lugre.sigma0 > 0`): LuGre bristle deflection `z` [rad].
//! 5. `current` (`tau_e_s > 0`): winding current `i` [A].
//!
//! # First-Law & Passivity Closure
//!
//! Under `#[cfg(feature = "component")]`, [`DcMotorComponent`] includes:
//! - inductor magnetic energy `0.5 * L * i²` (`L = tau_e_s * r0_ohm`),
//! - **LuGre bristle elastic energy `0.5 * sigma0 * z²`** (preventing negative
//!   `dissipated_j` during micro-reversal elastic unloading), and
//! - internal lumped thermal energy `C_th * T` when self-hosted (`r_th_k_per_w > 0`),
//!
//! inside `stored_energy_j`. Under torque/current saturation (`tau_max`),
//! electrical power balance uses the actual clamped current `i = tau_em / K`,
//! physical dissipation `dissipated_j` is strictly non-negative, and discrete
//! ZOH/clamping residuals are booked honestly into `Receipt::numerical_loss_j`.
//!
//! # Safety & Determinism
//!
//! - `#![forbid(unsafe_code)]`.
//! - Zero `.mul_add` / FMA; all transcendentals route through `fs_math::det`.
//! - Zero `HashMap` / `HashSet` / `RefCell`; zero warm heap allocations in `step`,
//!   `derivatives`, `propose`, `jvp`, and `vjp`.

#![forbid(unsafe_code)]

use fs_math::det;

use crate::ControlError;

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

/// Maximum number of optional state slots (`slew, integral, temperature, bristle, current`).
pub const MAX_DCMOTOR_SLOTS: usize = 5;

/// Floor on the Stribeck curve `g(v)` preventing division by zero (matching MuJoCo `mjMINVAL`).
pub const MIN_STRIBECK_FORCE: f64 = 1.0e-15;

/// Standard reference temperature 20 °C in Kelvin.
pub const KELVIN_AT_20C: f64 = 293.15;

/// Standard ambient temperature 25 °C in Kelvin.
pub const KELVIN_AT_25C: f64 = 298.15;

/// Standard copper winding resistance temperature coefficient at 20 °C [1/K].
pub const COPPER_ALPHA_PER_K: f64 = 0.00393;

/// Canonical compact index map for the up-to-5 optional DC motor state slots
/// (`[slew, integral, temperature, bristle, current]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DcMotorSlots {
    /// Slot index for slew-rate-limited command memory, if `slew_max > 0`.
    pub slew: Option<usize>,
    /// Slot index for PID integral error `x_I`, if `ki > 0`.
    pub integral: Option<usize>,
    /// Slot index for internal winding temperature `T` [K], if `r_th_k_per_w > 0`.
    pub temperature: Option<usize>,
    /// Slot index for LuGre bristle deflection `z` [rad], if `sigma0 > 0`.
    pub bristle: Option<usize>,
    /// Slot index for winding current `i` [A], if `tau_e_s > 0`.
    pub current: Option<usize>,
    /// Total count of active slots (`0..=5`).
    pub num_slots: usize,
}

/// Composable DC-motor command-channel bitmask (MuJoCo 4.1.1+ `86eba36`/`0c6d999`
/// `mjINPUT_POS | mjINPUT_VEL | mjINPUT_FF | mjINPUT_VOLTAGE`).
///
/// - [`Self::NONE`] selects **0-input passive back-EMF braking** (`V_terminal = 0`,
///   exact `L dI/dt + R I + K_e ω = 0`).
/// - Combining `POS | VEL | FF` with `VOLTAGE` enables torque-space PID plus an
///   additive terminal voltage offset.
/// - Setting `slew_max > 0` slews the primary active channel in canonical priority
///   order (`POS`, `VEL`, `FF`, `VOLTAGE`), enabling rate-limited velocity and
///   torque-feedforward references in addition to position/voltage commands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DcMotorCtrlSpec(u8);

impl DcMotorCtrlSpec {
    /// Zero active command channels: passive back-EMF braking (`V = 0`).
    pub const NONE: Self = Self(0);
    /// Position setpoint channel (`cmd.u_pos`).
    pub const POS: Self = Self(1 << 0);
    /// Velocity setpoint channel (`cmd.u_vel`).
    pub const VEL: Self = Self(1 << 1);
    /// Feedforward torque channel (`cmd.u_ff`).
    pub const FF: Self = Self(1 << 2);
    /// Direct / additive terminal voltage channel (`cmd.voltage_v`).
    pub const VOLTAGE: Self = Self(1 << 3);
    /// All four channels (`POS | VEL | FF | VOLTAGE`), matching [`DcMotorControlMode::TorquePid`].
    pub const TORQUE_PID_ALL: Self = Self((1 << 0) | (1 << 1) | (1 << 2) | (1 << 3));

    /// Construct from raw bits (masking to the 4 defined channel bits).
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits & 0x0F)
    }

    /// Underlying 4-bit mask.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Returns `true` iff no command channels are enabled (`NONE`, passive back-EMF braking).
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` iff all bits of `other` are set in `self`.
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Bitwise union of two channel masks.
    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` iff any torque-space controller channel (`POS | VEL | FF`) is active.
    #[inline]
    #[must_use]
    pub const fn has_torque_controller(self) -> bool {
        (self.0 & (Self::POS.0 | Self::VEL.0 | Self::FF.0)) != 0
    }

    /// Number of enabled scalar command channels (`0..=4`).
    #[inline]
    #[must_use]
    pub const fn channel_count(self) -> usize {
        self.0.count_ones() as usize
    }

    /// Primary channel governed by `controller.slew_max > 0` (`POS` > `VEL` > `FF` > `VOLTAGE`),
    /// or `None` when [`Self::NONE`].
    #[inline]
    #[must_use]
    pub const fn primary_slew_channel(self) -> Option<Self> {
        if self.contains(Self::POS) {
            Some(Self::POS)
        } else if self.contains(Self::VEL) {
            Some(Self::VEL)
        } else if self.contains(Self::FF) {
            Some(Self::FF)
        } else if self.contains(Self::VOLTAGE) {
            Some(Self::VOLTAGE)
        } else {
            None
        }
    }
}

/// On-board controller mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DcMotorControlMode {
    /// Terminal voltage is supplied directly (no internal PID law).
    #[default]
    DirectVoltage,
    /// Torque-space PID with nominal back-EMF compensation:
    /// `tau = kp*(u_pos - l) + kd*(u_vel - v) + ki*x_I + u_ff`,
    /// `V = (R0 / K) * tau + K * v` (plus optional terminal offset `voltage_v`).
    TorquePid,
}

impl DcMotorControlMode {
    /// Default composable [`DcMotorCtrlSpec`] equivalent for this legacy mode.
    #[inline]
    #[must_use]
    pub const fn to_ctrl_spec(self) -> DcMotorCtrlSpec {
        match self {
            Self::DirectVoltage => DcMotorCtrlSpec::VOLTAGE,
            Self::TorquePid => DcMotorCtrlSpec::TORQUE_PID_ALL,
        }
    }
}

/// Winding thermal coupling and temperature-dependent resistance parameters:
/// `R(T) = R0 * (1 + alpha_per_k * (T - t_ref_k))`.
///
/// - When `r_th_k_per_w == 0.0`, no internal `temperature` slot is allocated and
///   winding temperature is supplied directly by the `heat_port_temp_k` input
///   (external `Carrier::Heat` port mode).
/// - When `r_th_k_per_w > 0.0`, an internal `temperature` slot (`T` [K]) is
///   allocated and evolved via `C_th dT/dt = R(T) i² - (T - T_sink) / R_th`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThermalParams {
    /// Linear resistance temperature coefficient `alpha` [1/K] (copper ≈ `0.00393`).
    pub alpha_per_k: f64,
    /// Reference temperature `T0` [K] at which `R(T0) == r0_ohm`. Must be `> 0`.
    pub t_ref_k: f64,
    /// Thermal resistance to ambient/sink `R_th` [K/W]. `0.0` selects external heat port mode.
    pub r_th_k_per_w: f64,
    /// Lumped thermal capacitance `C_th` [J/K]. Required `> 0` when `r_th_k_per_w > 0`.
    pub c_th_j_per_k: f64,
    /// Initial / nominal ambient temperature `T_amb` [K]. Must be `> 0`.
    pub t_amb_k: f64,
}

impl ThermalParams {
    /// Constant resistance (`alpha = 0`), external heat port (no internal thermal state).
    pub const NONE: Self = Self {
        alpha_per_k: 0.0,
        t_ref_k: KELVIN_AT_20C,
        r_th_k_per_w: 0.0,
        c_th_j_per_k: 0.0,
        t_amb_k: KELVIN_AT_25C,
    };

    /// Copper winding whose temperature is driven externally via `Carrier::Heat`.
    #[must_use]
    pub const fn copper_external(t_ref_k: f64) -> Self {
        Self {
            alpha_per_k: COPPER_ALPHA_PER_K,
            t_ref_k,
            r_th_k_per_w: 0.0,
            c_th_j_per_k: 0.0,
            t_amb_k: KELVIN_AT_25C,
        }
    }

    /// Self-hosted lumped thermal copper winding with internal `temperature` slot.
    #[must_use]
    pub const fn copper_lumped(r_th_k_per_w: f64, c_th_j_per_k: f64, t_amb_k: f64) -> Self {
        Self {
            alpha_per_k: COPPER_ALPHA_PER_K,
            t_ref_k: KELVIN_AT_20C,
            r_th_k_per_w,
            c_th_j_per_k,
            t_amb_k,
        }
    }

    /// Returns `true` when the internal `temperature` state slot is active.
    #[must_use]
    pub fn has_internal_state(&self) -> bool {
        self.r_th_k_per_w > 0.0
    }
}

impl Default for ThermalParams {
    fn default() -> Self {
        Self::NONE
    }
}

/// Dynamic LuGre friction parameters with Stribeck velocity curve
/// `g(v) = f_coulomb + (f_static - f_coulomb) * exp(-(v / v_stribeck)²)`.
///
/// Applied **post-clamp** as `tau_lugre = -(sigma0 * z + sigma1 * z_dot)` (not
/// capped by `tau_max`). Disabled when `sigma0 == 0.0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LugreParams {
    /// Bristle stiffness `sigma0` [N·m/rad]. `0.0` disables LuGre friction.
    pub sigma0: f64,
    /// Micro-damping coefficient `sigma1` [N·m·s/rad] (`>= 0`).
    pub sigma1: f64,
    /// Kinetic Coulomb friction torque `F_C` [N·m] (`>= 0`).
    pub f_coulomb: f64,
    /// Static breakaway friction torque `F_S` [N·m] (`>= F_C`, `> 0` when active).
    pub f_static: f64,
    /// Stribeck characteristic velocity `v_S` [rad/s] (`> 0` when active).
    pub v_stribeck: f64,
}

impl LugreParams {
    /// Disabled LuGre friction (`sigma0 = 0`).
    pub const NONE: Self = Self {
        sigma0: 0.0,
        sigma1: 0.0,
        f_coulomb: 0.0,
        f_static: 0.0,
        v_stribeck: 1.0,
    };

    /// Returns `true` when the `bristle` state slot is active.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.sigma0 > 0.0
    }
}

impl Default for LugreParams {
    fn default() -> Self {
        Self::NONE
    }
}

/// Periodic permanent-magnet cogging torque `+amplitude_nm * sin(pole_pairs * l + phase_rad)`.
///
/// Applied **post-clamp** (persists even when `V = 0` and `tau_max = Some(0.0)`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoggingParams {
    /// Peak cogging torque amplitude `A_cog` [N·m]. `0.0` disables cogging.
    pub amplitude_nm: f64,
    /// Cogging spatial harmonic / pole-pair count `N_p` [cycles/rad] (`>= 0`).
    pub pole_pairs: f64,
    /// Phase offset `phi` [rad].
    pub phase_rad: f64,
}

impl CoggingParams {
    /// Zero cogging torque.
    pub const NONE: Self = Self {
        amplitude_nm: 0.0,
        pole_pairs: 0.0,
        phase_rad: 0.0,
    };

    /// Returns `true` when cogging torque is nonzero.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.amplitude_nm != 0.0
    }
}

impl Default for CoggingParams {
    fn default() -> Self {
        Self::NONE
    }
}

/// On-board torque-space PID, slew-rate limiter, integral anti-windup, and voltage limit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ControllerParams {
    /// Control mode (`DirectVoltage` or `TorquePid`).
    pub mode: DcMotorControlMode,
    /// Proportional torque gain `kp` [N·m/rad] (`>= 0`).
    pub kp: f64,
    /// Integral torque gain `ki` [N·m/(rad·s)] (`>= 0`; `> 0` activates `integral` slot).
    pub ki: f64,
    /// Derivative torque gain `kd` [N·m·s/rad] (`>= 0`).
    pub kd: f64,
    /// Optional driver voltage limit `±V_max` [V] (`Some(v)` with `v >= 0`).
    pub v_max: Option<f64>,
    /// Command slew-rate limit [units/s] (`0.0` disables; `> 0` activates `slew` slot).
    pub slew_max: f64,
    /// Symmetric anti-windup clamp `±I_max` [rad·s] (`0.0` disables clamping).
    pub integral_max: f64,
}

impl ControllerParams {
    /// Direct terminal voltage pass-through with no slew limiter or voltage clamp.
    pub const DIRECT: Self = Self {
        mode: DcMotorControlMode::DirectVoltage,
        kp: 0.0,
        ki: 0.0,
        kd: 0.0,
        v_max: None,
        slew_max: 0.0,
        integral_max: 0.0,
    };
}

impl Default for ControllerParams {
    fn default() -> Self {
        Self::DIRECT
    }
}

/// Electromagnetic torque / current and current slew-rate saturation limits.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SaturationParams {
    /// Optional symmetric electromagnetic torque limit `±tau_max` [N·m] (`Some(t)` with `t >= 0`).
    /// Does **not** clamp post-clamp cogging or LuGre mechanical torque.
    /// Use `Some(0.0)` to represent a disabled current driver (`i_max = 0`).
    pub tau_max: Option<f64>,
    /// Optional symmetric current rate limit `±(di/dt)_max` [A/s] (`Some(r)` with `r >= 0`).
    pub di_dt_max: Option<f64>,
}

impl SaturationParams {
    /// No torque or current-rate saturation.
    pub const NONE: Self = Self {
        tau_max: None,
        di_dt_max: None,
    };

    /// Construct from a symmetric winding current limit `i_max >= 0` [A] and motor
    /// constant `k > 0` [N·m/A] (`tau_max = k * i_max`).
    ///
    /// # Errors
    /// Refuses negative/non-finite `i_max` or non-positive/non-finite `k`.
    pub fn from_current_limit(i_max: f64, k_nm_per_a: f64) -> Result<Self, ControlError> {
        if !i_max.is_finite() || i_max < 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "i_max must be finite and >= 0",
            });
        }
        if !k_nm_per_a.is_finite() || k_nm_per_a <= 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "motor constant k must be finite and > 0",
            });
        }
        Ok(Self {
            tau_max: Some(k_nm_per_a * i_max),
            di_dt_max: None,
        })
    }
}

/// Geometric mean motor constant `K = sqrt(K_t * K_e)` for datasheets quoting
/// separate torque and back-EMF constants.
///
/// # Errors
/// Refuses non-positive or non-finite `kt` or `ke`.
pub fn motor_constant_geometric_mean(kt: f64, ke: f64) -> Result<f64, ControlError> {
    if !kt.is_finite() || kt <= 0.0 {
        return Err(ControlError::InvalidParameter {
            what: "torque constant kt must be finite and > 0",
        });
    }
    if !ke.is_finite() || ke <= 0.0 {
        return Err(ControlError::InvalidParameter {
            what: "back-EMF constant ke must be finite and > 0",
        });
    }
    let prod = kt * ke;
    if !prod.is_finite() || prod <= 0.0 {
        return Err(ControlError::NumericalRange {
            what: "kt * ke overflowed or underflowed",
        });
    }
    Ok(det::sqrt(prod))
}

/// Solve the datasheet back-EMF quadratic
/// `omega_noload * K_e² - V_nom * K_e + R * B_viscous * omega_noload = 0`
/// for the physical upper root `K_e = (V_nom + sqrt(Δ)) / (2 * omega_noload)`
/// with explicit discriminant check `Δ = V_nom² - 4 * R * B * omega_0² >= 0`.
///
/// # Errors
/// Refuses invalid parameter ranges or negative discriminant (`Δ < 0`).
pub fn solve_datasheet_ke_from_resistance(
    v_nom: f64,
    resistance_ohm: f64,
    omega_noload: f64,
    b_viscous: f64,
) -> Result<f64, ControlError> {
    if !v_nom.is_finite() || v_nom <= 0.0 {
        return Err(ControlError::InvalidParameter {
            what: "v_nom must be finite and > 0",
        });
    }
    if !resistance_ohm.is_finite() || resistance_ohm <= 0.0 {
        return Err(ControlError::InvalidParameter {
            what: "resistance_ohm must be finite and > 0",
        });
    }
    if !omega_noload.is_finite() || omega_noload <= 0.0 {
        return Err(ControlError::InvalidParameter {
            what: "omega_noload must be finite and > 0",
        });
    }
    if !b_viscous.is_finite() || b_viscous < 0.0 {
        return Err(ControlError::InvalidParameter {
            what: "b_viscous must be finite and >= 0",
        });
    }
    let disc = v_nom * v_nom - 4.0 * resistance_ohm * b_viscous * omega_noload * omega_noload;
    if !disc.is_finite() {
        return Err(ControlError::NumericalRange {
            what: "datasheet discriminant overflowed",
        });
    }
    if disc < 0.0 {
        return Err(ControlError::InvalidParameter {
            what: "datasheet quadratic discriminant V_nom^2 - 4*R*B*omega_0^2 < 0 (physically inconsistent)",
        });
    }
    let ke = (v_nom + det::sqrt(disc)) / (2.0 * omega_noload);
    if !ke.is_finite() || ke <= 0.0 {
        return Err(ControlError::NumericalRange {
            what: "solved K_e is non-finite or non-positive",
        });
    }
    Ok(ke)
}

/// Complete validated specification of a 5-state lumped thermal DC motor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DcMotorSpec {
    /// Reference winding resistance `R0` at `thermal.t_ref_k` [Ω] (`> 0`).
    pub r0_ohm: f64,
    /// Motor constant `K = K_t = K_e` [N·m/A = V·s/rad] (`> 0`).
    pub k_nm_per_a: f64,
    /// Reference electrical time constant `tau_e = L / R0` [s] (`0.0` = stateless current; `> 0` allocates `current` slot with constant inductance `L = tau_e * R0`).
    pub tau_e_s: f64,
    /// Thermal resistance, capacitance, and copper coefficient parameters.
    pub thermal: ThermalParams,
    /// Optional post-clamp LuGre friction parameters.
    pub lugre: LugreParams,
    /// Optional post-clamp periodic cogging torque parameters.
    pub cogging: CoggingParams,
    /// On-board controller, slew limiter, and driver voltage clamp.
    pub controller: ControllerParams,
    /// Optional composable bitflag command-channel mask (`86eba36` / `0c6d999`).
    /// When `None`, derives cleanly from `controller.mode` (`DirectVoltage -> VOLTAGE`,
    /// `TorquePid -> POS | VEL | FF | VOLTAGE`). Set `Some(DcMotorCtrlSpec::NONE)` for
    /// 0-input passive back-EMF braking.
    pub ctrl_spec: Option<DcMotorCtrlSpec>,
    /// Electromagnetic torque/current and current slew-rate limits.
    pub saturation: SaturationParams,
    /// Mirror MuJoCo `actearly`: when `true`, torque & port current use the
    /// end-of-step `current` and `bristle` states instead of start-of-step.
    pub act_early: bool,
}

impl DcMotorSpec {
    /// Construct a validated direct-voltage DC motor from `(r0_ohm, k_nm_per_a)`.
    ///
    /// # Errors
    /// Refuses non-positive or non-finite `r0_ohm` or `k_nm_per_a`.
    pub fn new(r0_ohm: f64, k_nm_per_a: f64) -> Result<Self, ControlError> {
        let spec = Self {
            r0_ohm,
            k_nm_per_a,
            tau_e_s: 0.0,
            thermal: ThermalParams::NONE,
            lugre: LugreParams::NONE,
            cogging: CoggingParams::NONE,
            controller: ControllerParams::DIRECT,
            ctrl_spec: None,
            saturation: SaturationParams::NONE,
            act_early: false,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Construct using separate datasheet torque and back-EMF constants
    /// (`K = sqrt(kt * ke)`).
    ///
    /// # Errors
    /// Refuses non-positive or non-finite inputs.
    pub fn from_kt_ke(r0_ohm: f64, kt: f64, ke: f64) -> Result<Self, ControlError> {
        let k = motor_constant_geometric_mean(kt, ke)?;
        Self::new(r0_ohm, k)
    }

    /// Construct from nominal datasheet ratings `(V_nom, tau_stall, omega_noload, B_viscous)`,
    /// satisfying both:
    /// - stall: `tau_stall = K * V_nom / R0` (`R0 = K * V_nom / tau_stall`), and
    /// - no-load: `K² * omega_0 - K * V_nom + R0 * B_viscous * omega_0 = 0`,
    ///
    /// yielding `K = (V_nom / omega_0) * (1 - B_viscous * omega_0 / tau_stall)`
    /// with explicit physical validity check `B_viscous * omega_0 < tau_stall`
    /// and non-negative quadratic discriminant check.
    ///
    /// # Errors
    /// Refuses non-positive `v_nom`, `tau_stall`, `omega_noload`, negative
    /// `b_viscous`, or `b_viscous * omega_noload >= tau_stall`.
    pub fn from_nominal_datasheet(
        v_nom: f64,
        tau_stall: f64,
        omega_noload: f64,
        b_viscous: f64,
    ) -> Result<Self, ControlError> {
        if !v_nom.is_finite() || v_nom <= 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "v_nom must be finite and > 0",
            });
        }
        if !tau_stall.is_finite() || tau_stall <= 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "tau_stall must be finite and > 0",
            });
        }
        if !omega_noload.is_finite() || omega_noload <= 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "omega_noload must be finite and > 0",
            });
        }
        if !b_viscous.is_finite() || b_viscous < 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "b_viscous must be finite and >= 0",
            });
        }
        let loss_ratio = (b_viscous * omega_noload) / tau_stall;
        if !loss_ratio.is_finite() || loss_ratio >= 1.0 {
            return Err(ControlError::InvalidParameter {
                what: "datasheet no-load viscous torque B * omega_0 must be strictly less than tau_stall",
            });
        }
        let k = (v_nom / omega_noload) * (1.0 - loss_ratio);
        let r0 = k * v_nom / tau_stall;
        let disc = v_nom * v_nom - 4.0 * r0 * b_viscous * omega_noload * omega_noload;
        // Allow -16*eps*V_nom^2 numerical grazing right at B*omega_0 == 0.5*tau_stall.
        if !disc.is_finite() || disc < -16.0 * f64::EPSILON * v_nom * v_nom {
            return Err(ControlError::InvalidParameter {
                what: "datasheet quadratic discriminant is negative",
            });
        }
        Self::new(r0, k)
    }

    /// Set reference electrical time constant `tau_e = L / R0` [s] (`>= 0`).
    ///
    /// # Errors
    /// Refuses negative or non-finite `tau_e_s`.
    pub fn with_electrical_time_constant(mut self, tau_e_s: f64) -> Result<Self, ControlError> {
        self.tau_e_s = tau_e_s;
        self.validate()?;
        Ok(self)
    }

    /// Set constant winding inductance `L` [H] (`>= 0`), storing `tau_e_s = L / r0_ohm`.
    ///
    /// # Errors
    /// Refuses negative or non-finite `inductance_h`.
    pub fn with_inductance(mut self, inductance_h: f64) -> Result<Self, ControlError> {
        if !inductance_h.is_finite() || inductance_h < 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "inductance_h must be finite and >= 0",
            });
        }
        self.tau_e_s = inductance_h / self.r0_ohm;
        self.validate()?;
        Ok(self)
    }

    /// Configure thermal resistance/capacitance and temperature coefficient.
    ///
    /// # Errors
    /// Refuses invalid [`ThermalParams`].
    pub fn with_thermal(mut self, thermal: ThermalParams) -> Result<Self, ControlError> {
        self.thermal = thermal;
        self.validate()?;
        Ok(self)
    }

    /// Configure post-clamp LuGre friction.
    ///
    /// # Errors
    /// Refuses invalid [`LugreParams`].
    pub fn with_lugre(mut self, lugre: LugreParams) -> Result<Self, ControlError> {
        self.lugre = lugre;
        self.validate()?;
        Ok(self)
    }

    /// Configure post-clamp periodic cogging torque.
    ///
    /// # Errors
    /// Refuses invalid [`CoggingParams`].
    pub fn with_cogging(mut self, cogging: CoggingParams) -> Result<Self, ControlError> {
        self.cogging = cogging;
        self.validate()?;
        Ok(self)
    }

    /// Configure on-board PID controller, slew limiter, and driver voltage clamp.
    ///
    /// # Errors
    /// Refuses invalid [`ControllerParams`].
    pub fn with_controller(mut self, controller: ControllerParams) -> Result<Self, ControlError> {
        self.controller = controller;
        self.validate()?;
        Ok(self)
    }

    /// Configure explicit composable command-channel bitflags ([`DcMotorCtrlSpec`]),
    /// including [`DcMotorCtrlSpec::NONE`] (0-input passive back-EMF braking),
    /// single-channel `VEL`/`FF` with slew limiting, or `PID + VOLTAGE` additive offset.
    ///
    /// # Errors
    /// Refuses incompatible combinations (e.g. `ki > 0` without any torque-controller channel
    /// or `slew_max > 0` on [`DcMotorCtrlSpec::NONE`]).
    pub fn with_ctrl_spec(mut self, ctrl_spec: DcMotorCtrlSpec) -> Result<Self, ControlError> {
        self.ctrl_spec = Some(ctrl_spec);
        self.validate()?;
        Ok(self)
    }

    /// Resolve the active composable [`DcMotorCtrlSpec`] (explicit `ctrl_spec` if set,
    /// otherwise derived from `controller.mode`).
    #[inline]
    #[must_use]
    pub const fn effective_ctrl_spec(&self) -> DcMotorCtrlSpec {
        match self.ctrl_spec {
            Some(spec) => spec,
            None => self.controller.mode.to_ctrl_spec(),
        }
    }

    /// Configure torque/current and current-rate saturation limits.
    ///
    /// # Errors
    /// Refuses invalid [`SaturationParams`].
    pub fn with_saturation(mut self, saturation: SaturationParams) -> Result<Self, ControlError> {
        self.saturation = saturation;
        self.validate()?;
        Ok(self)
    }

    /// Enable or disable `act_early` (evaluating torque/current from end-of-step states).
    #[must_use]
    pub const fn with_act_early(mut self, act_early: bool) -> Self {
        self.act_early = act_early;
        self
    }

    /// Validate all physical and numerical preconditions.
    ///
    /// # Errors
    /// Returns [`ControlError::InvalidParameter`] describing the first violation.
    #[allow(clippy::too_many_lines)]
    pub fn validate(&self) -> Result<(), ControlError> {
        if !self.r0_ohm.is_finite() || self.r0_ohm <= 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "r0_ohm must be finite and > 0",
            });
        }
        if !self.k_nm_per_a.is_finite() || self.k_nm_per_a <= 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "k_nm_per_a must be finite and > 0",
            });
        }
        if !self.tau_e_s.is_finite() || self.tau_e_s < 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "tau_e_s must be finite and >= 0",
            });
        }
        let l = self.tau_e_s * self.r0_ohm;
        if !l.is_finite() {
            return Err(ControlError::NumericalRange {
                what: "winding inductance tau_e_s * r0_ohm overflowed",
            });
        }

        // Thermal validation.
        let th = &self.thermal;
        if !th.alpha_per_k.is_finite() {
            return Err(ControlError::InvalidParameter {
                what: "thermal.alpha_per_k must be finite",
            });
        }
        if !th.t_ref_k.is_finite() || th.t_ref_k <= 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "thermal.t_ref_k must be finite and > 0 K",
            });
        }
        if !th.t_amb_k.is_finite() || th.t_amb_k <= 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "thermal.t_amb_k must be finite and > 0 K",
            });
        }
        if !th.r_th_k_per_w.is_finite() || th.r_th_k_per_w < 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "thermal.r_th_k_per_w must be finite and >= 0",
            });
        }
        if !th.c_th_j_per_k.is_finite() || th.c_th_j_per_k < 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "thermal.c_th_j_per_k must be finite and >= 0",
            });
        }
        if th.r_th_k_per_w > 0.0 {
            if th.c_th_j_per_k <= 0.0 {
                return Err(ControlError::InvalidParameter {
                    what: "thermal.c_th_j_per_k must be > 0 when r_th_k_per_w > 0",
                });
            }
            if !(th.r_th_k_per_w * th.c_th_j_per_k).is_finite() {
                return Err(ControlError::NumericalRange {
                    what: "thermal time constant r_th * c_th overflowed",
                });
            }
            // Ensure ambient temperature yields strictly positive resistance.
            let _ = self
                .resistance_at(th.t_amb_k)
                .map_err(|_| ControlError::InvalidParameter {
                    what: "R(t_amb_k) must be strictly positive",
                })?;
        }

        // LuGre validation.
        let lg = &self.lugre;
        if !lg.sigma0.is_finite() || lg.sigma0 < 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "lugre.sigma0 must be finite and >= 0",
            });
        }
        if !lg.sigma1.is_finite() || lg.sigma1 < 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "lugre.sigma1 must be finite and >= 0",
            });
        }
        if lg.sigma0 > 0.0 {
            if !lg.f_coulomb.is_finite() || lg.f_coulomb < 0.0 {
                return Err(ControlError::InvalidParameter {
                    what: "lugre.f_coulomb must be finite and >= 0",
                });
            }
            if !lg.f_static.is_finite() || lg.f_static < lg.f_coulomb || lg.f_static <= 0.0 {
                return Err(ControlError::InvalidParameter {
                    what: "lugre.f_static must be finite, >= f_coulomb, and > 0",
                });
            }
            if !lg.v_stribeck.is_finite() || lg.v_stribeck <= 0.0 {
                return Err(ControlError::InvalidParameter {
                    what: "lugre.v_stribeck must be finite and > 0",
                });
            }
        }

        // Cogging validation.
        let cg = &self.cogging;
        if !cg.amplitude_nm.is_finite()
            || !cg.pole_pairs.is_finite()
            || cg.pole_pairs < 0.0
            || !cg.phase_rad.is_finite()
        {
            return Err(ControlError::InvalidParameter {
                what: "cogging parameters must be finite with pole_pairs >= 0",
            });
        }

        // Controller validation.
        let ct = &self.controller;
        if !ct.kp.is_finite()
            || ct.kp < 0.0
            || !ct.ki.is_finite()
            || ct.ki < 0.0
            || !ct.kd.is_finite()
            || ct.kd < 0.0
        {
            return Err(ControlError::InvalidParameter {
                what: "controller PID gains must be finite and >= 0",
            });
        }
        let eff_spec = self.effective_ctrl_spec();
        if !eff_spec.has_torque_controller() && ct.ki > 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "controller.ki > 0 requires a torque-controller channel (POS | VEL | FF)",
            });
        }
        if let Some(vm) = ct.v_max {
            if !vm.is_finite() || vm < 0.0 {
                return Err(ControlError::InvalidParameter {
                    what: "controller.v_max must be finite and >= 0",
                });
            }
        }
        if !ct.slew_max.is_finite() || ct.slew_max < 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "controller.slew_max must be finite and >= 0",
            });
        }
        if ct.slew_max > 0.0 && eff_spec.is_empty() {
            return Err(ControlError::InvalidParameter {
                what: "controller.slew_max > 0 requires at least one enabled channel in DcMotorCtrlSpec",
            });
        }
        if !ct.integral_max.is_finite() || ct.integral_max < 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "controller.integral_max must be finite and >= 0",
            });
        }

        // Saturation validation.
        if let Some(tm) = self.saturation.tau_max {
            if !tm.is_finite() || tm < 0.0 {
                return Err(ControlError::InvalidParameter {
                    what: "saturation.tau_max must be finite and >= 0",
                });
            }
        }
        if let Some(dm) = self.saturation.di_dt_max {
            if !dm.is_finite() || dm < 0.0 {
                return Err(ControlError::InvalidParameter {
                    what: "saturation.di_dt_max must be finite and >= 0",
                });
            }
        }

        Ok(())
    }

    /// Compute the canonical active slot layout (`[slew, integral, temperature, bristle, current]`).
    #[must_use]
    pub fn slots(&self) -> DcMotorSlots {
        let mut idx = 0usize;
        let slew = if self.controller.slew_max > 0.0 {
            let s = idx;
            idx += 1;
            Some(s)
        } else {
            None
        };
        let integral = if self.controller.ki > 0.0 {
            let s = idx;
            idx += 1;
            Some(s)
        } else {
            None
        };
        let temperature = if self.thermal.r_th_k_per_w > 0.0 {
            let s = idx;
            idx += 1;
            Some(s)
        } else {
            None
        };
        let bristle = if self.lugre.sigma0 > 0.0 {
            let s = idx;
            idx += 1;
            Some(s)
        } else {
            None
        };
        let current = if self.tau_e_s > 0.0 {
            let s = idx;
            idx += 1;
            Some(s)
        } else {
            None
        };
        DcMotorSlots {
            slew,
            integral,
            temperature,
            bristle,
            current,
            num_slots: idx,
        }
    }

    /// Constant winding inductance `L = tau_e_s * r0_ohm` [H].
    #[must_use]
    pub fn inductance_h(&self) -> f64 {
        self.tau_e_s * self.r0_ohm
    }

    /// Evaluate temperature-dependent winding resistance
    /// `R(T) = R0 * (1 + alpha * (T - T0))` [Ω].
    ///
    /// # Errors
    /// Refuses non-positive or non-finite temperature `T`, or any temperature at
    /// which `R(T) <= 0.0` (e.g. cold extreme with large positive `alpha`, or hot
    /// extreme with negative `alpha`).
    pub fn resistance_at(&self, temp_k: f64) -> Result<f64, ControlError> {
        if !temp_k.is_finite() || temp_k <= 0.0 {
            return Err(ControlError::InvalidSample {
                what: "winding temperature must be finite and > 0 K",
            });
        }
        let factor = 1.0 + self.thermal.alpha_per_k * (temp_k - self.thermal.t_ref_k);
        let r = self.r0_ohm * factor;
        if !r.is_finite() || r <= 0.0 {
            return Err(ControlError::InvalidSample {
                what: "temperature-adjusted resistance R(T) <= 0",
            });
        }
        Ok(r)
    }

    /// Closed-form locked-rotor (`omega = 0`, unsaturated) thermal steady-state
    /// winding temperature `T_ss` [K] solving `(T_ss - t_sink_k) / R_th == V² / R(T_ss)`.
    ///
    /// # Errors
    /// Refuses models without internal thermal resistance (`r_th_k_per_w == 0`),
    /// non-positive `t_sink_k`, or negative discriminant (thermal runaway when `alpha < 0`).
    pub fn steady_state_stall_temperature_k(
        &self,
        voltage_v: f64,
        t_sink_k: f64,
    ) -> Result<f64, ControlError> {
        if self.thermal.r_th_k_per_w <= 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "steady_state_stall_temperature_k requires thermal.r_th_k_per_w > 0",
            });
        }
        if !voltage_v.is_finite() {
            return Err(ControlError::InvalidSample {
                what: "voltage_v must be finite",
            });
        }
        let r_sink = self.resistance_at(t_sink_k)?;
        let r_th = self.thermal.r_th_k_per_w;
        let p_num = r_th * voltage_v * voltage_v;
        let a = self.r0_ohm * self.thermal.alpha_per_k;
        let u_ss = if a == 0.0 {
            p_num / r_sink
        } else {
            let disc = r_sink * r_sink + 4.0 * a * p_num;
            if !disc.is_finite() || disc < 0.0 {
                return Err(ControlError::NumericalRange {
                    what: "no positive thermal equilibrium (thermal runaway for alpha < 0)",
                });
            }
            (-r_sink + det::sqrt(disc)) / (2.0 * a)
        };
        let t_ss = t_sink_k + u_ss;
        let _ = self.resistance_at(t_ss)?;
        Ok(t_ss)
    }

    /// Evaluate the Stribeck friction envelope
    /// `g(v) = f_coulomb + (f_static - f_coulomb) * exp(-(v / v_stribeck)²)`.
    #[must_use]
    pub fn lugre_stribeck(velocity_rad_s: f64, lugre: &LugreParams) -> f64 {
        let ratio = velocity_rad_s / lugre.v_stribeck;
        let decay = det::exp(-(ratio * ratio));
        lugre.f_coulomb + (lugre.f_static - lugre.f_coulomb) * decay
    }

    /// Evaluate post-clamp cogging torque `+A_cog * sin(N_p * l + phi)` [N·m].
    #[must_use]
    pub fn cogging_torque(&self, position_rad: f64) -> f64 {
        if self.cogging.amplitude_nm == 0.0 {
            0.0
        } else {
            self.cogging.amplitude_nm
                * det::sin(self.cogging.pole_pairs * position_rad + self.cogging.phase_rad)
        }
    }

    /// Analytical position derivative `A_cog * N_p * cos(N_p * l + phi)` [N·m/rad].
    #[must_use]
    pub fn cogging_derivative(&self, position_rad: f64) -> f64 {
        if self.cogging.amplitude_nm == 0.0 || self.cogging.pole_pairs == 0.0 {
            0.0
        } else {
            self.cogging.amplitude_nm
                * self.cogging.pole_pairs
                * det::cos(self.cogging.pole_pairs * position_rad + self.cogging.phase_rad)
        }
    }

    /// Construct the default resting [`DcMotorState`] (zero slew/integral/bristle/current,
    /// internal `temperature` initialized to `thermal.t_amb_k` when active).
    ///
    /// # Errors
    /// Propagates specification validation errors.
    pub fn initial_state(&self) -> Result<DcMotorState, ControlError> {
        self.validate()?;
        let slots = self.slots();
        let mut data = [0.0_f64; MAX_DCMOTOR_SLOTS];
        if let Some(t_idx) = slots.temperature {
            data[t_idx] = self.thermal.t_amb_k;
        }
        Ok(DcMotorState {
            slots: data,
            num_slots: slots.num_slots as u8,
        })
    }

    /// Validate that `state` matches this specification's slot count, finiteness,
    /// canonical zeroed trailing slots, and positive temperature / resistance.
    ///
    /// # Errors
    /// Returns [`ControlError::InvalidSample`] on any mismatch or unphysical state.
    pub fn validate_state(&self, state: &DcMotorState) -> Result<(), ControlError> {
        let slots = self.slots();
        if usize::from(state.num_slots) != slots.num_slots {
            return Err(ControlError::InvalidSample {
                what: "DcMotorState slot count does not match DcMotorSpec",
            });
        }
        for (i, &val) in state.slots.iter().enumerate() {
            if !val.is_finite() {
                return Err(ControlError::InvalidSample {
                    what: "DcMotorState contains non-finite slot",
                });
            }
            if i >= slots.num_slots && val != 0.0 {
                return Err(ControlError::InvalidSample {
                    what: "DcMotorState has nonzero unused trailing slot",
                });
            }
        }
        if let Some(t_idx) = slots.temperature {
            let _ = self.resistance_at(state.slots[t_idx])?;
        }
        Ok(())
    }

    /// Total physical stored energy [J] in `state`:
    /// `0.5 * L * i² + 0.5 * sigma0 * z² + C_th * T` (summing only active stores).
    ///
    /// Including the LuGre bristle elastic energy `0.5 * sigma0 * z²` guarantees
    /// that micro-reversal unloading releases stored energy instead of creating
    /// spurious negative dissipation.
    ///
    /// # Errors
    /// Refuses invalid states or non-finite energies.
    pub fn stored_energy_j(&self, state: &DcMotorState) -> Result<f64, ControlError> {
        self.validate_state(state)?;
        let slots = self.slots();
        let mut e = 0.0_f64;
        if let Some(c_idx) = slots.current {
            let i = state.slots[c_idx];
            e += 0.5 * self.inductance_h() * i * i;
        }
        if let Some(b_idx) = slots.bristle {
            let z = state.slots[b_idx];
            e += 0.5 * self.lugre.sigma0 * z * z;
        }
        if let Some(t_idx) = slots.temperature {
            e += self.thermal.c_th_j_per_k * state.slots[t_idx];
        }
        if !e.is_finite() {
            return Err(ControlError::NumericalRange {
                what: "DcMotor stored_energy_j is non-finite",
            });
        }
        Ok(e)
    }

    /// Advance one fixed step `dt_s > 0` without heap allocations, writing the
    /// candidate state into `new_state` (completely overwriting prior contents).
    ///
    /// For `InverterBus` operation with a finite bus voltage cap, pass
    /// `bus_voltage_cap = Some(v_bus)`. For direct standalone calls use
    /// [`Self::step`], which sets `bus_voltage_cap = None`.
    ///
    /// # Errors
    /// Refuses non-positive `dt_s`, non-finite inputs, invalid `old` state,
    /// non-positive `heat_port_temp_k`, or `R(T) <= 0`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn step_with_bus_cap(
        &self,
        old: &DcMotorState,
        dt_s: f64,
        cmd: DcMotorCommand,
        position_rad: f64,
        velocity_rad_s: f64,
        heat_port_temp_k: f64,
        bus_voltage_cap: Option<f64>,
        new_state: &mut DcMotorState,
    ) -> Result<DcMotorStepOutput, ControlError> {
        self.validate()?;
        self.validate_state(old)?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(ControlError::InvalidSample {
                what: "dt_s must be finite and > 0",
            });
        }
        if ![
            cmd.voltage_v,
            cmd.u_pos,
            cmd.u_vel,
            cmd.u_ff,
            position_rad,
            velocity_rad_s,
            heat_port_temp_k,
        ]
        .into_iter()
        .all(f64::is_finite)
        {
            return Err(ControlError::InvalidSample {
                what: "non-finite motor step input",
            });
        }
        if heat_port_temp_k <= 0.0 {
            return Err(ControlError::InvalidSample {
                what: "heat_port_temp_k must be > 0 K",
            });
        }
        if let Some(cap) = bus_voltage_cap {
            if !cap.is_finite() || cap <= 0.0 {
                return Err(ControlError::InvalidSample {
                    what: "bus_voltage_cap must be finite and > 0 V",
                });
            }
        }

        let slots = self.slots();
        let mut next = [0.0_f64; MAX_DCMOTOR_SLOTS];
        let mut sat = SaturationFlags::default();

        // 1. Unpack composable command channels & apply slew limiter on primary active channel.
        let eff_spec = self.effective_ctrl_spec();
        let mut v_cmd_in = if eff_spec.contains(DcMotorCtrlSpec::VOLTAGE) {
            cmd.voltage_v
        } else {
            0.0
        };
        let mut u_pos_eff = if eff_spec.contains(DcMotorCtrlSpec::POS) {
            cmd.u_pos
        } else {
            0.0
        };
        let mut u_vel_eff = if eff_spec.contains(DcMotorCtrlSpec::VEL) {
            cmd.u_vel
        } else {
            0.0
        };
        let mut u_ff_eff = if eff_spec.contains(DcMotorCtrlSpec::FF) {
            cmd.u_ff
        } else {
            0.0
        };
        if let Some(s_idx) = slots.slew
            && let Some(slew_ch) = eff_spec.primary_slew_channel()
        {
            let u_prev = old.slots[s_idx];
            let raw = if slew_ch == DcMotorCtrlSpec::POS {
                u_pos_eff
            } else if slew_ch == DcMotorCtrlSpec::VEL {
                u_vel_eff
            } else if slew_ch == DcMotorCtrlSpec::FF {
                u_ff_eff
            } else {
                v_cmd_in
            };
            let max_delta = self.controller.slew_max * dt_s;
            let lo = u_prev - max_delta;
            let hi = u_prev + max_delta;
            let limited = if raw > hi {
                sat.slew_clamped = true;
                hi
            } else if raw < lo {
                sat.slew_clamped = true;
                lo
            } else {
                raw
            };
            next[s_idx] = canonical_zero(limited);
            if slew_ch == DcMotorCtrlSpec::POS {
                u_pos_eff = limited;
            } else if slew_ch == DcMotorCtrlSpec::VEL {
                u_vel_eff = limited;
            } else if slew_ch == DcMotorCtrlSpec::FF {
                u_ff_eff = limited;
            } else {
                v_cmd_in = limited;
            }
        }

        // 2. Integral error state (`ki > 0` with torque controller) with anti-windup.
        let x_i_old = if let Some(i_idx) = slots.integral {
            let xi = old.slots[i_idx];
            let err = u_pos_eff - position_rad;
            let imax = self.controller.integral_max;
            let xi_dot = if imax > 0.0 {
                if xi >= imax && err > 0.0 {
                    sat.integral_clamped = true;
                    0.0
                } else if xi <= -imax && err < 0.0 {
                    sat.integral_clamped = true;
                    0.0
                } else {
                    err
                }
            } else {
                err
            };
            let mut xi_next = xi + dt_s * xi_dot;
            if imax > 0.0 {
                if xi_next > imax {
                    xi_next = imax;
                    sat.integral_clamped = true;
                } else if xi_next < -imax {
                    xi_next = -imax;
                    sat.integral_clamped = true;
                }
            }
            next[i_idx] = canonical_zero(xi_next);
            xi
        } else {
            0.0
        };

        // Compute applied terminal voltage from composable DcMotorCtrlSpec + V_max / bus cap.
        let v_unclamped = if eff_spec.has_torque_controller() {
            let tau_pid = self.controller.kp * (u_pos_eff - position_rad)
                + self.controller.kd * (u_vel_eff - velocity_rad_s)
                + self.controller.ki * x_i_old
                + u_ff_eff;
            (self.r0_ohm / self.k_nm_per_a) * tau_pid
                + self.k_nm_per_a * velocity_rad_s
                + v_cmd_in
        } else {
            v_cmd_in
        };
        let eff_v_limit = combine_voltage_limit(self.controller.v_max, bus_voltage_cap);
        let (v_applied, v_clamped, v_bus_clamped) = match eff_v_limit {
            Some((lim, from_bus)) => {
                if lim == 0.0 {
                    (0.0, true, from_bus)
                } else if v_unclamped > lim {
                    (lim, true, from_bus)
                } else if v_unclamped < -lim {
                    (-lim, true, from_bus)
                } else {
                    (v_unclamped, false, false)
                }
            }
            None => (v_unclamped, false, false),
        };
        sat.v_clamped = v_clamped;
        sat.v_bus_clamped = v_bus_clamped;

        // 3. Temperature-dependent winding resistance `R(T)` (refuse `R(T) <= 0`).
        let temp_old_k = match slots.temperature {
            Some(t_idx) => old.slots[t_idx],
            None => heat_port_temp_k,
        };
        let r_ohm = self.resistance_at(temp_old_k)?;
        let k = self.k_nm_per_a;

        // 4. LuGre bristle exact-ZOH update (`sigma0 > 0`).
        let (torque_lugre_nm, lugre_diss_power_w, de_bristle_j) = if let Some(b_idx) = slots.bristle
        {
            let z_old = old.slots[b_idx];
            let (z_next, a, _g) = lugre_zoh_step(z_old, velocity_rad_s, dt_s, &self.lugre);
            next[b_idx] = canonical_zero(z_next);
            let z_eval = if self.act_early { z_next } else { z_old };
            let z_dot_eval = a * z_eval + velocity_rad_s;
            let tau_l = -(self.lugre.sigma0 * z_eval + self.lugre.sigma1 * z_dot_eval);
            let z_mid = 0.5 * (z_old + z_next);
            // -sigma0 * a == sigma0^2 * |v| / g >= 0.
            let p_l = (-self.lugre.sigma0 * a) * z_mid * z_mid
                + self.lugre.sigma1 * z_dot_eval * z_dot_eval;
            let de_b = 0.5 * self.lugre.sigma0 * (z_next + z_old) * (z_next - z_old);
            (tau_l, p_l.max(0.0), de_b)
        } else {
            (0.0, 0.0, 0.0)
        };

        // 5. Winding current exact exponential update (`tau_e > 0`) or algebraic quasi-static law.
        let (i_raw, de_ind_j) = if let Some(c_idx) = slots.current {
            let i_old = old.slots[c_idx];
            let l_h = self.inductance_h();
            let i_ss = (v_applied - k * velocity_rad_s) / r_ohm;
            let rate = r_ohm / l_h;
            let alpha_e = -det::expm1(-dt_s * rate);
            let mut delta_i = alpha_e * (i_ss - i_old);
            if let Some(dmax) = self.saturation.di_dt_max {
                let lim = dmax * dt_s;
                if lim == 0.0 {
                    delta_i = 0.0;
                    sat.di_dt_clamped = true;
                } else if delta_i > lim {
                    delta_i = lim;
                    sat.di_dt_clamped = true;
                } else if delta_i < -lim {
                    delta_i = -lim;
                    sat.di_dt_clamped = true;
                }
            }
            let i_next = i_old + delta_i;
            next[c_idx] = canonical_zero(i_next);
            let de_i = 0.5 * l_h * (i_next + i_old) * (i_next - i_old);
            let i_eval = if self.act_early { i_next } else { i_old };
            (i_eval, de_i)
        } else {
            ((v_applied - k * velocity_rad_s) / r_ohm, 0.0)
        };

        // Electromagnetic torque saturation (never caps cogging or LuGre!).
        let tau_em_raw = k * i_raw;
        let torque_em_nm = match self.saturation.tau_max {
            Some(tmax) => {
                if tmax == 0.0 {
                    sat.tau_clamped = true;
                    0.0
                } else if tau_em_raw > tmax {
                    sat.tau_clamped = true;
                    tmax
                } else if tau_em_raw < -tmax {
                    sat.tau_clamped = true;
                    -tmax
                } else {
                    tau_em_raw
                }
            }
            None => tau_em_raw,
        };
        // Actual clamped winding current used for electrical & thermal power balance.
        let current_a = torque_em_nm / k;
        let joule_power_w = (r_ohm * current_a * current_a).max(0.0);

        // Post-clamp cogging & total shaft torque.
        let torque_cogging_nm = self.cogging_torque(position_rad);
        let torque_total_nm = torque_em_nm + torque_cogging_nm + torque_lugre_nm;

        // 3b. Exact exponential thermal update (unconditionally positive T_next > 0).
        let (de_th_j, heat_port_in_w) = if let Some(t_idx) = slots.temperature {
            let r_th = self.thermal.r_th_k_per_w;
            let c_th = self.thermal.c_th_j_per_k;
            let tau_th = r_th * c_th;
            let beta_th = -det::expm1(-dt_s / tau_th);
            let t_eq = heat_port_temp_k + r_th * joule_power_w;
            let dt_k = beta_th * (t_eq - temp_old_k);
            let t_next = temp_old_k + dt_k;
            // Verify R(T_next) remains strictly positive.
            let _ = self.resistance_at(t_next)?;
            next[t_idx] = canonical_zero(t_next);
            let de_t = c_th * dt_k;
            // Exact ZOH-averaged heat transfer across R_th into motor, minus mechanical LuGre heat.
            let q_in = (de_t / dt_s) - joule_power_w - lugre_diss_power_w;
            (de_t, q_in)
        } else {
            // External heat port: reject all Joule + LuGre heat out of the motor.
            (0.0, -(joule_power_w + lugre_diss_power_w))
        };

        let stored_change_j = de_ind_j + de_bristle_j + de_th_j;
        let dissipated_j = (dt_s * (joule_power_w + lugre_diss_power_w)).max(0.0);
        // Port energy entering: electrical (V_applied * i) + shaft (-tau_total * omega) + heat (Q_in).
        let port_energy_in_j =
            dt_s * (v_applied * current_a - torque_total_nm * velocity_rad_s + heat_port_in_w);
        let numerical_loss_j = port_energy_in_j - stored_change_j;

        if ![
            torque_total_nm,
            current_a,
            heat_port_in_w,
            stored_change_j,
            dissipated_j,
            numerical_loss_j,
        ]
        .into_iter()
        .all(f64::is_finite)
        {
            return Err(ControlError::NumericalRange {
                what: "DcMotor step produced non-finite output or energy",
            });
        }

        // Publish candidate state only after all validation & finiteness checks pass.
        *new_state = DcMotorState {
            slots: next,
            num_slots: slots.num_slots as u8,
        };

        Ok(DcMotorStepOutput {
            torque_em_nm,
            torque_cogging_nm,
            torque_lugre_nm,
            torque_total_nm,
            current_a,
            voltage_applied_v: v_applied,
            resistance_ohm: r_ohm,
            heat_port_in_w,
            joule_power_w,
            lugre_diss_power_w,
            stored_change_j,
            dissipated_j,
            numerical_loss_j,
            saturation: sat,
        })
    }

    /// Advance one fixed step `dt_s > 0` without a bus voltage cap. Zero allocations.
    ///
    /// # Errors
    /// Propagates validation and domain errors from [`Self::step_with_bus_cap`].
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &self,
        old: &DcMotorState,
        dt_s: f64,
        cmd: DcMotorCommand,
        position_rad: f64,
        velocity_rad_s: f64,
        heat_port_temp_k: f64,
        new_state: &mut DcMotorState,
    ) -> Result<DcMotorStepOutput, ControlError> {
        self.step_with_bus_cap(
            old,
            dt_s,
            cmd,
            position_rad,
            velocity_rad_s,
            heat_port_temp_k,
            None,
            new_state,
        )
    }

    /// Exact analytical derivatives of `(current_a, torque_total_nm, heat_port_in_w,
    /// voltage_applied_v)` with respect to all continuous step inputs, respecting
    /// `v_max`, bus voltage cap, `tau_max`, `di_dt_max`, `slew_max`, `R(T)`,
    /// `act_early`, cogging derivative, and exact-ZOH LuGre friction.
    ///
    /// # Errors
    /// Propagates validation errors from [`Self::step_with_bus_cap`].
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn derivatives_with_bus_cap(
        &self,
        old: &DcMotorState,
        dt_s: f64,
        cmd: DcMotorCommand,
        position_rad: f64,
        velocity_rad_s: f64,
        heat_port_temp_k: f64,
        bus_voltage_cap: Option<f64>,
    ) -> Result<DcMotorDerivatives, ControlError> {
        let mut scratch = *old;
        let out = self.step_with_bus_cap(
            old,
            dt_s,
            cmd,
            position_rad,
            velocity_rad_s,
            heat_port_temp_k,
            bus_voltage_cap,
            &mut scratch,
        )?;
        let slots = self.slots();
        let k = self.k_nm_per_a;
        let r = out.resistance_ohm;
        let sat = out.saturation;

        // Input order for compact gradient vectors:
        // 0: voltage_v, 1: u_pos, 2: u_vel, 3: u_ff, 4: position_rad, 5: velocity_rad_s, 6: heat_port_temp_k, 7: bus_voltage_cap
        let mut dv_app = [0.0_f64; 8];
        if sat.v_clamped {
            if sat.v_bus_clamped {
                dv_app[7] = if out.voltage_applied_v >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
            }
        } else {
            let eff_spec = self.effective_ctrl_spec();
            let slew_ch = if slots.slew.is_some() {
                eff_spec.primary_slew_channel()
            } else {
                None
            };
            let pass_for = |ch: DcMotorCtrlSpec| -> f64 {
                if !eff_spec.contains(ch) {
                    0.0
                } else if slew_ch == Some(ch) && sat.slew_clamped {
                    0.0
                } else {
                    1.0
                }
            };
            dv_app[0] = pass_for(DcMotorCtrlSpec::VOLTAGE);
            if eff_spec.has_torque_controller() {
                let g_rk = self.r0_ohm / k;
                dv_app[1] = g_rk * self.controller.kp * pass_for(DcMotorCtrlSpec::POS);
                dv_app[2] = g_rk * self.controller.kd * pass_for(DcMotorCtrlSpec::VEL);
                dv_app[3] = g_rk * pass_for(DcMotorCtrlSpec::FF);
                dv_app[4] = -g_rk * self.controller.kp;
                dv_app[5] = k - g_rk * self.controller.kd;
            }
        }

        // Derivative of winding resistance R(T) w.r.t. heat_port_temp_k (index 6).
        let dr_dtport = if slots.temperature.is_some() {
            0.0 // internal temperature state is constant w.r.t. step inputs
        } else {
            self.r0_ohm * self.thermal.alpha_per_k
        };

        // Derivative of actual clamped current `i_actual = tau_em / K`.
        let mut di = [0.0_f64; 8];
        if !sat.tau_clamped {
            if let Some(c_idx) = slots.current {
                if self.act_early && !sat.di_dt_clamped {
                    let i_old = old.slots[c_idx];
                    let l_h = self.inductance_h();
                    let x_e = -dt_s * (r / l_h);
                    let alpha_e = -det::expm1(x_e);
                    let e_e = if x_e < -1.0 {
                        det::exp(x_e)
                    } else {
                        1.0 - alpha_e
                    };
                    let scale = alpha_e / r;
                    for m in 0..8 {
                        di[m] = scale * dv_app[m];
                    }
                    di[5] -= scale * k;
                    if dr_dtport != 0.0 {
                        let i_ss = (out.voltage_applied_v - k * velocity_rad_s) / r;
                        let di_dr = (dt_s / l_h) * e_e * (i_ss - i_old) - alpha_e * (i_ss / r);
                        di[6] += di_dr * dr_dtport;
                    }
                }
            } else {
                let inv_r = 1.0 / r;
                for m in 0..8 {
                    di[m] = inv_r * dv_app[m];
                }
                di[5] -= k * inv_r;
                if dr_dtport != 0.0 {
                    let i_raw = (out.voltage_applied_v - k * velocity_rad_s) * inv_r;
                    di[6] -= (i_raw * inv_r) * dr_dtport;
                }
            }
        }

        // Cogging position derivative (post-clamp).
        let dtau_cog_dl = self.cogging_derivative(position_rad);

        // LuGre velocity derivatives (post-clamp).
        let (dtau_lugre_dv, dp_lugre_dv) = if let Some(b_idx) = slots.bristle {
            let z_old = old.slots[b_idx];
            lugre_velocity_derivatives(z_old, velocity_rad_s, dt_s, &self.lugre, self.act_early)
        } else {
            (0.0, 0.0)
        };

        // Total torque derivatives: d(tau_total)/dx = K * di/dx + cogging + LuGre.
        let mut dtau = [0.0_f64; 8];
        for m in 0..8 {
            dtau[m] = k * di[m];
        }
        dtau[4] += dtau_cog_dl;
        dtau[5] += dtau_lugre_dv;

        // Heat port derivative d(Q_in)/dx.
        let mut dq = [0.0_f64; 8];
        let i_act = out.current_a;
        if slots.temperature.is_some() {
            let r_th = self.thermal.r_th_k_per_w;
            let c_th = self.thermal.c_th_j_per_k;
            let beta_th = -det::expm1(-dt_s / (r_th * c_th));
            let k_sink = c_th * beta_th / dt_s;
            let k_joule = (c_th * beta_th * r_th / dt_s) - 1.0;
            for m in 0..8 {
                let dp_j = 2.0 * r * i_act * di[m];
                dq[m] = k_joule * dp_j;
            }
            dq[5] -= dp_lugre_dv;
            dq[6] += k_sink;
        } else {
            for m in 0..8 {
                let dp_j = 2.0 * r * i_act * di[m];
                dq[m] = -dp_j;
            }
            dq[5] -= dp_lugre_dv;
            dq[6] -= dr_dtport * i_act * i_act;
        }

        Ok(DcMotorDerivatives {
            output: out,
            d_voltage_applied: dv_app,
            d_current: di,
            d_torque_total: dtau,
            d_heat_port_in: dq,
        })
    }

    /// Exact analytical derivatives without an external bus voltage cap.
    ///
    /// # Errors
    /// Propagates validation errors from [`Self::derivatives_with_bus_cap`].
    #[allow(clippy::too_many_arguments)]
    pub fn derivatives(
        &self,
        old: &DcMotorState,
        dt_s: f64,
        cmd: DcMotorCommand,
        position_rad: f64,
        velocity_rad_s: f64,
        heat_port_temp_k: f64,
    ) -> Result<DcMotorDerivatives, ControlError> {
        self.derivatives_with_bus_cap(
            old,
            dt_s,
            cmd,
            position_rad,
            velocity_rad_s,
            heat_port_temp_k,
            None,
        )
    }

    /// Append deterministic specification identity words for checkpoint binding.
    pub fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(0x4443_4D4F_544F_5231_u64); // "DCMOTOR1"
        for val in [
            self.r0_ohm,
            self.k_nm_per_a,
            self.tau_e_s,
            self.thermal.alpha_per_k,
            self.thermal.t_ref_k,
            self.thermal.r_th_k_per_w,
            self.thermal.c_th_j_per_k,
            self.thermal.t_amb_k,
            self.lugre.sigma0,
            self.lugre.sigma1,
            self.lugre.f_coulomb,
            self.lugre.f_static,
            self.lugre.v_stribeck,
            self.cogging.amplitude_nm,
            self.cogging.pole_pairs,
            self.cogging.phase_rad,
            self.controller.kp,
            self.controller.ki,
            self.controller.kd,
            self.controller.slew_max,
            self.controller.integral_max,
        ] {
            words.push(canonical_zero(val).to_bits());
        }
        words.push(match self.controller.mode {
            DcMotorControlMode::DirectVoltage => 0,
            DcMotorControlMode::TorquePid => 1,
        });
        if let Some(spec) = self.ctrl_spec {
            words.push(0x8000_0000_0000_0000_u64 | u64::from(spec.bits()));
        }
        push_opt_f64(words, self.controller.v_max);
        push_opt_f64(words, self.saturation.tau_max);
        push_opt_f64(words, self.saturation.di_dt_max);
        words.push(u64::from(self.act_early));
    }
}

/// Pure, copyable, zero-allocation durable state storing up to 5 active slots
/// in fixed canonical order `[slew, integral, temperature, bristle, current]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DcMotorState {
    slots: [f64; MAX_DCMOTOR_SLOTS],
    num_slots: u8,
}

impl DcMotorState {
    /// Construct from explicit dense active slot values matching `spec.slots()`.
    ///
    /// # Errors
    /// Refuses mismatched length, non-finite values, or unphysical temperature.
    pub fn from_active_slice(spec: &DcMotorSpec, active: &[f64]) -> Result<Self, ControlError> {
        let layout = spec.slots();
        if active.len() != layout.num_slots {
            return Err(ControlError::InvalidSample {
                what: "active slot slice length does not match DcMotorSlots::num_slots",
            });
        }
        let mut slots = [0.0_f64; MAX_DCMOTOR_SLOTS];
        for (dst, &src) in slots.iter_mut().zip(active) {
            if !src.is_finite() {
                return Err(ControlError::InvalidSample {
                    what: "active slot contains non-finite value",
                });
            }
            *dst = canonical_zero(src);
        }
        let state = Self {
            slots,
            num_slots: layout.num_slots as u8,
        };
        spec.validate_state(&state)?;
        Ok(state)
    }

    /// Borrow the densely packed active state slots (`length == num_slots`).
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.slots[..usize::from(self.num_slots)]
    }

    /// Number of active state slots (`0..=5`).
    #[must_use]
    pub const fn num_slots(&self) -> usize {
        self.num_slots as usize
    }

    /// Read the `slew` slot, if active.
    #[must_use]
    pub fn slew(&self, layout: &DcMotorSlots) -> Option<f64> {
        layout.slew.map(|i| self.slots[i])
    }

    /// Read the `integral` slot `x_I`, if active.
    #[must_use]
    pub fn integral(&self, layout: &DcMotorSlots) -> Option<f64> {
        layout.integral.map(|i| self.slots[i])
    }

    /// Read the internal winding temperature `T` [K], if active.
    #[must_use]
    pub fn temperature_k(&self, layout: &DcMotorSlots) -> Option<f64> {
        layout.temperature.map(|i| self.slots[i])
    }

    /// Read the temperature rise `T - t_amb_k` [K], if internal thermal state is active.
    #[must_use]
    pub fn temperature_rise_k(&self, layout: &DcMotorSlots, t_amb_k: f64) -> Option<f64> {
        layout.temperature.map(|i| self.slots[i] - t_amb_k)
    }

    /// Read the LuGre bristle deflection `z` [rad], if active.
    #[must_use]
    pub fn bristle(&self, layout: &DcMotorSlots) -> Option<f64> {
        layout.bristle.map(|i| self.slots[i])
    }

    /// Read the winding current `i` [A], if active.
    #[must_use]
    pub fn current_a(&self, layout: &DcMotorSlots) -> Option<f64> {
        layout.current.map(|i| self.slots[i])
    }

    /// Encode this state into canonical `u64` words (matching `STATE_CHARTER` v1).
    pub fn encode_words(&self, spec: &DcMotorSpec, words: &mut Vec<u64>) -> bool {
        if spec.validate_state(self).is_err() {
            return false;
        }
        let n = usize::from(self.num_slots);
        words.push(n as u64);
        for &val in &self.slots[..n] {
            words.push(canonical_zero(val).to_bits());
        }
        true
    }

    /// Decode and validate a state encoded by [`Self::encode_words`].
    #[must_use]
    pub fn decode_words(spec: &DcMotorSpec, words: &[u64]) -> Option<Self> {
        let (&count_word, rest) = words.split_first()?;
        let count = usize::try_from(count_word).ok()?;
        let layout = spec.slots();
        if count != layout.num_slots || rest.len() != count || count > MAX_DCMOTOR_SLOTS {
            return None;
        }
        let mut active = [0.0_f64; MAX_DCMOTOR_SLOTS];
        for (dst, &bits) in active[..count].iter_mut().zip(rest) {
            let v = f64::from_bits(bits);
            if !v.is_finite() {
                return None;
            }
            *dst = canonical_zero(v);
        }
        Self::from_active_slice(spec, &active[..count]).ok()
    }
}

/// Command inputs for a single DC motor step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DcMotorCommand {
    /// Direct terminal voltage [V] (in `DirectVoltage` mode) or downstream
    /// additive voltage offset [V] (in `TorquePid` mode).
    pub voltage_v: f64,
    /// Target shaft position `u_pos` [rad] (`TorquePid` mode).
    pub u_pos: f64,
    /// Target shaft velocity `u_vel` [rad/s] (`TorquePid` mode).
    pub u_vel: f64,
    /// Feedforward torque `u_ff` [N·m] (`TorquePid` mode).
    pub u_ff: f64,
}

impl DcMotorCommand {
    /// Command a direct terminal voltage [V].
    #[must_use]
    pub const fn voltage(voltage_v: f64) -> Self {
        Self {
            voltage_v,
            u_pos: 0.0,
            u_vel: 0.0,
            u_ff: 0.0,
        }
    }

    /// Command a torque-space PID setpoint `(u_pos, u_vel, u_ff)`.
    #[must_use]
    pub const fn pid(u_pos: f64, u_vel: f64, u_ff: f64) -> Self {
        Self {
            voltage_v: 0.0,
            u_pos,
            u_vel,
            u_ff,
        }
    }
}

/// Active saturation flags observed during one step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SaturationFlags {
    /// Primary command was clamped by `controller.slew_max`.
    pub slew_clamped: bool,
    /// PID error integral hit `±controller.integral_max`.
    pub integral_clamped: bool,
    /// Terminal voltage hit `±v_max` or `±v_bus`.
    pub v_clamped: bool,
    /// Specifically hit the external inverter bus cap (`v_bus`) rather than `v_max`.
    pub v_bus_clamped: bool,
    /// Winding current step hit `±di_dt_max * dt_s`.
    pub di_dt_clamped: bool,
    /// Electromagnetic torque hit `±saturation.tau_max`.
    pub tau_clamped: bool,
}

/// Outputs and first-law energy accounting for one DC motor step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DcMotorStepOutput {
    /// Electromagnetic torque after `tau_max` clamp [N·m].
    pub torque_em_nm: f64,
    /// Post-clamp permanent-magnet cogging torque [N·m].
    pub torque_cogging_nm: f64,
    /// Post-clamp LuGre friction torque `-(sigma0 * z + sigma1 * z_dot)` [N·m].
    pub torque_lugre_nm: f64,
    /// Net motor torque exerted on the shaft (`torque_em + torque_cogging + torque_lugre`) [N·m].
    pub torque_total_nm: f64,
    /// Actual clamped winding current `torque_em_nm / K` [A].
    pub current_a: f64,
    /// Applied terminal voltage after slew / PID / `V_max` / bus clamp [V].
    pub voltage_applied_v: f64,
    /// Active winding resistance `R(T)` [Ω].
    pub resistance_ohm: f64,
    /// Heat rate entering the motor through `Carrier::Heat` [W] (`<= 0` when rejecting heat).
    pub heat_port_in_w: f64,
    /// Winding Joule heating power `R(T) * current_a² >= 0` [W].
    pub joule_power_w: f64,
    /// LuGre irreversible friction dissipation power `>= 0` [W].
    pub lugre_diss_power_w: f64,
    /// Exact cancellation-free stored energy increment `ΔE_ind + ΔE_bristle + ΔE_th` [J].
    pub stored_change_j: f64,
    /// Strictly non-negative physical dissipation `dt * (joule + lugre_diss)` [J].
    pub dissipated_j: f64,
    /// Honest discrete ZOH / saturation / cogging residual `port_energy_in_j - stored_change_j` [J].
    pub numerical_loss_j: f64,
    /// Saturation indicators for the step.
    pub saturation: SaturationFlags,
}

/// Analytical partial derivatives of motor outputs w.r.t. the 8-element basis
/// `[voltage_v, u_pos, u_vel, u_ff, position_rad, velocity_rad_s, heat_port_temp_k, bus_voltage_cap]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DcMotorDerivatives {
    /// Nominal step output at the linearization point.
    pub output: DcMotorStepOutput,
    /// `∂voltage_applied_v / ∂x`.
    pub d_voltage_applied: [f64; 8],
    /// `∂current_a / ∂x`.
    pub d_current: [f64; 8],
    /// `∂torque_total_nm / ∂x`.
    pub d_torque_total: [f64; 8],
    /// `∂heat_port_in_w / ∂x`.
    pub d_heat_port_in: [f64; 8],
}

// ---------------------------------------------------------------------------
// Frozen Component v1 bond-graph adapter (`#[cfg(feature = "component")]`)
// ---------------------------------------------------------------------------

/// Electrical port wiring mode for [`DcMotorComponent`].
#[cfg(feature = "component")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElectricalPortMode {
    /// Pure passive motor terminals (4 ports: `electrical`, `shaft`, `heat`, `position`).
    /// Requires `DirectVoltage`, `slew_max == 0`, and `v_max == None`.
    /// Works seamlessly at `V = 0.0`.
    DirectTerminal,
    /// Power-conserving ideal PWM inverter bridge from a DC bus `V_bus > 0`
    /// (5 ports: `electrical`, `shaft`, `heat`, `position`, `ctrl`).
    /// Enforces `|V_applied| <= min(V_max, V_bus)` and draws `i_bus = (V_applied / V_bus) * i_actual`
    /// so `V_bus * i_bus == V_applied * i_actual` identically.
    InverterBus,
}

/// Frozen `Component` v1 bond-graph adapter for [`DcMotorSpec`] exposing
/// `Carrier::Power(ElectricalVoltageCurrent)`,
/// `Carrier::Power(RotationalTorqueAngularVelocity)`, and `Carrier::Heat` ports
/// (plus `position` and optional `ctrl` signal inputs).
///
/// Sign convention (power-inward per `fs-ports` Component v1):
/// - `electrical` (`EffortIn`): input `V` [V], output `i` [A] positive into motor (`P = V * i`).
/// - `shaft` (`FlowIn`): input `omega` [rad/s], output `-tau_total` [N·m] reaction torque on motor (`P = -tau_total * omega`).
/// - `heat` (`EffortIn`): input `T_port` [K] (`> 0`), output `Q_in` [W] positive into motor (`Q_in <= 0` rejects waste heat).
#[cfg(feature = "component")]
#[derive(Clone, Debug)]
pub struct DcMotorComponent {
    spec: DcMotorSpec,
    wiring: ElectricalPortMode,
    ctrl_width: usize,
    ports: Vec<PortSpec>,
}

#[cfg(feature = "component")]
impl DcMotorComponent {
    /// Admit a validated [`DcMotorSpec`], automatically choosing
    /// [`ElectricalPortMode::DirectTerminal`] for bare direct-voltage motors
    /// and [`ElectricalPortMode::InverterBus`] when PID, slew limiting, or `v_max`
    /// is configured.
    ///
    /// # Errors
    /// Propagates specification validation errors.
    pub fn new(spec: DcMotorSpec) -> Result<Self, ControlError> {
        spec.validate()?;
        let is_bare_terminal = spec.controller.mode == DcMotorControlMode::DirectVoltage
            && spec.controller.slew_max == 0.0
            && spec.controller.v_max.is_none();
        if is_bare_terminal {
            Self::direct_terminal(spec)
        } else {
            Self::inverter_bus(spec)
        }
    }

    /// Construct explicitly in 4-port [`ElectricalPortMode::DirectTerminal`] mode
    /// (inputs: `[V_term, omega, T_port, position]`; outputs: `[i_actual, -tau_total, Q_in]`).
    ///
    /// # Errors
    /// Refuses specs with `TorquePid`, `slew_max > 0`, or `v_max.is_some()`.
    pub fn direct_terminal(spec: DcMotorSpec) -> Result<Self, ControlError> {
        spec.validate()?;
        if spec.controller.mode != DcMotorControlMode::DirectVoltage
            || spec.controller.slew_max > 0.0
            || spec.controller.v_max.is_some()
        {
            return Err(ControlError::InvalidParameter {
                what: "DirectTerminal requires DirectVoltage with no slew_max or v_max; use inverter_bus",
            });
        }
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
                StableId::new("position").expect("static port id"),
                NonZeroUsize::MIN,
            ),
        ];
        Ok(Self {
            spec,
            wiring: ElectricalPortMode::DirectTerminal,
            ctrl_width: 0,
            ports,
        })
    }

    /// Construct explicitly in 5-port [`ElectricalPortMode::InverterBus`] mode
    /// (inputs: `[V_bus, omega, T_port, position, ctrl...]`; outputs: `[i_bus, -tau_total, Q_in]`).
    ///
    /// `ctrl` has width `1` (`[v_cmd]`) for `DirectVoltage` and width `3`
    /// (`[u_pos, u_vel, u_ff]`) for `TorquePid`.
    ///
    /// # Errors
    /// Propagates specification validation errors.
    pub fn inverter_bus(spec: DcMotorSpec) -> Result<Self, ControlError> {
        spec.validate()?;
        let ctrl_width = match spec.controller.mode {
            DcMotorControlMode::DirectVoltage => 1,
            DcMotorControlMode::TorquePid => 3,
        };
        let cw = NonZeroUsize::new(ctrl_width).expect("nonzero ctrl width");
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
                StableId::new("position").expect("static port id"),
                NonZeroUsize::MIN,
            ),
            PortSpec::signal_in(StableId::new("ctrl").expect("static port id"), cw),
        ];
        Ok(Self {
            spec,
            wiring: ElectricalPortMode::InverterBus,
            ctrl_width,
            ports,
        })
    }

    /// Borrow the underlying [`DcMotorSpec`].
    #[must_use]
    pub const fn spec(&self) -> &DcMotorSpec {
        &self.spec
    }

    /// Active electrical port wiring mode.
    #[must_use]
    pub const fn wiring(&self) -> ElectricalPortMode {
        self.wiring
    }

    /// Convenience forwarder to [`DcMotorSpec::initial_state`].
    ///
    /// # Errors
    /// Propagates validation errors.
    pub fn initial_state(&self) -> Result<DcMotorState, ControlError> {
        self.spec.initial_state()
    }

    fn expected_input_len(&self) -> usize {
        4 + self.ctrl_width
    }

    fn unpack_inputs(
        &self,
        inputs: &[f64],
    ) -> Result<(DcMotorCommand, f64, f64, f64, Option<f64>), ControlError> {
        if inputs.len() != self.expected_input_len() {
            return Err(ControlError::InvalidSample {
                what: "DcMotorComponent input vector length mismatch",
            });
        }
        if inputs.iter().any(|x| !x.is_finite()) {
            return Err(ControlError::InvalidSample {
                what: "DcMotorComponent input contains non-finite value",
            });
        }
        let elec = inputs[0];
        let omega = inputs[1];
        let t_port = inputs[2];
        let pos = inputs[3];
        match self.wiring {
            ElectricalPortMode::DirectTerminal => {
                Ok((DcMotorCommand::voltage(elec), pos, omega, t_port, None))
            }
            ElectricalPortMode::InverterBus => {
                if elec <= 0.0 {
                    return Err(ControlError::InvalidSample {
                        what: "InverterBus electrical port V_bus must be > 0 V",
                    });
                }
                let cmd = match self.spec.controller.mode {
                    DcMotorControlMode::DirectVoltage => DcMotorCommand::voltage(inputs[4]),
                    DcMotorControlMode::TorquePid => {
                        DcMotorCommand::pid(inputs[4], inputs[5], inputs[6])
                    }
                };
                Ok((cmd, pos, omega, t_port, Some(elec)))
            }
        }
    }

    /// Map compact 3×N_in output-port Jacobian rows for `(elec_out, shaft_out, heat_out)`.
    fn port_jacobian_rows(
        &self,
        old: &DcMotorState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<[[f64; 7]; 3], ControlError> {
        let (cmd, pos, omega, t_port, bus_cap) = self.unpack_inputs(inputs)?;
        let d = self
            .spec
            .derivatives_with_bus_cap(old, dt_s, cmd, pos, omega, t_port, bus_cap)?;

        let mut jac = [[0.0_f64; 7]; 3];
        match self.wiring {
            ElectricalPortMode::DirectTerminal => {
                // inputs: [0: V_term (basis 0), 1: omega (5), 2: T_port (6), 3: pos (4)]
                let map = [0usize, 5, 6, 4];
                for (col, &b) in map.iter().enumerate() {
                    jac[0][col] = d.d_current[b];
                    jac[1][col] = -d.d_torque_total[b];
                    jac[2][col] = d.d_heat_port_in[b];
                }
            }
            ElectricalPortMode::InverterBus => {
                let v_bus = inputs[0];
                let inv_vb = 1.0 / v_bus;
                let v_app = d.output.voltage_applied_v;
                let i_act = d.output.current_a;
                let duty = v_app * inv_vb;

                // Col 0: V_bus (basis 7) — quotient rule on i_bus = (v_app / v_bus) * i_act.
                jac[0][0] = ((d.d_voltage_applied[7] * i_act + v_app * d.d_current[7])
                    - duty * i_act)
                    * inv_vb;
                jac[1][0] = -d.d_torque_total[7];
                jac[2][0] = d.d_heat_port_in[7];

                // Remaining columns map directly into basis indices.
                let (cols, count): ([usize; 6], usize) = match self.spec.controller.mode {
                    DcMotorControlMode::DirectVoltage => ([5, 6, 4, 0, 0, 0], 4),
                    DcMotorControlMode::TorquePid => ([5, 6, 4, 1, 2, 3], 6),
                };
                for k in 0..count {
                    let b = cols[k];
                    let col = 1 + k;
                    jac[0][col] =
                        (d.d_voltage_applied[b] * i_act + v_app * d.d_current[b]) * inv_vb;
                    jac[1][col] = -d.d_torque_total[b];
                    jac[2][col] = d.d_heat_port_in[b];
                }
            }
        }
        Ok(jac)
    }
}

#[cfg(feature = "component")]
fn poll(cx: &Cx<'_>) -> Result<(), ControlError> {
    cx.checkpoint().map_err(|_| ControlError::Cancelled)
}

#[cfg(feature = "component")]
impl Component for DcMotorComponent {
    type State = DcMotorState;
    type Error = ControlError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-control::dcmotor::DcMotorComponent",
        state_family: "dc-motor",
        schema_grammar: "active optional slots in fixed canonical order [slew, integral, temperature_k, bristle_rad, current_a]; unused trailing slots zero",
        codec_grammar: "u64 words: num_slots (0..=5), followed by num_slots IEEE-754 f64 bit patterns (-0.0 normalized to +0.0)",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, state: &DcMotorState) -> Result<f64, ControlError> {
        self.spec.stored_energy_j(state)
    }

    fn propose(
        &self,
        old: &DcMotorState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut DcMotorState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ControlError> {
        poll(cx)?;
        if outputs.len() != 3 {
            return Err(ControlError::InvalidSample {
                what: "DcMotorComponent output vector width must be 3",
            });
        }
        let (cmd, pos, omega, t_port, bus_cap) = self.unpack_inputs(inputs)?;
        let out = self
            .spec
            .step_with_bus_cap(old, dt_s, cmd, pos, omega, t_port, bus_cap, new)?;
        poll(cx)?;

        let elec_out = match self.wiring {
            ElectricalPortMode::DirectTerminal => out.current_a,
            ElectricalPortMode::InverterBus => (out.voltage_applied_v / inputs[0]) * out.current_a,
        };
        let shaft_out = -out.torque_total_nm;
        let heat_out = out.heat_port_in_w;

        outputs[0] = elec_out;
        outputs[1] = shaft_out;
        outputs[2] = heat_out;

        // Recompute exact wire energy matching PortSpec::energy_in_j summation order.
        let e_elec = dt_s * (inputs[0] * elec_out);
        let e_shaft = dt_s * (omega * shaft_out);
        let e_heat = dt_s * heat_out;
        let wire_energy_in_j = e_elec + e_shaft + e_heat;
        let numerical_loss_j = wire_energy_in_j - out.stored_change_j;
        let entropy_generated_j_per_k = (out.dissipated_j / t_port).max(0.0);
        let scale = (wire_energy_in_j.abs()
            + e_elec.abs()
            + e_shaft.abs()
            + e_heat.abs()
            + out.stored_change_j.abs()
            + out.dissipated_j.abs()
            + numerical_loss_j.abs())
        .max(1.0);
        let energy_tolerance_j = 32.0 * f64::EPSILON * scale;

        if !numerical_loss_j.is_finite() || !entropy_generated_j_per_k.is_finite() {
            return Err(ControlError::NumericalRange {
                what: "DcMotorComponent receipt value is non-finite",
            });
        }

        Ok(Proposal::Step(Receipt {
            stored_change_j: out.stored_change_j,
            dissipated_j: out.dissipated_j,
            numerical_loss_j,
            entropy_generated_j_per_k,
            energy_tolerance_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }

    fn encode_state(&self, state: &DcMotorState, words: &mut Vec<u64>) -> bool {
        state.encode_words(&self.spec, words)
    }

    fn decode_state(&self, words: &[u64]) -> Option<DcMotorState> {
        DcMotorState::decode_words(&self.spec, words)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        self.spec.identity_words(words);
        words.push(match self.wiring {
            ElectricalPortMode::DirectTerminal => 0,
            ElectricalPortMode::InverterBus => 1,
        });
    }
}

#[cfg(feature = "component")]
impl PortTangent for DcMotorComponent {
    fn jvp(
        &self,
        old: &DcMotorState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ControlError> {
        poll(cx)?;
        let n_in = self.expected_input_len();
        if d_inputs.len() != n_in || d_outputs.len() != 3 || d_inputs.iter().any(|x| !x.is_finite())
        {
            return Err(ControlError::InvalidSample {
                what: "DcMotorComponent JVP requires finite directions matching port widths",
            });
        }
        let jac = self.port_jacobian_rows(old, dt_s, inputs)?;
        let mut out_tmp = [0.0_f64; 3];
        for r in 0..3 {
            let mut sum = 0.0_f64;
            for c in 0..n_in {
                sum += jac[r][c] * d_inputs[c];
            }
            if !sum.is_finite() {
                return Err(ControlError::NumericalRange {
                    what: "DcMotorComponent JVP overflowed",
                });
            }
            out_tmp[r] = sum;
        }
        poll(cx)?;
        d_outputs.copy_from_slice(&out_tmp);
        Ok(())
    }

    fn vjp(
        &self,
        old: &DcMotorState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ControlError> {
        poll(cx)?;
        let n_in = self.expected_input_len();
        if bar_outputs.len() != 3
            || bar_inputs.len() != n_in
            || bar_outputs.iter().any(|x| !x.is_finite())
        {
            return Err(ControlError::InvalidSample {
                what: "DcMotorComponent VJP requires finite cotangents matching port widths",
            });
        }
        let jac = self.port_jacobian_rows(old, dt_s, inputs)?;
        let mut bar_tmp = [0.0_f64; 7];
        for c in 0..n_in {
            let sum = jac[0][c] * bar_outputs[0]
                + jac[1][c] * bar_outputs[1]
                + jac[2][c] * bar_outputs[2];
            if !sum.is_finite() {
                return Err(ControlError::NumericalRange {
                    what: "DcMotorComponent VJP overflowed",
                });
            }
            bar_tmp[c] = sum;
        }
        poll(cx)?;
        bar_inputs.copy_from_slice(&bar_tmp[..n_in]);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Internal deterministic math helpers
// ---------------------------------------------------------------------------

#[inline]
fn canonical_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

fn push_opt_f64(words: &mut Vec<u64>, val: Option<f64>) {
    match val {
        None => {
            words.push(0);
            words.push(0);
        }
        Some(v) => {
            words.push(1);
            words.push(canonical_zero(v).to_bits());
        }
    }
}

/// Combine optional controller `v_max` and optional inverter `bus_cap`.
/// Returns `Some((effective_limit, is_bus_limited))`.
fn combine_voltage_limit(v_max: Option<f64>, bus_cap: Option<f64>) -> Option<(f64, bool)> {
    match (v_max, bus_cap) {
        (None, None) => None,
        (Some(vm), None) => Some((vm, false)),
        (None, Some(vb)) => Some((vb, true)),
        (Some(vm), Some(vb)) => {
            if vb < vm {
                Some((vb, true))
            } else {
                Some((vm, false))
            }
        }
    }
}

/// Exact ZOH update for the LuGre bristle ODE `dz/dt = a * z + v`,
/// `a = -sigma0 * |v| / max(MIN_STRIBECK_FORCE, g(v)) <= 0`.
fn lugre_zoh_step(z_old: f64, v: f64, h: f64, lugre: &LugreParams) -> (f64, f64, f64) {
    let g_raw = DcMotorSpec::lugre_stribeck(v, lugre);
    let g = g_raw.max(MIN_STRIBECK_FORCE);
    let a = -lugre.sigma0 * v.abs() / g;
    let x = a * h;
    let z_next = if x.abs() <= 1.0e-12 {
        let phi1 = 1.0 + 0.5 * x + (x * x) / 6.0;
        z_old + h * phi1 * (a * z_old + v)
    } else {
        let em1 = det::expm1(x);
        let e = if x < -1.0 { det::exp(x) } else { 1.0 + em1 };
        e * z_old + (em1 / a) * v
    };
    (z_next, a, g)
}

/// Analytical velocity derivatives `(d(tau_lugre)/dv, d(p_lugre_diss)/dv)` matching
/// [`lugre_zoh_step`] for both `act_early == false` and `act_early == true`.
fn lugre_velocity_derivatives(
    z_old: f64,
    v: f64,
    h: f64,
    lugre: &LugreParams,
    act_early: bool,
) -> (f64, f64) {
    let g_raw = DcMotorSpec::lugre_stribeck(v, lugre);
    let g = g_raw.max(MIN_STRIBECK_FORCE);
    let a = -lugre.sigma0 * v.abs() / g;
    let (z_next, _, _) = lugre_zoh_step(z_old, v, h, lugre);
    let z_mid = 0.5 * (z_old + z_next);

    let (ap, dz_next_dv) = if v == 0.0 {
        (0.0, h)
    } else {
        let s = if v > 0.0 { 1.0 } else { -1.0 };
        let gp = if g_raw > MIN_STRIBECK_FORCE {
            let ratio = v / lugre.v_stribeck;
            let decay = det::exp(-(ratio * ratio));
            (lugre.f_static - lugre.f_coulomb)
                * decay
                * (-2.0 * v / (lugre.v_stribeck * lugre.v_stribeck))
        } else {
            0.0
        };
        let ap_val = -lugre.sigma0 * (s * g - v.abs() * gp) / (g * g);
        let x = a * h;
        let dz_dv = if x.abs() <= 1.0e-7 {
            let phi1 = 1.0 + x * (0.5 + x * (1.0 / 6.0 + x / 24.0));
            let dphi1 = 0.5 + x * (1.0 / 3.0 + x * 0.125);
            let zdot_old = a * z_old + v;
            let dzdot_old = ap_val * z_old + 1.0;
            h * (dphi1 * (ap_val * h) * zdot_old + phi1 * dzdot_old)
        } else {
            let em1 = det::expm1(x);
            let e = if x < -1.0 { det::exp(x) } else { 1.0 + em1 };
            let c = em1 / a;
            let dc_da = (h * e * a - em1) / (a * a);
            (h * e * z_old + dc_da * v) * ap_val + c
        };
        (ap_val, dz_dv)
    };

    let (z_eval, dz_eval_dv) = if act_early {
        (z_next, dz_next_dv)
    } else {
        (z_old, 0.0)
    };
    let z_dot_eval = a * z_eval + v;
    let dz_dot_eval_dv = ap * z_eval + a * dz_eval_dv + 1.0;
    let dtau_dv = -(lugre.sigma0 * dz_eval_dv + lugre.sigma1 * dz_dot_eval_dv);

    let dz_mid_dv = 0.5 * dz_next_dv;
    let dp_dv = -lugre.sigma0 * (ap * z_mid * z_mid + 2.0 * a * z_mid * dz_mid_dv)
        + 2.0 * lugre.sigma1 * z_dot_eval * dz_dot_eval_dv;
    (dtau_dv, dp_dv)
}
