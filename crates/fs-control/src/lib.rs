//! # fs-control — sampled plant control
//!
//! The synchronous current controller executes a fixed-period, power-invariant
//! d/q PI law against measured flux, shaft speeds and DC-link voltage. It emits
//! actual averaged three-phase leg duties together with a proposed integrator
//! state. The caller accepts that state only after the corresponding held-input
//! plant interval succeeds, so cancellation or a rejected interval is retryable.
//!
//! The outer speed controller requests signed torque within authored torque
//! and sampled motoring/regeneration power envelopes. A machine's original
//! constitutive law owns torque-to-current allocation and its achieved torque
//! supplies outer-loop anti-windup. Both proposed controller states are accepted
//! only with the successful plant interval. Authored sampled thermal derating
//! adjusts command capability; it does not provide hardware protection.
//! The optional `component` feature schedules the speed policy on the shared
//! composition kernel, holding each command across plant substeps. It assumes
//! an ideal torque actuator. Observers, gain synthesis and closed-loop
//! stability certification remain separate capabilities.
//!
//! [`history`] keeps a zero-allocation ring of time-stamped samples for
//! transport-delayed actuator commands and multi-rate sensors, with
//! zero-order-hold, linear and Catmull-Rom cubic Hermite readout and a
//! drift-free sampling phase. With `component`, `DelayedSignalComponent`
//! places one such channel on the composition kernel.

#![deny(unsafe_code)]

/// Fixed-period synchronous current control with physical inverter modulation.
pub mod synchronous;

/// Sampled-data control runtime: typed Clarke/Park convention battery, MTPA +
/// field-weakening allocation, superdense multirate scheduling, Q16.16 replay,
/// PLL/Kalman observers with fault-isolation receipts, and PO-23 stability honesty.
pub mod runtime;

/// Relative-shaft speed regulation with signed torque/power limits.
pub mod speed;

/// Authored sampled thermal command derating with an explicit trip latch.
pub mod thermal;

/// Zero-allocation sample history for delayed and multi-rate signals.
pub mod history;

/// Composable general actuator family (`ActivationDyn` × `ForceLaw`) with
/// ergonomic presets, Millard muscle curves, exact analytical derivatives, and
/// optional `Component` v1 adapter.
pub mod actuators;

/// Five-state lumped thermal DC motor model with datasheet parameterization,
/// exact-ZOH LuGre friction, exact-exponential current/thermal integration,
/// post-clamp cogging, and optional `Component` v1 bond-graph adapter.
pub mod dcmotor;

/// Electromechanical robotic drivetrain and gearbox models: harmonic / strain-wave
/// drives (KTE ripple, 3-stage/cubic flexspline compliance, Dahl hysteresis),
/// QDD planetary gearboxes (backlash deadzone, voltage-limited PMSM envelope),
/// planetary roller/ball screws with triangle-law crank-slider linkages, cycloidal
/// reducers, and series-elastic / Capstan-wrap tendon drives.
pub mod drivetrain;

/// Interactive simulation timeline (`SimHistory` branch-on-resume ring), real-time
/// `StepControl` pacer with divergence guard, OU exploration noise, and solver telemetry.
pub mod sim_control;

/// Inertia-normalized 3D interactive spring-damper drag perturbation (`mjv_perturb`).
pub mod perturb;

/// Sampled speed regulation and held commands on the composition kernel.
#[cfg(feature = "component")]
pub mod component;

/// Battery, inverter, synchronous motor and both control loops as one Component.
#[cfg(feature = "synchronous-drive")]
pub mod synchronous_drive;

/// Operating-point linearization, exact ZOH/Tustin discretization, dense matrix
/// eigen/stability primitives, and DARE / indefinite CARE Riccati solvers.
pub mod linearize;

/// Constrained finite-horizon Model Predictive Control (MPC) with DARE terminal
/// cost, fixed-budget dual QP solver, and certified optimizer error bound.
pub mod mpc;

/// Two-Riccati $H_\infty$ robust control synthesis (DGKF), mixed-sensitivity
/// loop shaping, independent frequency-domain verification, and loop margins.
pub mod hinf;

/// A refused controller construction or sample. No proposal is published on an
/// error, and no caller-owned state is modified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlError {
    /// An authored controller parameter is outside its documented domain.
    InvalidParameter {
        /// The physical parameter or constraint that failed.
        what: &'static str,
    },
    /// A sampled measurement, request or restored state is outside its domain.
    InvalidSample {
        /// The measurement or state constraint that failed.
        what: &'static str,
    },
    /// Finite inputs produced an unrepresentable intermediate or result.
    NumericalRange {
        /// The physical computation that cannot be represented.
        what: &'static str,
    },
    /// The cancellation callback requested refusal before publication.
    Cancelled,
}

impl std::fmt::Display for ControlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidParameter { what } => write!(f, "invalid controller parameter: {what}"),
            Self::InvalidSample { what } => write!(f, "invalid controller sample: {what}"),
            Self::NumericalRange { what } => write!(f, "controller numerical range: {what}"),
            Self::Cancelled => f.write_str("controller sample cancelled before publication"),
        }
    }
}

impl std::error::Error for ControlError {}
