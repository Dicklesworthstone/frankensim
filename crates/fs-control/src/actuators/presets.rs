//! Ergonomic SI-typed actuator presets built over the orthogonal
//! [`ActivationDyn`] × [`ForceLaw`] decomposition (MuJoCo 4.1.1
//! `src/user/user_api.cc:1684-1932`).

use core::f64::consts::FRAC_PI_4;

use crate::ControlError;
use crate::actuators::muscle::{MuscleDynParams, MuscleForceParams};
use crate::actuators::{
    ActivationDyn, ActuatorSpec, BiasLaw, ForceLaw, GainLaw, PidInputSpec, So3InputChart,
    dampratio_to_kv,
};

/// Direct effort actuator (`force = gain * ctrl`, `ActivationDyn::None`).
///
/// Use `gain = 1.0` when the transmission carries the gear ratio.
pub fn motor(gain: f64) -> Result<ActuatorSpec, ControlError> {
    ActuatorSpec::new(
        ActivationDyn::None,
        ForceLaw {
            gain: GainLaw::Fixed(gain),
            bias: BiasLaw::None,
        },
    )
}

/// Proportional-derivative position servo:
/// `force = kp * (u - length) - kv * velocity`.
///
/// When `time_const_s` is `Some(tau)` with `tau > 0`, installs
/// [`ActivationDyn::FilterExact`] so the setpoint filter is unconditionally
/// stable for `h >> tau`. `Some(0.0)` maps to [`ActivationDyn::None`]; negative
/// values are refused (`mjs_setToPosition`).
pub fn position(kp: f64, kv: f64, time_const_s: Option<f64>) -> Result<ActuatorSpec, ControlError> {
    if !(kp.is_finite() && kp >= 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "position actuator kp must be finite and nonnegative",
        });
    }
    if !(kv.is_finite() && kv >= 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "position actuator kv must be finite and nonnegative",
        });
    }
    let dyn_law = match time_const_s {
        None => ActivationDyn::None,
        Some(tau) if tau == 0.0 => ActivationDyn::None,
        Some(tau) if tau.is_finite() && tau > 0.0 => ActivationDyn::FilterExact {
            time_const_s: tau,
            act_range: None,
        },
        Some(_) => {
            return Err(ControlError::InvalidParameter {
                what: "position actuator time_const_s must be finite and nonnegative",
            });
        }
    };
    ActuatorSpec::new(
        dyn_law,
        ForceLaw {
            gain: GainLaw::Fixed(kp),
            bias: BiasLaw::Affine {
                constant: 0.0,
                kp: -kp,
                kv: -kv,
            },
        },
    )
}

/// Position servo whose derivative gain is derived from dimensionless
/// `dampratio` (`zeta`) and `qpos0` `reflected_mass`:
/// `kv = 2 * dampratio * sqrt(kp * reflected_mass)`.
pub fn position_dampratio(
    kp: f64,
    dampratio: f64,
    reflected_mass: f64,
    time_const_s: Option<f64>,
) -> Result<ActuatorSpec, ControlError> {
    let kv = dampratio_to_kv(kp, dampratio, reflected_mass)?;
    position(kp, kv, time_const_s)
}

/// Proportional velocity servo: `force = kv * (ctrl - velocity)`.
pub fn velocity(kv: f64) -> Result<ActuatorSpec, ControlError> {
    if !(kv.is_finite() && kv >= 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "velocity actuator kv must be finite and nonnegative",
        });
    }
    ActuatorSpec::new(
        ActivationDyn::None,
        ForceLaw {
            gain: GainLaw::Fixed(kv),
            bias: BiasLaw::Affine {
                constant: 0.0,
                kp: 0.0,
                kv: -kv,
            },
        },
    )
}

/// Integrated velocity actuator (`Integrator` + `Position`, `mjs_setToIntVelocity`):
/// integrates velocity command `da/dt = ctrl` (clamped to `act_range`) into a
/// position setpoint tracked by `force = kp * (a - length) - kv * velocity`.
pub fn int_velocity(
    kp: f64,
    kv: f64,
    act_range: Option<[f64; 2]>,
) -> Result<ActuatorSpec, ControlError> {
    if !(kp.is_finite() && kp >= 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "int_velocity kp must be finite and nonnegative",
        });
    }
    if !(kv.is_finite() && kv >= 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "int_velocity kv must be finite and nonnegative",
        });
    }
    ActuatorSpec::new(
        ActivationDyn::Integrator { act_range },
        ForceLaw {
            gain: GainLaw::Fixed(kp),
            bias: BiasLaw::Affine {
                constant: 0.0,
                kp: -kp,
                kv: -kv,
            },
        },
    )
}

/// Integrated velocity actuator with `kv = 2 * dampratio * sqrt(kp * reflected_mass)`.
pub fn int_velocity_dampratio(
    kp: f64,
    dampratio: f64,
    reflected_mass: f64,
    act_range: Option<[f64; 2]>,
) -> Result<ActuatorSpec, ControlError> {
    let kv = dampratio_to_kv(kp, dampratio, reflected_mass)?;
    int_velocity(kp, kv, act_range)
}

/// Controlled viscous damper: `force = -kv * velocity * ctrl` with passive
/// nonnegative control clamp `[0.0, ctrl_max]` (`mjs_setToDamper`).
pub fn damper(kv: f64, ctrl_max: f64) -> Result<ActuatorSpec, ControlError> {
    if !(kv.is_finite() && kv >= 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "damper kv must be finite and nonnegative",
        });
    }
    if !(ctrl_max.is_finite() && ctrl_max >= 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "damper ctrl_max must be finite and nonnegative",
        });
    }
    ActuatorSpec::new(
        ActivationDyn::None,
        ForceLaw {
            gain: GainLaw::Affine {
                constant: 0.0,
                kp: 0.0,
                kv: -kv,
            },
            bias: BiasLaw::None,
        },
    )?
    .with_ctrl_range([0.0, ctrl_max])
}

/// Pneumatic or hydraulic cylinder (`Filter` + bore `area_m2` + constant bias `bias_n`,
/// `mjs_setToCylinder`): `da/dt = (ctrl - a) / time_const_s`,
/// `force = area_m2 * a + bias_n`.
///
/// Uses explicit Euler [`ActivationDyn::Filter`] matching MuJoCo's `mjs_setToCylinder`.
/// For unconditional stability at large timesteps (`dt_s > 2 * time_const_s`), use
/// [`cylinder_exact`].
pub fn cylinder(
    time_const_s: f64,
    area_m2: f64,
    bias_n: f64,
) -> Result<ActuatorSpec, ControlError> {
    cylinder_with_exact(time_const_s, area_m2, bias_n, false)
}

/// Exact-exponential pneumatic or hydraulic cylinder (`FilterExact` + bore `area_m2`
/// + constant bias `bias_n`): integrates `da/dt = (ctrl - a) / time_const_s`
/// analytically via `exp(-dt_s / time_const_s)`, avoiding explicit-Euler blow-up
/// when `dt_s > 2 * time_const_s`.
pub fn cylinder_exact(
    time_const_s: f64,
    area_m2: f64,
    bias_n: f64,
) -> Result<ActuatorSpec, ControlError> {
    cylinder_with_exact(time_const_s, area_m2, bias_n, true)
}

fn cylinder_with_exact(
    time_const_s: f64,
    area_m2: f64,
    bias_n: f64,
    exact: bool,
) -> Result<ActuatorSpec, ControlError> {
    if !(time_const_s.is_finite() && time_const_s > 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "cylinder time_const_s must be finite and strictly positive",
        });
    }
    if !(area_m2.is_finite() && area_m2 >= 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "cylinder area_m2 must be finite and nonnegative",
        });
    }
    if !bias_n.is_finite() {
        return Err(ControlError::InvalidParameter {
            what: "cylinder bias_n must be finite",
        });
    }
    let dyn_law = if exact {
        ActivationDyn::FilterExact {
            time_const_s,
            act_range: None,
        }
    } else {
        ActivationDyn::Filter {
            time_const_s,
            act_range: None,
        }
    };
    ActuatorSpec::new(
        dyn_law,
        ForceLaw {
            gain: GainLaw::Fixed(area_m2),
            bias: BiasLaw::Affine {
                constant: bias_n,
                kp: 0.0,
                kv: 0.0,
            },
        },
    )
}

/// Construct a [`cylinder`] preset from circular bore `diameter_m`
/// (`area = pi / 4 * diameter_m^2`).
///
/// For unconditional stability at `dt_s > 2 * time_const_s`, use
/// [`cylinder_exact_from_diameter`].
pub fn cylinder_from_diameter(
    time_const_s: f64,
    diameter_m: f64,
    bias_n: f64,
) -> Result<ActuatorSpec, ControlError> {
    let area = bore_area_from_diameter(diameter_m)?;
    cylinder(time_const_s, area, bias_n)
}

/// Construct a [`cylinder_exact`] preset from circular bore `diameter_m`
/// (`area = pi / 4 * diameter_m^2`).
pub fn cylinder_exact_from_diameter(
    time_const_s: f64,
    diameter_m: f64,
    bias_n: f64,
) -> Result<ActuatorSpec, ControlError> {
    let area = bore_area_from_diameter(diameter_m)?;
    cylinder_exact(time_const_s, area, bias_n)
}

fn bore_area_from_diameter(diameter_m: f64) -> Result<f64, ControlError> {
    if !(diameter_m.is_finite() && diameter_m >= 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "cylinder diameter_m must be finite and nonnegative",
        });
    }
    let area = FRAC_PI_4 * diameter_m * diameter_m;
    if !area.is_finite() {
        return Err(ControlError::NumericalRange {
            what: "cylinder bore area",
        });
    }
    Ok(area)
}

/// Millard et al. (2013) muscle actuator preset (`mjs_setToMuscle`), with
/// excitation clamped to `[0.0, 1.0]`.
pub fn muscle(
    dyn_params: MuscleDynParams,
    force_params: MuscleForceParams,
) -> Result<ActuatorSpec, ControlError> {
    dyn_params.validate()?;
    force_params.validate()?;
    ActuatorSpec::new(
        ActivationDyn::Muscle(dyn_params),
        ForceLaw {
            gain: GainLaw::Muscle(force_params),
            bias: BiasLaw::Muscle(force_params),
        },
    )?
    .with_ctrl_range([0.0, 1.0])
}

/// Unidirectional adhesion actuator (`force = gain_n * ctrl >= 0`, clamped to
/// `[0.0, ctrl_max]`), paired with `fs_mbd::articulated::transmission::Transmission::BodyAdhesion`
/// (`mjs_setToAdhesion`).
pub fn adhesion(gain_n: f64, ctrl_max: f64) -> Result<ActuatorSpec, ControlError> {
    if !(gain_n.is_finite() && gain_n >= 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "adhesion gain_n must be finite and nonnegative",
        });
    }
    if !(ctrl_max.is_finite() && ctrl_max >= 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "adhesion ctrl_max must be finite and nonnegative",
        });
    }
    ActuatorSpec::new(
        ActivationDyn::None,
        ForceLaw {
            gain: GainLaw::Fixed(gain_n),
            bias: BiasLaw::None,
        },
    )?
    .with_ctrl_range([0.0, ctrl_max])
}

/// PID position/velocity/feedforward servo with optional setpoint slew-rate
/// limit and integral anti-windup (`mjs_setToPID`).
pub fn pid(
    kp: f64,
    kv: f64,
    ki: f64,
    integral_max: Option<f64>,
    slew_rate_max: Option<f64>,
    input_spec: PidInputSpec,
) -> Result<ActuatorSpec, ControlError> {
    if !(kp.is_finite() && kp >= 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "pid kp must be finite and nonnegative",
        });
    }
    if !(kv.is_finite() && kv >= 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "pid kv must be finite and nonnegative",
        });
    }
    if !(ki.is_finite() && ki >= 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "pid ki must be finite and nonnegative",
        });
    }
    let dyn_law = if ki > 0.0 || slew_rate_max.is_some() {
        ActivationDyn::Pid {
            ki,
            integral_max: if ki > 0.0 { integral_max } else { None },
            slew_rate_max,
        }
    } else {
        ActivationDyn::None
    };
    ActuatorSpec::new(
        dyn_law,
        ForceLaw {
            gain: GainLaw::Pid {
                kp,
                kv,
                ki,
                input_spec,
            },
            bias: BiasLaw::None,
        },
    )
}

/// PID servo with derivative gain derived from `dampratio` and `reflected_mass`.
pub fn pid_dampratio(
    kp: f64,
    dampratio: f64,
    reflected_mass: f64,
    ki: f64,
    integral_max: Option<f64>,
    slew_rate_max: Option<f64>,
    input_spec: PidInputSpec,
) -> Result<ActuatorSpec, ControlError> {
    let kv = dampratio_to_kv(kp, dampratio, reflected_mass)?;
    pid(kp, kv, ki, integral_max, slew_rate_max, input_spec)
}

/// 3-output geodesic `SO(3)` orientation servo (`mjs_setToOrientation`):
/// `force = kp * log(q_cur^{-1} * q_tgt) - kv * velocity`.
pub fn so3_orientation(
    kp: f64,
    kv: f64,
    input_chart: So3InputChart,
) -> Result<ActuatorSpec, ControlError> {
    if !(kp.is_finite() && kp >= 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "so3_orientation kp must be finite and nonnegative",
        });
    }
    if !(kv.is_finite() && kv >= 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "so3_orientation kv must be finite and nonnegative",
        });
    }
    ActuatorSpec::new(
        ActivationDyn::None,
        ForceLaw {
            gain: GainLaw::So3Geodesic {
                kp,
                kv,
                constant_bias: [0.0; 3],
                input_chart,
            },
            bias: BiasLaw::None,
        },
    )
}

/// 3-output geodesic `SO(3)` orientation servo with derivative gain derived
/// from `dampratio` and `reflected_mass`.
pub fn so3_orientation_dampratio(
    kp: f64,
    dampratio: f64,
    reflected_mass: f64,
    input_chart: So3InputChart,
) -> Result<ActuatorSpec, ControlError> {
    let kv = dampratio_to_kv(kp, dampratio, reflected_mass)?;
    so3_orientation(kp, kv, input_chart)
}
