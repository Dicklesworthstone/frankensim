//! Lie-group integrators on `SO(3)`.
//!
//! Group and tangent ownership lives in `fs-ga`; this module owns only time
//! integration algorithms. Body angular velocity advances by right
//! multiplication, while space angular velocity advances by left
//! multiplication. Both conventions are named in the API rather than inferred
//! from an array multiplication order.

use core::f64::consts::{PI, TAU};
use fs_ga::{GaError, Quat, So3, So3Tangent, Vec3, so3_right_jacobian_inverse};
use fs_math::det;

#[path = "lie/error.rs"]
mod error;
pub use error::LieStepError;

#[path = "lie/free.rs"]
mod free;
use free::{momentum_from_velocity, velocity_from_momentum};
pub use free::{rigid_body_momentum_step, rigid_body_step, so3_body_exp_step, so3_space_exp_step};

/// Free rigid rotation retaining impulse tails through momentum and attitude.
#[path = "lie/compensated.rs"]
pub mod compensated;

#[path = "lie/held.rs"]
mod held;
pub use held::{rigid_body_spatial_torque_step, rigid_body_torque_step};

#[path = "lie/configuration_torque.rs"]
mod configuration_torque;
pub use configuration_torque::rigid_body_torque_function_step;

#[path = "lie/gyrostat.rs"]
pub mod gyrostat;

/// Prepared full-inertia viscous torque and separate mechanical work accounts.
#[path = "lie/viscous.rs"]
pub mod viscous;

/// Map body angular velocity to the rate of the principal rotation vector.
/// Angles beyond π wrap modulo `2π` into `(-π, π]` about the same axis.
/// To differentiate an unreduced rotation vector, use the `fs-ga` right
/// Jacobian inverse directly. Its nonzero full turns are singular.
///
/// # Errors
/// Refuses non-finite coordinates or unrepresentable magnitudes or rates.
pub fn so3_dexp_inv(rotation_vector: Vec3, omega_body: Vec3) -> Result<Vec3, LieStepError> {
    let theta = rotation_vector.norm();
    if !theta.is_finite() {
        return Err(LieStepError::InvalidParameter {
            context: "SO(3) rotation vector magnitude",
        });
    }
    let principal = if theta > PI {
        let angle = theta % TAU;
        let wrapped = if angle > PI { angle - TAU } else { angle };
        rotation_vector.scale(wrapped / theta)
    } else {
        rotation_vector
    };
    body_chart_rate(principal, omega_body)
}

/// Advance `R' = R [ω_body(t, R)]×` with one fixed RKMK4 step. The callback
/// receives the time and attitude of each stage. The accepted attitude is
/// composed on the right and its quaternion is renormalized once.
///
/// # Errors
/// Refuses a zero or non-finite step, non-finite stage data, and stages that
/// reach the first full turn of the chart anchored at `rotation`.
pub fn rkmk4_so3_step(
    rotation: So3,
    time: f64,
    h: f64,
    mut omega_body: impl FnMut(f64, So3) -> Vec3,
) -> Result<So3, LieStepError> {
    let (increment, _) = rkmk4(time, h, Vec3::default(), |time, increment, _| {
        let stage = rotation.body_plus(So3Tangent::new(increment))?;
        Ok((omega_body(time, stage), Vec3::default()))
    })?;
    rkmk4_attitude(rotation, increment)
}

/// Advance the attitude and body angular velocity of a torque-free rigid
/// body with diagonal principal inertia. Euler's equations for `omega_body`
/// share the four RK stages with the attitude's local rotation vector.
///
/// # Errors
/// Refuses nonpositive or non-finite inertia and the same step and chart
/// failures as [`rkmk4_so3_step`].
pub fn rkmk4_rigid_body_step(
    rotation: So3,
    omega_body: Vec3,
    inertia: Vec3,
    h: f64,
) -> Result<(So3, Vec3), LieStepError> {
    if ![inertia.x, inertia.y, inertia.z]
        .into_iter()
        .all(|moment| moment.is_finite() && moment > 0.0)
    {
        return Err(LieStepError::InvalidParameter {
            context: "rigid-body principal inertia",
        });
    }
    let x = (inertia.y - inertia.z) / inertia.x;
    let y = (inertia.z - inertia.x) / inertia.y;
    let z = (inertia.x - inertia.y) / inertia.z;
    let (increment, omega) = rkmk4(0.0, h, omega_body, |_, _, w| {
        Ok((w, Vec3::new(x * w.y * w.z, y * w.z * w.x, z * w.x * w.y)))
    })?;
    Ok((rkmk4_attitude(rotation, increment)?, omega))
}

fn rkmk4(
    time: f64,
    h: f64,
    state: Vec3,
    mut rates: impl FnMut(f64, Vec3, Vec3) -> Result<(Vec3, Vec3), LieStepError>,
) -> Result<(Vec3, Vec3), LieStepError> {
    let half = 0.5 * h;
    let middle = time + half;
    let end = time + h;
    if h == 0.0 || ![time, middle, end].into_iter().all(f64::is_finite) {
        return Err(LieStepError::InvalidParameter {
            context: "RKMK4 step time",
        });
    }
    let mut stage = |t, r, y| {
        check_rkmk4_chart(r)?;
        check_finite_vector(y, "RKMK4 stage state")?;
        let (omega, rate) = rates(t, r, y)?;
        check_finite_vector(rate, "RKMK4 stage rate")?;
        // All stages share the same chart. Wrapping just the derivative
        // would change the ODE for the stage coordinates on crossing π.
        Ok::<_, LieStepError>((body_chart_rate(r, omega)?, rate))
    };
    let (a, k1) = stage(time, Vec3::default(), state)?;
    let (b, k2) = stage(middle, a.scale(half), state + k1.scale(half))?;
    let (c, k3) = stage(middle, b.scale(half), state + k2.scale(half))?;
    let (d, k4) = stage(end, c.scale(h), state + k3.scale(h))?;
    let combine = |a: Vec3, b: Vec3, c: Vec3, d: Vec3| {
        a.scale(h / 6.0) + b.scale(h / 3.0) + c.scale(h / 3.0) + d.scale(h / 6.0)
    };
    let increment = combine(a, b, c, d);
    let next = state + combine(k1, k2, k3, k4);
    check_rkmk4_chart(increment)?;
    check_finite_vector(next, "RKMK4 final state")?;
    Ok((increment, next))
}

fn body_chart_rate(r: Vec3, omega: Vec3) -> Result<Vec3, LieStepError> {
    let inverse = so3_right_jacobian_inverse(So3Tangent::new(r))?;
    let rate = inverse.apply(omega);
    check_finite_vector(rate, "SO(3) rotation-vector rate")?;
    Ok(rate)
}

fn check_rkmk4_chart(r: Vec3) -> Result<(), LieStepError> {
    let squared = r.dot(r);
    if !squared.is_finite() {
        return Err(LieStepError::InvalidParameter {
            context: "RKMK4 rotation-vector magnitude",
        });
    }
    if squared >= TAU * TAU {
        return Err(GaError::IllConditioned {
            context: "RKMK4 rotation-vector chart",
            measure: det::sqrt(squared),
            limit: TAU,
        }
        .into());
    }
    Ok(())
}

fn check_finite_vector(value: Vec3, context: &'static str) -> Result<(), LieStepError> {
    if [value.x, value.y, value.z].into_iter().all(f64::is_finite) {
        Ok(())
    } else {
        Err(LieStepError::InvalidParameter { context })
    }
}

fn rkmk4_attitude(rotation: So3, increment: Vec3) -> Result<So3, LieStepError> {
    let rotation = rotation.body_plus(So3Tangent::new(increment))?;
    let Quat { w, x, y, z } = *rotation.as_quat();
    let norm = det::sqrt(w * w + x * x + y * y + z * z);
    Ok(So3::try_from_quat(Quat {
        w: w / norm,
        x: x / norm,
        y: y / norm,
        z: z / norm,
    })?)
}

fn torque_kick(momentum: Vec3, torque: Vec3, h: f64) -> Result<Vec3, LieStepError> {
    if ![torque.x, torque.y, torque.z]
        .iter()
        .all(|value| value.is_finite())
    {
        return Err(LieStepError::InvalidParameter {
            context: "rigid-body torque",
        });
    }
    Ok(Vec3::new(
        h.mul_add(torque.x, momentum.x),
        h.mul_add(torque.y, momentum.y),
        h.mul_add(torque.z, momentum.z),
    ))
}
