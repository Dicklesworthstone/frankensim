//! Scalar-gap condensation of an arbitrary linear mechanical midpoint response.
//! Pressure and swept volume use the same signed projection. Gap/contact use
//! their own projection: modes that hardly move the slit can still sweep fluid.
use super::dynamic::ApertureDrive;
use super::paired::{PairedApertureLimits, PairedApertureSpec, Trial};
use super::viscous::StapleRecovery;
use crate::acoustic_realize::AcousticRealizeError;
use crate::unilateral_contact::distributed::ApertureContactStep;
use fs_dcontact::Obstacle;

pub(super) const MAX_MODES: usize = 32;
#[derive(Clone, Copy)]
pub(super) struct UniformTrial {
    pub velocity: [f64; MAX_MODES],
    /// The total mouth-to-bore drop: the bore sees it. It is also the blade's drive unless the staple recovers pressure.
    pub dp: f64,
    /// The drop across the opening itself, which drives the blade and fixes the jet: `dp` unless a staple recovers pressure.
    pub blade_dp: f64,
    pub residual: f64,
    pub scale: f64,
    pub evaluations: usize,
}
fn invalid(what: &'static str) -> AcousticRealizeError {
    AcousticRealizeError::InvalidDescription { what }
}

struct GapRefusals {
    budget: &'static str,
    bracket: &'static str,
    momentum: &'static str,
}

const MODAL_REFUSALS: GapRefusals = GapRefusals {
    budget: "uniform aperture nonlinear work budget exhausted",
    bracket: "uniform aperture root has no finite bracket",
    momentum: "uniform aperture has unresolved gap momentum",
};

const PAIRED_REFUSALS: GapRefusals = GapRefusals {
    budget: "paired aperture nonlinear work budget exhausted",
    bracket: "paired aperture root has no finite bracket",
    momentum: "paired aperture unresolved gap momentum balance",
};

/// Application-specific projections supply their own residual and scale.
/// Preserve the free trial, negative/positive endpoint order, expansion of
/// only the offending endpoint and the original midpoint acceptance order.
fn solve_gap<T>(
    initial: f64,
    initial_span: impl FnOnce() -> f64,
    mut trial: impl FnMut(f64) -> Result<T, AcousticRealizeError>,
    balance: impl Fn(&T) -> (f64, f64),
    limits: PairedApertureLimits,
    refusals: GapRefusals,
) -> Result<(T, usize), AcousticRealizeError> {
    let mut evaluations = 0;
    let mut evaluate = |velocity| {
        evaluations += 1;
        if evaluations > limits.max_evaluations {
            return Err(invalid(refusals.budget));
        }
        trial(velocity)
    };
    let residual = |trial: &T| balance(trial).0;
    let resolved = |trial: &T| {
        let (residual, scale) = balance(trial);
        residual.abs() <= limits.velocity_tolerance_m_s + limits.relative_tolerance * scale
    };
    let initial = evaluate(initial)?;
    if resolved(&initial) {
        return Ok((initial, evaluations));
    }

    let mut span = initial_span();
    let (mut lo, mut hi) = (-span, span);
    let (mut left, mut right) = (evaluate(lo)?, evaluate(hi)?);
    while residual(&left) > 0.0 || residual(&right) < 0.0 {
        span *= 2.0;
        if !span.is_finite() {
            return Err(invalid(refusals.bracket));
        }
        if residual(&left) > 0.0 {
            lo = -span;
            left = evaluate(lo)?;
        }
        if residual(&right) < 0.0 {
            hi = span;
            right = evaluate(hi)?;
        }
    }
    loop {
        if resolved(&left) {
            return Ok((left, evaluations));
        }
        if resolved(&right) {
            return Ok((right, evaluations));
        }
        let mid = f64::midpoint(lo, hi);
        if mid == lo || mid == hi {
            return Err(invalid(refusals.momentum));
        }
        let next = evaluate(mid)?;
        if resolved(&next) {
            return Ok((next, evaluations));
        }
        if residual(&next) < 0.0 {
            lo = mid;
            left = next;
        } else {
            hi = mid;
            right = next;
        }
    }
}

/// Condense v = free + mobility*(gap_shape*contact - pressure_area*dp).
/// The caller owns midpoint mechanics, material memories and final work checks.
/// Generalizes the paired-aperture root algorithm with explicit signed projections.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve(
    free: &[f64], mobility: &[f64], area: &[f64], gap_shape: &[f64],
    gap: f64, dt: f64, width: f64, rho: f64, z: f64, drive: ApertureDrive,
    limits: PairedApertureLimits, obstacle: &Obstacle,
    viscous_slit: Option<super::viscous::ViscousSlit>,
    staple: Option<StapleRecovery>,
) -> Result<UniformTrial, AcousticRealizeError> {
    let n = free.len();
    if n == 0 || n > MAX_MODES || [mobility.len(), area.len(), gap_shape.len()]
        .iter().any(|&len| len != n) {
        return Err(invalid("uniform aperture needs matching bounded modal projections"));
    }
    let mut pressure_response = [0.0; MAX_MODES];
    let mut contact_response = [0.0; MAX_MODES];
    for i in 0..n {
        pressure_response[i] = mobility[i]*area[i];
        contact_response[i] = mobility[i]*gap_shape[i];
    }
    solve_response(free, &pressure_response[..n], &contact_response[..n], area,
        gap_shape, gap, dt, width, rho, z, drive, limits, obstacle, viscous_slit, staple)
}

/// Same scalar contact/flow solve with an already condensed FULL mechanical
/// response: v = free + contact_response*F - pressure_response*dp. A symmetric
/// passive mechanical owner provides both columns from the SAME factorization.
/// Off-diagonal damping therefore does not need another Bernoulli/contact law.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_response(
    free: &[f64],
    pressure_response: &[f64],
    contact_response: &[f64],
    area: &[f64],
    gap_shape: &[f64],
    gap: f64,
    dt: f64,
    width: f64,
    rho: f64,
    z: f64,
    drive: ApertureDrive,
    limits: PairedApertureLimits,
    obstacle: &Obstacle,
    viscous_slit: Option<super::viscous::ViscousSlit>,
    staple: Option<StapleRecovery>,
) -> Result<UniformTrial, AcousticRealizeError> {
    let n = free.len();
    if n == 0 || n > MAX_MODES
        || [pressure_response.len(), contact_response.len(), area.len(), gap_shape.len()]
            .iter().any(|&len| len != n)
        || free.iter().chain(pressure_response).chain(contact_response).chain(area)
            .chain(gap_shape).any(|x| !x.is_finite()) {
        return Err(invalid("uniform aperture needs matching finite mechanical response columns"));
    }
    let contact = ApertureContactStep::new(obstacle, gap)
        .map_err(|e| AcousticRealizeError::Nonlinear(e.to_string()))?;
    let pressure_mobility = (0..n).map(|i| pressure_response[i]*area[i]).sum::<f64>();
    let denominator = 1.0 + z*pressure_mobility;
    if !pressure_mobility.is_finite() || pressure_mobility < 0.0
        || !denominator.is_finite() || denominator <= 0.0 {
        return Err(invalid("uniform aperture swept-flow response overflowed"));
    }
    let evaluate = |velocity: f64| -> Result<UniformTrial, AcousticRealizeError> {
        let next_gap = gap + dt*velocity;
        let force = contact.response(next_gap, velocity)
            .map_err(|e| AcousticRealizeError::Nonlinear(e.to_string()))?.force;
        let mut velocities = [0.0; MAX_MODES];
        let mut moving = drive.body_flow_m3_s;
        for i in 0..n {
            velocities[i] = free[i] + contact_response[i]*force;
            moving -= area[i]*velocities[i];
        }
        let source = (drive.upstream_pressure_pa - 2.0*drive.incoming_pressure_pa - z*moving)/denominator;
        let opening = f64::midpoint(gap, next_gap).max(0.0);
        // `blade_dp` drives the blade and sets the jet; `dp` is what the bore sees. They differ only by the staple's recovery.
        let (blade_dp, dp) = match (viscous_slit, staple) {
            (Some(law), Some(recovery)) => law.fixed_opening_pressure_drop_with_recovery(
                recovery, width, opening, rho, z/denominator, denominator, source)?,
            (Some(law), None) => {
                let dp = law.fixed_opening_pressure_drop(width, opening, rho, z/denominator, source)?;
                (dp, dp)
            }
            (None, Some(recovery)) => super::moving::fixed_opening_pressure_drop_with_recovery(
                recovery, width, opening, rho, z/denominator, denominator, source)?,
            (None, None) => {
                let dp = super::moving::fixed_opening_pressure_drop(width, opening, rho, z/denominator, source)?;
                (dp, dp)
            }
        };
        let mut residual = velocity;
        let mut scale = velocity.abs();
        for i in 0..n {
            velocities[i] -= pressure_response[i]*blade_dp;
            residual -= gap_shape[i]*velocities[i];
            scale += (gap_shape[i]*velocities[i]).abs() + (gap_shape[i]*free[i]).abs();
        }
        if ![velocity, next_gap, dp, blade_dp, residual, scale].iter().all(|x| x.is_finite())
            || velocities[..n].iter().any(|x| !x.is_finite()) {
            return Err(invalid("uniform aperture trial left the finite physical domain"));
        }
        Ok(UniformTrial {
            velocity: velocities,
            dp,
            blade_dp,
            residual,
            scale,
            evaluations: 0,
        })
    };
    let initial_velocity = free.iter().zip(gap_shape).map(|(v,g)| v*g).sum();
    let (mut accepted, evaluations) = solve_gap(
        initial_velocity,
        || free.iter().zip(gap_shape).map(|(v,g)| (v*g).abs()).sum::<f64>().max(0.01),
        evaluate, |t| (t.residual, t.scale), limits, MODAL_REFUSALS,
    )?;
    accepted.evaluations = evaluations;
    Ok(accepted)
}

/// Uniform opening with the original independent-blade reductions. Keeping
/// their multiplication and summation order also preserves the tolerance
/// scale, which determines the exact bisection trial accepted by this owner.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_paired(
    spec: &PairedApertureSpec, free: [f64; 2], mobility: [f64; 2],
    gap: f64, z: f64, drive: ApertureDrive, contact: &ApertureContactStep<'_>,
    viscous_slit: Option<super::viscous::ViscousSlit>,
) -> Result<Trial, AcousticRealizeError> {
    let b = spec.blades;
    let dt = spec.time_step_s;
    let pressure_mobility = (0..2).map(|i| mobility[i]*b[i].pressure_area_m2*b[i].pressure_area_m2).sum::<f64>();
    let denominator = 1.0 + z*pressure_mobility;
    if !denominator.is_finite() { return Err(invalid("paired swept-flow compliance overflowed")); }
    let evaluate = |velocity: f64| -> Result<Trial, AcousticRealizeError> {
        let next_gap = gap + dt*velocity;
        let force = contact.response(next_gap, velocity)
            .map_err(|error| AcousticRealizeError::Nonlinear(error.to_string()))?.force;
        let base = [free[0]+mobility[0]*force, free[1]+mobility[1]*force];
        let moving = drive.body_flow_m3_s - b[0].pressure_area_m2*base[0] - b[1].pressure_area_m2*base[1];
        let source = (drive.upstream_pressure_pa - 2.0*drive.incoming_pressure_pa - z*moving)/denominator;
        let opening = f64::midpoint(gap, next_gap).max(0.0);
        let dp = match viscous_slit {
            Some(law) => law.fixed_opening_pressure_drop(spec.width_m, opening,
                spec.density_kg_m3, z/denominator, source)?,
            None => super::moving::fixed_opening_pressure_drop(spec.width_m, opening,
                spec.density_kg_m3, z/denominator, source)?,
        };
        let velocities = [base[0]-mobility[0]*b[0].pressure_area_m2*dp,
            base[1]-mobility[1]*b[1].pressure_area_m2*dp];
        let residual = velocity - velocities[0] - velocities[1];
        let scale = velocity.abs() + velocities[0].abs() + velocities[1].abs()
            + free[0].abs() + free[1].abs();
        if ![velocity, next_gap, dp, residual, scale].iter().all(|x| x.is_finite()) {
            return Err(invalid("paired aperture trial left the finite physical domain"));
        }
        Ok(Trial { velocity: velocities, dp, residual, scale })
    };
    let (accepted, _) = solve_gap(
        free[0]+free[1], || (free[0].abs()+free[1].abs()).max(0.01),
        evaluate, |t| (t.residual, t.scale), spec.limits, PAIRED_REFUSALS,
    )?;
    Ok(accepted)
}
