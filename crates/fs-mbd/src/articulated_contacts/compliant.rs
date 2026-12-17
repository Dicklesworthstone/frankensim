//! Unilateral Kelvin–Voigt contact with regularized Coulomb sliding.
//! The caller supplies the contact geometry and applies equal and opposite
//! forces at the common point. A free body against a fixed obstacle can
//! instead use the split impulse update. Neither path guarantees non-penetration.

use crate::articulated::contact_geometry::unit_normal;
use fs_ga::{Twist, Vec3};
use fs_tribo::TriboError;

/// Material parameters for one compliant interface.
#[derive(Clone, Copy, Debug)]
pub struct CompliantPointContact {
    /// Normal spring stiffness in N/m.
    pub stiffness_n_per_m: f64,
    /// Normal viscous coefficient in N s/m.
    pub damping_n_s_per_m: f64,
    /// Sliding friction coefficient.
    pub friction: f64,
    /// Slip speed at half the Coulomb limit in m/s.
    pub slip_speed_m_per_s: f64,
}

impl CompliantPointContact {
    fn checked_normal(self, normal: Vec3) -> Result<Vec3, TriboError> {
        if !(self.stiffness_n_per_m > 0.0
            && self.stiffness_n_per_m.is_finite()
            && self.damping_n_s_per_m >= 0.0
            && self.damping_n_s_per_m.is_finite()
            && self.friction >= 0.0
            && self.friction.is_finite()
            && self.slip_speed_m_per_s > 0.0
            && self.slip_speed_m_per_s.is_finite())
        {
            return Err(TriboError::InvalidInput {
                field: "compliant contact parameters",
            });
        }
        unit_normal(normal).map_err(|_| TriboError::InvalidInput {
            field: "contact normal",
        })
    }

    /// Force in N on A, given the outward normal from B to A and the
    /// velocity of A relative to B at the contact point in the same frame.
    /// An open gap or a non-compressive response carries no load.
    ///
    /// # Errors
    /// Refuses invalid material parameters, geometry or unrepresentable loads.
    pub fn force_on_a(
        self,
        penetration_m: f64,
        normal: Vec3,
        relative_velocity_m_per_s: Vec3,
    ) -> Result<Option<Vec3>, TriboError> {
        let n = self.checked_normal(normal)?;
        let v_n = relative_velocity_m_per_s.dot(n);
        if !penetration_m.is_finite() || !v_n.is_finite() {
            return Err(TriboError::InvalidInput {
                field: "contact kinematics",
            });
        }
        if penetration_m <= 0.0 {
            return Ok(None);
        }
        let load = self.stiffness_n_per_m * penetration_m - self.damping_n_s_per_m * v_n;
        if !load.is_finite() {
            return Err(TriboError::InvalidInput {
                field: "normal load",
            });
        }
        if load <= 0.0 {
            return Ok(None);
        }
        // F_t · v_t = -mu * load * |v_t|² / (|v_t| + v_reg) <= 0,
        // including zero slip without a speed cutoff or division by |v_t|.
        let slip = relative_velocity_m_per_s - n.scale(v_n);
        let denominator = slip.norm() + self.slip_speed_m_per_s;
        let force = n.scale(load) - slip.scale(self.friction * load / denominator);
        if !denominator.is_finite() || ![force.x, force.y, force.z].into_iter().all(f64::is_finite)
        {
            return Err(TriboError::NonFiniteVector {
                field: "contact force",
            });
        }
        Ok(Some(force))
    }

    /// Velocity increment of one free body touching a stationary surface.
    /// Supply the outward surface normal, COM-to-contact arm, and COM twist
    /// in the principal body frame. Geometry is frozen for this substep.
    /// Solve the normal direction implicitly, then damp the resulting slip
    /// along its direction. Other contacts and external loads are separate.
    ///
    /// # Errors
    /// Refuses invalid material, geometry, inertia, time or non-finite response.
    #[allow(clippy::too_many_arguments)]
    pub fn free_body_velocity_change(
        self,
        penetration_m: f64,
        normal: Vec3,
        arm_m: Vec3,
        velocity: Twist,
        mass_kg: f64,
        inertia_kg_m2: Vec3,
        step_s: f64,
    ) -> Result<Twist, TriboError> {
        let n = self.checked_normal(normal)?;
        let i = inertia_kg_m2;
        let invalid = || TriboError::InvalidInput {
            field: "free body contact response",
        };
        let at_point = |v: Twist| v.linear + v.angular.cross(arm_m);
        let v = at_point(velocity);
        let vn = v.dot(n);
        if ![mass_kg, i.x, i.y, i.z, step_s]
            .into_iter()
            .all(|x| x.is_finite() && x > 0.0)
            || !penetration_m.is_finite()
            || !vn.is_finite()
        {
            return Err(invalid());
        }
        if penetration_m <= 0.0 {
            return Ok(Twist::zero());
        }
        // Unit impulse along d gives linear change d/m and angular
        // change I^-1(r × d). Its speed at the point gives inverse mass.
        let response = |d: Vec3| {
            let r = arm_m.cross(d);
            Twist::new(
                Vec3::new(r.x / i.x, r.y / i.y, r.z / i.z),
                d.scale(1.0 / mass_kg),
            )
        };
        let normal_response = response(n);
        let wn = at_point(normal_response).dot(n);
        // Backward Euler: J = h [k δ - (c + h k)(vn + wn J)]_+.
        let drag = self.damping_n_s_per_m + step_s * self.stiffness_n_per_m;
        let denom = 1.0 + step_s * drag * wn;
        let impulse = step_s * (self.stiffness_n_per_m * penetration_m - drag * vn) / denom;
        if !denom.is_finite() || !impulse.is_finite() {
            return Err(invalid());
        }
        if impulse <= 0.0 {
            return Ok(Twist::zero());
        }
        let mut delta = normal_response.scale(impulse);
        let slip = n.cross((v + at_point(delta)).cross(n));
        let speed = slip.norm();
        if speed > 0.0 && self.friction > 0.0 {
            let tangent = unit_normal(slip).map_err(|_| invalid())?;
            let tangent_response = response(tangent);
            let wt = at_point(tangent_response).dot(tangent);
            let limit = self.friction * impulse;
            // Freeze the regularization denominator at the start of the
            // friction solve. This impulse cannot reverse scalar slip.
            let denom = speed + self.slip_speed_m_per_s + wt * limit;
            if !denom.is_finite() {
                return Err(invalid());
            }
            delta = delta.minus(tangent_response.scale(limit * (speed / denom)));
        }
        let a = delta.angular;
        let b = delta.linear;
        if ![speed, a.x, a.y, a.z, b.x, b.y, b.z]
            .into_iter()
            .all(f64::is_finite)
        {
            return Err(invalid());
        }
        Ok(delta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g0_light_body_matches_implicit_normal_balance_and_releases() -> Result<(), TriboError> {
        let contact = CompliantPointContact {
            stiffness_n_per_m: 2_800.0,
            damping_n_s_per_m: 75.0,
            friction: 0.35,
            slip_speed_m_per_s: 0.02,
        };
        let dt = 1.0 / 180.0;
        let mass = 0.02;
        let solve = |gap: f64, speed| {
            contact.free_body_velocity_change(
                -gap,
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
                Twist::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(speed, 0.2, 0.0)),
                mass,
                Vec3::new(1.0e-5, 1.0e-5, 1.0e-5),
                dt,
            )
        };
        let change = solve(-0.004, -1.0)?;
        let speed = change.linear.x - 1.0;
        let load = 2_800.0 * (0.004 - dt * speed) - 75.0 * speed;
        assert!((mass * change.linear.x - dt * load).abs() < 1.0e-14);
        assert!(change.linear.y < 0.0 && change.linear.y > -0.2);
        assert!(change.linear.y.abs() <= 0.35 * change.linear.x);
        assert_eq!(change.angular, Twist::zero().angular);
        assert_eq!(solve(0.001, -1.0)?, Twist::zero());
        assert_eq!(solve(-0.004, 1.0)?, Twist::zero());
        assert!(solve(f64::NAN, 0.0).is_err());
        Ok(())
    }
}
