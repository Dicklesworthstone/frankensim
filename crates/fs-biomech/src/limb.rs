//! Arm driving a handle along a straight guide, at fixed hand orientation.
//! Examples include a drawer pull, the carriage of a paper cutter and
//! a hand-operated pump. Coordinates are relative to the shoulder in
//! the plane of the arm. The guide is parallel to +x.
//!
//! This is a local effective mass and a force-limited velocity servo.
//! It omits gravity, convective terms and out-of-plane motion. Rate
//! limits constrain the command. An applied impulse can exceed them.

pub mod opposition;

#[derive(Clone, Copy)]
pub struct Arm {
    /// Shoulder to elbow, elbow to wrist (m).
    pub upper: f64,
    pub forearm: f64,
    /// Effective inertias of the two rotating links (kg m²).
    pub rotational_inertia: [f64; 2],
    /// Absolute rate limits of shoulder, elbow and wrist (rad/s).
    pub rate_limits: [f64; 3],
    /// Symmetric motor force limit (N) and velocity response time (s).
    pub force_limit: f64,
    pub response: f64,
}

include!("../../../data/anatomy/human/upper_limb.rs");

#[derive(Clone, Copy)]
pub struct Reach {
    /// Three successive joint rotations in radians.
    pub angles: [f64; 3],
    /// Largest hand speed allowed by the three joint rates (m/s).
    pub speed_limit: f64,
    /// Effective mass felt at the handle at this instant (kg).
    pub mass: f64,
    force_limit: f64,
    response: f64,
}

impl Arm {
    /// Solve the positive-elbow branch at the wrist, with a fixed absolute
    /// hand angle. `load` includes the hand and translating tool in kg.
    /// Reject unreachable positions, singular straight or folded arms and
    /// non-positive or non-finite parameters.
    pub fn reach(self, x: f64, y: f64, angle: f64, load: f64) -> Option<Reach> {
        let (h, f) = (self.upper, self.forearm);
        if [h, f, self.force_limit, self.response, load]
            .iter()
            .chain(&self.rotational_inertia)
            .chain(&self.rate_limits)
            .any(|&v| !v.is_finite() || v <= 0.)
        {
            return None;
        }
        let r2 = x * x + y * y;
        let cosine = (r2 - h * h - f * f) / (2. * h * f);
        if !(cosine.abs() < 1. && r2 > 0. && angle.is_finite()) {
            return None;
        }
        let elbow = cosine.acos();
        let (s, c) = elbow.sin_cos();
        let shoulder = y.atan2(x) - (f * s).atan2(h + f * c);
        let wrist = angle - shoulder - elbow;
        // Inverse Jacobian down the guide. The forearm rotates through
        // shoulder + elbow, the hand translates without rotating.
        let de = -x / (h * f * s);
        let ds = (-y - f * (f + h * c) * de) / r2;
        let dw = -ds - de;
        let [a, b, c] = self.rate_limits;
        let speed_limit = (a / ds.abs()).min(b / de.abs()).min(c / dw.abs());
        let [upper, lower] = self.rotational_inertia;
        let mass = load + upper * ds * ds + lower * (ds + de).powi(2);
        (mass.is_finite() && mass > 0. && speed_limit.is_finite() && speed_limit > 0.).then_some(
            Reach {
                angles: [shoulder, elbow, wrist],
                speed_limit,
                mass,
                force_limit: self.force_limit,
                response: self.response,
            },
        )
    }
}

impl Reach {
    /// Advance velocity along the guide (m/s). The external impulse
    /// (N s) acts in addition to the effort-limited motor. The caller
    /// advances position and reevaluates the local Jacobian each step.
    /// Use finite inputs and a step in (0, response] for a monotone
    /// approach to a fixed goal in the absence of a load impulse.
    pub fn drive(self, speed: f64, goal: f64, impulse: f64, dt: f64) -> f64 {
        let goal = goal.clamp(-self.speed_limit, self.speed_limit);
        let force =
            (self.mass * (goal - speed) / self.response).clamp(-self.force_limit, self.force_limit);
        speed + (dt * force + impulse) / self.mass
    }
}

/// Hand position along a guide (m), its velocity (m/s) and accumulated
/// correction to the velocity command (m/s). Use the same datum for
/// position and target. The correction lets the hand hold its position
/// against a steady opposing load without prescribing a contact force.
#[derive(Clone, Copy, Default)]
pub struct Travel {
    pub position: f64,
    pub speed: f64,
    pub correction: f64,
}

impl Travel {
    /// Take a tracking step with the local arm Jacobian and the sum of
    /// the signed contact impulses on the hand (N s). For a constant
    /// target, frozen mass and unsaturated effort, the error satisfies
    /// (d/dt + 1/(3 tau))^3 e = 0 under constant load. This fixes both
    /// feedback gains from the arm's velocity response time tau. Bound
    /// the integral term by the effort the muscles can sustain at rest.
    pub fn track(&mut self, reach: Reach, target: f64, impulse: f64, dt: f64) {
        self.bear(reach, target, 0., impulse, dt);
    }

    /// Track while preparing for an opposing load. The feedforward
    /// effort (N along the guide) biases the motor's speed command,
    /// subject to the same joint rate and force limits. The signed
    /// external impulse (N s) still comes from the contacts themselves.
    pub fn bear(&mut self, reach: Reach, target: f64, effort: f64, impulse: f64, dt: f64) {
        let tau = reach.response;
        let error = target - self.position;
        let goal = error / (3. * tau) + self.correction + effort * tau / reach.mass;
        let limit = reach.speed_limit.min(reach.force_limit * tau / reach.mass);
        self.correction = (self.correction + error * dt / (27. * tau * tau)).clamp(-limit, limit);
        self.speed = reach.drive(self.speed, goal, impulse, dt);
        self.position += dt * self.speed;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_expected_cable_tension_balances_only_inside_motor_limits() {
        let r = STUDY_ARM.reach(0.18, 0.287, 1.9, 0.42).unwrap();
        let dt = 1. / 48000.;
        let mut hand = Travel::default();
        hand.bear(r, 0., 2., -2. * dt, dt);
        assert!(hand.speed.abs() < 1e-15);
        let excess = 10.;
        let load = r.force_limit + excess;
        hand.bear(r, 0., load, -load * dt, dt);
        assert!((hand.speed * r.mass + excess * dt).abs() < 1e-15);
    }

    #[test]
    fn g1_holding_a_drawer_against_a_step_in_cable_tension() {
        let reach = STUDY_ARM.reach(0.18, 0.287, 1.9, 0.42).unwrap();
        let tension = 2.;
        let mut previous = f64::INFINITY;
        // For a force step F at rest, x(t) = (F/2m) t² exp(-t/(3 tau)).
        // The peak occurs at six response times. Halving the time step
        // should halve the error there, including the motor's reaction.
        let t = 6. * reach.response;
        let exact = tension * t * t * (-2_f64).exp() / (2. * reach.mass);
        for n in [792, 1584, 3168] {
            let dt = t / n as f64;
            let mut hand = Travel::default();
            for _ in 0..n {
                hand.track(reach, 0., tension * dt, dt);
            }
            let error = (hand.position / exact - 1.).abs();
            assert!(error < 0.01 && error < 0.51 * previous, "{error}");
            previous = error;
            for _ in 0..10 * n {
                hand.track(reach, 0., tension * dt, dt);
            }
            assert!(hand.position.abs() < exact * 1e-5);
            assert!((hand.correction * reach.mass / reach.response + tension).abs() < 1e-5);
        }
    }

    #[test]
    fn g1_drawer_pull_reconstructs_the_guide_and_its_kinetic_energy() {
        let arm = STUDY_ARM;
        for x in [-0.12, 0., 0.18, 0.37] {
            let at = |x| arm.reach(x, 0.287, 1.9, 0.42).unwrap();
            let r = at(x);
            let [s, e, w] = r.angles;
            assert!((arm.upper * s.cos() + arm.forearm * (s + e).cos() - x).abs() < 1e-14);
            assert!((arm.upper * s.sin() + arm.forearm * (s + e).sin() - 0.287).abs() < 1e-14);
            assert!((s + e + w - 1.9).abs() < 1e-14);
            let a = at(x - 1e-6).angles;
            let b = at(x + 1e-6).angles;
            let rates: [f64; 3] = std::array::from_fn(|i| (b[i] - a[i]) / 2e-6);
            let [u, v] = arm.rotational_inertia;
            let mass = 0.42 + u * rates[0].powi(2) + v * (rates[0] + rates[1]).powi(2);
            assert!((r.mass - mass).abs() < 1e-8);
            let peak = (0..3)
                .map(|i| rates[i].abs() * r.speed_limit / arm.rate_limits[i])
                .fold(0., f64::max);
            assert!((peak - 1.).abs() < 1e-8);
            let dt = 1. / 12000.;
            // A latched drawer pushes back with the full motor force.
            assert_eq!(r.drive(0., 10., -arm.force_limit * dt, dt), 0.);
            assert!((r.drive(0., 0., 0.01, dt) * mass - 0.01).abs() < 1e-9);
        }
        assert!(arm.reach(0., 0., 0., 1.).is_none());
        assert!(arm.reach(0.6, 0., 0., 1.).is_none());
        for response in [-0.1, 0., f64::NAN, f64::INFINITY] {
            let invalid = Arm { response, ..arm };
            assert!(invalid.reach(0., 0.287, 1.9, 0.42).is_none());
        }
    }
}
