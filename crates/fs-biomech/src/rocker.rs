//! A finger operating a pivoted bar against unilateral loads. Examples
//! include a telegraph key, a mechanical typewriter and a hand punch.
//! All quantities SI. The caller supplies the unloaded reach and sums
//! the moments of the supports at the *start* of the same time step.
use crate::digit::{DOF, Digit};

/// Small rotations. Positive rotation depresses the handle and raises
/// the load. The two arms use opposite sides of the fulcrum.
#[derive(Clone, Copy)]
pub struct Rocker {
    pub inertia_kg_m2: f64,
    pub return_nm: f64,
    pub drag_nm_s: f64,
    pub limit_rad: f64,
}

#[derive(Clone, Copy, Default)]
pub struct Pivot {
    pub angle: f64,
    pub speed: f64,
}

/// A spring and dashpot under the returning end of the lever. The
/// resting load includes both the lever and anything it supports.
/// A telegraph key, a treadle and a spring-return punch can all seat
/// on a moving frame. Positions are relative to static equilibrium.
#[derive(Clone, Copy)]
pub struct Cushion {
    pub arm_m: f64,
    pub resting_nm: f64,
    pub stiffness_n_m: f64,
    pub drag_n_s_m: f64,
}

impl Pivot {
    /// Displacement and speed along the contact normal, for a lever arm
    /// in metres. The transpose maps force to moment by the same arm.
    pub fn at(self, arm: f64) -> [f64; 2] {
        [arm * self.angle, arm * self.speed]
    }

    /// Symplectic Euler between inelastic travel limits.
    pub fn advance(&mut self, bar: Rocker, applied_nm: f64, load_nm: f64, dt: f64) {
        let torque = applied_nm - load_nm - bar.return_nm - bar.drag_nm_s * self.speed;
        self.speed += dt * torque / bar.inertia_kg_m2;
        self.angle += dt * self.speed;
        if self.angle <= 0. || self.angle >= bar.limit_rad {
            self.angle = self.angle.clamp(0., bar.limit_rad);
            self.speed = 0.;
        }
    }

    /// Replace the lower travel limit by one-sided compliant contact.
    /// Frame displacement and velocity are positive upwards, as at the
    /// load end. Return the *change* in upward force on the frame (N).
    /// Thus an unloaded frame gets its static preload back, and a
    /// returning lever can push it down but never pull on it.
    pub fn seat(
        &mut self,
        bar: Rocker,
        applied_nm: f64,
        load_nm: f64,
        pad: Cushion,
        [height, speed]: [f64; 2],
        dt: f64,
    ) -> f64 {
        let arm = pad.arm_m;
        let preload = pad.resting_nm / arm;
        let [y, v] = self.at(arm);
        let elastic = pad.stiffness_n_m * (height - y);
        let change = if elastic > -preload {
            (elastic + pad.drag_n_s_m * (speed - v)).max(-preload)
        } else {
            -preload
        };
        let torque = applied_nm + (pad.resting_nm - (bar.return_nm + load_nm)) + change * arm
            - bar.drag_nm_s * self.speed;
        self.speed += dt * torque / bar.inertia_kg_m2;
        self.angle += dt * self.speed;
        if self.angle >= bar.limit_rad {
            self.angle = bar.limit_rad;
            self.speed = 0.;
        }
        -change
    }
}

/// A translating follower between a moving support and an upper stop.
/// Height zero includes the static compression due to gravity.
#[derive(Clone, Copy, Default)]
pub struct Follower {
    pub height: f64,
    pub speed: f64,
}

impl Follower {
    /// The two support coordinates are [position, speed]. Both pads can
    /// push only. Returns their compressive loads, lower first, in N.
    pub fn advance(
        &mut self,
        [bottom, rise]: [f64; 2],
        [top, rate]: [f64; 2],
        reaction: f64,
        mass: f64,
        [stiffness, drag]: [f64; 2],
        dt: f64,
    ) -> [f64; 2] {
        debug_assert!(mass > 0. && stiffness > 0. && drag >= 0. && dt > 0.);
        let pad = |d: f64, v: f64| {
            if d > 0. {
                (d * stiffness + v * drag).max(0.)
            } else {
                0.
            }
        };
        let push = pad(
            bottom + mass * 9.80665 / stiffness - self.height,
            rise - self.speed,
        );
        let stop = pad(self.height - top, self.speed - rate);
        self.speed += dt * ((push - stop - reaction) / mass - 9.80665);
        self.height += dt * self.speed;
        [push, stop]
    }
}

/// An unloaded flexion command moves the distal pad along the normal.
/// Reaction changes all three joint angles and the next contact depth.
#[derive(Clone, Copy, Default)]
pub struct Touch {
    pub digit: Digit,
    pub state: [f64; DOF],
}

#[derive(Clone, Copy, Default)]
pub struct Contact {
    pub reach_m: f64,
    pub indent_m: f64,
    pub normal_n: f64,
    pub deep_n: f64,
    pub shallow_n: f64,
    pub ligament_nm: f64,
}

impl Touch {
    /// Normal axis points upwards on the digit, downwards at the
    /// handle. Tangential motion is free in this reduction. Resolve at
    /// the tissue clock, even while the finger is leaving the handle.
    pub fn advance(&mut self, unloaded_m: f64, surface_m: f64, dt: f64) -> Contact {
        let reach_m = unloaded_m - self.digit.offset(&self.state)[0];
        let indent_m = (reach_m - surface_m).max(0.);
        let [normal_n, _] = self.digit.pad(dt, &mut self.state, indent_m, 0.);
        let [deep_n, shallow_n, ligament_nm] =
            self.digit.advance(dt, &mut self.state, [normal_n, 0.]);
        Contact {
            reach_m,
            indent_m,
            normal_n,
            deep_n,
            shallow_n,
            ligament_nm,
        }
    }
}

/// A prepared grasp. Smooth ramps are commands to the unloaded finger,
/// never a trajectory constraint on the handle. The actual preload can
/// differ from the static estimate, e.g. during a second press.
#[derive(Clone, Copy)]
pub struct Reach {
    pub digit: Digit,
    pub arm_m: f64,
    pub advance_m: f64,
    pub rise_s: f64,
    pub lift_s: f64,
    seat_m: f64,
    hold_m: f64,
    preload_n: f64,
    hold_n: f64,
    settle_s: f64,
}

impl Reach {
    pub fn prepare(
        digit: Digit,
        arm_m: f64,
        limit_rad: f64,
        preload_n: f64,
        rise_s: f64,
        lift_s: f64,
    ) -> Self {
        let seat_m = arm_m * limit_rad;
        let advance_m = seat_m + digit.travel(preload_n);
        Self {
            digit,
            arm_m,
            advance_m,
            rise_s,
            lift_s,
            seat_m,
            hold_m: advance_m,
            preload_n,
            hold_n: preload_n,
            settle_s: rise_s,
        }
    }

    /// Change the sustained effort after completing the approach.
    /// Supply a nonnegative static estimate in N and a positive time in s.
    pub fn settle(&mut self, hold_n: f64, over_s: f64) {
        self.hold_m = self.seat_m + self.digit.travel(hold_n);
        self.hold_n = hold_n;
        self.settle_s = over_s;
    }

    /// Times relative to the onset of flexion and of extension. Lifting
    /// before full flexion withdraws the finger from its current pose.
    pub fn command(&self, since_press: f64, since_lift: f64) -> f64 {
        self.profile(since_press, since_lift, self.advance_m, self.hold_m)
    }

    /// Nominal support effort in N for the arm. Coordinate flexion
    /// and effort on the same clock, without reading the actual pad
    /// force or relying on when a particular handle meets its stop.
    pub fn effort(&self, since_press: f64, since_lift: f64) -> f64 {
        self.profile(since_press, since_lift, self.preload_n, self.hold_n)
    }

    fn profile(&self, since_press: f64, since_lift: f64, peak: f64, hold: f64) -> f64 {
        let ease = |s: f64| {
            let u = s.clamp(0., 1.);
            u * u * (3. - 2. * u)
        };
        let age = since_press - since_lift.max(0.);
        let press = peak * ease(age / self.rise_s);
        let relax = (hold - peak) * ease((age - self.rise_s) / self.settle_s);
        (press + relax) * (1. - ease(since_lift / self.lift_s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_treadle_rests_on_a_moving_crosspiece() {
        let bar = Rocker {
            inertia_kg_m2: 0.002,
            return_nm: 0.1,
            drag_nm_s: 0.,
            limit_rad: 0.06,
        };
        let pad = Cushion {
            arm_m: 0.2,
            resting_nm: 0.4,
            stiffness_n_m: 2000.,
            drag_n_s_m: 12.,
        };
        let dt = 1. / 48000.;
        let mut p = Pivot::default();
        // A 2 N resting load compresses the pad by 1 mm. Halve the
        // load, raise the support 1 mm, let the lever settle.
        assert_eq!(p.seat(bar, 0., 0.3, pad, [0.; 2], dt), 0.);
        assert_eq!(p.speed, 0.);
        let mut force = 0.;
        for _ in 0..24000 {
            force = p.seat(bar, 0.2, 0.3, pad, [0.001, 0.], dt);
        }
        assert!((p.at(pad.arm_m)[0] - 0.0015).abs() < 1e-10);
        assert!((force - 1.).abs() < 1e-9);
        // No viscous traction across a gap, even on a rapid approach.
        p.angle = 0.02;
        assert_eq!(p.seat(bar, 0., 0.3, pad, [0., 1.], dt), 2.);
        assert!((p.speed + 0.4 * dt / bar.inertia_kg_m2).abs() < 1e-10);
    }

    #[test]
    fn g1_balanced_punch_and_g3_removing_one_return_weight() {
        let bar = Rocker {
            inertia_kg_m2: 0.0004,
            return_nm: 0.002,
            drag_nm_s: 0.0002,
            limit_rad: 0.06,
        };
        let dt = 1. / 48000.;
        let mut pivot = Pivot {
            angle: 0.02,
            speed: 0.,
        };
        let arms = [0.2, 0.15];
        let mut followers = arms.map(|arm| Follower {
            height: pivot.at(arm)[0],
            speed: 0.,
        });
        let hold = bar.return_nm + (arms[0] + arms[1]) * 0.004 * 9.80665;
        for i in 0..=480 {
            let mut load = 0.;
            for (j, f) in followers.iter_mut().enumerate() {
                let arm = arms[j];
                let support = if i == 480 && j == 1 {
                    [0.; 2]
                } else {
                    pivot.at(arm)
                };
                let [push, stop] = f.advance(support, [0.01, 0.], 0., 0.004, [6000., 6.], dt);
                assert_eq!(stop, 0.);
                load += arm * push;
            }
            pivot.advance(bar, hold, load, dt);
            let expected = if i == 480 {
                dt * arms[1] * 0.004 * 9.80665 / bar.inertia_kg_m2
            } else {
                0.
            };
            assert!((pivot.speed - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn g3_switch_resistance_changes_both_contact_and_travel() {
        // Index from the shared hand card. No target switch time.
        let card = [
            0.045, 0.025, 0.020, 0.01927, 0.00603, 0.00613, 0.0154, 0.0107, 0.0076, 0.0167, 0.009,
            0., 0.0074, 0.00111, 0.0046, 0.00052, 3e9, 0.0042, 0.00063, 0.00024, 0.69,
        ];
        let digit = Digit::new(&card, [0.1, -0.7, -1.2, 1.57, 1.5, 0.], false, false).unwrap();
        let bar = Rocker {
            inertia_kg_m2: 0.00015,
            return_nm: 0.003,
            drag_nm_s: 0.001,
            limit_rad: 0.05,
        };
        let reach = Reach::prepare(digit, 0.09, bar.limit_rad, 1., 0.04, 0.025);
        let trial = |load| {
            let mut touch = Touch {
                digit,
                ..Touch::default()
            };
            let mut pivot = Pivot::default();
            let mut force = 0.;
            for i in 0..960 {
                let x = reach.command(i as f64 / 48000., 0.);
                force = touch
                    .advance(x, pivot.angle * reach.arm_m, 1. / 48000.)
                    .normal_n;
                pivot.advance(bar, force * reach.arm_m, load, 1. / 48000.);
            }
            (pivot.angle, force)
        };
        let light = trial(0.);
        let heavy = trial(0.10);
        assert!(heavy.0 < light.0 && heavy.1 > light.1);
        let mut relaxed = reach;
        relaxed.settle(0.35, 0.05);
        assert!((relaxed.effort(0.1, 0.) - 0.35).abs() < 1e-14);
        assert_eq!(relaxed.effort(0.1, 0.025), 0.);
        assert_eq!(relaxed.command(0.04, 0.), reach.command(0.04, 0.));
        assert!(relaxed.command(0.1, 0.) < reach.command(0.1, 0.));
        assert_eq!(relaxed.command(0.1, 0.025), 0.);
        // A short tap lifts from the achieved advance, even if the
        // requested press would take longer than the tap itself.
        assert!((relaxed.command(0.0325, 0.0125) - reach.command(0.02, 0.) / 2.).abs() < 1e-15);
    }
}
