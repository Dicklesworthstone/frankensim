//! A soft pad at the end of a jointed arm, carried past a line. It bears
//! on the line from one side, takes it along until the force leaves the
//! friction cone and goes on without it. A finger plucks a cable, a
//! picker's tip lifts a thread, a sagging guide lets the edge of a belt
//! go. The path of the arm is an input. The pull, the moment of release
//! and the motion left in the line are not.

use fs_biomech::digit::{DOF, Digit};

/// Time (s) the arm takes from rest to its speed.
const RUN_UP: f64 = 0.012;
/// Gap (m) between pad and line when the arm starts.
const GAP: f64 = 0.0015;
/// Gap (m) to the line at rest beyond which it cannot be touched again.
const CLEAR: f64 = 0.012;

/// Compressive reaction (N) against a rigid stop. A lifting cable
/// against its guard, a belt against a shoe, or a warp thread against
/// a guide. Positive velocity (m/s) closes the gap (m). The local
/// mobility (m/s/N) maps force on the line to velocity. Only the
/// outward reaction can prevent penetration in the coming step (s).
pub(crate) fn arrest(free: f64, gap: f64, mobility: f64, dt: f64) -> f64 {
    (free - gap.max(0.) / dt).max(0.) / mobility
}

/// A blow across the line. Speed at the unloaded plane (m/s),
/// free excursion beyond it (m) and clearance to a hard backing (m).
#[derive(Clone, Copy)]
pub struct Blow {
    pub speed: f64,
    pub reach: f64,
    pub clearance: f64,
}

/// How the arm is led past the line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Course {
    /// Reach of the unloaded pad beyond the line (m).
    pub hook: f64,
    /// Speed along the approach (m/s).
    pub speed: f64,
    /// Height gained per metre of travel once the pad is over the line.
    pub rise: f64,
}

/// One pass. The caller owns the line and moves it.
#[derive(Clone)]
pub struct Passing {
    digit: Digit,
    state: [f64; DOF],
    course: Course,
    start: f64,
    time: f64,
    line: [f64; 2],
    arc: f64,
    centre: [f64; 2],
    force: [f64; 2],
    touched: bool,
    released: bool,
    blow: Option<Blow>,
}

impl Passing {
    /// Start beside a line at rest. The hook must be less than the
    /// radius of the pad.
    #[must_use]
    pub fn new(digit: Digit, course: Course) -> Option<Self> {
        let r = digit.radius();
        let Course { hook, speed, rise } = course;
        if !(hook > 0. && hook < r && speed > 0. && speed.is_finite())
            || !(0. ..=10.).contains(&rise)
        {
            return None;
        }
        let start = (hook * (2. * r - hook)).sqrt() + GAP;
        Some(Self {
            digit,
            state: [0.; DOF],
            course,
            start,
            time: 0.,
            line: [0.; 2],
            arc: 0.,
            centre: [-start, r - hook],
            force: [0.; 2],
            touched: false,
            released: false,
            blow: None,
        })
    }

    /// Bring the unloaded pad down and decelerate at a constant rate
    /// to turn at the requested depth. The articulated distal chain
    /// yields under the actual normal force.
    pub fn strike(digit: Digit, blow: Blow) -> Option<Self> {
        if !(0.1..=5.).contains(&blow.speed)
            || !(0.001..=0.035).contains(&blow.reach)
            || !(0. ..=0.030).contains(&blow.clearance)
        {
            return None;
        }
        let mut pass = Self::new(
            digit,
            Course {
                hook: digit.radius() * 0.5,
                speed: blow.speed,
                rise: 0.,
            },
        )?;
        pass.blow = Some(blow);
        pass.centre = [0., digit.radius() + GAP];
        Some(pass)
    }

    pub fn clearance(&self) -> Option<f64> {
        self.blow.map(|b| b.clearance + self.line[1])
    }

    /// Advance by `dt` while the line moves at `velocity` (m/s), along
    /// the approach and upwards. Returns the force on the line (N) in
    /// the same directions.
    pub fn step(&mut self, dt: f64, velocity: [f64; 2]) -> [f64; 2] {
        for (x, v) in self.line.iter_mut().zip(velocity) {
            *x += v * dt;
        }
        self.time += dt;
        let t = self.time;
        if let Some(b) = self.blow {
            let to_turn = (b.reach * (b.reach + GAP)).sqrt() - 0.5 * b.speed * t;
            let depth = b.reach - to_turn * to_turn / b.reach;
            let [up, along] = self.digit.offset(&self.state);
            self.centre = [along, self.digit.radius() + up - depth];
            // Centred, frictionless normal contact on the pad face.
            let [f, _] = self
                .digit
                .pad(dt, &mut self.state, depth + self.line[1] - up, 0.);
            self.digit.advance(dt, &mut self.state, [f, 0.]);
            self.force = [0., -f];
            self.touched |= f > 0.;
            self.released |= self.touched && f == 0. && to_turn < 0.;
            return self.force;
        }
        let run = if t < RUN_UP {
            0.5 * t * t / RUN_UP
        } else {
            t - 0.5 * RUN_UP
        };
        let past = self.course.speed * run - self.start;
        let [up, along] = self.digit.offset(&self.state);
        self.centre = [
            past + along,
            self.digit.radius() - self.course.hook + self.course.rise * past.max(0.) + up,
        ];
        let line = [self.line[0] - self.centre[0], self.line[1] - self.centre[1]];
        let [f, g, _] = self
            .digit
            .pass(dt, &mut self.state, line, &mut self.arc, 0.);
        self.digit.advance(dt, &mut self.state, [-g, -f]);
        self.force = [f, g];
        if self.force != [0.; 2] {
            self.touched = true;
        } else if self.touched && past > 0. {
            self.released = true;
        }
        self.force
    }

    /// The line has been taken along and lost.
    #[must_use]
    pub fn released(&self) -> bool {
        self.released
    }

    /// The pad is out of the line's way.
    #[must_use]
    pub fn over(&self) -> bool {
        let [y, z] = self.centre;
        if self.blow.is_some() {
            return self.force == [0.; 2] && z > self.digit.radius() + CLEAR;
        }
        self.force == [0.; 2] && y > 0. && y.hypot(z) > self.digit.radius() + CLEAR
    }

    /// Middle of the pad from the line at rest, along and upwards (m).
    #[must_use]
    pub fn centre(&self) -> [f64; 2] {
        self.centre
    }

    /// Displacement of the line since the start, along and upwards (m).
    #[must_use]
    pub fn line(&self) -> [f64; 2] {
        self.line
    }

    /// Last force on the line, along and upwards (N).
    #[must_use]
    pub fn force(&self) -> [f64; 2] {
        self.force
    }
}

#[test]
fn g1_belt_hits_a_fixed_guard_and_recedes() {
    // Two stations on a belt, Z = 3 kg/s per flight. Four outgoing
    // waves must together carry the guard's reaction.
    let dt = 1. / 96000.;
    let z = 3.;
    let y = 1. / (4. * z);
    let mut gap = 2.5 * dt;
    let mut work = 0.;
    for (free, force) in [(1., 0.), (1., 0.), (1., 6.), (1., 12.), (-2., 0.)] {
        let f = arrest(free, gap, y, dt);
        assert!((f - force).abs() < 1e-12);
        let v = free - y * f;
        gap -= v * dt;
        assert!(gap >= -1e-15 && (gap * f).abs() < 1e-15);
        work -= f * v * dt;
    }
    assert!((work + 3. * dt).abs() < 1e-15);
    assert!((gap - 2. * dt).abs() < 1e-15);
}
