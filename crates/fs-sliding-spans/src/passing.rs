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
        })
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
