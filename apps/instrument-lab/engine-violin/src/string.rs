use super::{
    RATE,
    rosin::{Law, Rosin},
};

#[derive(Clone, Copy)]
struct Tap {
    i: usize,
    x: f64,
}
impl Tap {
    fn new(delay: f64) -> Self {
        let i = delay as usize;
        let x = delay - i as f64;
        Self { i, x }
    }
}

#[derive(Clone)]
struct Line([f64; 512]);
impl Line {
    fn read(&self, head: usize, delay: f64) -> f64 {
        self.read_tap(head, Tap::new(delay))
    }

    fn read_tap(&self, head: usize, Tap { i, x }: Tap) -> f64 {
        let at = |j| self.0[(head + 513 - i - j) & 511];
        // Continuous 4-point Lagrange delay. No current-time feedthrough.
        if i < 2 {
            return at(1) * (1. - x) + at(2) * x;
        }
        let a = at(0);
        let b = at(1);
        let c = at(2);
        let d = at(3);
        b + x
            * ((c - b)
                + (x - 1.) * ((c - 2. * b + a) * 0.5 + (x + 1.) * (d - 3. * c + 3. * b - a) / 6.))
    }
}

pub struct StringState {
    pub z: f64,
    length: f64,
    period: f64,
    beta: f64,
    twist_period: f64,
    near_tap: Tap,
    twist_near_tap: Tap,
    afterlength_tap: Tap,
    torsion: f64,
    twist_loss: f64,
    pub rosin: Rosin,
    lines: [Line; 6],
    pub ratio: f64,
    pub speed: f64,
    pub pressure: f64,
    pub position: f64,
    station: f64,
    pub contact: f64,
    destination: f64,
    age: f64,
    elapsed: f64,
    direction: f64,
    active: bool,
    transition: f64,
    weight: f64,
    glide: f64,
    twist_return: f64,
    damping: f64,
    shift: f64,
    sweep: f64,
    torsion_loss: f64,
}

impl StringState {
    pub fn new(row: &[f64]) -> Self {
        let length = row[0];
        let beta = row[6] / length;
        let period = 2. * length * RATE * (row[2] / row[1]).sqrt();
        let twist_period = RATE / row[7];
        let q = row[9];
        let mut string = Self {
            z: (row[1] * row[2]).sqrt(),
            length,
            period,
            beta,
            twist_period,
            near_tap: Tap::new(beta * period * 0.5),
            twist_near_tap: Tap::new(beta * twist_period),
            afterlength_tap: Tap::new(0.055 / length * period),
            torsion: 0.5 / row[8],
            twist_loss: std::f64::consts::PI / q,
            lines: std::array::from_fn(|_| Line([0.; 512])),
            rosin: Rosin::new(),
            ratio: 1.,
            destination: 1.,
            age: 0.,
            elapsed: 0.,
            active: false,
            direction: -1.,
            speed: 0.,
            pressure: 0.,
            position: 0.325,
            station: row[6],
            contact: row[6],
            transition: 0.,
            weight: 0.,
            glide: 0.,
            twist_return: 0.,
            damping: 0.,
            shift: 0.,
            sweep: 0.,
            torsion_loss: 1.,
        };
        string.twist_return = (-string.twist_loss * beta).exp();
        string
    }

    pub fn stop(&mut self, semitones: f64, effort: f64, slide: bool) {
        if effort == 0. {
            self.active = false;
            return;
        }
        let target = (-semitones / 12.).exp2();
        if !self.active || !slide {
            self.age = 0.;
            self.direction = if self.position > 0.43 {
                -1.
            } else if self.position < 0.22 {
                1.
            } else {
                -self.direction
            };
            self.transition = if (self.ratio - target).abs() > 0.025 {
                0.006
            } else {
                0.
            };
            self.shift = if self.transition > 0. { 0.008 } else { 0. };
            self.active = true;
            self.glide = 0.0009;
        } else {
            self.glide = 0.005;
        }
        self.destination = target;
        self.weight = effort;
    }

    // The player controls travel and contact load. Neither is a sound envelope.
    pub fn hand(&mut self, dynamic: f64, vibrato: f64, pressure: f64, dt: f64) {
        self.elapsed += dt;
        self.age += dt;
        // The hand eases toward the two ends of the usable hair. A small
        // skew of the stroke also moves the contact point along the string.
        let stroke = (self.position - 0.325) / 0.24;
        let speed = (0.13 + 0.34 * dynamic) * self.weight * (1. - 0.21 * stroke * stroke);
        // Reverse before the frog or tip. Slow down across the turn.
        if self.active
            && ((self.position > 0.564 && self.direction > 0.)
                || (self.position < 0.086 && self.direction < 0.))
        {
            self.direction = -self.direction;
        }
        let moving = self.active && self.age >= self.transition;
        let wanted = if moving { self.direction * speed } else { 0. };
        let tau = if self.active { 0.010 } else { 0.016 };
        self.speed += (wanted - self.speed) * (dt / tau).min(1.);
        self.position = (self.position + dt * self.speed).clamp(0.055, 0.595);
        self.contact = self.station + 0.010 * (self.position - 0.325);
        self.beta = self.contact / self.length;
        // Both directions share the bridge delay until the next hand update.
        // The stop still moves every sample, so its taps stay in advance().
        self.near_tap = Tap::new(self.beta * self.period * 0.5);
        self.twist_near_tap = Tap::new(self.beta * self.twist_period);
        self.twist_return = (-self.twist_loss * self.beta).exp();
        let age = self.age - self.transition;
        let depth = vibrato
            * ((age - 0.067) / 0.15).clamp(0., 1.)
            * if self.active && self.destination < 0.9999 {
                1.
            } else {
                0.
            };
        let phase = self.elapsed * std::f64::consts::TAU * 5.8 - 0.55 * (self.elapsed * 3.2).sin();
        let position = self.destination * (1. + depth * 0.019 * phase.sin());
        let glide = if self.active { self.glide } else { 0.04 };
        self.sweep = (position - self.ratio) * (dt / glide.max(dt)).min(1.) / 8.;
        self.torsion_loss = (-self.twist_loss * (self.ratio - self.beta)).exp();
        let grip = if moving {
            let drive = self.z * self.ratio / self.beta;
            let attack = (1. - age / 0.06).max(0.);
            (0.14 + drive * (0.95 * self.speed.abs() + 0.14 * speed) + 0.31 * attack) * pressure
        } else {
            0.
        };
        self.pressure += (grip - self.pressure) * (dt / if moving { 0.004 } else { 0.003 }).min(1.);
        if !self.active && self.pressure < 1e-5 {
            self.pressure = 0.;
        }
        // Loss when a new stop seats, retained while its position is changing.
        self.shift = (self.shift - dt).max(0.);
        self.damping = (self.shift * 220.).min(0.85);
    }

    pub fn incident(&self, head: usize) -> (f64, f64) {
        (
            self.lines[0].read_tap(head, self.near_tap),
            -0.998 * self.lines[3].read_tap(head, self.afterlength_tap),
        )
    }

    pub fn advance(&mut self, head: usize, law: &Law, bridge: f64, incident: (f64, f64)) {
        self.ratio += self.sweep;
        let near = self.lines[1].read_tap(head, self.near_tap);
        let delay = (self.ratio - self.beta) * self.period;
        let line = &self.lines[2];
        let middle = line.read(head, delay);
        // Symmetric low-pass at the stop. The two taps flank the desired
        // arrival, so the loss filter introduces no extra transit time.
        let finger = if self.destination == 1. { 0.997 } else { 0.989 };
        let far = -(finger - self.damping)
            * (0.74 * middle + 0.13 * (line.read(head, delay - 1.) + line.read(head, delay + 1.)));
        let twist_near = -self.twist_return * self.lines[4].read_tap(head, self.twist_near_tap);
        let twist_far = -self.torsion_loss
            * self.lines[5].read(head, (self.ratio - self.beta) * self.twist_period);
        let mobility = 0.5 / self.z;
        let free = near + far + twist_near + twist_far;
        let force = self.rosin.contact(
            law,
            self.pressure,
            self.speed - free,
            mobility + self.torsion,
        );
        let jump = force * mobility;
        let spin = force * self.torsion;
        let outgoing = [
            far + jump,
            bridge - incident.0,
            near + jump,
            bridge - incident.1,
            twist_far + spin,
            twist_near + spin,
        ];
        for (line, y) in self.lines.iter_mut().zip(outgoing) {
            line.0[head] = y;
        }
    }
}
