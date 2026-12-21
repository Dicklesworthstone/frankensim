//! The player's task coordinates are the stop locations and bow travel.
//! SI throughout. The hand is a reduced flexion synergy, not a tissue mesh.
//! Geometry, player assumptions and sources are in CONTRACT.md.
use super::{
    RATE,
    assembly::{Assembly, Supports},
};

const DT: f64 = 8. / RATE;
const REST: f64 = 0.0016;
const HOME: [f64; 4] = [0.028, 0.059, 0.084, 0.107];
const SPREAD: [f64; 4] = [0.028, 0.018, 0.018, 0.016];
// Proximal, middle and distal phalanx lengths, then FDP moment arms at
// MCP, PIP and DIP. Order from index to little finger. mm.
pub const BONES: [[f64; 3]; 4] = [
    [39.18, 21.34, 15.30],
    [43.63, 25.80, 16.23],
    [40.97, 24.49, 16.64],
    [31.85, 17.05, 14.88],
];
const ARMS: [[f64; 3]; 4] = [
    [15.48, 10.71, 7.71],
    [13.06, 11.81, 7.77],
    [15.13, 9.49, 7.00],
    [12.91, 8.61, 8.69],
];
const CURL: [f64; 3] = [1., 0.42, 0.21];
const SKIN: f64 = 6100.;
const FAT: f64 = 1450.;
const DEPTH: f64 = 0.004;
const TENDON: f64 = 9300.;
const LIGAMENT: [f64; 3] = [0.058, 0.036, 0.020];
const UP: usize = 4;

// Pad compression = F/skin + depth*F/(fat*depth + F). Until the
// string touches the board its transverse compliance is in series.
// Return the small positive root in cancellation-free form.
fn compress(x: f64, compliance: f64) -> f64 {
    let k = FAT * DEPTH;
    let b = DEPTH + k * compliance - x;
    2. * x * k / (b + (b * b + 4. * compliance * x * k).sqrt())
}

pub fn pad_impedance(force: f64) -> f64 {
    // Tangent stiffness of the same series pad times a relaxation time.
    0.025 / (1. / SKIN + FAT * DEPTH * DEPTH / (force + FAT * DEPTH).powi(2))
}

#[derive(Clone, Copy, Default)]
struct Digit {
    spread: f64,
    lane: f64,
    angle: [f64; 3],
    lever: f64,
    radius: f64,
    inertia: f64,
    curl: f64,
    speed: f64,
    pull: f64,
    force: f64,
    contact_time: f64,
    extension: f64,
    seated: f64,
    wire: f64,
    gap: f64,
    pads: f64,
}

impl Digit {
    // Curl is a single generalized coordinate. The three bones rotate
    // in series. Project both tendon work and the normal pad reaction
    // onto this coordinate, using the same Jacobian for motion and force.
    fn configure(&mut self, i: usize, stretch: f64, lane: f64) {
        let [a, b, c] = BONES[i].map(|mm| mm * 0.001);
        // The strings run obliquely across the fingers. Project the
        // spacing into the flexion plane at a 45 degree hand angle.
        let across = [0.048, 0.054, 0.051, 0.039][i] + lane * std::f64::consts::FRAC_1_SQRT_2;
        let r = across.hypot(stretch);
        let height = 0.031 - REST;
        let tip = 1.44_f64;
        let u = r - (c + 0.005) * tip.cos();
        let v = height - (c + 0.005) * tip.sin();
        let pip = ((u * u + v * v - a * a - b * b) / (2. * a * b))
            .clamp(-1., 1.)
            .acos();
        let base = v.atan2(u) - (b * pip.sin()).atan2(a + b * pip.cos());
        self.angle = [base, pip, tip - base - pip];
        let joints = [0., a * base.cos(), a * base.cos() + b * (base + pip).cos()];
        self.radius = 0.;
        self.lever = 0.;
        self.inertia = 0.;
        let mut rate = 0.;
        for j in 0..3 {
            self.lever += ARMS[i][j] * 0.001 * CURL[j];
            self.radius += (r - joints[j]) * CURL[j];
            rate += CURL[j];
            // Distributed rod mass and the pad at the distal end.
            let centre = (joints[j] + joints.get(j + 1).copied().unwrap_or(r)) * 0.5;
            let jac = (0..=j).map(|k| (centre - joints[k]) * CURL[k]).sum::<f64>();
            self.inertia +=
                [0.011, 0.006, 0.004][j] * (jac * jac + (rate * BONES[i][j] * 0.001).powi(2) / 12.);
        }
        self.inertia += 0.006 * self.radius * self.radius;
    }

    fn step(&mut self, wire: f64, gap: f64, effort: f64, pads: f64) {
        self.wire = wire;
        self.gap = gap;
        self.pads = pads;
        let seat = wire * gap;
        let goal = seat / pads + effort;
        let pad = goal / SKIN + DEPTH * goal / (FAT * DEPTH + goal);
        let bend = (REST + gap + pad) / self.radius;
        let target = if effort > 0. {
            bend * self.lever + (goal * pads * self.radius + 0.066 * bend) / (TENDON * self.lever)
        } else {
            0.
        };
        // Active flexion shortens the series tendon. Extension releases it.
        self.pull += (target - self.pull) * (DT / 0.004);
        self.extension = (self.pull - self.curl * self.lever).max(0.);
        let mut torque = TENDON * self.extension * self.lever;
        // Antagonist returns the joint to the lifted posture when the
        // flexor relaxes. No compressive force in the flexor tendon.
        if effort == 0. {
            torque -= 1.2 * self.curl;
        }
        for j in 0..3 {
            let d = self.curl * CURL[j];
            let q = self.angle[j] + d;
            let over = q - q.clamp([-0.68, 0., -0.25][j], [1.55, 1.98, 1.48][j]);
            torque -= CURL[j] * (LIGAMENT[j] * d + 3.0 * over);
        }
        let x = (self.curl * self.radius - REST).max(0.);
        let floating = compress(x, 1. / SKIN + pads / wire);
        self.force = if floating * pads <= seat {
            floating
        } else {
            compress((x - gap).max(0.), 1. / SKIN)
        };
        self.seated = if seat > 0. {
            (self.force * pads / seat).min(1.)
        } else {
            0.
        };
        self.contact_time = if self.force > 0. {
            self.contact_time + DT
        } else {
            0.
        };
        torque -= self.radius * self.force * pads;
        // Joint and soft-tissue dissipation, implicit in velocity.
        let drag = 0.007
            + if x > 0. {
                7. * self.radius * self.radius
            } else {
                0.
            };
        self.speed = (self.inertia * self.speed + DT * torque) / (self.inertia + DT * drag);
        self.curl += DT * self.speed;
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Stroke {
    Standard,
    Separate,
    Slur,
}

#[derive(Clone, Copy, Default)]
pub struct Gesture {
    pub position: f64,
    pub speed: f64,
    pub ahead: f64,
    pub station: f64,
    pub load: f64,
    pub seating: f64,
    pub stop: f64,
    pub behind: Option<(f64, f64)>,
    pub pad_force: f64,
    pub pad_twist: bool,
    pub contact_time: f64,
    pub melody: bool,
    pub slur: bool,
}

struct Arm {
    neutral: f64,
    scale: f64,
    centre: f64,
    travel: f64,
    reaction_impulse: f64,
    position: f64,
    speed: f64,
    direction: f64,
    elbow: f64,
    shoulder: f64,
    wrist: f64,
    roll: f64,
    station: f64,
    age: f64,
    reverse: bool,
}

fn ease(a: f64) -> f64 {
    let t = a.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

impl Arm {
    fn new(assembly: &Assembly) -> Self {
        let neutral = assembly.wires[0].propagation[6];
        let centre = assembly.strip.length.min(0.65) * 0.5;
        let mut arm = Self {
            scale: assembly.supports.station_scale(),
            centre,
            travel: centre - 0.085,
            reaction_impulse: 0.,
            position: 0.122,
            speed: 0.,
            direction: -1.,
            elbow: 0.,
            shoulder: 0.,
            wrist: 0.,
            roll: 0.,
            neutral,
            station: neutral,
            age: 0.,
            reverse: false,
        };
        arm.advance(0., 1., false, None);
        arm
    }
    fn advance(&mut self, draw: f64, pressure: f64, playing: bool, station: Option<f64>) -> f64 {
        const HUMERUS: f64 = 0.302;
        const FOREARM: f64 = 0.255;
        // Planar shoulder to wrist, with the grip 85 mm beyond the wrist.
        // Restrict hand speed by both angular Jacobians and joint torques.
        let x = self.position - 0.195;
        let y = 0.287;
        let r2 = x * x + y * y;
        let h = HUMERUS;
        let f = FOREARM;
        self.elbow = ((r2 - h * h - f * f) / (2. * h * f)).clamp(-1., 1.).acos();
        let (s, c) = self.elbow.sin_cos();
        self.shoulder = y.atan2(x) - (f * s).atan2(h + f * c);
        self.wrist = 1.90 - self.shoulder - self.elbow;
        let de = -x / (h * f * s);
        let ds = (-y - f * (f + h * c) * de) / r2;
        let dw = -ds - de;
        let max_speed = (5. / ds.abs())
            .min(8. / de.abs())
            .min(9. / dw.abs())
            .min(0.8);
        let inertia = 0.42 + 0.037 * ds * ds + 0.015 * (ds + de).powi(2);
        if self.reverse || self.direction * (self.position - self.centre) >= self.travel {
            self.direction = if self.position < 0.22 {
                1.
            } else if self.position > 0.43 {
                -1.
            } else {
                -self.direction
            };
            self.reverse = false;
        }
        // Reserve the stopping distance of the hand. Use the Concert
        // player's 54 ms long-stroke release as the time to brake from
        // nominal speed. The grip anticipates this limit too.
        let distance = (self.travel - self.direction * (self.position - self.centre)).max(0.);
        let max_speed = max_speed.min((2. * draw * distance / 0.054).sqrt());
        let span = 1. - ((self.position - self.centre) / self.travel).powi(2);
        // Build the first draw as in the Concert player. Catch the
        // string before asking the arm to reach its cruising speed.
        let motion = |age: f64| {
            let start = ease(age / 0.056) * (0.73 + 0.12 * span + 0.43 * span * ease(age / 0.48));
            let sustain = 0.52 + 0.19 * span;
            (draw * (start + (sustain - start) * ease((age - 0.74) / 0.94))).min(max_speed)
        };
        let target = if playing {
            self.direction * motion(self.age)
        } else {
            0.
        };
        let force = (inertia * (target - self.speed) / 0.011).clamp(-42., 42.);
        self.speed += (DT * force + self.reaction_impulse) / inertia;
        self.reaction_impulse = 0.;
        self.position += DT * self.speed;
        let target = station.unwrap_or_else(|| {
            (self.neutral + 0.020 * (1. - pressure) + 0.013 * (self.position - self.centre)
                - 0.0015 * ease(self.age / 0.27))
            .clamp(0.020 * self.scale, 0.042 * self.scale)
        });
        self.station += DT * (target - self.station) / 0.062;
        let ahead = motion(self.age + 0.032);
        if playing {
            self.age += DT;
        }
        ahead
    }
}

pub struct Player {
    supports: Supports,
    lengths: [f64; 4],
    tension: [f64; 4],
    stops: [f64; 4],
    target: [f64; 4],
    down: u8,
    focus: u8,
    fingers: [usize; 4],
    touch: [usize; 4],
    digits: [Digit; 4],
    anchor: f64,
    goal: f64,
    arm: Arm,
    dwell: f64,
    pub firmness: f64,
    pub enabled: bool,
    pub pad_twist: bool,
    pub station_m: Option<f64>,
    connected: [bool; 4],
    stroke: Stroke,
    // The other finger can land before the previous stop releases.
    carry: Option<(usize, usize, f64)>,
    boundary: [usize; 4],
    pub gesture: [Gesture; 4],
}

impl Player {
    // When the octave already requires a shift beyond the 140 mm
    // home range, allow one more semitone in the extended position.
    // The shortest speaking length is then 0.472 before vibrato.
    pub fn stop_limit(&self) -> f64 {
        if self.supports.board * 0.5 > 0.14 + HOME[3] + SPREAD[3] {
            13.
        } else {
            12.
        }
    }

    fn reach(&self) -> f64 {
        self.supports.board * (1. - (-self.stop_limit() / 12.).exp2())
    }

    // Opposite impulse at the grip, summed over strings and the eight
    // string substeps since the last arm update. The arm's effective mass
    // includes the moving bow. Neglect internal hair momentum here.
    pub fn react(&mut self, traction: f64) {
        self.arm.reaction_impulse -= traction / RATE;
    }

    pub fn sounding(&self) -> u8 {
        self.gesture
            .iter()
            .enumerate()
            .fold(0, |bits, (i, g)| bits | (((g.load > 0.) as u8) << i))
    }

    // A slur can keep the bow engaged while the old finger still
    // determines the pitch. Use the same reach tolerance as the hand.
    pub fn landed(&self) -> u8 {
        let mut mask = 0;
        for (i, g) in self.gesture.iter().enumerate() {
            if g.load > 0.
                && g.seating > 0.96
                && (g.stop * self.supports.board - self.target[i]).abs() < 0.0005
            {
                mask |= 1 << i;
            }
        }
        mask & self.down
    }

    pub fn read(&self, out: &mut [f32; 48]) {
        out[..8].copy_from_slice(&[
            self.anchor as f32,
            self.goal as f32,
            self.arm.shoulder as f32,
            self.arm.elbow as f32,
            self.arm.wrist as f32,
            self.arm.roll as f32,
            self.sounding() as f32,
            self.down as f32,
        ]);
        for (i, d) in self.digits.iter().enumerate() {
            let mask = self
                .boundary
                .iter()
                .enumerate()
                .fold(0u8, |m, (k, &j)| m | (((i == j) as u8) << k));
            let x = self.anchor + HOME[i] + d.spread;
            let angles = std::array::from_fn::<_, 3, _>(|j| d.angle[j] + d.curl * CURL[j]);
            let start = 8 + 10 * i;
            out[start..start + 10].copy_from_slice(&[
                mask as f32,
                x as f32,
                angles[0] as f32,
                angles[1] as f32,
                angles[2] as f32,
                d.seated as f32,
                d.force as f32,
                (TENDON * d.extension) as f32,
                (d.force / SKIN) as f32,
                (DEPTH * d.force / (FAT * DEPTH + d.force)) as f32,
            ]);
        }
    }

    pub fn new(assembly: &Assembly) -> Self {
        let mut digits = [Digit::default(); 4];
        for (i, d) in digits.iter_mut().enumerate() {
            d.configure(i, 0., 0.);
        }
        Self {
            supports: assembly.supports,
            lengths: assembly.wires.map(|w| w.propagation[0]),
            tension: assembly.wires.map(|w| w.propagation[1]),
            stops: [0.; 4],
            target: [0.; 4],
            down: 0,
            focus: 0,
            fingers: [UP; 4],
            touch: [UP; 4],
            digits,
            anchor: 0.,
            goal: 0.,
            arm: Arm::new(assembly),
            dwell: 0.,
            firmness: 1.,
            enabled: false,
            pad_twist: false,
            station_m: None,
            connected: [false; 4],
            stroke: Stroke::Standard,
            carry: None,
            boundary: [UP; 4],
            gesture: [Gesture::default(); 4],
        }
    }

    pub fn request(&mut self, i: usize, stop: f64, pressed: bool, slide: bool, stroke: Stroke) {
        let slur = stroke == Stroke::Slur;
        let carry = self.carry.take();
        let before = self.down;
        if pressed {
            self.down |= 1 << i;
            self.target[i] = self.supports.board * (1. - (-stop / 12.).exp2());
            self.connected[i] = slide && before & (1 << i) != 0;
            self.stroke = stroke;
            if !slur && !self.connected[i] && (before == 0 || before & (1 << i) != 0) {
                self.arm.reverse = true;
                self.arm.age = 0.;
            }
        } else {
            self.down &= !(1 << i);
            self.connected[i] = false;
        }
        if self.down == 0 {
            self.stroke = Stroke::Standard;
            self.focus = 0;
            self.fingers = [UP; 4];
            self.goal = self.anchor;
            return;
        }
        let start = if self.down != before || self.focus & (1 << i) == 0 {
            self.down.trailing_zeros() as usize
        } else {
            self.focus.trailing_zeros() as usize
        };
        self.plan(start);
        let old = self.boundary[i];
        // A trill can turn back while the higher finger is still
        // landing. Restore the lower pad's own position, otherwise the
        // lift check would compare it with the other pad's stop.
        if slur
            && let Some((wire, id, stop)) = carry
            && wire == i
            && self.fingers[i] == id
            && (self.target[i] - stop).abs() < 0.0005
            && self.anchor == self.goal
        {
            self.touch[i] = id;
            self.stops[i] = stop;
            if old != UP && old != id && self.digits[old].force > 0. {
                self.carry = Some((i, old, self.gesture[i].stop * self.supports.board));
            }
            return;
        }
        if slur
            && before == 1 << i
            && old != UP
            && self.fingers[i] != UP
            && self.digits[old].seated > 0.96
        {
            if old == self.fingers[i] {
                // When only one finger reaches both notes it must move
                // under load, otherwise an open note leaks into the slur.
                // On a quick reversal it can still be the carrying pad.
                self.touch[i] = old;
                self.connected[i] = true;
            } else if self.anchor == self.goal {
                self.carry = Some((i, old, self.gesture[i].stop * self.supports.board));
                self.touch[i] = self.fingers[i];
            }
        }
    }

    // Search ordered fingerings for the current bow contact. Adjacent
    // fifths can share a pad. Impossible stretches require a new position.
    fn plan(&mut self, first: usize) {
        self.dwell = 0.;
        let pair = first < 3 && self.down & (2 << first) != 0;
        for both in [pair, false] {
            let mut best = f64::INFINITY;
            let mut choice = [UP; 4];
            let top = first + usize::from(both);
            let mut goal = self.anchor;
            for j in 0..=UP {
                for k in 0..=UP {
                    if !both && j != k {
                        continue;
                    }
                    let mut lo = 0_f64;
                    let mut hi = (self.reach() - HOME[3] - SPREAD[3]).max(0.14);
                    let mut cost = 0.;
                    for (i, id) in [(first, j), (top, k)] {
                        let x = self.target[i];
                        if (x == 0.) != (id == UP) {
                            hi = -1.;
                            break;
                        }
                        if id == UP {
                            continue;
                        }
                        let centre = x - HOME[id];
                        lo = lo.max(centre - SPREAD[id]);
                        hi = hi.min(centre + SPREAD[id]);
                        cost += (centre - self.anchor).abs() * 0.25;
                        if self.fingers[i] == id {
                            cost -= if self.connected[i] { 0.14 } else { 0.006 };
                        }
                    }
                    if lo > hi {
                        continue;
                    }
                    let dx = self.target[top] - self.target[first];
                    if both
                        && j != UP
                        && k != UP
                        && ((j == k && dx.abs() > 0.0005)
                            || (j != k && dx.abs() < 0.007)
                            || (dx > 0. && k < j)
                            || (dx < 0. && k > j))
                    {
                        continue;
                    }
                    let pos = self.anchor.clamp(lo, hi);
                    // Prefer an ordered substitution in the current hand
                    // position. Slide explicitly asks to retain the pad.
                    let old = self.boundary[first];
                    if self.stroke == Stroke::Slur
                        && !self.connected[first]
                        && old != UP
                        && j != UP
                        && pos == self.anchor
                    {
                        let dx =
                            self.target[first] - self.gesture[first].stop * self.supports.board;
                        if (dx > 0.007 && j > old) || (dx < -0.007 && j < old) {
                            cost -= 0.020;
                        }
                    }
                    cost += (pos - self.anchor).abs();
                    if cost < best {
                        best = cost;
                        choice[first] = j;
                        choice[top] = k;
                        goal = pos;
                    }
                }
            }
            if best.is_finite() {
                self.focus = (1 << first) | (1 << top);
                self.goal = goal;
                for (i, &id) in choice.iter().enumerate() {
                    self.connected[i] &= self.touch[i] == id && id != UP;
                }
                self.fingers = choice;
                return;
            }
        }
    }

    pub fn step(&mut self, draw: f64, pressure: f64) {
        let reach = self.reach();
        let mut lane = self.arm.roll;
        if self.focus != 0 {
            lane = 0.5 * (self.focus.trailing_zeros() + 7 - self.focus.leading_zeros()) as f64;
        }
        // Cross approximately 15 degrees between adjacent string planes.
        let roll = (lane - self.arm.roll).clamp(-58. * DT, 58. * DT);
        self.arm.roll += roll;
        // Unload the old pad before it can travel to another string or
        // a detached stop. Until then the old string still feels it.
        let mut lift = 0u8;
        for (i, &id) in self.touch.iter().enumerate() {
            if id != UP
                && self.digits[id].force > 0.
                && (self.fingers[i] != id
                    || (!self.connected[i] && (self.stops[i] - self.target[i]).abs() > 0.0005))
            {
                lift |= 1 << id;
            }
        }
        if lift == 0 {
            self.anchor += (self.goal - self.anchor).clamp(-DT * 1.45, DT * 1.45);
            self.touch = self.fingers;
        }
        let mut used = 0;
        let mut ready = self.focus != 0 && lift == 0;
        for (i, &id) in self.touch.iter().enumerate() {
            if id == UP {
                continue;
            }
            if lift != 0 {
                if used & (1 << id) == 0 {
                    let d = &mut self.digits[id];
                    d.step(
                        d.wire,
                        d.gap,
                        if lift & (1 << id) != 0 {
                            0.
                        } else {
                            self.firmness
                        },
                        d.pads,
                    );
                    used |= 1 << id;
                }
                continue;
            }
            let x = self.target[i];
            let d = &mut self.digits[id];
            if used & (1 << id) == 0 {
                used |= 1 << id;
                let paired = i < 3 && self.fingers[i + 1] == id;
                let pads = if paired { 2. } else { 1. };
                let centre = 0.5 * (self.supports.count - 1) as f64;
                let lane = (centre - i as f64 - 0.5 * (pads - 1.)) * self.supports.spacing;
                let spread = x - HOME[id] - self.goal;
                let moving = spread != d.spread || lane != d.lane;
                d.spread += (spread - d.spread).clamp(-DT * 1.4, DT * 1.4);
                d.lane += (lane - d.lane).clamp(-DT * 0.95, DT * 0.95);
                if moving {
                    d.configure(id, d.spread, d.lane);
                }
                let in_reach = (self.anchor + HOME[id] + d.spread - x).abs() < 0.0005;
                let grip = (in_reach || self.connected[i]) && (d.lane - lane).abs() < 0.0005;
                // During a slide the wire compliance changes along with
                // the speaking length. Two wires under one pad act in parallel.
                let at = if self.connected[i] {
                    (self.anchor + HOME[id] + d.spread).max(1e-8)
                } else {
                    x
                };
                let fraction = at / self.supports.board;
                let stiffness =
                    |j: usize| self.tension[j] / (self.lengths[j] * fraction * (1. - fraction));
                let wire = stiffness(i) + if paired { stiffness(i + 1) } else { 0. };
                d.step(
                    wire,
                    self.supports.slope * at,
                    if grip { self.firmness } else { 0. },
                    pads,
                );
                ready &= grip;
            }
            let pad = self.anchor + HOME[id] + d.spread;
            self.stops[i] = if d.force == 0. {
                0.
            } else if self.connected[i] {
                pad.clamp(0., reach)
            } else {
                x
            };
            ready &= d.seated > 0.96;
        }
        // Keep the existing stop under load until the new finger seats.
        // Sound can travel past a partly seated pad to the lower stop.
        let mut behind = [None; 4];
        let mut boundary = self.touch;
        // The lift check compares the arriving finger's position to its
        // target. The other finger can still set the vibrating length.
        let mut sounding = self.stops;
        if let Some((i, id, stop)) = self.carry {
            let d = &mut self.digits[id];
            used |= 1 << id;
            d.step(
                d.wire,
                d.gap,
                if ready { 0. } else { self.firmness },
                d.pads,
            );
            if d.force == 0. {
                self.carry = None;
            } else {
                let old_force = d.force;
                let next = self.touch[i];
                if next == UP || self.digits[next].force == 0. || self.stops[i] < stop {
                    if next != UP && self.digits[next].force > 0. {
                        behind[i] =
                            Some((self.stops[i] / self.supports.board, self.digits[next].force));
                    }
                    boundary[i] = id;
                    sounding[i] = stop;
                } else {
                    behind[i] = Some((stop / self.supports.board, old_force));
                }
            }
        }
        for (i, d) in self.digits.iter_mut().enumerate() {
            if used & (1 << i) == 0 {
                d.step(1., 0., 0., 1.);
            }
        }
        self.boundary = boundary;
        let slur = self.stroke == Stroke::Slur;
        // Only sustain an existing contact. A crossing or a detached
        // shift must wait for the new stop even while the arm moves.
        if slur && self.anchor == self.goal && self.focus != 0 {
            let i = self.focus.trailing_zeros() as usize;
            let previous = self.gesture[i];
            ready |= previous.load > 0.
                && (previous.stop == 0. || sounding[i] > 0. || self.target[i] == 0.);
        }
        ready &= (lane - self.arm.roll).abs() < 0.04;
        // When rolling G+D through D to D+A the bow pivots on D.
        // Keep the common wire only while its stop is still seated and
        // the hair lies between the two adjacent double-stop planes.
        let mut engaged = if ready { self.focus } else { 0 };
        if !ready && self.focus != 0 {
            let common = self.focus & self.landed();
            if common.is_power_of_two() {
                let i = common.trailing_zeros() as usize;
                let id = boundary[i];
                if (self.arm.roll - i as f64).abs() <= 0.5
                    && id == self.fingers[i]
                    && (id == UP || self.digits[id].seated > 0.96)
                    && (sounding[i] - self.target[i]).abs() < 0.0005
                {
                    engaged = common;
                }
            }
        }
        // Only count dwell on the arriving pair once both wires load.
        let ahead = self
            .arm
            .advance(draw, pressure, engaged != 0, self.station_m);
        for (i, g) in self.gesture.iter_mut().enumerate() {
            let id = boundary[i];
            if id == UP {
                self.stops[i] = 0.;
                sounding[i] = 0.;
            }
            *g = Gesture {
                melody: self.stroke != Stroke::Standard,
                slur,
                position: self.arm.position,
                speed: self.arm.speed,
                ahead,
                station: self.arm.station,
                load: if engaged & (1 << i) != 0 { 1. } else { 0. },
                stop: sounding[i] / self.supports.board,
                behind: behind[i],
                seating: if id == UP { 1. } else { self.digits[id].seated },
                pad_force: if id == UP { 0. } else { self.digits[id].force },
                pad_twist: self.pad_twist,
                contact_time: if id == UP {
                    0.
                } else {
                    self.digits[id].contact_time
                },
            };
        }
        if ready {
            self.dwell += DT;
            let high = 7 - self.focus.leading_zeros();
            if self.dwell >= 0.082 && (self.down >> (high + 1)) != 0 {
                let next = (self.down >> (high + 1)).trailing_zeros() + high + 1;
                self.plan(if next == high + 1 && self.focus.count_ones() == 2 {
                    high as usize
                } else {
                    next as usize
                });
            }
        }
    }
}
