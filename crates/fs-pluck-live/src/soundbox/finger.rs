//! A player supplies free motion, posture and grip. A finite nail may
//! lose its edge, a moving pad may slip, a fret can receive or lose a
//! string. There are no input forces or impulse templates.
use super::{
    DT, Leaf, PI, cushion,
    digit::{self, Digit},
    rounded::Strip,
    span::{Grip, Patch, Run, Span, Tail, Traction},
};

pub const PROBES: usize = 12;
pub const LAST: usize = PROBES + 2;
pub const WIDTH: usize = 11;
const PATCH: f64 = 0.0024;
pub const STATE: usize = WIDTH + digit::DOF + 12;

#[derive(Clone, Copy, PartialEq, Default)]
pub enum Action {
    #[default]
    Clear,
    Stroke,
    Seat,
    Hammer,
    Pressed,
    Draw,
    Peel,
    // 7 in the hand probe is the opposed support.
    Rising = 8,
    Rest,
    // A transient pad on an unpinned span, independent of the drive.
    Touch,
}

#[derive(Clone, Copy, Default)]
pub struct Finger {
    // Index, three link angles, yaw, tone, excursion, stroke direction
    // (rest duration, hammer time or draw distance), point (inset on left),
    // target fret, roll.
    pub pose: [f64; WIDTH],
    pub action: Action,
    model: Digit,
    nail: Option<Leaf>,
    strip: Option<Strip>,
    tip: [f64; 3],
    motor: [f64; 2],
    friction: f64,
    joints: [f64; digit::DOF],
    age: f64,
    pub(super) start: f64,
    last: f64,
    pub(super) side: f64,
    pub(super) pressure: f64,
    // Landing time in seconds for a stop. For a transient pad on
    // either hand this slot carries the inclination in radians.
    pub(super) landing: f64,
    // Observer only, refreshed at each contact, never checkpointed.
    surface: [f64; 8],
    parting: [f64; 2],
}

/// Free motion of a rectangular strip at a sampled section. Bend (m)
/// and speed (m/s) are the last values of the rounded follower solve.
/// For the static tip-load shape, k/m = (3 EI/l³)/(33 ρ A l/140).
/// The unloaded implicit Euler map on q + i v/ω is 1/(1+i ω dt).
/// Raise it to the elapsed number of samples without replaying a gap.
pub fn free_bend(card: &[f64], density: f64, age: u32, [q, v]: [f64; 2]) -> f64 {
    if density == 0. || (q == 0. && v == 0.) {
        return 0.;
    }
    let h = card[15];
    let length = card[12] - 0.5 * h;
    let omega = (35. * card[16] / (33. * density)).sqrt() * h / (length * length);
    let u = omega * DT;
    let mut a = 1. / (1. + u * u);
    let mut b = u * a;
    let (mut x, mut y) = (q, v / omega);
    let mut n = age;
    while n > 0 {
        if n & 1 != 0 {
            (x, y) = (a * x + b * y, a * y - b * x);
        }
        (a, b) = (a * a - b * b, 2. * a * b);
        n >>= 1;
    }
    x
}

#[test]
fn g1_free_relay_blade_matches_each_step_past_a_clear_roller() {
    use super::rounded::Follower;

    let mut card = [0.; digit::DIM];
    card[12..17].copy_from_slice(&[0.012, 0.001, 0.005, 0.0006, 2.6e9]);
    let density = 1200.;
    let leaf = Leaf::rectangular(card[12], card[13], card[14], card[15], card[16]);
    let strip = Strip::new(leaf, card[14], card[15], density).unwrap();
    let roller = Follower {
        position: [0.003, 0.010],
        radius: 0.0005,
        ..Follower::default()
    };
    let initial = [0.00042, -0.17];
    let mut state = [initial[0], initial[1], 0.];
    for age in 0..=512 {
        let q = free_bend(&card, density, age, initial);
        assert!((state[0] - q).abs() < 1e-16);
        assert_eq!(strip.step(&mut state, DT, roller).unwrap().force, [0.; 2]);
    }
    assert_eq!(free_bend(&card, 0., 1, initial), 0.);
}

fn ease(f: f64) -> f64 {
    if f <= 0. {
        0.
    } else if f >= 1. {
        1.
    } else {
        0.5 - 0.5 * (PI * f).cos()
    }
}

fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

impl Finger {
    pub fn id(&self) -> usize {
        self.pose[0] as usize
    }
    pub fn fret(&self) -> f64 {
        self.pose[9]
    }
    pub fn grip<'a>(&self, travel: f64, loaded: bool, slip: &'a mut Option<f64>) -> Grip<'a> {
        Grip {
            inset: self.pose[8],
            travel: if loaded {
                travel - self.model.axial_offset(&self.joints)
            } else {
                travel
            },
            stiffness: self.model.shear(),
            limit: self.model.grip(self.pressure),
            normal: self.pressure,
            slip,
        }
    }
    pub fn snapshot(&self, s: usize, right: bool, buffer: &mut [f32]) {
        let id = self.id() + if right { 5 } else { 0 };
        let out = &mut buffer[12 * id..12 * (id + 1)];
        out[0] = (s + 1) as f32;
        out[1] = self.pose[8] as f32;
        out[2] = self.pose[9] as f32;
        out[3] = if matches!(self.action, Action::Rest | Action::Touch) {
            self.landing as f32
        } else {
            self.pose[7] as f32
        };
        for (x, y) in out[4..].iter_mut().zip(self.surface) {
            *x = y as f32;
        }
    }

    /// The motor travel and elastic angles describe one configuration.
    /// Carry both to the next phase, including on an edge crossing.
    pub fn remember(
        &self,
        s: usize,
        right: bool,
        support: f64,
        hand: &[f32],
        last: &mut [[f64; LAST]; 9],
    ) {
        let id = self.id() + if right { 5 } else { 0 };
        let p = &hand[id * PROBES..];
        let angle = if matches!(self.action, Action::Rest | Action::Touch) {
            self.landing
        } else {
            self.pose[7]
        };
        last[id - 1] = [
            0.,
            (s + 1) as f64,
            self.pose[8],
            self.fret(),
            angle,
            self.surface[0],
            self.surface[1],
            support,
            p[0].into(),
            p[1].into(),
            p[2].into(),
            p[6].into(),
            self.parting[0],
            self.parting[1],
        ];
    }
    pub fn setup(
        &mut self,
        hand: &[f64],
        action: Action,
        mut pose: [f64; WIDTH],
        span: &Span,
    ) -> bool {
        // A checkpoint during release can include up to 1 mm of squeeze.
        let rolling = matches!(action, Action::Draw | Action::Peel);
        let limit = if rolling { 0.010 } else { 0.009 };
        if pose.iter().any(|x| !x.is_finite())
            || !(0.0..=4.).contains(&pose[0])
            || pose[0].fract() != 0.
            || !(0.0..=limit).contains(&pose[6])
            || pose[7].abs() > PI
            || (action == Action::Hammer && pose[7] != 0. && !(0.003..=0.008).contains(&pose[7]))
            || (matches!(action, Action::Rest | Action::Touch)
                && (!(0.045..=0.3).contains(&pose[7]) || !(0.0001..=0.002).contains(&pose[6])))
            || !(0.0..=19.).contains(&pose[9])
            || pose[9].fract() != 0.
        {
            return false;
        }
        let left = !matches!(action, Action::Stroke | Action::Rest);
        let point = pose[8];
        if action == Action::Touch {
            if pose[0] == 0.
                || pose[9] != 0.
                || span.fret != 0.
                || !(0.010..=span.length - 0.010).contains(&point)
            {
                return false;
            }
        } else if left {
            let width = span.length_at(pose[9] - 1.) - span.length_at(pose[9]);
            if !(0.001..=width).contains(&point) || pose[9] == 0. || pose[0] == 0. {
                return false;
            }
            // Keep the same contact station through landing, hold and
            // release, including when the next pin is several frets away.
            pose[8] = point.min(0.68 * width);
        } else if !(0.010..=0.20).contains(&point) || point >= span.length_at(pose[9]) {
            return false;
        }
        let d = pose[0] as usize;
        let at = d * digit::DIM;
        let card = &hand[at..at + digit::DIM];
        let mount = [pose[1], pose[2], pose[3], pose[4], pose[5], pose[10]];
        let Some(model) = Digit::new(card, mount, d == 0, left) else {
            return false;
        };
        let nail = (action == Action::Stroke)
            .then(|| Leaf::rectangular(card[12], card[13], card[14], card[15], card[16]));
        let density = hand[5 * digit::DIM];
        let mut strip = None;
        if let Some(leaf) = nail
            && density > 0.
        {
            strip = Strip::new(leaf, card[14], card[15], density);
            if strip.is_none() {
                return false;
            }
        }
        let x = span.length_at(pose[9]);
        let start = if left && action != Action::Touch {
            span.clearance(span.fret, x).max(0.)
        } else {
            0.
        };
        *self = Self {
            model,
            pose,
            action,
            nail,
            strip,
            friction: hand[5 * digit::DIM + 1],
            start,
            ..Self::default()
        };
        true
    }

    pub fn checkpoint(
        &mut self,
        hand: &[f64],
        span: &Span,
        buffer: &mut [f64],
        restore: bool,
    ) -> bool {
        let (p, tail) = buffer.split_at_mut(WIDTH);
        let (q, h) = tail.split_at_mut(digit::DOF);
        if restore {
            let a = match h[0] {
                0. => {
                    *self = Self::default();
                    return true;
                }
                1. => Action::Stroke,
                2. => Action::Seat,
                3. => Action::Hammer,
                4. => Action::Pressed,
                5. => Action::Draw,
                6. => Action::Peel,
                8. => Action::Rising,
                9. => Action::Rest,
                10. => Action::Touch,
                _ => return false,
            };
            if a == Action::Rest && h[6].abs() > std::f64::consts::FRAC_PI_2 {
                return false;
            }
            if a == Action::Touch && (h[6] != 0. || !(0.0..=p[7]).contains(&h[1])) {
                return false;
            }
            if !self.setup(hand, a, (&*p).try_into().unwrap(), span) {
                return false;
            }
            self.joints.copy_from_slice(q);
            self.age = h[1];
            self.start = h[2];
            self.last = h[3];
            self.side = h[4];
            self.pressure = h[5];
            self.landing = h[6];
            self.tip = [h[7], h[8], h[9]];
            self.motor = [h[10], h[11]];
        } else if self.action == Action::Clear {
            buffer.fill(0.);
        } else {
            p.copy_from_slice(&self.pose);
            q.copy_from_slice(&self.joints);
            h.copy_from_slice(&[
                self.action as u8 as f64,
                self.age,
                self.start,
                self.last,
                self.side,
                self.pressure,
                self.landing,
                self.tip[0],
                self.tip[1],
                self.tip[2],
                self.motor[0],
                self.motor[1],
            ]);
        }
        true
    }

    fn respond(&mut self, force: [f64; 2], compression: f64, probe: &mut [f32]) {
        self.load_tip([force[0], force[1], 0.], compression, probe);
    }

    fn load_tip(&mut self, force: [f64; 3], compression: f64, probe: &mut [f32]) {
        let loads = self.model.advance_spatial(DT, &mut self.joints, force);
        let delta = self.model.offset(&self.joints);
        for (r, f) in probe.iter_mut().zip([
            self.joints[0],
            self.joints[1],
            self.joints[2],
            loads[0],
            loads[1],
            loads[2],
            compression.max(0.),
            self.pressure,
            delta[0],
            delta[1],
            self.side,
            self.action as u8 as f64,
        ]) {
            *r = f as f32;
        }
        self.age += DT;
    }

    fn airborne(&mut self, probe: &mut [f32]) {
        self.pressure = 0.;
        self.model.pad(DT, &mut self.joints, 0., 0.);
        self.respond([0.; 2], 0., probe);
    }

    /// Slide from the round pulp onto a free nail edge. An extended thumb
    /// sweeps in the opposite direction from a flexing finger. The rotations
    /// below transform positions and forces by mutually transposed maps.
    pub fn strike(
        &mut self,
        pos: [f64; 2],
        trace: &mut [f32],
        probe: &mut [f32],
        passage: Option<f64>,
        traction: Option<&mut Traction>,
        mut pin: super::rounded::Follower,
    ) -> Option<[f64; 2]> {
        let leaf = self.nail?;
        self.parting = [0.; 2];
        let offset = self.model.offset(&self.joints);
        let dz = [pos[0] - offset[0], pos[1] - offset[1]];
        let (s, c) = self.pose[7].sin_cos();
        let sign = s.signum();
        let normal = [-c, s];
        let along = [-s.abs(), -sign * c];
        let x = dot(normal, dz);
        let u = self.age / (0.0135 + 0.65 * self.pose[6]);
        let (advance, sweep) = if let Some(across) = passage {
            // The strum has one path through space, in the plane of
            // the strings. Project onto the pad normal and nail tangent.
            let depth = self.pose[6];
            (depth * c + across * s.abs(), across * c - depth * s.abs())
        } else {
            // Start outside the unloaded line and move through the gap
            // in the same stroke. Only a wire already beyond the pad
            // needs a further retraction to avoid inserting stored energy.
            if self.age == 0. {
                self.start = x.min(self.start);
            }
            // The wrist starts to lift as the leading edge clears the pulp.
            (
                self.start + (self.pose[6] - self.start) * ease(u),
                leaf.overlap * 6. * (u - 0.62).max(0.),
            )
        };
        let y = dot(along, dz) + sweep;
        if passage.is_some() && y < -self.model.radius() - 2. * leaf.overlap {
            self.surface = [advance, sweep, 0., 0., x, y, advance - 0.00045, 0.];
            self.last = y;
            self.side = y;
            self.airborne(probe);
            return Some([0.; 2]);
        }
        let h = leaf.length - leaf.overlap + y;
        let distance = leaf.overlap - y;
        // The stroke station is fixed in the motor frame. Joint recoil
        // has a third component along the wire. Positive cable travel
        // points away from the saddle, opposite to the digit's x axis.
        let relative = traction
            .as_ref()
            .map_or(0., |p| -self.model.axial_offset(&self.joints) - p.position);
        let stretch = traction
            .as_ref()
            .filter(|_| self.pressure > 0.)
            .map_or(0., |p| relative - p.slip);
        let (pad, pulp, normal_pad, friction, drag) = if passage.is_some() {
            // A returning wire can meet the *side* of the pulp well
            // before it reaches the underside of the nail. Use signed
            // radial distance, and shear in the local tangent plane.
            let r = self.model.radius();
            let p = x - advance + r;
            let q = y + 2. * leaf.overlap;
            let dist = p.hypot(q).max(1e-10);
            let t = r * q.atan2(p);
            let [f, g, drag] =
                self.model
                    .pad_spatial(DT, &mut self.joints, r - dist, self.last - t, stretch);
            self.last = t;
            (
                r - dist,
                f,
                (p * f - q * g) / dist,
                (p * g + q * f) / dist,
                drag,
            )
        } else {
            let pad = advance - x - 0.0018 * ease(1. - distance / (1.15 * leaf.overlap));
            let [f, g, drag] =
                self.model
                    .pad_spatial(DT, &mut self.joints, pad, self.last - y, stretch);
            self.last = y;
            (pad, f, f, g, drag)
        };
        let shank = if passage.is_some() {
            x + ease(1. + y / leaf.overlap) * (advance - 0.00045 - x)
        } else {
            advance - 0.00045
        };
        let covered = passage.is_some() && y <= -leaf.overlap;
        if !covered
            && (h <= 0. || (shank - x).max(0.) >= 0.55 * h || !h.is_finite() || !shank.is_finite())
        {
            return None;
        }
        let tip = if let Some(strip) = self.strip {
            let motor = [x - shank - dot(normal, pos), h - dot(along, pos)];
            // During a brush, follow the root even while only the pulp
            // is exposed. Otherwise the transverse gap to the previous
            // wire enters the first sticking trial as one step of slip.
            let previous = std::mem::replace(&mut self.motor, motor);
            if covered {
                Default::default()
            } else {
                let free = pin.increment;
                let delta = [
                    dot(normal, free) + pin.compliance * normal_pad,
                    dot(along, free) + pin.compliance * friction,
                ];
                pin.position = [x - shank + delta[0], h + delta[1]];
                let last = if self.age == 0. { motor } else { previous };
                pin.increment = std::array::from_fn(|i| delta[i] + motor[i] - last[i]);
                pin.friction = self.friction;
                strip.step(&mut self.tip, DT, pin)?
            }
        } else if covered {
            Default::default()
        } else {
            leaf.touch(shank, [x, y])
        };
        let escaped = tip.released || (self.strip.is_none() && y >= leaf.overlap);
        let n = if escaped {
            0.
        } else {
            tip.force[0] + normal_pad
        };
        let tangential = if escaped { 0. } else { tip.force[1] + friction };
        let force = [
            n * normal[0] + tangential * along[0],
            n * normal[1] + tangential * along[1],
        ];
        self.side = y;
        // Plot the same end-of-step cylinder as the strip solve. The
        // last ordinate of a stroke is signed surface travel from twist.
        let [face, station] = if self.strip.is_some() && !covered {
            [
                shank + pin.position[0] + pin.compliance * tip.force[0],
                pin.position[1] + pin.compliance * tip.force[1] - (leaf.length - leaf.overlap),
            ]
        } else {
            [x, y]
        };
        self.surface = [
            advance,
            sweep,
            force[0],
            force[1],
            face,
            station,
            shank,
            self.tip[2],
        ];
        self.pressure = if escaped { 0. } else { pulp };
        let axial = if escaped { 0. } else { drag };
        if let Some(p) = traction {
            p.force = axial;
            p.slip = if self.pressure > 0. {
                relative - axial / self.model.shear()
            } else {
                0.
            };
        }
        self.load_tip([-force[0], -force[1], axial], pad, probe);
        trace[2] = n.hypot(tangential) as f32;
        trace[3] = if covered {
            (h - leaf.length) as f32
        } else {
            (tip.station - leaf.length) as f32
        };
        trace[4] = tip.bend as f32;
        self.parting = [self.tip[0], self.tip[1]];
        if escaped {
            self.tip = [0.; 3];
            trace[9] = 1.;
            self.action = Action::Clear;
        } else if passage.is_none() && u > 1.55 {
            return None;
        }
        Some(force)
    }

    pub fn withdraw(&mut self) {
        // Reverse the approach at its current depth. There is no
        // fixed end to raise and no basis to transfer.
        self.age = self.age.max(self.pose[7] - self.age.min(0.050));
    }

    /// Bring the soft pad back to a vibrating span and withdraw along
    /// the same normal. Each joint responds to both components of the
    /// contact reaction. The resting pad has no sweep onto the nail.
    pub fn rest(&mut self, span: &mut Span, p: &Patch, probe: &mut [f32]) -> f64 {
        let (s, c) = self.landing.sin_cos();
        let pos = span.observe(p);
        let [z, y] = self.model.offset(&self.joints);
        let toward = c * (pos[0] - z) - s * (pos[1] - y);
        if self.age == 0. && self.landing != 0. {
            // If a moving wire has crossed the approach clearance,
            // begin an oblique contact outside the wire, unloaded.
            self.start = (toward - cushion::CLEAR).max(0.);
        }
        let motor = |t: f64| {
            let reach = t.min(self.pose[7] - t);
            if self.action == Action::Touch {
                // Decelerate to the unloaded line, then transfer the
                // weight gently. Snapping a loaded pad off the span
                // would itself excite a substantial transverse wave.
                let settle = 0.030_f64.min(0.5 * self.pose[7] - 0.020);
                return self.pose[6] * ease((reach - 0.020) / settle)
                    - cushion::CLEAR * (1. - ease(reach / 0.020));
            }
            let u = ease(reach / 0.020);
            (self.pose[6] + cushion::CLEAR) * u - cushion::CLEAR - self.start * (1. - u)
        };
        let advance = motor(self.age);
        let x = if self.landing == 0. {
            advance + pos[0] - z
        } else {
            advance + toward
        };
        let [elastic, _] = self.model.pad(DT, &mut self.joints, x, 0.);
        let force = if x > 0. {
            let dz = advance - motor(self.age + DT);
            let speed = [
                (c * dz + z - self.last) / DT,
                (-s * dz + y - self.side) / DT,
            ];
            let impedance = cushion::impedance(x, 0.5 * span.card[7]);
            span.press(p, elastic, speed, impedance, self.model.grip(1.), [c, -s])
        } else {
            [0.; 2]
        };
        self.last = z;
        self.side = y;
        self.pressure = (c * force[0] - s * force[1]).max(0.);
        self.surface = [
            advance, 0., -force[0], -force[1], -pos[0], pos[1], 0., self.age,
        ];
        self.respond(force, x, probe);
        if self.age + 0.5 * DT >= self.pose[7] {
            self.action = Action::Clear;
        }
        force[0].hypot(force[1])
    }

    pub fn prepare(&self, span: &Span) -> Patch {
        if self.action == Action::Touch {
            return span.patch(self.pose[8], cushion::HALF);
        }
        let x = span.length_at(self.fret());
        if x >= span.length {
            return Patch::default();
        }
        let inset = self.pose[8];
        let near = span.length_at(self.fret() - 1.) - x;
        span.patch(x + inset, PATCH.min(inset).min(near - inset))
    }

    pub fn plan(
        &mut self,
        span: &Span,
        pad: &Patch,
        crown: &Patch,
        guide: Option<&super::span::Guide>,
    ) {
        let x = span.length_at(self.fret());
        let static_force =
            span.card[1] * span.clearance(0., x) * (1. / x + 1. / (span.card[0] - x));
        let load = if self.start > 0. {
            let needed = span.seating_load(pad, crown, self.start, guide);
            static_force.max(needed)
        } else {
            static_force
        };
        self.landing = match self.action {
            Action::Hammer if self.pose[7] != 0. => self.pose[7],
            Action::Hammer => 0.004,
            _ => 0.015,
        };
        let target = (load + 1.25).max(2.2);
        self.pose[6] = self.model.travel(target).clamp(self.pose[6], 0.009);
    }

    fn advance_to_fret(&self, squeeze: f64) -> f64 {
        let u = self.age / self.landing;
        let progress = if self.landing < 0.01 {
            1. - (1. - u.min(1.)).powi(2)
        } else {
            ease(u)
        };
        // Pressure follows the same continuous stroke on either side of
        // first contact, even when the string seats before full travel.
        progress * (self.start + self.pose[6] + squeeze)
    }

    /// An incoming fingertip stops the speaking span only when it reaches
    /// the crown. A lower finger can be planted on the afterlength before
    /// the higher one departs.
    pub fn land(
        &mut self,
        span: &mut Span,
        pad: &Patch,
        crown: &Patch,
        squeeze: f64,
        probe: &mut [f32],
    ) -> bool {
        let delta = self.model.offset(&self.joints);
        let stroke = self.advance_to_fret(squeeze);
        let v = span.observe(pad);
        let compression = stroke + v[0] - delta[0];
        let y = delta[1] - v[1];
        let [n, t] = self
            .model
            .pad(DT, &mut self.joints, compression, y - self.last);
        self.pressure = n;
        self.last = y;
        self.surface = [
            self.start - stroke,
            0.,
            -n,
            t,
            v[0],
            v[1],
            self.start,
            self.age,
        ];
        self.respond([n, -t], compression, probe);
        span.push(pad, [-n, t]);
        if n > 0. && span.observe(crown)[0] <= -self.start {
            if !span.restop(self.fret(), [0.; 2]) {
                return false;
            }
            self.action = Action::Pressed;
            self.last = 0.;
            self.joints[7] = 0.;
        }
        true
    }

    pub fn draw(&mut self, distance: f64, squeeze: f64) -> bool {
        if self.action != Action::Pressed || !(0.001..=0.008).contains(&distance) {
            return false;
        }
        // Roll from the current indentation. The wire may reach the
        // crown before the end of the stroke, or the hand may be
        // applying extra pressure. Freeze that position at handoff.
        if self.age < self.landing || squeeze != 0. {
            self.pose[6] = (self.advance_to_fret(squeeze) - self.start).clamp(0., 0.010);
        }
        self.age = 0.;
        self.action = Action::Draw;
        self.pose[7] = distance;
        self.last = self.model.offset(&self.joints)[1];
        self.joints[7] = 0.;
        true
    }

    fn rolling(&self) -> (f64, f64) {
        // Curve the stroke towards the next wire before lifting clear.
        // A quadratic path starts tangent to the board.
        let u = ease(self.age / 0.010);
        let travel = self.pose[7] * u;
        let depth = self.pose[6] - (self.pose[6] + 0.001) * u * u;
        (travel, depth)
    }

    fn rim(&self, relative: f64) -> f64 {
        let r = self.model.radius();
        r - (r * r - relative * relative).max(0.).sqrt()
    }

    /// The wire has risen off the fret but may still be touching flesh.
    /// The pad leaves the longer vibrating span through slip or loss of
    /// normal contact. Until then it can absorb energy from the string.
    pub fn peel(&mut self, span: &mut Span, pad: &Patch, probe: &mut [f32]) {
        let (travel, depth) = self.rolling();
        let x = span.length_at(self.fret()) + self.pose[8];
        let clearance = span.clearance(span.fret, x).max(0.);
        let offset = self.model.offset(&self.joints);
        let v = span.observe(pad);
        let slip = travel + offset[1] - v[1];
        let reach = slip - self.tip[0];
        let compression = depth + clearance + v[0] - offset[0] - self.rim(reach);
        let [n, t] = self
            .model
            .pad(DT, &mut self.joints, compression, slip - self.last);
        self.last = slip;
        self.side = v[1];
        self.surface = [-depth, travel, -n, t, v[0], v[1], clearance, self.age];
        if n <= 0. || reach >= self.model.edge(compression) {
            self.action = Action::Clear;
            self.pressure = 0.;
            self.respond([0.; 2], 0., probe);
        } else {
            self.pressure = n;
            span.push(pad, [-n, t]);
            self.respond([n, -t], compression, probe);
        }
    }

    /// The rigid crown carries the normal reaction while the pad grips
    /// the round string. In a pull-off the two lengths resist the sliding
    /// pin in parallel. After sticking or sliding, the edge rolls off.
    /// Neither the side displacement nor the time of escape is an input.
    pub fn bear(
        &mut self,
        span: &mut Span,
        next_fret: f64,
        squeeze: f64,
        lift: [f64; 3],
        probe: Option<&mut [f32]>,
        path: Option<&mut Run>,
    ) -> bool {
        let drawing = self.action == Action::Draw;
        let rising = self.action == Action::Rising;
        let rise = if rising { lift[1] } else { 0. };
        let offset = self.model.offset(&self.joints);
        // Roll up the curved rim of the fingertip. Unloading the
        // pulp reduces both the friction cone and the contact patch.
        let (travel, depth) = if drawing {
            self.rolling()
        } else if rising {
            (0., self.last * (1. - lift[0]))
        } else {
            (0., self.advance_to_fret(squeeze) - self.start)
        };
        let x = span.length_at(self.fret());
        let gap = span.length_at(next_fret) - x;
        let near = span.length_at(self.fret() - 1.) - x;
        if gap <= 0. || near <= 0. || drawing && span.fret != self.fret() {
            return false;
        }
        let end = if next_fret == 0. { span.card[8] } else { 0. };
        let tension = span.card[1];
        let tail = Tail::new(gap, near, self.pose[8], PATCH, [rise, end], tension);
        let y = travel + offset[1];
        let stretch = self.joints[7];
        let mut approach = depth - offset[0];
        if drawing {
            // The string follows the finger until it slips. Measure
            // travel over the curved pad relative to that moving string,
            // starting at the seated contact, even on a recoiling digit.
            let wire = tail.share * self.side + tail.compliance * self.model.shear() * stretch;
            if self.age == 0. {
                self.tip[0] = y - wire;
            }
            approach -= self.rim(y - wire - self.tip[0]);
        }
        let indent = |leg: Tail| {
            self.model
                .indentation(&self.joints, approach + leg.height, leg.compliance)
        };
        let mut bearing = tail;
        let mut compression = indent(tail);
        let sag = approach + tail.height - compression;
        if tail.reaction(sag / tail.compliance) > 0. {
            bearing = tail.supported(rise, tension);
            compression = indent(bearing);
        }
        let [n, _] = self.model.pad(DT, &mut self.joints, compression, 0.);
        self.pressure = n;
        // The hard guide has let go. Until the pad unloads, waves
        // incident on the lifting contact can radiate into the pulp.
        if rising && lift[0] > 0. && path.is_some() && n > 0. && compression > 0. {
            span.yield_end(cushion::impedance(compression, 0.5 * span.card[7]), lift[2]);
        }
        let mut shear = 0.;
        let mut lateral = self.side;
        if drawing {
            // The short leg yields in series with the skin. A shift of
            // the guide carries the pad by share times that distance.
            // The transpose gives the fraction of shear on the guide.
            let skin = self.model.shear();
            let share = tail.share;
            let series = skin / (1. + skin * tail.compliance);
            let demand = skin * stretch + series * (y - self.last);
            let bound = self.model.grip(n);
            shear = span.slide(
                gap,
                &mut self.side,
                series * share * share,
                demand * share,
                bound * share,
            ) / share;
            lateral = share * self.side + tail.compliance * shear;
            self.joints[7] = shear / skin;
            self.last = y;
            // The obstacle clips the pad footprint. Roll the outside
            // of the callus over the string, then lift the digit clear.
            let dz = -span.clearance(next_fret, span.length);
            let clear = y - lateral - self.tip[0] >= self.model.edge(compression);
            let drop = if bearing.gap < gap {
                span.clearance(self.fret() - 1., x)
            } else {
                -dz
            };
            if clear || n * bearing.share <= span.support(bearing.gap, drop) {
                if !span.unpin(next_fret, [dz, self.side], tail, [-n, shear]) {
                    return false;
                }
                self.last = y - lateral;
                self.action = if clear { Action::Clear } else { Action::Peel };
            }
        } else if !rising && self.fret() == span.fret {
            span.roll(self.pose[8], &mut self.side);
        } else {
            self.side = 0.;
        }
        if let Some(path) = path {
            let free = (span.card[8] - span.card[9]) / span.card[0];
            let chord = [(end - rise) / gap - free, -self.side / gap];
            *path = tail.path(chord, [-n, shear], tension);
        }
        self.surface = [
            -depth,
            travel,
            -n,
            shear,
            bearing.height - bearing.compliance * n,
            if drawing { lateral } else { self.side },
            self.start,
            self.age,
        ];
        if let Some(p) = probe {
            self.respond([n, -shear], compression, p);
            if matches!(self.action, Action::Seat | Action::Hammer) && self.age >= self.landing {
                self.action = Action::Pressed;
            }
        }
        true
    }

    /// Withdraw over the same stroke that carries the released line.
    /// Keep the yielding support in bear() until the grip lets go.
    pub fn lift(&mut self, squeeze: f64) {
        self.last = self.advance_to_fret(squeeze) - self.start;
        self.action = Action::Rising;
    }

    /// Wait for the return of the grip shear. The contact force, its
    /// moment on the finger and the wire impulse use one configuration.
    pub fn carry(&mut self, axial: f64, rise: f64, probe: &mut [f32]) {
        let compression = self.surface[4] - self.surface[0] - self.model.offset(&self.joints)[0];
        self.surface[0] += rise;
        self.surface[4] += rise;
        self.load_tip([self.pressure, 0., axial], compression, probe);
    }
}

#[test]
fn g0_roll_starts_at_the_loaded_pad() {
    for (age, squeeze) in [(0.002, 0.), (0.007, 0.001)] {
        let mut f = Finger {
            start: 0.001,
            action: Action::Pressed,
            age,
            landing: 0.004,
            ..Finger::default()
        };
        f.pose[6] = 0.003;
        let depth = f.advance_to_fret(squeeze) - f.start;
        assert!(f.draw(0.003, squeeze));
        let (travel, first) = f.rolling();
        assert_eq!(travel, 0.);
        assert_eq!(first, depth);
    }
}

/// Opposition at the back of a rigid curved handle. The fretting
/// digits supply the applied load. Resolve its reaction along the local
/// normal and let the arm carry the remaining moment and transverse load.
/// This inverse support estimate does not prescribe the fret forces.
pub const SUPPORT: usize = 7 + digit::DOF + 2;

#[derive(Default)]
pub struct Opposition {
    model: Digit,
    pose: [f64; 7],
    joints: [f64; digit::DOF],
    motion: [f64; 2],
}
impl Opposition {
    pub fn mount(&mut self, card: &[f64], pose: [f64; 7]) -> bool {
        let [a, b, c, yaw, tone, roll, slope] = pose;
        if !(-1.0..=1.0).contains(&slope) {
            return false;
        }
        let Some(model) = Digit::new(&card[..digit::DIM], [a, b, c, yaw, tone, roll], true, true)
        else {
            return false;
        };
        self.pose = pose;
        self.model = model;
        true
    }
    pub fn checkpoint(&mut self, card: &[f64], state: &mut [f64], restore: bool) -> bool {
        let (pose, joints) = state.split_at_mut(7);
        let (joints, motion) = joints.split_at_mut(digit::DOF);
        if restore {
            if pose[4] == 0. {
                *self = Self::default();
                return true;
            }
            if !self.mount(card, (&*pose).try_into().unwrap()) {
                return false;
            }
            self.joints.copy_from_slice(joints);
            self.motion.copy_from_slice(motion);
        } else {
            pose.copy_from_slice(&self.pose);
            joints.copy_from_slice(&self.joints);
            motion.copy_from_slice(&self.motion);
        }
        true
    }
    pub fn support(&mut self, normal: f64, rate: f64, probe: &mut [f32]) {
        if self.pose[4] == 0. {
            return;
        }
        let slope = self.pose[6];
        let scale = (1. + slope * slope).sqrt();
        let magnitude = normal * scale;
        // The neck supplies the external load. Only the reaction carried
        // through the deforming tissue acts on the terminal phalanx.
        let (depth, bearing) = if rate > 0. {
            let force =
                self.model
                    .support_motion(DT, &mut self.joints, &mut self.motion, magnitude, rate);
            (self.motion[0], force / scale)
        } else {
            (self.model.support(DT, &mut self.joints, magnitude), normal)
        };
        let loads = self
            .model
            .advance(DT, &mut self.joints, [-bearing, bearing * slope]);
        let delta = self.model.offset(&self.joints);
        for (dst, v) in probe.iter_mut().zip([
            self.joints[0],
            self.joints[1],
            self.joints[2],
            loads[0],
            loads[1],
            loads[2],
            depth,
            magnitude,
            delta[0],
            delta[1],
            slope,
            if normal > 0. { 7. } else { 0. },
        ]) {
            *dst = v as f32;
        }
    }
}
