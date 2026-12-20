use super::{
    RATE,
    moving_span::{Contact, MovingSpan},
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

// Low-frequency travelling root of μω² = T k² + EI k⁴, as in the
// offline Medium::propagation in tools/bowed_strings.rs. In digital
// radians, phase lag over t samples is t*(w - bend*w³/2 + O(w⁵)).
// One first-order allpass contributes d*w - (d³-d)*w³/12. Subtract
// its DC delay from the line so bending does not detune the string.
struct Bend<const N: usize> {
    memory: [f64; N],
    time: f64,
    delay: f64,
    a: f64,
    b: f64,
}

impl<const N: usize> Bend<N> {
    fn new() -> Self {
        Self {
            memory: [0.; N],
            time: 0.,
            delay: 0.,
            a: 0.,
            b: 1.,
        }
    }

    fn tune(&mut self, time: f64, bend: f64) -> f64 {
        // Each path belongs to one wire, so its bend parameter is fixed.
        if self.time == time {
            return time - self.delay;
        }
        self.time = time;
        let target = 6. * bend * time / N as f64;
        let mut d = (target + 1.).cbrt();
        for _ in 0..4 {
            d -= (d * d * d - d - target) / (3. * d * d - 1.);
        }
        self.a = (1. - d) / (1. + d);
        self.b = (1. - self.a * self.a).sqrt();
        self.delay = N as f64 * d;
        time - self.delay
    }

    fn pass(&mut self, mut x: f64) -> f64 {
        // Orthogonal scattering preserves stored energy as the finger moves.
        for s in &mut self.memory {
            let y = self.a * x + self.b * *s;
            *s = self.b * x - self.a * *s;
            x = y;
        }
        x
    }
}

#[derive(Clone)]
struct Line<const N: usize = 512>([f64; N]);
impl<const N: usize> Line<N> {
    fn read(&self, head: usize, delay: f64) -> f64 {
        self.read_tap(head, Tap::new(delay))
    }

    fn read_tap(&self, head: usize, Tap { i, x }: Tap) -> f64 {
        let at = |j| self.0[(head + N + 1 - i - j) & (N - 1)];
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

// Same G afterlength setup as the Concert assembly (violin.py::wolf_weight).
// Its location and tuning were fitted in the studio, not measured on Il Cannone.
struct Sleeve {
    outward: Line<64>,
    inward: Line<64>,
    speed: f64,
    out_bend: Bend<4>,
    in_bend: Bend<4>,
    tap: Tap,
    inertia: f64,
}

impl Sleeve {
    const DISTANCE: f64 = 0.034;
    fn new(row: &[f64], period: f64, bend: f64) -> Self {
        let far = AFTER - Self::DISTANCE;
        let mut out_bend = Bend::new();
        let mut in_bend = Bend::new();
        let time = Self::DISTANCE * period / (2. * row[0]);
        let tap = Tap::new(out_bend.tune(time, bend));
        in_bend.tune(time, bend);
        let omega = std::f64::consts::TAU * 440. * 2.0_f64.powf(4. / 12.);
        let k = omega * (row[2] / row[1]).sqrt();
        let stiffness = row[1] * k * (1. / (k * Self::DISTANCE).tan() + 1. / (k * far).tan());
        Self {
            outward: Line([0.; 64]),
            inward: Line([0.; 64]),
            speed: 0.,
            out_bend,
            in_bend,
            tap,
            inertia: RATE * stiffness / (omega * omega),
        }
    }

    fn scatter(&mut self, head: usize, wave: f64, b: f64, z: f64) -> f64 {
        let a = self.out_bend.pass(self.outward.read_tap(head, self.tap));
        // Midpoint work at the two ports changes the sleeve's kinetic energy.
        let v = (self.inertia * self.speed + z * (a + b)) / (self.inertia + z);
        self.speed = 2. * v - self.speed;
        self.outward.0[head & 63] = wave;
        self.inward.0[head & 63] = v - a;
        v - b
    }
}

const AFTER: f64 = 0.055;

// A moving termination needs two one-way paths. G's last leg starts at
// the sleeve. The other three start at their respective bridge notches.
struct Leg {
    tap: Tap,
    outward: Line<64>,
    inward: Line<64>,
    out_bend: Bend<2>,
    in_bend: Bend<2>,
}

impl Leg {
    fn new(time: f64, bend: f64) -> Self {
        let mut out_bend = Bend::new();
        let mut in_bend = Bend::new();
        let tap = Tap::new(out_bend.tune(time, bend));
        in_bend.tune(time, bend);
        Self {
            tap,
            outward: Line([0.; 64]),
            inward: Line([0.; 64]),
            out_bend,
            in_bend,
        }
    }

    fn returning(&mut self, head: usize) -> f64 {
        self.in_bend.pass(self.inward.read_tap(head, self.tap))
    }
}

// Reduction of fs_couple::floating_termination to the two transverse
// swings of a rigid bar pivoted at the tailgut. For a uniform bar, the
// head sees I/L² = m/3 and the axial preload gives stiffness sum(T)/L.
// The four slots have the same velocity in each plane. No roll or flex.
pub struct Tailpiece {
    inertia: f64,
    stiffness: f64,
    mobility: f64,
    position: [f64; 2],
    speed: [f64; 2],
}
impl Tailpiece {
    pub fn new(card: &[f64]) -> Self {
        // Il Cannone part-volumes.tsv (mm³), assumed ebony as on the
        // fingerboard. Pivot and string row at the drawing's two ends.
        let inertia = 2. * RATE * 13706.5e-9 * 1210. / 3.;
        let mut stiffness = 0.;
        let mut impedance = 0.;
        for row in card[..40].as_chunks::<10>().0 {
            stiffness += row[1] / 0.105;
            impedance += (row[1] * row[2]).sqrt();
        }
        Self {
            inertia,
            stiffness,
            mobility: 1. / (inertia + stiffness / (2. * RATE) + impedance),
            position: [0.; 2],
            speed: [0.; 2],
        }
    }

    fn midpoint(&mut self, plane: usize, drive: f64) -> f64 {
        // Each incident velocity wave a contributes Z(2a - v) to the
        // head. The four -Zv terms are on the left, in mobility.
        let v = self.mobility
            * (self.inertia * self.speed[plane] - self.stiffness * self.position[plane] + drive);
        self.position[plane] += v / RATE;
        self.speed[plane] = 2. * v - self.speed[plane];
        v
    }

    pub fn step(&mut self, strings: &mut [StringState; 4], head: usize) {
        for j in 0..2 {
            let mut drive = 0.;
            let incoming = strings.each_mut().map(|s| {
                let leg = &mut s.planes[j].leg;
                let a = leg.out_bend.pass(leg.outward.read_tap(head, leg.tap));
                drive += 2. * s.z * a;
                a
            });
            let v = self.midpoint(j, drive);
            for (s, a) in strings.iter_mut().zip(incoming) {
                // Retain the round-trip attenuation of the fixed support.
                s.planes[j].leg.inward.0[head & 63] = 0.998 * (v - a);
            }
        }
    }
}

// Two axial elements from frog to contact to tip. This is the single
// interior-node reduction of Strip::predict in tools/bowed_strings.rs.
// SI values from matdb/seed-v1/bow-hair-horse-pitteroff-woodhouse-acustica1998.
#[derive(Default)]
struct Hair {
    lag: f64,
    rate: f64,
    stiffness: f64,
    mobility: f64,
    drive: f64,
}

impl Hair {
    // Half the ribbon mass per strip.
    const MASS: f64 = 0.0045 / 2.;
    const LENGTH: f64 = 0.65;
    const AREA: f64 = Self::MASS / (1100. * Self::LENGTH);
    const INERTIA: f64 = 2. * RATE * Self::MASS / 3.;

    fn position(&mut self, x: f64, acceleration: f64) {
        let geometry = Self::AREA * (1. / x + 1. / (Self::LENGTH - x));
        self.stiffness = 9e9 * geometry;
        let damping = 1_146_268.288_196_476 * geometry;
        self.mobility = 1. / (Self::INERTIA + damping + self.stiffness / (2. * RATE));
        self.drive = Self::MASS * acceleration / 2.;
    }

    fn free(&self) -> f64 {
        self.mobility * (Self::INERTIA * self.rate - self.stiffness * self.lag + self.drive)
    }

    fn advance(&mut self, free: f64, traction: f64) {
        let speed = free + self.mobility * traction;
        self.lag += speed / RATE;
        self.rate = 2. * speed - self.rate;
    }
}

// Waves between two quadrature points on the 10 mm Pitteroff ribbon.
// The transverse crossing takes 1.26 to 4.38 steps on these wires,
// the torsional crossing less than one. As in bowed_strings::Span,
// scatter the fractional delay orthogonally in both directions.
struct Span {
    queue: [[f64; 2]; 8],
    n: usize,
    slot: usize,
    a: f64,
    b: f64,
    state: [f64; 2],
}

impl Span {
    fn new(time: f64) -> Self {
        let a = (1. - time.fract()) / (1. + time.fract());
        Self {
            queue: [[0.; 2]; 8],
            n: time as usize,
            slot: 0,
            a,
            b: (1. - a * a).sqrt(),
            state: [0.; 2],
        }
    }

    fn direct(&self) -> f64 {
        if self.n == 0 { self.a } else { 0. }
    }

    fn incoming(&self, outside: [f64; 2]) -> [f64; 2] {
        let x = if self.n == 0 {
            outside
        } else {
            self.queue[self.slot]
        };
        std::array::from_fn(|i| self.a * x[1 - i] + self.b * self.state[1 - i])
    }

    fn scatter(&mut self, outside: [f64; 2], jump: [f64; 2]) -> [f64; 2] {
        let mut x = [outside[0] + jump[0], outside[1] + jump[1]];
        let back = self.incoming(x);
        if self.n > 0 {
            std::mem::swap(&mut x, &mut self.queue[self.slot]);
            self.slot += 1;
            if self.slot == self.n {
                self.slot = 0;
            }
        }
        self.state = std::array::from_fn(|i| self.b * x[i] - self.a * self.state[i]);
        [back[0] + jump[0], back[1] + jump[1]]
    }
}

// Half-width times the two-point Gauss coordinate gives the offset.
const GAUSS: f64 = 0.5773502691896258;

// A single rocking wrist for all stopped strings. Motion follows the
// Concert player's changing rate and reach (violin_player.py).
pub struct Wrist {
    reach: f64,
    sine: f64,
}

impl Wrist {
    pub fn at(t: f64, vibrato: f64) -> Self {
        let phase =
            std::f64::consts::TAU * (5.95 * t - 0.27 * (2.4 * t).cos() - 0.048 * (6.1 * t).sin());
        Self {
            sine: phase.sin(),
            reach: vibrato * 0.0044 * (0.83 + 0.21 * (3.3 * t).sin() - 0.10 * (8.4 * t).cos()),
        }
    }
}

// The two transverse polarizations share the geometry and material.
struct Plane {
    to_bridge: Bend<1>,
    from_bridge: Bend<1>,
    finger: Bend<24>,
    leg: Leg,
    sleeve: Option<Sleeve>,
    lines: [Line; 3],
    span: Span,
}
impl Plane {
    fn new(row: &[f64], period: f64, bend: f64, g_string: bool, distance: f64) -> Self {
        let leg = Leg::new(distance * period / (2. * row[0]), bend);
        let sleeve = g_string.then(|| Sleeve::new(row, period, bend));
        Self {
            to_bridge: Bend::new(),
            from_bridge: Bend::new(),
            finger: Bend::new(),
            leg,
            sleeve,
            lines: std::array::from_fn(|_| Line([0.; 512])),
            span: Span::new(0.005 * GAUSS * period / row[0]),
        }
    }
    fn incident(&mut self, head: usize, near: Tap) -> (f64, f64) {
        let tail = if let Some(s) = &mut self.sleeve {
            s.in_bend.pass(s.inward.read_tap(head, s.tap))
        } else {
            self.leg.returning(head)
        };
        (
            self.to_bridge.pass(self.lines[0].read_tap(head, near)),
            tail,
        )
    }

    fn outside(
        &mut self,
        head: usize,
        near: Tap,
        delay: f64,
        reflection: f64,
        rear: Option<(f64, f64)>,
    ) -> [f64; 2] {
        let near = self.from_bridge.pass(self.lines[1].read_tap(head, near));
        let line = &self.lines[2];
        // The two taps flank the desired arrival to avoid extra delay.
        let read = |d| {
            0.74 * line.read(head, d) + 0.13 * (line.read(head, d - 1.) + line.read(head, d + 1.))
        };
        let far = if let Some((time, gain)) = rear {
            -self
                .finger
                .pass(reflection * read(delay) + gain * read(time))
        } else {
            -reflection * self.finger.pass(read(delay))
        };
        [near, far]
    }
    fn scatter(
        &mut self,
        head: usize,
        bridge: f64,
        incident: (f64, f64),
        waves: [f64; 2],
        jump: [f64; 2],
        z: f64,
    ) {
        let [left, right] = self.span.scatter(waves, jump);
        let mut tail = bridge - incident.1;
        if let Some(sleeve) = &mut self.sleeve {
            tail = sleeve.scatter(head, tail, self.leg.returning(head), z);
        }
        self.leg.outward.0[head & 63] = tail;
        for (line, y) in self
            .lines
            .iter_mut()
            .zip([left, bridge - incident.0, right])
        {
            line.0[head] = y;
        }
    }
}

// Same split as violin.py::bow and bowed_strings::SharedBow. The
// unbonded hairs share tension and mass, not a solid rectangular EI.
pub fn ribbon_strip() -> MovingSpan {
    let ei = 9e9 * Hair::AREA.powi(2) / (4. * std::f64::consts::PI * 100.);
    MovingSpan::new(RATE, Hair::LENGTH, Hair::MASS, 30., ei, 20., 64)
}

// Midpoint contact of the moving hair with the normal string port,
// following tools/bowed_strings.rs::Follower. A lifted bow cannot pull.
#[derive(Default)]
struct Follower {
    speed: f64,
    gap: f64,
}
impl Follower {
    fn press(&mut self, drive: f64, free: f64, mobility: f64) -> f64 {
        if drive == 0. {
            *self = Self::default();
            return 0.;
        }
        let y = 1. / (2. * Hair::INERTIA);
        let closing = self.speed + y * drive - free - self.gap * RATE;
        let reaction = closing.max(0.) / (y + mobility);
        self.gap = (-closing / RATE).max(0.);
        self.speed += 2. * y * (drive - reaction);
        reaction
    }
}

// cello_player::string_ends. The portion reaching the next stop crosses
// the partly seated pad twice. Omit later bounces between the two pads.
struct Rear {
    time: f64,
    twist: f64,
    weight: f64,
    reflection: f64,
    twist_return: f64,
}

pub struct StringState {
    pub z: f64,
    pub traction: f64,
    pub reactions: [f64; 2],
    length: f64,
    period: f64,
    bend: f64,
    planes: [Plane; 2],
    follower: Follower,
    vertical: [f64; 2],
    hair: [Hair; 2],
    twist_span: Span,
    offset: f64,
    beta: f64,
    twist_period: f64,
    near_tap: Tap,
    twist_near_tap: Tap,
    torsion: f64,
    twist_loss: f64,
    rosin: [Rosin; 2],
    twist: [Line; 2],
    pub ratio: f64,
    pub speed: f64,
    pub pressure: f64,
    pub position: f64,
    hair_offset: f64,
    station: f64,
    pub contact: f64,
    destination: f64,
    pad_open: Option<bool>,
    bearing: f64,
    rear: Option<Rear>,
    age: f64,
    reach_scale: f64,
    direction: f64,
    active: bool,
    transition: f64,
    weight: f64,
    glide: f64,
    landing: f64,
    twist_return: f64,
    damping: f64,
    shift: f64,
    sweep: f64,
    torsion_loss: f64,
}

impl StringState {
    pub fn new(row: &[f64], i: usize) -> Self {
        let g_string = i == 0;
        let length = row[0];
        let beta = row[6] / length;
        let period = 2. * length * RATE * (row[2] / row[1]).sqrt();
        let twist_period = RATE / row[7];
        let q = row[9];
        let bend = row[3] * row[2] * (RATE / row[1]).powi(2);
        let distance = if g_string {
            AFTER - Sleeve::DISTANCE
        } else {
            AFTER
        };
        let mut string = Self {
            // Signed distances along the bridge arc at the card's
            // nominal 26 mm bow station, from violin.py::bow.
            hair_offset: [0.01690406, 0.00529954, -0.00557650, -0.01690406][i],
            traction: 0.,
            reactions: [0.; 2],
            z: (row[1] * row[2]).sqrt(),
            length,
            period,
            bend,
            planes: std::array::from_fn(|_| Plane::new(row, period, bend, g_string, distance)),
            follower: Follower::default(),
            vertical: [0.; 2],
            hair: [Hair::default(), Hair::default()],
            twist_span: Span::new(0.005 * GAUSS * twist_period / length),
            offset: 0.005 * GAUSS / length,
            beta,
            twist_period,
            near_tap: Tap::new(beta * period * 0.5),
            twist_near_tap: Tap::new(beta * twist_period),
            torsion: 0.5 / row[8],
            twist_loss: std::f64::consts::PI / q,
            twist: std::array::from_fn(|_| Line([0.; 512])),
            rosin: [Rosin::new(), Rosin::new()],
            ratio: 1.,
            destination: 1.,
            pad_open: None,
            bearing: 1.,
            rear: None,
            age: 0.,
            reach_scale: 1.,
            active: false,
            direction: -1.,
            speed: 0.,
            pressure: 0.,
            position: 0.122,
            station: row[6],
            contact: row[6],
            transition: 0.,
            weight: 0.,
            glide: 0.,
            landing: 0.,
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
            // The player places the lifted hair back on the string.
            // A short pause can end before the grip has decayed to zero.
            if !self.active {
                self.follower = Follower::default();
            }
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
            // Start a new stop a little below pitch. A connected slide
            // follows the player's finger without a second approach.
            self.landing = 0.0021 * target / self.length;
        } else {
            self.glide = 0.005;
            self.landing = 0.;
        }
        self.destination = target;
        self.reach_scale = target.powf(0.6);
        self.weight = effort;
    }

    // The player controls travel and contact load. Neither is a sound envelope.
    pub fn hand(
        &mut self,
        draw: f64,
        wrist: &Wrist,
        pressure: f64,
        dt: f64,
        balance: f64,
        player: Option<super::player::Gesture>,
    ) -> f64 {
        self.age += dt;
        // The hand eases toward the two ends of the usable hair. A small
        // skew of the stroke also moves the contact point along the string.
        let stroke = (self.position - 0.325) / 0.24;
        // A deliberate singing stroke. Catch the string, then open the
        // arm over the first part of the draw. These are player inputs.
        let age = self.age - self.transition;
        let ease = |t: f64| {
            let t = t.clamp(0., 1.);
            t * t * (3. - 2. * t)
        };
        let draw = draw * self.weight;
        // Reverse before the frog or tip. Slow down across the turn.
        if self.active
            && ((self.position > 0.564 && self.direction > 0.)
                || (self.position < 0.086 && self.direction < 0.))
        {
            self.direction = -self.direction;
        }
        // Spend more hair through the middle of a sustained draw. Let the
        // initial impulse carry the hand, then gather speed for the phrase.
        let span = 1. - stroke * stroke;
        let motion = |t| {
            let impulse = 1.04 * (1. - ease(t / 0.135));
            let weight = 1. + balance * ease(t / 0.21);
            // Reserve hair for a long note. Let the arm settle after
            // the first swell, with a smaller swell on subsequent draws.
            let sustain = ease((t - 0.74) / 0.94);
            let opening = 0.73 + 0.12 * span + 0.43 * span * ease(t / 0.48) + impulse;
            let long = 0.52 + 0.19 * span;
            (draw * (opening + (long - opening) * sustain) * weight)
                .min(0.80 / (1. + balance.abs()))
        };
        let speed = motion(age);
        let moving = self.active && self.age >= self.transition;
        let wanted = if moving { self.direction * speed } else { 0. };
        let tau = if self.active { 0.007 } else { 0.016 };
        let change = if let Some(g) = player {
            let dv = g.speed - self.speed;
            self.speed = g.speed;
            self.position = g.position;
            dv
        } else {
            let dv = (wanted - self.speed) * (dt / tau).min(1.);
            self.speed += dv;
            self.position = (self.position + dt * self.speed).clamp(0.055, 0.595);
            dv
        };
        let at = self.position
            + if player.is_some() {
                self.hair_offset
            } else {
                0.
            };
        for hair in &mut self.hair {
            hair.position(at, change / dt);
        }
        // Work nearer the bridge on a loaded stroke, retreat to the
        // fingerboard when playing lightly. Keep the E twist return causal.
        let distance = self.station + 0.020 * (1. - pressure) + 0.013 * (self.position - 0.325)
            - 0.0015 * ease(age / 0.27);
        let minimum = self.length * (self.offset + 1. / self.twist_period);
        let target = (distance * self.destination.sqrt()).clamp(0.018_f64.max(minimum), 0.042);
        self.contact = player.map_or(self.contact + (target - self.contact) * (dt / 0.062), |g| {
            g.station
        });
        self.beta = self.contact / self.length;
        // Both directions share the bridge delay until the next hand update.
        // The stop still moves every sample, so its taps stay in advance().
        let short = (self.beta - self.offset) * self.period * 0.5;
        let [side, normal] = &mut self.planes;
        self.near_tap = Tap::new(side.to_bridge.tune(short, self.bend));
        side.finger.tune(
            (self.ratio - self.beta - self.offset) * self.period,
            self.bend,
        );
        // Copy coefficients only. Each direction stores its own wave energy.
        for path in [
            &mut side.from_bridge,
            &mut normal.to_bridge,
            &mut normal.from_bridge,
        ] {
            path.a = side.to_bridge.a;
            path.b = side.to_bridge.b;
        }
        normal.finger.a = side.finger.a;
        normal.finger.b = side.finger.b;
        self.twist_near_tap = Tap::new((self.beta - self.offset) * self.twist_period);
        self.twist_return = (-self.twist_loss * (self.beta - self.offset)).exp();
        let depth = if self.active {
            wrist.reach * self.reach_scale * ease((age - 0.016) / 0.104)
        } else {
            0.
        };
        // Slide admits stops arbitrarily close to the nut. Limit both sides
        // of the excursion so the oscillation stays centred on the stop.
        let excursion = (depth / self.length).min(1. - self.destination);
        let scoop = if self.active {
            self.landing * (1. - ease(age / 0.045))
        } else {
            0.
        };
        let position =
            self.destination + (excursion * wrist.sine + scoop).min(1. - self.destination);
        let (position, glide) = if let Some(g) = player {
            // The wrist keeps its phase, but each new fingertip must
            // settle before it can rock. Use the Concert player's slow
            // onset and slightly low centre (violin_player.py).
            let rolling = if self.active && g.pad_force > 0. {
                let depth = wrist.reach * self.reach_scale * ease((g.contact_time - 0.024) / 0.144);
                let width = (depth / self.length).min(g.stop / 1.19);
                g.seating * width * (wrist.sine + 0.19)
            } else {
                0.
            };
            // A newly seated stop switches the reflecting boundary.
            // Gliding between the two would sweep through unplayed pitches.
            (
                (1. - g.stop + rolling).min(1.),
                if g.melody { dt } else { 0.0009 },
            )
        } else {
            (position, if self.active { self.glide } else { 0.04 })
        };
        self.sweep = (position - self.ratio) * (dt / glide.max(dt)).min(1.) / 8.;
        self.torsion_loss = (-self.twist_loss * (self.ratio - self.beta - self.offset)).exp();
        // Loss when a new stop seats, retained while its position is changing.
        self.shift = (self.shift - dt).max(0.);
        self.damping = (self.shift * 220.).min(0.85);
        self.pad_open = player.map(|g| g.pad_force == 0.);
        self.bearing = 1.;
        self.rear = None;
        if let Some(g) = player {
            // A soft stop absorbs the incoming wave while the finger
            // is coming down. At the board the pad presents its loaded
            // tangent stiffness times a relaxation time as an impedance.
            let p = g.pad_force;
            if p > 0. {
                let loss = |f| 2. * self.z / (self.z + super::player::pad_impedance(f));
                self.damping = self.damping.max(loss(p));
                self.bearing = g.seating;
                if g.seating < 1. {
                    let (ratio, reflection) = g
                        .behind
                        .map_or((1., 0.997), |(stop, f)| (1. - stop, 0.989 - loss(f)));
                    let segment = ratio - self.beta - self.offset;
                    self.rear = Some(Rear {
                        time: segment * self.period - self.planes[0].finger.delay,
                        twist: segment * self.twist_period,
                        weight: (1. - g.seating).powi(2),
                        reflection,
                        twist_return: (-self.twist_loss * segment).exp(),
                    });
                }
            }
            if !self.active || g.load == 0. {
                return 0.;
            }
            let drive = self.z * self.ratio / self.beta;
            // The soloist lightens at each turn and gathers load as the
            // arm accelerates. A full attack pinch can choke short strokes.
            if g.melody {
                let speed = self.speed.abs();
                // Start from rest against the current speed. Across a
                // slur the moving arm can prepare the next contact.
                let grip = if g.slur {
                    0.17 + drive * (0.66 * g.ahead + 0.43 * speed)
                } else {
                    0.15 + drive * 1.04 * speed
                };
                // The duration of a live note isn't known in advance.
                // Lean only once the player has held it, as in Concert.
                let lean = ease((age - 0.18) / 0.42) * ease(1. - speed / 0.55);
                return pressure * g.load * (grip + (0.42 * drive * speed).min(0.52) * lean);
            }
            // Look ahead on the arm's actual draw, including on chords.
            // The separate bows have a different speed and momentum.
            let grip = 0.17
                + drive * (0.66 * g.ahead + 0.43 * self.speed.abs())
                + 0.46 * ease(1. - age / 0.09);
            return pressure * grip * ease(age / 0.014) * g.load;
        }
        if moving {
            let drive = self.z * self.ratio / self.beta;
            let pinch = 0.66 * ease(1. - age / 0.09);
            let lead = motion(age + 0.032);
            let effort = 0.17 + drive * (0.66 * lead + 0.43 * self.speed.abs()) + pinch;
            effort * ease(age / 0.008) * pressure
        } else {
            0.
        }
    }

    pub fn load(&mut self, grip: f64, dt: f64) {
        self.pressure +=
            (grip - self.pressure) * (dt / if grip > 0. { 0.004 } else { 0.003 }).min(1.);
        if !self.active && self.pressure < 1e-5 {
            self.pressure = 0.;
        }
    }

    // Tilt the bow towards the fingerboard for a light stroke, as in
    // Concert ribbon_load. Lay the hair flat as the hand bears down.
    fn near_weight(&self) -> f64 {
        0.5 * (1. - GAUSS * (1. - self.pressure / 2.3).max(0.))
    }

    pub fn rise(&self) -> f64 {
        let near = self.near_weight();
        near * self.rosin[0].rise + (1. - near) * self.rosin[1].rise
    }

    pub fn incident(&mut self, plane: usize, head: usize) -> (f64, f64) {
        self.planes[plane].incident(head, self.near_tap)
    }

    fn reflection(&self) -> f64 {
        // In Independent a stop can arrive between two hand steps.
        let reflection = if self.pad_open.unwrap_or(self.destination == 1.) {
            0.997
        } else {
            0.989
        };
        self.bearing * (reflection - self.damping)
    }

    pub fn contact_ports(&mut self, head: usize, engaged: f64) -> [Contact; 2] {
        self.ratio += self.sweep;
        let segment = self.ratio - self.beta - self.offset;
        let delay = segment * self.period - self.planes[0].finger.delay;
        // A steady load on the real ribbon must come to rest against
        // the nut or fingerboard. As in Concert, only the sliding plane
        // sees pad loss. Independent retains the free follower model.
        let support = if self.pad_open.is_some() {
            self.bearing
        } else {
            self.reflection()
        };
        let normal = &mut self.planes[1];
        let rear = self.rear.as_ref().map(|r| (r.time, r.weight));
        self.vertical = normal.outside(head, self.near_tap, delay, support, rear);
        let arriving = normal.span.incoming(self.vertical);
        let near = self.near_weight();
        std::array::from_fn(|k| Contact {
            fraction: (self.position + self.hair_offset) / Hair::LENGTH,
            drive: engaged * self.pressure * [near, 1. - near][k],
            mobility: 0.5 / self.z,
            free: self.vertical[k] + arriving[k],
        })
    }

    pub fn press_independent(&mut self, ports: [Contact; 2]) -> [f64; 2] {
        let a = self.near_weight();
        let b = 1. - a;
        let free = a * ports[0].free + b * ports[1].free;
        let load = self
            .follower
            .press(self.pressure, free, ports[0].mobility * (a * a + b * b));
        [a * load, b * load]
    }

    pub fn advance(
        &mut self,
        head: usize,
        law: &Law,
        bridge: [f64; 2],
        incident: [(f64, f64); 2],
        loads: [f64; 2],
    ) -> bool {
        let segment = self.ratio - self.beta - self.offset;
        let delay = segment * self.period - self.planes[0].finger.delay;
        let side = self.reflection();
        let mobility = 0.5 / self.z;
        let [lateral, normal] = &mut self.planes;
        normal.scatter(
            head,
            bridge[1],
            incident[1],
            self.vertical,
            loads.map(|f| f * mobility),
            self.z,
        );
        let rear = self
            .rear
            .as_ref()
            .map(|r| (r.time, r.weight * r.reflection));
        let waves = lateral.outside(head, self.near_tap, delay, side, rear);
        let mut returned = self.bearing
            * self.torsion_loss
            * self.twist[1].read(head, segment * self.twist_period);
        if let Some(r) = &self.rear {
            returned += r.weight * r.twist_return * self.twist[1].read(head, r.twist);
        }
        let spin = [
            -self.twist_return * self.twist[0].read_tap(head, self.twist_near_tap),
            -returned,
        ];
        let back = lateral.span.incoming(waves);
        let twist = self.twist_span.incoming(spin);
        let lag = self.hair.each_ref().map(Hair::free);
        let free =
            std::array::from_fn(|i| self.speed - lag[i] - waves[i] - back[i] - spin[i] - twist[i]);
        let Some(force) = Rosin::pair(
            &mut self.rosin,
            law,
            loads,
            free,
            mobility + self.torsion + self.hair[0].mobility,
            self.twist_span.direct() * self.torsion,
        ) else {
            return false;
        };
        self.traction = force[0] + force[1];
        for i in 0..2 {
            self.reactions[i] += loads[i];
            self.hair[i].advance(lag[i], force[i]);
        }
        lateral.scatter(
            head,
            bridge[0],
            incident[0],
            waves,
            force.map(|f| f * mobility),
            self.z,
        );
        let spin_out = self
            .twist_span
            .scatter(spin, force.map(|f| f * self.torsion));
        for (line, y) in self.twist.iter_mut().zip(spin_out) {
            line.0[head] = y;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g0_tailpiece_stores_the_net_work_of_all_four_slots() {
        let mut card = [0.; 40];
        for (i, row) in card.as_chunks_mut::<10>().0.iter_mut().enumerate() {
            row[1] = 45. + i as f64;
            row[2] = 0.002 / (i + 1) as f64;
        }
        let z: [f64; 4] = std::array::from_fn(|i| (card[10 * i + 1] * card[10 * i + 2]).sqrt());
        let mut bar = Tailpiece::new(&card);
        let mut work = 0.;
        for n in 0..2048 {
            let mut incident = [0.; 4];
            if n < 512 {
                incident[n / 128] = (n as f64 * 0.023).sin();
            }
            let drive = (0..4).map(|i| 2. * z[i] * incident[i]).sum();
            let v = bar.midpoint(0, drive);
            for (a, impedance) in incident.into_iter().zip(z) {
                work += impedance * (a * a - (v - a).powi(2)) / RATE;
            }
            let mass = bar.inertia / (2. * RATE);
            let energy =
                0.5 * (mass * bar.speed[0].powi(2) + bar.stiffness * bar.position[0].powi(2));
            assert!((energy - work).abs() < 1e-15);
        }
        assert!(work > 0.);
        assert_eq!(bar.midpoint(1, 0.), 0.);
    }

    #[test]
    fn g1_bent_g_matches_the_travelling_root_at_one_khz() {
        // Measure the actual impulse response, including the compensating delay.
        let (time, bend) = (430., 0.5166);
        let mut path = Bend::<24>::new();
        let delay = path.tune(time, bend);
        let w = std::f64::consts::TAU * 1000. / RATE;
        let root = (2. / (1. + (1. + 4. * bend * w * w).sqrt())).sqrt();
        let (mut re, mut im) = (0., 0.);
        for n in 0..256 {
            let y = path.pass(if n == 0 { 1. } else { 0. });
            let phase = w * (n as f64 + delay - time * root);
            re += y * phase.cos();
            im += y * phase.sin();
        }
        assert!((re - 1.).abs() < 1e-6 && im.abs() < 0.001);
    }

    #[test]
    fn g0_changing_bend_delay_preserves_wave_energy() {
        let mut path = Bend::<24>::new();
        let mut output = 0.;
        for n in 0..128 {
            path.tune(430. - n as f64, 0.5166);
            output += path.pass(if n == 0 { 1. } else { 0. }).powi(2);
            let stored: f64 = path.memory.iter().map(|x| x * x).sum();
            assert!((output + stored - 1.).abs() < 1e-12);
        }
    }
}
