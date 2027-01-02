use super::{
    Invalid, RATE,
    assembly::{Strip, Supports, Wire},
    causal_transit::Medium,
    cycle_loss::ShaftLoss,
    flexural::{FlexuralTransit as Bend, Flexure},
    hysteretic::HystereticTransit,
    impedance::TranslatingMount,
    moving_span::Contact,
    rosin::{Law, Rosin},
    short_span::ShortSpan,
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

// A long, heavy wire can take more than 2300 ticks to make the round
// trip. Only the return from the movable stop needs that much history.
pub(super) const HISTORY: usize = 4096;
const FLIGHT: usize = HISTORY / 2;
const LEG: usize = 256;
const TWIST: usize = 1024;

#[derive(Clone)]
struct Line<const N: usize = 512>([f64; N]);
impl<const N: usize> Line<N> {
    fn write(&mut self, head: usize, y: f64) {
        self.0[head & (N - 1)] = y;
    }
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

// A point mass transfers momentum between adjacent sections. No target
// frequency is involved in the scattering or the construction of the load.
#[derive(Clone)]
struct Sleeve {
    outward: Line<64>,
    inward: Line<64>,
    mount: TranslatingMount,
    out_bend: Dispersion<4, 2>,
    in_bend: Dispersion<4, 2>,
    tap: Tap,
}

impl Sleeve {
    fn new(wire: &Wire, period: f64, bend: Flexure) -> Result<Self, Invalid> {
        let time = wire.station * period / (2. * wire.propagation[0]);
        let out_bend = Dispersion::resolve(time, bend, 1.).ok_or(Invalid::Singular)?;
        let in_bend = Dispersion::resolve(time, bend, 1.).ok_or(Invalid::Singular)?;
        let tap = Tap::new(time - out_bend.delay());
        let z = (wire.propagation[1] * wire.propagation[2]).sqrt();
        Ok(Self {
            outward: Line([0.; 64]),
            inward: Line([0.; 64]),
            mount: TranslatingMount::new(wire.mass, 0., 0., 2. * z, 1. / RATE)
                .map_err(|_| Invalid::Singular)?,
            out_bend,
            in_bend,
            tap,
        })
    }

    fn scatter(&mut self, head: usize, wave: f64, b: f64, z: f64) -> Option<f64> {
        let a = self.out_bend.pass(self.outward.read_tap(head, self.tap));
        // Midpoint work at the two ports changes the sleeve's kinetic energy.
        let v = self.mount.advance(2. * z * (a + b)).ok()?;
        self.outward.write(head, wave);
        self.inward.write(head, v - a);
        Some(v - b)
    }
}

// The last leg starts at an optional sleeve or at the bridge notch.
#[derive(Clone)]
struct Leg {
    tap: Tap,
    outward: Line<LEG>,
    inward: Line<LEG>,
    out_bend: Bend<2>,
    in_bend: Bend<2>,
}

impl Leg {
    fn new(time: f64, bend: Flexure) -> Result<Self, Invalid> {
        let mut out_bend = Bend::new();
        let mut in_bend = Bend::new();
        let tap = Tap::new(out_bend.tune(time, bend).map_err(|_| Invalid::Singular)?);
        in_bend.follow(&out_bend);
        Ok(Self {
            tap,
            outward: Line([0.; LEG]),
            inward: Line([0.; LEG]),
            out_bend,
            in_bend,
        })
    }

    fn returning(&mut self, head: usize) -> f64 {
        self.in_bend.pass(self.inward.read_tap(head, self.tap))
    }
}

// Reduction of fs_couple::floating_termination to the two transverse
// swings of a rigid bar pivoted at the tailgut. For a uniform bar, the
// head sees I/L² = m/3 and the axial preload gives stiffness sum(T)/L.
// The four slots have the same velocity in each plane. No roll or flex.
#[derive(Clone)]
pub struct PivotBar {
    axes: [TranslatingMount; 2],
}
impl PivotBar {
    pub fn new(support: Supports, wires: &[Wire]) -> Result<Self, Invalid> {
        let mass = support.volume * support.density / 3.;
        let mut stiffness = 0.;
        let mut impedance = 0.;
        for wire in &wires[..support.count] {
            let row = &wire.propagation;
            stiffness += row[1] / support.pivot;
            impedance += (row[1] * row[2]).sqrt();
        }
        let axis = TranslatingMount::new(mass, 0., stiffness, impedance, 1. / RATE)
            .map_err(|_| Invalid::Singular)?;
        Ok(Self { axes: [axis; 2] })
    }

    pub fn step(&mut self, strings: &mut [StringState], head: usize) -> bool {
        for j in 0..2 {
            let mut drive = 0.;
            let mut incoming = [0.; 4];
            for (s, slot) in strings.iter_mut().zip(&mut incoming) {
                let leg = &mut s.planes[j].leg;
                let a = leg.out_bend.pass(leg.outward.read_tap(head, leg.tap));
                drive += 2. * s.z * a;
                *slot = a;
            }
            let Ok(v) = self.axes[j].advance(drive) else {
                return false;
            };
            for (s, a) in strings.iter_mut().zip(incoming) {
                // Retain the round-trip attenuation of the fixed support.
                s.planes[j]
                    .leg
                    .inward
                    .write(head, s.wire.tail_return * (v - a));
            }
        }
        true
    }
}

// Two axial elements from frog to contact to tip. This is the single
// interior-node reduction of Strip::predict in tools/bowed_strings.rs.
// SI values from matdb/seed-v1/bow-hair-horse-pitteroff-woodhouse-acustica1998.
#[derive(Clone, Default)]
struct AxialNode {
    lag: f64,
    rate: f64,
    stiffness: f64,
    mobility: f64,
    drive: f64,
}

impl AxialNode {
    fn position(&mut self, strip: Strip, x: f64, acceleration: f64) {
        let geometry = strip.area * (1. / x + 1. / (strip.length - x));
        self.stiffness = strip.modulus * geometry;
        let damping = strip.viscosity * geometry;
        self.mobility = 1. / (strip.inertia + damping + self.stiffness / (2. * RATE));
        self.drive = strip.mass * acceleration / 2.;
    }

    fn free(&self, inertia: f64) -> f64 {
        self.mobility * (inertia * self.rate - self.stiffness * self.lag + self.drive)
    }

    fn advance(&mut self, free: f64, traction: f64) {
        let speed = free + self.mobility * traction;
        self.lag += speed / RATE;
        self.rate = 2. * speed - self.rate;
    }
}

type Span = ShortSpan<16>;

// Half-width times the two-point Gauss coordinate gives the offset.
pub(super) const GAUSS: f64 = 0.5773502691896258;

// On a very stiff cable the phase delay in the allpasses alone can
// exceed the shortest transit. Pick the order once at admission. Both
// orders match the same cubic phase and keep their state as the pad moves.
#[derive(Clone)]
enum Dispersion<const N: usize, const M: usize> {
    Full(Bend<N>),
    Short(Bend<M>),
}

impl<const N: usize, const M: usize> Dispersion<N, M> {
    fn resolve(time: f64, bend: Flexure, minimum: f64) -> Option<Self> {
        let mut full = Bend::new();
        let mut short = Bend::new();
        if full.tune(time, bend).is_ok_and(|x| x >= minimum) {
            Some(Self::Full(full))
        } else if short.tune(time, bend).is_ok_and(|x| x >= minimum) {
            Some(Self::Short(short))
        } else {
            None
        }
    }

    fn tune(&mut self, other: &mut Self, samples: f64, bend: Flexure) -> Option<()> {
        match (self, other) {
            (Self::Full(a), Self::Full(b)) => {
                a.tune(samples, bend).ok()?;
                b.follow(a);
            }
            (Self::Short(a), Self::Short(b)) => {
                a.tune(samples, bend).ok()?;
                b.follow(a);
            }
            _ => return None,
        }
        Some(())
    }

    fn delay(&self) -> f64 {
        match self {
            Self::Full(x) => x.delay(),
            Self::Short(x) => x.delay(),
        }
    }

    fn pass(&mut self, y: f64) -> f64 {
        match self {
            Self::Full(x) => x.pass(y),
            Self::Short(x) => x.pass(y),
        }
    }
}

type StopPath = Dispersion<24, 12>;

// Pairs in the kernel of the material's loss. The wave it returns left
// that many steps ago, so the way to the stop and back must be longer.
const PAIRS: usize = 24;
type Material = HystereticTransit<PAIRS>;

fn lossy(wire: &Wire) -> bool {
    wire.propagation[4] > 0. || wire.propagation[5] > 0.
}

fn stop_path(wire: &Wire, strip: Strip, support: Supports, bend: Flexure) -> Option<StopPath> {
    let [length, tension, mu, _, _, _, at, ..] = wire.propagation;
    let span = if support.board > 0. {
        support.return_leg(length)
    } else {
        length - at
    };
    let delay = 2. * (span - strip.edge()) * RATE * (mu / tension).sqrt();
    // The two flanking taps of the return read one step to each side.
    let least = if lossy(wire) { PAIRS as f64 + 3. } else { 2. };
    StopPath::resolve(delay, bend, least)
}

// A masked circular-buffer index cannot distinguish a physical transit
// from one that has wrapped. Admit each path before the first substep.
pub(super) fn resolved(wire: &Wire, strip: Strip, support: Supports) -> bool {
    let [length, tension, mu, ei, _, _, at, twist, torsion, q] = wire.propagation;
    let samples = RATE * (mu / tension).sqrt();
    let Ok(bend) = Flexure::new(ei, tension, mu, RATE) else {
        return false;
    };
    let edge = strip.edge();
    // Each crossing must fit in the line after accounting for flexure.
    let (near, far, returning, twist_near) = if support.board > 0. {
        let closest = support.near();
        if support.travel.is_some()
            && support.shortest() * length < closest + support.return_leg(length)
        {
            return false;
        }
        (
            closest,
            support.farthest(),
            support.return_leg(length),
            support
                .travel
                .map_or(0.020 * support.station_scale(), |_| closest),
        )
    } else {
        (at, at, length - at, at)
    };
    let short = (near - edge) * samples;
    if !samples.is_normal()
        || !(1. ..17.).contains(&(2. * edge * samples))
        || returning <= edge
        || 2. * length * samples >= (HISTORY - 3) as f64
        || (far - edge) * samples >= (FLIGHT - 2) as f64
    {
        return false;
    }
    let tail = Bend::<2>::new().tune((wire.after - wire.station) * samples, bend);
    let approach = Bend::<1>::new().tune(short, bend);
    let twist_ok = if twist == 0. {
        // All three torsion coefficients must be absent together.
        torsion == 0. && q == 0.
    } else {
        let period = RATE / twist;
        (0. ..17.).contains(&(edge * period / length))
            && (twist_near - edge) * period >= length
            && (returning - edge) * period >= length
            && period < (TWIST - 2) as f64
            && (0.5 / torsion).is_normal()
            && (std::f64::consts::PI / q).is_normal()
    };
    let sleeve = wire.station * samples;
    twist_ok
        && tail.is_ok_and(|x| (1. ..(LEG - 2) as f64).contains(&x))
        && (wire.mass == 0.
            || Dispersion::<4, 2>::resolve(sleeve, bend, 1.)
                .is_some_and(|path| sleeve - path.delay() < 62.))
        && approach.is_ok_and(|x| x >= 1.)
        && stop_path(wire, strip, support, bend).is_some()
        && (near..=far).contains(&at)
        && (tension * mu).is_normal()
}

// A single rocking wrist for all stopped strings. Motion follows the
// Concert player's changing rate and reach (violin_player.py).
pub struct Wrist {
    reach: f64,
    sine: f64,
    absolute: bool,
}

impl Wrist {
    pub fn at(t: f64, vibrato: f64) -> Self {
        let phase =
            std::f64::consts::TAU * (5.95 * t - 0.27 * (2.4 * t).cos() - 0.048 * (6.1 * t).sin());
        Self {
            sine: phase.sin(),
            reach: vibrato * 0.0044 * (0.83 + 0.21 * (3.3 * t).sin() - 0.10 * (8.4 * t).cos()),
            absolute: false,
        }
    }

    pub fn rocking(phase: f64, reach: f64) -> Self {
        Self {
            sine: (std::f64::consts::TAU * phase).sin(),
            reach,
            absolute: true,
        }
    }
}

// The two transverse polarizations share the geometry and material.
#[derive(Clone)]
struct Plane {
    spreading: f64,
    material: Option<Box<Material>>,
    to_bridge: Bend<1>,
    from_bridge: Bend<1>,
    finger: StopPath,
    leg: Leg,
    sleeve: Option<Sleeve>,
    // The free contact can reach well past midspan. Keep a one-way
    // flight in each direction without growing the audio thread stack.
    lines: [Box<Line<FLIGHT>>; 2],
    reflected: Box<Line<HISTORY>>,
    span: Span,
    // Mean speed at the two edges of the contact in the last step.
    moving: f64,
}
impl Plane {
    fn new(
        wire: &Wire,
        period: f64,
        bend: Flexure,
        strip: Strip,
        support: Supports,
    ) -> Result<Self, Invalid> {
        let row = &wire.propagation;
        let distance = wire.after - wire.station;
        let leg = Leg::new(distance * period / (2. * row[0]), bend)?;
        // Lump the loss of the whole round trip between bridge and stop
        // into the part beyond the contact.
        let material = lossy(wire)
            .then(|| {
                let medium = Medium {
                    bend: row[3] * row[2] / (row[1] * row[1]),
                    tension_loss: row[4],
                    bending_loss: row[5],
                };
                Material::new(medium, RATE, [support.shortest() * period, period])
                    .map(Box::new)
                    .map_err(|_| Invalid::Singular)
            })
            .transpose()?;
        let sleeve = (wire.mass > 0.)
            .then(|| Sleeve::new(wire, period, bend))
            .transpose()?;
        Ok(Self {
            spreading: wire.spreading,
            material,
            to_bridge: Bend::new(),
            from_bridge: Bend::new(),
            finger: stop_path(wire, strip, support, bend).ok_or(Invalid::Singular)?,
            leg,
            sleeve,
            lines: std::array::from_fn(|_| Box::new(Line([0.; FLIGHT]))),
            reflected: Box::new(Line([0.; HISTORY])),
            span: Span::new(strip.edge() * period / row[0]).map_err(|_| Invalid::Singular)?,
            moving: 0.,
        })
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
        let line = &self.reflected;
        // The two taps flank the desired arrival to avoid extra delay.
        let read = |d| {
            (1. - 2. * self.spreading) * line.read(head, d)
                + self.spreading * (line.read(head, d - 1.) + line.read(head, d + 1.))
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
    ) -> bool {
        let [left, right] = self.span.scatter(waves, jump);
        self.moving = 0.5 * (waves[0] + left + waves[1] + right);
        let mut tail = bridge - incident.1;
        if let Some(sleeve) = &mut self.sleeve {
            let Some(sent) = sleeve.scatter(head, tail, self.leg.returning(head), z) else {
                return false;
            };
            tail = sent;
        }
        self.leg.outward.write(head, tail);
        self.lines[0].write(head, left);
        self.lines[1].write(head, bridge - incident.0);
        if let Some(material) = &mut self.material {
            self.reflected
                .write(head + HISTORY - PAIRS, material.transmit(right));
        } else {
            self.reflected.write(head, right);
        }
        true
    }
}

// Midpoint contact of the moving hair with the normal string port,
// following tools/bowed_strings.rs::Follower. A lifted bow cannot pull.
#[derive(Clone, Default)]
struct Follower {
    speed: f64,
    gap: f64,
}
impl Follower {
    fn press(&mut self, drive: f64, free: f64, mobility: f64, inertia: f64) -> f64 {
        if drive == 0. {
            *self = Self::default();
            return 0.;
        }
        let y = 1. / (2. * inertia);
        let closing = self.speed + y * drive - free - self.gap * RATE;
        let reaction = closing.max(0.) / (y + mobility);
        self.gap = (-closing / RATE).max(0.);
        self.speed += 2. * y * (drive - reaction);
        reaction
    }
}

// cello_player::string_ends. The portion reaching the next stop crosses
// the partly seated pad twice. Omit later bounces between the two pads.
#[derive(Clone)]
struct Rear {
    time: f64,
    twist: f64,
    weight: f64,
    reflection: f64,
    twist_return: f64,
}

// Velocity reflected by a resistive termination, relative to a fixed end.
// For twist, both impedances are referred to the cable surface.
fn termination(line: f64, load: f64) -> f64 {
    (load - line) / (load + line)
}

#[path = "rolling.rs"]
mod rolling;

#[derive(Clone)]
struct RollingGuide {
    contact: rolling::RollingContact,
    toward_contact: Line,
    toward_anchor: Line,
    after: Tap,
    reflection: f64,
}

impl RollingGuide {
    fn new(z: f64, stiffness: f64, after: f64, reflection: f64) -> Result<Self, Invalid> {
        if !(1. ..510.).contains(&after) {
            return Err(Invalid::Singular);
        }
        Ok(Self {
            contact: rolling::RollingContact::new(z, stiffness, RATE).ok_or(Invalid::Singular)?,
            toward_contact: Line([0.; 512]),
            toward_anchor: Line([0.; 512]),
            after: Tap::new(after),
            reflection,
        })
    }

    fn scatter(&mut self, head: usize, guide: f64, force: f64) -> f64 {
        let (axis, [back, tail]) = self.contact.scatter(guide, force);
        self.toward_contact.write(head, back);
        self.toward_anchor.write(head, tail);
        axis
    }
}

#[derive(Clone)]
pub struct StringState {
    wire: Wire,
    strip: Strip,
    max_load: f64,
    station_scale: f64,
    pub z: f64,
    pub traction: f64,
    pub reactions: [f64; 2],
    /// Force (N) of a body other than the band at the contact, sideways
    /// and normal. Each edge carries half.
    pub outside: [f64; 2],
    /// Clearance in m in the load direction to a unilateral guide.
    /// Supplied by the owner of the moving pad for this substep.
    pub clearance: Option<f64>,
    /// Left to ring by such a body. The band has not touched it since.
    pub plucked: bool,
    length: f64,
    period: f64,
    bend: Flexure,
    planes: [Plane; 2],
    follower: Follower,
    vertical: [f64; 2],
    axial: [AxialNode; 2],
    twist_span: Span,
    offset: f64,
    beta: f64,
    twist_period: f64,
    near_tap: Tap,
    twist_near_tap: Tap,
    torsion: f64,
    twist_loss: f64,
    rosin: [Rosin; 2],
    pub slip: [f64; 2],
    pub loads: [f64; 2],
    pub shear: [f64; 2],
    extended: bool,
    twist: [Line<TWIST>; 2],
    roll: Option<Box<RollingGuide>>,
    pub(super) cycles: Option<ShaftLoss>,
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
    pub fn new(
        wire: Wire,
        strip: Strip,
        support: Supports,
        rolling: Option<f64>,
    ) -> Result<Self, Invalid> {
        let row = &wire.propagation;
        let length = row[0];
        let beta = row[6] / length;
        let period = 2. * length * RATE * (row[2] / row[1]).sqrt();
        let (twist_period, torsion, twist_loss) = if row[7] == 0. {
            (0., 0., 0.)
        } else {
            (RATE / row[7], 0.5 / row[8], std::f64::consts::PI / row[9])
        };
        let bend = Flexure::new(row[3], row[1], row[2], RATE).map_err(|_| Invalid::Singular)?;
        let roll = if let Some(k) = rolling {
            // Two causal one-way trips replace the fixed-end return.
            let near = if support.board > 0. {
                support.near()
            } else {
                row[6]
            };
            let after = wire.after / length * twist_period;
            if (near - strip.edge()) * twist_period < 2. * length {
                return Err(Invalid::Singular);
            }
            Some(Box::new(RollingGuide::new(
                row[8],
                k,
                after,
                -(-twist_loss * wire.after / length).exp(),
            )?))
        } else {
            None
        };
        let mut string = Self {
            wire,
            strip,
            max_load: support.load,
            station_scale: support.station_scale(),
            hair_offset: wire.offset,
            traction: 0.,
            reactions: [0.; 2],
            outside: [0.; 2],
            clearance: None,
            plucked: false,
            z: (row[1] * row[2]).sqrt(),
            length,
            period,
            bend,
            planes: [
                Plane::new(&wire, period, bend, strip, support)?,
                Plane::new(&wire, period, bend, strip, support)?,
            ],
            follower: Follower::default(),
            vertical: [0.; 2],
            axial: [AxialNode::default(), AxialNode::default()],
            twist_span: Span::new(strip.edge() * twist_period / length)
                .map_err(|_| Invalid::Singular)?,
            offset: strip.edge() / length,
            beta,
            twist_period,
            near_tap: Tap::new(beta * period * 0.5),
            twist_near_tap: Tap::new(beta * twist_period),
            torsion,
            twist_loss,
            twist: std::array::from_fn(|_| Line([0.; TWIST])),
            roll,
            cycles: None,
            rosin: [Rosin::new(), Rosin::new()],
            slip: [0.; 2],
            loads: [0.; 2],
            shear: [0.; 2],
            extended: support.travel.is_some(),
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
        Ok(string)
    }

    pub(super) fn cycle_loss(&self, support: Supports) -> Result<Option<ShaftLoss>, Invalid> {
        if self.twist_period == 0. {
            return Ok(None);
        }
        let shortest = if support.board > 0. {
            support
                .travel
                .map_or(0.45 - support.farthest() / self.length, |r| {
                    r.clearance_m / self.length
                })
                - self.offset
        } else {
            1. - self.beta - self.offset
        };
        let mut law = ShaftLoss::new(
            self.twist_period,
            self.wire.propagation[9],
            shortest * self.twist_period,
        )
        .ok_or(Invalid::Singular)?;
        let leg = 1. - self.beta - self.offset;
        law.prepare(leg * self.twist_period, (-self.twist_loss * leg).exp());
        Ok(Some(law))
    }

    /// Prescribed sliding boundary at a fixed cable station. No player,
    /// stop motion, oscillator, note events or output-level control.
    pub fn drive(&mut self, position: f64, speed: f64, normal: f64) -> Option<()> {
        self.position = position;
        self.pressure = normal;
        let acceleration = (speed - self.speed) * RATE;
        self.speed = speed;
        for node in &mut self.axial {
            node.position(self.strip, position + self.hair_offset, acceleration);
        }
        self.pad_open = Some(true);
        self.torsion_loss = (-self.twist_loss * (1. - self.beta - self.offset)).exp();
        self.update_transit()
    }

    fn update_transit(&mut self) -> Option<()> {
        let short = (self.beta - self.offset) * self.period * 0.5;
        for material in self.planes.iter_mut().filter_map(|p| p.material.as_mut()) {
            material.prepare(self.ratio * self.period);
        }
        let [side, normal] = &mut self.planes;
        self.near_tap = Tap::new(side.to_bridge.tune(short, self.bend).ok()?);
        side.finger.tune(
            &mut normal.finger,
            (self.ratio - self.beta - self.offset) * self.period,
            self.bend,
        )?;
        for path in [
            &mut side.from_bridge,
            &mut normal.to_bridge,
            &mut normal.from_bridge,
        ] {
            path.follow(&side.to_bridge);
        }
        let mut leg = self.beta - self.offset;
        if self.roll.is_some() {
            leg *= 0.5;
        }
        self.twist_near_tap = Tap::new(leg * self.twist_period);
        self.twist_return = (-self.twist_loss * leg).exp();
        Some(())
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
    ) -> Option<f64> {
        self.age += dt;
        // The hand eases toward the two ends of the usable hair. A small
        // skew of the stroke also moves the contact point along the string.
        let centre = 0.5 * self.strip.length.min(0.65);
        let stroke = (self.position - centre) / (centre - 0.085);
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
            && ((self.position > 2. * centre - 0.086 && self.direction > 0.)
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
            self.position = (self.position + dt * self.speed).clamp(0.055, 2. * centre - 0.055);
            dv
        };
        let at = self.position
            + if player.is_some() {
                self.hair_offset
            } else {
                0.
            };
        for node in &mut self.axial {
            node.position(self.strip, at, change / dt);
        }
        // Work nearer the bridge on a loaded stroke, retreat to the
        // fingerboard when playing lightly. Keep the E twist return causal.
        let distance = self.station + 0.020 * (1. - pressure) + 0.013 * (self.position - centre)
            - 0.0015 * ease(age / 0.27);
        let minimum = if self.twist_period > 0. {
            self.length * (self.offset + 1. / self.twist_period)
        } else {
            0.
        };
        let scale = self.station_scale;
        let target =
            (distance * self.destination.sqrt()).clamp((0.018 * scale).max(minimum), 0.042 * scale);
        self.contact = player.map_or(self.contact + (target - self.contact) * (dt / 0.062), |g| {
            g.station
        });
        self.beta = self.contact / self.length;
        // Both directions share the bridge delay until the next hand update.
        // The stop still moves every sample, so its taps stay in advance().
        self.update_transit()?;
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
                let depth = if wrist.absolute {
                    wrist.reach
                } else {
                    wrist.reach * self.reach_scale
                } * ease((g.contact_time - 0.024) / 0.144);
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
        // A boundary substitution can cross most of a long span in
        // one control frame. Never read a short return using the phase
        // delay of the old, much longer path.
        if self.extended && self.sweep.abs() > 0.001 {
            self.ratio += 8. * self.sweep;
            self.sweep = 0.;
            self.update_transit()?;
        }
        self.torsion_loss = (-self.twist_loss * (self.ratio - self.beta - self.offset)).exp();
        if let Some(cycles) = &mut self.cycles {
            cycles.prepare(
                (self.ratio - self.beta - self.offset) * self.twist_period,
                self.torsion_loss,
            );
        }
        // Loss when a new stop seats, retained while its position is changing.
        self.shift = (self.shift - dt).max(0.);
        self.damping = (self.shift * 220.).min(0.85);
        self.pad_open = player.map(|g| g.pad_force == 0.);
        self.plucked &= player.is_some_and(|g| g.load == 0.);
        self.bearing = 1.;
        self.rear = None;
        if let Some(g) = player {
            // A soft stop absorbs the incoming wave while the finger
            // is coming down: the pad presents its loaded tangent
            // stiffness times a relaxation time as an impedance. Once the
            // span bears on the board the board ends it, and the pad above
            // takes up nothing.
            let p = g.pad_force;
            if p > 0. {
                let loss = |f, seated| fs_biomech::press::held_return_loss(f, self.z, seated);
                self.damping = self.damping.max(loss(p, g.seating));
                self.bearing = g.seating;
                let twist = |force| {
                    if g.pad_twist && self.torsion > 0. {
                        termination(
                            self.wire.propagation[8],
                            super::player::pad_impedance(force),
                        )
                    } else {
                        1.
                    }
                };
                self.torsion_loss *= twist(p);
                if g.seating < 1. {
                    let (ratio, reflection) = g
                        .behind
                        .map_or((1., self.wire.open_return), |(stop, f, seated)| {
                            (1. - stop, self.wire.pad_return - loss(f, seated))
                        });
                    let segment = ratio - self.beta - self.offset;
                    self.rear = Some(Rear {
                        time: segment * self.period - self.planes[0].finger.delay(),
                        twist: segment * self.twist_period,
                        weight: (1. - g.seating).powi(2),
                        reflection,
                        twist_return: (-self.twist_loss * segment).exp()
                            * g.behind.map_or(1., |(_, f, _)| twist(f)),
                    });
                }
            }
            if !self.active || g.load == 0. {
                return Some(0.);
            }
            let drive = self.z * self.ratio / self.beta;
            // The soloist lightens at each turn and gathers load as the
            // arm accelerates. A full attack pinch can choke short strokes.
            if g.melody {
                let speed = g.recruit;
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
                return Some(pressure * g.load * (grip + (0.42 * drive * speed).min(0.52) * lean));
            }
            // Look ahead on the arm's actual draw, including on chords.
            // The separate bows have a different speed and momentum.
            let grip = 0.17
                + drive * (0.66 * g.ahead + 0.43 * self.speed.abs())
                + 0.46 * ease(1. - age / 0.09);
            return Some(pressure * grip * ease(age / 0.014) * g.load);
        }
        Some(if moving {
            let drive = self.z * self.ratio / self.beta;
            let pinch = 0.66 * ease(1. - age / 0.09);
            let lead = motion(age + 0.032);
            let effort = 0.17 + drive * (0.66 * lead + 0.43 * self.speed.abs()) + pinch;
            effort * ease(age / 0.008) * pressure
        } else {
            0.
        })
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
        0.5 * (1. - GAUSS * (1. - self.pressure / self.max_load).max(0.))
    }

    pub fn rise(&self) -> f64 {
        let near = self.near_weight();
        near * self.rosin[0].rise + (1. - near) * self.rosin[1].rise
    }

    pub fn incident(&mut self, plane: usize, head: usize) -> (f64, f64) {
        self.planes[plane].incident(head, self.near_tap)
    }

    pub fn rolling(&self) -> Option<f64> {
        self.roll.as_ref().map(|r| r.contact.stiffness)
    }

    pub fn lateral_impedance(&self) -> f64 {
        self.roll
            .as_ref()
            .map_or(2. * self.z, |r| r.contact.impedance(self.z))
    }

    pub fn guide_incident(&mut self, head: usize, lateral: f64) -> f64 {
        let Some(r) = &mut self.roll else {
            return lateral;
        };
        let incoming = [
            self.twist_return * self.twist[0].read_tap(head, self.twist_near_tap),
            r.reflection * r.toward_anchor.read_tap(head, r.after),
        ];
        r.contact.incident(lateral, incoming)
    }

    pub fn axis_velocity(&mut self, head: usize, guide: f64, force: f64) -> f64 {
        self.roll
            .as_mut()
            .map_or(guide, |r| r.scatter(head, guide, force))
    }

    fn reflection(&self) -> f64 {
        // In Independent a stop can arrive between two hand steps.
        let reflection = if self.pad_open.unwrap_or(self.destination == 1.) {
            self.wire.open_return
        } else {
            self.wire.pad_return
        };
        self.bearing * (reflection - self.damping)
    }

    pub fn contact_ports(&mut self, head: usize, engaged: f64, free: bool) -> [Contact; 2] {
        self.ratio += self.sweep;
        let segment = self.ratio - self.beta - self.offset;
        let delay = segment * self.period - self.planes[0].finger.delay();
        // A steady load on the real ribbon must come to rest against
        // the nut or fingerboard. As in Concert, only the sliding plane
        // sees pad loss. Independent retains the free follower model.
        // Perfect normal reflection retains the static reaction to a
        // sustained load. Once both contacts have lifted, it also traps
        // an offset and ringing in that plane. Use the same dissipative
        // end for both polarizations of the unloaded cable.
        let unloaded = free && self.pressure == 0. && self.pad_open == Some(true);
        let support = if self.pad_open.is_some() && !unloaded && !self.plucked {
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
            fraction: (self.position + self.hair_offset) / self.strip.length,
            drive: engaged * self.pressure * [near, 1. - near][k],
            mobility: 0.5 / self.z,
            free: self.vertical[k] + arriving[k] + 0.25 * self.outside[1] / self.z,
        })
    }

    /// Speed of the cable at the contact in the last step (m/s),
    /// sideways along the band's travel and in the sense of its load.
    pub fn moving(&self) -> [f64; 2] {
        self.planes.each_ref().map(|p| p.moving)
    }

    pub fn press_independent(&mut self, ports: [Contact; 2]) -> [f64; 2] {
        let a = self.near_weight();
        let b = 1. - a;
        let free = a * ports[0].free + b * ports[1].free;
        let load = self.follower.press(
            self.pressure,
            free,
            ports[0].mobility * (a * a + b * b),
            self.strip.inertia,
        );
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
        let delay = segment * self.period - self.planes[0].finger.delay();
        let side = self.reflection();
        let mobility = 0.5 / self.z;
        let [push, mut lean] = self.outside.map(|f| 0.5 * f * mobility);
        let [lateral, normal] = &mut self.planes;
        if let Some(gap) = self.clearance {
            // Split the reaction equally over both sites, collocated
            // with their mean speed. The transverse interior flight
            // takes at least one step, so the mobility is diagonal.
            let back = normal.span.incoming(self.vertical);
            let free = 0.5
                * (self.vertical[0]
                    + self.vertical[1]
                    + back[0]
                    + back[1]
                    + (loads[0] + loads[1]) * mobility)
                + lean;
            lean -= super::passing::arrest(free, gap, 0.5 * mobility, 1. / RATE) * (0.5 * mobility);
        }
        if !normal.scatter(
            head,
            bridge[1],
            incident[1],
            self.vertical,
            loads.map(|f| f * mobility + lean),
            self.z,
        ) {
            return false;
        }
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
            if let Some(r) = &self.roll {
                self.twist_return * r.toward_contact.read_tap(head, self.twist_near_tap)
            } else {
                -self.twist_return * self.twist[0].read_tap(head, self.twist_near_tap)
            },
            -returned,
        ];
        let back = lateral.span.incoming(waves);
        let twist = self.twist_span.incoming(spin);
        let lag = self
            .axial
            .each_ref()
            .map(|node| node.free(self.strip.inertia));
        let free = std::array::from_fn(|i| {
            self.speed - lag[i] - waves[i] - back[i] - spin[i] - twist[i] - push
        });
        let Some(force) = Rosin::pair(
            &mut self.rosin,
            law,
            loads,
            free,
            mobility + self.torsion + self.axial[0].mobility,
            self.twist_span.direct() * self.torsion,
        ) else {
            return false;
        };
        self.traction = force[0] + force[1];
        self.loads = loads;
        self.shear = force;
        // Observe relative velocity after both reciprocal reactions,
        // including the off-diagonal mobility of the very short span.
        let direct = mobility + self.torsion + self.axial[0].mobility;
        let cross = self.twist_span.direct() * self.torsion;
        self.slip = std::array::from_fn(|i| free[i] - direct * force[i] - cross * force[1 - i]);
        for i in 0..2 {
            self.reactions[i] += loads[i];
            self.axial[i].advance(lag[i], force[i]);
        }
        if !lateral.scatter(
            head,
            bridge[0],
            incident[0],
            waves,
            force.map(|f| f * mobility + push),
            self.z,
        ) {
            return false;
        }
        let spin_out = self
            .twist_span
            .scatter(spin, force.map(|f| f * self.torsion));
        self.twist[0].write(head, spin_out[0]);
        if let Some(cycles) = &mut self.cycles {
            self.twist[1].write(
                head + HISTORY - cycles.radius(),
                cycles.transmit(spin_out[1]),
            );
        } else {
            self.twist[1].write(head, spin_out[1]);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g0_hoist_rope_in_a_moving_guide_accounts_for_all_four_waves() {
        let (z, w) = (8., 21.);
        for k in [0., 1.6e6] {
            let mut r = RollingGuide::new(w, k, 13., -1.).unwrap();
            for j in 0..256 {
                let t = j as f64;
                let [a, b, c, d, v] = [0.1, 0.71, -0.15, -0.27, 0.4].map(|f| (t * f).sin());
                let x = r.contact.displacement;
                let force = (r.contact.incident(a + c, [b, d]) - v) * r.contact.impedance(z);
                let axis = r.scatter(j, v, force);
                let [p, q] = [r.toward_contact.0[j], r.toward_anchor.0[j]];
                assert!((axis - v - b - p).abs() < 1e-14 && (axis - v - d - q).abs() < 1e-14);
                let flux = |z: f64, a: f64, b: f64| z * (a * a - b * b);
                let power =
                    flux(z, a, axis - a) + flux(z, c, axis - c) + flux(w, b, p) + flux(w, d, q);
                let stored = 0.5 * k * (r.contact.displacement.powi(2) - x * x);
                assert!(((power - force * v) / RATE - stored).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn g0_cable_end_dissipates_the_unreturned_power() {
        for z in [0.5, 4., 100.] {
            for r in [0., 2., 25., z] {
                let reflected = -termination(z, r);
                let speed = 1. + reflected;
                assert!((z * (1. - reflected * reflected) - r * speed * speed).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn g1_slow_return_does_not_alias_the_short_lines() {
        let mut line = Line([0.; HISTORY]);
        // Cross a wrap of the global step counter as well as the
        // 512-sample history used by each short leg. The fractional
        // delay of an affine wave has an exact interpolation oracle.
        for step in 0..2 * HISTORY {
            let head = step & (HISTORY - 1);
            if step >= 1450 {
                assert_eq!(line.read(head, 1447.25), step as f64 - 1447.25);
            }
            if step >= 2403 {
                assert_eq!(line.read(head, 2400.75), step as f64 - 2400.75);
            }
            line.write(head, step as f64);
        }
    }

    #[test]
    fn g0_tailpiece_stores_the_net_work_of_all_four_slots() {
        let mut card = [0.; 40];
        for (i, row) in card.as_chunks_mut::<10>().0.iter_mut().enumerate() {
            row[1] = 45. + i as f64;
            row[2] = 0.002 / (i + 1) as f64;
        }
        let z: [f64; 4] = std::array::from_fn(|i| (card[10 * i + 1] * card[10 * i + 2]).sqrt());
        let mut bar = PivotBar::new(
            Supports {
                count: 4,
                pivot: 0.105,
                volume: 13706.5e-9,
                density: 1210.,
                board: 0.33,
                spacing: 0.006,
                slope: 0.01,
                load: 2.,
                far: 0.,
                travel: None,
            },
            &std::array::from_fn::<_, 4, _>(|i| Wire {
                propagation: card[i * 10..][..10].try_into().unwrap(),
                ..Wire::default()
            }),
        )
        .unwrap();
        let mut work = 0.;
        for n in 0..2048 {
            let mut incident = [0.; 4];
            if n < 512 {
                incident[n / 128] = (n as f64 * 0.023).sin();
            }
            let drive = (0..4).map(|i| 2. * z[i] * incident[i]).sum();
            let v = bar.axes[0].advance(drive).unwrap();
            for (a, impedance) in incident.into_iter().zip(z) {
                work += impedance * (a * a - (v - a).powi(2)) / RATE;
            }
            let energy = bar.axes[0].stored_energy_j();
            assert!((energy - work).abs() < 1e-15);
        }
        assert!(work > 0.);
        assert_eq!(bar.axes[1].advance(0.).unwrap(), 0.);
    }

    #[test]
    fn g1_bent_g_matches_the_travelling_root_at_one_khz() {
        // Measure the actual impulse response, including the compensating delay.
        let (time, bend) = (430., 0.5166);
        let mut path = Bend::<24>::new();
        let delay = path
            .tune(time, Flexure::new(bend, 1., 1., 1.).unwrap())
            .unwrap();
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
            path.tune(430. - n as f64, Flexure::new(0.5166, 1., 1., 1.).unwrap())
                .unwrap();
            output += path.pass(if n == 0 { 1. } else { 0. }).powi(2);
            let stored = path.storage();
            assert!((output + stored - 1.).abs() < 1e-12);
        }
    }
}
