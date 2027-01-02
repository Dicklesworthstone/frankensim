//! The player's task coordinates are the stop locations and bow travel.
//! SI throughout. The hand is a reduced flexion synergy, not a tissue mesh.
//! Geometry, player assumptions and sources are in CONTRACT.md.
use super::{
    RATE,
    assembly::{Assembly, Supports},
    passing::Course,
};
use fs_biomech::limb::STUDY_ARM;
pub use fs_biomech::press::{BONES_MM as BONES, pad_impedance};
use fs_biomech::press::{Flexor, PAD};

const DT: f64 = 8. / RATE;
const HOME: [f64; 4] = [0.028, 0.059, 0.084, 0.107];
const SPREAD: [f64; 4] = [0.028, 0.018, 0.018, 0.016];
const ACROSS: [f64; 4] = [0.048, 0.054, 0.051, 0.039];
const UP: usize = 4;
// Time (s) for a new stop to settle before a free finger goes to a span
// that was left bare. A player choice, as the settings in `Player`.
const BARE: f64 = 0.06;
// Pace (m/s) of the drawing hand between its path and the place where it
// plucks. Then how a finger goes past a string there: its reach below
// the string (m) at the ordinary effort, the height gained per metre once
// it is over, and its speed (m/s) with the draw at rest and per m/s of
// draw. Player choices.
const TRAVEL: f64 = 0.9;
const HOOK: f64 = 0.004;
const RISE: f64 = 1.2;
const SWEEP: [f64; 2] = [0.25, 0.75];

#[derive(Clone, Copy)]
struct Digit {
    body: Flexor,
    spread: f64,
    lane: f64,
    wire: f64,
    gap: f64,
    pads: f64,
}

impl Digit {
    fn new(i: usize) -> Self {
        Self {
            body: Flexor::new(i, ACROSS[i]),
            spread: 0.,
            lane: 0.,
            wire: 1.,
            gap: 0.,
            pads: 1.,
        }
    }

    fn step(&mut self, wire: f64, gap: f64, effort: f64, pads: f64) {
        self.wire = wire;
        self.gap = gap;
        self.pads = pads;
        self.body.step(wire, gap, effort, pads, DT);
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Stroke {
    Standard,
    Separate,
    Slur,
}

/// Motor plans for a fresh draw. Slurs and finger slides retain the
/// running plan. Short strokes are measured along the hair, in metres.
#[derive(Clone, Copy, Default, PartialEq)]
pub enum Attack {
    #[default]
    Ordinary,
    Detache,
    Martele,
    Staccato,
    Portato,
    Tremolo,
    Spiccato,
    /// A finger of the drawing hand. The band stays off the string.
    Pizzicato,
}

impl Attack {
    pub fn preparation(self) -> i32 {
        match self {
            Self::Martele => 1152,
            Self::Staccato => 432,
            Self::Portato => 864,
            _ => 0,
        }
    }

    fn length(self) -> f64 {
        match self {
            Self::Martele => 0.155,
            Self::Staccato => 0.052,
            Self::Pizzicato => 0.,
            _ => f64::INFINITY,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct Gesture {
    pub position: f64,
    pub speed: f64,
    pub recruit: f64,
    pub ahead: f64,
    pub station: f64,
    pub load: f64,
    pub seating: f64,
    pub stop: f64,
    /// The lower stop behind a pad that is still landing: its place, the
    /// force on its pad and the share of the span's load it has seated.
    pub behind: Option<(f64, f64, f64)>,
    pub pad_force: f64,
    pub pad_twist: bool,
    pub contact_time: f64,
    pub melody: bool,
    pub slur: bool,
}

#[derive(Clone)]
struct Arm {
    neutral: f64,
    scale: f64,
    centre: f64,
    travel: f64,
    reaction_impulse: f64,
    position: f64,
    speed: f64,
    forecast: Option<f64>,
    forecast_travel: f64,
    toward_handle: f64,
    // Unloaded return to an intended spot on the band and roll plane.
    retake: Option<[f64; 2]>,
    // Travel requested for a separate stroke. None preserves the
    // alternating short-horizon plan of the original continuous player.
    reserve: Option<f64>,
    direction: f64,
    elbow: f64,
    shoulder: f64,
    wrist: f64,
    roll: f64,
    station: f64,
    age: f64,
    reverse: bool,
    attack: Attack,
    // Progress through one commanded stroke. The hand itself can lag
    // this plan, or stall under traction. Rate changes preserve phase.
    phase: f64,
    rate: f64,
    continuing: bool,
    drawn: f64,
    length: f64,
}

fn ease(a: f64) -> f64 {
    let t = a.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

impl Arm {
    const RELEASE_M: f64 = 0.015;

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
            forecast: None,
            forecast_travel: 0.,
            toward_handle: 0.,
            retake: None,
            reserve: None,
            direction: -1.,
            elbow: 0.,
            shoulder: 0.,
            wrist: 0.,
            roll: 0.,
            neutral,
            station: neutral,
            age: 0.,
            reverse: false,
            attack: Attack::Ordinary,
            phase: 0.,
            rate: 9.,
            continuing: false,
            drawn: 0.,
            length: f64::INFINITY,
        };
        arm.advance(0., 1., false, None)
            .expect("the fixed opening posture is within reach");
        arm
    }

    fn start(&mut self, attack: Attack) {
        self.retake = None;
        self.continuing = self.direction * self.speed > 0.01;
        self.attack = attack;
        self.reverse = true;
        self.age = 0.;
        self.phase = 0.;
        self.drawn = 0.;
        self.length = attack.length();
    }

    fn lifted(&self) -> bool {
        self.drawn >= self.length - 0.0002
    }

    // The arm reaches for the handle, whichever end of the band it holds.
    fn from_handle(&self) -> f64 {
        if self.toward_handle > 0. {
            2. * self.centre - self.position
        } else {
            self.position
        }
    }

    // A stopped stroke takes pressure off before lifting. An accented
    // stroke starts with an index squeeze, released as the hand moves.
    fn effort(&self, load: f64, share: f64) -> f64 {
        let remaining = self.length - self.drawn;
        let pinch = match self.attack {
            Attack::Martele => 0.94 * (1. - ease((self.age - 0.024) / 0.029)),
            Attack::Staccato => 0.36 * (1. - ease(self.age / 0.038)),
            // Leave the hair on the string. Relax the index during
            // the check and lean back into the continuing stroke.
            Attack::Portato if self.continuing => {
                return load * (0.55 + 0.45 * ease((self.age - 0.018) / 0.03));
            }
            _ => return load,
        };
        (load + share * pinch) * ease(remaining / Self::RELEASE_M)
    }

    fn advance(
        &mut self,
        draw: f64,
        pressure: f64,
        playing: bool,
        station: Option<f64>,
    ) -> Option<f64> {
        // Planar shoulder to wrist, with the grip 85 mm beyond the wrist.
        let reach = STUDY_ARM.reach(self.from_handle() - 0.195, 0.287, 1.90, 0.42)?;
        [self.shoulder, self.elbow, self.wrist] = reach.angles;
        let max_speed = reach.speed_limit.min(0.8);
        if self.reverse && self.attack != Attack::Ordinary {
            // Alternate full strokes. A sequence of short stops shares
            // one direction until there is too little hair for the next.
            if !matches!(self.attack, Attack::Staccato | Attack::Portato) {
                self.direction = -self.direction;
            } else if self.attack == Attack::Staccato
                && self.toward_handle * (self.position - self.centre) < 0.
            {
                // Play short groups on the lower half, where the fingers
                // can set the next bite without a long moment arm. Turn
                // only between notes, even when the last crosses halfway.
                self.direction = self.toward_handle;
            }
            let room = self.travel - self.direction * (self.position - self.centre);
            // A sustained draw only needs braking room. Asking for
            // another full stroke here would merge fast repeated notes.
            let reserve = match self.attack {
                Attack::Staccato => self.attack.length(),
                Attack::Portato => draw * 0.16,
                Attack::Detache | Attack::Martele => self
                    .reserve
                    .unwrap_or(0.)
                    .min(self.length)
                    .max(0.5 * draw * 0.054),
                _ => 0.5 * draw * 0.054,
            };
            if room < reserve + 0.008 {
                self.direction = if self.position < self.centre { 1. } else { -1. };
                self.continuing = false;
            }
            if self.length.is_finite() {
                // Shorten a bite near the end instead of turning in
                // the middle of it. Leave space for the hand to coast.
                let room = self.travel - self.direction * (self.position - self.centre);
                self.length = self.length.min((room - 0.008).max(0.));
            }
            self.reverse = false;
        } else if self.reverse
            || self.direction * (self.position - self.centre)
                >= self.travel - if self.reserve.is_some() { 0.0005 } else { 0. }
        {
            self.phase = 0.;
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
        // Size the short stroke during the squeeze. At lower achievable
        // speed a full 52 mm would join successive attacks, especially
        // far from the grip. Keep the same amount of cruising time as
        // the nominal 0.40 m/s stroke. The stop is still by distance.
        if self.forecast.is_some()
            && self.attack == Attack::Staccato
            && playing
            && self.age >= DT
            && self.age < f64::from(self.attack.preparation()) / 48000.
            && draw > 0.
        {
            // A controller can start at almost zero expression. Reserve
            // at least the release travel so opening it still plays.
            let travel = self.attack.length() * (draw / 0.40);
            self.length = self.length.min(travel.max(Self::RELEASE_M));
        }
        let remaining = (self.length - self.drawn).max(0.);
        let attack = self.attack;
        // Build the first draw as in the Concert player. Catch the
        // string before asking the arm to reach its cruising speed.
        let motion = |age: f64| {
            if attack != Attack::Ordinary {
                if attack == Attack::Tremolo {
                    // Brake before reversing, then accelerate in the
                    // opposite direction. The forecast can see across
                    // the turn, so it must include the new sign.
                    let phase = self.phase + (age - self.age) * self.rate;
                    let t = phase.fract();
                    let turn = 3. * STUDY_ARM.response * self.rate;
                    let run = ease(t.min(1. - t) / turn);
                    let speed = (draw * run).min(max_speed);
                    return if phase < 1. { speed } else { -speed };
                }
                let age = age - f64::from(attack.preparation()) / 48000.;
                let run = match attack {
                    Attack::Martele => 1.26 * ease(age / 0.032),
                    Attack::Staccato => ease(age / 0.028),
                    // Keep the détaché approach while dropping the bow.
                    // The hand is still accelerating when the hair lands.
                    Attack::Spiccato => ease(age / 0.056),
                    Attack::Portato if self.continuing => {
                        0.16 + (0.64 + 0.18 * span) * ease(age / 0.046)
                    }
                    _ => (0.80 + 0.18 * span) * ease(age / 0.056),
                };
                // Leave room to arrest the grip at the end of the stroke.
                let speed = (draw * run).min(max_speed);
                return if remaining.is_finite() {
                    speed.min((2. * draw * remaining / 0.024).sqrt())
                } else {
                    speed
                };
            }
            let start = ease(age / 0.056) * (0.73 + 0.12 * span + 0.43 * span * ease(age / 0.48));
            let sustain = 0.52 + 0.19 * span;
            (draw * (start + (sustain - start) * ease((age - 0.74) / 0.94))).min(max_speed)
        };
        let target = if playing {
            self.direction * motion(self.age)
        } else if let Some([goal, _]) = self.retake {
            // A position servo through the same effort and joint-rate
            // limits. Four velocity time constants give critical damping
            // at a fixed lever arm without an external impulse.
            ((goal - self.position) / (4. * STUDY_ARM.response)).clamp(-0.8, 0.8)
        } else {
            0.
        };
        self.speed = reach.drive(self.speed, target, self.reaction_impulse, DT);
        if let Some(lead) = &mut self.forecast {
            // Rehearsal leads activation by 13 ms. On a live attack the
            // arm knows its planned motion, but cannot know future keys.
            // Predict just that draw, retaining velocity and muscle limits.
            let dt = 0.013 / 4.;
            let mut speed = self.speed;
            let mut travel = 0.;
            for i in 0..4 {
                let goal = self.direction * motion(self.age + (i as f64 + 0.5) * dt);
                let next = reach.drive(speed, goal, 0., dt);
                travel += dt * 0.5 * (speed + next);
                speed = next;
            }
            *lead = speed.abs();
            self.forecast_travel = travel;
        }
        self.reaction_impulse = 0.;
        self.position += DT * self.speed;
        let target = station.unwrap_or_else(|| {
            (self.neutral + 0.020 * (1. - pressure) + 0.013 * (self.position - self.centre)
                - 0.0015 * ease(self.age / 0.27))
            .clamp(0.020 * self.scale, 0.042 * self.scale)
        });
        self.station += DT * (target - self.station) / 0.062;
        let ahead = motion(self.age + 0.032).abs();
        if playing {
            self.age += DT;
            self.drawn += DT * (self.direction * self.speed).max(0.);
            if self.attack == Attack::Tremolo {
                self.phase += DT * self.rate;
                if self.phase >= 1. {
                    self.phase -= 1.;
                    self.direction = -self.direction;
                }
            }
        }
        Some(ahead)
    }
}

#[derive(Clone)]
pub struct Player {
    pub(super) supports: Supports,
    lengths: [f64; 4],
    tension: [f64; 4],
    bounce_station: [f64; 4],
    stops: [f64; 4],
    target: [f64; 4],
    down: u8,
    focus: u8,
    fingers: [usize; 4],
    touch: [usize; 4],
    digits: [Digit; 4],
    anchor: f64,
    goal: f64,
    // The next stop may belong to a group with one shared hand position.
    // Project the preference onto feasible digit spans, never move a pad
    // or unloaded hand when the preference itself is issued.
    preferred: Option<f64>,
    arm: Arm,
    dwell: f64,
    pub rest: Option<(usize, f64)>,
    pub release: Option<(usize, usize)>,
    last_load: [f64; 4],
    last_plane: [f64; 4],
    pub follow: bool,
    idle_steps: usize,
    // Released open spans, eligible for a light spare-finger touch
    // when the next single voice is established.
    ringing: u8,
    // Of those, spans left by a stop whose finger the next note needed.
    bared: u8,
    /// Share of its last load that a pad keeps on the span it has just
    /// played while the hand goes on, and for how many steps.
    pub trail: Option<(f64, usize)>,
    // Digit, steps it has trailed and load (N) when its span was left.
    trailing: [Option<(usize, usize, f64)>; 4],
    pub firmness: f64,
    pub enabled: bool,
    pub recruited: bool,
    pub pad_twist: bool,
    pub station_m: Option<f64>,
    // While the strip is elsewhere, bring a free cable's contact
    // section to the hand. Zero asks for the common section again.
    auxiliary: [Option<f64>; 4],
    connected: [bool; 4],
    stroke: Stroke,
    pub attack: Attack,
    // The other finger can land before the previous stop releases.
    carry: Option<(usize, usize, f64)>,
    boundary: [usize; 4],
    pub gesture: [Gesture; 4],
    /// Where the hand plucks, from the support (m). Zero if it cannot.
    pub reach: f64,
    // How far the hand is on its way there from the band's path, 0 to 1.
    away: f64,
    // Strings asked for, and those let go by the finger since.
    due: u8,
    pub plucked: u8,
    /// Strings to send the finger past, for the caller to take.
    pub strike: u8,
    /// The finger is still on its way past a string.
    pub passing: bool,
    // The string it went past last, the time since it set out (s) and
    // how long it was under way.
    last: u8,
    since: f64,
    under_way: f64,
}

impl Player {
    pub fn rate(&self) -> f64 {
        self.arm.rate
    }

    pub fn set_rate(&mut self, strokes_per_s: f64) {
        self.arm.rate = strokes_per_s;
    }

    // When the octave already requires a shift beyond the 140 mm
    // home range, allow one more semitone in the extended position.
    // The shortest speaking length is then 0.472 before vibrato.
    pub fn stop_limit(&self) -> f64 {
        if let Some(r) = self.supports.travel {
            return r.limit;
        }
        if self.supports.board * 0.5 > 0.14 + HOME[3] + SPREAD[3] {
            13.
        } else {
            12.
        }
    }

    fn reach(&self) -> f64 {
        self.supports.board * (1. - (-self.stop_limit() / 12.).exp2())
    }

    pub fn can_rest(&self) -> bool {
        self.reach() >= HOME[self.supports.count - 1]
    }

    pub fn aim(&mut self, origin_m: f64) -> bool {
        if !self.enabled {
            return false;
        }
        let limit = (self.reach() - HOME[3] - SPREAD[3]).max(0.14);
        if origin_m == -1. {
            self.preferred = None;
        } else if (0. ..=limit).contains(&origin_m) {
            self.preferred = Some(origin_m);
        } else {
            return false;
        }
        true
    }

    /// Carry a free hand towards the next position during a rest or
    /// while drawing an open span. Neither stop nor anchor is teleported.
    pub fn approach(&mut self, origin_m: f64) -> bool {
        let limit = (self.reach() - HOME[3] - SPREAD[3]).max(0.14);
        if !self.enabled
            || !(0. ..=limit).contains(&origin_m)
            || self
                .target
                .iter()
                .enumerate()
                .any(|(i, &x)| self.down & (1 << i) != 0 && x > 0.)
        {
            return false;
        }
        self.goal = origin_m;
        // Restart the idle clock for the next light touch, never the
        // old pressure envelope. The player asked to move a free hand.
        self.last_load = [0.; 4];
        self.idle_steps = 0;
        self.fingers = [UP; 4];
        true
    }

    pub fn retake(&mut self, distance_m: f64, lane: f64) -> bool {
        let arm = &mut self.arm;
        if !self.enabled
            || self.down != 0
            || arm.toward_handle == 0.
            || !(0. ..=(self.supports.count - 1) as f64).contains(&lane)
            || !((arm.centre - arm.travel)..=(arm.centre + arm.travel)).contains(&distance_m)
        {
            return false;
        }
        let target = arm.centre + arm.toward_handle * (arm.centre - distance_m);
        arm.retake = Some([target, lane]);
        // The next separate draw will turn away from the nearer end.
        arm.direction = if target < arm.centre { -1. } else { 1. };
        arm.reverse = false;
        arm.attack = Attack::Detache;
        true
    }

    pub fn reserve(&mut self, distance_m: f64) -> bool {
        if !self.enabled || self.arm.toward_handle == 0. {
            return false;
        }
        if distance_m == -1. {
            self.arm.reserve = None;
        } else if (0. ..=2. * self.arm.travel).contains(&distance_m) {
            self.arm.reserve = Some(distance_m);
        } else {
            return false;
        }
        true
    }

    pub fn auxiliary(&mut self, lane: usize, at: f64) -> bool {
        let Some(r) = self.supports.travel else {
            return false;
        };
        if lane >= self.supports.count
            || !self.enabled
            || self.down & (1 << lane) != 0
            || (at != 0. && !(r.near_m..=self.lengths[lane] - r.clearance_m - 0.006).contains(&at))
        {
            return false;
        }
        self.auxiliary[lane] = Some(at);
        true
    }

    // Plan around the requested bearing as well as the lever arm.
    // Actual forces, acceleration and turns still come from the hand.
    pub fn planned_bearing(&self, effort: f64) -> f64 {
        if self.arm.reserve.is_some() {
            effort
        } else {
            1.
        }
    }

    // Opposite impulse at the grip, summed over strings and the eight
    // string substeps since the last arm update. The arm's effective mass
    // includes the moving bow. Neglect internal hair momentum here.
    pub fn react(&mut self, traction: f64) {
        self.arm.reaction_impulse -= traction / RATE;
    }

    pub fn contact_weights(&self) -> [f64; 4] {
        if self.follow {
            // Retain a receding seat through the normal load release.
            // Past the adjacent double-contact plane the arm rolls
            // clear of the support over the remaining half spacing.
            std::array::from_fn(|i| {
                let d = (self.arm.roll - i as f64).abs();
                self.gesture[i].load.max(1. - ease((d - 0.5) * 2.))
            })
        } else if self.down == 0 && self.release.is_some() {
            // The last plane remains under the band while its normal
            // force relaxes. No new grip or draw is requested.
            self.last_plane
        } else {
            self.gesture.map(|g| g.load)
        }
    }

    /// The finger's way past a string at this draw and effort.
    pub fn pluck(draw: f64, effort: f64) -> Course {
        Course {
            hook: (HOOK * effort).clamp(0.0015, 0.006),
            speed: SWEEP[0] + SWEEP[1] * draw,
            rise: RISE,
        }
    }

    /// The hand is already at the plucking place. Only from silence.
    pub fn wait_to_pluck(&mut self) {
        self.away = 1.;
    }

    pub(super) fn transfer_fraction(&self) -> f64 {
        self.away
    }

    // From the band's path to the plucking place (m), along the cable and
    // along the band, which leaves the hand beside the cables it plays.
    fn way(&self) -> [f64; 2] {
        [
            (self.reach - self.arm.station).max(0.),
            self.arm.from_handle(),
        ]
    }

    pub fn bouncing(&self) -> bool {
        self.arm.attack == Attack::Spiccato
    }

    // Stop the draw on the upward return of the carrier. The elastic
    // strip and the string determine how long the stroke lasted.
    pub fn catch(&mut self) {
        self.arm.length = self.arm.drawn;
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

    /// Notes under way: a settled stop under the band, or a string that
    /// the finger has let go.
    pub fn speaking(&self) -> u8 {
        self.landed() | (self.plucked & self.down)
    }

    pub fn pickup(&mut self, from_handle: bool) {
        self.arm.forecast = Some(0.);
        self.arm.toward_handle = if from_handle { -1. } else { 1. };
        // Begin the loaded draw a hand's breadth from the grip. Keeping
        // the first bearing close leaves room to sustain a low attack.
        if !from_handle {
            self.arm.position = 2. * self.arm.centre - 0.122;
            self.arm.direction = 1.;
            self.arm
                .advance(0., 1., false, None)
                .expect("the mirrored opening posture is within reach");
        }
    }

    // A short rebound is played near the middle of the strip. Choose
    // this grip at pickup only, never relocate a moving handle.
    pub fn lift_at_middle(&mut self) {
        self.arm.position = self.arm.centre;
    }

    pub fn contact(&self) -> ([f64; 2], f64, f64) {
        let load = self.digits.iter().map(|d| d.body.force * d.pads).sum();
        let now = self.arm.position;
        let future = (now + self.arm.forecast_travel).clamp(
            self.arm.centre - self.arm.travel,
            self.arm.centre + self.arm.travel,
        );
        ([now, future], self.arm.roll, load)
    }

    pub fn recruit(&mut self) {
        for (i, digit) in self.digits.iter_mut().enumerate() {
            digit.body = Flexor::recruited(i, ACROSS[i]);
        }
        self.recruited = true;
    }

    pub fn lanes(&self, out: &mut [f32; 84]) {
        for (i, digit) in self.digits.iter().enumerate() {
            out[i] = digit.lane as f32;
            out[4 + i] = digit.spread as f32;
            out[64 + i] = digit.body.clearance() as f32;
            out[68 + i * 4..72 + i * 4].copy_from_slice(&digit.body.tensions().map(|t| t as f32));
        }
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
            let angles = d.body.angles();
            let [skin, pulp] = PAD.layers(d.body.force);
            let start = 8 + 10 * i;
            out[start..start + 10].copy_from_slice(&[
                mask as f32,
                x as f32,
                angles[0] as f32,
                angles[1] as f32,
                angles[2] as f32,
                d.body.seated as f32,
                d.body.force as f32,
                d.body.tension() as f32,
                skin as f32,
                pulp as f32,
            ]);
        }
    }

    pub fn new(assembly: &Assembly) -> Self {
        let digits = std::array::from_fn(Digit::new);
        // Start at 12% on the span with largest Z (Guettler, sec. 4.4).
        // For the other spans preserve Z / beta, the open-string
        // resistance used by the grip. Keep one lane per wire so
        // each new finger needn't also move the whole drawing arm.
        let z = assembly
            .wires
            .map(|w| (w.propagation[1] * w.propagation[2]).sqrt());
        let peak = z.into_iter().fold(0., f64::max);
        let bounce_station =
            std::array::from_fn(|i| 0.12 * assembly.wires[i].propagation[0] * (z[i] / peak));
        Self {
            supports: assembly.supports,
            lengths: assembly.wires.map(|w| w.propagation[0]),
            tension: assembly.wires.map(|w| w.propagation[1]),
            bounce_station,
            stops: [0.; 4],
            target: [0.; 4],
            down: 0,
            focus: 0,
            fingers: [UP; 4],
            touch: [UP; 4],
            digits,
            anchor: 0.,
            goal: 0.,
            preferred: None,
            arm: Arm::new(assembly),
            dwell: 0.,
            rest: None,
            release: None,
            last_load: [0.; 4],
            last_plane: [0.; 4],
            follow: false,
            idle_steps: 0,
            ringing: 0,
            bared: 0,
            trail: None,
            trailing: [None; 4],
            firmness: 1.,
            enabled: false,
            recruited: false,
            pad_twist: false,
            station_m: None,
            auxiliary: [None; 4],
            connected: [false; 4],
            stroke: Stroke::Standard,
            attack: Attack::Ordinary,
            carry: None,
            boundary: [UP; 4],
            gesture: [Gesture::default(); 4],
            reach: 0.,
            away: 0.,
            due: 0,
            plucked: 0,
            strike: 0,
            passing: false,
            last: 0,
            since: f64::INFINITY,
            under_way: 0.,
        }
    }

    pub fn request(&mut self, i: usize, stop: f64, pressed: bool, slide: bool, stroke: Stroke) {
        if pressed || self.down != 0 {
            self.arm.retake = None;
            self.idle_steps = 0;
        }
        let slur = stroke == Stroke::Slur;
        let carry = self.carry.take();
        let before = self.down;
        if pressed {
            self.auxiliary[i] = None;
            self.ringing &= !(1 << i);
            self.bared &= !(1 << i);
            if let Some((id, ..)) = self.trailing[i].take() {
                self.touch[i] = id;
            }
            self.down |= 1 << i;
            self.target[i] = self.supports.board * (1. - (-stop / 12.).exp2());
            self.connected[i] = slide && before & (1 << i) != 0;
            self.stroke = stroke;
            let fresh = !slur && !self.connected[i];
            if fresh {
                self.due &= !(1 << i);
                self.plucked &= !(1 << i);
            }
            if self.attack == Attack::Pizzicato {
                // The band leaves the other strings too. A slur or a
                // slide is the stopping hand's alone.
                if fresh {
                    self.due |= 1 << i;
                    if self.arm.attack != Attack::Pizzicato {
                        self.arm.start(Attack::Pizzicato);
                    }
                }
            } else if slur && self.attack == Attack::Ordinary {
                // A connected group after explicit articulation(0)
                // can carry the current direction out of tremolo, but
                // must not inherit its next turn or a spent bite.
                if self.arm.attack == Attack::Tremolo {
                    self.arm.attack = Attack::Ordinary;
                } else if self.arm.attack.length().is_finite() || self.bouncing() {
                    self.arm.start(Attack::Ordinary);
                }
            } else if !slur
                && !self.connected[i]
                && (before == 0 || before & (1 << i) != 0 || self.arm.lifted())
            {
                self.arm.start(self.attack);
            }
        } else {
            if before & (1 << i) != 0
                && self.target[i] == 0.
                && self.gesture[i].load > 0.
                && self.stroke != Stroke::Standard
            {
                self.ringing |= 1 << i;
            }
            self.down &= !(1 << i);
            self.due &= !(1 << i);
            self.connected[i] = false;
        }
        if self.down == 0 {
            if before != 0 && self.release.is_some() {
                self.last_load = self.digits.each_ref().map(|d| d.body.force);
                self.last_plane = self.gesture.map(|g| g.load);
            }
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
        self.leave();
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
            if old != UP && old != id && self.digits[old].body.force > 0. {
                self.carry = Some((i, old, self.gesture[i].stop * self.supports.board));
            }
            return;
        }
        if slur
            && before == 1 << i
            && old != UP
            && self.fingers[i] != UP
            && self.digits[old].body.seated > 0.96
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

    // A pad whose span is no longer played stays on it lightly if the next
    // stop does not need that finger. Otherwise its span is left bare.
    fn leave(&mut self) {
        if self.trail.is_none() {
            return;
        }
        for i in 0..4 {
            let wanted = |id: usize| self.fingers.contains(&id);
            if let Some((id, ..)) = self.trailing[i] {
                if wanted(id) {
                    self.trailing[i] = None;
                    self.touch[i] = id;
                    self.ringing |= 1 << i;
                    self.bared |= 1 << i;
                }
                continue;
            }
            let id = self.touch[i];
            if id == UP || self.focus & (1 << i) != 0 || self.digits[id].body.force == 0. {
                continue;
            }
            if wanted(id) {
                self.ringing |= 1 << i;
                self.bared |= 1 << i;
            } else {
                self.trailing[i] = Some((id, 0, self.digits[id].body.force));
                self.touch[i] = UP;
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
                    let pos = if let Some(aim) = self.preferred.filter(|_| j != UP || k != UP) {
                        let feasible = aim.clamp(lo, hi);
                        cost += 4. * (feasible - aim).abs();
                        feasible
                    } else {
                        self.anchor.clamp(lo, hi)
                    };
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

    /// Set the grip torque as the band approaches. The hand knows which
    /// bearings it is aiming for even while a stop is still descending.
    pub fn prepare_grip(&self) -> [f64; 4] {
        let mut preload = [0.; 4];
        if self.arm.attack == Attack::Martele
            && self.arm.age == 0.
            && self.focus != 0
            && self.sounding() == 0
        {
            let share = 1. / self.focus.count_ones() as f64;
            for (i, goal) in preload.iter_mut().enumerate() {
                if self.focus & (1 << i) != 0 {
                    *goal = self.arm.effort(0., share);
                }
            }
        }
        preload
    }

    pub fn grip(&self, i: usize, load: f64) -> f64 {
        if self.gesture[i].load == 0. || self.arm.attack == Attack::Ordinary {
            return load;
        }
        self.arm
            .effort(load, 1. / self.sounding().count_ones() as f64)
    }

    // In a single line, let the old open string ring through the
    // crossing. Once the new stop has settled, a free finger can take
    // some of the old string's reaction without seating it. The same
    // home positions and touch force as at rest. No extra bow contact.
    fn quiet_open(&mut self, reach: f64) -> [Option<f64>; 4] {
        let mut quiet = [None; 4];
        let (Some((_, force)), Some((hold, ramp))) = (self.rest, self.release) else {
            return quiet;
        };
        if self.ringing == 0
            || self.stroke == Stroke::Standard
            || !self.down.is_power_of_two()
            || self.carry.is_some()
        {
            return quiet;
        }
        let lead = self.down.trailing_zeros() as usize;
        let playing = self.fingers[lead];
        for i in 0..HOME.len() {
            // A span left bare rings at a pitch nobody asked for. Go to it
            // as soon as the new stop has settled.
            let bare = self.bared & (1 << i) != 0;
            let wait = if bare { BARE } else { hold as f64 * DT };
            let age = self.dwell - wait;
            if self.ringing & (1 << i) == 0 || age <= 0. {
                continue;
            }
            let phase = age / (ramp as f64 * DT);
            quiet[i] = Some(force * ease(phase.min(2. - phase)));
            let on = self.fingers[i];
            if phase >= 2. && (on == UP || self.digits[on].body.force == 0.) {
                self.fingers[i] = UP;
                self.ringing &= !(1 << i);
                self.bared &= !(1 << i);
                continue;
            }
            // Don't cross the sounding finger or touch its neighbour
            // with the edge of the same pad. The hand stays in position.
            let free = |id: usize| {
                let x = self.goal + HOME[id];
                let dx = (x - self.target[lead]) * (id as f64 - playing as f64).signum();
                let away = self.trailing.iter().flatten().any(|t| t.0 == id)
                    || (0..4).any(|j| j != i && self.fingers[j] == id);
                x <= reach && !away && playing != id && (playing == UP || dx >= 0.011)
            };
            // The finger of the same number comes first. One that is
            // already down stays.
            let next = if on != UP {
                Some(on)
            } else if free(i) {
                Some(i)
            } else {
                (0..4).filter(|_| bare).find(|&id| free(id))
            };
            if let Some(id) = next {
                self.fingers[i] = id;
                self.target[i] = self.goal + HOME[id];
            }
        }
        quiet
    }

    pub fn step(
        &mut self,
        draw: f64,
        pressure: f64,
        crossing: f64,
        descending: bool,
    ) -> Option<()> {
        let reach = self.reach();
        // Let the open spans ring, then lay one finger on each. Leave
        // the arm unloaded. The partial stop still transmits to the nut.
        let mut rest = None;
        let mut release = 0.;
        if self.down == 0
            && let Some((delay, load)) = self.rest
        {
            if let Some((hold, unload)) = self.release {
                release = 1. - ease(self.idle_steps.saturating_sub(hold) as f64 / unload as f64);
            }
            if self.idle_steps >= delay && (self.fingers[0] != UP || self.touch == [UP; 4]) {
                self.ringing = 0;
                self.bared = 0;
                let elapsed = (self.idle_steps - delay) as f64 * DT;
                rest = Some(load * ease(elapsed / 0.12));
                self.goal = self.anchor.min(reach - HOME[self.supports.count - 1]);
                for (i, &home) in HOME[..self.supports.count].iter().enumerate() {
                    self.target[i] = self.goal + home;
                    self.fingers[i] = i;
                }
            }
            self.idle_steps += 1;
        }
        let quiet = self.quiet_open(reach);
        let mut lane = self.arm.retake.map_or(self.arm.roll, |[_, lane]| lane);
        if self.focus != 0 {
            lane = 0.5 * (self.focus.trailing_zeros() + 7 - self.focus.leading_zeros()) as f64;
        }
        // Cross approximately 15 degrees between adjacent string planes.
        let limit = crossing.min(58.) * DT;
        let roll = (lane - self.arm.roll).clamp(-limit, limit);
        self.arm.roll += roll;
        // Unload the old pad before it can travel to another string or
        // a detached stop. Until then the old string still feels it.
        let mut departing = 0u8;
        let mut waiting = false;
        for (i, &id) in self.touch.iter().enumerate() {
            if id != UP
                && (self.fingers[i] != id
                    || (!self.connected[i] && (self.stops[i] - self.target[i]).abs() > 0.0005))
            {
                // A pad already clear must stay released while another
                // finishes lifting. Regripping it here can trap the hand.
                departing |= 1 << id;
                waiting |= self.digits[id].body.force > 0.;
            }
        }
        if !waiting {
            self.anchor += (self.goal - self.anchor).clamp(-DT * 1.45, DT * 1.45);
            self.touch = self.fingers;
        }
        let mut used = 0;
        let mut ready = self.focus != 0 && !waiting;
        for (i, &id) in self.touch.iter().enumerate() {
            if id == UP {
                continue;
            }
            if waiting {
                if used & (1 << id) == 0 {
                    let d = &mut self.digits[id];
                    if release > 0. && d.body.force > 0. {
                        // Follow the departing load with the pad, then
                        // extend. Ask for force, never prescribe seating.
                        let load = self.last_load[id] * release;
                        d.body.touch(d.wire, d.gap, load, d.pads, DT);
                    } else {
                        let effort = if departing & (1 << id) != 0 {
                            0.
                        } else {
                            self.firmness
                        };
                        d.step(d.wire, d.gap, effort, d.pads);
                    }
                    used |= 1 << id;
                }
                continue;
            }
            let x = self.target[i];
            let spare = quiet[i].filter(|_| self.focus & (1 << i) == 0);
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
                    // Project the string spacing into the flexion plane
                    // at this player's 45 degree approach angle.
                    let across = ACROSS[id] + d.lane * std::f64::consts::FRAC_1_SQRT_2;
                    d.body.configure(id, across.hypot(d.spread));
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
                let gap = self.supports.slope * at;
                if let Some(load) = rest.or(spare) {
                    d.wire = wire;
                    d.gap = gap;
                    d.pads = pads;
                    d.body
                        .touch(wire, gap, if grip { load } else { 0. }, pads, DT);
                } else {
                    d.step(wire, gap, if grip { self.firmness } else { 0. }, pads);
                }
                ready &= grip || spare.is_some();
            }
            let pad = self.anchor + HOME[id] + d.spread;
            self.stops[i] = if d.body.force == 0. {
                0.
            } else if self.connected[i] {
                pad.clamp(0., reach)
            } else {
                x
            };
            ready &= d.body.seated > 0.96 || spare.is_some();
        }
        // Pads left behind ride along with the hand. A key that is still
        // held keeps its stop until the hand has to move.
        let mut left = [UP; 4];
        for i in 0..4 {
            let Some((id, age, load)) = self.trailing[i] else {
                continue;
            };
            let (share, steps) = self.trail.unwrap_or_default();
            let d = &mut self.digits[id];
            let over = age >= steps;
            let carried = self.carry.is_some_and(|c| c.1 == id);
            if carried || used & (1 << id) != 0 || (over && d.body.force == 0.) {
                self.trailing[i] = None;
                self.stops[i] = 0.;
                continue;
            }
            used |= 1 << id;
            let held = age == 0 && self.down & (1 << i) != 0 && self.anchor == self.goal;
            let x = (self.anchor + HOME[id] + d.spread).clamp(1e-8, reach);
            let fraction = x / self.supports.board;
            d.wire = self.tension[i] / (self.lengths[i] * fraction * (1. - fraction));
            d.gap = self.supports.slope * x;
            d.pads = 1.;
            let goal = if held {
                load
            } else if over {
                0.
            } else {
                share * load
            };
            d.body.touch(d.wire, d.gap, goal, 1., DT);
            self.trailing[i] = Some((id, age + usize::from(!held), load));
            self.stops[i] = if d.body.force == 0. { 0. } else { x };
            left[i] = id;
        }
        // Keep the existing stop under load until the new finger seats.
        // Sound can travel past a partly seated pad to the lower stop.
        let mut behind = [None; 4];
        let mut boundary = std::array::from_fn(|i| self.touch[i].min(left[i]));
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
            if d.body.force == 0. {
                self.carry = None;
            } else {
                let (old_force, old_seated) = (d.body.force, d.body.seated);
                let next = self.touch[i];
                if next == UP || self.digits[next].body.force == 0. || self.stops[i] < stop {
                    if next != UP && self.digits[next].body.force > 0. {
                        behind[i] = Some((
                            self.stops[i] / self.supports.board,
                            self.digits[next].body.force,
                            self.digits[next].body.seated,
                        ));
                    }
                    boundary[i] = id;
                    sounding[i] = stop;
                } else {
                    behind[i] = Some((stop / self.supports.board, old_force, old_seated));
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
        // From the band's path to the plucking place and back.
        let plucking = self.arm.attack == Attack::Pizzicato;
        let place = if plucking { 1. } else { 0. };
        let [out, along] = self.way();
        let pace = DT * TRAVEL / out.hypot(along);
        self.away += (place - self.away).clamp(-pace, pace);
        ready &= self.away == place;
        self.since += DT;
        if self.passing {
            self.under_way = self.since;
        }
        let asked = self.due & self.focus;
        if plucking && ready && asked != 0 {
            // One finger sweeps a pair in the direction of its pull. A
            // wider chord is taken from the bass. To pull again on the
            // same string or a higher one the finger first goes back, at
            // the speed at which it came.
            let next = if self.down & !self.focus == 0 {
                7 - asked.leading_zeros()
            } else {
                asked.trailing_zeros()
            } as u8;
            let across = f64::from(next.abs_diff(self.last)) * self.supports.spacing
                / Self::pluck(draw, 1.).speed;
            let there = if next < self.last {
                self.since >= across
            } else {
                !self.passing && self.since >= 2. * self.under_way + across
            };
            if there {
                self.strike = 1 << next;
                self.due &= !self.strike;
                self.last = next;
                self.since = 0.;
            }
        }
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
                    && (id == UP || self.digits[id].body.seated > 0.96)
                    && (sounding[i] - self.target[i]).abs() < 0.0005
                {
                    engaged = common;
                }
            }
        }
        // Only count dwell on the arriving pair once both wires load.
        if self.arm.lifted() || self.away > 0. {
            engaged = 0;
        }
        // During a shift the bow can travel unloaded. Pulse a continuing
        // stroke while the pad changes, and keep the alternating arm in
        // time. Only a seated arrival can actually load the hair.
        let moving = self.focus != 0
            && (self.follow && slur && self.arm.age > 0.
                || match self.arm.attack {
                    Attack::Portato => self.arm.continuing,
                    Attack::Tremolo => self.arm.age > 0.,
                    _ => false,
                });
        // Sweep while dropping the hand. Wait for the stop and the
        // crossing, then accelerate along the hair during the fall.
        // The carrier still needs contact to transmit any traction.
        let station = self.station_m.or_else(|| {
            if !self.bouncing() {
                return None;
            }
            if self.focus == 0 {
                return Some(self.arm.station);
            }
            let x = self.bounce_station[self.focus.trailing_zeros() as usize];
            Some(
                (x + 0.020 * (1. - pressure)).clamp(0.020 * self.arm.scale, 0.042 * self.arm.scale),
            )
        });
        // In extended positions the band follows the shortening span.
        // Reserve the largest wrist excursion and respect both pads
        // during a substitution, including a pad still being lifted.
        let mut room = f64::INFINITY;
        let station = if let Some(r) = self.supports.travel {
            let mut target = station.unwrap_or(self.arm.neutral);
            for (i, &length) in self.lengths[..self.supports.count].iter().enumerate() {
                let old = self.gesture[i].stop * self.supports.board;
                let x = old.max(sounding[i]).max(self.stops[i]);
                room = room.min(length * (1. - (x + 0.006) / self.supports.board) - r.clearance_m);
                if self.focus & (1 << i) != 0 {
                    target = target
                        .min(self.arm.neutral * (1. - self.target[i] / self.supports.board).sqrt());
                }
            }
            Some(target.clamp(r.near_m, room.max(r.near_m)))
        } else {
            station
        };
        let ahead = self
            .arm
            .advance(draw, pressure, engaged != 0 || moving, station)?;
        if let Some(r) = self.supports.travel {
            self.arm.station = self.arm.station.clamp(r.near_m, room.max(r.near_m));
        }
        for (i, g) in self.gesture.iter_mut().enumerate() {
            let id = boundary[i];
            if id == UP {
                self.stops[i] = 0.;
                sounding[i] = 0.;
            }
            let common = (self.arm.station + self.away * out).min(room.max(self.supports.near()));
            let mut at = common;
            if let (Some(goal), Some(r)) = (self.auxiliary[i], self.supports.travel) {
                // Check this lane against its own pad, including a
                // departing stop. A high stop on another lane does not
                // hold the spare digit back. The longitudinal slew limit
                // is the one used by the stopping hand.
                let pad = (g.stop * self.supports.board)
                    .max(sounding[i])
                    .max(self.stops[i]);
                let far =
                    self.lengths[i] * (1. - (pad + 0.006) / self.supports.board) - r.clearance_m;
                let target = if goal == 0. { common } else { goal };
                let previous = if g.station == 0. { common } else { g.station };
                at = previous + (target - previous).clamp(-1.45 * DT, 1.45 * DT);
                at = at.clamp(r.near_m, far.max(r.near_m));
                if goal == 0. && (at - common).abs() < 1e-10 {
                    self.auxiliary[i] = None;
                }
            }
            *g = Gesture {
                melody: self.stroke != Stroke::Standard,
                slur,
                position: self.arm.position,
                speed: self.arm.speed,
                recruit: if descending {
                    draw
                } else {
                    self.arm.forecast.unwrap_or(self.arm.speed.abs())
                },
                ahead,
                station: at,
                load: if engaged & (1 << i) != 0 { 1. } else { 0. },
                stop: sounding[i] / self.supports.board,
                behind: behind[i],
                seating: if id == UP {
                    1.
                } else {
                    self.digits[id].body.seated
                },
                pad_force: if id == UP {
                    0.
                } else {
                    self.digits[id].body.force
                },
                pad_twist: self.pad_twist,
                contact_time: if id == UP {
                    0.
                } else if self.arm.attack == Attack::Spiccato {
                    // Plant the finger through the drop. Let vibrato
                    // grow from the start of the loaded draw, even if
                    // the finger has stayed down over several strokes.
                    self.digits[id].body.contact_time.min(self.arm.age)
                } else {
                    self.digits[id].body.contact_time
                },
            };
        }
        if ready {
            self.dwell += DT;
            let high = 7 - self.focus.leading_zeros();
            if self.dwell >= 0.082 && self.due & self.focus == 0 && (self.down >> (high + 1)) != 0 {
                let next = (self.down >> (high + 1)).trailing_zeros() + high + 1;
                if self.arm.attack.length().is_finite() {
                    self.arm.start(self.attack);
                }
                self.plan(if next == high + 1 && self.focus.count_ones() == 2 {
                    high as usize
                } else {
                    next as usize
                });
                self.leave();
            }
        }
        Some(())
    }
}

#[test]
fn g3_all_four_dampers_clear_for_the_next_reach() {
    // Lightly hold four tensioned lines against a guide, then shift
    // the palm by 150 mm and press the outermost line.
    let mut card = vec![
        4., 1.06, 0.0123, 0.0075, 0.31, 1.85e-4, 1210., 12., 0.53, 0.016, 0.00375, 1100., 47.5,
        200., 9e9, 1.146e6, 20., 96.,
    ];
    for t in [275., 338., 329., 315.] {
        card.extend([
            1.06, t, 0.016, 0.0006, 0., 0., 0.102, 0., 0., 0., 0., 0.177, 0., 0., 0.999, 0.999,
            0.995, 0.13,
        ]);
    }
    card.extend([800., 4., 0.4, 0., 0., 0., 0.5, 0., 0., 0.]);
    let (mut frame, _) = Assembly::read(&card, true).unwrap();
    frame.supports.travel = Some(super::assembly::Travel {
        limit: 38.,
        near_m: 0.021,
        clearance_m: 0.085,
    });
    let mut p = Player::new(&frame);
    p.enabled = true;
    p.recruit();
    p.rest = Some((7200, 0.22));
    p.release = Some((2400, 700));
    p.trail = Some((0.74, 4560));
    let advance = |p: &mut Player, steps| {
        for _ in 0..steps {
            p.step(0.2, 1., 40., false).unwrap();
        }
    };
    assert!(p.approach(0.495) && p.aim(0.495));
    p.request(2, 12., true, false, Stroke::Separate);
    advance(&mut p, 6000);
    assert_eq!(p.sounding(), 4);
    p.request(2, 0., false, false, Stroke::Standard);
    advance(&mut p, 12000);
    assert!(p.gesture.iter().all(|g| (g.pad_force - 0.22).abs() < 0.001));
    assert!(p.approach(0.645));
    advance(&mut p, 2200);
    assert_eq!(p.anchor, 0.645);
    assert!(p.gesture.iter().all(|g| g.pad_force == 0.));
    assert!(p.aim(0.645));
    p.request(3, 22., true, false, Stroke::Separate);
    advance(&mut p, 1200);
    assert_eq!(p.sounding(), 8);
    // Approach a second, unloaded cable beyond midspan without
    // disturbing the stop on the first, then return to the band.
    assert!(!p.auxiliary(3, 0.6) && !p.auxiliary(0, 1.02));
    assert!(p.auxiliary(0, 0.706));
    let mut previous = p.gesture[0].station;
    for _ in 0..5800 {
        advance(&mut p, 1);
        let g = p.gesture[0];
        assert!((g.station - previous).abs() <= 1.45 * DT + 1e-12);
        assert_eq!(g.load, 0.);
        assert!(p.gesture[3].station <= 0.102);
        previous = g.station;
    }
    assert_eq!(previous, 0.706);
    assert!(p.auxiliary(0, 0.));
    advance(&mut p, 5800);
    assert_eq!(p.gesture[0].station, p.gesture[3].station);
    assert!(p.auxiliary[0].is_none());
    for from_handle in [false, true] {
        let mut h = Player::new(&frame);
        h.enabled = true;
        assert!(!h.retake(0.33, 1.5));
        h.pickup(from_handle);
        assert!(!h.retake(0.07, 0.) && !h.retake(0.30, 3.1));
        assert!(h.retake(0.33, 1.5));
        let a = h.arm.from_handle();
        advance(&mut h, 600);
        assert!(h.arm.from_handle() > a && h.arm.from_handle() <= a + 0.041);
        assert_eq!(h.sounding(), 0);
        advance(&mut h, 6000);
        assert!((h.arm.from_handle() - 0.33).abs() < 0.00001);
        assert_eq!(h.arm.roll, 1.5);
        h.attack = Attack::Detache;
        h.request(1, 0., true, false, Stroke::Separate);
        assert!(!h.retake(0.10, 0.));
        advance(&mut h, 1800);
        assert_eq!(h.sounding(), 2);
        assert!(h.arm.from_handle() < 0.32);
        // Roll across two taut lines. The old grip command falls
        // immediately, but the receding contact can still transfer its
        // remaining pressure until the arm passes the second plane.
        h.request(1, 0., false, false, Stroke::Standard);
        h.request(2, 0., true, false, Stroke::Slur);
        advance(&mut h, 225);
        assert_eq!(h.contact_weights()[1], 0.);
        h.follow = true;
        assert!((h.contact_weights()[1] - 0.5).abs() < 0.001);
        assert_eq!(h.gesture[1].load, 0.);
        advance(&mut h, 100);
        assert_eq!(h.contact_weights(), [0., 0., 1., 0.]);
        assert_eq!(h.sounding(), 4);

        // Wipe towards the longer end on a short band. The natural
        // alternating direction has only 39 mm left at the free end.
        let mut s = Player::new(&frame);
        s.enabled = true;
        assert!(!s.reserve(0.19));
        s.pickup(from_handle);
        assert!(!s.reserve(f64::NAN) && !s.reserve(0.37));
        assert!(s.reserve(0.19));
        assert_eq!(s.planned_bearing(0.6), 0.6);
        s.arm.position = if from_handle { 0.406 } else { 0.124 };
        s.arm.direction = s.arm.toward_handle;
        s.attack = Attack::Detache;
        s.request(0, 0., true, false, Stroke::Separate);
        advance(&mut s, 9600);
        assert!((0.24..0.30).contains(&s.arm.from_handle()));
        // A load can halt the hand just inside its travel limit.
        s.arm.position = if from_handle { 0.0851 } else { 0.4449 };
        s.arm.speed = 0.;
        advance(&mut s, 1000);
        assert!(s.arm.from_handle() > 0.095);
        assert!(s.reserve(-1.));
        assert_eq!(s.planned_bearing(0.6), 1.);
    }
}
