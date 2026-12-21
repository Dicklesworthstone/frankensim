//! Compliant hand, bite and airflow at a vented tube. SI units.
//! See data/instruments/descriptions/clarinet/performer.md for assumptions.
use super::{
    Drive, HOLES, Refusal, SAMPLE_RATE, STEPS, Sample, Voice,
    pad::{self, Contact, Mesh, Pad},
    respiration::{Articulator, Pump},
};
use fs_biomech::airway::AdultAirway;
use fs_biomech::flexion::{Axis, FreeTip};

const DIV: usize = 8;
pub(super) const DT: f64 = DIV as f64 / SAMPLE_RATE as f64;
const STROKE: f64 = 0.0022; // touch-piece travel, before the lever ratio
// Thumb / index / middle / ring, then two little fingers and three rolls.
// One-based port numbers throughout. The right thumb bears on a fixed rest.
const HOME: [usize; 12] = [18, 16, 14, 11, 8, 6, 5, 2, 1, 24, 20, 12];
const LEVERS: [usize; 11] = [1, 2, 3, 4, 7, 10, 12, 17, 20, 21, 24];
const AXES: [Axis; 12] = [
    Axis::THUMB,
    Axis::INDEX,
    Axis::MIDDLE,
    Axis::RING,
    Axis::INDEX,
    Axis::MIDDLE,
    Axis::RING,
    Axis::LITTLE,
    Axis::LITTLE,
    Axis::THUMB_ROLL,
    Axis::INDEX_ROLL,
    Axis::INDEX_ROLL,
];

#[derive(Clone, Copy, Default)]
struct Motion {
    x: f64,
    v: f64,
}

impl Motion {
    // Semi-implicit Euler, inelastic joint/key stops.
    fn advance(&mut self, force: f64, mass: f64, lo: f64, hi: f64) {
        self.free(force, mass);
        self.stop(lo, hi);
    }

    fn free(&mut self, force: f64, mass: f64) {
        self.v += DT * force / mass;
        self.x += DT * self.v;
    }

    fn stop(&mut self, lo: f64, hi: f64) {
        if self.x < lo || self.x > hi {
            self.x = self.x.clamp(lo, hi);
            self.v = 0.;
        }
    }
}

// A one-way yoke, as on paired valve handles, dual door latches or
// interlocked push buttons. A driver can advance the follower but
// cannot pull it back. Project the free step at inelastic contact.
// All three sliders have the same reflected mass and travel.
fn interlock(a: &mut Motion, b: &mut Motion, follower: &mut Motion) {
    let (first, other) = if a.x >= b.x { (a, b) } else { (b, a) };
    if first.x <= follower.x {
        return;
    }
    let pair = 0.5 * (first.x + follower.x);
    if other.x > pair {
        follower.x = (2. * pair + other.x) / 3.;
        follower.v = (first.v + other.v + follower.v) / 3.;
        *other = *follower;
    } else {
        follower.x = pair;
        follower.v = 0.5 * (first.v + follower.v);
    }
    *first = *follower;
}

struct Digit {
    pad: Pad,
    tip: FreeTip,
    key: usize,
    old: usize,
    slide: f64,
}

impl Digit {
    fn step(
        &mut self,
        i: usize,
        request: usize,
        prepare: usize,
        seat: Motion,
        web: f64,
        effort: f64,
        extension: f64,
        mesh: &Mesh,
        out: &mut [f32],
    ) -> Result<Contact, Refusal> {
        // A digit must lift clear before traversing the adjacent spatulas.
        // Don't retarget in mid-flight, even on an interrupted trill.
        let aim = if request != 0 { request } else { prepare };
        if aim != 0 && self.key != aim && self.tip.x < -0.00035 && self.slide == 1. {
            self.old = self.key;
            self.key = aim;
            self.slide = 0.;
        }
        // Short reach between neighbouring paddles. Begin recruiting
        // the flexor in the decelerating half of the reach, while still
        // in the air. The pad has to close the remaining clearance
        // under its own inertia before it can transmit force.
        self.slide = (self.slide + DT / 0.024).min(1.);
        let down = request == self.key && self.slide >= 0.5;
        // A phasic flexor burst lands a free finger, then gives way to
        // tonic support. A held note does not trigger a second landing.
        let effort = if i > 0 && i < 7 {
            let u = ((self.tip.elapsed(DT) - 0.011) / 0.049).clamp(0., 1.);
            effort * (1.22 - 0.37 * u * u * (3. - 2. * u))
        } else {
            effort
        };
        let hover = match i {
            0 => -0.0058,
            1..=6 => -0.0058 - extension,
            _ => -0.0014,
        };
        let stop = if i < 7 { 0. } else { STROKE };
        let target = stop * (effort / 0.4).min(1.) - 0.0005 + effort * 0.0046;
        let x = self.tip.x;
        let pad = self
            .pad
            .press(mesh, x - seat.x, i < 7)
            .ok_or(Refusal::NonConvergent)?;
        let limit = if (1..=6).contains(&i) {
            -0.012
        } else {
            -0.0075
        };
        let pull = self.tip.step(
            AXES[i],
            DT,
            down,
            [hover, target],
            [web, pad.force],
            [limit, stop + 0.0036],
        );
        out.copy_from_slice(&[
            x as f32,
            pad.force as f32,
            pull.flexor_n as f32,
            pull.radians[0] as f32,
            pull.radians[1] as f32,
            pull.radians[2] as f32,
            pad.skin as f32,
            pad.fat as f32,
            self.key as f32,
            self.old as f32,
            minimum_jerk(self.slide) as f32,
            pull.extensor_n as f32,
        ]);
        Ok(pad)
    }
}

fn minimum_jerk(t: f64) -> f64 {
    t * t * t * (10. + t * (-15. + 6. * t))
}

pub(super) struct Player {
    mesh: Mesh,
    fingers: [Digit; 12],
    keys: [Motion; HOLES],
    delta: [f64; HOLES],
    phase: usize,
    command_mask: u32,
    little: [usize; 2],
    reach: [usize; 2],
    elapsed: f64,
    interval: f64,
    support: Motion,
    lip: Pad,
    mean_load: f64,
    load: f64,
    pub(super) effort: f64,
    pub(super) pump: Pump,
    bite: Articulator,
    report: [f32; pad::REPORT],
}

impl Player {
    pub(super) fn new(voice: &Voice) -> Option<Self> {
        let anatomy = AdultAirway::load()?;
        let mesh = pad::seat();
        let mut report = [0.; pad::REPORT];
        let pump = Pump::full(&anatomy)?;
        report[267] = anatomy.chest.capacity as f32;
        report[271] = (anatomy.chest.capacity * anatomy.chest.diaphragm_fraction
            / anatomy.chest.diaphragm_area) as f32;
        Some(Self {
            fingers: std::array::from_fn(|i| {
                let x = if i < 7 { -0.0058 } else { -0.0014 };
                // A host can read the hand before the first audio block.
                report[i * 12] = x as f32;
                report[i * 12 + 8..i * 12 + 10].fill(HOME[i] as f32);
                report[i * 12 + 10] = 1.;
                report[145 + i * 10] = -x as f32;
                Digit {
                    pad: Pad::unloaded(&mesh, -x),
                    tip: FreeTip::at(x),
                    key: HOME[i],
                    old: HOME[i],
                    slide: 1.,
                }
            }),
            lip: Pad::new(&mesh),
            mesh,
            keys: [Motion::default(); HOLES],
            delta: [0.; HOLES],
            phase: 0,
            command_mask: voice.pads,
            little: [0; 2],
            reach: [0; 2],
            elapsed: 1.,
            interval: 1.,
            support: Motion {
                x: voice.opening,
                v: 0.,
            },
            mean_load: 0.,
            load: 0.,
            effort: 0.75,
            pump,
            bite: Articulator::seated(&anatomy, voice.opening)?,
            report,
        })
    }

    // Sample the sector geometry only when the host reads a pose.
    pub(super) fn observations(&mut self) -> &[f32; pad::REPORT] {
        for (digit, out) in self
            .fingers
            .iter()
            .zip(self.report[pad::BODY..].chunks_exact_mut(pad::COLUMNS))
        {
            let columns = digit.pad.perimeter(&self.mesh);
            for (x, value) in out.iter_mut().zip(columns.into_iter().flatten()) {
                *x = value as f32;
            }
        }
        let m = &self.bite.mouth;
        let l = &self.pump.thorax;
        self.report[272..pad::BODY].copy_from_slice(&[
            m.tongue.x as f32,
            m.tongue.v as f32,
            m.load as f32,
        ]);
        self.report[pad::ORAL..pad::PEAK].copy_from_slice(
            &[
                m.clearance,
                m.jaw.x,
                m.upper.force,
                m.lower.force,
                m.upper.compression,
                m.lower.compression,
                m.teeth[0],
                m.teeth[1],
                l.left,
                l.right,
                l.limit(),
            ]
            .map(|v| v as f32),
        );
        &self.report
    }

    pub(super) fn begin_block(&mut self) {
        self.report[pad::PEAK..].fill(0.);
    }

    pub(super) fn breathe(&mut self, flow: f64, intake: f64, pressure: f64, rest: bool) {
        self.pump
            .advance(flow, intake, pressure, rest, &mut self.report[267..272]);
    }

    pub(super) fn prepare(&mut self, left: usize, right: usize) -> bool {
        if [left, right] != [0, 0]
            && (left == right || !matches!(left, 1..=4 | 10) || !matches!(right, 1..=4 | 7))
        {
            return false;
        }
        self.reach = [left, right];
        true
    }

    fn hand(&mut self, voice: &Voice) -> Result<(), Refusal> {
        // Rapid alternation recruits more extension in the free fingers.
        // Use only prior changes of fingering. Relax back to the low hover
        // when a note is sustained. The thumb stays by the register key.
        self.elapsed = (self.elapsed + DT).min(1.);
        if self.command_mask != voice.pads {
            self.interval = self.elapsed;
            self.elapsed = 0.;
            self.command_mask = voice.pads;
        }
        let extension = 0.0058 * (1. - self.interval.max(self.elapsed) / 0.4).max(0.);
        let open = |n: usize| voice.pads & (1u32 << (n - 1)) != 0;
        let mut wanted = HOME;
        for key in &mut wanted[..7] {
            if open(*key) {
                *key = 0;
            }
        }
        // Use opposite hands on adjacent spatulas. The three Boehm
        // duplicates and the auxiliary left Eb lever operate the same
        // shafts as their right-hand partners. The crow's foot carries
        // F/C down under either driver. Never reassign a held key.
        let low = if !open(1) {
            1
        } else if open(2) {
            2
        } else if !open(3) {
            3
        } else if open(4) {
            4
        } else {
            0
        };
        if low == 0 {
            self.little = [if open(10) { 10 } else { 0 }, if open(7) { 7 } else { 0 }];
        } else {
            // An open side vent can sound above a covered outlet. Keep
            // the vent down with the other hand, including when either
            // finger was there first. Release only the unneeded load.
            let other = if low != 4 && open(4) { 4 } else { 0 };
            let left = if self.little.contains(&low) {
                self.little[0] == low
            } else if other != 0 && self.little.contains(&other) {
                self.little[1] == other
            } else if self.reach.contains(&low) {
                self.reach[0] == low
            } else {
                match self.little {
                    [0, 0] => matches!(low, 2 | 3),
                    [0, _] => true,
                    _ => false,
                }
            };
            self.little = if left { [low, other] } else { [other, low] };
        }
        [wanted[7], wanted[8]] = self.little;
        // With no score to read ahead, recover the resting grip after
        // a release. Otherwise either little finger can be stranded
        // over the farthest spatula for the whole next phrase.
        let reach = if self.reach == [0, 0] && self.little == [0, 0] && self.elapsed >= 0.05 {
            [HOME[7], HOME[8]]
        } else {
            self.reach
        };
        wanted[9] = if open(24) { 24 } else { 0 };
        wanted[10] = if open(21) {
            21
        } else if open(20) {
            20
        } else {
            0
        };
        wanted[11] = if open(17) {
            17
        } else if open(12) {
            12
        } else {
            0
        };
        let mut web = [0.; 12];
        for j in [1, 2, 4, 5] {
            let f = 16. * (self.fingers[j + 1].tip.x - self.fingers[j].tip.x);
            web[j] += f;
            web[j + 1] -= f;
        }
        let mut load = [0.; HOLES];
        let mut lift = [0.; HOLES];
        for (i, digit) in self.fingers.iter_mut().enumerate() {
            let seat = if i < 7 {
                Motion::default()
            } else {
                self.keys[digit.key - 1]
            };
            let pad = digit.step(
                i,
                wanted[i],
                match i {
                    7 => reach[0],
                    8 => reach[1],
                    _ => 0,
                },
                seat,
                web[i],
                self.effort,
                extension,
                &self.mesh,
                &mut self.report[i * 12..i * 12 + 12],
            )?;
            let base = 144 + i * 10;
            self.report[base] = pad.spread as f32;
            self.report[base + 1] = pad.gap as f32;
            self.report[base + 2..base + 10].copy_from_slice(&pad.sectors.map(|x| x as f32));
            let j = digit.key - 1;
            if i < 7 {
                lift[j] = (pad.gap / voice.geometry.holes[j].rise).clamp(0., 1.);
            } else {
                load[j] += pad.force;
            }
        }
        for id in LEVERS {
            let j = id - 1;
            let k = &mut self.keys[j];
            let force = load[j] - 0.085 - 82. * k.x - 0.54 * k.v;
            k.free(force, 0.0013);
        }
        // Resolve the yoke before the end stops. Clipping the driver
        // first would leave the follower spring holding both cups ajar.
        let [a, b, c, ..] = &mut self.keys;
        interlock(a, b, c);
        for id in LEVERS {
            let j = id - 1;
            self.keys[j].stop(0., STROKE);
            let u = self.keys[j].x / STROKE;
            lift[j] = if id == 1 || id == 3 { 1. - u } else { u };
        }
        // Three lower rings share one bridge. Either upper ring/plate
        // can hold the upper vent closed. The A spatula also opens G#.
        lift[8] = lift[4].min(lift[5]).min(lift[7]);
        lift[14] = lift[13];
        lift[18] = lift[15].min(lift[17]);
        lift[19] = lift[19].max(lift[20]);
        for j in 0..HOLES {
            self.delta[j] = (lift[j] - voice.lifts[j]) / DIV as f64;
        }
        Ok(())
    }

    pub(super) fn step(
        &mut self,
        voice: &mut Voice,
        mut line: Option<(Drive, u32)>,
        rest: f64,
    ) -> Result<(Sample, f64), Refusal> {
        let goal = line.map_or(rest, |(d, t)| d.at(t, 1).1);
        if self.phase == 0 {
            if let Err(e) = self.hand(voice) {
                voice.failed = true;
                return Err(e);
            }
            // Backing compliance in equivalent tip-gap coordinates. Tonic
            // support carries the mean reed preload. Only the fluctuation
            // pushes the lower lip back, avoiding a second static spring.
            let load = self.load / DIV as f64;
            // The first solved preload is already supported at rest.
            if self.mean_load == 0. {
                self.mean_load = load;
            }
            self.mean_load += (load - self.mean_load) * DT / 0.012;
            self.load = 0.;
            let lip = self
                .lip
                .support(&self.mesh, 0.035 * (load - self.mean_load))
                .ok_or(Refusal::NonConvergent)
                .inspect_err(|_| voice.failed = true)?;
            self.report[264] = lip.force as f32;
            self.report[265] = (lip.skin + lip.fat) as f32;
            self.report[266] = lip.spread as f32;
            let force = self.bite.support(self.support.x) - 3.6 * self.support.v + lip.force;
            self.support
                .advance(force, 0.0035, voice.reed.minimum_rest(), 0.00065);
        }
        self.phase = (self.phase + 1) % DIV;
        for (x, d) in voice.lifts.iter_mut().zip(&self.delta) {
            *x = (*x + d).clamp(0., 1.);
        }
        let limit = self.pump.ceiling();
        if let Some((drive, _)) = &mut line {
            drive.opening = [self.support.x; 2];
            drive.pressure = drive.pressure.map(|p| p.min(limit));
        }
        voice.target = voice.target.min(limit);
        voice.target_opening = self.support.x;
        let demand = voice.tongue_target;
        let motion = voice.reed.beam.as_ref().map_or_else(
            || {
                [
                    (voice.reed.rest - voice.reed.gap) * voice.reed.tongue_projection,
                    0.,
                ]
            },
            |beam| beam.bearing_motion(),
        );
        self.bite
            .step(1. / SAMPLE_RATE as f64, goal, demand, motion);
        // The tissue has already traversed its own approach and release.
        // Bypass the force slew used by a prescribed drive.
        voice.tongue = self.bite.mouth.load;
        self.report[pad::PEAK] = self.report[pad::PEAK].max(voice.tongue as f32);
        if voice.tongue > 0. {
            self.report[pad::PEAK + 1] += 1.;
        }
        voice.tongue_target = voice.tongue;
        // Charge the same volume delivered to the tract at every
        // substep. A moving boundary contributes even when the jet stops.
        let mut flow = 0.;
        let result = voice.propagate::<true>(line, |_, r, _| flow += r.jet + r.swept);
        voice.tongue_target = demand;
        let sample = result?;
        // Use the solved mouth pressure, including the acoustic
        // fluctuation, as the traction for the next tissue step.
        self.bite.gauge_pa = sample.mouth;
        self.load += sample.reed.lip_force;
        Ok((sample, flow / STEPS as f64))
    }
}
