//! Reduced hand and lower lip for the 24-port B-flat clarinet. SI units.
//! See data/instruments/descriptions/clarinet/performer.md for assumptions.
use super::{
    Drive, HOLES, Refusal, SAMPLE_RATE, Sample, Voice,
    pad::{self, Contact, Mesh, Pad},
    respiration::{Articulator, Pump},
};

const DIV: usize = 8;
pub(super) const DT: f64 = DIV as f64 / SAMPLE_RATE as f64;
const STROKE: f64 = 0.0022; // touch-piece travel, before the lever ratio
// Thumb / index / middle / ring, then two little fingers and three rolls.
// One-based port numbers throughout. The right thumb bears on a fixed rest.
const HOME: [usize; 12] = [18, 16, 14, 11, 8, 6, 5, 3, 1, 24, 20, 12];
const LEVERS: [usize; 11] = [1, 2, 3, 4, 7, 10, 12, 17, 20, 21, 24];

#[derive(Clone, Copy, Default)]
struct Motion {
    x: f64,
    v: f64,
}

impl Motion {
    // Semi-implicit Euler, inelastic joint/key stops.
    fn advance(&mut self, force: f64, mass: f64, lo: f64, hi: f64) {
        self.v += DT * force / mass;
        self.x += DT * self.v;
        if self.x < lo || self.x > hi {
            self.x = self.x.clamp(lo, hi);
            self.v = 0.;
        }
    }
}

struct Digit {
    pad: Pad,
    tip: Motion,
    command: f64,
    held: f64,
    recruitment: f64,
    start: f64,
    closing: bool,
    key: usize,
    old: usize,
    slide: f64,
}

impl Digit {
    fn step(
        &mut self,
        i: usize,
        request: usize,
        seat: Motion,
        web: f64,
        effort: f64,
        extension: f64,
        mesh: &Mesh,
        out: &mut [f32],
    ) -> Result<Contact, Refusal> {
        let thumb = i == 0 || i == 9;
        // A digit must lift clear before traversing the adjacent spatulas.
        // Don't retarget in mid-flight, even on an interrupted trill.
        if request != 0 && self.key != request && self.tip.x < -0.00035 && self.slide == 1. {
            self.old = self.key;
            self.key = request;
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
        self.held = (self.held + DT).min(0.060);
        let effort = if i > 0 && i < 7 {
            let u = ((self.held - 0.011) / 0.049).clamp(0., 1.);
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
        // Finite motor-unit recruitment. A minimum-jerk change of the
        // muscle rest length, not a prescribed endpoint trajectory. The
        // joint still responds to tension, damping, the web and rim load.
        // Reversals start at the current recruitment, even mid-stroke.
        if down != self.closing {
            self.start = self.recruitment;
            self.held = 0.;
            self.closing = down;
        }
        let duration = match i {
            0 | 9.. => 0.032,
            1 | 4 => 0.038,
            2 | 5 => 0.040,
            _ => 0.042,
        };
        let u = (self.held / duration).min(1.);
        self.recruitment = self.start + (if down { 1. } else { 0. } - self.start) * minimum_jerk(u);
        let drive = hover + self.recruitment * (target - hover);
        self.command += DT / 0.0025 * (drive - self.command);

        // Project the three segment lengths and tendon moment arms onto
        // one flexion synergy. MCP, PIP, DIP (CMC, MCP, IP for the thumb).
        // Linearised about a curved grip, with a shorter throw for rolls.
        let (length, mass) = match i {
            0 => (0.062, 0.012),
            2 | 5 => (0.094, 0.010),
            3 | 6 => (0.087, 0.009),
            7 | 8 => (0.068, 0.006),
            9.. => (0.046, 0.004),
            _ => (0.09, 0.008),
        };
        let q = if thumb {
            [0.32, 0.47, 0.38]
        } else {
            [0.36, 0.56, 0.36]
        };
        let jac = length * (0.80 * q[0] + 0.46 * q[1] + 0.19 * q[2]);
        let arm = 0.014 * q[0] + 0.010 * q[1] + 0.005 * q[2];
        let angle = self.tip.x / jac;
        let strain = arm * (self.command / jac - angle);
        // Antagonistic pull-only tendons. Reflected impedance scales with
        // digit size. Passive ligament torque and neighbouring web tension
        // oppose motion even with the flexor slack.
        let k = 1050. * (jac / arm).powi(2);
        let flex = (0.35 + k * strain).clamp(0., 38.);
        let ext = (0.35 - k * strain).clamp(0., 32.);
        let torque = (flex - ext) * arm - 0.084 * angle;
        let pad = self
            .pad
            .press(mesh, self.tip.x - seat.x, i < 7)
            .ok_or(Refusal::NonConvergent)?;
        let contact = pad.force;
        let force = torque / jac + web - 1.68 * (mass * 1050_f64).sqrt() * self.tip.v - contact;
        out.copy_from_slice(&[
            self.tip.x as f32,
            contact as f32,
            flex as f32,
            (angle * q[0]) as f32,
            (angle * q[1]) as f32,
            (angle * q[2]) as f32,
            pad.skin as f32,
            pad.fat as f32,
            self.key as f32,
            self.old as f32,
            minimum_jerk(self.slide) as f32,
            ext as f32,
        ]);
        let limit = if (1..=6).contains(&i) {
            -0.012
        } else {
            -0.0075
        };
        self.tip.advance(force, mass, limit, stop + 0.0036);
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
    elapsed: f64,
    interval: f64,
    jaw: Motion,
    lip: Pad,
    mean_load: f64,
    load: f64,
    pub(super) effort: f64,
    pump: Pump,
    tongue: Articulator,
    report: [f32; pad::REPORT],
}

impl Player {
    pub(super) fn new(voice: &Voice) -> Self {
        let mesh = pad::seat();
        let mut report = [0.; pad::REPORT];
        Self {
            fingers: std::array::from_fn(|i| {
                let x = if i < 7 { -0.0058 } else { -0.0014 };
                // A host can read the hand before the first audio block.
                report[i * 12] = x as f32;
                report[i * 12 + 8..i * 12 + 10].fill(HOME[i] as f32);
                report[i * 12 + 10] = 1.;
                report[145 + i * 10] = -x as f32;
                Digit {
                    pad: Pad::unloaded(&mesh, -x),
                    tip: Motion { x, v: 0. },
                    command: x,
                    held: 0.,
                    closing: false,
                    recruitment: 0.,
                    start: 0.,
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
            elapsed: 1.,
            interval: 1.,
            jaw: Motion {
                x: voice.opening,
                v: 0.,
            },
            mean_load: 0.,
            load: 0.,
            effort: 0.75,
            pump: Pump::full(),
            tongue: Articulator::default(),
            report,
        }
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
        &self.report
    }

    pub(super) fn breathe(&mut self, jet: f64, intake: f64, pressure: f64, rest: bool) {
        self.pump
            .advance(jet, intake, pressure, rest, &mut self.report[267..272]);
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
        // Low-key duplicates and side banks. One contact per bank.
        wanted[7] = if !open(3) {
            3
        } else if open(10) {
            10
        } else {
            0
        };
        wanted[8] = if !open(1) {
            1
        } else if open(2) {
            2
        } else if open(4) {
            4
        } else if open(7) {
            7
        } else {
            0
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
                load[j] = pad.force;
            }
        }
        for id in LEVERS {
            let j = id - 1;
            let k = &mut self.keys[j];
            let force = load[j] - 0.085 - 82. * k.x - 0.54 * k.v;
            k.advance(force, 0.0013, 0., STROKE);
            let u = k.x / STROKE;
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
    ) -> Result<Sample, Refusal> {
        if self.phase == 0 {
            if let Err(e) = self.hand(voice) {
                voice.failed = true;
                return Err(e);
            }
            let goal = line.map_or(rest, |(d, t)| d.at(t, 1).1);
            // Jaw compliance in equivalent tip-gap coordinates. Tonic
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
            let force = 950. * (goal - self.jaw.x) - 3.6 * self.jaw.v + lip.force;
            self.jaw
                .advance(force, 0.0035, voice.reed.minimum_rest(), 0.00065);
        }
        self.phase = (self.phase + 1) % DIV;
        for (x, d) in voice.lifts.iter_mut().zip(&self.delta) {
            *x = (*x + d).clamp(0., 1.);
        }
        let limit = self.pump.ceiling();
        if let Some((drive, _)) = &mut line {
            drive.opening = [self.jaw.x; 2];
            drive.pressure = drive.pressure.map(|p| p.min(limit));
        }
        voice.target = voice.target.min(limit);
        voice.target_opening = self.jaw.x;
        let demand = voice.tongue_target;
        voice.tongue_target = self.tongue.advance(
            demand,
            voice.geometry.tongue_force,
            &mut self.report[272..pad::BODY],
        );
        let result = voice.propagate::<true>(line, |_, _, _| {});
        voice.tongue_target = demand;
        let sample = result?;
        self.load += sample.reed.lip_force;
        Ok(sample)
    }
}
