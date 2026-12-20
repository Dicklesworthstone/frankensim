//! Reduced hand and lower lip for the 24-port B-flat clarinet. SI units.
//! See data/instruments/descriptions/clarinet/performer.md for assumptions.
use super::{Drive, HOLES, Refusal, SAMPLE_RATE, Sample, Voice};

const DIV: usize = 8;
const DT: f64 = DIV as f64 / SAMPLE_RATE as f64;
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

#[derive(Clone, Copy, Default)]
struct Digit {
    tip: Motion,
    command: f64,
    key: usize,
    old: usize,
    slide: f64,
}

// Skin and finite-depth pulp in series. d = F/Ks + h F/(F + Kf h).
// Positive root in cancellation-safe form. Both layers unload on separation.
fn tissue(d: f64) -> (f64, f64) {
    if d <= 0. {
        return (0., 0.);
    }
    const H: f64 = 0.0028;
    const KS: f64 = 3400.;
    const F0: f64 = 165. * H;
    let b = KS * (H - d) + F0;
    let c = d * KS * F0;
    let disc = (b * b + 4. * c).sqrt();
    let f = if b >= 0. {
        2. * c / (b + disc)
    } else {
        (disc - b) * 0.5
    };
    (f, f / KS)
}

impl Digit {
    fn step(
        &mut self,
        i: usize,
        request: usize,
        seat: Motion,
        web: f64,
        effort: f64,
        out: &mut [f32],
    ) -> f64 {
        let thumb = i == 0 || i == 9;
        // A digit must lift clear before traversing the adjacent spatulas.
        // Don't retarget in mid-flight, even on an interrupted trill.
        if request != 0 && self.key != request && self.tip.x < -0.00035 && self.slide == 1. {
            self.old = self.key;
            self.key = request;
            self.slide = 0.;
        }
        self.slide = (self.slide + DT / 0.010).min(1.);
        let down = request == self.key && self.slide == 1.;
        let hover = if i < 7 { -0.0058 } else { -0.0014 };
        let stop = if i < 7 { 0. } else { STROKE };
        let target = if down {
            stop * (effort / 0.4).min(1.) - 0.0005 + effort * 0.0046
        } else {
            hover
        };
        self.command += DT / 0.0025 * (target - self.command);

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
        let d = (self.tip.x - seat.x).max(0.);
        let (elastic, skin) = tissue(d);
        let contact = (elastic + (self.tip.v - seat.v) * 480. * d).max(0.);
        let force = torque / jac + web - 1.68 * (mass * 1050_f64).sqrt() * self.tip.v - contact;
        out.copy_from_slice(&[
            self.tip.x as f32,
            contact as f32,
            flex as f32,
            (angle * q[0]) as f32,
            (angle * q[1]) as f32,
            (angle * q[2]) as f32,
            skin as f32,
            (d - skin) as f32,
            self.key as f32,
            self.old as f32,
            self.slide as f32,
            ext as f32,
        ]);
        self.tip.advance(force, mass, -0.0075, stop + 0.0036);
        contact
    }
}

pub(super) struct Player {
    fingers: [Digit; 12],
    keys: [Motion; HOLES],
    delta: [f64; HOLES],
    phase: usize,
    jaw: Motion,
    mean_load: f64,
    load: f64,
    pub(super) effort: f64,
    pub(super) report: [f32; 144],
}

impl Player {
    pub(super) fn new(voice: &Voice) -> Self {
        Self {
            fingers: std::array::from_fn(|i| {
                let x = if i < 7 { -0.0058 } else { -0.0014 };
                Digit {
                    tip: Motion { x, v: 0. },
                    command: x,
                    key: HOME[i],
                    old: HOME[i],
                    slide: 1.,
                }
            }),
            keys: [Motion::default(); HOLES],
            delta: [0.; HOLES],
            phase: 0,
            jaw: Motion {
                x: voice.opening,
                v: 0.,
            },
            mean_load: 0.,
            load: 0.,
            effort: 0.75,
            report: [0.; 144],
        }
    }

    fn hand(&mut self, voice: &Voice) {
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
            let force = digit.step(
                i,
                wanted[i],
                seat,
                web[i],
                self.effort,
                &mut self.report[i * 12..i * 12 + 12],
            );
            let j = digit.key - 1;
            if i < 7 {
                lift[j] = (-digit.tip.x / voice.geometry.holes[j].rise).clamp(0., 1.);
            } else {
                load[j] = force;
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
    }

    pub(super) fn step(
        &mut self,
        voice: &mut Voice,
        mut line: Option<(Drive, u32)>,
        rest: f64,
    ) -> Result<Sample, Refusal> {
        if self.phase == 0 {
            self.hand(voice);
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
            let force =
                950. * (goal - self.jaw.x) - 3.6 * self.jaw.v + 0.035 * (load - self.mean_load);
            self.jaw
                .advance(force, 0.0035, voice.reed.minimum_rest(), 0.00065);
        }
        self.phase = (self.phase + 1) % DIV;
        for (x, d) in voice.lifts.iter_mut().zip(&self.delta) {
            *x = (*x + d).clamp(0., 1.);
        }
        if let Some((drive, _)) = &mut line {
            drive.opening = [self.jaw.x; 2];
        }
        voice.target_opening = self.jaw.x;
        let sample = voice.propagate::<true>(line, |_, _, _| {})?;
        self.load += sample.reed.lip_force;
        Ok(sample)
    }
}
