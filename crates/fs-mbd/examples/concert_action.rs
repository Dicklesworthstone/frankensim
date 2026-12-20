//! Offline player for a grand action. The score supplies the target, this
//! rehearsal varies only the motor command and observes the released speed.
//! The piano gets the event the mechanism actually produced.
//!
//! cargo run --release -p fs-mbd --example concert_action -- PLAN_DIR NEW_DIR
//! SI, right-handed mirrored dispositions, gravity-referenced keys, 48 kHz
//! event clock, 2 kHz dense samples of the pre-flight mechanism.
#![forbid(unsafe_code)]
#[path = "concert_action/contact.rs"]
mod contact;
use contact::{Lever, Limb, Mechanism, Pad, Samples};
use fs_time::adaptive::AdaptiveState;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

const CLOCK: f64 = 48_000.;
const OBSERVE: f64 = 2_000.;
const ESCAPE: f64 = 0.0088;
const RATIO: f64 = (0.047 - 0.002) / ESCAPE;
const WHITE_DIP: f64 = 0.010;
const PEDAL_DIP: f64 = 0.018;
type Failure = Box<dyn std::error::Error>;

/// m00 of hammer_shank::Prepared, in crown translation. The launch
/// projects onto the rigid mode of that same beam, with zero bend speed.
/// Values here describe Geometry::published, including head eccentricity.
fn reflected_head(head: f64) -> f64 {
    let l = 0.086;
    head * (1. + (0.040_f64 / l).powi(2))
        + 560. * (32.38e-6 * l / 3. + 83.44e-12 / l)
}

// Steinway Spirio's one-third actuator Contact Point is the beginning
// of felt separation. Assume proportional trapwork, a sixth of a throw of
// free play and another sixth to clear the thickest wedges. LivePiano's
// control is normalized *pad unloading*, not normalized pedal displacement.
fn damper_lift(travel: f64) -> f64 {
    let x = (3. * travel / PEDAL_DIP - 0.5).clamp(0., 1.);
    x * x * (3. - 2. * x)
}

#[derive(Clone, Copy, Debug)]
struct Intent {
    index: usize,
    key: u8,
    digit: usize,
    when: f64,
    lift: f64,
    aim: f64,
    hammer: f64,
    lateral: f64,
    depth: f64,
    /// Absolute sagittal inclinations from the shared palm solve.
    pitches: Option<[f64; 3]>,
}

// Measured linear flexor moment arms in mm, Franko et al., 2011,
// Table 1. Thumb spans the CMC, MP and IP joints (CMC estimated).
const FDP: [[f64; 3]; 5] = [
    [11., 16.63, 11.74],
    [15.48, 10.71, 7.71],
    [13.06, 11.81, 7.77],
    [15.13, 9.49, 7.],
    [12.91, 8.61, 8.69],
];
// Segment lengths in mm. Thumb's first segment is metacarpal I.
// The last segment ends at the centre of the distal pad.
const LINKS: [[f64; 3]; 5] = [
    [48., 36., 25.],
    [47., 26., 21.],
    [50., 31., 22.],
    [46., 30., 21.],
    [38., 22., 18.],
];

impl Intent {
    fn assembly(self) -> Mechanism {
        let i = self.digit - 1;
        let arm = (0.246 - self.depth) / 0.226;
        // One closing synergy through the phalanges. Mapped inertia and
        // tendon excursion use the same differential endpoint motion. A
        // spread hand has a shallower arch at the metacarpal heads.
        let spread = (self.lateral.abs() / 0.119).min(1.);
        let synergy = if i == 0 {
            [1., 0.34, 0.16]
        } else {
            [1., 0.23, 0.13]
        };
        let angle = if i == 0 {
            [-0.02, 0.35, 0.62]
        } else {
            [
                0.09 - 0.19 * spread,
                0.79 - 0.18 * spread,
                1.29 - 0.28 * spread,
            ]
        };
        let angle = self.pitches.unwrap_or(angle);
        let (mut angle_rate, mut normal, mut inward, mut inertia, mut excursion) =
            (0., 0., 0., 0., 0.);
        for j in 0..3 {
            let length = LINKS[i][j] * 0.001;
            angle_rate += synergy[j];
            let dx = length * angle_rate * f64::sin(angle[j]);
            let dz = length * angle_rate * f64::cos(angle[j]);
            // Bone and soft sleeve as one weighed rigid link for inertia.
            let radius = [0.010, 0.009, 0.008, 0.008, 0.007][i] - j as f64 * 0.0006;
            let mass = std::f64::consts::PI * radius * radius * length * 1120.;
            inertia += mass
                * ((normal + dz * 0.5).powi(2)
                    + (inward + dx * 0.5).powi(2)
                    + angle_rate * angle_rate * length * length / 12.);
            normal += dz;
            inward += dx;
            excursion += synergy[j] * FDP[i][j] * 0.001;
        }
        let scale = [1.20, 1., 1.04, 0.99, 0.90][i];
        Mechanism {
            limb: Limb {
                pad: Pad {
                    skin_m: 0.0011 * scale,
                    pulp_m: 0.0054 * scale,
                    skin_pa: 125_000.,
                    pulp_pa: 33_000.,
                    radius_m: 0.0145 * scale,
                    area_m2: 0.00016 * scale * scale,
                    loss_s_m: 0.75,
                },
                // A share of the translated hand moves with this ray.
                mass_kg: 0.048 + inertia / (normal * normal),
                flexion: excursion / normal,
                extension: 0.74 * excursion / normal,
                jacobian: normal,
                ligament_nm_rad: 0.037,
                tendon_n_m: 176_000.,
                tendon_ns_m: 485.,
                cocontraction_n: 0.58,
            },
            lever: Lever {
                arm,
                mass_kg: 0.074 + reflected_head(self.hammer) * RATIO * RATIO,
                travel_m: WHITE_DIP,
                return_n: 0.365,
                spring_n_m: 8.,
                resistance_n: 0.115,
                bearing_ns_m: 0.22,
                cushion_n_m: 148_000.,
            },
        }
    }
}

fn ease(a: f64, b: f64, t: f64, duration: f64) -> (f64, f64) {
    let s = (t / duration).clamp(0., 1.);
    (
        a + (b - a) * s * s * (3. - 2. * s),
        (b - a) * 6. * s * (1. - s) / duration,
    )
}

/// A contraction until the jack escapes. The two normal inertias and
/// finite soft pad decide when that happens and how fast the hammer goes.
fn attack(m: Mechanism, speed: f64, out: Option<&mut Samples>) -> Result<AdaptiveState, String> {
    let impact = 0.62 * (speed - 0.22).max(0.);
    let mut state = AdaptiveState::new(0., &[0., impact, 0., 0.], 0.00005);
    if !m.advance(&mut state, 0.30, Some(ESCAPE), |t| (t * speed, speed), out)? {
        return Err("finger did not trip the jack".into());
    }
    Ok(state)
}

fn rehearse(m: Mechanism, aim: f64) -> Result<f64, String> {
    let (mut lo, mut hi) = (0.065, 2.5);
    let mut best = (f64::INFINITY, 0.);
    for _ in 0..16 {
        let speed = 0.5 * (lo + hi);
        let s = attack(m, speed, None)?;
        let error = s.u[3] * RATIO - aim;
        if error.abs() < best.0 {
            best = (error.abs(), speed);
        }
        if error.abs() < 0.0005 {
            break;
        }
        if error > 0. {
            hi = speed;
        } else {
            lo = speed;
        }
    }
    if best.0 > 0.025 {
        return Err(format!(
            "outside rehearsal range for {aim} m/s, closest error {best:?}"
        ));
    }
    Ok(best.1)
}

struct Performance {
    log: BufWriter<File>,
    motion: BufWriter<File>,
    events: Vec<(u32, &'static str, u8, f64)>,
}

fn sample(s: f64) -> u32 {
    (s * CLOCK).round() as u32
}

impl Performance {
    fn open(out: &Path) -> Result<Self, Failure> {
        fs::create_dir(out)?;
        let mut log = BufWriter::new(File::create_new(out.join("action.csv"))?);
        writeln!(
            log,
            "index,key,digit,start,launch,end,motor_m_s,hammer_m_s,arm,jacobian,peak_n,peak_flex_n,peak_ext_n,work_j,hammer_j"
        )?;
        Ok(Self {
            log,
            motion: BufWriter::new(File::create_new(out.join("action.f32"))?),
            events: Vec::new(),
        })
    }

    fn play(&mut self, a: Intent) -> Result<(), Failure> {
        let mut m = a.assembly();
        let motor = rehearse(m, a.aim)?;
        let mut trace = Samples {
            rate: OBSERVE,
            data: Vec::new(),
        };
        let mut state = attack(m, motor, Some(&mut trace))?;
        let escaped = state.t;
        let start = a.when - escaped;
        let v = state.u[3] * RATIO;
        let launch = sample(start + escaped);
        self.events.push((launch, "note_on", a.key, v));
        // The payload leaves with its own velocity. Its kinetic energy
        // is removed from the reflected inertia exactly once.
        m.lever.mass_kg -= reflected_head(a.hammer) * RATIO * RATIO;
        let hold = WHITE_DIP * m.lever.arm + 0.0021;
        let release = a.lift - start;
        if release < escaped + 0.012 || start < 0. {
            return Err("insufficient dwell".into());
        }
        m.advance(
            &mut state,
            release + 0.125,
            None,
            |t| {
                if t < release {
                    ease(escaped * motor, hold, t - escaped, 0.012)
                } else {
                    ease(hold, -0.004, t - release, 0.024)
                }
            },
            Some(&mut trace),
        )?;
        self.save(
            a.index, a.key, a.digit, start, launch, motor, v, reflected_head(a.hammer), m, &trace,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn save(
        &mut self,
        index: usize,
        key: u8,
        digit: usize,
        start: f64,
        launch: u32,
        motor: f64,
        v: f64,
        hammer: f64,
        m: Mechanism,
        trace: &Samples,
    ) -> Result<(), Failure> {
        let (mut peak, mut flex, mut ext, mut work) = (0_f64, 0_f64, 0_f64, 0.);
        let mut raised = false;
        for (n, (u, f)) in trace.data.iter().enumerate() {
            let at = sample(start + n as f64 / trace.rate);
            let p = f.patch;
            let compression = u[0] - u[2] * m.lever.arm;
            if !p.force.is_finite()
                || compression >= (m.limb.pad.skin_m + m.limb.pad.pulp_m) * 0.985
                || u.iter().any(|x| !x.is_finite())
            {
                return Err(format!("inadmissible pad or travel at {at}").into());
            }
            peak = peak.max(p.force);
            flex = flex.max(f.flexor);
            ext = ext.max(f.extensor);
            work += p.force * m.lever.arm * u[3] / trace.rate;
            if key != 0 && (u[2] >= 0.0045) != raised {
                raised = !raised;
                self.events
                    .push((at, if raised { "lift" } else { "note_off" }, key, 0.));
            }
            for x in [
                u[0],
                u[1],
                u[2],
                u[3],
                p.force,
                p.skin_m,
                p.pulp_m,
                p.area_m2,
                f.flexor,
                f.extensor,
                f.ligament_nm,
            ] {
                self.motion.write_all(&(x as f32).to_le_bytes())?;
            }
        }
        let end = sample(start + trace.next());
        if raised {
            return Err("lever failed to return".into());
        }
        writeln!(
            self.log,
            "{index},{key},{digit},{},{launch},{end},{motor},{v},{},{},{peak},{flex},{ext},{work},{}",
            sample(start),
            m.lever.arm,
            m.limb.jacobian,
            0.5 * hammer * v * v
        )?;
        Ok(())
    }

    // A stationary heel and a plantarflexion synergy. An ankle rotation
    // displaces the metatarsal pad. The pedal return spring acts through
    // the same contact. Interpolate the player's arcs, never the result.
    fn foot(&mut self, path: &Path) -> Result<(), Failure> {
        let m = Mechanism {
            limb: Limb {
                pad: Pad {
                    skin_m: 0.002,
                    pulp_m: 0.009,
                    skin_pa: 285_000.,
                    pulp_pa: 92_000.,
                    radius_m: 0.027,
                    area_m2: 0.00087,
                    loss_s_m: 1.25,
                },
                mass_kg: 0.43,
                flexion: 0.047 / 0.182,
                extension: 0.032 / 0.182,
                jacobian: 0.182,
                ligament_nm_rad: 3.1,
                tendon_n_m: 315_000.,
                tendon_ns_m: 2_100.,
                cocontraction_n: 4.,
            },
            lever: Lever {
                arm: 1.,
                mass_kg: 0.26,
                travel_m: PEDAL_DIP,
                return_n: 16.,
                spring_n_m: 1300.,
                resistance_n: 1.5,
                bearing_ns_m: 5.,
                cushion_n_m: 225_000.,
            },
        };
        let mut moves = Vec::new();
        let mut end = 0.;
        for line in fs::read_to_string(path)?.lines().skip(1) {
            let f = line
                .split(',')
                .map(str::parse::<f64>)
                .collect::<Result<Vec<_>, _>>()?;
            let [a, b, d] = f[..] else {
                return Err("expected a pedal arc".into());
            };
            if !a.is_finite() || a < end || b < a + 0.11 || !(0.0..=1.).contains(&d) || !b.is_finite() || b > 610. {
                return Err(format!("invalid pedal arc {a}–{b}").into());
            }
            moves.push((a, b, d));
            end = b;
        }
        if moves.is_empty() {
            return Ok(());
        }
        let mut state = AdaptiveState::new(0., &[0.; 4], 0.0001);
        let mut trace = Samples {
            rate: OBSERVE,
            data: Vec::new(),
        };
        let drive = |t: f64| {
            let index = moves.partition_point(|&(_, b, _)| b < t);
            let Some(&(a, b, d)) = moves.get(index) else {
                return (0., 0.);
            };
            let depth = 0.005 + PEDAL_DIP * d;
            if t < b - 0.050 {
                ease(0., depth, t - a, 0.060)
            } else {
                ease(depth, 0., t - (b - 0.050), 0.050)
            }
        };
        while state.t < end + 0.25 {
            let cut = (state.t + 1.).min(end + 0.25);
            m.advance(&mut state, cut, None, drive, Some(&mut trace))?;
        }
        // The damper system reads travel, including partial returns.
        let mut last = 0.;
        for (i, (u, _)) in trace.data.iter().enumerate() {
            let depth = damper_lift(u[2]);
            if (depth - last).abs() > 0.0001 || (depth == 0. && last != 0.) {
                self.events
                    .push((sample(i as f64 / OBSERVE), "sustain", 0, depth));
                last = depth;
            }
        }
        self.save(0, 0, 0, 0., 0, 0., 0., 0., m, &trace)
    }

    fn finish(mut self, out: &Path) -> Result<(), Failure> {
        self.log.flush()?;
        self.motion.flush()?;
        self.events.sort_by_key(|e| e.0);
        let mut file = BufWriter::new(File::create_new(out.join("performance.csv"))?);
        writeln!(file, "sample,event,key,value")?;
        for (at, cmd, key, v) in self.events {
            writeln!(file, "{at},{cmd},{key},{v}")?;
        }
        file.flush()?;
        Ok(())
    }
}

fn main() -> Result<(), Failure> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 2 {
        return Err("expected PLAN_DIR NEW_DIR".into());
    }
    let input = Path::new(&args[0]);
    let out = Path::new(&args[1]);
    let mut perf = Performance::open(out)?;
    for line in fs::read_to_string(input.join("intent.csv"))?
        .lines()
        .skip(1)
    {
        let f: Vec<_> = line.split(',').collect();
        if !matches!(f.len(), 9 | 12) {
            return Err("expected nine fields plus optional three joint angles".into());
        }
        let a = Intent {
            index: f[0].parse()?,
            key: f[1].parse()?,
            digit: f[2].parse()?,
            when: f[3].parse()?,
            lift: f[4].parse()?,
            aim: f[5].parse()?,
            hammer: f[6].parse()?,
            lateral: f[7].parse()?,
            depth: f[8].parse()?,
            pitches: if f.len() == 12 {
                Some([f[9].parse()?, f[10].parse()?, f[11].parse()?])
            } else {
                None
            },
        };
        if !(1..=5).contains(&a.digit)
            || !(21..=108).contains(&a.key)
            || !(0.1..=5.).contains(&a.aim)
            || !(0.0..=610.).contains(&a.when)
            || !(a.when..=610.).contains(&a.lift)
            || !(0.0..=0.145).contains(&a.depth)
            || !(0.0..=0.15).contains(&a.lateral.abs())
            || !(0.001..=0.05).contains(&a.hammer)
            || a.pitches.is_some_and(|v| v.iter().any(|p| !p.is_finite()))
            || !(0.008..=0.2).contains(&a.assembly().limb.jacobian)
        {
            return Err(format!("invalid finger {a:?}").into());
        }
        perf.play(a).map_err(|e| format!("{a:?}: {e}"))?;
    }
    perf.foot(&input.join("foot.csv"))?;
    perf.finish(out)
}
