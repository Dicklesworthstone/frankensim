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
// Fletcher & Rossing, §12.2, fig. 12.8. Key referred to the touch
// point, plus the parts of the action other than the hammer.
const KEY: f64 = 1.7e-3 / (0.226 * 0.226) + 0.0166;
// Askenfelt & Jansson, Timing in the Action. On a grand the roller
// can re-engage after the front has risen about a third of its dip.
const REPEAT: f64 = WHITE_DIP * 2. / 3.;
const LIFT: f64 = 0.0045;
const PEDAL_DIP: f64 = 0.018;
type Failure = Box<dyn std::error::Error>;

/// m00 of hammer_shank::Prepared, in crown translation. The launch
/// projects onto the rigid mode of that same beam, with zero bend speed.
/// Values here describe Geometry::published, including head eccentricity.
fn reflected_head(head: f64) -> f64 {
    let l = 0.086;
    head * (1. + (0.040_f64 / l).powi(2)) + 560. * (32.38e-6 * l / 3. + 83.44e-12 / l)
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
    /// Rotation about the saddle-to-pad line at thumb opposition.
    opposition: f64,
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
        let (mut length, mut rise) = (0., 0.);
        for j in 0..3 {
            length += LINKS[i][j] * angle[j].cos();
            rise += LINKS[i][j] * angle[j].sin();
        }
        let tilt = rise.atan2(length);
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
        // Rodrigues rotation of the endpoint velocity around the
        // saddle-to-pad line. Rigid rotation preserves the link's
        // kinetic form. Only the projection onto the key normal changes.
        let c = self.opposition.cos();
        normal = c * normal + (1. - c) * tilt.sin() * (normal * tilt.sin() - inward * tilt.cos());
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
                mass_kg: KEY + reflected_head(self.hammer) * RATIO * RATIO,
                travel_m: WHITE_DIP,
                return_n: 0.365,
                spring_n_m: 8.,
                resistance_n: 0.115,
                bearing_ns_m: 0.22,
                cushion_n_m: 148_000.,
                rail_ns_m: 2. * (148_000. * KEY).sqrt(),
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
fn attack(
    m: Mechanism,
    (q, w): (f64, f64),
    speed: f64,
    out: Option<&mut Samples>,
) -> Result<AdaptiveState, String> {
    let impact = 0.62 * (speed - 0.22).max(0.);
    let pad = m.lever.arm * q;
    // Plastic pickup of the resting roller. Conserve generalised
    // momentum, leaving a non-negative loss at the repetition lever.
    let mut state = AdaptiveState::new(0., &[pad, impact, q, w * KEY / m.lever.mass_kg], 0.00005);
    if !m.advance(
        &mut state,
        0.55,
        Some(ESCAPE),
        |t| (pad + t * speed, speed),
        out,
    )? {
        return Err("finger did not trip the jack".into());
    }
    Ok(state)
}

fn rehearse(m: Mechanism, rest: (f64, f64), aim: f64) -> Result<(f64, f64), String> {
    let (mut lo, mut hi) = (0.025, 2.5);
    let mut best = (f64::INFINITY, 0., 0.);
    for _ in 0..20 {
        let speed = 0.5 * (lo + hi);
        let s = attack(m, rest, speed, None)?;
        let error = s.u[3] * RATIO - aim;
        if error.abs() < best.0 {
            best = (error.abs(), speed, s.t);
        }
        if error.abs() < 0.0001 {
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
    Ok((best.1, best.2))
}

/// Returning key after its last press. The next finger can intercept it
/// before the damper is down. The old trajectory ends at that instant.
struct Return {
    start: f64,
    samples: Vec<(f64, f64)>,
    off: usize,
}

impl Return {
    fn at(&self, t: f64) -> (f64, f64) {
        let u = (t - self.start) * OBSERVE;
        let i = u.floor() as usize;
        if i + 1 >= self.samples.len() {
            return (0., 0.);
        }
        let (q, w) = self.samples[i];
        let (p, v) = self.samples[i + 1];
        let f = u - i as f64;
        (q + f * (p - q), w + f * (v - w))
    }

    /// Shoot for the intended instant of let-off as well as its speed.
    /// Changing the touch time also changes how far the key has risen.
    fn intercept(
        &self,
        m: Mechanism,
        a: Intent,
        cold: (f64, f64),
    ) -> Result<(f64, (f64, f64)), String> {
        let mut lo = self.start;
        let mut hi = a.when;
        if a.when - cold.1 >= self.start + (self.samples.len() - 1) as f64 / OBSERVE {
            return Ok((cold.0, (0., 0.)));
        }
        if hi <= lo {
            return Err("repeated note before release".into());
        }
        let mut best = (f64::INFINITY, 0., (0., 0.));
        for _ in 0..18 {
            let t = (lo + hi) * 0.5;
            let rest = self.at(t);
            if rest.0 > REPEAT {
                lo = t;
                continue;
            }
            let (speed, elapsed) = rehearse(m, rest, a.aim)?;
            let error = t + elapsed - a.when;
            if error.abs() < best.0 {
                best = (error.abs(), speed, rest);
            }
            if error.abs() < 0.5 / CLOCK {
                break;
            }
            if error > 0. {
                hi = t;
            } else {
                lo = t;
            }
        }
        if best.0 > 0.00020 {
            return Err(format!(
                "release too late for jack reset at {}, mismatch {:.3} ms",
                a.when,
                1000. * best.0
            ));
        }
        Ok((best.1, best.2))
    }
}

struct Performance {
    log: BufWriter<File>,
    motion: BufWriter<File>,
    events: Vec<(u32, &'static str, u8, f64)>,
    returning: [Option<Return>; 88],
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
            returning: std::array::from_fn(|_| None),
        })
    }

    fn play(&mut self, a: Intent) -> Result<(), Failure> {
        let mut m = a.assembly();
        let slot = (a.key - 21) as usize;
        let prior = self.returning[slot].take();
        let cold = rehearse(m, (0., 0.), a.aim)?;
        let (motor, rest) = if let Some(last) = &prior {
            last.intercept(m, a, cold)?
        } else {
            (cold.0, (0., 0.))
        };
        let mut trace = Samples {
            rate: OBSERVE,
            data: Vec::new(),
        };
        let mut state = attack(m, rest, motor, Some(&mut trace))?;
        let escaped = state.t;
        let start = a.when - escaped;
        let v = state.u[3] * RATIO;
        let launch = sample(start + escaped);
        let mut raised = false;
        if let Some(last) = prior {
            // Remove the superseded release, without disturbing the
            // indices of any other key. The new solution owns the lever.
            if self.events[last.off].0 >= sample(start) {
                self.events[last.off].1 = "superseded";
                raised = true;
            }
        }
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
                    ease(
                        m.lever.arm * rest.0 + escaped * motor,
                        hold,
                        t - escaped,
                        0.012,
                    )
                } else {
                    ease(hold, -0.004, t - release, 0.024)
                }
            },
            Some(&mut trace),
        )?;
        let tail = (release * OBSERVE).ceil() as usize;
        self.save(
            a.index,
            a.key,
            a.digit,
            start,
            launch,
            motor,
            v,
            reflected_head(a.hammer),
            m,
            raised,
            &trace,
        )?;
        let off = self.events.len() - 1;
        if self.events[off].1 != "note_off" {
            return Err("expected key return after escape".into());
        }
        self.returning[slot] = Some(Return {
            start: start + tail as f64 / OBSERVE,
            samples: trace.data[tail..]
                .iter()
                .map(|(u, _)| (u[2], u[3]))
                .collect(),
            off,
        });
        Ok(())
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
        mut raised: bool,
        trace: &Samples,
    ) -> Result<(), Failure> {
        let (mut peak, mut flex, mut ext, mut work) = (0_f64, 0_f64, 0_f64, 0.);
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
            if key != 0 && (u[2] >= LIFT) != raised {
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
                rail_ns_m: 2. * (225_000_f64 * 0.26).sqrt(),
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
            if !a.is_finite()
                || a < end
                || b < a + 0.11
                || !(0.0..=1.).contains(&d)
                || !b.is_finite()
                || b > 610.
            {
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
        self.save(0, 0, 0, 0., 0, 0., 0., 0., m, false, &trace)
    }

    fn finish(mut self, out: &Path) -> Result<(), Failure> {
        self.log.flush()?;
        self.motion.flush()?;
        self.events.retain(|e| e.1 != "superseded");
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
        if !matches!(f.len(), 9 | 12 | 13) {
            return Err(
                "expected nine fields plus optional three inclinations and opposition".into(),
            );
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
            pitches: if f.len() >= 12 {
                Some([f[9].parse()?, f[10].parse()?, f[11].parse()?])
            } else {
                None
            },
            opposition: if f.len() == 13 { f[12].parse()? } else { 0. },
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
            || !(0.0..=1.12).contains(&a.opposition)
            || (a.digit != 1 && a.opposition != 0.)
            || !(0.008..=0.2).contains(&a.assembly().limb.jacobian)
        {
            return Err(format!("invalid finger {a:?}").into());
        }
        perf.play(a).map_err(|e| format!("{a:?}: {e}"))?;
    }
    perf.foot(&input.join("foot.csv"))?;
    perf.finish(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn forefinger() -> Intent {
        Intent {
            index: 0,
            key: 60,
            digit: 2,
            when: 1.,
            lift: 1.08,
            aim: 2.4,
            hammer: 0.0087,
            lateral: -0.03,
            depth: 0.026,
            pitches: Some([0.06, 0.95, 1.48]),
            opposition: 0.,
        }
    }

    #[test]
    fn g0_pad_series_pressure_and_contact_work() {
        let model = forefinger().assembly();
        let p = model.limb.pad;
        assert_eq!(p.contact(-0.001, 1.).force, 0.);
        let mut last = 0.;
        for i in 1..=60 {
            let d = i as f64 * 0.0001;
            let r = p.contact(d, 0.);
            assert!((r.skin_m + r.pulp_m - d).abs() < 1e-12);
            let pressure = r.force / r.area_m2;
            for (s, h, modulus) in [
                (r.skin_m, p.skin_m, p.skin_pa),
                (r.pulp_m, p.pulp_m, p.pulp_pa),
            ] {
                assert!((pressure - modulus * s / (h - s)).abs() < pressure * 1e-10);
            }
            assert!(r.force > last);
            last = r.force;
            for v in [-2., -0.1, 0.1, 2.] {
                let f = p.contact(d, v).force;
                assert!(f >= 0. && (f - r.force) * v >= 0.);
            }
        }
        let f = model.forces(&[0.003, 0., 0., 0.], (0., 0.));
        assert!((f.lever_n - f.patch.force * model.lever.arm).abs() < 1e-12);
        assert!(f.ligament_nm < 0. && f.extensor > f.flexor);
    }

    #[test]
    fn g3_same_command_different_tissues_change_the_blow() {
        let m = forefinger().assembly();
        let (command, time) = rehearse(m, (0., 0.), 2.4).unwrap();
        let fire = |mechanism| attack(mechanism, (0., 0.), command, None).unwrap();
        let a = fire(m);
        assert!((a.u[3] * RATIO - 2.4).abs() < 0.001);
        assert!((0.020_f64..0.095).contains(&time));
        assert!((a.u[2] - ESCAPE).abs() < 1e-8);
        for i in 0..4 {
            let mut b = m;
            match i {
                0 => b.limb.pad.pulp_pa *= 1.7,
                1 => b.limb.pad.skin_pa *= 1.7,
                2 => b.limb.tendon_n_m *= 1.5,
                _ => b.limb.ligament_nm_rad *= 1.7,
            }
            let v = fire(b);
            assert!((a.t - v.t).abs() > 1e-7);
            assert!((a.u[3] - v.u[3]).abs() > 1e-6);
        }
        let free = 0.5 * (m.lever.mass_kg - KEY) * a.u[3].powi(2);
        let launch = 0.5 * reflected_head(forefinger().hammer) * (a.u[3] * RATIO).powi(2);
        assert!((free - launch).abs() < 1e-14);
    }

    #[test]
    fn g3_repetition_observes_the_return_and_refuses_an_unreset_jack() {
        let a = forefinger();
        let m = a.assembly();
        let mut bare = m;
        bare.lever.mass_kg = KEY;
        let mut u = AdaptiveState::new(0., &[-0.003, 0., WHITE_DIP, 0.], 0.00005);
        let mut trace = Samples {
            rate: OBSERVE,
            data: vec![],
        };
        bare.advance(&mut u, 0.125, None, |_| (-0.003, 0.), Some(&mut trace))
            .unwrap();
        let last = Return {
            start: 0.94,
            samples: trace.data.iter().map(|(v, _)| (v[2], v[3])).collect(),
            off: 0,
        };
        let cold = rehearse(m, (0., 0.), a.aim).unwrap();
        let (speed, rest) = last.intercept(m, a, cold).unwrap();
        assert!(rest.0 > 0. && rest.0 <= REPEAT && rest.1 < 0.);
        let blow = attack(m, rest, speed, None).unwrap();
        assert!((blow.u[3] * RATIO - a.aim).abs() < 0.001);
        assert!((rest.0 - last.at(a.when - blow.t).0).abs() < 0.00002);
        assert!(last.intercept(m, Intent { when: 0.95, ..a }, cold).is_err());
        assert_eq!(damper_lift(0.002), 0.);
        assert!((damper_lift(0.006) - 0.5).abs() < 1e-12);
        assert_eq!(damper_lift(0.014), 1.);
    }
}
