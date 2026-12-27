//! Offline player for a grand action. The score supplies the target, this
//! rehearsal varies only the motor command and observes the released speed.
//! The piano gets the event the mechanism actually produced.
//!
//! cargo run --release -p fs-mbd --example concert_action -- PLAN_DIR NEW_DIR
//! SI, right-handed mirrored dispositions, gravity-referenced keys, 48 kHz
//! event clock, 2 kHz dense samples of the pre-flight mechanism.
//! Optional --loads writes loads.f32 for the keys only. Each motion
//! sample starts six consecutive 12 kHz triples of signed load in N
//! (front, balance, back, little-endian). Hold the last value through
//! a partial final interval. The pedal is supported separately.
//! --linear-stops retains the old uniform key stops for A/B comparison.
#![forbid(unsafe_code)]
#[path = "concert_action/contact.rs"]
mod contact;
#[path = "../../../data/instruments/descriptions/piano/action.rs"]
mod action;
use action::{ESCAPE, LIFT, PEDAL_DIP, RATIO, REPEAT, WHITE_DIP, approach, assemble, cable, posture, reflected_head};
#[cfg(test)]
use action::KEY;
use contact::{Motion, Samples, ease};
use fs_biomech::normal_press::{FOREFOOT, Lever, Limb, Mechanism, Stop};
use fs_time::adaptive::AdaptiveState;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

const CLOCK: f64 = 48_000.;
const OBSERVE: f64 = 2_000.;
type Failure = Box<dyn std::error::Error>;

// Steinway Spirio's one-third actuator Contact Point is the beginning
// of felt separation. Assume proportional trapwork, a sixth of a throw of
// free play and another sixth to clear the thickest wedges. LivePiano's
// control is normalized *pad unloading*, not normalized pedal displacement.
fn damper_lift(travel: f64) -> f64 {
    let x = (3. * travel / PEDAL_DIP - 0.5).clamp(0., 1.);
    x * x * (3. - 2. * x)
}

/// Commanded displacement and speed of the sole. Each arc is its start and
/// end, the depth as a share of the throw, and the seconds the foot spends
/// going down and up. Where one press begins before the last has been let go,
/// the foot turns round part of the way: the deeper command counts.
fn ankle(arcs: &[(f64, f64, f64, f64, f64)], t: f64) -> (f64, f64) {
    let index = arcs.partition_point(|&(_, b, ..)| b < t);
    arcs[index..]
        .iter()
        .take_while(|&&(a, ..)| a <= t)
        .map(|&(a, b, d, press, release)| {
            let depth = 0.005 + PEDAL_DIP * d;
            if t < b - release {
                ease(0., depth, t - a, press)
            } else {
                ease(depth, 0., t - (b - release), release)
            }
        })
        .fold(
            (0., 0.),
            |low, high| if high.0 > low.0 { high } else { low },
        )
}

#[derive(Clone, Copy, Debug)]
struct Intent {
    index: usize,
    key: u8,
    digit: usize,
    when: f64,
    lift: f64,
    /// Seconds of commanded withdrawal, independent of the dwell.
    retract: f64,
    /// Downward fingertip speed at first contact, independent of contraction.
    arrival_m_s: Option<f64>,
    aim: f64,
    hammer: f64,
    lateral: f64,
    depth: f64,
    /// Absolute sagittal inclinations from the shared palm solve.
    pitches: Option<[f64; 3]>,
    /// Rotation about the saddle-to-pad line at thumb opposition.
    opposition: f64,
    linear_stops: bool,
}

impl Intent {
    fn withdraw(self, hold: f64, elapsed: f64) -> (f64, f64) {
        ease(hold, -0.004, elapsed, self.retract)
    }

    fn assembly(self) -> Option<Mechanism> {
        let angle = self.pitches.unwrap_or_else(|| posture(self.digit, self.lateral));
        let limb = Limb::finger(self.digit, angle, self.opposition)?;
        assemble(limb, self.depth, self.hammer, (!self.linear_stops).then_some(self.key))
    }
}

/// A contraction until the jack escapes. The two normal inertias and
/// finite soft pad decide when that happens and how fast the hammer goes.
fn attack(
    m: Mechanism,
    (q, w): (f64, f64),
    speed: f64,
    arrival_m_s: Option<f64>,
    out: Option<&mut Samples>,
) -> Result<AdaptiveState, String> {
    let impact = arrival_m_s.unwrap_or_else(|| approach(speed));
    let initial = action::pickup(&m, q, w, impact);
    let pad = initial[0];
    let mut state = AdaptiveState::new(0., &initial, 0.00005);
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

fn rehearse(m: Mechanism, rest: (f64, f64), intent: Intent) -> Result<(f64, f64), String> {
    let aim = intent.aim;
    let (mut lo, mut hi) = (0.025, 2.5);
    let mut best = (f64::INFINITY, 0., 0.);
    for _ in 0..20 {
        let speed = 0.5 * (lo + hi);
        let s = attack(m, rest, speed, intent.arrival_m_s, None)?;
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
            let (speed, elapsed) = rehearse(m, rest, a)?;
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
    loads: Option<BufWriter<File>>,
    events: Vec<(u32, &'static str, u8, f64)>,
    returning: [Option<Return>; 88],
}

fn sample(s: f64) -> u32 {
    (s * CLOCK).round() as u32
}

impl Performance {
    fn open(out: &Path, loads: bool) -> Result<Self, Failure> {
        fs::create_dir(out)?;
        let mut log = BufWriter::new(File::create_new(out.join("action.csv"))?);
        writeln!(
            log,
            "index,key,digit,start,launch,end,motor_m_s,hammer_m_s,arm,jacobian,peak_n,peak_flex_n,peak_ext_n,work_j,hammer_j"
        )?;
        Ok(Self {
            log,
            motion: BufWriter::new(File::create_new(out.join("action.f32"))?),
            loads: if loads {
                Some(BufWriter::new(File::create_new(out.join("loads.f32"))?))
            } else {
                None
            },
            events: Vec::new(),
            returning: std::array::from_fn(|_| None),
        })
    }

    fn play(&mut self, a: Intent) -> Result<(), Failure> {
        let mut m = a.assembly().ok_or("invalid finger posture")?;
        let slot = (a.key - 21) as usize;
        let prior = self.returning[slot].take();
        let cold = rehearse(m, (0., 0.), a)?;
        let (motor, rest) = if let Some(last) = &prior {
            last.intercept(m, a, cold)?
        } else {
            (cold.0, (0., 0.))
        };
        // Denser observation of the same accepted trajectory, including
        // the brief impacts. Retain the 2 kHz return and event clock.
        let stride = if self.loads.is_some() { 6 } else { 1 };
        let mut trace = Samples {
            rate: OBSERVE * stride as f64,
            data: Vec::new(),
        };
        let mut state = attack(m, rest, motor, a.arrival_m_s, Some(&mut trace))?;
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
            // Keep the whole back-rail rebound available to a repeat.
            // Its next finger can arrive after the damper has seated.
            release + a.retract + 0.220,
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
                    a.withdraw(hold, t - release)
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
            samples: trace.data[tail * stride..]
                .iter()
                .step_by(stride)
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
        let stride = (trace.rate / OBSERVE) as usize;
        for (n, interval) in trace.data.chunks(stride).enumerate() {
            if key != 0 && let Some(out) = &mut self.loads {
                for j in 0..stride {
                    let forces = &interval[j.min(interval.len() - 1)].1;
                    let loads = m.lever.support_loads(forces, action::stop_arms(key))
                        .ok_or("invalid rail load")?;
                    for x in loads {
                        out.write_all(&(x as f32).to_le_bytes())?;
                    }
                }
            }
            let (u, f) = &interval[0];
            let at = sample(start + n as f64 / OBSERVE);
            let p = f.patch;
            let compression = u[0] - u[2] * m.lever.arm;
            if !p.force.is_finite()
                || !m.limb.pad.admissible(compression)
                || u.iter().any(|x| !x.is_finite())
            {
                return Err(format!("inadmissible pad or travel at {at}").into());
            }
            peak = peak.max(p.force);
            flex = flex.max(f.flexor);
            ext = ext.max(f.extensor);
            work += p.force * m.lever.arm * u[3] / OBSERVE;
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
        let end = sample(start + trace.data.len().div_ceil(stride) as f64 / OBSERVE);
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
            limb: FOREFOOT,
            cable,
            lever: Lever {
                arm: 1.,
                mass_kg: 0.26,
                travel_m: PEDAL_DIP,
                upper: Stop::linear(225_000., 4., 16.),
                lower: Stop::linear(225_000., 4., 0.),
                spring_n_m: 1300.,
                resistance_n: 1.5,
                bearing_ns_m: 5.,
            },
        };
        let mut moves = Vec::new();
        let (mut rising, mut end) = (0., 0.);
        for line in fs::read_to_string(path)?.lines().skip(1) {
            let f = line
                .split(',')
                .map(str::parse::<f64>)
                .collect::<Result<Vec<_>, _>>()?;
            // Start, end, depth, and the seconds spent going down and up.
            let [a, b, d, press, release] = f[..] else {
                return Err("expected a pedal arc".into());
            };
            // The next press may catch the foot on its way up.
            if !(rising..=610.).contains(&a)
                || !(end..=610.).contains(&b)
                || !(0.0..=1.).contains(&d)
                || !(0.03..=1.).contains(&press)
                || !(0.03..=1.).contains(&release)
                || b - a < press + release - 1e-9
            {
                return Err(format!("invalid pedal arc {a}–{b}").into());
            }
            moves.push((a, b, d, press, release));
            rising = b - release;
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
        let drive = |t: f64| ankle(&moves, t);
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
        if let Some(loads) = &mut self.loads {
            loads.flush()?;
        }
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
    let loads = args.iter().skip(2).any(|arg| arg == "--loads");
    let linear_stops = args.iter().skip(2).any(|arg| arg == "--linear-stops");
    if args.len() != 2 + usize::from(loads) + usize::from(linear_stops) {
        return Err("expected PLAN_DIR NEW_DIR [--loads] [--linear-stops]".into());
    }
    let input = Path::new(&args[0]);
    let out = Path::new(&args[1]);
    let mut perf = Performance::open(out, loads)?;
    for line in fs::read_to_string(input.join("intent.csv"))?
        .lines()
        .skip(1)
    {
        let f: Vec<_> = line.split(',').collect();
        if !(9..=15).contains(&f.len()) {
            return Err(
                "expected nine fields, optional three inclinations and opposition, optional withdrawal and fingertip speed".into(),
            );
        }
        let timed = match f.len() {
            10 | 11 => &f[9..],
            14 | 15 => &f[13..],
            _ => &f[f.len()..],
        };
        let a = Intent {
            index: f[0].parse()?,
            key: f[1].parse()?,
            digit: f[2].parse()?,
            when: f[3].parse()?,
            lift: f[4].parse()?,
            retract: timed.first().map(|s| s.parse()).transpose()?.unwrap_or(0.024),
            arrival_m_s: timed.get(1).map(|s| s.parse()).transpose()?,
            aim: f[5].parse()?,
            hammer: f[6].parse()?,
            lateral: f[7].parse()?,
            depth: f[8].parse()?,
            pitches: if f.len() >= 12 {
                Some([f[9].parse()?, f[10].parse()?, f[11].parse()?])
            } else {
                None
            },
            opposition: if f.len() >= 13 { f[12].parse()? } else { 0. },
            linear_stops,
        };
        if !(1..=5).contains(&a.digit)
            || !(21..=108).contains(&a.key)
            || !(0.1..=5.).contains(&a.aim)
            || !(0.0..=610.).contains(&a.when)
            || !(a.when..=610.).contains(&a.lift)
            || !(0.012..=0.096).contains(&a.retract)
            || a.arrival_m_s.is_some_and(|speed| !(0.0..=2.5).contains(&speed))
            || !(0.0..=0.145).contains(&a.depth)
            || !(0.0..=0.15).contains(&a.lateral.abs())
            || !(0.001..=0.05).contains(&a.hammer)
            || a.pitches.is_some_and(|v| v.iter().any(|p| !p.is_finite()))
            || !(0.0..=1.12).contains(&a.opposition)
            || (a.digit != 1 && a.opposition != 0.)
            || a.assembly().is_none()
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
            retract: 0.024,
            arrival_m_s: None,
            aim: 2.4,
            hammer: 0.0087,
            lateral: -0.03,
            depth: 0.026,
            pitches: Some([0.06, 0.95, 1.48]),
            opposition: 0.,
            linear_stops: false,
        }
    }

    #[test]
    fn g0_pad_series_pressure_and_contact_work() {
        let model = forefinger().assembly().unwrap();
        let p = model.limb.pad;
        assert_eq!(p.contact(-0.001, 1.).force, 0.);
        let mut last = 0.;
        for i in 1..=60 {
            let d = i as f64 * 0.0001;
            let r = p.contact(d, 0.);
            assert!((r.skin_m + r.pulp_m - d).abs() < 1e-12);
            let pressure = r.force / r.area_m2;
            for (s, h, modulus) in [
                (r.skin_m, p.layers[0].thickness_m, p.layers[0].modulus_pa),
                (r.pulp_m, p.layers[1].thickness_m, p.layers[1].modulus_pa),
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
    fn g3_pressing_and_striking_at_the_same_dynamic_change_contact_and_preparation() {
        let a = forefinger();
        let m = a.assembly().unwrap();
        let pressed = Intent { arrival_m_s: Some(0.), ..a };
        let struck = Intent { arrival_m_s: Some(0.748), ..a };
        let (drive, time) = rehearse(m, (0., 0.), pressed).unwrap();
        let same = attack(m, (0., 0.), drive, struck.arrival_m_s, None).unwrap();
        assert!((same.u[3] * RATIO - a.aim).abs() > 1e-4);
        let (second, elapsed) = rehearse(m, (0., 0.), struck).unwrap();
        let blow = attack(m, (0., 0.), second, struck.arrival_m_s, None).unwrap();
        assert!((blow.u[3] * RATIO - a.aim).abs() < 0.001);
        assert!((elapsed - time).abs() > 1e-6);
    }

    #[test]
    fn g3_same_command_different_tissues_change_the_blow() {
        let m = forefinger().assembly().unwrap();
        let (command, time) = rehearse(m, (0., 0.), forefinger()).unwrap();
        let fire = |mechanism| attack(mechanism, (0., 0.), command, None, None).unwrap();
        let a = fire(m);
        assert!((a.u[3] * RATIO - 2.4).abs() < 0.001);
        assert!((0.020_f64..0.095).contains(&time));
        assert!((a.u[2] - ESCAPE).abs() < 1e-8);
        for i in 0..4 {
            let mut b = m;
            match i {
                0 => b.limb.pad.layers[1].modulus_pa *= 1.7,
                1 => b.limb.pad.layers[0].modulus_pa *= 1.7,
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
    fn g3_guiding_the_return_delays_seating_even_for_the_same_hold() {
        let release = |retract| {
            let a = Intent { retract, ..forefinger() };
            let mut m = a.assembly().unwrap();
            m.lever.mass_kg = KEY;
            let hold = WHITE_DIP * m.lever.arm + 0.0021;
            let mut u = AdaptiveState::new(0., &[hold, 0., WHITE_DIP, 0.], 0.00005);
            let mut trace = Samples { rate: OBSERVE, data: Vec::new() };
            m.advance(&mut u, 0.16, None, |t| a.withdraw(hold, t - 0.035), Some(&mut trace)).unwrap();
            let contact = trace.data.iter().rposition(|(_, f)| f.patch.force > 0.).unwrap();
            let spoon = trace.data.iter().rposition(|(u, _)| u[2] >= LIFT).unwrap();
            (contact, spoon)
        };
        let free = release(0.016);
        let guided = release(0.090);
        assert!(guided.0 > free.0 && guided.1 > free.1);
    }

    #[test]
    fn g3_repetition_observes_the_return_and_refuses_an_unreset_jack() {
        let a = forefinger();
        let m = a.assembly().unwrap();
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
        let cold = rehearse(m, (0., 0.), a).unwrap();
        let (speed, rest) = last.intercept(m, a, cold).unwrap();
        assert!(rest.0 > 0. && rest.0 <= REPEAT && rest.1 < 0.);
        let blow = attack(m, rest, speed, a.arrival_m_s, None).unwrap();
        assert!((blow.u[3] * RATIO - a.aim).abs() < 0.001);
        assert!((rest.0 - last.at(a.when - blow.t).0).abs() < 0.00002);
        assert!(last.intercept(m, Intent { when: 0.95, ..a }, cold).is_err());
        assert_eq!(damper_lift(0.002), 0.);
        assert!((damper_lift(0.006) - 0.5).abs() < 1e-12);
        assert_eq!(damper_lift(0.014), 1.);
    }

    #[test]
    fn a_foot_caught_on_its_way_up_never_reaches_the_top() {
        let depth = 0.005 + PEDAL_DIP * 0.9;
        let alone = [(1., 2., 0.9, 0.2, 0.1)];
        assert_eq!(ankle(&alone, 0.99), (0., 0.));
        assert!((ankle(&alone, 1.1).0 - 0.5 * depth).abs() < 1e-12);
        assert_eq!(ankle(&alone, 1.5), (depth, 0.));
        assert!((ankle(&alone, 1.95).0 - 0.5 * depth).abs() < 1e-12);
        assert_eq!(ankle(&alone, 2.01), (0., 0.));
        // The next press starts as this one is let go.
        let caught = [alone[0], (1.9, 3., 0.9, 0.2, 0.1)];
        let lowest = (0..=200)
            .map(|i| ankle(&caught, 1.9 + 0.001 * f64::from(i)).0)
            .fold(depth, f64::min);
        assert!(lowest > 0.1 * depth && lowest < 0.5 * depth, "{lowest}");
        // Commanded speed is the slope of the commanded displacement.
        for t in [1.03, 1.17, 1.93, 1.99, 2.07, 2.95] {
            let slope = (ankle(&caught, t + 1e-6).0 - ankle(&caught, t - 1e-6).0) / 2e-6;
            assert!((slope - ankle(&caught, t).1).abs() < 1e-5, "{t}");
        }
    }
}
