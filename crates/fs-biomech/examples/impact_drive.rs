//! Prepare a hand tool, a bare finger or a foot-operated striker for impact.
//! A reflex hammer, a touch panel and a pedal punch need the same boundary
//! data. Stop at launch. The receiving surface owns the collision and sound.
//!
//! Run with `cargo run --release --manifest-path crates/fs-biomech/Cargo.toml
//! --example impact_drive`. The output table lets a live client interpolate
//! a prepared movement without solving the approach on the audio thread.
//! All dimensions SI. The motor commands, posture, support offsets, wrist
//! inertia and transmission are study assumptions, not individual measurements.
#![deny(unsafe_code)]
use fs_biomech::{
    flexion::{Axis, FreeTip},
    limb::STUDY_ARM,
    normal_press::{FOREFOOT, Forces, Lever, Mechanism, Stop},
    press::{Finger, HAND_MM, Mechanics, Motion, grasp::Handle},
    rocker::{Pivot, Rocker},
};

const MS: f64 = 0.001;
const DURATION: usize = 52;
const STEP: usize = 4;
// A longer backswing can let a light rod accelerate past the usual
// launch point. Keep the same effort, grip, joint limits and inertia.
const LONG_SWING: usize = DURATION + 3 * STEP;
const AXES: [Axis; 5] = [
    Axis::THUMB,
    Axis::INDEX,
    Axis::MIDDLE,
    Axis::RING,
    Axis::LITTLE,
];

#[derive(Default, Clone, Copy)]
struct Sample {
    travel: f64,         // m to date, positive towards the work
    speed: f64,          // m/s
    base: f64,           // m travelled by the arm, or by the foot at the ball
    load: f64,           // N on the opposing support
    motion: [f64; 5],    // thumb first. Pad indentation or free curl, m
    pull: [[f64; 4]; 5], // tensile effort in N, thumb first
    // Index and ring speeds in m/s on a three-pad approach.
    flank_speed: [f64; 2],
}

// A sweep starts from rest on a guide in the arm plane. Recompute
// transmission as the hand moves. 410 g hand plus the translating tool.
#[derive(Default)]
struct Sweep {
    x: f64,
    v: f64,
}

impl Sweep {
    fn advance(&mut self, effort: f64, load: f64) {
        let reach = STUDY_ARM
            .reach(0.110 + self.x, 0.296, 1.57, 0.41 + load)
            .unwrap();
        self.v = reach.drive(self.v, 2.6 * effort, 0., MS);
        self.x += self.v * MS;
    }
}

fn pad(d: usize) -> Mechanics {
    let finger =
        Finger::from_card(std::array::from_fn(|j| HAND_MM[d][j] * 0.001), None, d == 4).unwrap();
    let span = finger.length.iter().sum::<f64>();
    finger.mechanics(0.50 * span, 0.54 * span).unwrap()
}

// A slender tool turning about thumb and index. Reflected mass is
// specified at the striking end, as on the receiving contact card.
fn swing(effort: f64, arm: f64, mass: f64, reflected: f64, duration: usize) -> Vec<Sample> {
    let bar = Rocker {
        inertia_kg_m2: reflected * arm * arm,
        return_nm: 0.,
        drag_nm_s: 0.0016,
        limit_rad: 1.2,
    };
    let handle = Handle(std::array::from_fn(|i| {
        (pad(i), [-0.010, 0.012, 0.034, 0.056][i])
    }));
    let (mut digits, mut thumb, support) = (
        std::array::from_fn(|_| Motion::default()),
        Motion::default(),
        pad(4),
    );
    let (mut sweep, mut pivot) = (Sweep::default(), Pivot::default());
    let preload = [1.08, 0.20, 0.14, 0.065];
    let hold = handle.recruit(0., preload, 0.45);
    let goals = handle.recruit(0.45 * effort, preload, 0.45);
    let mut samples = Vec::new();
    for i in 0..=180 + duration {
        let bearing = handle.advance(&mut digits, if i <= 180 { hold } else { goals });
        let load = bearing.pads.iter().map(|p| p.force).sum();
        thumb.support(support, load, MS);
        if i < 180 {
            continue;
        }
        let t = i - 180;
        if t > 0 {
            sweep.advance(effort, mass);
            pivot.advance(bar, bearing.moment_nm, 0., MS);
        }
        if t % STEP == 0 {
            let [y, v] = pivot.at(arm);
            let joint = |d: usize| if d == 0 { &thumb } else { &digits[d - 1] };
            samples.push(Sample {
                travel: sweep.x + y,
                speed: sweep.v + v,
                base: sweep.x,
                load,
                motion: std::array::from_fn(|d| joint(d).y),
                pull: std::array::from_fn(|d| joint(d).tension),
                ..Sample::default()
            });
        }
    }
    samples
}

// Bare pad. The arm leads, followed by the wrist, then by the digits.
// Use a local tangent at the wrist. The last 24 ms carry the finger
// sweep. The first pad defines the approach coordinate. In a three-pad
// stroke the same command recruits three tendons, each on its own axis.
fn tap(effort: f64, pads: &[usize]) -> Vec<Sample> {
    let lead = pads[0];
    let (mut sweep, mut wrist) = (Sweep::default(), Pivot::default());
    let palm = Rocker {
        inertia_kg_m2: 0.0038,
        return_nm: 0.,
        drag_nm_s: 0.03,
        limit_rad: 0.6,
    };
    let mut digits = AXES.map(|_| FreeTip::at(0.));
    let mut s = Sample::default();
    let mut samples = vec![s];
    for i in 1..=DURATION {
        sweep.advance(effort, 0.);
        wrist.advance(palm, if i > 20 { effort * 1.15 } else { 0. }, 0., MS);
        for (d, tip) in digits.iter_mut().enumerate() {
            let (start, span) = if pads.contains(&d) {
                // Only the two-pad gesture staggers tendon recruitment.
                let delayed = pads.len() == 2 && d != lead;
                (if delayed { 30 } else { 28 }, 0.038)
            } else {
                (30 + d, 0.012)
            };
            for _ in 0..6 {
                let force = tip.step(
                    AXES[d],
                    MS / 6.,
                    i > start,
                    [0., effort * span],
                    [0.; 2],
                    [-0.04, 0.04],
                );
                s.pull[d] = [force.flexor_n, 0., force.extensor_n, 0.];
            }
            s.motion[d] = tip.x;
        }
        let [y, v] = wrist.at(if lead == 0 { 0.09 } else { 0.16 });
        s.base = sweep.x;
        s.travel = sweep.x + y + digits[lead].x;
        s.speed = sweep.v + v + digits[lead].v;
        s.flank_speed = [1, 3].map(|d| sweep.v + v + digits[d].v);
        if i % STEP == 0 {
            samples.push(s);
        }
    }
    samples
}

fn treadle(arm: f64) -> Mechanism {
    let stop = Stop::linear(18000., 0.4, 0.);
    Mechanism {
        limb: FOREFOOT,
        lever: Lever {
            arm,
            mass_kg: 0.120,
            travel_m: 0.125,
            upper: stop,
            lower: stop,
            spring_n_m: 33.,
            resistance_n: 0.,
            bearing_ns_m: 0.12,
        },
        cable: |x, v, k, b| if x > 0. { (k * x + b * v).max(0.) } else { 0. },
    }
}

fn sole(u: [f64; 4], f: Forces) -> Sample {
    let mut pull = [[0.; 4]; 5];
    pull[0] = [f.flexor, 0., f.extensor, 0.];
    Sample {
        travel: u[2],
        speed: u[3],
        base: u[0],
        load: f.patch.force,
        motion: [f.patch.skin_m, f.patch.pulp_m, 0., 0., 0.],
        pull,
        ..Sample::default()
    }
}

// A stationary clamp with direct transmission. Given the rod load and
// the corresponding board position, find the metatarsal indentation,
// then the tendon excursion balancing the contact and passive tissue.
// The short board stroke (9 mm at 120 N) is a posture assumption.
fn hold(effort: f64) -> Vec<Sample> {
    let rig = treadle(1.);
    let load = effort * 120.;
    let q = effort * 0.009;
    let mut u = [q, 0., q, 0.];
    let mut lo = q;
    let mut hi = q + 0.010;
    for _ in 0..48 {
        u[0] = lo.midpoint(hi);
        if rig.forces(&u, (u[0], 0.)).patch.force < load {
            lo = u[0];
        } else {
            hi = u[0];
        }
    }
    lo = u[0] - 0.015;
    hi = u[0] + 0.015;
    for _ in 0..48 {
        let target = lo.midpoint(hi);
        if rig.forces(&u, (target, 0.)).bone_n < 0. {
            lo = target;
        } else {
            hi = target;
        }
    }
    let f = rig.forces(&u, (lo, 0.));
    assert!((f.patch.force - load).abs() < 1e-7 && f.bone_n.abs() < 1e-7);
    vec![sole(u, f)]
}

// A treadle actuates a 120 g punch, moving four times the forefoot
// displacement. Resolve separation, skin, pulp and the return spring.
fn tread(effort: f64) -> Vec<Sample> {
    let rig = treadle(0.25);
    let mut u = [0.; 4];
    let mut samples = vec![Sample::default()];
    let dt = MS / 12.;
    // Begin the push 36 ms before launch. One full command moves the
    // ball of the foot through one board stroke. The tissue compliance
    // and the inertia of the punch determine how far it actually goes.
    let push_ms = 36;
    let start = (DURATION - push_ms) * 12;
    let stroke = rig.lever.arm * rig.lever.travel_m;
    for i in 1..=DURATION * 12 {
        let v = if i <= start {
            0.
        } else {
            effort * stroke / (push_ms as f64 * MS)
        };
        let command = (v * i.saturating_sub(start) as f64 * dt, v);
        let f = rig.forces(&u, command);
        u[1] += dt * f.bone_n / rig.limb.mass_kg;
        u[3] += dt * f.lever_n / rig.lever.mass_kg;
        u[0] += dt * u[1];
        u[2] += dt * u[3];
        assert!(rig.limb.pad.admissible(u[0] - rig.lever.arm * u[2]));
        if i % (12 * STEP) == 0 {
            samples.push(sole(u, rig.forces(&u, command)));
        }
    }
    samples
}

type Trial = fn(f64) -> Vec<Sample>;
const TRIALS: [(&str, Trial); 7] = [
    ("rod", |e| {
        let duration = if e == 1. { LONG_SWING } else { DURATION };
        swing(e, 0.275, 0.042, 0.00730108512, duration)
    }),
    ("covered", |e| swing(e, 0.255, 0.049, 0.015, DURATION)),
    ("finger", |e| tap(e, &[1])),
    ("pair", |e| tap(e, &[2, 1])),
    ("thumb", |e| tap(e, &[0])),
    ("pedal", tread),
    ("triple", |e| tap(e, &[2, 1, 3])),
];
const EFFORT: [f64; 7] = [0., 0.08, 0.2, 0.4, 0.6, 0.8, 1.];

fn main() {
    println!("{{\"stepMs\":{STEP},\"effort\":{EFFORT:?}");
    for (name, trial) in TRIALS.into_iter().chain([("hold", hold as Trial)]) {
        print!(",\"{name}\":[");
        for (i, e) in EFFORT.into_iter().enumerate() {
            print!("{}[", if i == 0 { "" } else { "," });
            for (j, s) in trial(e).into_iter().enumerate() {
                print!(
                    "{}[{:.3},{:.4},{:.3},{:.3}",
                    if j == 0 { "" } else { "," },
                    s.travel * 1000.,
                    s.speed,
                    s.base * 1000.,
                    s.load
                );
                for x in s.motion {
                    print!(",{:.3}", x * 1000.);
                }
                for x in s.pull.into_iter().flatten() {
                    print!(",{x:.2}");
                }
                if name == "triple" {
                    for speed in s.flank_speed {
                        print!(",{speed:.4}");
                    }
                }
                println!("]");
            }
            print!("]");
        }
        println!("]");
    }
    println!("}}");
}

#[test]
fn g3_three_pads_share_the_wrist_but_recruit_separate_digits() {
    let paired = *tap(0.8, &[2, 1]).last().unwrap();
    let three = *tap(0.8, &[2, 1, 3]).last().unwrap();
    let index = *tap(0.8, &[1]).last().unwrap();
    let ring = *tap(0.8, &[3]).last().unwrap();
    assert_eq!(three.speed, paired.speed);
    assert_eq!(three.flank_speed, [index.speed, ring.speed]);
    assert_ne!(three.flank_speed[0], three.flank_speed[1]);
    assert!(three.motion[3] > paired.motion[3]);
}

#[test]
fn g1_punch_is_at_rest_without_tendon_excursion() {
    for s in tread(0.) {
        assert!(s.travel.abs() < 1e-14 && s.speed.abs() < 1e-12 && s.load.abs() < 1e-10);
    }
}

#[test]
fn the_board_and_forefoot_share_one_bearing() {
    for e in EFFORT {
        for s in tread(e) {
            let indentation = (s.base - 0.25 * s.travel).max(0.);
            assert!((s.motion[0] + s.motion[1] - indentation).abs() < 1e-9);
            assert!((0. ..0.125).contains(&s.travel));
            assert!(s.load >= 0.);
            if indentation == 0. {
                assert_eq!(s.load, 0.);
            }
        }
    }
}

#[test]
fn a_clamp_under_load_requires_more_plantar_tension() {
    let low = hold(0.2)[0];
    let high = hold(1.)[0];
    assert!((high.load / low.load - 5.).abs() < 1e-8);
    assert!(high.pull[0][0] > low.pull[0][0]);
    assert!(high.motion[1] > low.motion[1]);
    assert!(high.motion[0] + high.motion[1] < 0.011);
}

#[test]
fn stronger_commands_and_a_lighter_tool_give_greater_launch_speed() {
    for (name, trial) in TRIALS {
        let mut v = -1.;
        for e in EFFORT {
            let samples = trial(e);
            let s = samples[DURATION / STEP];
            let long = name == "rod" && e == 1.;
            let duration = if long { LONG_SWING } else { DURATION };
            assert_eq!(samples.len(), 1 + duration / STEP);
            for pair in samples[DURATION / STEP..].windows(2) {
                assert!(pair[1].speed > pair[0].speed && pair[1].speed.is_finite());
                assert!(pair[1].travel > pair[0].travel);
            }
            assert!(
                s.speed > v && s.speed.is_finite(),
                "{name} {e}: {} after {v}",
                s.speed
            );
            v = s.speed;
        }
    }
    let heavy = swing(0.5, 0.25, 0.04, 0.02, DURATION);
    let light = swing(0.5, 0.25, 0.04, 0.01, DURATION);
    assert!(light.last().unwrap().speed > heavy.last().unwrap().speed);
}
