//! Reduced digit on a spring-loaded touchpiece. SI units. No score,
//! pitches, microphone, or acoustic feedback enter this controller.
use fs_biomech::flexion::{Opening, Press, TravelLimits};
use fs_biomech::respiration::OralMotion;
use fs_control::actuators::muscle::MuscleDynParams;

const DT: f64 = 0.00025;
const THROW: f64 = 0.003;
const GAP: f64 = 0.0003;

/// Identical knot order for the native performance and live keyboard.
pub fn airways(m: OralMotion) -> [f64; 16] {
    [
        m.upstream_pa,
        m.outlet_pa,
        m.gap_m,
        m.blade_m,
        m.contact_n,
        m.jaw_rad,
        m.intake_m3_s,
        m.outflow_m3_s,
        m.reserve_m3,
        m.descent_m,
        m.left_m3,
        m.right_m3,
        m.airway_m2,
        m.corners_m2,
        m.upper_inward_m,
        m.lower_inward_m,
    ]
}

fn digit(i: usize) -> Press {
    let (scale, _, preload) = ACTION[i];
    Press::new(scale, i == 1 || i == 9, preload, GAP, THROW, 0.004)
}

fn stroke(d: &mut Press, i: usize, down: bool) {
    let muscle = MuscleDynParams {
        tau_act_s: ACTION[i].1,
        tau_deact_s: 0.016,
        ..MuscleDynParams::default()
    };
    for _ in 0..4 {
        // Antagonist recruitment unloads the fingertip on release.
        let drive = if down {
            [0.35, 0.]
        } else {
            [0., (d.flex * 3.).min(1.)]
        };
        d.advance(drive, DT, |target, level| {
            muscle.activation_rate(target, level)
        });
    }
}

// Scale relative to the index, activation time (s), spring preload (N).
// The last two are fitted jointly to the effective 30–70% press and
// release in Almeida et al. (2009), Table I, not to audio. Left little
// finger uses the right little finger proxy. Last axis is thumb roll.
const ACTION: [(f64, f64, f64); 10] = [
    (1., 0.0198159, 0.0577133),
    (0.92, 0.0146499, 0.1440494),
    (1.1, 0.0282349, 0.0524509),
    (1.03, 0.0319272, 0.0344553),
    (0.8, 0.0185493, 0.0812241),
    (1., 0.0195229, 0.0595975),
    (1.1, 0.0149370, 0.0614706),
    (1.03, 0.0130308, 0.0533572),
    (0.8, 0.0185493, 0.0812241),
    (0.92, 0.0146499, 0.1440494),
];

// Axial reach, half-height, half-width and centre. A player can
// anticipate a smooth trajectory. Limit the corrective impulse and
// velocity at each 1 ms knot, including braking before a reversal.
fn shape(lips: &mut Opening, u: &mut [f64; 21]) {
    let bounds = std::array::from_fn(|j| TravelLimits {
        lower_m: [0.001, 0.0001, 0.0005, -0.0008][j],
        upper_m: [0.009874, 0.0018, 0.008, 0.001][j],
        speed_m_s: [0.32, 0.065, 0.20, 0.075][j],
        speed_increment_m_s: [0.060, 0.012, 0.038, 0.015][j],
    });
    lips.track([u[1], 0.5 * u[2], 0.5 * u[3], u[4]], &bounds, 1000.);
    let [reach, h, w, offset] = lips.position;
    u[1..5].copy_from_slice(&[reach, 2. * h, 2. * w, offset]);
}

pub struct Player {
    digits: [Press; 10],
    lips: Opening,
    // Lateral position (m) and velocity (m/s) of the last three fingers.
    slides: [[f64; 2]; 3],
}

// Distance between adjacent touchpieces. The middle and ring fingers
// can reach the two trill levers. The little finger moves along the
// foot rollers. The last stop is the short lever above the low keys.
const SPACING: [f64; 3] = [0.014, 0.014, 0.010];

fn buttons(u: &[f64; 21]) -> [u8; 3] {
    let p = &u[5..];
    let foot = match (p[13] < 0.5, p[14] < 0.5, p[15] < 0.5) {
        (true, true, true) => 3,
        (true, true, false) => 2,
        (true, false, _) => 1,
        (false, _, true) => 4,
        _ => 0,
    };
    [u8::from(p[1] >= 0.5), u8::from(p[0] >= 0.5), foot]
}

pub fn commands(u: &[f64; 21]) -> [bool; 10] {
    let p = &u[5..];
    let held = |i: usize| p[i] < 0.5;
    [
        held(2),
        held(3),
        held(5),
        held(6),
        held(6) && !held(7),
        held(9),
        held(10) || !held(1),
        held(11) || !held(0),
        !held(12) || held(13) || held(15),
        held(4) && !held(5) && !held(9),
    ]
}

impl Player {
    /// Travel in touchpiece spacings, including a crossing in progress.
    pub fn travel(&self) -> [f32; 3] {
        std::array::from_fn(|i| (self.slides[i][0] / SPACING[i]) as f32)
    }

    // Ten axes in ACTION order, including thumb roll. The unloaded
    // surface of the fingertip can move beyond the slider (compression)
    // or above it (separation). Force is the last applied reaction.
    pub fn posture(&self) -> [f32; 50] {
        let mut frame = [0.; 50];
        for (dst, d) in frame.chunks_exact_mut(5).zip(&self.digits) {
            let q = d.state.angle_rad;
            dst.copy_from_slice(&[
                (d.lever.jacobian_m_rad * q - d.lever.gap_m) as f32,
                d.state.slider_m as f32,
                d.state.contact_n as f32,
                d.flexor.tension_n(q, d.flex) as f32,
                d.ligament_nm() as f32,
            ]);
        }
        frame
    }

    // Forces at the finger pads in newtons, in playing order. Both
    // axes of the left thumb act through the same pad.
    #[allow(dead_code)] // Exported by the browser binding only.
    pub fn loads(&self) -> [f32; 9] {
        let order = [1, 0, 2, 3, 4, 5, 6, 7, 8];
        let mut loads = order.map(|i| self.digits[i].state.contact_n as f32);
        loads[0] += self.digits[9].state.contact_n as f32;
        loads
    }

    pub fn new(u: &[f64; 21]) -> Self {
        // Prepare the initial pose before the clock starts.
        let down = commands(u);
        let digits = std::array::from_fn(|i| {
            let mut d = digit(i);
            for _ in 0..300 {
                stroke(&mut d, i, down[i]);
            }
            d
        });
        let selected = buttons(u);
        Self {
            digits,
            slides: std::array::from_fn(|i| [f64::from(selected[i]) * SPACING[i], 0.]),
            lips: Opening {
                position: [u[1], 0.5 * u[2], 0.5 * u[3], u[4]],
                velocity: [0.; 4],
            },
        }
    }

    pub fn step(&mut self, u: &mut [f64; 21], mut down: [bool; 10]) -> bool {
        shape(&mut self.lips, u);
        let mut motion = false;
        for (j, stop) in buttons(u).into_iter().enumerate() {
            let [x, speed] = &mut self.slides[j];
            let target = f64::from(stop) * SPACING[j];
            if (*x - target).abs() < 1e-12 && speed.abs() < 1e-9 {
                continue;
            }
            // Unload the old lever before changing contact. Use the
            // same tendon, joint and pad on the far side of the gap.
            motion = true;
            down[6 + j] = false;
            let state = &self.digits[6 + j].state;
            if state.contact_n == 0. && state.slider_m == 0. {
                TravelLimits {
                    lower_m: 0.,
                    upper_m: SPACING[j] * if j == 2 { 4. } else { 1. },
                    speed_m_s: 1.,
                    speed_increment_m_s: 0.12,
                }
                .track(x, speed, target, 1000.);
            }
        }
        let mut keys = [0.; 10];
        for (i, d) in self.digits.iter_mut().enumerate() {
            stroke(d, i, down[i]);
            keys[i] = d.state.slider_m / THROW;
            motion |= keys[i] != f64::from(down[i]);
        }
        // A normally open cup seats under the most depressed of its
        // drivers. The G# and D# levers open when depressed. The split
        // E mechanism can seat the lower G even with the upper G open.
        let [
            index,
            thumb,
            middle,
            ring,
            pinky,
            first,
            second,
            third,
            foot,
            roll,
        ] = keys;
        let [d, ds, roller] = self.travel().map(|x| x.round() as u8);
        let (trill_d, second) = if d == 1 { (second, 0.) } else { (0., second) };
        let (trill_ds, third) = if ds == 1 { (third, 0.) } else { (0., third) };
        let flat = middle.max(first).max(thumb.min(roll));
        let lower_g = (1. - ring.max(second)).max(pinky);
        let sharp = first.max(second).max(third);
        let linked = |rank| {
            if roller >= rank && roller <= 3 {
                1. - foot
            } else {
                1.
            }
        };
        u[5..].copy_from_slice(&[
            trill_ds,
            trill_d,
            1. - index,
            1. - thumb,
            1. - flat,
            1. - middle,
            1. - ring,
            lower_g,
            1. - sharp,
            1. - first,
            1. - second,
            1. - third,
            if roller == 0 { foot } else { 0. },
            linked(1),
            linked(2),
            if roller >= 3 { 1. - foot } else { 1. },
        ]);
        motion
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g3_tendon_and_spring_change_the_stroke() {
        let preload = ACTION[0].2;
        let mut normal = digit(0);
        let mut stiff = normal;
        stiff.lever.preload_n *= 3.;
        let mut unloaded = normal;
        unloaded.flexor.arm_m = 0.;
        for _ in 0..16 {
            stroke(&mut normal, 0, true);
            stroke(&mut stiff, 0, true);
            stroke(&mut unloaded, 0, true);
        }
        assert!(normal.state.slider_m > stiff.state.slider_m && stiff.state.slider_m > 0.);
        assert_eq!(unloaded.state.slider_m, 0.);
        for _ in 0..150 {
            stroke(&mut normal, 0, true);
        }
        assert_eq!(normal.state.slider_m, THROW);
        assert!(normal.state.relaxation_m > 0. && normal.state.contact_n > 1.5 * preload);
        for _ in 0..150 {
            stroke(&mut normal, 0, false);
        }
        assert_eq!(normal.state.contact_n, 0.);
        assert_eq!(normal.state.slider_m, 0.);
    }

    #[test]
    fn g3_cross_the_rollers_without_dragging_one_press_into_another() {
        let mut pose = [0.; 21];
        pose[1..5].copy_from_slice(&[0.005, 0.001, 0.006, 0.0001]);
        pose[17..].fill(1.);
        let mut player = Player::new(&pose);
        let mut old = player.travel()[2];
        for (goal, row) in [
            (3., [0., 0., 0., 0.]),
            (1., [0., 0., 1., 1.]),
            (2., [0., 0., 0., 1.]),
            (4., [0., 1., 1., 0.]),
            (0., [1.; 4]),
        ] {
            pose[17..].copy_from_slice(&row);
            let mut actual = pose;
            let mut crossed = false;
            for _ in 0..140 {
                actual = pose;
                player.step(&mut actual, commands(&pose));
                let x = player.travel()[2];
                if x != old {
                    assert!((x - old).abs() <= 0.100_001);
                    assert_eq!(player.loads()[8], 0.);
                    assert_eq!(actual[17..], [0., 1., 1., 1.]);
                    crossed = true;
                }
                old = x;
            }
            assert!(crossed && player.loads()[8] > 0.);
            assert_eq!(old, goal);
            assert_eq!(actual[17..], row);
        }
    }

    #[test]
    fn g0_lips_brake_through_a_reversal_and_stop_at_the_edge() {
        let mut lips = Opening {
            position: [0.006, 0.0005, 0.002, 0.],
            velocity: [0.; 4],
        };
        for t in 0..80 {
            let mut u = [0.; 21];
            u[1..5].copy_from_slice(&[if t < 6 { 0.001 } else { 0.012 }, 0.001, 0.004, 0.]);
            let before = lips.velocity[0];
            shape(&mut lips, &mut u);
            assert!((lips.velocity[0] - before).abs() <= 0.060001);
            assert!(lips.velocity[0].abs() <= 0.32);
            assert!((0.001..=0.009874000001).contains(&u[1]));
            if t == 6 {
                assert!(lips.velocity[0] < 0.);
            }
        }
        assert!((lips.position[0] - 0.009874).abs() < 1e-12);
    }
}
