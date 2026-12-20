//! Reduced digit on a spring-loaded touchpiece. SI units. No score,
//! pitches, microphone, or acoustic feedback enter this controller.
use fs_control::actuators::muscle::MuscleDynParams;
#[path = "../../crates/fs-jet-column-live/src/actuation.rs"]
pub mod actuation;
use actuation::{LeverState, PaddedLever, Tendon, TravelLimits};

const DT: f64 = 0.00025;
const THROW: f64 = 0.003;
const GAP: f64 = 0.0003;

#[derive(Clone, Copy)]
struct Digit {
    // Normal displacement is J q for concerted flexion q (rad).
    lever: PaddedLever,
    state: LeverState,
    flexor: Tendon,
    extensor: Tendon,
    recruitment: f64,
    flex: f64,
    extend: f64,
}

impl Digit {
    fn new(scale: f64, thumb: bool, recruitment: f64, spring: f64) -> Self {
        // Linearise about a curved hand. Project the three hinges onto
        // one flexion synergy. The thumb has two moving links here.
        // Pollard & Gilbert, figs 8–9, index geometry and FDP/EDC arms.
        let ratio = if thumb {
            [1., 0.6, 0.]
        } else {
            [1., 0.55, 0.35]
        };
        let mut jacobian = 0.;
        let mut inertia = 0.;
        let mut flexor = 0.;
        let mut extensor = 0.;
        let mut angle = 0.;
        let mut rate = 0.;
        let (mut x, mut y) = (0., 0.);
        for i in 0..if thumb { 2 } else { 3 } {
            let link = scale * [0.047, 0.0257, 0.0224][i];
            let mass = scale.powi(3) * [0.015, 0.007, 0.005][i];
            angle += [0.16_f64, 0.46, 0.3][i];
            rate += ratio[i];
            let dx = link * rate * angle.cos();
            let dy = link * rate * angle.sin();
            // Segment COM motion plus rotation about its own centroid.
            inertia += mass
                * ((x + dx / 2.).powi(2) + (y + dy / 2.).powi(2) + (link * rate).powi(2) / 12.);
            x += dx;
            y += dy;
            jacobian += dx;
            flexor += scale * ratio[i] * [0.0111, 0.0079, 0.0041][i];
            extensor += scale * ratio[i] * [0.0086, 0.0026, 0.0019][i];
        }
        let excursion = if thumb { 0.0039 } else { 0.0032 };
        Self {
            lever: PaddedLever {
                inertia_kg_m2: inertia,
                jacobian_m_rad: jacobian,
                gap_m: GAP,
                travel_m: THROW,
                slider_kg: 0.004,
                preload_n: spring,
                spring_rise_fraction: 0.5,
                drag_n_s_m: 0.22,
                relaxation_s: 0.006,
                relaxed_n_m: 220.,
                transient_n_m: 420.,
                cubic_n_m3: 1.2e8,
            },
            state: LeverState::default(),
            flexor: Tendon {
                arm_m: flexor,
                stiffness_n_m: 24000.,
                prestretch_m: 0.0001,
                excursion_m: excursion,
            },
            extensor: Tendon {
                arm_m: -extensor,
                stiffness_n_m: 18000.,
                prestretch_m: 0.00018,
                excursion_m: 0.0035,
            },
            recruitment,
            flex: 0.,
            extend: 0.,
        }
    }

    fn advance(&mut self, down: bool) {
        let muscle = MuscleDynParams {
            tau_act_s: self.recruitment,
            tau_deact_s: 0.016,
            ..MuscleDynParams::default()
        };
        for _ in 0..4 {
            // Antagonist recruitment unloads the fingertip on release.
            // The two series tendons can pull but cannot push.
            let flex = if down { 0.35 } else { 0. };
            let extend = if down { 0. } else { (self.flex * 3.).min(1.) };
            self.flex += DT * muscle.activation_rate(flex, self.flex);
            self.extend += DT * muscle.activation_rate(extend, self.extend);
            let q = self.state.angle_rad;
            let ligament = q * (0.12 + 15. * q * q);
            let torque = self.flexor.torque_nm(q, self.flex)
                + self.extensor.torque_nm(q, self.extend)
                - ligament
                - 4.5 * self.lever.jacobian_m_rad.powi(2) * self.state.speed_rad_s;
            self.lever.advance(&mut self.state, torque, DT);
        }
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
struct Lips {
    position: [f64; 4],
    velocity: [f64; 4],
}

impl Lips {
    fn track(&mut self, u: &mut [f64; 21]) {
        for j in 0..4 {
            let scale = [1., 0.5, 0.5, 1.][j];
            let speed: f64 = [0.32, 0.065, 0.20, 0.075][j];
            let dv = [0.060, 0.012, 0.038, 0.015][j];
            let x = &mut self.position[j];
            let v = &mut self.velocity[j];
            TravelLimits {
                lower_m: [0.001, 0.0001, 0.0005, -0.0008][j],
                upper_m: [0.009874, 0.0018, 0.008, 0.001][j],
                speed_m_s: speed,
                speed_increment_m_s: dv,
            }
            .track(x, v, scale * u[1 + j], 1000.);
            u[j + 1] = *x / scale;
        }
    }
}

pub struct Player {
    digits: [Digit; 10],
    lips: Lips,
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
        held(10),
        held(11),
        !held(12),
        held(4) && !held(5) && !held(9),
    ]
}

impl Player {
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
            let (scale, tau, preload) = ACTION[i];
            let mut d = Digit::new(scale, i == 1 || i == 9, tau, preload);
            for _ in 0..300 {
                d.advance(down[i]);
            }
            d
        });
        Self {
            digits,
            lips: Lips {
                position: [u[1], 0.5 * u[2], 0.5 * u[3], u[4]],
                velocity: [0.; 4],
            },
        }
    }

    pub fn step(&mut self, u: &mut [f64; 21], down: [bool; 10]) -> bool {
        self.lips.track(u);
        let mut motion = false;
        let mut keys = [0.; 10];
        for (i, d) in self.digits.iter_mut().enumerate() {
            d.advance(down[i]);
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
        let flat = middle.max(first).max(thumb.min(roll));
        let lower_g = (1. - ring.max(second)).max(pinky);
        let sharp = first.max(second).max(third);
        u[5..].copy_from_slice(&[
            0.,
            0.,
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
            foot,
            1.,
            1.,
            1.,
        ]);
        motion
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g3_tendon_and_spring_change_the_stroke() {
        let (scale, tau, preload) = ACTION[0];
        let mut normal = Digit::new(scale, false, tau, preload);
        let mut stiff = normal;
        stiff.lever.preload_n *= 3.;
        let mut unloaded = normal;
        unloaded.flexor.arm_m = 0.;
        for _ in 0..16 {
            normal.advance(true);
            stiff.advance(true);
            unloaded.advance(true);
        }
        assert!(normal.state.slider_m > stiff.state.slider_m && stiff.state.slider_m > 0.);
        assert_eq!(unloaded.state.slider_m, 0.);
        for _ in 0..150 {
            normal.advance(true);
        }
        assert_eq!(normal.state.slider_m, THROW);
        assert!(normal.state.relaxation_m > 0. && normal.state.contact_n > 1.5 * preload);
        for _ in 0..150 {
            normal.advance(false);
        }
        assert_eq!(normal.state.contact_n, 0.);
        assert_eq!(normal.state.slider_m, 0.);
    }

    #[test]
    fn g0_lips_brake_through_a_reversal_and_stop_at_the_edge() {
        let mut lips = Lips {
            position: [0.006, 0.0005, 0.002, 0.],
            velocity: [0.; 4],
        };
        for t in 0..80 {
            let mut u = [0.; 21];
            u[1..5].copy_from_slice(&[if t < 6 { 0.001 } else { 0.012 }, 0.001, 0.004, 0.]);
            let before = lips.velocity[0];
            lips.track(&mut u);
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
