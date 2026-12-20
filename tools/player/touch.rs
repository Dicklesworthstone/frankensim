//! Reduced digit on a spring-loaded touchpiece. SI units. No score,
//! pitches, microphone, or acoustic feedback enter this controller.
use fs_control::actuators::muscle::MuscleDynParams;

const DT: f64 = 0.00025;
const THROW: f64 = 0.003;
const GAP: f64 = 0.0003;

#[derive(Clone, Copy)]
struct Digit {
    // Normal displacement is J q for concerted flexion q (rad).
    jacobian: f64,
    inertia: f64,
    flexor: f64,
    extensor: f64,
    recruitment: f64,
    excursion: f64,
    spring: f64,
    q: f64,
    omega: f64,
    flex: f64,
    extend: f64,
    pulp: f64,
    contact: f64,
    key: f64,
    speed: f64,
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
            jacobian,
            inertia,
            flexor,
            extensor,
            recruitment,
            excursion,
            spring,
            q: 0.,
            omega: 0.,
            flex: 0.,
            extend: 0.,
            pulp: 0.,
            contact: 0.,
            key: 0.,
            speed: 0.,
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
            let f = 24000. * (0.0001 + self.excursion * self.flex - self.flexor * self.q).max(0.);
            let e = 18000. * (0.00018 + 0.0035 * self.extend + self.extensor * self.q).max(0.);
            let ligament = self.q * (0.12 + 15. * self.q * self.q);
            let torque = self.flexor * f
                - self.extensor * e
                - ligament
                - 4.5 * self.jacobian.powi(2) * self.omega;

            // Compliant pulp with a relaxing branch under a progressively
            // tightening skin envelope. Release carries no adhesive load.
            let depth = (self.jacobian * self.q - GAP - self.key).max(0.);
            self.pulp += DT * (depth - self.pulp) / 0.006;
            let fat = 220. * depth + 420. * (depth - self.pulp);
            let skin = 1.2e8 * depth.powi(3);
            self.contact = (fat + skin).max(0.);
            self.omega += DT * (torque - self.jacobian * self.contact) / self.inertia;
            self.q += DT * self.omega;

            // Spring preload, viscous pivot loss, two inelastic stops.
            let restoring = self.spring * (1. + 0.5 * self.key / THROW);
            self.speed += DT * (self.contact - restoring - 0.22 * self.speed) / 0.004;
            self.key += DT * self.speed;
            if self.key <= 0. || self.key >= THROW {
                self.key = self.key.clamp(0., THROW);
                self.speed = 0.;
            }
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
            let d = (scale * u[1 + j] - *x) * 1000.;
            // The remaining distance must accommodate the sequence
            // v, v-dv, ... down to zero. Invert the triangular sum.
            let braking_speed = |distance: f64| {
                let steps = ((0.25 + 2. * distance / dv).sqrt() + 0.5).floor().max(1.);
                distance / steps + 0.5 * (steps - 1.) * dv
            };
            // Follow an attainable moving target without braking to
            // rest at each sample. Reserve room at the physical limits.
            let lo = [0.001, 0.0001, 0.0005, -0.0008][j];
            let hi = [0.009874, 0.0018, 0.008, 0.001][j];
            let goal = if (d - *v).abs() <= dv {
                d
            } else {
                braking_speed(d.abs()).copysign(d)
            };
            let limit = if goal > 0. { hi - *x } else { *x - lo };
            let safe = speed.min(braking_speed(1000. * limit.max(0.)));
            *v = goal.clamp(-safe, safe).clamp(*v - dv, *v + dv);
            *x += *v * 0.001;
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
        let mut loads = order.map(|i| self.digits[i].contact as f32);
        loads[0] += self.digits[9].contact as f32;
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
            keys[i] = d.key / THROW;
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
        stiff.spring *= 3.;
        let mut unloaded = normal;
        unloaded.flexor = 0.;
        for _ in 0..16 {
            normal.advance(true);
            stiff.advance(true);
            unloaded.advance(true);
        }
        assert!(normal.key > stiff.key && stiff.key > 0.);
        assert_eq!(unloaded.key, 0.);
        for _ in 0..150 {
            normal.advance(true);
        }
        assert_eq!(normal.key, THROW);
        assert!(normal.pulp > 0. && normal.contact > 1.5 * preload);
        for _ in 0..150 {
            normal.advance(false);
        }
        assert_eq!(normal.contact, 0.);
        assert_eq!(normal.key, 0.);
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
