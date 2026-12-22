//! A tendon-driven digit or forefoot on a lever, for a hand punch,
//! a telegraph key or a treadle. Project onto the normal of a known
//! grasp. The two masses can separate. The caller supplies the cable
//! law, integrator and motor command. All coordinates are SI.
use crate::press::HAND_MM;
use crate::pulp::{Layer, Layered};

/// Thumb to little finger. Three lengths to loaded pad (mm), proximal
/// radius (m), pad scale, root xyz (mm), yaw limits and idle yaw (deg),
/// flexion limit (deg) and distal coupling. Same table for reach and load.
pub const SHAPE: [[f64; 13]; 5] = include!("../../../data/anatomy/human/pressing_hand.json");
include!("../../../data/anatomy/human/normal_load.rs");

#[derive(Default, Clone, Copy, Debug)]
pub struct Patch {
    pub skin_m: f64,
    pub pulp_m: f64,
    pub area_m2: f64,
    pub force: f64,
}

impl Layered<2> {
    /// Closed-form inverse of the shared equal-pressure layer stack.
    /// Continue trial stages at 98.5% compression. Reject an accepted
    /// trajectory reaching this guard using `admissible`.
    pub fn contact(self, compression: f64, velocity: f64) -> Patch {
        if compression <= 0. {
            return Patch::default();
        }
        let [skin, fat] = self.layers;
        let h = self.thickness();
        let d = compression.min(h * 0.985);
        let a = h - d;
        let b = skin.thickness_m * fat.modulus_pa + fat.thickness_m * skin.modulus_pa
            - d * (skin.modulus_pa + fat.modulus_pa);
        let c = d * skin.modulus_pa * fat.modulus_pa;
        let root = (b * b + 4. * a * c).sqrt();
        let p = if b >= 0. {
            2. * c / (b + root)
        } else {
            (root - b) / (2. * a)
        };
        let area = self.area(d);
        Patch {
            skin_m: skin.thickness_m * p / (p + skin.modulus_pa),
            pulp_m: fat.thickness_m * p / (p + fat.modulus_pa),
            area_m2: area,
            force: area * p * (1. + self.rate_s_m * velocity).max(0.),
        }
    }

    pub fn admissible(self, compression: f64) -> bool {
        compression.is_finite() && compression < self.thickness() * 0.985
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Limb {
    pub pad: Layered<2>,
    pub mass_kg: f64,
    /// Tendon excursions per unit tip motion, both positive.
    pub flexion: f64,
    pub extension: f64,
    /// Normal-motion Jacobian in m/rad.
    pub jacobian: f64,
    pub ligament_nm_rad: f64,
    pub tendon_n_m: f64,
    pub tendon_ns_m: f64,
    pub cocontraction_n: f64,
}

impl Limb {
    /// Local three-link flexion about absolute link pitches. Opposition
    /// rolls the flexion plane about the saddle-to-pad axis. The posture
    /// changes the force transmission and inertia together.
    pub fn finger(digit: usize, angle: [f64; 3], opposition: f64) -> Option<Self> {
        let i = digit.checked_sub(1)?;
        let shape = SHAPE.get(i)?;
        let (synergy, arms) = if i == 0 {
            (THUMB_CLOSURE, THUMB_ARMS_MM)
        } else {
            let d = HAND_MM[i - 1];
            (CLOSURE, [d[3], d[4], d[5]])
        };
        let (mut length, mut rise) = (0., 0.);
        for j in 0..3 {
            length += shape[j] * angle[j].cos();
            rise += shape[j] * angle[j].sin();
        }
        let tilt = rise.atan2(length);
        let (mut angle_rate, mut normal, mut inward, mut inertia, mut excursion) =
            (0., 0., 0., 0., 0.);
        for j in 0..3 {
            let length = shape[j] * 0.001;
            angle_rate += synergy[j];
            let dx = length * angle_rate * angle[j].sin();
            let dz = length * angle_rate * angle[j].cos();
            // Bone and soft sleeve move as one link. Sum translational
            // and rotational kinetic forms about each link centre.
            let radius = shape[3] - j as f64 * TAPER_M;
            let mass = std::f64::consts::PI * radius * radius * length * SLEEVE_DENSITY_KG_M3;
            inertia += mass
                * ((normal + dz * 0.5).powi(2)
                    + (inward + dx * 0.5).powi(2)
                    + angle_rate * angle_rate * length * length / 12.);
            normal += dz;
            inward += dx;
            excursion += synergy[j] * arms[j] * 0.001;
        }
        let c = opposition.cos();
        normal = c * normal + (1. - c) * tilt.sin() * (normal * tilt.sin() - inward * tilt.cos());
        if !(0.008..=0.2).contains(&normal) {
            return None;
        }
        let scale = shape[4];
        let mut limb = HAND;
        limb.mass_kg += inertia / (normal * normal);
        limb.flexion = excursion / normal;
        limb.extension = EXTENSOR_RATIO * excursion / normal;
        limb.jacobian = normal;
        for layer in &mut limb.pad.layers {
            layer.thickness_m *= scale;
        }
        limb.pad.radius_m *= scale;
        limb.pad.max_area_m2 = limb.pad.max_area_m2 * scale * scale;
        Some(limb)
    }
}

/// Unilateral bumper for a treadle, punch or spring-loaded switch. The
/// spring is tabulated in compression, with linear velocity dependence
/// during contact. Shift its origin to the static equilibrium under load.
#[derive(Clone, Copy, Debug)]
pub struct Stop {
    preload_n: f64,
    coefficients: [f64; 3],
    rate_s_m: f64,
}

impl Stop {
    /// Linear law in the generalized coordinate of the lever.
    pub fn linear(stiffness_n_m: f64, rate_s_m: f64, preload_n: f64) -> Self {
        Self {
            preload_n,
            coefficients: [stiffness_n_m, 0., 0.],
            rate_s_m,
        }
    }

    /// Fit F(x) = ax³ + bx² + cx in N at the pad, x in m, multiplied
    /// by max(0, 1 + D dx/dt). Arm is positive pad travel per unit of
    /// reference travel. Reflect force by the transpose of the same map.
    /// Preload is referred to the reference point. Require positive
    /// tangent stiffness and solve for the initial compression once.
    pub fn cubic([a, b, c]: [f64; 3], d: f64, arm: f64, preload_n: f64) -> Option<Self> {
        if ![a, b, c, d, arm, preload_n].iter().all(|v| v.is_finite())
            || a <= 0.
            || arm <= 0.
            || preload_n < 0.
            || d < 0.
        {
            return None;
        }
        let min_slope = c - b * b / (3. * a);
        if !(min_slope > 0.) {
            return None;
        }
        let mut x = 0.;
        if preload_n > 0. {
            let mut hi = preload_n / (arm * min_slope);
            for _ in 0..56 {
                let mid = 0.5 * (x + hi);
                if arm * mid * (c + mid * (b + mid * a)) < preload_n {
                    x = mid;
                } else {
                    hi = mid;
                }
            }
        }
        let coefficients = [
            arm.powi(2) * (c + x * (2. * b + 3. * a * x)),
            arm.powi(3) * (b + 3. * a * x),
            arm.powi(4) * a,
        ];
        let rate_s_m = d * arm;
        (coefficients.iter().all(|v| v.is_finite()) && rate_s_m.is_finite()).then_some(Self {
            preload_n,
            coefficients,
            rate_s_m,
        })
    }

    /// Both inputs point into the pad, from the loaded rest position.
    fn force(self, delta_m: f64, speed_m_s: f64) -> f64 {
        let [c, b, a] = self.coefficients;
        let load = self.preload_n + delta_m * (c + delta_m * (b + a * delta_m));
        load.max(0.) * (1. + self.rate_s_m * speed_m_s).max(0.)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Lever {
    /// Contact displacement per unit reference displacement.
    pub arm: f64,
    pub mass_kg: f64,
    pub travel_m: f64,
    pub upper: Stop,
    pub lower: Stop,
    pub spring_n_m: f64,
    pub resistance_n: f64,
    pub bearing_ns_m: f64,
}

impl Lever {
    /// Magnitudes of the upper and lower reactions [N], referred to the
    /// same coordinate as the return load. The upper pad carries the
    /// preload at rest. Both contact areas vanish on separation, so the
    /// loss term must also vanish at first touch.
    pub fn stops(&self, q: f64, w: f64) -> (f64, f64) {
        (
            self.upper.force(-q, -w),
            self.lower.force(q - self.travel_m, w),
        )
    }

    /// Increments of downward load [N] on the frame at the front stop,
    /// pivot and rear stop. The stops are on opposite sides of the pivot,
    /// both *below* the beam. Arms are positive lengths divided by the
    /// reference radius. Strip off the stationary rear preload. This
    /// reduction puts the centre of mass at the pivot and models return
    /// and bearing resistance as couples. It excludes moving-base feedback.
    pub fn support_loads(&self, f: &Forces, arms: [f64; 2]) -> Option<[f64; 3]> {
        if !arms.iter().all(|r| r.is_finite() && *r > 0.) {
            return None;
        }
        let front = f.lower_n / arms[0];
        let rear = (f.upper_n - self.upper.preload_n) / arms[1];
        let pin = f.patch.force - front - rear;
        [front, pin, rear]
            .iter()
            .all(|x| x.is_finite())
            .then_some([front, pin, rear])
    }
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Forces {
    pub patch: Patch,
    pub flexor: f64,
    pub extensor: f64,
    pub ligament_nm: f64,
    pub bone_n: f64,
    pub lever_n: f64,
    pub upper_n: f64,
    pub lower_n: f64,
}

/// Motor rest displacement and velocity reflected to the tip.
pub type Command = (f64, f64);
/// Distal bone displacement and velocity, then the same for the lever.
pub type State = [f64; 4];
/// Tension in N from elongation, elongation rate, stiffness and viscosity.
pub type Cable = fn(f64, f64, f64, f64) -> f64;

#[derive(Clone, Copy, Debug)]
pub struct Mechanism {
    pub limb: Limb,
    pub lever: Lever,
    pub cable: Cable,
}

impl Mechanism {
    /// Supply this derivative to the parent's ODE owner. The state
    /// and motor command must refer to the same physical instant.
    pub fn derivative(&self, u: &[f64], command: Command, du: &mut [f64]) {
        let f = self.forces(u, command);
        du[0] = u[1];
        du[1] = f.bone_n / self.limb.mass_kg;
        du[2] = u[3];
        du[3] = f.lever_n / self.lever.mass_kg;
    }

    pub fn forces(&self, u: &[f64], (target, speed): Command) -> Forces {
        let (bone, v, q, w) = (u[0], u[1], u[2], u[3]);
        let a = self.limb;
        let l = self.lever;
        // Work-conjugate projection onto the same contact normal.
        let patch = a.pad.contact(bone - q * l.arm, v - w * l.arm);
        let pull = |ratio: f64| {
            let extension =
                a.cocontraction_n / (ratio.abs() * a.tendon_n_m) + ratio * (target - bone);
            (self.cable)(extension, ratio * (speed - v), a.tendon_n_m, a.tendon_ns_m)
        };
        let flexor = pull(a.flexion);
        let extensor = pull(-a.extension);
        let theta = bone / a.jacobian;
        let ligament_nm = -a.ligament_nm_rad * theta * (1. + 5. * theta * theta);
        let drive = a.flexion * flexor - a.extension * extensor + ligament_nm / a.jacobian;
        let (top, bottom) = l.stops(q, w);
        let return_force = l.upper.preload_n
            + l.spring_n_m * q
            + l.bearing_ns_m * w
            + l.resistance_n * w / (w * w + 0.002_f64.powi(2)).sqrt();
        Forces {
            patch,
            flexor,
            extensor,
            ligament_nm,
            bone_n: drive - patch.force,
            lever_n: l.arm * patch.force - return_force + top - bottom,
            upper_n: top,
            lower_n: bottom,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_hand_punch_layers_and_virtual_work_at_the_handle() {
        let limb = Limb::finger(2, [0.12, 0.8, 1.2], 0.).unwrap();
        let lever = Lever {
            arm: 0.7,
            mass_kg: 0.2,
            travel_m: 0.02,
            spring_n_m: 85.,
            resistance_n: 0.2,
            bearing_ns_m: 0.7,
            upper: Stop::linear(130_000., 4., 1.),
            lower: Stop::linear(130_000., 4., 0.),
        };
        let press = Mechanism {
            lever,
            limb,
            cable: |x, _, k, _| k * x.max(0.),
        };
        let [q, w] = [0.005, -0.1];
        let (x, v) = (q * lever.arm + 0.002, 0.1);
        let f = press.forces(&[x, v, q, w], (0.006, 0.));
        let unloaded = press.forces(&[0., v, q, w], (0.006, 0.));
        let sliding = v - w * lever.arm;
        let pressure = limb.pad.force(0.002, sliding).unwrap();
        assert!((f.patch.force - pressure).abs() < 1e-10);
        assert!((f.patch.skin_m + f.patch.pulp_m - 0.002).abs() < 1e-14);
        let contact_work_rate = w * (f.lever_n - unloaded.lever_n) - v * f.patch.force;
        assert!((contact_work_rate + pressure * sliding).abs() < 1e-10);
        assert!(f.flexor > f.extensor && f.ligament_nm < 0.);
        assert_eq!(limb.pad.contact(0.002, -2.).force, 0.);
        assert!(!limb.pad.admissible(limb.pad.thickness()));
        assert!(Limb::finger(0, [0.; 3], 0.).is_none());
        assert!(Limb::finger(1, [0.; 3], f64::NAN).is_none());
        assert!(Limb::finger(2, [std::f64::consts::FRAC_PI_2; 3], 0.).is_none());
    }

    #[test]
    fn g1_treadle_stops_are_balanced_at_rest_and_passive_through_lift_off() {
        let lever = Lever {
            arm: 1.,
            mass_kg: 0.2,
            travel_m: 0.02,
            spring_n_m: 80.,
            resistance_n: 0.,
            bearing_ns_m: 0.,
            upper: Stop::linear(100_000., 4., 1.),
            lower: Stop::linear(100_000., 4., 0.),
        };
        assert_eq!(lever.stops(0., 0.), (1., 0.));
        let rest = Forces {
            upper_n: lever.upper.preload_n,
            ..Default::default()
        };
        assert_eq!(lever.support_loads(&rest, [1., 0.5]), Some([0.; 3]));
        assert!(lever.support_loads(&rest, [0., 0.5]).is_none());
        // A 6 N foot load, a 9 N front reaction referred to the pedal
        // tip and a free rear stop. Moving either stop changes only the
        // distribution: the total load and moment must stay unchanged.
        let mut pressed = Forces {
            lower_n: 9.,
            ..Default::default()
        };
        pressed.patch.force = 6.;
        for arms in [[0.75, 0.5], [0.5, 1.]] {
            let [a, p, b] = lever.support_loads(&pressed, arms).unwrap();
            assert_eq!(a + p + b, 6.);
            assert_eq!(a * arms[0] - b * arms[1], 10.);
        }
        for speed in [-0.8, -0.1, 0.1, 0.8] {
            let free = lever.upper.preload_n / 100_000.;
            assert_eq!(lever.stops(free, speed), (0., 0.));
            assert_eq!(lever.stops(lever.travel_m, speed), (0., 0.));
            for q in [free - 1e-10, -0.0002, 0.001, 0.0202] {
                let (up, down) = lever.stops(q, speed);
                assert!(up >= 0. && down >= 0.);
                let elastic = 100_000. * ((free - q).max(0.) - (q - lever.travel_m).max(0.));
                // Contact power plus the rate of elastic energy is heat loss.
                assert!((up - down - elastic) * speed <= 1e-14);
            }
            assert!(lever.stops(free - 1e-10, speed).0 < 5e-5);
        }
    }

    #[test]
    fn g1_preloaded_treadle_pad_reflects_force_and_speed() {
        // Half-length arm, x in mm at the stop. F = x^3 - x^2 + 4x.
        // The imposed 2 N at the toe compresses the stop by 1 mm.
        let stop = Stop::cubic([1e9, -1e6, 4000.], 2., 0.5, 2.).unwrap();
        assert_eq!(stop.force(0., 0.), 2.);
        assert_eq!(stop.force(-0.0021, 1.), 0.);
        for w in [-1.5_f64, -0.2, 0., 0.75] {
            // Another 2 mm at the toe makes 2 mm total at the pad.
            let f = stop.force(0.002, w);
            assert!((f - 6. * (1. + w).max(0.)).abs() < 2e-14);
            assert!((f - 6.) * w >= -1e-14);
        }
        assert!(Stop::cubic([1., -2., 1.], 1., 1., 0.).is_none());
    }

    #[test]
    fn g3_posture_and_opposition_change_the_reflected_load() {
        let raise = [0.05, 0.44, 1.1];
        let a = Limb::finger(1, raise, 0.).unwrap();
        let b = Limb::finger(1, raise, 0.85).unwrap();
        assert!(b.mass_kg > a.mass_kg && b.flexion > a.flexion);
        assert!((a.jacobian * a.flexion - b.jacobian * b.flexion).abs() < 1e-14);
        assert!(FOREFOOT.pad.contact(0.001, 0.).force > 0.);
    }
}
