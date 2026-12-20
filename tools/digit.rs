//! Three articulated links at a commanded posture. SI units.
//!
//! The motor sets the unloaded trajectory. Contact responds to *both*
//! the motor and the deflection of this chain under load. The linearisation
//! holds the Jacobian and inertia at the grip for one short interaction,
//! not the joint angles. A flexor crossing two joints loads both. There
//! is no independent spring between the commanded tip and the object.
//!
//! The state is a caller-owned array: three angular deviations, their
//! rates, the delayed strain coordinate of a fat pad and shear displacement.
#![deny(unsafe_code)]

pub const DIM: usize = 21;
pub const DOF: usize = 8;
type Vec3 = [f64; 3];
const TENDON: [f64; 4] = [14000., 11500., 10500., 9500.];

#[derive(Clone, Copy, Default)]
pub struct Digit {
    inverse: [Vec3; 3],
    tip: [Vec3; 2],
    paths: [Vec3; 4],
    angles: Vec3,
    pad_depth: f64,
    callus: f64,
    width: f64,
    friction: f64,
    tone: f64,
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross([x, y, z]: Vec3, [u, v, w]: Vec3) -> Vec3 {
    [y * w - z * v, z * u - x * w, x * v - y * u]
}

impl Digit {
    fn stiffness(&self) -> f64 {
        let area = (self.width + 2. * self.callus) * (0.004 + 3. * self.callus);
        let flesh = 100_000. * area / self.pad_depth;
        let skin = 1.5e6 * area / self.callus.max(1e-6);
        1. / (1. / flesh + 1. / skin)
    }

    pub fn shear(&self) -> f64 {
        0.65 * self.stiffness()
    }

    /// Motor command for a desired static preload. Linearise the joints
    /// with taut tendons. Add the inverse nonlinear pad law. This is a
    /// feed-forward estimate only, not a constraint on the resulting force.
    pub fn travel(&self, load: f64) -> f64 {
        let mut k = [[0.45, 0., 0.], [0., 0.25, 0.], [0., 0., 0.11]];
        for (r, t) in self.paths.iter().zip(TENDON) {
            for i in 0..3 {
                for j in 0..3 {
                    k[i][j] += self.tone * t * r[i] * r[j];
                }
            }
        }
        let [p, q, r] = k;
        let adj = [cross(q, r), cross(r, p), cross(p, q)];
        let arm = self.tip[0];
        let compliance = dot(arm, adj.map(|row| dot(row, arm))) / dot(adj[0], p);
        let mut lo = 0.;
        let mut hi = self.pad_depth;
        for _ in 0..20 {
            let x = (lo + hi) * 0.5;
            if self.stiffness() * x * (1. + 10. * (x / self.pad_depth).powi(2)) < load {
                lo = x;
            } else {
                hi = x;
            }
        }
        hi + load * compliance
    }
    pub fn grip(&self, pressure: f64) -> f64 {
        self.friction * pressure
    }

    /// Inverse of the same relaxing pad in a supported pinch. Find the
    /// approach required to carry the reaction. Memory survives changes
    /// of load and grip, including the rebound between two occupations.
    pub fn support(&self, dt: f64, state: &mut [f64], force: f64) -> f64 {
        let mut x = 0.;
        if force > 0. {
            let target = force / self.stiffness() + 0.85 * state[6];
            let a = 10. / self.pad_depth.powi(2);
            // Both the linear and cubic balances give upper bounds.
            // Monotone Newton descent on the convex part of the cubic.
            x = (target / 1.85).min((target / a).cbrt());
            for _ in 0..6 {
                let b = a * x * x;
                x -= (x * (1.85 + b) - target) / (1.85 + 3. * b);
            }
        }
        self.pad(dt, state, x, 0.);
        x
    }
    pub fn radius(&self) -> f64 {
        1.7 * self.pad_depth
    }
    pub fn edge(&self, x: f64) -> f64 {
        // Half chord on a round finger, string initially under its rim.
        let r = self.radius();
        0.46 * (x.max(0.) * (2. * r - x.min(r))).sqrt()
    }

    pub fn admit(card: &[f64]) -> bool {
        card.len() == DIM
            && card.iter().all(|v| v.is_finite())
            && card[..3].iter().all(|v| (0.01..=0.08).contains(v))
            && card[3..6].iter().all(|v| (0.002..=0.06).contains(v))
            && card[6..12].iter().all(|v| (0.0..=0.03).contains(v))
            && (0.003..=0.014).contains(&card[12])
            && (0.0001..0.2 * card[12]).contains(&card[13])
            && (0.002..=0.012).contains(&card[14])
            && (0.0002..=0.001).contains(&card[15])
            && (1.0e8..=8.0e9).contains(&card[16])
            && (0.002..=0.008).contains(&card[17])
            && card[18..20].iter().all(|v| (0.0..=0.0015).contains(v))
            && (0.0..=1.6).contains(&card[20])
    }

    /// Link elevations, azimuth of reach, muscle tone and rotation of the
    /// flexion plane about the base-to-contact line. Angles in radians.
    pub fn new(card: &[f64], pose: [f64; 6], thumb: bool, left: bool) -> Option<Self> {
        let [a, b, c, yaw, tone, roll] = pose;
        if !Self::admit(card)
            || !pose.iter().all(|x| x.is_finite())
            || yaw.abs().max(roll.abs()) > std::f64::consts::PI
            || !(0.2..=3.).contains(&tone)
        {
            return None;
        }
        // The derivative of distal translation w.r.t. a joint is the
        // downstream lever rotated through a right angle. Sum the kinetic
        // energy of each translating centre plus its own rotational term.
        let mut mass = [[0.; 3]; 3];
        let mut horizontal = [0.; 3];
        let mut vertical = [0.; 3];
        for (i, alpha) in [a, b, c].into_iter().enumerate() {
            let (s, v) = alpha.sin_cos();
            let dx = card[i] * v;
            let dz = card[i] * s;
            for j in 0..=i {
                for k in 0..=i {
                    let xx = (horizontal[j] + dx * 0.5) * (horizontal[k] + dx * 0.5);
                    let zz = (vertical[j] + dz * 0.5) * (vertical[k] + dz * 0.5);
                    mass[j][k] += card[i + 3] * (xx + zz + card[i].powi(2) / 12.);
                }
            }
            for j in 0..=i {
                horizontal[j] += dx;
                vertical[j] += dz;
            }
        }
        let [p, q, r] = mass;
        let adj = [cross(q, r), cross(r, p), cross(p, q)];
        let det = dot(adj[0], p);
        if !det.is_finite() || det <= 0. {
            return None;
        }
        let deep = card[6..9].try_into().ok()?;
        let shallow = card[9..12].try_into().ok()?;
        // Positive moment arms flex the link. Antagonists have opposite
        // signs. The interosseous path also helps extend the IP joints.
        let extensor = [-0.010, -0.007, -0.0045];
        let intrinsic = if thumb {
            [0.015, 0., 0.]
        } else {
            [0.012, -0.004, -0.003]
        };
        // Transport the planar Jacobian into the opposed grip. Rotating
        // about the line of reach leaves the target and inertia unchanged
        // but changes the work done by a given transverse force.
        let (sl, cl) = vertical[0].atan2(horizontal[0]).sin_cos();
        let (sy, cy) = yaw.sin_cos();
        let (sr, cr) = roll.sin_cos();
        let along = [sl, sy * cl];
        let bend = [cl * cr, cy * sr - sy * sl * cr];
        let mut tip = [[0.; 3]; 2];
        for i in 0..3 {
            let radial = vertical[i] * cl - horizontal[i] * sl;
            let normal = horizontal[i] * cl + vertical[i] * sl;
            for j in 0..2 {
                tip[j][i] = along[j] * radial - bend[j] * normal;
            }
        }
        let palm = if left && !thumb { 1.2 } else { 0. };
        Some(Self {
            tip,
            inverse: adj.map(|v| v.map(|x| x / det)),
            paths: [deep, shallow, extensor, intrinsic],
            angles: [palm - a, a - b, b - c],
            pad_depth: card[17],
            callus: card[if left { 18 } else { 19 }],
            width: card[14],
            friction: card[20],
            tone,
        })
    }

    /// Deflection caused by load, in the object's two transverse axes.
    pub fn offset(&self, state: &[f64]) -> [f64; 2] {
        self.tip.map(|arm| dot(arm, [state[0], state[1], state[2]]))
    }

    /// Force is that exerted ON the distal link. Returns flexor tensions
    /// (deep and superficial) and the magnitude of ligament torque.
    pub fn advance(&self, dt: f64, state: &mut [f64], force: [f64; 2]) -> Vec3 {
        let q = [state[0], state[1], state[2]];
        let u = [state[3], state[4], state[5]];
        let mut torque = [0.; 3];
        let mut resistance = 0.;
        for i in 0..3 {
            // Slack collateral and capsular tissue stiffens on approach
            // to a joint's end stop. Subtract resting torque, which was
            // balanced by the player at the unloaded posture.
            let (min, max, k, b) = [
                (-1.6, 1.7, 0.45, 0.005),
                (-0.08, 1.94, 0.25, 0.002),
                (-0.25, 1.36, 0.11, 0.0007),
            ][i];
            let limit = |a: f64| 3.5 * ((a - max).max(0.).powi(2) - (min - a).max(0.).powi(2));
            let ligament = k * q[i] + limit(self.angles[i] + q[i]) - limit(self.angles[i]);
            resistance += ligament * ligament;
            torque[i] = force[0] * self.tip[0][i] + force[1] * self.tip[1][i] - ligament - b * u[i];
        }
        let mut tension = [0.; 4];
        for (k, r) in self.paths.iter().enumerate() {
            let rest = [4., 3., 3., 2.][k] * self.tone;
            let stiffness = TENDON[k] * self.tone;
            // Shortening unloads a tendon. The tendon cannot push.
            let change = -stiffness * (dot(*r, q) + 0.0012 * dot(*r, u));
            tension[k] = (rest + change).max(0.);
            for j in 0..3 {
                torque[j] += (tension[k] - rest) * r[j];
            }
        }
        for i in 0..3 {
            state[i + 3] += dt * dot(self.inverse[i], torque);
            state[i] += dt * state[i + 3];
        }
        [tension[0], tension[1], resistance.sqrt()]
    }

    /// Compress a pad by 'depth' and shear it by a relative displacement
    /// increment. The keratinised layer spreads the contact over more
    /// pulp. The delayed strain is a Maxwell branch in parallel with
    /// the nonlinear elastic skeleton. A detached pad cannot pull.
    pub fn pad(&self, dt: f64, state: &mut [f64], depth: f64, slip: f64) -> [f64; 2] {
        let x = depth.max(0.);
        let strain = x / self.pad_depth;
        let k = self.stiffness();
        let compression = k * (x * (1. + 10. * strain.powi(2)) + 0.85 * (x - state[6]));
        let normal = compression.max(0.);
        state[6] += dt / (0.009 + dt) * (x - state[6]);
        let maximum = self.friction * normal;
        let shear = 0.65 * k;
        let f = (shear * (state[7] + slip)).clamp(-maximum, maximum);
        state[7] = f / shear;
        [normal, f]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index(tone: f64, left: bool) -> Digit {
        let card = [
            0.045, 0.025, 0.020, 0.01927, 0.00603, 0.00613, 0.0154, 0.0107, 0.0076, 0.0167, 0.009,
            0., 0.0074, 0.00111, 0.0046, 0.00052, 3e9, 0.0042, 0.00063, 0.00024, 0.69,
        ];
        Digit::new(&card, [0.5, -0.82, -1.41, -1.21, tone, 0.], false, left).unwrap()
    }

    #[test]
    fn g1_opposed_pad_balances_and_creeps_under_constant_load() {
        let d = index(1.2, true);
        let dt = 1. / 48000.;
        let mut q = [0.; DOF];
        let mut first = 0.;
        for i in 0..2400 {
            let mut other = q;
            let x = d.support(dt, &mut q, 3.);
            if i == 0 {
                first = x;
            }
            let [f, _] = d.pad(dt, &mut other, x, 0.);
            assert!((f - 3.).abs() < 1e-12);
            assert_eq!(q, other);
            if i == 2399 {
                assert!(x > first);
            }
        }
        let memory = q[6];
        assert_eq!(d.support(dt, &mut q, 0.), 0.);
        assert!(q[6] > 0. && q[6] < memory);
    }

    #[test]
    fn g3_bracing_the_flexors_reduces_deflection_and_the_joint_unloads() {
        let mut soft = 0.;
        for tone in [0.75, 1.80] {
            let d = index(tone, true);
            let mut state = [0.; DOF];
            let mut load = 0.;
            for _ in 0..12000 {
                load = d.advance(1. / 48000., &mut state, [1., 0.])[0];
            }
            let x = d.offset(&state)[0];
            assert!(
                load > 4. * tone && x > 1e-5 && x < 0.004,
                "{tone} {load} {x}"
            );
            if soft > 0. {
                assert!(x < soft);
            }
            soft = x;
            for _ in 0..16000 {
                d.advance(1. / 48000., &mut state, [0., 0.]);
            }
            assert!(d.offset(&state)[0].abs() < x * 1e-3);
        }
    }

    #[test]
    fn g0_pad_relaxes_slips_and_separates() {
        let mut first = 0.;
        for left in [false, true] {
            let d = index(1., left);
            let mut state = [0.; DOF];
            let dt = 1. / 48000.;
            let [initial, t] = d.pad(dt, &mut state, 0.001, 0.01);
            assert!(initial > first && (t - initial * 0.69).abs() < 1e-11);
            first = initial;
            for _ in 0..2000 {
                d.pad(dt, &mut state, 0.001, 0.);
            }
            let [steady, _] = d.pad(dt, &mut state, 0.001, 0.);
            assert!(steady > 0. && steady < initial);
            assert_eq!(d.pad(dt, &mut state, -0.001, -0.005), [0., 0.]);
        }
    }
}
