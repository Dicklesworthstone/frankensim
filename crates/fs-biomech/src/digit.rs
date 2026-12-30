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
    axial: Vec3,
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
    fn area(&self) -> f64 {
        (self.width + 2. * self.callus) * (0.004 + 3. * self.callus)
    }

    fn stiffness(&self) -> f64 {
        let area = self.area();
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

    fn positive_root(target: f64, linear: f64, cubic: f64) -> f64 {
        // Both the linear and cubic balances give upper bounds.
        // Newton descends monotonically on this convex branch.
        let mut x = target / linear;
        if cubic * x * x > linear {
            x = (target / cubic).cbrt();
        }
        for _ in 0..6 {
            let b = cubic * x * x;
            x -= (x * (linear + b) - target) / (linear + 3. * b);
        }
        x
    }

    /// Indentation in m against a yielding surface. A button on a spring,
    /// a line over two guides and a resilient handle share the approach
    /// between pulp compression x and surface motion c F(x). Query with
    /// the pre-step state, then call pad once at the returned depth.
    pub fn indentation(&self, state: &[f64], approach: f64, compliance: f64) -> f64 {
        if approach <= 0. || compliance == 0. {
            return approach;
        }
        let a = compliance * self.stiffness();
        let x = Self::positive_root(
            approach + 0.85 * a * state[6],
            1. + 1.85 * a,
            10. * a / self.pad_depth.powi(2),
        );
        // On unloading, the delayed strain can cancel the compressive
        // reaction. A detached surface returns to its free position.
        x.min(approach)
    }

    /// Inverse of the same relaxing pad in a supported pinch. Find the
    /// approach required to carry the reaction. Memory survives changes
    /// of load and grip, including the rebound between two occupations.
    pub fn support(&self, dt: f64, state: &mut [f64], force: f64) -> f64 {
        let mut x = 0.;
        if force > 0. {
            let target = force / self.stiffness() + 0.85 * state[6];
            let a = 10. / self.pad_depth.powi(2);
            x = Self::positive_root(target, 1.85, a);
        }
        self.pad(dt, state, x, 0.);
        x
    }

    /// Transient inverse support of a tool handle, clamp or pressure
    /// switch. A nonnegative face load (N) accelerates the tissue relative
    /// to the backing. Return the load transmitted to the backing in N.
    /// Save motion [depth in m, speed in m/s] alongside the digit state.
    /// Use the normal resistance of the contacting pad in s/m.
    pub fn support_motion(
        &self,
        dt: f64,
        state: &mut [f64],
        motion: &mut [f64; 2],
        load: f64,
        rate_s_m: f64,
    ) -> f64 {
        let [depth, speed] = *motion;
        let k = self.stiffness();
        let pad = crate::pulp::Relaxing {
            relaxed: k,
            transient: 0.85 * k,
            cubic: 10. * k / self.pad_depth.powi(2),
            limit_m: f64::INFINITY,
            floor: 1.,
            relax_s: 0.009,
            rate_s_m,
        };
        let mass = crate::pulp::layered::column_mass(self.area(), self.pad_depth + self.callus);
        let compliance = dt * dt / mass;
        let free = depth + dt * speed + compliance * load;
        // Backward Euler: x + dt²/m F(x,(x-x0)/dt) = free. The
        // compressive branch is monotone. Arrest rebound at zero depth.
        let force = |x| pad.force(x, state[6], (x - depth) / dt);
        let mut x = free.max(0.);
        if force(x) > 0. {
            let mut lo = (x - compliance * force(x)).max(0.);
            let mut hi = x;
            for _ in 0..32 {
                x = (lo + hi) * 0.5;
                if x + compliance * force(x) < free {
                    lo = x;
                } else {
                    hi = x;
                }
            }
        }
        let bearing = force(x);
        *motion = [x, if x > 0. { (x - depth) / dt } else { 0. }];
        state[6] = pad.relax(state[6], x, dt);
        state[7] = 0.;
        bearing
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
        // Order the directions z, y, x to keep the two existing
        // transverse axes. Positive x is reach at zero azimuth.
        let along = [sl, sy * cl, cy * cl];
        let bend = [cl * cr, cy * sr - sy * sl * cr, -sy * sr - cy * sl * cr];
        let mut tip = [[0.; 3]; 3];
        for i in 0..3 {
            let radial = vertical[i] * cl - horizontal[i] * sl;
            let normal = horizontal[i] * cl + vertical[i] * sl;
            for j in 0..3 {
                tip[j][i] = along[j] * radial - bend[j] * normal;
            }
        }
        let palm = if left && !thumb { 1.2 } else { 0. };
        Some(Self {
            tip: [tip[0], tip[1]],
            axial: tip[2],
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

    /// Deflection in metres along the remaining axis. Positive x is
    /// the direction of horizontal reach at zero azimuth.
    pub fn axial_offset(&self, state: &[f64]) -> f64 {
        dot(self.axial, [state[0], state[1], state[2]])
    }

    /// Force is that exerted ON the distal link. Returns flexor tensions
    /// (deep and superficial) and the magnitude of ligament torque.
    pub fn advance(&self, dt: f64, state: &mut [f64], force: [f64; 2]) -> Vec3 {
        self.advance_spatial(dt, state, [force[0], force[1], 0.])
    }

    /// Same chain with a full distal force in [z, y, x] order, in N.
    /// The third Jacobian row carries both slip along a rail, cord or
    /// handle and the corresponding friction moment on every joint.
    pub fn advance_spatial(&self, dt: f64, state: &mut [f64], force: Vec3) -> Vec3 {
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
            torque[i] =
                force[0] * self.tip[0][i] + force[1] * self.tip[1][i] + force[2] * self.axial[i]
                    - ligament
                    - b * u[i];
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
        let [f, t, _] = self.pad_spatial(dt, state, depth, slip, 0.);
        [f, t]
    }

    /// As for `pad`, with a second tangent. The contacting surface
    /// supplies the total trial stretch in metres in that direction.
    /// Stick stores the returned third force divided by shear stiffness.
    /// Both tangents draw on a single circular Coulomb limit.
    pub fn pad_spatial(
        &self,
        dt: f64,
        state: &mut [f64],
        depth: f64,
        slip: f64,
        cross: f64,
    ) -> Vec3 {
        let x = depth.max(0.);
        let strain = x / self.pad_depth;
        let k = self.stiffness();
        let compression = k * (x * (1. + 10. * strain.powi(2)) + 0.85 * (x - state[6]));
        let normal = compression.max(0.);
        state[6] += dt / (0.009 + dt) * (x - state[6]);
        let maximum = self.friction * normal;
        let shear = 0.65 * k;
        let mut f = shear * (state[7] + slip);
        let mut g = shear * cross;
        if g == 0. {
            f = f.clamp(-maximum, maximum);
        } else {
            let magnitude = f.hypot(g);
            if magnitude > maximum {
                f *= maximum / magnitude;
                g *= maximum / magnitude;
            }
        }
        state[7] = f / shear;
        [normal, f, g]
    }

    /// Carry the round pad past a line lying along the digit's third
    /// axis: a cable plucked by a passing finger, a thread drawn over
    /// a fingertip, the edge of a belt. `line` is where the line runs,
    /// in metres from the pad's centre, along the approach and across
    /// it. `arc` is the place of contact round the pad (m), kept by the
    /// caller, and `stretch` the trial shear along the line as in
    /// `pad_spatial`. Returns the force ON the line in the same three
    /// directions, in N.
    ///
    /// A line is held while the force on it stays inside the friction
    /// cone. One that passes further than `radius() * sin(atan(friction))`
    /// from the centre slides round the pad and is lost. No time or
    /// displacement of release is an input.
    ///
    /// The approach must point from the centre to the line's side, as
    /// the place of contact is measured from there, up to half a turn.
    pub fn pass(
        &self,
        dt: f64,
        state: &mut [f64],
        line: [f64; 2],
        arc: &mut f64,
        stretch: f64,
    ) -> Vec3 {
        let r = self.radius();
        let [p, q] = line;
        let distance = p.hypot(q).max(1e-10);
        let place = r * q.atan2(p);
        let [n, f, g] = self.pad_spatial(dt, state, r - distance, *arc - place, stretch);
        *arc = place;
        [(p * n - q * f) / distance, (p * f + q * n) / distance, g]
    }
}
