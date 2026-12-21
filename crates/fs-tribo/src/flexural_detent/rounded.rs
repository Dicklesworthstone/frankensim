//! A round follower leaving the end of a uniform spring strip. Examples
//! are a pin escaping a snap latch, a relay blade crossing a roller and
//! a wire leaving a compliant feed guide. Coordinates are normal to the
//! unloaded strip and along it from the root.
use super::{Contact, Leaf};

/// A cylinder seen at a single station. `position` is the free end of
/// step position of its near face relative to the unloaded strip (m),
/// `increment` the corresponding free step from the last contact.
/// Compliance is centre translation per newton during the step. Rolling
/// compliance is surface travel per newton on a torsionally held pin.
#[derive(Clone, Copy, Default)]
pub struct Follower {
    pub position: [f64; 2],
    pub increment: [f64; 2],
    pub radius: f64,
    pub compliance: f64,
    pub rolling: f64,
    pub friction: f64,
}

#[derive(Clone, Copy)]
pub struct Strip {
    length: f64,
    edge: f64,
    mass: f64,
    stiffness: f64,
}

impl Strip {
    /// Width and thickness in metres, density in kg/m³. The strip ends
    /// in a semicircle. Its specified reach includes the end radius.
    pub fn new(leaf: Leaf, width: f64, thickness: f64, density: f64) -> Option<Self> {
        let edge = thickness * 0.5;
        let length = leaf.length - edge;
        // Rayleigh reduction on the static end-load shape, normalized
        // at the tip. Integral of [u²(3-u)/2]² from 0 to 1 = 33/140.
        let mass = 33. / 140. * length * width * thickness * density;
        let stiffness = 3. * leaf.rigidity / length.powi(3);
        [edge, length, width, mass, stiffness]
            .iter()
            .all(|x| x.is_finite() && *x > 0.)
            .then_some(Self {
                length,
                edge,
                mass,
                stiffness,
            })
    }

    /// Apply the returned force (N) through the same port. State is
    /// tip bend (m), its speed (m/s) and twist travel of the pin (m).
    pub fn step(self, tip: &mut [f64; 3], dt: f64, pin: Follower) -> Option<Contact> {
        let Follower {
            position: [x, y],
            increment: [dx, dy],
            radius,
            compliance,
            rolling,
            friction,
        } = pin;
        let [q, v, roll] = *tip;
        if !(dt > 0.
            && q.abs() < 0.55 * self.length
            && radius > 0.
            && compliance >= 0.
            && y > 0.
            && rolling >= 0.
            && friction >= 0.
            && [
                dt, x, y, dx, dy, radius, compliance, rolling, friction, q, v, roll,
            ]
            .iter()
            .all(|x| x.is_finite()))
        {
            return None;
        }
        // Backward Euler on the strip mode. Linearize the unilateral
        // constraint at the current shape. The contact Jacobian and
        // the generalized force use the same lever.
        let l = self.length;
        let r = radius + self.edge;
        let h = q / l;
        let inv = (self.mass + dt * dt * self.stiffness).recip();
        let free = dt * (self.mass * v - dt * self.stiffness * q) * inv;
        let c = dt * dt * inv;
        // At u the centreline retracts by q²/l times the integral of
        // half the squared mode slope. Project onto its tangent, with
        // the free end clamped to u=1.
        let shape = |u: f64| {
            let b = 0.5 * u * u * (3. - u);
            let a = 1.125 * u * u * u * (4. / 3. - u + u * u / 5.);
            let slope = 1.5 * h * u * (2. - u);
            let along = 1. - 0.5 * slope * slope;
            (b, a, slope, along, x + r + q * b, y - l * u + h * q * a)
        };
        let mut u = (y / l).min(1.);
        for _ in 0..4 {
            let (_, _, s, t, p, z) = shape(u);
            let next = (u + (z * t - p * s) / (l * (s * s + t * t))).clamp(0., 1.);
            if next == u {
                break;
            }
            u = next;
        }
        let (b, a, s, t, p, z) = shape(u);
        let end = u == 1.;
        let (nx, ny) = if end { (p, z) } else { (t, s) };
        let norm = (nx * nx + ny * ny).sqrt().recip();
        if !norm.is_finite() {
            return None;
        }
        let (nx, ny) = (nx * norm, ny * norm);
        let j = b * nx + 2. * h * a * ny;
        let gap = p * nx + z * ny - r;
        let predicted = gap + j * free;
        // The common normal can turn through ninety degrees while the
        // tip springs back. Continue that contact until the roller clears.
        let released = y >= l + r || (end && p <= 0. && predicted >= 0.);
        // The tangent also sees the rotation of the outer fibre.
        // Solve at zero normal gap. Eliminate the normal force from
        // the sticking trial, then slide on the Coulomb cone if needed.
        let rotation = 1.5 * u * (2. - u) / l * (1. + 0.5 * s * s) / (s * s + t * t);
        let k = -b * ny + 2. * h * a * nx - self.edge * rotation;
        let (f, shear) = if released || predicted >= 0. {
            (0., 0.)
        } else {
            let normal = compliance + j * j * c;
            let load = -predicted / normal;
            if friction == 0. {
                (load, 0.)
            } else {
                let cross = j * k * c;
                let ratio = cross / normal;
                let drag = compliance + rolling + k * k * c * (compliance / normal);
                if drag <= 0. {
                    return None;
                }
                let slip = dy * nx - dx * ny + k * free - roll;
                let trial = -(slip + cross * load) / drag;
                let shear = if trial.abs() <= friction * (load - ratio * trial) {
                    trial
                } else {
                    let mu = friction.copysign(trial);
                    mu * load / (1. + mu * ratio)
                };
                (load - ratio * shear, shear)
            }
        };
        let dq = free + (j * f + k * shear) * c;
        let bend = q + dq;
        let force = [f * nx - shear * ny, f * ny + shear * nx];
        // Effective projected clearance for a finite follower. Zero
        // relative to leaf.length means the two silhouettes just clear.
        let station = y + compliance * force[1] + 0.6 * bend * (bend / l) - radius;
        if !(f >= 0.
            && f.is_finite()
            && force.iter().all(|x| x.is_finite())
            && station.is_finite()
            && (rolling * shear).is_finite()
            && bend.abs() < 0.55 * l
            && (dq / dt).is_finite())
        {
            return None;
        }
        *tip = [bend, dq / dt, rolling * shear];
        Some(Contact {
            force,
            bend,
            station,
            released,
        })
    }
}

#[test]
fn g1_roller_on_a_relay_blade() {
    let leaf = Leaf::rectangular(0.0121, 0.001, 0.003, 0.0002, 110e9);
    let strip = Strip::new(leaf, 0.003, 0.0002, 8400.).unwrap();
    let l = 0.012;
    let mut tip = [0.; 3];
    let dt = 0.00001;
    let r = 0.0004;
    let intrusion = 1e-6;
    // The contact walks back from the tip by R times the tip slope
    // 3d/(2L). Relative to a point load, a circle needs the extra
    // bend R slope² / 2. Differentiate k bend² / 2 w.r.t. intrusion.
    let point = 110e9 * 0.003 * 0.0002_f64.powi(3) * intrusion / (4. * l * l * l);
    let answer = point * (1. + 27. / 8. * (r + 0.0001) * intrusion / (l * l));
    // Place the follower at the end, then hold for a static reading.
    let mut load = 0.;
    let roller = |position, compliance| Follower {
        position,
        compliance,
        radius: r,
        ..Follower::default()
    };
    for _ in 0..500 {
        let hit = strip
            .step(&mut tip, dt, roller([-intrusion, l], 0.))
            .unwrap();
        load = hit.force[0];
    }
    assert!(
        (load / answer - 1.).abs() < 1e-6,
        "load {load:e}, expected {answer:e}, {tip:?}"
    );
    // Move a roller 0.3 mm beyond the end. Its common normal is
    // given by the 3-4-5 triangle, regardless of mass and compliance.
    tip = [0.; 3];
    let hit = strip
        .step(
            &mut tip,
            dt,
            roller([0.000396 - 0.0005, l + 0.000297], 1e-5),
        )
        .unwrap();
    assert!(hit.force[0] > 0. && !hit.released);
    assert!((hit.force[1] / hit.force[0] - 0.75).abs() < 1e-12);
    let clear = strip
        .step(&mut tip, dt, roller([-0.0001, l + 0.0006], 1e-5))
        .unwrap();
    assert!(clear.released && clear.force == [0.; 2]);
}

#[test]
fn g1_feed_roller_sticks_then_slides_in_both_directions() {
    let leaf = Leaf::rectangular(0.015, 0.002, 0.005, 0.0006, 110e9);
    let strip = Strip::new(leaf, 0.005, 0.0006, 8400.).unwrap();
    let dt = 2e-5;
    // At zero bend the two tangent compliances add in series with
    // rotation of the strip surface. Give the roller a prescribed
    // slip with the normal force acting at the centre of the strip.
    let at = strip.length * 0.5;
    let compliance = 1e-5;
    let rolling = 7e-5;
    let b = 5. / 16.;
    let k = -strip.edge * 9. / (8. * strip.length);
    let c = dt * dt / (strip.mass + strip.stiffness * dt * dt);
    for shear in [-0.20, -0.08, 0.08, 0.20] {
        // Solve the inverse problem. Demand exactly one newton normal.
        let bend = c * (b + k * shear);
        let slide = if shear == 0.20 {
            -1e-4
        } else if shear == -0.20 {
            1e-4
        } else {
            0.
        };
        let dy = slide - k * bend - (compliance + rolling) * shear;
        let pin = Follower {
            position: [-b * bend - compliance, at],
            increment: [0., dy],
            radius: 0.0008,
            compliance,
            rolling,
            friction: 0.2,
        };
        let mut state = [0.; 3];
        let hit = strip.step(&mut state, dt, pin).unwrap();
        assert!((hit.force[0] - 1.).abs() < 1e-12);
        assert!((hit.force[1] - shear).abs() < 1e-12);
        assert!((state[2] - rolling * shear).abs() < 1e-15);
        assert!(slide * hit.force[1] <= 0.);
    }
}
