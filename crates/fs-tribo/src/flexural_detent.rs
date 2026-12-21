//! Frictionless unilateral sliding of a filament over a finite leaf spring.
//! A sliding latch, a relay spring and a feeder pawl can all leave a
//! cantilever edge. The caller supplies the relative motion in metres.
//! Euler-Bernoulli point load, first foreshortening term of the elastica
//! (Perng, Smith & Rossing, DAFx 2010, eqs 15-16). No authored release time.
#[path = "flexural_detent/rounded.rs"]
pub mod rounded;

#[derive(Clone, Copy)]
pub struct Leaf {
    pub length: f64,
    pub overlap: f64,
    pub rigidity: f64,
}
#[derive(Clone, Copy, Default, Debug)]
pub struct Contact {
    pub force: [f64; 2],
    pub bend: f64,
    pub station: f64,
    pub released: bool,
}

/// A sprung pawl carrying a rectangular strip. At rest the root of the
/// strip is `rise_m` above the axle. Positive rotation withdraws its tip.
/// The axle sits on the moving guide. Its translation is already included
/// in the guide mass. This reduction neglects eccentric inertial terms.
#[derive(Clone, Copy, Debug)]
pub struct Pawl {
    pub rise_m: f64,
    pub inertia_kg_m2: f64,
    pub stiffness_nm_rad: f64,
    pub preload_nm: f64,
    pub drag_nm_s: f64,
}

/// Angular displacement from a one-sided, inelastic rest, and its rate.
#[derive(Clone, Copy, Debug, Default)]
pub struct Swing {
    pub angle: f64,
    pub speed: f64,
}

impl Pawl {
    /// Contact on the underside, after escaping the leading face.
    /// `gap_m` is the height of the underside *above* the obstacle, measured
    /// between the two touching surfaces at zero rotation. `offset_m`
    /// is lateral motion of the obstacle towards the free end. Return
    /// [upward, outward] force on the obstacle, positive local bend
    /// magnitude, and the driving torque on the pawl in N m.
    pub fn underside(
        self,
        leaf: Leaf,
        angle: f64,
        gap_m: f64,
        offset_m: f64,
    ) -> Option<(Contact, f64)> {
        let (s, c) = angle.sin_cos();
        let arm = leaf.length - leaf.overlap;
        let x = arm + offset_m;
        let y = self.rise_m - gap_m;
        let along = c * x + s * y;
        let bend = c * y - s * x - self.rise_m;
        let mut hit = leaf.try_touch(bend, [0., along - arm])?;
        let [n, t] = hit.force;
        hit.force = [s * t - c * n, c * t + s * n];
        let torque = y * hit.force[1] - x * hit.force[0];
        torque.is_finite().then_some((hit, torque))
    }

    /// Kick and drift under an applied moment, spring and linear drag.
    /// Continue with zero applied moment after edge release. The stop
    /// absorbs the remaining kinetic energy on landing. As for other
    /// explicit contacts, the caller must resolve the *loaded* mode.
    pub fn advance(self, q: &mut Swing, torque_nm: f64, dt_s: f64) {
        let net = torque_nm - self.preload_nm - self.stiffness_nm_rad * q.angle;
        q.speed = (self.inertia_kg_m2 * q.speed + net * dt_s)
            / (self.inertia_kg_m2 + dt_s * self.drag_nm_s);
        q.angle += dt_s * q.speed;
        if q.angle <= 0. {
            *q = Swing::default();
        }
    }
}

/// A one-way latch after the obstacle escapes the leading face.
/// It must clear the strip before the trailing face can engage.
/// Ignore the very short traverse around the edge and lose the
/// remaining strip strain energy at separation, as on the way out.
#[derive(Clone, Copy, Default)]
pub struct Return {
    pub joint: Swing,
    armed: bool,
    pub cleared: bool,
}

impl Return {
    /// Call on the return side, with the same surface gap as `underside`.
    /// Continue until `ready` before starting a fresh leading contact.
    pub fn step(
        &mut self,
        pawl: Pawl,
        leaf: Leaf,
        gap_m: f64,
        offset_m: f64,
        dt_s: f64,
    ) -> Option<Contact> {
        let mut load = 0.;
        let mut contact = Contact::default();
        if !self.cleared {
            self.armed |= gap_m >= 0.;
            if self.armed && (gap_m < 0. || self.joint.angle > 0.) {
                (contact, load) = pawl.underside(leaf, self.joint.angle, gap_m, offset_m)?;
                self.cleared = contact.released;
            }
        }
        if load != 0. || self.joint.angle > 0. {
            pawl.advance(&mut self.joint, load, dt_s);
        }
        Some(contact)
    }

    pub fn ready(self) -> bool {
        self.cleared && self.joint.angle == 0.
    }
}

/// Orientation of an unloaded strip relative to the transverse guide.
/// At zero travel the undeformed strip meets the resting filament at
/// length minus overlap, both measured along the strip. A positive
/// slope places the tip further along the direction of travel.
#[derive(Clone, Copy, Debug)]
pub struct Mount {
    c: f64,
    s: f64,
    taper: [f64; 2],
}

impl Mount {
    /// Linear width and gauge from the clamped section to the free end.
    /// Supply rise / run and the ratios of tip to root width and thickness.
    /// Limit the change to 2:1 on each axis for the fixed quadrature.
    pub fn linear(rise_over_run: f64, tip_ratios: [f64; 2]) -> Option<Self> {
        if !tip_ratios.iter().all(|v| (0.5..=1.).contains(v)) {
            return None;
        }
        let c = 1. / (1. + rise_over_run * rise_over_run).sqrt();
        (c > 0.).then_some(Self {
            c,
            s: c * rise_over_run,
            taper: tip_ratios.map(|r| 1. - r),
        })
    }

    /// Project the guide and filament into the cantilever frame.
    /// Bend and station are local distances in metres, but the force
    /// is returned in the guide frame, conjugate to the input motion.
    pub fn try_touch(self, leaf: Leaf, travel: f64, position: [f64; 2]) -> Option<Contact> {
        let [height, offset] = position;
        let rise = travel - height;
        let d = self.c * rise + self.s * offset;
        let along = self.c * offset - self.s * rise;
        let x = leaf.length - leaf.overlap + along;
        let mut contact = if self.taper == [0.; 2] || d <= 0. || x >= leaf.length {
            leaf.try_touch(d, [0., along])?
        } else {
            leaf.tapered(x, d, self.taper)?
        };
        if self.s == 0. {
            return Some(contact);
        }
        let [n, t] = contact.force;
        contact.force = [self.c * n + self.s * t, self.c * t - self.s * n];
        contact
            .force
            .iter()
            .all(|v| v.is_finite())
            .then_some(contact)
    }

    /// Given the force from `try_touch`, divide this moment by the root
    /// section modulus to screen *every* cross-section for bending stress.
    /// For a uniform leaf use the actual root moment in N m. On a taper
    /// bound the vertical separation by the remaining run times end
    /// slope, and maximize (1-u)/[(1-au)(1-bu)²] over the loaded length.
    pub fn bending(
        self,
        leaf: Leaf,
        travel: f64,
        [y, x]: [f64; 2],
        [fy, fx]: [f64; 2],
    ) -> Option<f64> {
        if [fy, fx] == [0.; 2] {
            return Some(0.);
        }
        let arm = leaf.length - leaf.overlap;
        let rise = travel - y;
        let moment = if self.taper == [0.; 2] {
            (fy * (self.c * arm + x) + fx * (rise - self.s * arm)).abs()
        } else {
            let n = self.c * fy - self.s * fx;
            let slope = (self.s * fy + self.c * fx) / n;
            let run = arm + (self.c * x - self.s * rise);
            let [a, b] = self.taper.map(|v| v * run / leaf.length);
            let k = a + 2. * b - 1.;
            let u = if k > 0. {
                let p = b * (1. + 3. * a);
                2. * k / (p + (p * p - 8. * a * b * k).sqrt())
            } else {
                0.
            };
            n * run * (1. + slope * slope) * (1. - u) / ((1. - a * u) * (1. - b * u).powi(2))
        };
        (moment >= 0. && moment.is_finite()).then_some(moment)
    }
}

// Eight-point Gauss-Legendre rule on [0, 1]. All weights are positive.
fn integral(f: impl Fn(f64) -> f64) -> f64 {
    let pair = |x: f64| f(0.5 - x) + f(0.5 + x);
    0.181341891689181 * pair(0.0917173212478249)
        + 0.1568533229389437 * pair(0.2627662049581645)
        + 0.1111905172266872 * pair(0.3983332387068134)
        + 0.0506142681451881 * pair(0.4801449282487681)
}

impl Leaf {
    fn tapered(self, x: f64, d: f64, taper: [f64; 2]) -> Option<Contact> {
        if !(d > 0. && d < 0.55 * x && self.rigidity > 0. && self.length.is_finite()) {
            return None;
        }
        // Relative inverse EI times the local lever arm at u = s/x.
        // Compliance C = integral (x-s)²/EI(s) ds. Half its derivative
        // gives slope per unit load. Both forces follow from d²/(2C).
        let [a, b] = taper.map(|v| v * x / self.length);
        let curvature = |u: f64| (1. - u) / ((1. - a * u) * (1. - b * u).powi(3));
        let compliance = integral(|u| (1. - u) * curvature(u));
        let scale = d / (x * compliance);
        let n = scale * self.rigidity / (x * x);
        let slope = |u: f64| scale * u * integral(|v| curvature(u * v));
        let t = n * slope(1.);
        let station = x + 0.5 * x * integral(|u| slope(u).powi(2));
        let released = station >= self.length;
        (station.is_finite() && n.is_finite() && t.is_finite()).then_some(Contact {
            force: if released { [0.; 2] } else { [n, t] },
            bend: d,
            station,
            released,
        })
    }

    pub fn rectangular(length: f64, overlap: f64, width: f64, thickness: f64, e: f64) -> Self {
        Self::try_rectangular(length, overlap, width, thickness, e)
            .expect("invalid cantilever geometry or modulus")
    }

    /// Admit a rectangular section and modulus (Pa) before force evaluation.
    pub fn try_rectangular(
        length: f64,
        overlap: f64,
        width: f64,
        thickness: f64,
        e: f64,
    ) -> Option<Self> {
        let rigidity = e * width * thickness.powi(3) / 12.;
        if overlap >= length / 5.
            || ![length, overlap, width, thickness, e, rigidity]
                .iter()
                .all(|x| x.is_finite() && *x > 0.)
        {
            return None;
        }
        Some(Self {
            length,
            overlap,
            rigidity,
        })
    }

    pub fn touch(self, travel: f64, position: [f64; 2]) -> Contact {
        self.try_touch(travel, position)
            .expect("leaf beyond small-slope domain")
    }

    /// A separated contact is valid and transmits zero force. A failed
    /// small-slope approximation is distinct from a physical edge release.
    pub fn try_touch(self, travel: f64, [vertical, lateral]: [f64; 2]) -> Option<Contact> {
        let x = self.length - self.overlap + lateral;
        let gap = travel - vertical;
        if !(self.length > 0.
            && self.length.is_finite()
            && self.rigidity > 0.
            && self.rigidity.is_finite()
            && x.is_finite()
            && x > 0.
            && gap.is_finite()
            && gap < 0.55 * x)
        {
            return None;
        }
        let d = gap.max(0.);
        // U = 3 EI d²/(2 x³). Both force components are -grad U.
        // Integral of half the squared slope gives the lost projection.
        let station = x + 0.6 * d * d / x;
        let normal = 3. * self.rigidity * d / (x * x * x);
        let tangent = 1.5 * normal * d / x;
        if !(station.is_finite() && normal.is_finite() && tangent.is_finite()) {
            return None;
        }
        let released = station >= self.length && d > 0.;
        Some(Contact {
            force: if released { [0.; 2] } else { [normal, tangent] },
            bend: d,
            station,
            released,
        })
    }
}

#[test]
fn g1_inclined_relay_contact_transmits_virtual_work_and_bending_moment() {
    // A follower presses on a 12 mm bronze relay blade. The unloaded
    // blade points along the (12, 5) leg of a 5:12:13 triangle.
    let leaf = Leaf::rectangular(0.012, 0.001, 0.005, 0.0003, 110e9);
    let mount = Mount::linear(5. / 12., [1.; 2]).unwrap();
    let at = [0.0012, 0.0002, 0.0001];
    let energy = |[h, y, x]: [f64; 3]| {
        let arm = 0.011 + (12. * x - 5. * (h - y)) / 13.;
        let bend = (12. * (h - y) + 5. * x) / 13.;
        1.5 * leaf.rigidity * bend * bend / arm.powi(3)
    };
    let [travel, y, x] = at;
    let hit = mount.try_touch(leaf, travel, [y, x]).unwrap();
    let [push, side] = hit.force;
    assert!(push > 0. && side < 0. && !hit.released);
    for (i, force) in [push, -push, -side].into_iter().enumerate() {
        let mut minus = at;
        let mut plus = at;
        minus[i] -= 1e-8;
        plus[i] += 1e-8;
        assert!(((energy(plus) - energy(minus)) / 2e-8 - force).abs() < 1e-8);
    }
    let expected = push * (0.011 * 12. / 13. + x) - side * (0.011 * 5. / 13. + y - travel);
    assert!((mount.bending(leaf, travel, [y, x], hit.force).unwrap() - expected).abs() < 1e-15);
    assert!(mount.try_touch(leaf, -0.001, [0.; 2]).unwrap().force == [0.; 2]);
    assert!(Mount::linear(f64::NAN, [1.; 2]).is_none());
    assert!(Mount::linear(f64::INFINITY, [1.; 2]).is_none());
}

#[test]
fn g1_pawl_at_two_to_one_taper_against_closed_compliance_and_slope_integral() {
    let leaf = Leaf::rectangular(0.02, 0.001, 0.005, 0.001, 80e9);
    assert!(Mount::linear(0., [1., 0.49]).is_none());
    let mount = Mount::linear(0., [0.5, 0.5]).unwrap();
    let x = leaf.length - leaf.overlap;
    let d = 0.003;
    let contact = mount.try_touch(leaf, d, [0.; 2]).unwrap();
    let [normal, tangent] = contact.force;
    // EI(s) = EI(0) * (1 - s / 2L)^4. The exact compliance at x
    // is x³ / (3 EI(0) (1 - x/2L)). Differentiate for shear.
    let a = x / (2. * leaf.length);
    let expected = 3. * leaf.rigidity * (1. - a) * d / x.powi(3);
    let ratio = d * (3. - 2. * a) / (2. * x * (1. - a));
    assert!((normal / expected - 1.).abs() < 2e-8);
    assert!((tangent / (expected * ratio) - 1.).abs() < 2e-8);
    // Independently march from the clamp using midpoint curvatures.
    let step = x / 8192.;
    let mut slope = 0.;
    let mut extra = 0.;
    for i in 0..8192 {
        let u = (i as f64 + 0.5) / 8192.;
        let delta = step * expected * x * (1. - u) / (leaf.rigidity * (1. - a * u).powi(4));
        extra += 0.5 * step * (slope + 0.5 * delta).powi(2);
        slope += delta;
    }
    assert!(((contact.station - x) / extra - 1.).abs() < 1e-7);
    assert!(!contact.released);
    let escaped = mount.try_touch(leaf, 0.006, [0.; 2]).unwrap();
    assert!(escaped.released);
    assert_eq!(mount.bending(leaf, 0.006, [0.; 2], escaped.force), Some(0.));
    // The bound for a 2:1 taper peaks inside the blade. Check it
    // independently at 257 sections, including the clamp and the tip.
    let moment = mount.bending(leaf, d, [0.; 2], contact.force).unwrap();
    let mut largest = 0.0_f64;
    for i in 0..=256 {
        let u = f64::from(i) / 256.;
        let bound = normal * x * (1. + ratio * ratio) * (1. - u) / (1. - a * u).powi(3);
        largest = largest.max(bound);
    }
    assert!(moment >= largest && moment < largest * 1.00001);
    assert!(mount.try_touch(leaf, 0.012, [0.; 2]).is_none());
}

#[test]
fn g1_edge_against_integrated_slope_and_force_against_work() {
    let leaf = Leaf::rectangular(0.006, 0.0003, 0.001, 0.00042, 3.6e9);
    let x = leaf.length - leaf.overlap;
    let d = 0.001;
    let c = leaf.touch(d, [0.; 2]);
    let arc = (0..1000)
        .map(|i| {
            let s = (i as f64 + 0.5) * x / 1000.;
            let slope = c.force[0] * s * (2. * x - s) / (2. * leaf.rigidity);
            (1. + slope * slope / 2.) * x / 1000.
        })
        .sum::<f64>();
    assert!((c.station - arc).abs() < 1e-10);
    for axis in 0..2 {
        let energy = |p| {
            let mut pos = [0.; 2];
            pos[axis] = p;
            let q = leaf.touch(d, pos);
            q.force[0] * q.bend / 2.
        };
        assert!(((energy(-1e-8) - energy(1e-8)) / 2e-8 - c.force[axis]).abs() < 1e-8);
    }
    assert!(!c.released);
    assert!(leaf.touch(0.002, [0.; 2]).released);
    assert_eq!(leaf.touch(-d, [0.; 2]).force, [0.; 2]);
    assert!(leaf.try_touch(0.55 * x, [0.; 2]).is_none());
    assert!(leaf.try_touch(f64::NAN, [0.; 2]).is_none());
    assert!(Leaf::try_rectangular(0.006, 0.0003, 0.001, 0.00042, 0.).is_none());
}

#[test]
fn g1_feed_pawl_underside_wrench_is_the_negative_potential_gradient() {
    let p = Pawl {
        rise_m: 0.014,
        inertia_kg_m2: 1.4e-8,
        stiffness_nm_rad: 0.001,
        preload_nm: 1e-5,
        drag_nm_s: 2e-7,
    };
    let leaf = Leaf::rectangular(0.008, 0.001, 0.002, 0.00035, 2.2e9);
    let at = [0.0003, 0.00002, 0.023];
    let u = |[h, x, theta]: [f64; 3]| {
        let y = h + p.rise_m;
        let r = leaf.length - leaf.overlap + x;
        let (s, c) = theta.sin_cos();
        let d = (c * y - s * r - p.rise_m).max(0.);
        1.5 * leaf.rigidity * d * d / (c * r + s * y).powi(3)
    };
    let (hit, torque) = p.underside(leaf, at[2], -at[0], at[1]).unwrap();
    assert!(torque > 0. && hit.force[0] < 0. && !hit.released);
    for (i, f) in [hit.force[0], hit.force[1], torque].into_iter().enumerate() {
        let eps = if i == 2 { 1e-7 } else { 1e-9 };
        let mut a = at;
        let mut b = at;
        a[i] -= eps;
        b[i] += eps;
        assert!(((u(a) - u(b)) / (2. * eps) - f).abs() < 1e-7 * f.abs());
    }
    assert_eq!(p.underside(leaf, 0., 0.0001, 0.).unwrap().0.force, [0.; 2]);
}

#[test]
fn g0_pawl_waits_for_daylight_then_slips_once_and_seats_before_reuse() {
    let p = Pawl {
        rise_m: 0.014,
        inertia_kg_m2: 1.4e-8,
        stiffness_nm_rad: 0.001,
        preload_nm: 1e-5,
        drag_nm_s: 2e-7,
    };
    let leaf = Leaf::rectangular(0.008, 0.001, 0.002, 0.00035, 2.2e9);
    let mut latch = Return::default();
    let dt = 1. / 48000.;
    assert_eq!(latch.step(p, leaf, -0.001, 0., dt).unwrap().force, [0.; 2]);
    assert!(!latch.ready());
    assert_eq!(latch.step(p, leaf, 0.0001, 0., dt).unwrap().force, [0.; 2]);
    let mut loaded = false;
    let mut slips = 0;
    for i in 0..4800 {
        let h = latch.step(p, leaf, -0.12 * dt * i as f64, 0., dt).unwrap();
        if latch.cleared {
            assert_eq!(h.force, [0.; 2]);
        }
        loaded |= h.force[0] < 0.;
        if h.released {
            assert!(loaded && latch.cleared && !latch.ready());
            slips += 1;
        }
    }
    assert_eq!(slips, 1);
    assert!(latch.ready());
    assert_eq!([latch.joint.angle, latch.joint.speed], [0.; 2]);
}

#[test]
fn g3_static_stiffer_leaf_pushes_farther_and_releases_earlier() {
    let mut last = (0., f64::INFINITY);
    for h in [0.00032, 0.00036, 0.00040, 0.00044] {
        let leaf = Leaf::rectangular(0.006, 0.0003, 0.001, h, 3.6e9);
        // Filament on two equal transverse point stiffnesses. Parametrise
        // the equilibrium path by bend, solve the lateral balance first.
        let old_y = last.0;
        for i in 1..3000 {
            let bend = i as f64 * 1e-6;
            let mut x = 0.;
            for _ in 0..25 {
                let span = leaf.length - leaf.overlap + x;
                x = 4.5 * leaf.rigidity * bend * bend / (span.powi(4) * 1000.);
            }
            let y = 3. * leaf.rigidity * bend / (leaf.length - leaf.overlap + x).powi(3) / 1000.;
            if leaf.touch(y + bend, [y, x]).released {
                assert!(y > last.0 && bend < last.1);
                last = (y, bend);
                break;
            }
        }
        assert!(last.0 > old_y);
    }
}

#[test]
#[should_panic]
fn g0_missing_modulus_refuses() {
    Leaf::rectangular(0.006, 0.0003, 0.001, 0.0004, 0.);
}
