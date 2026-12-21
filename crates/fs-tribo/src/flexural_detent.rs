//! Frictionless unilateral sliding of a filament over a finite leaf spring.
//! A sliding latch, a relay spring and a feeder pawl can all leave a
//! cantilever edge. The caller supplies the relative motion in metres.
//! Euler-Bernoulli point load, first foreshortening term of the elastica
//! (Perng, Smith & Rossing, DAFx 2010, eqs 15-16). No authored release time.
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

impl Leaf {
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
