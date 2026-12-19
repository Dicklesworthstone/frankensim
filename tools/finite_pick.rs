//! Frictionless unilateral sliding of a filament over a finite leaf spring.
//! Also describes a cam follower leaving a cantilever detent. SI throughout.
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
        assert!(
            [length, overlap, width, thickness, e]
                .iter()
                .all(|x| x.is_finite() && *x > 0.)
        );
        assert!(overlap < length / 5.);
        Self {
            length,
            overlap,
            rigidity: e * width * thickness.powi(3) / 12.,
        }
    }

    pub fn touch(self, travel: f64, [vertical, lateral]: [f64; 2]) -> Contact {
        let x = self.length - self.overlap + lateral;
        let d = (travel - vertical).max(0.);
        assert!(x > 0. && d < 0.55 * x, "leaf beyond small-slope domain");
        // U = 3 EI d²/(2 x³). Both force components are -grad U.
        // Integral of half the squared slope gives the lost projection.
        let station = x + 0.6 * d * d / x;
        let normal = 3. * self.rigidity * d / (x * x * x);
        let released = station >= self.length && d > 0.;
        Contact {
            force: if released {
                [0.; 2]
            } else {
                [normal, 1.5 * normal * d / x]
            },
            bend: d,
            station,
            released,
        }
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
