//! Opening and seating of a slot whose rims do not meet all at once.
//!
//! Across the slot, -1 <= u <= 1, the clearance is
//!
//! g(u) = h + a u + (b + s h)(1/3 - u²),
//!
//! with mean clearance h, tilt a and bow b in metres, and yield s. A
//! tilted rim (a) meets its seat from one end. A bowed rim (b > 0) meets
//! it at both corners first and closes towards the middle, as do a pair
//! of curved leaves, a door seal on a warped jamb or a cupped flap valve.
//! With yield, closing the slot also presses the bow flat. At s = 3/2
//! and b = 0 the corners stay just seated while the middle opens, as in
//! a sealed purse or a duckbill valve. Neither term carries a mean, so h
//! keeps its meaning whatever the shape.
//!
//! A cover, d - c u² where positive, rises from the seat into the slot.
//!
//! Everything here is geometry. Pressure, flow and leaf motion belong to
//! the caller. The integrals are exact on every open or closed interval.
#![deny(unsafe_code)]

/// Tilt and bow of the clearance at h = 0, metres, and the bow gained
/// per metre of mean opening.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rim {
    pub tilt: f64,
    pub bow: f64,
    pub yielding: f64,
}

/// What is open at one mean clearance.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Opening {
    /// Open height averaged over the whole width, metres.
    pub mean: f64,
    /// Open share of the width.
    pub share: f64,
    /// Derivative of `mean` by h. Equal to `share` for a rigid shape.
    pub slope: f64,
    /// Height of the flat slot, as wide as the open part, whose creeping
    /// flow has the same mean speed: the square root of ∫g³ / ∫g.
    pub height: f64,
    /// Derivative of `height` by h.
    pub growth: f64,
}

/// Split [lo, hi] at the real roots of p0 + p1 u + p2 u². Visit the
/// intervals on which the polynomial is positive.
#[inline]
fn positive(p: [f64; 3], lo: f64, hi: f64, mut visit: impl FnMut(f64, f64)) {
    if hi <= lo {
        return;
    }
    let [c, b, a] = p;
    let (mut r, mut s) = (lo, lo);
    if a.abs() * (hi - lo) <= 1e-12 * b.abs() {
        if b != 0. {
            r = -c / b;
        }
    } else {
        let disc = b * b - 4. * a * c;
        if disc > 0. {
            // Avoid subtracting nearly equal numbers.
            let q = -0.5 * (b + disc.sqrt().copysign(b));
            (r, s) = (q / a, if q == 0. { 0. } else { c / q });
        }
    }
    let (r, s) = (r.min(s).clamp(lo, hi), r.max(s).clamp(lo, hi));
    for (x, y) in [(lo, r), (r, s), (s, hi)] {
        let m = 0.5 * (x + y);
        if y > x && c + m * (b + m * a) > 0. {
            visit(x, y);
        }
    }
}

/// Four-point Gauss rule, exact for the sixth-degree products below.
#[inline]
fn gauss<const N: usize>(x: f64, y: f64, f: impl Fn(f64) -> [f64; N]) -> [f64; N] {
    const NODE: [(f64, f64); 2] = [
        (0.339_981_043_584_856_26, 0.652_145_154_862_546_1),
        (0.861_136_311_594_052_6, 0.347_854_845_137_453_85),
    ];
    let (m, r) = (0.5 * (x + y), 0.5 * (y - x));
    let mut sum = [0.; N];
    for (node, weight) in NODE {
        for v in [f(m - r * node), f(m + r * node)] {
            for (s, v) in sum.iter_mut().zip(v) {
                *s += weight * r * v;
            }
        }
    }
    sum
}

impl Rim {
    /// How far the clearance at u moves when the mean moves by one.
    #[inline]
    fn follow(&self, u: f64) -> f64 {
        1. + self.yielding * (1. / 3. - u * u)
    }

    #[inline]
    fn clearance(&self, h: f64) -> [f64; 3] {
        let bow = self.bow + self.yielding * h;
        [h + bow / 3., self.tilt, -bow]
    }

    /// The open part of the slot at mean clearance h.
    pub fn aperture(&self, h: f64, cover: [f64; 2]) -> Opening {
        let whole = self.clearance(h);
        let mut open = Opening::default();
        let mut cube = [0.; 2];
        let mut add = |p: [f64; 3], lo, hi| {
            positive(p, lo, hi, |x, y| {
                let f = |u: f64| u * (p[0] + u * (0.5 * p[1] + u * p[2] / 3.));
                let g = |u: f64| u * (1. + self.yielding * (1. - u * u) / 3.);
                open.mean += 0.5 * (f(y) - f(x));
                open.share += 0.5 * (y - x);
                open.slope += 0.5 * (g(y) - g(x));
                let part = gauss(x, y, |u| {
                    let g = p[0] + u * (p[1] + u * p[2]);
                    [0.5 * g * g * g, 1.5 * g * g * self.follow(u)]
                });
                cube[0] += part[0];
                cube[1] += part[1];
            });
        };
        let [d, c] = cover;
        if d <= 0. {
            add(whole, -1., 1.);
        } else {
            let edge = if c > d { (d / c).sqrt() } else { 1. };
            add(whole, -1., -edge);
            add([whole[0] - d, whole[1], whole[2] + c], -edge, edge);
            add(whole, edge, 1.);
        }
        if open.mean > 0. {
            let square = cube[0] / open.mean;
            open.height = square.sqrt();
            open.growth = (cube[1] - square * open.slope) / (2. * open.mean * open.height);
        }
        open
    }

    /// Seating on an elastic bed that resists with the square of the local
    /// indentation p. Returns the width averages of p² g' and 2 p g'²,
    /// g' = dg/dh: the force that does work on h, and how fast it grows
    /// as the slot shuts further.
    pub fn overlap(&self, h: f64) -> [f64; 2] {
        let p = self.clearance(h).map(|v| -v);
        let mut sum = [0.; 2];
        positive(p, -1., 1., |x, y| {
            let part = gauss(x, y, |u| {
                let depth = p[0] + u * (p[1] + u * p[2]);
                let w = self.follow(u);
                [0.5 * depth * depth * w, depth * w * w]
            });
            sum[0] += part[0];
            sum[1] += part[1];
        });
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Midpoint strips, knowing nothing of roots. Open height, share and
    /// slope, then seating force and stiffness from stored energy p³/3.
    fn strips(r: Rim, h: f64, [d, c]: [f64; 2]) -> [f64; 5] {
        let n = 200_000;
        let e = 1e-7;
        let mut s = [0.; 5];
        for i in 0..n {
            let u = 2. * (i as f64 + 0.5) / n as f64 - 1.;
            let g = |h: f64| h + r.tilt * u + (r.bow + r.yielding * h) * (1. / 3. - u * u);
            let lift = if d > 0. { (d - c * u * u).max(0.) } else { 0. };
            let open = (g(h) - lift).max(0.);
            s[0] += open;
            s[1] += f64::from(open > 0.);
            s[2] += if open > 0. {
                (g(h + e) - g(h - e)) / (2. * e)
            } else {
                0.
            };
            let energy = |h: f64| (-g(h)).max(0.).powi(3) / 3.;
            let (a, b, c) = (energy(h - e), energy(h), energy(h + e));
            s[3] += (a - c) / (2. * e);
            s[4] += (a - 2. * b + c) / (e * e);
        }
        s.map(|v| v / n as f64)
    }

    #[test]
    fn warped_door_seal() {
        // A bowed and tilted seal strip closing on a flat jamb, stiff or
        // pressed flat on the way, with and without a bead under it.
        for (tilt, bow, yielding) in [
            (0., 0., 0.),
            (1e-4, 0., 0.),
            (0., 4e-4, 0.),
            (1e-4, 4e-4, 0.),
            (-3e-4, 1e-4, 1.),
            (1e-4, -2e-4, 0.5),
            (0., 1.6e-4, 1.05),
        ] {
            let r = Rim {
                tilt,
                bow,
                yielding,
            };
            for h in [-5e-4, -1.2e-4, -3e-5, 0., 2e-5, 9e-5, 2.1e-4, 6e-4] {
                for cover in [[0., 0.], [1.3e-4, 5e-4], [2e-4, 1e-4]] {
                    let [mean, share, slope, ..] = strips(r, h, cover);
                    let o = r.aperture(h, cover);
                    assert!(
                        (o.mean - mean).abs() < 2e-9,
                        "{r:?} {h} {cover:?}: {o:?} {mean}"
                    );
                    assert!(
                        (o.share - share).abs() < 3e-5,
                        "{r:?} {h} {cover:?}: {o:?} {share}"
                    );
                    assert!(
                        (o.slope - slope).abs() < 5e-5,
                        "{r:?} {h} {cover:?}: {o:?} {slope}"
                    );
                }
                let [.., force, stiffness] = strips(r, h, [0.; 2]);
                let [x, y] = r.overlap(h);
                assert!((x - force).abs() < 2e-12, "{r:?} {h}: {x} {force}");
                // Second differences blur the kink at first touch over 1e-7 m.
                assert!((y - stiffness).abs() < 1e-7, "{r:?} {h}: {y} {stiffness}");
            }
        }
    }

    #[test]
    fn half_shut_flap_leaks_as_two_thirds_of_its_crown() {
        // With both corners just seated the open section is a parabola:
        // mean height is 2/3 of the crown. No code above states this.
        let r = Rim {
            bow: 3e-4,
            ..Rim::default()
        };
        let o = r.aperture(2e-4, [0.; 2]);
        assert!((o.mean - 2e-4).abs() < 1e-18 && (o.share - 1.).abs() < 1e-12);
        let o = r.aperture(-2.5e-5, [0.; 2]);
        // Crown 7.5e-5 = b U², so U = 1/2 and the mean is 2 b U³ / 3.
        assert!((o.share - 0.5).abs() < 1e-12 && (o.mean - 2. * 3e-4 / 24.).abs() < 1e-18);
        // The planted wrong law, a flat slot, must not pass.
        assert!((Rim::default().aperture(-2.5e-5, [0.; 2]).mean - o.mean).abs() > 1e-5);
    }

    #[test]
    fn oil_leaks_through_a_cupped_flap_as_through_its_crown() {
        // Creeping flow through a parabolic lens of crown c: ∫g³ / ∫g is
        // (16/35) c³ / ((2/3) c) = (24/35) c², however little of the width
        // is still open. The width mean would say c² times (2 share / 3)².
        let r = Rim {
            bow: 3e-4,
            ..Rim::default()
        };
        for h in [-7.5e-5, -2.5e-5, 0., 1.9e-4] {
            let o = r.aperture(h, [0.; 2]);
            let wanted = (24_f64 / 35.).sqrt();
            assert!((o.height - wanted * (h + 1e-4)).abs() < 1e-15, "{h}: {o:?}");
            assert!((o.growth - wanted).abs() < 1e-9, "{h}: {o:?}");
            assert!(o.height > 1.2 * o.mean, "{h}: the width mean must not pass");
        }
        // A pressed arch keeps its corners open. Compare plain strips.
        let r = Rim {
            bow: 1e-4,
            yielding: 0.7,
            ..Rim::default()
        };
        let strips = |h: f64| {
            let (mut flow, mut area) = (0., 0.);
            for i in 0..100_000 {
                let u = 2. * (i as f64 + 0.5) / 1e5 - 1.;
                let g = (h + (r.bow + r.yielding * h) * (1. / 3. - u * u)).max(0.);
                flow += g * g * g;
                area += g;
            }
            (flow / area).sqrt()
        };
        for h in [4e-5, 3e-4] {
            let o = r.aperture(h, [0.; 2]);
            let slope = (strips(h + 1e-7) - strips(h - 1e-7)) / 2e-7;
            assert!((o.height - strips(h)).abs() < 1e-11, "{h}: {o:?}");
            assert!((o.growth - slope).abs() < 1e-4, "{h}: {o:?} {slope}");
        }
    }

    #[test]
    fn purse_seated_at_its_corners_shuts_all_at_once() {
        // Corners that never part from the seat: the lens keeps its shape,
        // so the whole width stays open down to zero and nothing overlaps.
        let r = Rim {
            yielding: 1.5,
            ..Rim::default()
        };
        for h in [1e-6, 1e-4, 3e-4] {
            let o = r.aperture(h, [0.; 2]);
            assert!((o.mean - h).abs() < 1e-18 && (o.share - 1.).abs() < 1e-9);
            assert!((o.slope - 1.).abs() < 1e-9 && r.overlap(h) == [0.; 2]);
        }
        assert!(r.aperture(-1e-6, [0.; 2]) == Opening::default());
    }
}
