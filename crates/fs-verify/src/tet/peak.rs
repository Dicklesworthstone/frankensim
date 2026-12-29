//! A guaranteed upper limit on the temperature at every point of a heated body.
//!
//! An energy bound cannot bound a point value in 3-D, but a point value can be
//! written exactly as an average plus a known number. Take a point x on a flat
//! heated face, a ball of radius R around it that meets no other part of the
//! surface, constant k inside, and with t = r/R
//!   w(r)   = 105/(32 pi R^3) (1-t^2)^2,        integral of w over the ball = 1,
//!   Phi(r) = 1/(4 pi R) [1/t - 35/16 + (35 t^2 - 21 t^4 + 5 t^6)/16].
//! Then -lap Phi = delta_x - w, and Phi and its slope vanish at r = R. Green's
//! identity on the half-ball inside the body gives
//!   T(x) = 2 int w T + (2/k) (int Phi q + int_face Phi g),
//! q the heat source, g the flux ENTERING through the face. For a corner of p
//! mutually perpendicular flat faces, and for a point some way off them, 2w and
//! 2Phi become the sums over the 2^p mirror images of x, on the body's side of
//! those faces. There an image's ball stays inside the ball itself. Beyond them it
//! reaches farther out, to where the body may go on across a slot, and counts for
//! nothing. Phi >= 0, so replacing g and q by upper bounds keeps an upper limit.
//!
//! The average is a bounded functional. With e = T-v for the supplied field v,
//! its error int W e is bounded by an equilibrated dual (`goal`). The dual
//! equation carries the cellwise constants a, not W itself. The difference acts
//! like a flux of size at most (d/pi) |W - a| / sqrt(k) in each cell of diameter
//! d (Payne-Weinberger), which joins the dual defect in the same product.
//!
//! A few averaging points serve the whole surface. Moving a ball from h to x
//! moves its weight, div(sigma) = W_h - W_x with sigma = int_0^1 W_{x+s d} d ds
//! and d = h-x. For shares l_i >= 0 that sum to 1, with equal balls,
//!   int W_x e - sum l_i int W_{h_i} e = int sum l_i sigma_i . grad e,
//!   |sum l_i sigma_i|^2 = 2^p 35/(22 pi R^3) sum_ij l_i l_j (d_i . d_j)
//!                         int_0^1 int_0^1 c(|s d_i - t d_j|/2R) ds dt,
//!   c(v) = (1-v)^6 (1 + 6v + 41v^2/3 + 12v^3 + 5v^4 + 5v^5/6),
//! c the normalized overlap of two balls' weights. Points on opposite sides
//! cancel to first order. sqrt(k) |grad e| over the cells met is at most half
//! their own part of the energy majorant plus half the whole
//! (`goal::defect_product`). The balls along every segment from h_i to x must
//! see only the same mirror planes: then sigma, extended evenly, crosses none.
//!
//! Where the maximum can be: if q = 0 and L is at least every reference and
//! prescribed temperature and at least T on all faces that heat enters, then
//! testing the weak form with (T-L)+ gives T <= L everywhere. So covering the
//! heated faces covers the body. Triangles are split until the loose terms are
//! below the tolerance; the largest value over the cover is the limit. Stopping
//! early gives a wider limit, never a wrong one.
//!
//! The same identity bounds the temperature AT an averaging point from below, with
//! the heat that surely enters and the strongest cooling the limit allows; the
//! highest such value is a floor for the hottest temperature.
//!
//! Not covered, and refused by name: heat generated inside the body, cooling
//! imposed as a flux, tensor conductivity at a heated face, and heated faces
//! that touch a slanted face, a re-entrant edge, a joint, another material or a
//! prescribed temperature. The limit holds for the stated linear problem on the
//! stated polyhedron; it says nothing of CAD tolerance or model error.
use super::geometry::Vector;
use super::*;
use crate::interval::{down, up};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

/// Work limits and the aim of one peak-limit search.
#[derive(Debug, Clone, Copy)]
pub struct PeakBudget {
    pub flux: FluxBudget,
    /// Dual solves, one per averaging point.
    pub max_duals: usize,
    /// Surface patches evaluated.
    pub max_patches: usize,
    /// Stop once splitting further could gain less than this, K.
    pub tolerance: f64,
    /// A heated point whose largest admissible ball is smaller than this, m, is
    /// refused rather than chased with ever smaller balls.
    pub min_radius: f64,
}

/// What keeps the averaging ball at a heated point from growing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeakBlocker {
    /// A face that is not perpendicular to a coordinate axis.
    SlantedFace,
    /// An edge or corner that is not a plain outside corner of flat faces.
    Edge,
    PrescribedTemperature,
    Joint,
    MaterialChange,
    TensorConductivity,
}
impl std::fmt::Display for PeakBlocker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::SlantedFace => "a face that is not perpendicular to a coordinate axis",
            Self::Edge => "an inside corner or a second parallel face",
            Self::PrescribedTemperature => "a face with a prescribed temperature",
            Self::Joint => "a joint",
            Self::MaterialChange => "a change of material",
            Self::TensorConductivity => "a direction-dependent conductivity",
        })
    }
}

/// `E` is the refusal of the caller's dual solver.
#[derive(Debug, Clone, PartialEq)]
pub enum PeakError<E> {
    Verification(TetError),
    Dual(E),
    /// No usable ball at this heated point.
    Blocked {
        blocker: PeakBlocker,
        at: [f64; 3],
    },
}
impl<E> From<TetError> for PeakError<E> {
    fn from(error: TetError) -> Self {
        Self::Verification(error)
    }
}
impl<E: std::fmt::Display> std::fmt::Display for PeakError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Verification(error) => write!(f, "{error}"),
            Self::Dual(error) => write!(f, "dual solve for the peak limit: {error}"),
            Self::Blocked { blocker, at } => write!(
                f,
                "no averaging ball fits at the heated point ({:e}, {:e}, {:e}) m: it touches {blocker}",
                at[0], at[1], at[2]
            ),
        }
    }
}
impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for PeakError<E> {}

/// One averaging point and the dual field used there. Any finite dual with a
/// zero prescribed trace is admissible; a poor one only widens the limit.
#[derive(Debug, Clone, PartialEq)]
pub struct PeakHub {
    pub center: [f64; 3],
    pub radius: f64,
    pub dual: Vec<f64>,
}

/// Everything needed to establish the limit again without a solver.
#[derive(Debug, Clone, PartialEq)]
pub struct PeakCertificate {
    pub upper: f64,
    pub hubs: Vec<PeakHub>,
}

/// The limit and the terms that make it up where it is attained.
#[derive(Debug, Clone)]
pub struct PeakLimit {
    /// No point of the body is hotter than this, K.
    pub upper: f64,
    /// Some point of the body is at least this hot, K.
    pub lower: f64,
    /// No point is colder than this, K: the coldest surroundings.
    pub coldest: f64,
    /// Highest value of the supplied field, K. Not a bound.
    pub candidate_max: f64,
    /// Center of the surface patch that sets the limit; `None` when no heat
    /// enters and the limit is the hottest surrounding temperature.
    pub at: Option<[f64; 3]>,
    pub radius: f64,
    /// Highest average of the supplied field over a ball centered in the patch, K.
    pub average: f64,
    /// Known contribution of the entering heat, K.
    pub known: f64,
    /// Bound on the error of that average, K.
    pub error: f64,
    /// Remaining looseness of the cover, K.
    pub loose: f64,
    pub tolerance_met: bool,
    pub patches: usize,
    pub energy_error_upper: f64,
    pub certificate: PeakCertificate,
}

fn point(p: [f64; 3]) -> Vector {
    p.map(Iv::point)
}
fn hi(x: Iv) -> Result<f64, TetError> {
    if x.is_unbounded() {
        Err(TetError::Unbounded)
    } else {
        Ok(x.hi)
    }
}
/// f64 PI is below pi and its successor above.
fn pi() -> Iv {
    Iv {
        lo: std::f64::consts::PI,
        hi: up(std::f64::consts::PI),
    }
}
fn ratio(a: f64, b: f64) -> Iv {
    Iv::point(a).div_pos(Iv::point(b))
}
fn length(v: Vector) -> Iv {
    dot(v, v).sqrt()
}

// ---------------------------------------------------------------- the weight

/// Phi(r) 4 pi R at t = r/R; decreasing and nonnegative on (0,1].
fn potential(t: Iv) -> Iv {
    let s = t.sq();
    let poly = s.mul(Iv::point(35.0).sub(s.mul(Iv::point(21.0).sub(s.mul(Iv::point(5.0))))));
    Iv::point(1.0)
        .div_pos(t)
        .sub(ratio(35.0, 16.0))
        .add(poly.div_pos(Iv::point(16.0)))
}
/// int_t^1 of s Phi(s) 4 pi R ds: a uniform flux through a mirror plane at
/// distance t R from x contributes R times this over k.
fn plane_factor(t: Iv) -> Iv {
    let s = t.sq();
    let lower = t.sub(s.mul(ratio(35.0, 32.0))).add(
        s.sq()
            .mul(ratio(35.0, 4.0).sub(s.mul(ratio(7.0, 2.0).sub(s.mul(ratio(5.0, 8.0))))))
            .div_pos(Iv::point(16.0)),
    );
    let value = ratio(35.0, 128.0).sub(lower);
    Iv {
        lo: value.lo.max(0.0),
        hi: value.hi.max(0.0),
    }
}

/// Overlap of two equal balls' weights at center distance 2R v, 1 at v = 0;
/// decreasing, and zero from v = 1 on.
fn overlap(v: Iv) -> Iv {
    let at = |v: f64| {
        let v = Iv::point(v.clamp(0.0, 1.0));
        let poly = [
            ratio(5.0, 6.0),
            Iv::point(5.0),
            Iv::point(12.0),
            ratio(41.0, 3.0),
            Iv::point(6.0),
            Iv::point(1.0),
        ]
        .into_iter()
        .reduce(|sum, c| sum.mul(v).add(c))
        .unwrap_or(Iv::zero());
        let cube = Iv::point(1.0).sub(v);
        cube.sq().mul(cube).sq().mul(poly)
    };
    Iv {
        lo: at(v.hi).lo.max(0.0),
        hi: at(v.lo).hi.min(1.0),
    }
}
/// int_0^1 int_0^1 c(|s a - t b|/2R) ds dt by midpoints. Every second derivative
/// of c(|z|/2R) in z is at most 11/(3 R^2), the energy of the weight's slope.
fn shared_way(a: Vector, b: Vector, radius: Iv) -> Iv {
    const N: usize = 8;
    let twice = radius.scale_pos(2.0);
    let slot = |i: usize| (i as f64 + 0.5) / N as f64;
    let mut sum = Iv::zero();
    for i in 0..N {
        for j in 0..N {
            let gap = std::array::from_fn(|d| a[d].scale_pos(slot(i)).sub(b[d].scale_pos(slot(j))));
            sum = sum.add(overlap(length(gap).div_pos(twice)));
        }
    }
    let rest = length(a)
        .add(length(b))
        .div_pos(radius)
        .sq()
        .mul(ratio(11.0, 72.0 * (N * N) as f64));
    let mean = sum.div_pos(Iv::point((N * N) as f64));
    Iv {
        lo: mean.sub(rest).lo.max(0.0),
        hi: mean.add(rest).hi.min(1.0),
    }
}
/// The same integral for a way with itself, and with a ball that stays at its
/// start. On a way of length L >= 2R the overlap ends, and with q = 2R/L they are
/// 2q (int c - q int v c) and q int c, where int c = 77/240 and int v c = 5/78
/// over 0..1. The midpoints' allowance would grow with (L/R)^2.
fn own_way(way: Vector, radius: Iv) -> [Iv; 2] {
    let (long, twice) = (length(way), radius.scale_pos(2.0));
    if long.lo < twice.hi {
        return [way, [Iv::zero(); 3]].map(|other| shared_way(way, other, radius));
    }
    let q = twice.div_pos(long);
    let all = ratio(77.0, 240.0);
    [
        q.mul(all.sub(q.mul(ratio(5.0, 78.0)))).scale_pos(2.0),
        q.mul(all),
    ]
}
/// Shares that make sum l_i error_i + scale sqrt(l'Gl) small. Any shares give a
/// valid bound, so this is ordinary arithmetic: move weight between the best and
/// the worst point as long as it pays.
fn apportion(errors: &[f64], gram: &[Vec<f64>], scale: f64) -> Vec<f64> {
    let n = errors.len();
    let alone = |i: usize| errors[i] + scale * gram[i][i].max(0.0).sqrt();
    let first = (0..n).fold(0, |a, b| if alone(b) < alone(a) { b } else { a });
    let mut share = vec![0.0; n];
    share[first] = 1.0;
    for _ in 0..40 {
        let pull: Vec<f64> = gram
            .iter()
            .map(|row| row.iter().zip(&share).map(|(g, l)| g * l).sum())
            .collect();
        let square: f64 = pull
            .iter()
            .zip(&share)
            .map(|(p, l)| p * l)
            .sum::<f64>()
            .max(0.0);
        if square <= 0.0 {
            break;
        }
        let slope: Vec<f64> = (0..n)
            .map(|i| errors[i] + scale * pull[i] / square.sqrt())
            .collect();
        let to = (0..n).fold(0, |a, b| if slope[b] < slope[a] { b } else { a });
        let from = (0..n).filter(|&i| share[i] > 0.0).fold(first, |a, b| {
            if share[a] <= 0.0 || slope[b] > slope[a] {
                b
            } else {
                a
            }
        });
        if slope[from] - slope[to] <= 1e-9 * slope[from].abs() {
            break;
        }
        let (tilt, bend) = (
            pull[to] - pull[from],
            gram[to][to] - 2.0 * gram[to][from] + gram[from][from],
        );
        let value = |t: f64| {
            t * (errors[to] - errors[from])
                + scale * (square + 2.0 * t * tilt + t * t * bend).max(0.0).sqrt()
        };
        let (mut low, mut high) = (0.0, share[from]);
        for _ in 0..40 {
            let (a, b) = (low + (high - low) / 3.0, high - (high - low) / 3.0);
            if value(a) <= value(b) {
                high = b;
            } else {
                low = a;
            }
        }
        let step = if value(share[from]) <= value(low) {
            share[from]
        } else {
            low
        };
        share[to] += step;
        share[from] = if step == share[from] {
            0.0
        } else {
            share[from] - step
        };
    }
    share
}

/// Exact simplex integrals of (sum Q_ij l_i l_j)^2 and its square, as
/// fractions of the volume: int l^a = V 3! prod(a_i!)/(3+|a|)!.
struct Quadratic {
    /// For each pair of the ten quadratic monomials, the quartic they form.
    quartic: [[usize; 10]; 10],
    mass: Vec<Iv>,
    first: Vec<[Iv; 4]>,
    square: Vec<Vec<Iv>>,
}
const PAIRS: [(usize, usize); 10] = [
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 1),
    (1, 2),
    (1, 3),
    (2, 2),
    (2, 3),
    (3, 3),
];
impl Quadratic {
    fn new() -> Self {
        let factorial = |n: usize| (1..=n).map(|v| v as f64).product::<f64>();
        let moment = |a: [usize; 4]| {
            // Every factor and product here is an integer below 2^53.
            let degree: usize = a.iter().sum();
            ratio(
                6.0 * a.iter().map(|&n| factorial(n)).product::<f64>(),
                factorial(degree + 3),
            )
        };
        let mut exponents = Vec::<[usize; 4]>::new();
        let mut quartic = [[0; 10]; 10];
        for (a, &(i, j)) in PAIRS.iter().enumerate() {
            for (b, &(k, l)) in PAIRS.iter().enumerate() {
                let mut e = [0; 4];
                for v in [i, j, k, l] {
                    e[v] += 1;
                }
                quartic[a][b] = exponents.iter().position(|x| *x == e).unwrap_or_else(|| {
                    exponents.push(e);
                    exponents.len() - 1
                });
            }
        }
        let mass = exponents.iter().map(|&e| moment(e)).collect();
        let first = exponents
            .iter()
            .map(|&e| {
                std::array::from_fn(|i| {
                    let mut e = e;
                    e[i] += 1;
                    moment(e)
                })
            })
            .collect();
        let square = exponents
            .iter()
            .map(|&a| {
                exponents
                    .iter()
                    .map(|&b| moment(std::array::from_fn(|i| a[i] + b[i])))
                    .collect()
            })
            .collect();
        Self {
            quartic,
            mass,
            first,
            square,
        }
    }
    fn polynomial(&self, q: &[Iv; 10]) -> Vec<Iv> {
        let mut poly = vec![Iv::zero(); self.mass.len()];
        for a in 0..10 {
            for b in a..10 {
                let mut term = q[a].mul(q[b]);
                if a != b {
                    term = term.scale_pos(2.0);
                }
                let slot = &mut poly[self.quartic[a][b]];
                *slot = slot.add(term);
            }
        }
        poly
    }
}

/// Integrals over one cell of the part of one image's weight that lies in
/// subcells proved to be inside its ball.
#[derive(Clone, Copy)]
struct Share {
    mass: Iv,
    centred: Iv,
    square: Iv,
}
impl Share {
    fn zero() -> Self {
        Self {
            mass: Iv::zero(),
            centred: Iv::zero(),
            square: Iv::zero(),
        }
    }
}

/// Subcells smaller than this fraction of R are left out when cut by the
/// sphere; the weight they carry enters the limit as `missing`.
const PATCH_RESOLUTION: f64 = 0.36;
const HUB_RESOLUTION: f64 = 0.10;
/// A heated rectangle is checked for flat balls in at most two to this many
/// pieces, a way outside of one in at most two to that many.
const SHEET_HALVINGS: usize = 16;
const WAY_HALVINGS: usize = 4;
/// Patches served by the averaging points in one search: a thin plate needs
/// small ones.
const MAX_LINKED: usize = 20_000;

struct Resolver<'a> {
    rule: &'a Quadratic,
    /// Cell corners relative to the image center, in units of R.
    corners: [Vector; 4],
    approx: [[f64; 3]; 4],
    /// Field minus the base temperature at the corners.
    values: [Iv; 4],
    /// Planes the cell reaches across, in the same units: axis, whether the body
    /// lies above, place. Only the part on the body's side counts.
    planes: &'a [(usize, bool, Iv)],
    resolution: f64,
    square: bool,
}
impl Resolver<'_> {
    fn add(&self, at: [[f64; 4]; 4], fraction: f64, share: &mut Share) {
        let p = at.map(|b| {
            (0..4).fold([0.0; 3], |s, i| {
                std::array::from_fn(|d| s[d] + b[i] * self.approx[i][d])
            })
        });
        let mid: [f64; 3] = std::array::from_fn(|d| 0.25 * p.iter().map(|v| v[d]).sum::<f64>());
        let norm = |v: [f64; 3]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let size = p
            .iter()
            .map(|v| norm(std::array::from_fn(|d| v[d] - mid[d])))
            .fold(0.0, f64::max);
        // Leaving a subcell out is always safe, so these tests need no rounding.
        if norm(mid) - size >= 1.0
            || self.planes.iter().any(|&(d, above, at)| {
                p.iter()
                    .all(|v| if above { v[d] <= at.hi } else { v[d] >= at.lo })
            })
        {
            return;
        }
        if p.iter().all(|&v| norm(v) < 1.0) {
            let exact = at.map(|b| {
                (0..4).fold([Iv::zero(); 3], |s, i| {
                    if b[i] == 0.0 {
                        s
                    } else {
                        std::array::from_fn(|d| s[d].add(self.corners[i][d].scale_pos(b[i])))
                    }
                })
            });
            let inner = |v: &Vector| {
                self.planes.iter().all(|&(d, above, at)| {
                    if above {
                        v[d].lo >= at.hi
                    } else {
                        v[d].hi <= at.lo
                    }
                })
            };
            // Ball and half-spaces are convex: four corners inside put the subcell inside.
            if exact.iter().all(|v| dot(*v, *v).hi <= 1.0 && inner(v)) {
                self.integrate(&exact, at, fraction, share);
                return;
            }
        }
        if size <= self.resolution {
            return;
        }
        let mean =
            |i: usize, j: usize| std::array::from_fn::<f64, 4, _>(|c| 0.5 * (at[i][c] + at[j][c]));
        let [a, b, c, d] = at;
        let (ab, ac, ad, bc, bd, cd) = (
            mean(0, 1),
            mean(0, 2),
            mean(0, 3),
            mean(1, 2),
            mean(1, 3),
            mean(2, 3),
        );
        for child in [
            [a, ab, ac, ad],
            [ab, b, bc, bd],
            [ac, bc, c, cd],
            [ad, bd, cd, d],
            [ab, ac, ad, bd],
            [ab, ac, bc, bd],
            [ac, ad, bd, cd],
            [ac, bc, bd, cd],
        ] {
            // Red refinement: eight children of exactly equal volume.
            self.add(child, 0.125 * fraction, share);
        }
    }
    fn integrate(&self, p: &[Vector; 4], at: [[f64; 4]; 4], fraction: f64, share: &mut Share) {
        // 1 - r^2/R^2 = sum_ij l_i l_j (1 - p_i.p_j) because sum l_i = 1.
        let q = PAIRS.map(|(i, j)| {
            let entry = Iv::point(1.0).sub(if i == j {
                dot(p[i], p[i])
            } else {
                dot(p[i], p[j])
            });
            if i == j { entry } else { entry.scale_pos(2.0) }
        });
        let poly = self.rule.polynomial(&q);
        let mut mass = Iv::zero();
        let mut first = [Iv::zero(); 4];
        for (m, &c) in poly.iter().enumerate() {
            mass = mass.add(c.mul(self.rule.mass[m]));
            for i in 0..4 {
                first[i] = first[i].add(c.mul(self.rule.first[m][i]));
            }
        }
        share.mass = share.mass.add(mass.scale_pos(fraction));
        for i in 0..4 {
            let value = (0..4).fold(Iv::zero(), |s, c| {
                if at[i][c] == 0.0 {
                    s
                } else {
                    s.add(self.values[c].scale_pos(at[i][c]))
                }
            });
            share.centred = share.centred.add(value.mul(first[i]).scale_pos(fraction));
        }
        if self.square {
            let mut square = Iv::zero();
            for (a, &x) in poly.iter().enumerate() {
                for (b, &y) in poly.iter().enumerate().skip(a) {
                    let term = x.mul(y).mul(self.rule.square[a][b]);
                    square = square.add(if a == b { term } else { term.scale_pos(2.0) });
                }
            }
            share.square = share.square.add(square.scale_pos(fraction));
        }
    }
}

// ------------------------------------------------------------ flat surroundings

/// The solid lies on the `inward` side of the plane x[axis] = at.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Mirror {
    axis: usize,
    at: f64,
    above: bool,
}
impl Mirror {
    fn admits(&self, p: &[f64; 3]) -> bool {
        if self.above {
            p[self.axis] >= self.at
        } else {
            p[self.axis] <= self.at
        }
    }
    fn distance(&self, p: &[f64; 3]) -> Iv {
        let d = Iv::point(p[self.axis]).sub(Iv::point(self.at));
        let d = if self.above { d } else { signed(d, -1.0) };
        Iv {
            lo: d.lo.max(0.0),
            hi: d.hi.max(0.0),
        }
    }
}
struct Wall {
    vertices: [[f64; 3]; 3],
    area: Iv,
    /// The plane and an upper bound on the flux entering through it, W/m^2.
    mirror: Result<(Mirror, f64), PeakBlocker>,
    /// Flux that enters for certain, and the film that may cool the face.
    heating: f64,
    film: Option<(f64, f64)>,
}
impl Wall {
    /// A lower bound on the distance from `c` to the triangle: its support
    /// along one direction, chosen from the approximate closest point.
    fn distance(&self, c: &[f64; 3]) -> f64 {
        let near = closest(&self.vertices, c);
        let n: [f64; 3] = std::array::from_fn(|d| near[d] - c[d]);
        let scale = n.iter().fold(0.0f64, |s, v| s.max(v.abs()));
        if scale == 0.0 || !scale.is_finite() {
            return 0.0;
        }
        let n = point(n.map(|v| v / scale));
        let size = length(n);
        let support = self
            .vertices
            .iter()
            .map(|v| dot(n, sub(point(*v), point(*c))).div_pos(size).lo)
            .fold(f64::INFINITY, f64::min);
        if support.is_finite() {
            support.max(0.0)
        } else {
            0.0
        }
    }
}

impl Wall {
    /// Whether the triangle surely meets the open ball. The areas opposite its
    /// corners, seen from the approximate closest point, are weights: rounded or
    /// not, they name a point of the triangle.
    fn enters(&self, c: &[f64; 3], radius: f64) -> bool {
        let near = closest(&self.vertices, c);
        let weights: [Iv; 3] = std::array::from_fn(|i| {
            let side = |k: usize| -> [f64; 3] {
                std::array::from_fn(|d| self.vertices[(i + k) % 3][d] - near[d])
            };
            let (a, b) = (side(1), side(2));
            let twice: f64 = (0..3)
                .map(|d| {
                    let (e, f) = ((d + 1) % 3, (d + 2) % 3);
                    (a[e] * b[f] - a[f] * b[e]).powi(2)
                })
                .sum();
            Iv::point(twice.sqrt())
        });
        let total = weights.iter().fold(Iv::zero(), |s, w| s.add(*w));
        if !(total.lo > 0.0 && total.hi.is_finite()) {
            return false;
        }
        let way: Vector = std::array::from_fn(|d| {
            (0..3)
                .fold(Iv::zero(), |s, i| {
                    let v = Iv::point(self.vertices[i][d]).sub(Iv::point(c[d]));
                    s.add(v.mul(weights[i]))
                })
                .div_pos(total)
        });
        length(way).hi < radius
    }
}

/// Closest point of a triangle, in plain arithmetic: only a direction or a guess
/// is taken from it.
fn closest(t: &[[f64; 3]; 3], p: &[f64; 3]) -> [f64; 3] {
    let minus = |a: &[f64; 3], b: &[f64; 3]| -> [f64; 3] { std::array::from_fn(|d| a[d] - b[d]) };
    let inner = |a: &[f64; 3], b: &[f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let along = |a: &[f64; 3], ab: &[f64; 3], s: f64, ac: &[f64; 3], u: f64| -> [f64; 3] {
        std::array::from_fn(|d| a[d] + s * ab[d] + u * ac[d])
    };
    let (ab, ac, ap) = (minus(&t[1], &t[0]), minus(&t[2], &t[0]), minus(p, &t[0]));
    let (d1, d2) = (inner(&ab, &ap), inner(&ac, &ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return t[0];
    }
    let bp = minus(p, &t[1]);
    let (d3, d4) = (inner(&ab, &bp), inner(&ac, &bp));
    if d3 >= 0.0 && d4 <= d3 {
        return t[1];
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return along(&t[0], &ab, d1 / (d1 - d3), &ac, 0.0);
    }
    let cp = minus(p, &t[2]);
    let (d5, d6) = (inner(&ab, &cp), inner(&ac, &cp));
    if d6 >= 0.0 && d5 <= d6 {
        return t[2];
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return along(&t[0], &ab, 0.0, &ac, d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 >= d3 && d5 >= d6 {
        let u = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return along(&t[1], &minus(&t[2], &t[1]), u, &ac, 0.0);
    }
    let denominator = va + vb + vc;
    along(&t[0], &ab, vb / denominator, &ac, vc / denominator)
}

struct Flat {
    reach: f64,
    mirrors: Vec<Mirror>,
    blocker: Option<PeakBlocker>,
}

struct Patch {
    corners: [[f64; 3]; 3],
    plane: Mirror,
    center: [f64; 3],
    size: f64,
    upper: f64,
    /// Highest corner value of the candidate on the original face: decides
    /// where to look first.
    guess: f64,
    field: Option<Field>,
    link: Option<Link>,
    /// How many averaging points were known when `link` was chosen.
    seen: usize,
    /// Whether the patch it was cut from already needed its averages.
    fine: bool,
    /// The terms that gave `upper`, its own or those of the patch it was cut from.
    because: Option<(Field, Link)>,
}
/// The averages of the supplied field over the balls centered in a patch, below
/// the base temperature, and the known term. The coarse form takes the field's
/// highest value near the patch: enough to set most patches aside.
#[derive(Clone, Copy)]
struct Field {
    fine: bool,
    average: f64,
    known: f64,
    loose: f64,
}
/// What the averaging points prove about the error of those averages.
#[derive(Clone)]
struct Link {
    radius: f64,
    mirrors: Vec<Mirror>,
    error: f64,
    missing: f64,
    loose: f64,
    /// The part of `loose` that goes with the patch's size.
    width: f64,
}
impl Patch {
    fn new(corners: [[f64; 3]; 3], plane: Mirror, guess: f64) -> Result<Self, TetError> {
        let mut center: [f64; 3] = std::array::from_fn(|d| {
            corners[0][d] / 3.0 + corners[1][d] / 3.0 + corners[2][d] / 3.0
        });
        center[plane.axis] = plane.at;
        let mut size = 0.0f64;
        for v in &corners {
            size = size.max(hi(length(sub(point(*v), point(center))))?);
        }
        // The limit holds for the whole disc of this size, so a little more
        // covers the slivers that rounded midpoints leave between patches: at
        // most two ulps a level, and no search splits sixty times.
        let reach = corners.iter().flatten().fold(0.0f64, |s, v| s.max(v.abs()));
        let size = up(size + 128.0 * f64::EPSILON * reach);
        Ok(Self {
            corners,
            plane,
            center,
            size,
            upper: f64::INFINITY,
            guess,
            field: None,
            link: None,
            seen: 0,
            fine: false,
            because: None,
        })
    }
    fn improve(&mut self, upper: f64, field: Field, link: &Link) {
        if upper < self.upper {
            self.upper = upper;
            self.because = Some((field, link.clone()));
        }
    }
    /// The two halves on either side of the middle of the longest edge.
    fn split(&self) -> Result<[Self; 2], TetError> {
        let [a, b, c] = self.corners;
        let (a, b, c) = [(a, b, c), (b, c, a), (c, a, b)]
            .into_iter()
            .max_by(|x, y| apart(&x.0, &x.1).total_cmp(&apart(&y.0, &y.1)))
            .unwrap_or((a, b, c));
        let mid = std::array::from_fn(|d| {
            if d == self.plane.axis {
                self.plane.at
            } else {
                0.5 * a[d] + 0.5 * b[d]
            }
        });
        let child = |corners| {
            Self::new(corners, self.plane, self.guess)
            // What bounds the whole bounds the part.
            .map(|child| Self { upper: self.upper, because: self.because.clone(),
                fine: self.field.is_some_and(|f| f.fine), ..child })
        };
        Ok([child([a, mid, c])?, child([mid, b, c])?])
    }
}
impl PartialEq for Patch {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o).is_eq()
    }
}
impl Eq for Patch {}
impl PartialOrd for Patch {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Patch {
    fn cmp(&self, o: &Self) -> Ordering {
        // Ties are broken by position so the search order is reproducible.
        self.upper
            .total_cmp(&o.upper)
            .then_with(|| self.guess.total_cmp(&o.guess))
            .then_with(|| {
                (0..3)
                    .map(|d| self.center[d].total_cmp(&o.center[d]))
                    .find(|v| v.is_ne())
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| self.size.total_cmp(&o.size))
    }
}

/// An averaging point with its proved error.
struct Hub {
    center: [f64; 3],
    radius: f64,
    /// Upper bound on int W e over the resolved part of the ball, K.
    error: f64,
    /// Weight outside the resolved part, plus rounding of the cell constants.
    missing: f64,
    /// Lower bound on T - base at the center, but for what depends on the
    /// highest temperature: `missing` and the cooling, (h/k int Phi, air).
    floor: f64,
    cooling: Option<(f64, f64)>,
}
impl Hub {
    fn lowest(&self, base: f64, upper: f64) -> f64 {
        let over = |level: f64| Iv::point((up(upper - level)).max(0.0));
        let cooled = self
            .cooling
            .map_or(Iv::zero(), |(h, air)| Iv::point(h).mul(over(air)));
        Iv::point(base)
            .add(Iv::point(self.floor))
            .sub(Iv::point(self.missing).mul(over(base)))
            .sub(cooled)
            .lo
    }
}
type Span = ([f64; 3], [f64; 3]);
/// Bounding boxes in a regular grid, so that a ball looks at its own
/// surroundings only. The bin of a coordinate never decreases with it, in
/// floating point too: boxes that touch share a bin.
struct Bins {
    boxes: Vec<Span>,
    origin: [f64; 3],
    step: f64,
    count: [usize; 3],
    lists: Vec<Vec<usize>>,
}
impl Bins {
    fn new(boxes: Vec<Span>) -> Self {
        let origin =
            std::array::from_fn(|d| boxes.iter().map(|b| b.0[d]).fold(f64::INFINITY, f64::min));
        let size: [f64; 3] = std::array::from_fn(|d| {
            boxes
                .iter()
                .map(|b| b.1[d])
                .fold(f64::NEG_INFINITY, f64::max)
                - origin[d]
        });
        let longest = size.iter().copied().fold(0.0, f64::max);
        let step = if longest > 0.0 { longest / 16.0 } else { 1.0 };
        let count = size.map(|s| (s / step) as usize + 1);
        let mut bins = Self {
            boxes,
            origin,
            step,
            count,
            lists: vec![Vec::new(); count.iter().product()],
        };
        for i in 0..bins.boxes.len() {
            for bin in bins.range(&bins.boxes[i]) {
                bins.lists[bin].push(i);
            }
        }
        bins
    }
    fn range(&self, span: &Span) -> Vec<usize> {
        let slot =
            |x: f64, d: usize| (((x - self.origin[d]) / self.step) as usize).min(self.count[d] - 1);
        let axis = |d: usize| slot(span.0[d], d)..=slot(span.1[d], d);
        let [_, ny, nz] = self.count;
        axis(0)
            .flat_map(|i| axis(1).flat_map(move |j| axis(2).map(move |k| (i * ny + j) * nz + k)))
            .collect()
    }
    /// Boxes a closed ball can touch, in order: one is left out only if a
    /// coordinate alone separates it.
    fn near(&self, center: &[f64; 3], radius: f64) -> Vec<usize> {
        let ball: Span = (
            center.map(|c| down(c - radius)),
            center.map(|c| up(c + radius)),
        );
        let meets = |b: &Span| (0..3).all(|d| b.0[d] <= ball.1[d] && ball.0[d] <= b.1[d]);
        let mut found: Vec<usize> = self
            .range(&ball)
            .into_iter()
            .flat_map(|bin| &self.lists[bin])
            .copied()
            .filter(|&i| meets(&self.boxes[i]))
            .collect();
        found.sort_unstable();
        found.dedup();
        found
    }
}

/// The bounding rectangle of a connected heated area.
#[derive(Clone, Copy)]
struct Area {
    low: [f64; 3],
    high: [f64; 3],
}

/// A heated rectangle whose every ball of one radius is flat. It is convex, so
/// this holds for each way inside it too.
struct Sheet {
    area: Area,
    radius: f64,
    /// Every plane that some of the balls touch.
    mirrors: Vec<Mirror>,
}

struct Search<'a> {
    problem: &'a Problem<'a>,
    candidate: &'a [f64],
    cells: Vec<Cell>,
    faces: Vec<Face>,
    cell_bins: Bins,
    walls: Vec<Wall>,
    wall_bins: Bins,
    k: f64,
    /// At least every candidate, reference and prescribed temperature.
    base: f64,
    /// base minus the coldest temperature the body or the candidate can have.
    depth: f64,
    /// A lower bound on the candidate below `base`.
    field_depth: f64,
    primal: EnergyBound,
    rule: Quadratic,
    sheets: Vec<Sheet>,
}

impl<'a> Search<'a> {
    /// Largest radius up to `cap` at which the body around `center` is an
    /// orthant of mutually perpendicular flat faces.
    ///
    /// Why the checks suffice: inside the ball the surface lies in the mirror
    /// planes, which cut it into pieces that are wholly in or out. Every wall in
    /// the ball lies on the inner side of the other planes and faces out, so
    /// the piece beyond each single plane is out. A piece beyond several planes
    /// that was in would, crossing back over all but one of them against that
    /// orientation, put one of those pieces in. So only the inner orthant is in.
    fn flat(&self, center: &[f64; 3], cap: f64) -> Flat {
        let mut near: Vec<(f64, usize)> = self
            .wall_bins
            .near(center, cap)
            .into_iter()
            .map(|i| (self.walls[i].distance(center), i))
            .filter(|v| v.0 < cap)
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut mirrors: Vec<(Mirror, f64)> = Vec::new();
        // A wall is met here where it may touch the ball. A plane that cuts the
        // ball counts only if one of its walls surely does: else the body may
        // go on beyond it, and the ball ends before that wall.
        let ending = |mut reach: f64, mirrors: Vec<(Mirror, f64)>, blocker| {
            let doubtful = |(m, first): &&(Mirror, f64), reach: f64| {
                *first < reach
                    && m.distance(center).lo < reach
                    && !near.iter().any(|&(_, w)| {
                        let wall = &self.walls[w];
                        matches!(wall.mirror, Ok((o, _)) if o == *m) && wall.enters(center, reach)
                    })
            };
            while let Some(first) = mirrors
                .iter()
                .filter(|m| doubtful(m, reach))
                .map(|m| m.1)
                .reduce(f64::min)
            {
                reach = first;
            }
            Flat {
                reach,
                // A plane whose first wall is only touched by the closed ball does
                // not bound the open one.
                mirrors: mirrors
                    .into_iter()
                    .filter(|m| m.1 < reach)
                    .map(|m| m.0)
                    .collect(),
                blocker,
            }
        };
        let stop = |distance, mirrors, blocker| ending(distance, mirrors, Some(blocker));
        for (n, &(distance, w)) in near.iter().enumerate() {
            let wall = &self.walls[w];
            let mirror = match wall.mirror {
                Ok((mirror, _)) => mirror,
                Err(blocker) => return stop(distance, mirrors, blocker),
            };
            if !mirrors.iter().any(|m| m.0 == mirror) {
                if mirrors.iter().any(|m| m.0.axis == mirror.axis)
                    || !mirror.admits(center)
                    || near[..n]
                        .iter()
                        .any(|&(_, o)| !self.walls[o].vertices.iter().all(|v| mirror.admits(v)))
                {
                    return stop(distance, mirrors, PeakBlocker::Edge);
                }
                mirrors.push((mirror, distance));
            }
            if !wall
                .vertices
                .iter()
                .all(|v| mirrors.iter().all(|m| m.0.admits(v)))
            {
                return stop(distance, mirrors, PeakBlocker::Edge);
            }
        }
        ending(cap, mirrors, None)
    }

    /// The planes seen by the balls of radius `radius` along the segment, or
    /// `None` if some ball is not flat or two of them disagree about a plane.
    fn tube(&self, a: &[f64; 3], b: &[f64; 3], radius: f64, depth: usize) -> Option<Vec<Mirror>> {
        let mid: [f64; 3] = std::array::from_fn(|d| {
            if a[d] == b[d] {
                a[d]
            } else {
                0.5 * a[d] + 0.5 * b[d]
            }
        });
        let half = length(sub(point(*a), point(mid)))
            .hi
            .max(length(sub(point(*b), point(mid))).hi);
        let need = up(radius + half);
        let flat = self.flat(&mid, need);
        if flat.reach >= need {
            return Some(flat.mirrors);
        }
        if depth == 0 {
            return None;
        }
        let (left, right) = (
            self.tube(a, &mid, radius, depth - 1)?,
            self.tube(&mid, b, radius, depth - 1)?,
        );
        Self::join((left, &[a, &mid], radius), (right, &[&mid, b], radius))
    }

    /// `tube` for a whole rectangle in a coordinate plane. Walls on opposite
    /// sides are both kept: no single ball touches both.
    fn sheet(
        &self,
        area: Area,
        radius: f64,
        halvings: usize,
        keep_going: &mut impl FnMut() -> bool,
    ) -> Result<Option<Vec<Mirror>>, TetError> {
        poll(keep_going)?;
        let Area { low, high } = area;
        let mid: [f64; 3] = std::array::from_fn(|d| {
            if low[d] == high[d] {
                low[d]
            } else {
                0.5 * low[d] + 0.5 * high[d]
            }
        });
        let half = length(sub(point(low), point(mid)))
            .hi
            .max(length(sub(point(high), point(mid))).hi);
        let need = up(radius + half);
        let flat = self.flat(&mid, need);
        if flat.reach >= need {
            return Ok(Some(flat.mirrors));
        }
        if halvings == 0 || flat.reach < radius {
            return Ok(None);
        }
        let side = |d: usize| high[d] - low[d];
        let long = (1..3).fold(0, |a, b| if side(b) > side(a) { b } else { a });
        let (mut end, mut start) = (high, low);
        end[long] = mid[long];
        start[long] = mid[long];
        let first = Area { low, high: end };
        let Some(left) = self.sheet(first, radius, halvings - 1, keep_going)? else {
            return Ok(None);
        };
        let second = Area { low: start, high };
        let Some(right) = self.sheet(second, radius, halvings - 1, keep_going)? else {
            return Ok(None);
        };
        Ok(Self::agree(
            (left, &[&low, &end], radius),
            (right, &[&start, &high], radius),
        ))
    }

    /// The planes seen by the balls along a way, or `None` if they are not known
    /// to be flat all along it.
    fn way(&self, a: &[f64; 3], b: &[f64; 3], radius: f64) -> Option<Vec<Mirror>> {
        let around = |sheet: &&Sheet| {
            let Area { low, high } = sheet.area;
            let inside = |p: &[f64; 3]| (0..3).all(|d| low[d] <= p[d] && p[d] <= high[d]);
            sheet.radius == radius && inside(a) && inside(b)
        };
        let Some(sheet) = self.sheets.iter().find(around) else {
            return self.tube(a, b, radius, WAY_HALVINGS);
        };
        // A plane that neither end touches is clear of the whole way.
        let near = |m: &&Mirror| m.distance(a).lo < radius || m.distance(b).lo < radius;
        Self::single(sheet.mirrors.iter().filter(near).copied().collect())
    }

    /// The planes, if no two of them face each other: a ball between two such
    /// would have images without end.
    fn single(mirrors: Vec<Mirror>) -> Option<Vec<Mirror>> {
        let facing = |(i, m): (usize, &Mirror)| mirrors[..i].iter().any(|o| o.axis == m.axis);
        let any = mirrors.iter().enumerate().any(facing);
        (!any).then_some(mirrors)
    }

    fn join(
        a: (Vec<Mirror>, &[&[f64; 3]], f64),
        b: (Vec<Mirror>, &[&[f64; 3]], f64),
    ) -> Option<Vec<Mirror>> {
        Self::single(Self::agree(a, b)?)
    }

    /// Planes of two convex sets of balls taken together. A plane that bounds
    /// the body in one set only must stay clear of every ball of the other, or
    /// the even extension across it would not be the same in both. The distance
    /// to a plane is affine, so the corners of each set of centers decide; for a
    /// rectangle and a coordinate plane two opposite ones do.
    fn agree(
        a: (Vec<Mirror>, &[&[f64; 3]], f64),
        b: (Vec<Mirror>, &[&[f64; 3]], f64),
    ) -> Option<Vec<Mirror>> {
        let clear = |m: &Mirror, set: &(Vec<Mirror>, &[&[f64; 3]], f64)| {
            set.0.contains(m) || set.1.iter().all(|p| m.distance(p).lo >= set.2)
        };
        if !b.0.iter().all(|m| clear(m, &a)) || !a.0.iter().all(|m| clear(m, &b)) {
            return None;
        }
        let mut all = a.0;
        for m in b.0 {
            if !all.contains(&m) {
                all.push(m);
            }
        }
        Some(all)
    }

    /// Mirror images of the center with their multiplicity: a plane through the
    /// center doubles the weight instead of adding a ball.
    fn images(center: &[f64; 3], mirrors: &[Mirror]) -> Vec<(Vector, f64)> {
        let mut images = vec![(point(*center), 1.0)];
        for m in mirrors {
            if center[m.axis] == m.at {
                for image in &mut images {
                    image.1 *= 2.0;
                }
            } else {
                let mut other = images.clone();
                for image in &mut other {
                    image.0[m.axis] = Iv::point(m.at)
                        .scale_pos(2.0)
                        .sub(Iv::point(center[m.axis]));
                }
                images.extend(other);
            }
        }
        images
    }

    /// Calls `visit` with the integrals of each image's weight over each cell.
    /// Over the whole body they add up to one, so more than that is refused. This
    /// finds gross faults only: too much here can hide behind a part of the ball
    /// that the mesh leaves out. The limit rests on the cuts at the planes.
    fn weigh(
        &self,
        center: &[f64; 3],
        radius: f64,
        mirrors: &[Mirror],
        resolution: f64,
        square: bool,
        mut visit: impl FnMut(usize, usize, f64, Share),
    ) -> Result<(), TetError> {
        let r = Iv::point(radius);
        // w = scale (1-t^2)^2
        let scale = Iv::point(105.0).div_pos(pi().scale_pos(32.0).mul(r.sq().mul(r)));
        let mut total = Iv::zero();
        for (i, (image, multiplicity)) in Self::images(center, mirrors).into_iter().enumerate() {
            let middle: [f64; 3] = [
                midpoint(image[0])?,
                midpoint(image[1])?,
                midpoint(image[2])?,
            ];
            for e in self.cell_bins.near(&middle, radius) {
                let cell = &self.cells[e];
                let (lo, up) = &self.cell_bins.boxes[e];
                let gap: f64 = (0..3)
                    .map(|d| (lo[d] - middle[d]).max(middle[d] - up[d]).max(0.0).powi(2))
                    .sum();
                if gap >= radius * radius {
                    continue;
                }
                let corners = cell.points.map(|p| sub(p, image).map(|v| v.div_pos(r)));
                // Inside the ball itself, the first of them, the body stays on its side.
                let planes: Vec<_> = mirrors
                    .iter()
                    .filter(|m| {
                        i > 0
                            && !self.problem.tets[e]
                                .iter()
                                .all(|&v| m.admits(&self.problem.vertices[v]))
                    })
                    .map(|m| {
                        let at = Iv::point(m.at).sub(image[m.axis]).div_pos(r);
                        (m.axis, m.above, at)
                    })
                    .collect();
                let values = self.problem.tets[e]
                    .map(|v| Iv::point(self.candidate[v]).sub(Iv::point(self.base)));
                let resolver = Resolver {
                    rule: &self.rule,
                    corners,
                    approx: corners.map(|p| p.map(|v| 0.5 * v.lo + 0.5 * v.hi)),
                    values,
                    planes: &planes,
                    resolution,
                    square,
                };
                let mut share = Share::zero();
                let unit =
                    |i: usize| std::array::from_fn::<f64, 4, _>(|j| f64::from(u8::from(i == j)));
                resolver.add([unit(0), unit(1), unit(2), unit(3)], 1.0, &mut share);
                if share.mass.hi <= 0.0 {
                    continue;
                }
                let factor = scale.mul(cell.volume);
                let mass = share.mass.mul(factor);
                total = total.add(mass.scale_pos(multiplicity));
                visit(
                    i,
                    e,
                    multiplicity,
                    Share {
                        mass,
                        centred: share.centred.mul(factor),
                        square: share.square.mul(factor).mul(scale),
                    },
                );
            }
        }
        if total.lo > 1.0 {
            return Err(TetError::Invalid(
                "an average with more than its own weight",
            ));
        }
        Ok(())
    }

    /// Known part of T(x)-average for every x within `slack` of the center:
    /// full discs at the largest entering flux of each plane, less (unless
    /// `coarse`) what the weaker faces inside the disc surely do not deliver.
    fn known(
        &self,
        center: &[f64; 3],
        radius: f64,
        slack: f64,
        mirrors: &[Mirror],
        coarse: bool,
    ) -> Result<Iv, TetError> {
        let r = Iv::point(radius);
        let mut total = Iv::zero();
        for mirror in mirrors {
            let near: Vec<_> = self
                .wall_bins
                .near(center, up(radius + slack))
                .into_iter()
                .map(|i| &self.walls[i])
                .filter_map(|w| match w.mirror {
                    Ok((m, flux)) if m == *mirror && w.distance(center) < up(radius + slack) => {
                        Some((w, flux))
                    }
                    _ => None,
                })
                .collect();
            let most = near.iter().map(|v| v.1).fold(0.0, f64::max);
            if most <= 0.0 {
                continue;
            }
            let distance = (mirror.distance(center).lo - slack).max(0.0);
            let t = Iv::point(down(distance).max(0.0)).div_pos(r);
            let mut plane = plane_factor(Iv {
                lo: t.lo.clamp(0.0, 1.0),
                hi: t.lo.clamp(0.0, 1.0),
            })
            .mul(r)
            .mul(Iv::point(most));
            for (wall, flux) in near {
                if coarse || flux >= most {
                    continue;
                }
                let mut covered = Iv::zero();
                for (image, multiplicity) in Self::images(center, mirrors) {
                    covered = covered.add(
                        disc(&wall.vertices, wall.area, image, radius, slack, 5)?
                            .scale_pos(multiplicity),
                    );
                }
                plane = plane.sub(covered.mul(Iv::point(most).sub(Iv::point(flux))));
            }
            total = total.add(plane);
        }
        Ok(total.div_pos(Iv::point(self.k)))
    }

    /// The known term from below: (int Phi g)/k of the flux that enters for
    /// certain, and h/k int Phi with the coldest air for the films in the ball.
    fn certain(
        &self,
        center: &[f64; 3],
        radius: f64,
        mirrors: &[Mirror],
    ) -> Result<(Iv, Option<(f64, f64)>), TetError> {
        let mut entering = Iv::zero();
        let mut films = Iv::zero();
        let mut air = f64::INFINITY;
        for mirror in mirrors {
            let mut strongest = 0.0f64;
            for wall in self
                .wall_bins
                .near(center, radius)
                .into_iter()
                .map(|i| &self.walls[i])
            {
                if !matches!(wall.mirror, Ok((m, _)) if m == *mirror) {
                    continue;
                }
                // A film too many only lowers this limit; heat too much would raise it.
                if let Some((h, coldest)) = wall.film {
                    strongest = strongest.max(h);
                    air = air.min(coldest);
                }
                let inner = |v: &[f64; 3]| mirrors.iter().all(|m| m.admits(v));
                if wall.heating <= 0.0 || !wall.vertices.iter().all(inner) {
                    continue;
                }
                for (image, multiplicity) in Self::images(center, mirrors) {
                    entering = entering.add(
                        disc(&wall.vertices, wall.area, image, radius, 0.0, 6)?
                            .scale_pos(multiplicity)
                            .mul(Iv::point(wall.heating)),
                    );
                }
            }
            let t = mirror.distance(center).div_pos(Iv::point(radius));
            let t = Iv::point(t.lo.clamp(0.0, 1.0));
            films = films.add(
                plane_factor(t)
                    .mul(Iv::point(radius))
                    .mul(Iv::point(strongest)),
            );
        }
        let k = Iv::point(self.k);
        let films = hi(films.div_pos(k))?;
        Ok((
            Iv::point(entering.div_pos(k).lo.max(0.0)),
            (films > 0.0).then_some((films, air)),
        ))
    }

    /// Largest slope of the candidate within the plane near a point.
    fn slope(&self, center: &[f64; 3], radius: f64, normal: usize) -> Result<f64, TetError> {
        self.cell_bins
            .near(center, radius)
            .into_iter()
            .try_fold(0.0f64, |most, e| {
                let g = self.cells[e].gradient;
                let s = (0..3)
                    .filter(|&d| d != normal)
                    .fold(Iv::zero(), |s, d| s.add(g[d].sq()));
                Ok(most.max(hi(s.sqrt())?))
            })
    }

    /// Highest candidate value near a point.
    fn highest(&self, center: &[f64; 3], radius: f64) -> f64 {
        self.cell_bins
            .near(center, radius)
            .into_iter()
            .flat_map(|e| self.problem.tets[e])
            .map(|v| self.candidate[v])
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// Bound on |int F . grad e| / |F| for a field F of the balls centered
    /// within `reach` of a point, times the weight's norm for p planes, K/m.
    fn steepest(&self, center: &[f64; 3], reach: f64, radius: f64, planes: usize) -> Iv {
        let local = self
            .cell_bins
            .near(center, up(reach + radius))
            .into_iter()
            .fold(Iv::zero(), |s, e| {
                s.add(Iv::point(self.primal.cell_majorant_squared_upper[e]))
            })
            .sqrt();
        let whole = self.primal.energy_error_upper;
        let r = Iv::point(radius);
        Iv::point(35.0)
            .div_pos(pi().scale_pos(22.0).mul(r.sq().mul(r)))
            .div_pos(Iv::point(self.k))
            .scale_pos((1u32 << planes) as f64)
            .sqrt()
            .mul(
                Iv::point(local.hi.min(whole))
                    .add(Iv::point(whole))
                    .scale_pos(0.5),
            )
    }

    /// Bounds int W e at one averaging point with the supplied dual solver.
    fn hub<E>(
        &self,
        center: [f64; 3],
        radius: f64,
        budget: FluxBudget,
        dual: &mut impl FnMut(&[f64]) -> Result<Vec<f64>, E>,
        keep_going: &mut impl FnMut() -> bool,
    ) -> Result<(Hub, Vec<f64>), PeakError<E>> {
        let flat = self.flat(&center, radius);
        if flat.reach < radius {
            return Err(TetError::Invalid("averaging ball leaves the flat surroundings").into());
        }
        let n = self.cells.len();
        let mut shares: Vec<Vec<(f64, Share)>> = vec![Vec::new(); n];
        self.weigh(
            &center,
            radius,
            &flat.mirrors,
            HUB_RESOLUTION,
            true,
            |_, e, multiplicity, share| shares[e].push((multiplicity, share)),
        )?;
        poll(keep_going)?;
        let mut weights = vec![0.0; n];
        let mut mass = Iv::zero();
        let mut average = Iv::zero();
        let mut rounding = Iv::zero();
        let mut variation = Iv::zero();
        let mut local = Iv::zero();
        let k = Iv::point(self.k);
        for (e, list) in shares.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let cell = &self.cells[e];
            let mut constants = Vec::with_capacity(list.len());
            for (multiplicity, share) in list {
                let a = midpoint(share.mass.div_pos(cell.volume))?;
                constants.push(a);
                weights[e] += multiplicity * a;
            }
            let mut exact = Iv::zero();
            let mut spread = Iv::zero();
            let mut declared = Iv::zero();
            for ((multiplicity, share), &a) in list.iter().zip(&constants) {
                let m = Iv::point(*multiplicity);
                exact = exact.add(share.mass.mul(m));
                average = average.add(share.centred.mul(m));
                declared = declared.add(m.mul(Iv::point(a)));
                // |w - a|^2 = |w|^2 - 2 a int w + a^2 V
                let square = share
                    .square
                    .sub(share.mass.mul(Iv::point(a)).scale_pos(2.0))
                    .add(Iv::point(a).sq().mul(cell.volume));
                spread = spread.add(
                    m.mul(
                        Iv {
                            lo: 0.0,
                            hi: square.hi.max(0.0),
                        }
                        .sqrt(),
                    ),
                );
            }
            let drift = declared.sub(Iv::point(weights[e]));
            let drift = Iv {
                lo: 0.0,
                hi: drift.lo.abs().max(drift.hi.abs()),
            };
            spread = spread.add(drift.mul(cell.volume.sqrt()));
            let off = exact.sub(Iv::point(weights[e]).mul(cell.volume));
            rounding = rounding.add(Iv {
                lo: 0.0,
                hi: off.lo.abs().max(off.hi.abs()),
            });
            mass = mass.add(exact);
            let mut diameter = Iv::zero();
            for i in 0..4 {
                for j in i + 1..4 {
                    let d = length(sub(cell.points[i], cell.points[j]));
                    if d.hi > diameter.hi {
                        diameter = d;
                    }
                }
            }
            let square = diameter.div_pos(pi()).mul(spread).sq().div_pos(k);
            variation = variation.add(square);
            local = local.add(
                square
                    .mul(Iv::point(self.primal.cell_majorant_squared_upper[e]))
                    .sqrt(),
            );
        }
        let boundary = goal::homogeneous(self.problem.boundary, keep_going)?;
        let dual_problem = Problem {
            source: Source::Constant(&weights),
            boundary: &boundary,
            ..*self.problem
        };
        let field = dual(&weights).map_err(PeakError::Dual)?;
        let (dual_cells, dual_faces) = build(&dual_problem, &field, budget, keep_going)?;
        let bound = energy_bound_on(
            &dual_problem,
            &field,
            &dual_cells,
            &dual_faces,
            budget,
            keep_going,
        )?;
        let residual = goal::residual_correction(
            self.problem,
            self.candidate,
            (&self.cells, &self.faces),
            &field,
            &dual_cells,
            keep_going,
        )?;
        let shared = goal::defect_product(
            self.problem,
            self.candidate,
            (&self.cells, &self.faces, &self.primal),
            &dual_problem,
            &field,
            (&dual_cells, &dual_faces, &bound),
            keep_going,
        )?;
        let eta = Iv::point(self.primal.energy_error_upper);
        let missing = Iv::point(1.0).sub(mass);
        let missing = Iv {
            lo: 0.0,
            hi: missing.hi.max(0.0),
        }
        .add(rounding);
        // The left-out weight acts on T - v = (T-base) - (v-base). The first
        // part is what `missing` multiplies in the limit; the second is known.
        let half = local.add(eta.mul(Iv::point(bound.energy_error_upper).add(variation.sqrt())));
        let error = residual
            .add(shared.add(half).scale_pos(0.5))
            .add(missing.mul(Iv::point(self.field_depth)))
            .add(rounding.mul(Iv::point(self.depth)));
        // From below, all left-out weight acts on T - v >= -depth and on the
        // field itself, which is at most `field_depth` below the base.
        let (entering, cooling) = self.certain(&center, radius, &flat.mirrors)?;
        let floor = average
            .add(entering)
            .add(residual)
            .add(shared.sub(half).scale_pos(0.5))
            .sub(missing.mul(Iv::point(self.depth).add(Iv::point(self.field_depth))));
        hi(floor)?;
        Ok((
            Hub {
                center,
                radius,
                error: hi(error)?,
                missing: hi(missing)?,
                floor: floor.lo,
                cooling,
            },
            field,
        ))
    }

    /// The best bound the averaging points give over one patch, or `None` if no
    /// flat way leads from one of them to it.
    fn link(&self, patch: &Patch, hubs: &[Hub]) -> Result<Option<Link>, TetError> {
        const SHARES: usize = 6;
        let mut radii: Vec<f64> = hubs.iter().map(|h| h.radius).collect();
        radii.sort_by(|a, b| b.total_cmp(a));
        radii.dedup();
        let mut best: Option<Link> = None;
        for radius in radii {
            let need = up(radius + patch.size);
            let flat = self.flat(&patch.center, need);
            if flat.reach < need {
                continue;
            }
            let mut order: Vec<&Hub> = hubs.iter().filter(|h| h.radius == radius).collect();
            order.sort_by(|a, b| {
                apart(&a.center, &patch.center).total_cmp(&apart(&b.center, &patch.center))
            });
            // Every ball on the way to every point used sees the same planes.
            let mut planes: Option<Vec<Mirror>> = None;
            let mut used: Vec<&Hub> = Vec::new();
            for hub in order {
                if used.len() == SHARES {
                    break;
                }
                let Some(way) = self.way(&hub.center, &patch.center, radius) else {
                    continue;
                };
                let ends = [&hub.center, &patch.center];
                let Some(mut all) = Self::join(
                    (way, &ends, radius),
                    (flat.mirrors.clone(), &ends[1..], need),
                ) else {
                    continue;
                };
                if let Some(before) = &planes {
                    let mut corners: Vec<&[f64; 3]> = used.iter().map(|h| &h.center).collect();
                    corners.push(&patch.center);
                    match Self::join((before.clone(), &corners, radius), (all, &ends, radius)) {
                        Some(both) => all = both,
                        None => continue,
                    }
                }
                planes = Some(all);
                used.push(hub);
            }
            let Some(planes) = planes else {
                continue;
            };
            let ways: Vec<Vector> = used
                .iter()
                .map(|h| sub(point(h.center), point(patch.center)))
                .collect();
            let r = Iv::point(radius);
            let own: Vec<[Iv; 2]> = ways.iter().map(|way| own_way(*way, r)).collect();
            let mut gram = vec![vec![Iv::zero(); used.len()]; used.len()];
            for i in 0..used.len() {
                gram[i][i] = dot(ways[i], ways[i]).mul(own[i][0]);
                for j in 0..i {
                    // An overlap is an inner product: that of two ways is at most
                    // the root of the product of their own.
                    let shared = shared_way(ways[i], ways[j], r);
                    let most = own[i][0].mul(own[j][0]).sqrt().hi;
                    gram[i][j] = dot(ways[i], ways[j]).mul(Iv {
                        lo: shared.lo,
                        hi: shared.hi.min(most),
                    });
                    gram[j][i] = gram[i][j];
                }
            }
            let errors: Vec<f64> = used.iter().map(|h| h.error).collect();
            let farthest = |share: &[f64]| {
                ways.iter()
                    .zip(share)
                    .filter(|(_, l)| **l > 0.0)
                    .map(|(w, _)| length(*w).hi)
                    .fold(patch.size, f64::max)
            };
            let middle: Vec<Vec<f64>> = gram
                .iter()
                .map(|row| row.iter().map(|g| 0.5 * g.lo + 0.5 * g.hi).collect())
                .collect();
            let rough = self.steepest(&patch.center, farthest(&[1.0]), radius, planes.len());
            let share = apportion(&errors, &middle, rough.hi);
            let sum = share.iter().fold(Iv::zero(), |s, l| s.add(Iv::point(*l)));
            let share_of: Vec<Iv> = share.iter().map(|l| Iv::point(*l).div_pos(sum)).collect();
            let mut square = Iv::zero();
            let mut error = Iv::zero();
            for i in 0..used.len() {
                if share[i] == 0.0 {
                    continue;
                }
                error = error.add(share_of[i].mul(Iv::point(errors[i])));
                for j in 0..used.len() {
                    if share[j] > 0.0 {
                        square = square.add(share_of[i].mul(share_of[j]).mul(gram[i][j]));
                    }
                }
            }
            // From a point of the patch first to its center, |delta| <= size,
            // then on: |sigma + tau|^2 <= square + 2 (sigma . tau) + size^2. The
            // overlap along both ways is that along the first, up to its largest
            // slope sqrt(11/3)/R times t |delta|.
            let size = Iv::point(patch.size);
            let mut pull = [Iv::zero(); 3];
            let mut spread = Iv::zero();
            for ((way, [_, start]), l) in ways.iter().zip(&own).zip(&share_of) {
                let along = start.mul(*l);
                pull = std::array::from_fn(|d| pull[d].add(way[d].mul(along)));
                spread = spread.add(length(*way).mul(*l));
            }
            let cross = length(pull).add(
                spread
                    .mul(size)
                    .mul(ratio(11.0, 3.0).sqrt())
                    .scale_pos(0.5)
                    .div_pos(r),
            );
            let square = Iv {
                lo: 0.0,
                hi: square.hi.max(0.0),
            };
            let way = square
                .add(cross.mul(size).scale_pos(2.0))
                .add(size.sq())
                .sqrt();
            let steep = self.steepest(&patch.center, farthest(&share), radius, planes.len());
            let loose = steep.mul(way);
            let missing = used
                .iter()
                .zip(&share)
                .filter(|(_, l)| **l > 0.0)
                .map(|(h, _)| h.missing)
                .fold(0.0, f64::max);
            let link = Link {
                radius,
                mirrors: flat.mirrors,
                error: hi(error)?,
                missing,
                loose: hi(loose)?,
                width: hi(loose.sub(steep.mul(Iv::point(square.hi).sqrt())))?,
            };
            if best
                .as_ref()
                .is_none_or(|b| link.error + link.loose < b.error + b.loose)
            {
                best = Some(link);
            }
        }
        Ok(best)
    }

    /// Averages of the candidate over the balls of a link centered in the patch.
    fn field(&self, patch: &Patch, link: &Link, fine: bool) -> Result<Field, TetError> {
        let need = up(link.radius + patch.size);
        let known =
            hi(self.known(&patch.center, link.radius, patch.size, &link.mirrors, !fine)?)?;
        if !fine {
            let average = Iv::point(self.highest(&patch.center, need)).sub(Iv::point(self.base));
            return Ok(Field {
                fine,
                average: hi(average)?,
                known,
                loose: 0.0,
            });
        }
        // The average moves with the slope of the field, extended evenly: an
        // image turns the components across its planes around.
        let turned: Vec<[bool; 3]> = Self::images(&patch.center, &link.mirrors)
            .iter()
            .map(|(image, _)| std::array::from_fn(|d| image[d] != Iv::point(patch.center[d])))
            .collect();
        let mut average = Iv::zero();
        let mut mass = Iv::zero();
        let mut slope = [Iv::zero(); 3];
        self.weigh(
            &patch.center,
            link.radius,
            &link.mirrors,
            PATCH_RESOLUTION,
            false,
            |i, e, multiplicity, share| {
                // The candidate never exceeds the base, so the weight left out here
                // can only lower the average: dropping it keeps an upper bound.
                average = average.add(share.centred.scale_pos(multiplicity));
                let part = share.mass.scale_pos(multiplicity);
                mass = mass.add(part);
                for d in (0..3).filter(|&d| d != patch.plane.axis) {
                    let term = self.cells[e].gradient[d].mul(part);
                    slope[d] = if turned[i][d] {
                        slope[d].sub(term)
                    } else {
                        slope[d].add(term)
                    };
                }
            },
        )?;
        // Second derivative along the face: at most the steepest slope times
        // int |dw/du| = 35/(16 R).
        let steepest = Iv::point(self.slope(&patch.center, need, patch.plane.axis)?);
        let missing = Iv {
            lo: 0.0,
            hi: Iv::point(1.0).sub(mass).hi.max(0.0),
        };
        let size = Iv::point(patch.size);
        let loose = length(slope).add(steepest.mul(missing)).mul(size).add(
            steepest
                .mul(size.sq())
                .mul(ratio(35.0, 32.0))
                .div_pos(Iv::point(link.radius)),
        );
        Ok(Field {
            fine,
            average: hi(average)?,
            known,
            loose: hi(loose)?,
        })
    }

    /// The limit over a patch: m <= sum + missing m for m = (sup T - base)+.
    fn limit(&self, field: &Field, link: &Link) -> Result<f64, TetError> {
        let sum = [
            field.average,
            field.known,
            field.loose,
            link.error,
            link.loose,
        ]
        .into_iter()
        .fold(Iv::zero(), |s, v| s.add(Iv::point(v)));
        let sum = if sum.hi > 0.0 {
            Iv::point(sum.hi).div_pos(Iv::point(1.0).sub(Iv::point(link.missing)))
        } else {
            sum
        };
        hi(Iv::point(self.base).add(sum))
    }
}

/// Lower bound on the integral of Phi_x over a triangle, for every center
/// within `slack` of `c`: the smallest value times the area, piece by piece.
fn disc(
    t: &[[f64; 3]; 3],
    area: Iv,
    c: Vector,
    radius: f64,
    slack: f64,
    depth: usize,
) -> Result<Iv, TetError> {
    fn walk(
        t: [Vector; 3],
        area: Iv,
        c: Vector,
        radius: f64,
        slack: f64,
        depth: usize,
        out: &mut Iv,
    ) {
        let d = t.map(|v| length(sub(v, c)));
        let far = up(d.iter().map(|v| v.hi).fold(0.0, f64::max) + slack);
        let edge = (0..3)
            .map(|i| length(sub(t[i], t[(i + 1) % 3])).hi)
            .fold(0.0, f64::max);
        let near = d.iter().map(|v| v.lo).fold(f64::INFINITY, f64::min);
        // Skipping or stopping early only lowers a lower bound.
        if near - edge > radius {
            return;
        }
        if depth > 0 && edge > 0.08 * radius {
            let mean = |i: usize, j: usize| {
                std::array::from_fn(|k| t[i][k].scale_pos(0.5).add(t[j][k].scale_pos(0.5)))
            };
            let (ab, bc, ca) = (mean(0, 1), mean(1, 2), mean(2, 0));
            for child in [[t[0], ab, ca], [ab, t[1], bc], [ca, bc, t[2]], [ab, bc, ca]] {
                walk(
                    child,
                    area.scale_pos(0.25),
                    c,
                    radius,
                    slack,
                    depth - 1,
                    out,
                );
            }
            return;
        }
        if far >= radius {
            return;
        }
        let r = Iv::point(radius);
        let value = potential(Iv::point(far).div_pos(r))
            .div_pos(pi().scale_pos(4.0).mul(r))
            .mul(area);
        *out = out.add(Iv::point(value.lo.max(0.0)));
    }
    let mut total = Iv::zero();
    walk(t.map(point), area, c, radius, slack, depth, &mut total);
    if total.is_unbounded() {
        Err(TetError::Unbounded)
    } else {
        Ok(Iv::point(total.lo.max(0.0)))
    }
}

impl AffineSourceTetProblem<'_> {
    /// An upper limit on the temperature everywhere in the body, for the
    /// continuum problem. `candidate` is any P1 field with the prescribed trace;
    /// `dual` proposes a P1 solution of the homogeneous-boundary problem with
    /// the given cellwise constant source. Poor proposals widen the limit.
    ///
    /// # Errors
    /// `Blocked` names what a heated face touches when no averaging ball fits
    /// there. Sources, imposed cooling, invalid data, exhausted budgets without
    /// a finite limit, and cancellation refuse; no partial limit is returned.
    pub fn peak_limit<E>(
        &self,
        candidate: &[f64],
        budget: PeakBudget,
        mut dual: impl FnMut(&[f64]) -> Result<Vec<f64>, E>,
        mut keep_going: impl FnMut() -> bool,
    ) -> Result<PeakLimit, PeakError<E>> {
        self.search_peak(candidate, budget, None, Some(&mut dual), &mut keep_going)
    }

    /// Establish a certificate's limit again from its stored dual fields, with
    /// no solver: the balls, the cover and every bound are recomputed for THIS
    /// problem and candidate.
    ///
    /// # Errors
    /// `Invalid` when the recomputed limit is above the certified one, plus the
    /// refusals of `peak_limit`.
    pub fn check_peak_limit(
        &self,
        candidate: &[f64],
        certificate: &PeakCertificate,
        budget: PeakBudget,
        mut keep_going: impl FnMut() -> bool,
    ) -> Result<PeakLimit, PeakError<std::convert::Infallible>> {
        type Never = fn(&[f64]) -> Result<Vec<f64>, std::convert::Infallible>;
        let found = self.search_peak(
            candidate,
            budget,
            Some(certificate),
            None::<&mut Never>,
            &mut keep_going,
        )?;
        if found.upper > certificate.upper {
            return Err(TetError::Invalid(
                "the certificate does not establish its peak limit for this problem",
            )
            .into());
        }
        Ok(found)
    }

    fn search_peak<E>(
        &self,
        candidate: &[f64],
        budget: PeakBudget,
        given: Option<&PeakCertificate>,
        mut dual: Option<&mut impl FnMut(&[f64]) -> Result<Vec<f64>, E>>,
        keep_going: &mut impl FnMut() -> bool,
    ) -> Result<PeakLimit, PeakError<E>> {
        if !budget.tolerance.is_finite()
            || budget.tolerance <= 0.0
            || !budget.min_radius.is_finite()
            || budget.min_radius <= 0.0
        {
            return Err(TetError::Invalid(
                "positive finite peak tolerance and least radius required",
            )
            .into());
        }
        if self.source.iter().flatten().any(|&q| q != 0.0) {
            return Err(TetError::Unsupported(
                "heat generated inside the body can peak away from the surface",
            )
            .into());
        }
        let tensors = self.prepare(budget.flux, keep_going)?;
        let problem = self.problem(&tensors);
        let (cells, faces) = build(&problem, candidate, budget.flux, keep_going)?;
        // T is at least the coldest and, on all of the body if no heat enters,
        // at most the hottest reference or prescribed temperature.
        let (mut coldest, mut hottest) = (f64::INFINITY, f64::NEG_INFINITY);
        for face in self.boundary {
            match face.condition {
                BoundaryCondition::Neumann(q) if q > 0.0 => {
                    return Err(TetError::Unsupported(
                        "an imposed cooling flux has no lowest temperature",
                    )
                    .into());
                }
                BoundaryCondition::Dirichlet(values)
                | BoundaryCondition::Robin {
                    reference: values, ..
                } => {
                    for v in values {
                        coldest = coldest.min(v);
                        hottest = hottest.max(v);
                    }
                }
                _ => {}
            }
        }
        if !coldest.is_finite() || !hottest.is_finite() {
            return Err(TetError::Unsupported(
                "each component needs a Dirichlet or positive Robin boundary",
            )
            .into());
        }
        let candidate_max = candidate.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let candidate_min = candidate.iter().copied().fold(f64::INFINITY, f64::min);
        let base = candidate_max.max(hottest);
        let scalar = |e: usize| {
            let m = self.conductivity[e];
            ((0..3).all(|i| (0..3).all(|j| m[i][j] == if i == j { m[0][0] } else { 0.0 })))
                .then_some(m[0][0])
        };
        let mut walls = Vec::new();
        let mut patches = BinaryHeap::new();
        let mut heated = Vec::new();
        let mut heated_k: Option<f64> = None;
        for face in &faces {
            poll(keep_going)?;
            let vertices = face.vertices.map(|v| self.vertices[v]);
            let e = face.sides[0].0;
            let mirror = match face.condition {
                None => {
                    let k = scalar(e);
                    if k.is_some() && face.sides.iter().all(|s| scalar(s.0) == k) {
                        continue;
                    }
                    Err(if face.sides.iter().any(|s| scalar(s.0).is_none()) {
                        PeakBlocker::TensorConductivity
                    } else {
                        PeakBlocker::MaterialChange
                    })
                }
                Some(BoundaryCondition::Contact { .. }) => Err(PeakBlocker::Joint),
                Some(BoundaryCondition::Dirichlet(_)) => Err(PeakBlocker::PrescribedTemperature),
                Some(BoundaryCondition::Neumann(_) | BoundaryCondition::Robin { .. })
                    if scalar(e).is_none() =>
                {
                    Err(PeakBlocker::TensorConductivity)
                }
                Some(BoundaryCondition::Neumann(_) | BoundaryCondition::Robin { .. }) => {
                    let entering = match face.condition {
                        Some(BoundaryCondition::Neumann(q)) => -q,
                        Some(BoundaryCondition::Robin { h, reference }) => {
                            let above = reference.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            if above > coldest {
                                hi(Iv::point(h).mul(Iv::point(above).sub(Iv::point(coldest))))?
                            } else {
                                0.0
                            }
                        }
                        _ => 0.0,
                    };
                    (0..3)
                        .find(|&d| vertices.iter().all(|v| v[d] == vertices[0][d]))
                        .map(|axis| {
                            (
                                Mirror {
                                    axis,
                                    at: vertices[0][axis],
                                    above: face.normal_area[axis].hi < 0.0,
                                },
                                entering.max(0.0),
                            )
                        })
                        .ok_or(PeakBlocker::SlantedFace)
                }
            };
            if matches!(face.condition, Some(BoundaryCondition::Neumann(q)) if q < 0.0) {
                let blocked = |blocker| PeakError::Blocked {
                    blocker,
                    at: std::array::from_fn(|d| vertices.iter().map(|v| v[d] / 3.0).sum()),
                };
                let (plane, _) = mirror.map_err(blocked)?;
                let k = scalar(e).ok_or_else(|| blocked(PeakBlocker::TensorConductivity))?;
                if *heated_k.get_or_insert(k) != k {
                    return Err(TetError::Unsupported(
                        "heat enters bodies of different conductivity",
                    )
                    .into());
                }
                let guess = face
                    .vertices
                    .iter()
                    .map(|&v| candidate[v])
                    .fold(f64::NEG_INFINITY, f64::max);
                patches.push(Patch::new(vertices, plane, guess)?);
                heated.push((plane, face.vertices));
            }
            let film = match face.condition {
                Some(BoundaryCondition::Robin { h, reference }) => {
                    Some((h, reference.iter().copied().fold(f64::INFINITY, f64::min)))
                }
                _ => None,
            };
            let heating = match face.condition {
                Some(BoundaryCondition::Neumann(q)) => (-q).max(0.0),
                _ => 0.0,
            };
            walls.push(Wall {
                vertices,
                area: face.area,
                mirror,
                heating,
                film,
            });
        }
        let primal = energy_bound_on(&problem, candidate, &cells, &faces, budget.flux, keep_going)?;
        let energy_error_upper = primal.energy_error_upper;
        let Some(k) = heated_k else {
            return Ok(PeakLimit {
                upper: hottest,
                lower: coldest,
                coldest,
                candidate_max,
                at: None,
                radius: 0.0,
                average: hottest,
                known: 0.0,
                error: 0.0,
                loose: 0.0,
                tolerance_met: true,
                patches: 0,
                energy_error_upper,
                certificate: PeakCertificate {
                    upper: hottest,
                    hubs: Vec::new(),
                },
            });
        };
        let cell_bins = Bins::new(
            cells
                .iter()
                .map(|c| {
                    (
                        std::array::from_fn(|d| {
                            c.points
                                .iter()
                                .map(|p| p[d].lo)
                                .fold(f64::INFINITY, f64::min)
                        }),
                        std::array::from_fn(|d| {
                            c.points
                                .iter()
                                .map(|p| p[d].hi)
                                .fold(f64::NEG_INFINITY, f64::max)
                        }),
                    )
                })
                .collect(),
        );
        let wall_bins = Bins::new(
            walls
                .iter()
                .map(|w: &Wall| {
                    (
                        std::array::from_fn(|d| {
                            w.vertices
                                .iter()
                                .map(|v| v[d])
                                .fold(f64::INFINITY, f64::min)
                        }),
                        std::array::from_fn(|d| {
                            w.vertices
                                .iter()
                                .map(|v| v[d])
                                .fold(f64::NEG_INFINITY, f64::max)
                        }),
                    )
                })
                .collect(),
        );
        let below = |v: f64| hi(Iv::point(base).sub(Iv::point(v)));
        let field_depth = below(candidate_min)?;
        let depth = up(below(coldest.min(candidate_min))? + field_depth);
        let mut search = Search {
            problem: &problem,
            candidate,
            cells,
            faces,
            cell_bins,
            walls,
            wall_bins,
            k,
            base,
            depth,
            field_depth,
            primal,
            rule: Quadratic::new(),
            sheets: Vec::new(),
        };

        // Every heated corner must take a ball: better known before any solve.
        for v in heated
            .iter()
            .flat_map(|h: &(Mirror, [usize; 3])| h.1)
            .collect::<BTreeSet<_>>()
        {
            let flat = search.flat(&self.vertices[v], budget.min_radius);
            if let Some(blocker) = flat.blocker {
                return Err(PeakError::Blocked {
                    blocker,
                    at: self.vertices[v],
                });
            }
        }
        let mut hubs = Vec::new();
        let mut kept = Vec::new();
        for hub in given.map_or(&[][..], |c| &c.hubs) {
            if !hub.radius.is_finite()
                || hub.radius <= 0.0
                || hub.center.iter().any(|v| !v.is_finite())
            {
                return Err(TetError::Invalid("averaging point").into());
            }
            let (proved, field) = search.hub::<E>(
                hub.center,
                hub.radius,
                budget.flux,
                &mut |_: &[f64]| Ok(hub.dual.clone()),
                keep_going,
            )?;
            hubs.push(proved);
            kept.push(PeakHub {
                center: hub.center,
                radius: hub.radius,
                dual: field,
            });
        }
        // A lattice over each heated area serves it with the fewest points;
        // more follow below where it does not reach.
        let areas = areas(&heated, self.vertices);
        if given.is_none() {
            let middle = patches.peek().map_or([0.0; 3], |p| p.center);
            let radius = 0.78 * search.flat(&middle, f64::INFINITY).reach;
            // No way leads from its balls to a corner where they do not fit, at
            // a slot for example. Such a place needs smaller ones of its own.
            let narrow = heated
                .iter()
                .flat_map(|h: &(Mirror, [usize; 3])| h.1)
                .any(|v| search.flat(&self.vertices[v], radius).reach < radius);
            let most = budget.max_duals / if narrow { 2 } else { 1 };
            let walled = |at: &[f64; 3], axis: usize| {
                let flat = search.flat(at, radius);
                flat.mirrors.iter().any(|m| m.axis == axis)
            };
            for center in lattice(&areas, radius, most, walled) {
                let flat = search.flat(&center, radius);
                if flat.reach < radius || !flat.mirrors.iter().any(|m| center[m.axis] == m.at) {
                    continue;
                }
                let Some(solver) = dual.as_deref_mut() else {
                    break;
                };
                let (proved, field) =
                    search.hub(center, radius, budget.flux, solver, keep_going)?;
                if proved.missing < 0.5 {
                    hubs.push(proved);
                    kept.push(PeakHub {
                        center,
                        radius,
                        dual: field,
                    });
                }
            }
        }
        let mut radii: Vec<f64> = hubs.iter().map(|h: &Hub| h.radius).collect();
        radii.sort_by(f64::total_cmp);
        radii.dedup();
        let mut sheets = Vec::new();
        for area in areas {
            for &radius in &radii {
                let checked = search.sheet(area, radius, SHEET_HALVINGS, keep_going)?;
                if let Some(mirrors) = checked {
                    sheets.push(Sheet {
                        area,
                        radius,
                        mirrors,
                    });
                }
            }
        }
        search.sheets = sheets;
        // Averages computed so far.
        let mut evaluated = 0;
        let mut linked = 0;
        let (top, tolerance_met) = loop {
            poll(keep_going)?;
            let mut patch = patches.pop().ok_or(TetError::Invalid("empty cover"))?;
            // A check is done when every patch is below the certified limit, a
            // search when the worst one could gain nothing more worth having.
            // Chasing looseness far below the averages' own error buys nothing.
            let aim = |link: &Link| budget.tolerance.max(link.error);
            let done = match given {
                Some(certificate) => patch.upper <= certificate.upper,
                None => {
                    patch.seen == hubs.len()
                        && match (&patch.field, &patch.link) {
                            (Some(field), Some(link)) => {
                                field.fine && field.loose + link.loose <= aim(link)
                            }
                            _ => false,
                        }
                }
            };
            if done {
                break (patch, true);
            }
            if evaluated >= budget.max_patches {
                if patch.because.is_none() {
                    return Err(TetError::Budget.into());
                }
                break (patch, false);
            }
            if patch.seen < hubs.len() {
                patch.seen = hubs.len();
                if let Some(link) = search.link(&patch, &hubs)? {
                    if linked >= MAX_LINKED && patch.because.is_none() {
                        return Err(TetError::Budget.into());
                    }
                    linked += 1;
                    let same = patch
                        .link
                        .as_ref()
                        .is_some_and(|old| old.radius == link.radius);
                    if !same {
                        patch.field = None;
                    }
                    if let Some(field) = patch.field {
                        patch.improve(search.limit(&field, &link)?, field, &link);
                    }
                    patch.link = Some(link);
                }
                patches.push(patch);
                continue;
            }
            // Every known averaging point has been tried. Bring one here if none
            // reaches this patch or the way to them is the loosest term. The
            // coarse value is enough to decide that. A patch too large for a
            // ball at its center to serve all of it is split first.
            let closest = hubs
                .iter()
                .map(|h| apart(&h.center, &patch.center))
                .fold(f64::INFINITY, f64::min);
            let far = patch.link.as_ref().is_none_or(|link| {
                2.0 * patch.size < closest
                    && link.loose > aim(link).max(patch.field.map_or(f64::INFINITY, |f| f.loose))
            });
            let may_solve = dual.is_some() && kept.len() < budget.max_duals;
            if far && (may_solve || patch.link.is_none()) {
                let flat = search.flat(&patch.center, f64::INFINITY);
                if flat.reach < budget.min_radius {
                    return Err(PeakError::Blocked {
                        blocker: flat.blocker.unwrap_or(PeakBlocker::Edge),
                        at: patch.center,
                    });
                }
                if patch.size > 0.18 * flat.reach {
                    patches.extend(patch.split()?);
                    continue;
                }
                // Equal balls share their work, so radii come from one series.
                let mut radius = hubs.first().map_or(0.78 * flat.reach, |h| h.radius);
                while radius > 0.8 * flat.reach {
                    radius *= std::f64::consts::FRAC_1_SQRT_2;
                }
                while radius * std::f64::consts::SQRT_2 <= 0.8 * flat.reach {
                    radius *= std::f64::consts::SQRT_2;
                }
                if let Some(solver) = dual
                    .as_deref_mut()
                    .filter(|_| kept.len() < budget.max_duals)
                {
                    let (proved, field) =
                        search.hub(patch.center, radius, budget.flux, solver, keep_going)?;
                    if proved.missing >= 0.5 {
                        return Err(TetError::Unsupported(
                            "mesh too coarse to resolve an averaging ball",
                        )
                        .into());
                    }
                    hubs.push(proved);
                    kept.push(PeakHub {
                        center: patch.center,
                        radius,
                        dual: field,
                    });
                    patches.push(patch);
                    continue;
                }
            }
            let Some(link) = patch.link.clone() else {
                return Err(TetError::Budget.into());
            };
            if !patch.field.is_some_and(|f| f.fine) {
                let fine = patch.fine || patch.field.is_some();
                evaluated += usize::from(fine);
                let field = search.field(&patch, &link, fine)?;
                patch.improve(search.limit(&field, &link)?, field, &link);
                patch.field = Some(field);
                patches.push(patch);
                continue;
            }
            // Smaller patches cannot shorten the way to a dual that may not be
            // solved for, except in a check, which aims elsewhere.
            if far
                && given.is_none()
                && patch
                    .field
                    .is_some_and(|f| f.loose + link.width <= 0.15 * link.loose)
            {
                break (patch, false);
            }
            patches.extend(patch.split()?);
        };
        let Some((field, link)) = top.because else {
            return Err(TetError::Budget.into());
        };
        // The body is no hotter than its heated faces or its surroundings.
        let upper = top.upper.max(hottest);
        if !upper.is_finite() {
            return Err(TetError::Unbounded.into());
        }
        let lower = hubs
            .iter()
            .map(|h: &Hub| h.lowest(base, upper))
            .fold(coldest, f64::max);
        Ok(PeakLimit {
            upper,
            lower,
            coldest,
            candidate_max,
            at: Some(top.center),
            radius: link.radius,
            average: hi(Iv::point(base).add(Iv::point(field.average)))?,
            known: field.known,
            error: link.error,
            loose: up(field.loose + link.loose),
            tolerance_met,
            patches: evaluated,
            energy_error_upper,
            certificate: PeakCertificate { upper, hubs: kept },
        })
    }
}

/// The connected areas of heated faces in coordinate planes.
fn areas(heated: &[(Mirror, [usize; 3])], vertices: &[[f64; 3]]) -> Vec<Area> {
    let mut group: Vec<usize> = (0..heated.len()).collect();
    fn root(group: &mut [usize], mut i: usize) -> usize {
        while group[i] != i {
            group[i] = group[group[i]];
            i = group[i];
        }
        i
    }
    let mut owner = BTreeMap::new();
    for (f, (plane, face)) in heated.iter().enumerate() {
        for &v in face {
            let other = *owner
                .entry((plane.axis, plane.at.to_bits(), plane.above, v))
                .or_insert(f);
            let (a, b) = (root(&mut group, f), root(&mut group, other));
            group[a.max(b)] = a.min(b);
        }
    }
    let mut areas = BTreeMap::<usize, Area>::new();
    for (f, (_, face)) in heated.iter().enumerate() {
        let area = areas.entry(root(&mut group, f)).or_insert(Area {
            low: [f64::INFINITY; 3],
            high: [f64::NEG_INFINITY; 3],
        });
        for d in 0..3 {
            for &v in face {
                area.low[d] = area.low[d].min(vertices[v][d]);
                area.high[d] = area.high[d].max(vertices[v][d]);
            }
        }
    }
    areas.into_values().collect()
}

/// Averaging points for heated areas: a grid over each bounding rectangle, some
/// 2.6 R apart or as far as `most` points allow. The outer ones stand a tenth
/// of the side inside, which shortens the longest way. Where the body ends at
/// the edge they stand far enough inside to touch no wall, if that is at most a
/// quarter: each wall doubles the square of the weight, and points at opposite
/// walls cannot serve a patch together. `walled` tells whether a ball at a point
/// touches a wall across an axis. Places only; nothing is proved here.
fn lattice(
    areas: &[Area],
    radius: f64,
    most: usize,
    walled: impl Fn(&[f64; 3], usize) -> bool,
) -> Vec<[f64; 3]> {
    if !radius.is_finite() || radius <= 0.0 {
        return Vec::new();
    }
    let mut spacing = 2.6 * radius;
    let count =
        |low: f64, high: f64, spacing: f64| ((high - low) / spacing).round().min(1e4) as usize + 1;
    let total = |spacing: f64| {
        areas
            .iter()
            .map(|Area { low, high }| {
                (0..3)
                    .map(|d| count(low[d], high[d], spacing))
                    .product::<usize>()
            })
            .fold(0, usize::saturating_add)
    };
    while total(spacing) > most && total(spacing) > areas.len() {
        spacing *= 1.1;
    }
    let mut points = Vec::new();
    for Area { low, high } in areas {
        let middle: [f64; 3] = std::array::from_fn(|d| 0.5 * low[d] + 0.5 * high[d]);
        let inset = |d: usize, edge: f64| {
            let (mut at, side) = (middle, high[d] - low[d]);
            at[d] = edge;
            let clear = if walled(&at, d) { 1.001 * radius } else { 0.0 };
            clear.clamp(0.1 * side, 0.25 * side)
        };
        let lines: [Vec<f64>; 3] = std::array::from_fn(|d| {
            let n = count(low[d], high[d], spacing);
            if low[d] == high[d] {
                vec![low[d]]
            } else if n == 1 {
                vec![0.5 * low[d] + 0.5 * high[d]]
            } else {
                let (first, last) = (low[d] + inset(d, low[d]), high[d] - inset(d, high[d]));
                (0..n)
                    .map(|i| first + (last - first) * (i as f64 / (n - 1) as f64))
                    .collect()
            }
        });
        for &x in &lines[0] {
            for &y in &lines[1] {
                for &z in &lines[2] {
                    points.push([x, y, z]);
                }
            }
        }
    }
    points.truncate(most);
    points
}

/// Plain distance, for choosing work only.
fn apart(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    (0..3).map(|d| (a[d] - b[d]).powi(2)).sum::<f64>().sqrt()
}

#[cfg(test)]
mod tests;
