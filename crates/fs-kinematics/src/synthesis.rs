//! Four-bar linkages that carry a body through given positions.
//!
//! The coupler of a planar four-bar is a body two of whose points, the moving
//! pivots, each keep their distance from a point of the ground, the fixed
//! pivots. Finding a linkage for a set of positions means finding two such
//! pairs of points (Burmester's problem).
//!
//! Take the body's frame at the first position as the frame of the ground. A
//! moving pivot `k = (u, v)` and a fixed pivot `c = (a, b)` keep their distance
//! when the body turns by `R` (angle `t`) and shifts by `p` exactly if
//!
//! ```text
//! R'p . k - p . c - (cos t - 1) s - sin t w + p.p/2 = 0,
//! s = a u + b v,   w = b u - a v.
//! ```
//!
//! That is linear in the six numbers `(u, v, a, b, s, w)`:
//!
//! - **Five positions** give four such equations, whose solutions form a
//!   plane. `s` and `w` cut two conics out of it, and eliminating one of the
//!   plane's coordinates leaves one polynomial of degree four. Interval Newton
//!   finds and proves all its real roots, so there are at most four pivot
//!   pairs, at most six linkages, and "there is none" is a proof.
//! - **Four positions** leave a curve of moving pivots, **three** the whole
//!   plane. They are sampled within the limits and the best linkages are then
//!   improved step by step. "Impossible" is said only when interval arithmetic
//!   has excluded every piece of the permitted region.
//!
//! A linkage that passes through the positions may still be useless. Those that
//! would have to be taken apart between two positions, meet them in another
//! order, or jam on the way are discarded, each with its reason.

use crate::graph::{BranchSign, PlanarFourBar};
use crate::{KinematicsError, det, wrap_angle_pi};
use core::f64::consts::{PI, TAU};
use core::fmt;
use fs_ivl::{Interval, RootBox, RootSearchConfig, newton_roots_with_checkpoint};

/// Most linkages returned, best first.
pub const MAX_LINKAGES: usize = 8;

/// Lines across the permitted region in each direction when four positions
/// leave a curve of pivots. The next number is used when the one before gave
/// no linkage.
const LINES: [usize; 4] = [48, 96, 192, 384];
/// Points across it in each direction when three positions leave all of it.
const POINTS: [usize; 2] = [25, 50];
/// Sampled linkages that are improved, no two of them alike, and the most
/// rounds given to one.
const IMPROVED: usize = 24;
const ROUNDS: usize = 400;
/// Two linkages for three or four positions are different when a pivot of one is
/// this fraction of its size away from that of the other.
const DIFFERENT: f64 = 0.1;
/// Directions tried in a round that move both pivots at once.
const MIXED: usize = 12;
/// Pieces of the permitted region looked at before a proof is given up.
const MAX_PIECES: usize = 200_000;
/// A piece this fraction of the region wide that cannot be excluded ends the
/// proof.
const FINEST_PIECE: f64 = 1.0 / 1024.0;
/// Mixtures of the two free coordinates tried in the elimination. One in which
/// two solutions share a coordinate is not decided; the next is.
const MIXTURES: [f64; 6] = [0.0, 0.5, -0.75, 1.5, -2.5, 0.2];

/// Where the body is: the place of its origin and its angle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyPosition {
    /// Origin of the body's frame [m].
    pub x_m: f64,
    /// Origin of the body's frame [m].
    pub y_m: f64,
    /// Angle of the body's frame from the ground's, counterclockwise [rad].
    pub angle_rad: f64,
}

/// An upright rectangle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rectangle {
    /// Lowest and highest first coordinate [m].
    pub x_m: [f64; 2],
    /// Lowest and highest second coordinate [m].
    pub y_m: [f64; 2],
}

impl Rectangle {
    fn holds(&self, p: [f64; 2]) -> bool {
        (self.x_m[0]..=self.x_m[1]).contains(&p[0]) && (self.y_m[0]..=self.y_m[1]).contains(&p[1])
    }

    fn may_hold(&self, p: [Interval; 2]) -> bool {
        p[0].hi() >= self.x_m[0]
            && p[0].lo() <= self.x_m[1]
            && p[1].hi() >= self.y_m[0]
            && p[1].lo() <= self.y_m[1]
    }

    fn valid(&self) -> bool {
        [self.x_m, self.y_m]
            .iter()
            .all(|[lo, hi]| lo.is_finite() && hi.is_finite() && lo < hi)
    }
}

/// What the linkage may look like.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinkageLimits {
    /// Where on the ground the fixed pivots may stand.
    pub fixed: Rectangle,
    /// Where on the body the moving pivots may sit, in the body's own frame.
    pub moving: Rectangle,
    /// Shortest and longest of the four links [m].
    pub link_m: [f64; 2],
    /// The smallest angle allowed between coupler and follower while the crank
    /// goes from the first position to the last, in `(0, pi/2)` [rad]. At zero
    /// the linkage jams.
    pub min_transmission_rad: f64,
}

/// What makes one linkage better than another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinkageGoal {
    /// The smallest sum of the four links.
    Smallest,
    /// The largest of the smallest transmission angles.
    BestTransmission,
}

/// A point of the body and the point of the ground it keeps its distance from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PivotPair {
    /// The pivot on the ground [m].
    pub fixed_m: [f64; 2],
    /// The pivot on the body, in the body's frame [m].
    pub moving_m: [f64; 2],
    /// Length of the link between them [m].
    pub length_m: f64,
    /// For five positions: the pair is proven to exist this near the numbers
    /// above, for the positions exactly as given [m].
    pub proven_within_m: Option<f64>,
}

/// Why a linkage that passes through the positions is of no use.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Discard {
    /// The ground link or the coupler breaks the limits.
    Length {
        /// `"ground link"` or `"coupler"`.
        link: &'static str,
        /// Its length [m].
        length_m: f64,
    },
    /// The coupler lies on the other side at this position (counted from 1)
    /// than at the first.
    Apart {
        /// The position.
        position: usize,
    },
    /// The crank meets the positions in another order.
    Order,
    /// The transmission angle falls below the limit.
    Jams {
        /// The position (counted from 1) it has passed.
        after: usize,
        /// Crank angle from the ground link at which it is smallest [rad].
        crank_rad: f64,
    },
}

impl fmt::Display for Discard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Length { link, length_m } => {
                write!(
                    f,
                    "its {link} would be {length_m:.6} m long, outside the limits"
                )
            }
            Self::Apart { position } => write!(
                f,
                "it would have to be taken apart between position 1 and position {position}"
            ),
            Self::Order => write!(
                f,
                "its crank does not meet the positions in the given order within one turn"
            ),
            Self::Jams { after, crank_rad } => write!(
                f,
                "it jams or nearly jams after position {after}, at a crank angle of {:.2} deg",
                crank_rad.to_degrees()
            ),
        }
    }
}

/// A linkage that passes through the positions and was discarded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiscardedLinkage {
    /// The pair whose link was tried as the crank.
    pub driver: PivotPair,
    /// The other pair.
    pub follower: PivotPair,
    /// Why it is of no use.
    pub why: Discard,
}

/// How many linkages were discarded for each reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DiscardCounts {
    /// Ground link or coupler outside the limits.
    pub length: usize,
    /// Would have to be taken apart.
    pub apart: usize,
    /// Another order.
    pub order: usize,
    /// Jams.
    pub jams: usize,
}

impl DiscardCounts {
    fn count(&mut self, why: Discard) {
        *match why {
            Discard::Length { .. } => &mut self.length,
            Discard::Apart { .. } => &mut self.apart,
            Discard::Order => &mut self.order,
            Discard::Jams { .. } => &mut self.jams,
        } += 1;
    }
}

/// A four-bar that carries the body through the positions in their order.
#[derive(Debug, Clone, PartialEq)]
pub struct SynthesizedLinkage {
    /// The crank: the link that is turned.
    pub driver: PivotPair,
    /// The other link to the ground.
    pub follower: PivotPair,
    /// The four lengths, the driver as the crank.
    pub bar: PlanarFourBar,
    /// The way it is put together.
    pub branch: BranchSign,
    /// Angle of the line from the driver's fixed pivot to the follower's [rad].
    pub ground_rad: f64,
    /// Crank angle from that line at each position, without jumps [rad].
    pub crank_rad: Vec<f64>,
    /// Smallest angle between coupler and follower on the way [rad].
    pub min_transmission_rad: f64,
    /// Sum of the four links [m].
    pub size_m: f64,
    /// Largest distance between the body and a given position, when the crank
    /// stands at that position's angle [m].
    pub position_error_m: f64,
    /// Largest difference in angle there [rad].
    pub angle_error_rad: f64,
}

impl SynthesizedLinkage {
    /// Where the body is when the crank stands at `crank_rad` from the ground
    /// line.
    ///
    /// # Errors
    /// When the linkage cannot be closed at that angle.
    pub fn body_at(&self, crank_rad: f64) -> Result<BodyPosition, KinematicsError> {
        let assembly = self.bar.assemble_analytic(crank_rad, self.branch)?;
        let [k1, k2] = [self.driver.moving_m, self.follower.moving_m];
        let angle_rad = wrap_angle_pi(
            assembly.theta3_rad + self.ground_rad - det::atan2(k2[1] - k1[1], k2[0] - k1[0]),
        );
        let crank = crank_rad + self.ground_rad;
        let pin = [
            self.driver.fixed_m[0] + self.driver.length_m * det::cos(crank),
            self.driver.fixed_m[1] + self.driver.length_m * det::sin(crank),
        ];
        let arm = turned(k1, angle_rad);
        Ok(BodyPosition {
            x_m: pin[0] - arm[0],
            y_m: pin[1] - arm[1],
            angle_rad,
        })
    }
}

/// Why no linkage can exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Impossibility {
    /// Five positions have fewer than two pivot pairs.
    TooFewPivots {
        /// How many there are.
        exist: usize,
    },
    /// Fewer than two of the pairs lie within the limits.
    PivotsOutsideLimits {
        /// How many there are.
        exist: usize,
        /// How many of them may be within the limits.
        within: usize,
    },
    /// No point of the permitted region keeps its distance from a permitted
    /// point of the ground.
    NowhereWithinLimits,
}

/// What the search concluded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LinkageVerdict {
    /// At least one linkage works.
    Found,
    /// Interval arithmetic has proven that there is none, for the positions
    /// exactly as given.
    Impossible(Impossibility),
    /// All pivot pairs are known, and each linkage they make was discarded.
    NoneUsable,
    /// None was found among those looked at. That proves nothing.
    NoneFound {
        /// Pivot pairs within the limits that were combined.
        pivots: usize,
        /// Distance between neighbouring samples on the body [m].
        spacing_m: f64,
    },
}

/// What [`synthesize_four_bar`] found.
#[derive(Debug, Clone, PartialEq)]
pub struct LinkageSynthesis {
    /// The conclusion.
    pub verdict: LinkageVerdict,
    /// Usable linkages, best first, at most [`MAX_LINKAGES`].
    pub linkages: Vec<SynthesizedLinkage>,
    /// For five positions: every pivot pair that exists, also outside the
    /// limits. Otherwise empty.
    pub pivots: Vec<PivotPair>,
    /// For five positions: how many further pairs have a pivot at infinity,
    /// which makes the link a slider, or proven to be too far off for the
    /// limits.
    pub sliders: usize,
    /// For five positions: the linkages that were discarded.
    pub discarded: Vec<DiscardedLinkage>,
    /// How many were discarded, by reason.
    pub discards: DiscardCounts,
}

fn turned(p: [f64; 2], angle: f64) -> [f64; 2] {
    let (s, c) = (det::sin(angle), det::cos(angle));
    [c * p[0] - s * p[1], s * p[0] + c * p[1]]
}

fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    det::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]))
}

fn exactly(x: f64) -> Interval {
    Interval::point(x)
}

fn square(x: Interval) -> Interval {
    let x = x.abs();
    x * x
}

/// How far an interval stays from zero.
fn least_size(x: Interval) -> f64 {
    if x.contains_zero() {
        0.0
    } else {
        x.lo().abs().min(x.hi().abs())
    }
}

/// The way of the body from the first position to another, in the body's frame
/// at the first, with lengths in the problem's own unit.
#[derive(Debug, Clone, Copy)]
struct Step<T> {
    /// `p`.
    shift: [T; 2],
    /// `R'p`.
    back: [T; 2],
    /// `cos t - 1`.
    versed: T,
    /// `sin t`.
    sine: T,
    /// `p.p / 2`.
    half: T,
}

impl Step<Interval> {
    fn new(first: &BodyPosition, to: &BodyPosition, unit: f64) -> Self {
        let unit = exactly(unit);
        let dx = (exactly(to.x_m) - exactly(first.x_m)) / unit;
        let dy = (exactly(to.y_m) - exactly(first.y_m)) / unit;
        let seen_from = |angle: f64| {
            let (s, c) = (exactly(angle).sin(), exactly(angle).cos());
            [c * dx + s * dy, c * dy - s * dx]
        };
        let turn = exactly(to.angle_rad) - exactly(first.angle_rad);
        Self {
            shift: seen_from(first.angle_rad),
            back: seen_from(to.angle_rad),
            versed: exactly(-2.0) * square((turn * exactly(0.5)).sin()),
            sine: turn.sin(),
            half: exactly(0.5) * (square(dx) + square(dy)),
        }
    }

    fn middle(&self) -> Step<f64> {
        Step {
            shift: self.shift.map(Interval::midpoint),
            back: self.back.map(Interval::midpoint),
            versed: self.versed.midpoint(),
            sine: self.sine.midpoint(),
            half: self.half.midpoint(),
        }
    }

    /// The line `row[0] a + row[1] b = row[2]` the fixed pivot lies on.
    fn line(&self, k: [Interval; 2]) -> [Interval; 3] {
        [
            self.shift[0] + self.versed * k[0] - self.sine * k[1],
            self.shift[1] + self.versed * k[1] + self.sine * k[0],
            self.back[0] * k[0] + self.back[1] * k[1] + self.half,
        ]
    }
}

impl Step<f64> {
    fn line(&self, k: [f64; 2]) -> [f64; 3] {
        [
            self.shift[0] + self.versed * k[0] - self.sine * k[1],
            self.shift[1] + self.versed * k[1] + self.sine * k[0],
            self.back[0] * k[0] + self.back[1] * k[1] + self.half,
        ]
    }
}

// ---------------------------------------------------------------------------
// Five positions: all pivot pairs, each proven
// ---------------------------------------------------------------------------

/// `(u, v, a, b, s, w)`, each as `one + first * l + second * m`.
type Plane = [[Interval; 3]; 6];

/// The plane of solutions of the four linear equations, by interval
/// Gauss-Jordan elimination. `None` when no pivot stays clear of zero: the
/// positions are special.
fn solution_plane(steps: &[Step<Interval>]) -> Option<Plane> {
    let mut m: Vec<[Interval; 7]> = steps
        .iter()
        .map(|s| {
            [
                s.back[0],
                s.back[1],
                -s.shift[0],
                -s.shift[1],
                -s.versed,
                -s.sine,
                s.half,
            ]
        })
        .collect();
    let mut solved = [usize::MAX; 6];
    for row in 0..m.len() {
        let mut best = (0.0, 0, 0);
        for (i, line) in m.iter().enumerate().skip(row) {
            for (j, &owner) in solved.iter().enumerate() {
                let size = least_size(line[j]);
                if owner == usize::MAX && size > best.0 {
                    best = (size, i, j);
                }
            }
        }
        let (size, from, column) = best;
        if size <= 1.0e-9 {
            return None;
        }
        m.swap(row, from);
        solved[column] = row;
        let pivot = m[row][column];
        for x in &mut m[row] {
            *x = *x / pivot;
        }
        m[row][column] = exactly(1.0);
        let own = m[row];
        for (i, line) in m.iter_mut().enumerate() {
            if i != row {
                let factor = line[column];
                for (x, y) in line.iter_mut().zip(own) {
                    *x = *x - factor * y;
                }
                line[column] = exactly(0.0);
            }
        }
    }
    let free: Vec<usize> = (0..6).filter(|&j| solved[j] == usize::MAX).collect();
    let (zero, one) = (exactly(0.0), exactly(1.0));
    let mut plane = [[zero; 3]; 6];
    for (j, z) in plane.iter_mut().enumerate() {
        *z = match free.iter().position(|&f| f == j) {
            Some(0) => [zero, one, zero],
            Some(_) => [zero, zero, one],
            None => {
                let line = &m[solved[j]];
                [-line[6], -line[free[0]], -line[free[1]]]
            }
        };
    }
    Some(plane)
}

/// `x - (y z + t q)` over the plane: coefficients of `1, l, m, l l, l m, m m`.
fn conic(x: [Interval; 3], [y, z, t, q]: [[Interval; 3]; 4]) -> [Interval; 6] {
    let product = |p: [Interval; 3], r: [Interval; 3]| {
        [
            p[0] * r[0],
            p[0] * r[1] + p[1] * r[0],
            p[0] * r[2] + p[2] * r[0],
            p[1] * r[1],
            p[1] * r[2] + p[2] * r[1],
            p[2] * r[2],
        ]
    };
    let (yz, tq) = (product(y, z), product(t, q));
    let zero = exactly(0.0);
    let own = [x[0], x[1], x[2], zero, zero, zero];
    core::array::from_fn(|i| own[i] - (yz[i] + tq[i]))
}

fn times(a: &[Interval], b: &[Interval]) -> Vec<Interval> {
    let mut out = vec![exactly(0.0); a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            out[i + j] = out[i + j] + x * y;
        }
    }
    out
}

fn minus(a: &[Interval], b: &[Interval]) -> Vec<Interval> {
    a.iter().zip(b).map(|(&x, &y)| x - y).collect()
}

fn value(coefficients: &[Interval], x: Interval) -> Interval {
    coefficients
        .iter()
        .rev()
        .fold(exactly(0.0), |sum, &c| sum * x + c)
}

fn slope(coefficients: &[Interval]) -> Vec<Interval> {
    coefficients
        .iter()
        .enumerate()
        .skip(1)
        .map(|(i, &c)| c * exactly(i as f64))
        .collect()
}

/// Boxes that hold exactly one solution `(k, c)` each, in the problem's unit.
#[derive(Debug, Default)]
struct AllPivots {
    boxes: Vec<([Interval; 2], [Interval; 2])>,
    sliders: usize,
    /// Places where a solution may be and none is proven.
    undecided: usize,
}

///
/// `reach` is more than any of the six numbers can be within the limits. Every
/// mixture keeps `l l + m m` below the sum of squares of the two numbers that
/// were left free, so a root beyond `2 reach` lies outside the limits.
fn all_pivots(
    plane: &Plane,
    mixture: f64,
    reach: f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<AllPivots, KinematicsError> {
    let k = exactly(mixture);
    let mixed = plane.map(|z| [z[0], z[1] - k * z[2], z[2] + k * z[1]]);
    let [u, v, a, b, s, w] = mixed;
    let first = conic(s, [a, u, b, v]);
    let second = conic(w, [b, u, a.map(|x| -x), v]);
    // As polynomials in m: q m m + p m + r, with q a number, p linear in l and
    // r quadratic.
    let parts = |c: [Interval; 6]| ([c[5]], [c[2], c[4]], [c[0], c[1], c[3]]);
    let ((q1, p1, r1), (q2, p2, r2)) = (parts(first), parts(second));
    let d = minus(&times(&q1, &p2), &times(&q2, &p1));
    let e = minus(&times(&q1, &r2), &times(&q2, &r1));
    let f = minus(&times(&p1, &r2), &times(&p2, &r1));
    let quartic = minus(&times(&e, &e), &times(&d, &f));

    let mut found = AllPivots::default();
    let mut roots: Vec<Interval> = Vec::new();
    // Roots within reach of one, then the rest as roots of the polynomial of
    // 1/l. The two ranges overlap.
    for inverted in [false, true] {
        let mut c = quartic.clone();
        if inverted {
            c.reverse();
        }
        let dc = slope(&c);
        let search = newton_roots_with_checkpoint(
            &|x| value(&c, x),
            &|x| value(&dc, x),
            Interval::new(-1.25, 1.25),
            RootSearchConfig {
                min_width: 1.0e-11,
                max_boxes: 20_000,
            },
            &mut || if cancelled() { Err(()) } else { Ok(()) },
        )
        .map_err(|_| KinematicsError::InvalidInput("root search refused its own settings"))?;
        if cancelled() {
            return Err(KinematicsError::Cancelled);
        }
        if !search.report.complete {
            found.undecided += 1;
        }
        for root in search.report.roots {
            let RootBox::Certified(x) = root else {
                found.undecided += 1;
                continue;
            };
            if !inverted {
                roots.push(x);
                continue;
            }
            if x.contains_zero() {
                if x.hi().max(-x.lo()) * 2.0 * reach < 1.0 {
                    found.sliders += 1;
                } else {
                    found.undecided += 1;
                }
                continue;
            }
            let l = exactly(1.0) / x;
            match roots.iter().find(|r| r.intersect(l).is_some()) {
                // One root seen twice, if only one is possible in both boxes.
                Some(r) if value(&slope(&quartic), r.hull(l)).contains_zero() => {
                    found.undecided += 1;
                }
                Some(_) => {}
                None => roots.push(l),
            }
        }
    }
    for l in roots {
        let below = value(&d, l);
        if below.contains_zero() {
            // Two solutions share this l, or m is infinite.
            found.undecided += 1;
            continue;
        }
        let m = -value(&e, l) / below;
        let at = |z: [Interval; 3]| z[0] + z[1] * l + z[2] * m;
        found.boxes.push(([at(u), at(v)], [at(a), at(b)]));
    }
    Ok(found)
}

// ---------------------------------------------------------------------------
// Three and four positions: sample, combine, improve
// ---------------------------------------------------------------------------

/// Where a sampled pivot came from, so that it can be moved.
#[derive(Debug, Clone, Copy)]
enum Sample {
    /// On the line `coordinate axis = at`, near `other` along it.
    Curve { axis: usize, at: f64, other: f64 },
    /// Any point.
    Area([f64; 2]),
}

impl Sample {
    /// On a curve there is one way to go, and the second number is not used.
    fn moved(self, by: [f64; 2]) -> Self {
        match self {
            Self::Curve { axis, at, other } => Self::Curve {
                axis,
                at: at + by[0],
                other,
            },
            Self::Area(k) => Self::Area([k[0] + by[0], k[1] + by[1]]),
        }
    }
}

/// The `n`-th of an evenly spread sequence of moves of two pivots, each
/// coordinate in `[-1, 1)`.
fn mixed_move(n: usize) -> [[f64; 2]; 2] {
    // Inverse powers of the root of x^5 = x + 1: the additive recurrence in
    // four dimensions.
    const RISES: [f64; 4] = [
        0.856_674_883_854_502_9,
        0.733_891_856_627_126,
        0.628_706_721_037_808_6,
        0.538_597_257_223_61,
    ];
    let [a, b, c, d] = RISES.map(|rise| 2.0 * (n as f64 * rise).fract() - 1.0);
    [[a, b], [c, d]]
}

struct Problem<'a> {
    positions: &'a [BodyPosition],
    limits: &'a LinkageLimits,
    goal: LinkageGoal,
    /// A power of two, so that dividing by it is exact [m].
    unit: f64,
    steps: Vec<Step<Interval>>,
    flat: Vec<Step<f64>>,
}

/// Places in `[0, 1]` where a cubic changes its sign.
fn crossings(c: [f64; 4]) -> Vec<f64> {
    let at = |t: f64| ((c[3] * t + c[2]) * t + c[1]) * t + c[0];
    let mut ends = vec![0.0];
    let (a, half_b, d) = (3.0 * c[3], c[2], c[1]);
    let under = half_b * half_b - a * d;
    if under >= 0.0 {
        // The stable pair of roots of the derivative.
        let q = -(half_b
            + if half_b < 0.0 {
                -under.sqrt()
            } else {
                under.sqrt()
            });
        ends.extend([q / a, d / q].iter().filter(|t| **t > 0.0 && **t < 1.0));
    }
    ends.push(1.0);
    ends.sort_by(f64::total_cmp);
    let mut out = Vec::new();
    for pair in ends.windows(2) {
        let (mut lo, mut hi) = (pair[0], pair[1]);
        let below = at(lo) < 0.0;
        if below == (at(hi) < 0.0) {
            continue;
        }
        loop {
            let mid = 0.5 * (lo + hi);
            if mid <= lo || mid >= hi {
                break;
            }
            if (at(mid) < 0.0) == below {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        out.push(hi);
    }
    out
}

impl Problem<'_> {
    /// The fixed pivot of a point of the body, if there is one.
    fn center(&self, k: [f64; 2]) -> Option<[f64; 2]> {
        let lines: Vec<[f64; 3]> = self.flat.iter().map(|s| s.line(k)).collect();
        let mut best = (0.0_f64, 0, 0);
        for i in 0..lines.len() {
            for j in i + 1..lines.len() {
                let cross = lines[i][0] * lines[j][1] - lines[j][0] * lines[i][1];
                if cross.abs() > best.0.abs() {
                    best = (cross, i, j);
                }
            }
        }
        let (cross, i, j) = best;
        if cross.abs() < 1.0e-12 {
            return None;
        }
        let (p, q) = (lines[i], lines[j]);
        let c = [
            (p[2] * q[1] - q[2] * p[1]) / cross,
            (p[0] * q[2] - q[0] * p[2]) / cross,
        ];
        lines
            .iter()
            .all(|l| {
                let size = l[0].abs() * c[0].abs() + l[1].abs() * c[1].abs() + l[2].abs();
                (l[0] * c[0] + l[1] * c[1] - l[2]).abs() <= 1.0e-10 * size.max(1.0e-3)
            })
            .then_some(c)
    }

    fn pair(&self, k: [f64; 2], c: [f64; 2]) -> PivotPair {
        let first = &self.positions[0];
        let arm = turned([c[0] * self.unit, c[1] * self.unit], first.angle_rad);
        PivotPair {
            fixed_m: [first.x_m + arm[0], first.y_m + arm[1]],
            moving_m: [k[0] * self.unit, k[1] * self.unit],
            length_m: distance(k, c) * self.unit,
            proven_within_m: None,
        }
    }

    fn admits(&self, pair: &PivotPair) -> bool {
        self.limits.fixed.holds(pair.fixed_m)
            && self.limits.moving.holds(pair.moving_m)
            && self.allowed(pair.length_m)
    }

    fn allowed(&self, length_m: f64) -> bool {
        (self.limits.link_m[0]..=self.limits.link_m[1]).contains(&length_m)
    }

    /// The permitted region on the body, in the problem's unit.
    fn region(&self) -> [[f64; 2]; 2] {
        [self.limits.moving.x_m, self.limits.moving.y_m].map(|r| r.map(|x| x / self.unit))
    }

    /// Pivots on the line `coordinate axis = at` within the region: where the
    /// three lines the fixed pivot must lie on meet in one point.
    fn on_line(&self, axis: usize, at: f64) -> Vec<f64> {
        let [lo, hi] = self.region()[1 - axis];
        let point = |along: f64| {
            if axis == 0 { [at, along] } else { [along, at] }
        };
        // Each entry is start + rise t.
        let (start, end) = (point(lo), point(hi));
        let rows: Vec<[[f64; 2]; 3]> = self.flat[..3]
            .iter()
            .map(|s| {
                let (p, q) = (s.line(start), s.line(end));
                core::array::from_fn(|i| [p[i], q[i] - p[i]])
            })
            .collect();
        let mut c = [0.0_f64; 4];
        for (i, j, l, sign) in [
            (0, 1, 2, 1.0),
            (1, 2, 0, 1.0),
            (2, 0, 1, 1.0),
            (2, 1, 0, -1.0),
            (1, 0, 2, -1.0),
            (0, 2, 1, -1.0),
        ] {
            let (p, q, r) = (rows[i][0], rows[j][1], rows[l][2]);
            for (a, &x) in p.iter().enumerate() {
                for (b, &y) in q.iter().enumerate() {
                    for (d, &z) in r.iter().enumerate() {
                        c[a + b + d] += sign * x * y * z;
                    }
                }
            }
        }
        crossings(c)
            .into_iter()
            .map(|t| lo + t * (hi - lo))
            .collect()
    }

    fn place(&self, sample: Sample) -> Option<(Sample, PivotPair)> {
        let (sample, k) = match sample {
            Sample::Area(k) => (sample, k),
            Sample::Curve { axis, at, other } => {
                let nearest = self
                    .on_line(axis, at)
                    .into_iter()
                    .min_by(|a, b| (a - other).abs().total_cmp(&(b - other).abs()))?;
                let k = if axis == 0 {
                    [at, nearest]
                } else {
                    [nearest, at]
                };
                (
                    Sample::Curve {
                        axis,
                        at,
                        other: nearest,
                    },
                    k,
                )
            }
        };
        let pair = self.pair(k, self.center(k)?);
        self.admits(&pair).then_some((sample, pair))
    }

    /// Pivots within the limits, and the distance between neighbours [m].
    /// `None` when there is no finer look than the one before.
    #[allow(clippy::type_complexity)]
    fn sampled(
        &self,
        look: usize,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Option<(Vec<(Sample, PivotPair)>, f64)>, KinematicsError> {
        let region = self.region();
        let across = |axis: usize, n: usize, i: usize| {
            let [lo, hi] = region[axis];
            lo + (hi - lo) * (i as f64 + 0.5) / n as f64
        };
        let widest = (region[0][1] - region[0][0]).max(region[1][1] - region[1][0]) * self.unit;
        let mut out = Vec::new();
        if self.flat.len() == 3 {
            let Some(&lines) = LINES.get(look) else {
                return Ok(None);
            };
            for axis in [0, 1] {
                for i in 0..lines {
                    if cancelled() {
                        return Err(KinematicsError::Cancelled);
                    }
                    let at = across(axis, lines, i);
                    for other in self.on_line(axis, at) {
                        out.extend(self.place(Sample::Curve { axis, at, other }));
                    }
                }
            }
            if !out.is_empty() {
                return Ok(Some((out, widest / lines as f64)));
            }
        }
        // Four or five positions leave whole regions only when they are
        // special, as when the body does not turn.
        let Some(&points) = POINTS.get(look) else {
            return Ok(None);
        };
        for i in 0..points {
            if cancelled() {
                return Err(KinematicsError::Cancelled);
            }
            for j in 0..points {
                out.extend(self.place(Sample::Area([across(0, points, i), across(1, points, j)])));
            }
        }
        Ok(Some((out, widest / points as f64)))
    }

    /// The four-bar that two pivot pairs make, or why it is of no use.
    fn judge(
        &self,
        driver: &PivotPair,
        follower: &PivotPair,
    ) -> Result<SynthesizedLinkage, Discard> {
        let ground_m = distance(driver.fixed_m, follower.fixed_m);
        let coupler_m = distance(driver.moving_m, follower.moving_m);
        for (link, length_m) in [("ground link", ground_m), ("coupler", coupler_m)] {
            if !self.allowed(length_m) {
                return Err(Discard::Length { link, length_m });
            }
        }
        let ground = [
            follower.fixed_m[0] - driver.fixed_m[0],
            follower.fixed_m[1] - driver.fixed_m[1],
        ];
        let ground_rad = det::atan2(ground[1], ground[0]);
        let mut crank_rad: Vec<f64> = Vec::with_capacity(self.positions.len());
        let mut left = None;
        for (j, at) in self.positions.iter().enumerate() {
            let [pin, joint] = [driver.moving_m, follower.moving_m].map(|k| {
                let arm = turned(k, at.angle_rad);
                [at.x_m + arm[0], at.y_m + arm[1]]
            });
            let to_ground = [follower.fixed_m[0] - pin[0], follower.fixed_m[1] - pin[1]];
            let bar = [joint[0] - pin[0], joint[1] - pin[1]];
            let side = to_ground[0] * bar[1] - to_ground[1] * bar[0] > 0.0;
            if *left.get_or_insert(side) != side {
                return Err(Discard::Apart { position: j + 1 });
            }
            crank_rad.push(wrap_angle_pi(
                det::atan2(pin[1] - driver.fixed_m[1], pin[0] - driver.fixed_m[0]) - ground_rad,
            ));
        }
        // The crank turns one way, past each position in its order, in less
        // than a full turn.
        let onward = |sense: f64| -> Option<Vec<f64>> {
            let mut angles = vec![crank_rad[0]];
            for pair in crank_rad.windows(2) {
                let turn = (sense * (pair[1] - pair[0])).rem_euclid(TAU);
                angles.push(angles[angles.len() - 1] + sense * turn);
            }
            ((angles[angles.len() - 1] - angles[0]).abs() < TAU).then_some(angles)
        };
        let crank_rad = onward(1.0).or_else(|| onward(-1.0)).ok_or(Discard::Order)?;

        let (crank_m, follower_m) = (driver.length_m, follower.length_m);
        // Smallest angle between the lines of coupler and follower. Its cosine
        // rises with the distance from crank pin to follower pivot, which is
        // extreme where the crank lies along the ground line.
        let transmission = |crank: f64| {
            let d2 = ground_m * ground_m + crank_m * crank_m
                - 2.0 * ground_m * crank_m * det::cos(crank);
            let cos = (coupler_m * coupler_m + follower_m * follower_m - d2)
                / (2.0 * coupler_m * follower_m);
            if cos.abs() >= 1.0 {
                0.0
            } else {
                det::acos(cos.abs())
            }
        };
        let mut worst = (f64::INFINITY, 0, 0.0);
        for (j, pair) in crank_rad.windows(2).enumerate() {
            let (lo, hi) = (pair[0].min(pair[1]), pair[0].max(pair[1]));
            let mut stops = vec![pair[0], pair[1]];
            let mut along = (lo / PI).ceil() * PI;
            while along < hi {
                stops.push(along);
                along += PI;
            }
            for crank in stops {
                let angle = transmission(crank);
                if angle < worst.0 {
                    worst = (angle, j + 1, crank);
                }
            }
        }
        let (min_transmission_rad, after, at) = worst;
        if min_transmission_rad < self.limits.min_transmission_rad {
            return Err(Discard::Jams {
                after,
                crank_rad: at,
            });
        }
        let mut linkage = SynthesizedLinkage {
            driver: *driver,
            follower: *follower,
            bar: PlanarFourBar {
                l1_ground: ground_m,
                l2_crank: crank_m,
                l3_coupler: coupler_m,
                l4_rocker: follower_m,
            },
            branch: if left == Some(true) {
                BranchSign::Plus
            } else {
                BranchSign::Minus
            },
            ground_rad,
            crank_rad,
            min_transmission_rad,
            size_m: ground_m + crank_m + coupler_m + follower_m,
            position_error_m: 0.0,
            angle_error_rad: 0.0,
        };
        for (target, &crank) in self.positions.iter().zip(&linkage.crank_rad) {
            // It closes: the transmission angle is above zero there.
            let Ok(body) = linkage.body_at(crank) else {
                return Err(Discard::Jams {
                    after,
                    crank_rad: crank,
                });
            };
            linkage.position_error_m = linkage
                .position_error_m
                .max(distance([body.x_m, body.y_m], [target.x_m, target.y_m]));
            linkage.angle_error_rad = linkage
                .angle_error_rad
                .max(wrap_angle_pi(body.angle_rad - target.angle_rad).abs());
        }
        Ok(linkage)
    }

    /// Smaller is better.
    fn score(&self, linkage: &SynthesizedLinkage) -> f64 {
        match self.goal {
            LinkageGoal::Smallest => linkage.size_m,
            LinkageGoal::BestTransmission => -linkage.min_transmission_rad,
        }
    }

    /// Moves the two pivots in ever smaller steps while that helps: first one
    /// coordinate at a time, then both pivots at once. The second is what gets
    /// along a limit that is crossed by every single coordinate.
    fn improve(
        &self,
        mut samples: [Sample; 2],
        mut linkage: SynthesizedLinkage,
        spacing: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<SynthesizedLinkage, KinematicsError> {
        const SINGLE: [[[f64; 2]; 2]; 8] = [
            [[1.0, 0.0], [0.0, 0.0]],
            [[-1.0, 0.0], [0.0, 0.0]],
            [[0.0, 1.0], [0.0, 0.0]],
            [[0.0, -1.0], [0.0, 0.0]],
            [[0.0, 0.0], [1.0, 0.0]],
            [[0.0, 0.0], [-1.0, 0.0]],
            [[0.0, 0.0], [0.0, 1.0]],
            [[0.0, 0.0], [0.0, -1.0]],
        ];
        let mut step = spacing;
        for round in 0..ROUNDS {
            if step < 1.0e-5 * spacing {
                break;
            }
            if cancelled() {
                return Err(KinematicsError::Cancelled);
            }
            let mut better = false;
            let mixed = (0..MIXED).map(|i| mixed_move(round * MIXED + i + 1));
            for (i, by) in SINGLE.into_iter().chain(mixed).enumerate() {
                if better && i >= SINGLE.len() {
                    break;
                }
                let [Some((first, driver)), Some((second, follower))] =
                    [0, 1].map(|p| self.place(samples[p].moved(by[p].map(|x| x * step))))
                else {
                    continue;
                };
                if let Ok(next) = self.judge(&driver, &follower)
                    && self.score(&next) < self.score(&linkage)
                {
                    samples = [first, second];
                    linkage = next;
                    better = true;
                }
            }
            if !better {
                step *= 0.5;
            }
        }
        Ok(linkage)
    }

    /// Whether interval arithmetic excludes every pivot within the limits.
    fn nowhere(&self, cancelled: &mut impl FnMut() -> bool) -> Result<bool, KinematicsError> {
        let region = self.region().map(|[lo, hi]| Interval::new(lo, hi));
        let finest = region.map(|r| r.width() * FINEST_PIECE);
        let ground = self.ground_region();
        let mut pieces = vec![region];
        let mut looked = 0;
        while let Some(k) = pieces.pop() {
            looked += 1;
            if looked % 256 == 0 && cancelled() {
                return Err(KinematicsError::Cancelled);
            }
            if self.excluded(ground, k) {
                continue;
            }
            if looked >= MAX_PIECES || (k[0].width() <= finest[0] && k[1].width() <= finest[1]) {
                return Ok(false);
            }
            let axis = usize::from(k[1].width() * finest[0] > k[0].width() * finest[1]);
            let mid = k[axis].midpoint();
            for half in [
                Interval::new(k[axis].lo(), mid),
                Interval::new(mid, k[axis].hi()),
            ] {
                let mut piece = k;
                piece[axis] = half;
                pieces.push(piece);
            }
        }
        Ok(true)
    }

    /// A box around the permitted part of the ground, in the body's frame at
    /// the first position and in the problem's unit.
    fn ground_region(&self) -> [Interval; 2] {
        let first = &self.positions[0];
        let (sin, cos) = (
            exactly(first.angle_rad).sin(),
            exactly(first.angle_rad).cos(),
        );
        let [x, y] = [
            (self.limits.fixed.x_m, first.x_m),
            (self.limits.fixed.y_m, first.y_m),
        ]
        .map(|([lo, hi], from)| (Interval::new(lo, hi) - exactly(from)) / exactly(self.unit));
        [cos * x + sin * y, cos * y - sin * x]
    }

    /// Whether no point of this piece of the body has a fixed pivot in the
    /// permitted part of the ground, at a permitted distance.
    fn excluded(&self, ground: [Interval; 2], k: [Interval; 2]) -> bool {
        let lines: Vec<[Interval; 3]> = self.steps.iter().map(|s| s.line(k)).collect();
        let mut c = ground;
        if !lines
            .iter()
            .all(|l| (l[0] * c[0] + l[1] * c[1] - l[2]).contains_zero())
        {
            return true;
        }
        for (i, p) in lines.iter().enumerate() {
            for q in &lines[i + 1..] {
                let cross = p[0] * q[1] - q[0] * p[1];
                if cross.contains_zero() {
                    continue;
                }
                let meet = [
                    (p[2] * q[1] - q[2] * p[1]) / cross,
                    (p[0] * q[2] - q[0] * p[2]) / cross,
                ];
                for (own, new) in c.iter_mut().zip(meet) {
                    match own.intersect(new) {
                        Some(both) => *own = both,
                        None => return true,
                    }
                }
            }
        }
        !self.may_allow(length(k, c, self.unit))
    }

    fn may_allow(&self, length_m: Interval) -> bool {
        length_m.hi() >= self.limits.link_m[0] && length_m.lo() <= self.limits.link_m[1]
    }

    /// Every pivot pair of five positions, or `None` when the positions are too
    /// special for the elimination.
    fn proven(
        &self,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Option<AllPivots>, KinematicsError> {
        let Some(plane) = solution_plane(&self.steps) else {
            return Ok(None);
        };
        let first = &self.positions[0];
        let far = |r: &Rectangle, from: [f64; 2]| {
            let [x, y] = [(r.x_m, from[0]), (r.y_m, from[1])]
                .map(|([lo, hi], at)| (lo - at).abs().max((hi - at).abs()));
            (x + y) / self.unit
        };
        let reach = far(&self.limits.moving, [0.0, 0.0])
            .max(far(&self.limits.fixed, [first.x_m, first.y_m]))
            .max(1.0);
        for mixture in MIXTURES {
            let all = all_pivots(&plane, mixture, 2.0 * reach * reach, cancelled)?;
            if all.undecided == 0 {
                return Ok(Some(all));
            }
        }
        Ok(None)
    }
}

/// A point given in the body's frame at the first position, on the ground.
fn on_the_ground(first: &BodyPosition, c: [Interval; 2], unit: f64) -> [Interval; 2] {
    let (s, cos) = (
        exactly(first.angle_rad).sin(),
        exactly(first.angle_rad).cos(),
    );
    let [a, b] = c.map(|x| x * exactly(unit));
    [
        exactly(first.x_m) + cos * a - s * b,
        exactly(first.y_m) + s * a + cos * b,
    ]
}

fn length(k: [Interval; 2], c: [Interval; 2], unit: f64) -> Interval {
    (square(k[0] - c[0]) + square(k[1] - c[1])).sqrt() * exactly(unit)
}

fn checked(positions: &[BodyPosition], limits: &LinkageLimits) -> Result<f64, KinematicsError> {
    if !(3..=5).contains(&positions.len()) {
        return Err(KinematicsError::InvalidInput(
            "a four-bar is designed for three, four or five positions",
        ));
    }
    if positions
        .iter()
        .any(|p| ![p.x_m, p.y_m, p.angle_rad].iter().all(|x| x.is_finite()))
    {
        return Err(KinematicsError::InvalidInput("a position is not finite"));
    }
    let [shortest, longest] = limits.link_m;
    if !limits.fixed.valid() || !limits.moving.valid() {
        return Err(KinematicsError::InvalidInput(
            "a pivot region needs a lower and a higher end in each direction",
        ));
    }
    if !(shortest.is_finite() && longest.is_finite() && shortest > 0.0 && shortest < longest) {
        return Err(KinematicsError::InvalidInput(
            "link lengths need 0 < shortest < longest",
        ));
    }
    if !(limits.min_transmission_rad > 0.0 && limits.min_transmission_rad < 0.5 * PI) {
        return Err(KinematicsError::InvalidInput(
            "the smallest transmission angle must lie between 0 and 90 deg",
        ));
    }
    let far = positions
        .iter()
        .map(|p| distance([p.x_m, p.y_m], [positions[0].x_m, positions[0].y_m]))
        .fold(0.0, f64::max);
    if far < 1.0e-9 * longest {
        return Err(KinematicsError::InvalidInput(
            "the body only turns on the spot: one pivot does that, not a linkage",
        ));
    }
    for (i, p) in positions.iter().enumerate() {
        for q in &positions[i + 1..] {
            if distance([p.x_m, p.y_m], [q.x_m, q.y_m]) < 1.0e-9 * far
                && wrap_angle_pi(p.angle_rad - q.angle_rad).abs() < 1.0e-9
            {
                return Err(KinematicsError::InvalidInput("two positions are the same"));
            }
        }
    }
    Ok(far)
}

/// Designs four-bar linkages that carry a body through three to five positions
/// in the order given.
///
/// Five positions: every pivot pair that exists is found and proven by interval
/// arithmetic, and every linkage they make is judged. Three or four: the
/// permitted region is sampled and the best linkages are improved until the
/// steps are a hundred-thousandth of the spacing; a better one may exist.
///
/// # Errors
/// [`KinematicsError::InvalidInput`] for positions or limits that make no
/// sense, [`KinematicsError::Cancelled`] when `cancelled` says so.
pub fn synthesize_four_bar(
    positions: &[BodyPosition],
    limits: &LinkageLimits,
    goal: LinkageGoal,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<LinkageSynthesis, KinematicsError> {
    let far = checked(positions, limits)?;
    let mut unit = 1.0_f64;
    while unit < far {
        unit *= 2.0;
    }
    while unit > 2.0 * far {
        unit *= 0.5;
    }
    let steps: Vec<Step<Interval>> = positions[1..]
        .iter()
        .map(|to| Step::<Interval>::new(&positions[0], to, unit))
        .collect();
    let problem = Problem {
        positions,
        limits,
        goal,
        unit,
        flat: steps.iter().map(Step::<Interval>::middle).collect(),
        steps,
    };
    let mut found = LinkageSynthesis {
        verdict: LinkageVerdict::Found,
        linkages: Vec::new(),
        pivots: Vec::new(),
        sliders: 0,
        discarded: Vec::new(),
        discards: DiscardCounts::default(),
    };
    if positions.len() == 5
        && let Some(all) = problem.proven(cancelled)?
    {
        problem.combine(all, &mut found);
        return Ok(found);
    }
    problem.search(&mut found, cancelled)?;
    Ok(found)
}

impl Problem<'_> {
    fn combine(&self, all: AllPivots, found: &mut LinkageSynthesis) {
        let first = &self.positions[0];
        found.sliders = all.sliders;
        let mut within = Vec::new();
        for (k, c) in all.boxes {
            let (k_m, c_m) = (
                k.map(|x| x * exactly(self.unit)),
                on_the_ground(first, c, self.unit),
            );
            let length_m = length(k, c, self.unit);
            let pair = PivotPair {
                fixed_m: c_m.map(Interval::midpoint),
                moving_m: k_m.map(Interval::midpoint),
                length_m: length_m.midpoint(),
                proven_within_m: Some(
                    [k_m[0], k_m[1], c_m[0], c_m[1]]
                        .iter()
                        .fold(0.0, |most, x| x.width().max(most)),
                ),
            };
            if self.limits.moving.may_hold(k_m)
                && self.limits.fixed.may_hold(c_m)
                && self.may_allow(length_m)
            {
                within.push(pair);
            }
            found.pivots.push(pair);
        }
        let exist = found.pivots.len();
        found.verdict = if exist < 2 {
            LinkageVerdict::Impossible(Impossibility::TooFewPivots { exist })
        } else if within.len() < 2 {
            LinkageVerdict::Impossible(Impossibility::PivotsOutsideLimits {
                exist,
                within: within.len(),
            })
        } else {
            LinkageVerdict::NoneUsable
        };
        for (i, driver) in within.iter().enumerate() {
            for (j, follower) in within.iter().enumerate() {
                if i == j {
                    continue;
                }
                match self.judge(driver, follower) {
                    Ok(linkage) => found.linkages.push(linkage),
                    Err(why) => {
                        found.discards.count(why);
                        found.discarded.push(DiscardedLinkage {
                            driver: *driver,
                            follower: *follower,
                            why,
                        });
                    }
                }
            }
        }
        found
            .linkages
            .sort_by(|a, b| self.score(a).total_cmp(&self.score(b)));
        if !found.linkages.is_empty() {
            found.verdict = LinkageVerdict::Found;
        }
    }

    fn search(
        &self,
        found: &mut LinkageSynthesis,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(), KinematicsError> {
        let mut look = 0;
        let Some((mut pivots, mut spacing_m)) = self.sampled(look, cancelled)? else {
            return Ok(());
        };
        let mut good = self.usable(&pivots, found, cancelled)?;
        while good.is_empty() {
            look += 1;
            let Some(finer) = self.sampled(look, cancelled)? else {
                break;
            };
            (pivots, spacing_m) = finer;
            good = self.usable(&pivots, found, cancelled)?;
        }
        let spacing = spacing_m / self.unit;
        let near = |a: &SynthesizedLinkage, b: &SynthesizedLinkage, within: f64| {
            [(&a.driver, &b.driver), (&a.follower, &b.follower)]
                .iter()
                .all(|(p, q)| {
                    distance(p.fixed_m, q.fixed_m) < within
                        && distance(p.moving_m, q.moving_m) < within
                })
        };
        let mut starts: Vec<(usize, usize, SynthesizedLinkage)> = Vec::new();
        for (_, i, j, linkage) in &good {
            if starts.len() == IMPROVED {
                break;
            }
            if !starts.iter().any(|s| near(&s.2, linkage, 2.5 * spacing_m)) {
                starts.push((*i, *j, linkage.clone()));
            }
        }
        let mut choice: Vec<SynthesizedLinkage> = Vec::new();
        for (i, j, linkage) in starts {
            choice.push(self.improve([pivots[i].0, pivots[j].0], linkage, spacing, cancelled)?);
        }
        // The best, then the best of those that are really different.
        choice.extend(good.into_iter().map(|g| g.3));
        choice.sort_by(|a, b| self.score(a).total_cmp(&self.score(b)));
        for linkage in choice {
            if found.linkages.len() == MAX_LINKAGES {
                break;
            }
            let known = found
                .linkages
                .iter()
                .any(|other| near(other, &linkage, DIFFERENT * linkage.size_m));
            if !known {
                found.linkages.push(linkage);
            }
        }
        if found.linkages.is_empty() {
            found.verdict = if pivots.is_empty() && self.nowhere(cancelled)? {
                LinkageVerdict::Impossible(Impossibility::NowhereWithinLimits)
            } else {
                LinkageVerdict::NoneFound {
                    pivots: pivots.len(),
                    spacing_m,
                }
            };
        }
        Ok(())
    }

    /// The linkages that these pivots make, best first, each with the numbers
    /// of its two pivots. Counts the others by what is wrong with them.
    #[allow(clippy::type_complexity)]
    fn usable(
        &self,
        pivots: &[(Sample, PivotPair)],
        found: &mut LinkageSynthesis,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Vec<(f64, usize, usize, SynthesizedLinkage)>, KinematicsError> {
        found.discards = DiscardCounts::default();
        let mut good: Vec<(f64, usize, usize, SynthesizedLinkage)> = Vec::new();
        for (i, (_, driver)) in pivots.iter().enumerate() {
            if cancelled() {
                return Err(KinematicsError::Cancelled);
            }
            for (j, (_, follower)) in pivots.iter().enumerate() {
                if i == j {
                    continue;
                }
                match self.judge(driver, follower) {
                    Ok(linkage) => good.push((self.score(&linkage), i, j, linkage)),
                    Err(why) => found.discards.count(why),
                }
            }
            if good.len() > 16_384 {
                good.sort_by(|a, b| a.0.total_cmp(&b.0));
                good.truncate(4_096);
            }
        }
        good.sort_by(|a, b| a.0.total_cmp(&b.0));
        Ok(good)
    }
}

#[cfg(test)]
mod tests;
