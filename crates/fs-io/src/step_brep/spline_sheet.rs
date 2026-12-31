//! A spline surface of a STEP solid, cut into its Bezier pieces.
//!
//! Both parameters run from 0 to 2π here, whatever knots the file has, so that a closed surface
//! turns like an angle and a trimmed face is meshed as one on a torus is.
//!
//! A flat triangle whose corners lie on the surface strays from it by at most
//! `(Saa a² + 2 Sab a b + Sbb b²) / 8`, where a and b are the sides of its box among the parameters
//! and the S are upper bounds of the second derivatives there. A piece gives them by the
//! differences of its control points. Where two pieces meet with a jump J of the slope, a triangle
//! across the line may stray `J a / 4` more: a point of the triangle is an average of its corners,
//! and on that average the corners on one side of it are at most a / 4 away.

use super::{StepBSplineCurve, StepBSplineSurface, StepBrepRefusal, check_cx, vec_add, vec_sub};
use fs_exec::Cx;
use fs_geom::{Point3, Vec3};
use fs_math::det;
use std::f64::consts::TAU;

/// What counts as the same point, as a share of the size of the surface: the rounding of a file.
const SAME: f64 = 1e-6;
/// How near a corner of a face is to a collapsed side that it is meant to be on, as the same share.
/// Files are rounded less finely there: a supplier's speaker has 2e-5, and the corners beside such
/// sides start at 2e-2. How far off the corner really is counts as an error of its triangles.
const AT_POLE: f64 = 1e-4;
const MOST_DEGREE: usize = 25;
/// Knots closer than this share of the whole range are one knot.
const SAME_KNOT: f64 = 1e-10;
/// The bounds of a rational piece tighten as it gets smaller, so each is halved this many times.
const HALVINGS: usize = 2;
/// How many places the nearest point is looked for from.
const STARTS: usize = 12;

type Place = [f64; 2];
/// A control point times its weight, seen from the origin of the sheet, and the weight.
type Weighted = [f64; 4];
type Rows = Vec<Vec<Weighted>>;

/// What bounds a triangle's distance within a box of places.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Bend {
    /// Second derivatives by the first place twice, by both, by the second twice.
    second: [f64; 3],
    /// Jumps of the slope along each place, summed over the lines inside the box.
    kink: Place,
    /// How far apart the two sides of a seam inside the box are.
    gap: f64,
    slope: Place,
}

impl Bend {
    /// Eight times the bound for a box with the sides `a` and `b`.
    pub(super) fn over(self, [a, b]: Place) -> f64 {
        let [aa, ab, bb] = self.second;
        aa * a * a
            + 2.0 * ab * a * b
            + bb * b * b
            + 2.0 * (self.kink[0] * a + self.kink[1] * b)
            + 8.0 * self.gap
    }

    /// Scales under which equal steps bend about equally. Along a straight line it is its length
    /// that counts, a little.
    pub(super) fn stretch(self, size: f64) -> Place {
        let [aa, _, bb] = self.second;
        [(aa, self.slope[0]), (bb, self.slope[1])]
            .map(|(bend, slope)| det::sqrt(bend + slope * slope / (16.0 * size)))
    }
}

/// One Bezier piece.
#[derive(Debug, Clone)]
struct Piece {
    net: Rows,
    bend: Bend,
}

#[derive(Debug, Clone)]
pub(super) struct SplineSheet {
    origin: Point3,
    pub(super) size: f64,
    /// Where the pieces begin and end along each place.
    breaks: [Vec<f64>; 2],
    /// By the first place, then by the second.
    pieces: Vec<Piece>,
    /// The jump of the slope across the start of each row of pieces. The first is the seam's.
    kinks: [Vec<f64>; 2],
    /// Which places come round again after a full turn.
    pub(super) closed: [bool; 2],
    gaps: Place,
    /// Sides that are a single point: the place that is fixed there, its value, and the point.
    poles: Vec<(usize, f64, Point3)>,
    /// Points all over the surface to look for the nearest place from.
    cloud: Vec<(Vec3, Place)>,
}

fn part(p: Weighted) -> Vec3 {
    Vec3::new(p[0], p[1], p[2])
}

fn mix(a: Weighted, b: Weighted, t: f64) -> Weighted {
    [0, 1, 2, 3].map(|k| (1.0 - t) * a[k] + t * b[k])
}

fn mixed(a: &[Weighted], b: &[Weighted], t: f64) -> Vec<Weighted> {
    a.iter().zip(b).map(|(&a, &b)| mix(a, b, t)).collect()
}

fn less(a: Weighted, b: Weighted) -> Weighted {
    [0, 1, 2, 3].map(|k| a[k] - b[k])
}

fn turned(rows: &[Vec<Weighted>]) -> Rows {
    (0..rows[0].len())
        .map(|j| rows.iter().map(|row| row[j]).collect())
        .collect()
}

/// The knots with those that differ by rounding made equal.
fn snapped(knots: &[f64], degree: usize) -> Vec<f64> {
    let whole = knots[knots.len() - 1 - degree] - knots[degree];
    let mut out: Vec<f64> = Vec::with_capacity(knots.len());
    for &knot in knots {
        let last = out.last().copied().unwrap_or(knot);
        out.push(if knot - last <= SAME_KNOT * whole {
            last
        } else {
            knot
        });
    }
    out
}

/// Insert knots until every piece between two of them has control points of its own.
/// Returns where the pieces begin and end, from 0 to 2π, and `degree + 1` rows for each.
fn cut(knots: &[f64], degree: usize, rows: Rows, cx: &Cx<'_>) -> Result<Cut, StepBrepRefusal> {
    let (mut knots, mut rows) = (knots.to_vec(), rows);
    let (from, to) = (knots[degree], knots[rows.len()]);
    let mut breaks = knots.clone();
    breaks.retain(|t| (from..=to).contains(t));
    breaks.dedup();
    for &t in &breaks {
        check_cx(cx, "spline_pieces")?;
        loop {
            let after = knots.partition_point(|&k| k <= t);
            let times = after - knots.partition_point(|&k| k < t);
            if times >= degree {
                break;
            }
            let last = after - 1;
            let next = (0..=rows.len())
                .map(|i| {
                    if i + degree <= last {
                        rows[i].clone()
                    } else if i + times > last {
                        rows[i - 1].clone()
                    } else {
                        let share = (t - knots[i]) / (knots[i + degree] - knots[i]);
                        mixed(&rows[i - 1], &rows[i], share)
                    }
                })
                .collect();
            rows = next;
            knots.insert(after, t);
        }
    }
    let pieces = breaks
        .windows(2)
        .map(|pair| {
            let last = knots.partition_point(|&k| k <= pair[0]) - 1;
            rows[last - degree..=last].to_vec()
        })
        .collect();
    let scale = TAU / (to - from);
    let breaks = breaks.iter().map(|t| (t - from) * scale).collect();
    Ok(Cut { breaks, pieces })
}

struct Cut {
    breaks: Vec<f64>,
    pieces: Vec<Rows>,
}

impl Cut {
    fn halved(self) -> Self {
        let mut breaks = vec![self.breaks[0]];
        for pair in self.breaks.windows(2) {
            breaks.extend([0.5 * (pair[0] + pair[1]), pair[1]]);
        }
        let mut pieces = Vec::with_capacity(2 * self.pieces.len());
        for mut rows in self.pieces {
            let count = rows.len();
            let (mut low, mut high) = (vec![rows[0].clone()], vec![rows[count - 1].clone()]);
            while rows.len() > 1 {
                rows = rows
                    .windows(2)
                    .map(|two| mixed(&two[0], &two[1], 0.5))
                    .collect();
                low.push(rows[0].clone());
                high.push(rows[rows.len() - 1].clone());
            }
            high.reverse();
            pieces.extend([low, high]);
        }
        Self { breaks, pieces }
    }
}

/// The Bernstein polynomials of a degree at `t`, and their slopes.
fn bernstein(degree: usize, t: f64) -> ([f64; MOST_DEGREE + 1], [f64; MOST_DEGREE + 1]) {
    let (mut value, mut slope) = ([0.0; MOST_DEGREE + 1], [0.0; MOST_DEGREE + 1]);
    value[0] = 1.0;
    for d in 1..=degree {
        if d == degree {
            for i in 0..=d {
                let before = if i > 0 { value[i - 1] } else { 0.0 };
                let here = if i < d { value[i] } else { 0.0 };
                slope[i] = d as f64 * (before - here);
            }
        }
        for i in (0..=d).rev() {
            let before = if i > 0 { value[i - 1] } else { 0.0 };
            value[i] = t * before + (1.0 - t) * value[i];
        }
    }
    (value, slope)
}

/// Bounds over one piece whose sides are `wide` among the places.
///
/// With A = w (P - c) the surface is c + A / w and stays within R = max |P - c| of c. For the
/// least weight w0, |Sa| <= (|Aa| + R |wa|) / w0 and
/// |Sab| <= (|Aab| + |Sa| |wb| + |Sb| |wa| + R |wab|) / w0.
fn bend_of_piece(net: &[Vec<Weighted>], wide: Place) -> Bend {
    let points: Vec<Vec3> = net
        .iter()
        .flatten()
        .map(|&p| part(p).scale(p[3].recip()))
        .collect();
    let low = points.iter().fold([f64::INFINITY; 3], |low, p| {
        [low[0].min(p.x), low[1].min(p.y), low[2].min(p.z)]
    });
    let high = points.iter().fold([f64::NEG_INFINITY; 3], |high, p| {
        [high[0].max(p.x), high[1].max(p.y), high[2].max(p.z)]
    });
    let [x, y, z] = [0, 1, 2].map(|k| 0.5 * (low[k] + high[k]));
    let middle = Vec3::new(x, y, z);
    let far = |points: &[Vec3]| {
        points
            .iter()
            .map(|&p| vec_sub(p, middle).norm())
            .fold(0.0, f64::max)
    };
    let reach = far(&points);
    let least = net
        .iter()
        .flatten()
        .map(|p| p[3])
        .fold(f64::INFINITY, f64::min);
    let net: Rows = net
        .iter()
        .map(|row| {
            row.iter()
                .map(|p| {
                    [
                        p[0] - p[3] * middle.x,
                        p[1] - p[3] * middle.y,
                        p[2] - p[3] * middle.z,
                        p[3],
                    ]
                })
                .collect()
        })
        .collect();
    // The control points of a derivative, and the largest of their points and of their weights.
    let along = |rows: &Rows| -> Rows {
        let degree = (rows.len() - 1) as f64;
        rows.windows(2)
            .map(|two| {
                let steps = two[1].iter().zip(&two[0]);
                steps
                    .map(|(&b, &a)| less(b, a).map(|k| k * degree))
                    .collect()
            })
            .collect()
    };
    let most = |rows: &Rows| {
        rows.iter().flatten().fold((0.0_f64, 0.0_f64), |(a, w), p| {
            (a.max(part(*p).norm()), w.max(p[3].abs()))
        })
    };
    let across = |rows: &Rows| -> Rows {
        if rows.is_empty() {
            return Vec::new();
        }
        turned(&along(&turned(rows)))
    };
    let flat = net[0].len() == 1;
    let by_a = along(&net);
    let by_b = if flat { Vec::new() } else { across(&net) };
    let ((a1, w1), (a2, w2)) = (most(&by_a), most(&by_b));
    let (sa, sb) = ((a1 + reach * w1) / least, (a2 + reach * w2) / least);
    let twice = |rows: &Rows, other: bool| {
        if rows.is_empty() || (!other && rows.len() == 1) || (other && rows[0].len() == 1) {
            (0.0, 0.0)
        } else if other {
            most(&across(rows))
        } else {
            most(&along(rows))
        }
    };
    let (aa, waa) = twice(&by_a, false);
    let (ab, wab) = twice(&by_a, true);
    let (bb, wbb) = twice(&by_b, true);
    let second = [
        (aa + 2.0 * sa * w1 + reach * waa) / least / (wide[0] * wide[0]),
        (ab + sa * w2 + sb * w1 + reach * wab) / least / (wide[0] * wide[1]),
        (bb + 2.0 * sb * w2 + reach * wbb) / least / (wide[1] * wide[1]),
    ];
    // The sums above are rounded; this is far more than that costs.
    let up = |value: f64| {
        if value.is_finite() {
            value * (1.0 + 1e-9)
        } else {
            f64::INFINITY
        }
    };
    Bend {
        second: second.map(up),
        slope: [up(sa / wide[0]), up(sb / wide[1])],
        ..Bend::default()
    }
}

/// An upper bound of the jump of the slope where the last row of `before` is the first of `after`.
///
/// It is (w dA - A dw) / w², with the jumps dA and dw. Both products are splines again, and what
/// bounds them is their control points. So arcs that join smoothly count as smooth although their
/// weights turn sharply.
fn kink(before: &Rows, after: &Rows, wide: [f64; 2]) -> f64 {
    let (degree, ends) = (before.len() - 1, &before[before.len() - 1]);
    let starts = &after[0];
    let same =
        |a: &Weighted, b: &Weighted| (a[3] - b[3]).abs() <= 1e-9 * a[3].abs().max(b[3].abs());
    let slope_of = |rows: &Rows, k: usize, j: usize, wide: f64| {
        less(rows[k + 1][j], rows[k][j]).map(|v| v * degree as f64 / wide)
    };
    if !ends.iter().zip(starts).all(|(a, b)| same(a, b)) {
        return bend_of_piece(before, [wide[0], 1.0]).slope[0]
            + bend_of_piece(after, [wide[1], 1.0]).slope[0];
    }
    let jumps: Vec<Weighted> = (0..ends.len())
        .map(|j| {
            less(
                slope_of(after, 0, j, wide[1]),
                slope_of(before, degree - 1, j, wide[0]),
            )
        })
        .collect();
    let across = ends.len() - 1;
    let choose = |n: usize, k: usize| (0..k).fold(1.0, |c, i| c * (n - i) as f64 / (i + 1) as f64);
    let mut most = 0.0_f64;
    for k in 0..=2 * across {
        let mut sum = Vec3::new(0.0, 0.0, 0.0);
        for i in k.saturating_sub(across)..=k.min(across) {
            let (here, jump) = (starts[i], jumps[k - i]);
            let share = choose(across, i) * choose(across, k - i) / choose(2 * across, k);
            let term = vec_sub(part(jump).scale(here[3]), part(here).scale(jump[3]));
            sum = vec_add(sum, term.scale(share));
        }
        most = most.max(sum.norm());
    }
    let least = ends
        .iter()
        .chain(starts)
        .map(|p| p[3])
        .fold(f64::INFINITY, f64::min);
    let jump = most / (least * least);
    if jump.is_finite() {
        jump
    } else {
        f64::INFINITY
    }
}

impl SplineSheet {
    pub(super) fn new(
        bs: &StepBSplineSurface,
        id: u64,
        source_fingerprint: u64,
        cx: &Cx<'_>,
    ) -> Result<Self, StepBrepRefusal> {
        bs.validate(source_fingerprint)?;
        Self::of(
            [bs.degree_u, bs.degree_v],
            [&bs.knots_u, &bs.knots_v],
            &bs.control_points,
            &bs.weights,
            (id, source_fingerprint),
            cx,
        )
    }

    /// Upper bounds of the second derivative of a curve whose parameter runs from 0 to 1, and of the
    /// jumps of its slope, together.
    pub(super) fn bend_of_curve(
        bs: &StepBSplineCurve,
        id: u64,
        source_fingerprint: u64,
        cx: &Cx<'_>,
    ) -> Result<[f64; 2], StepBrepRefusal> {
        let points: Vec<Vec<Point3>> = bs.control_points.iter().map(|&p| vec![p]).collect();
        let weights: Vec<Vec<f64>> = bs.weights.iter().map(|&w| vec![w]).collect();
        let across = [0.0, 1.0];
        let sheet = Self::of(
            [bs.degree, 0],
            [&bs.knots, &across],
            &points,
            &weights,
            (id, source_fingerprint),
            cx,
        )?;
        let open = Self {
            closed: [false; 2],
            ..sheet
        };
        let bend = open.bend([0.0, 0.0], [TAU, 0.0]);
        Ok([bend.second[0] * TAU * TAU, bend.kink[0] * TAU])
    }

    fn of(
        degrees: [usize; 2],
        knots: [&[f64]; 2],
        points: &[Vec<Point3>],
        weights: &[Vec<f64>],
        (id, source_fingerprint): (u64, u64),
        cx: &Cx<'_>,
    ) -> Result<Self, StepBrepRefusal> {
        let refused = |what: &str| StepBrepRefusal::Geometry {
            source_fingerprint,
            stage: "spline_pieces",
            what: format!("the spline of #{id} {what}"),
        };
        if degrees.iter().any(|&degree| degree > MOST_DEGREE) {
            return Err(refused("has a degree over 25"));
        }
        let knots = [0, 1].map(|axis| snapped(knots[axis], degrees[axis]));
        for (knots, degree) in knots.iter().zip(degrees) {
            let (from, to) = (knots[degree], knots[knots.len() - 1 - degree]);
            let torn = knots
                .windows(degree + 1)
                .any(|same| from < same[0] && same[0] < to && same[0] == same[degree]);
            if torn && degree > 0 {
                return Err(refused("is torn at a knot"));
            }
        }
        let (mut low, mut high) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in points.iter().flatten() {
            for (k, value) in [p.x, p.y, p.z].into_iter().enumerate() {
                (low[k], high[k]) = (low[k].min(value), high[k].max(value));
            }
        }
        let [x, y, z] = [0, 1, 2].map(|k| 0.5 * (low[k] + high[k]));
        let origin = Point3::new(x, y, z);
        let size = Point3::new(high[0], high[1], high[2])
            .delta_from(Point3::new(low[0], low[1], low[2]))
            .norm();
        if !(size.is_finite() && size > 0.0) {
            return Err(refused("has no size"));
        }
        let heaviest = weights
            .iter()
            .flatten()
            .fold(0.0_f64, |most, &w| most.max(w));
        let rows: Rows = points
            .iter()
            .zip(weights)
            .map(|(points, weights)| {
                let pairs = points.iter().zip(weights);
                pairs
                    .map(|(p, w)| {
                        let (d, w) = (p.delta_from(origin), w / heaviest);
                        [d.x * w, d.y * w, d.z * w, w]
                    })
                    .collect()
            })
            .collect();
        let rational = weights.iter().flatten().any(|w| w / heaviest != 1.0);
        let halvings = |degree: usize| if rational && degree > 0 { HALVINGS } else { 0 };

        // First along one place, then every strip along the other.
        let mut strips = cut(&knots[0], degrees[0], rows, cx)?;
        for _ in 0..halvings(degrees[0]) {
            strips = strips.halved();
        }
        let mut pieces = Vec::new();
        let mut across = Vec::new();
        for strip in &strips.pieces {
            let mut parts = cut(&knots[1], degrees[1], turned(strip), cx)?;
            for _ in 0..halvings(degrees[1]) {
                parts = parts.halved();
            }
            across = parts.breaks;
            pieces.extend(parts.pieces.iter().map(|part| turned(part)));
        }
        let breaks = [strips.breaks, across];
        let count = [0, 1].map(|axis| breaks[axis].len() - 1);
        let wide = |axis: usize, i: usize| breaks[axis][i + 1] - breaks[axis][i];

        // Which sides are the same line, and which are one point.
        let point = |p: Weighted| origin.offset(part(p).scale(p[3].recip()));
        let side = |axis: usize, end: bool| -> Vec<Weighted> {
            let at = if end { count[axis] - 1 } else { 0 };
            (0..count[1 - axis])
                .flat_map(|k| {
                    let net: &Rows = &pieces[if axis == 0 {
                        at * count[1] + k
                    } else {
                        k * count[1] + at
                    }];
                    let net = if axis == 0 { net.clone() } else { turned(net) };
                    net[if end { net.len() - 1 } else { 0 }].clone()
                })
                .collect()
        };
        let (mut closed, mut gaps, mut poles) = ([false; 2], [0.0; 2], Vec::new());
        for axis in 0..2 {
            let ends = [side(axis, false), side(axis, true)];
            let gap = ends[0]
                .iter()
                .zip(&ends[1])
                .map(|(&a, &b)| point(a).delta_from(point(b)).norm())
                .fold(0.0, f64::max);
            closed[axis] = degrees[axis] > 0 && gap <= SAME * size;
            gaps[axis] = gap;
            for (end, value) in ends.iter().zip([0.0, TAU]) {
                let first = point(end[0]);
                let one = end
                    .iter()
                    .all(|&p| point(p).delta_from(first).norm() <= SAME * size);
                if one && degrees[1 - axis] > 0 {
                    poles.push((axis, value, first));
                }
            }
        }

        let mut kinks = [vec![0.0_f64; count[0]], vec![0.0_f64; count[1]]];
        for axis in 0..2 {
            for i in 0..count[axis] {
                check_cx(cx, "spline_kinks")?;
                if i == 0 && !closed[axis] {
                    continue;
                }
                let before = (i + count[axis] - 1) % count[axis];
                for k in 0..count[1 - axis] {
                    let net = |i: usize| -> Rows {
                        if axis == 0 {
                            pieces[i * count[1] + k].clone()
                        } else {
                            turned(&pieces[k * count[1] + i])
                        }
                    };
                    let jump = kink(&net(before), &net(i), [wide(axis, before), wide(axis, i)]);
                    kinks[axis][i] = kinks[axis][i].max(jump);
                }
            }
        }
        let mut done = Vec::with_capacity(pieces.len());
        for (n, net) in pieces.into_iter().enumerate() {
            let bend = bend_of_piece(&net, [wide(0, n / count[1]), wide(1, n % count[1])]);
            done.push(Piece { net, bend });
        }
        let mut sheet = Self {
            origin,
            size,
            breaks,
            pieces: done,
            kinks,
            closed,
            gaps,
            poles,
            cloud: Vec::new(),
        };
        let mut cloud = Vec::with_capacity(2 * sheet.pieces.len());
        for a in sheet.breaks[0].windows(2) {
            check_cx(cx, "spline_cloud")?;
            for b in sheet.breaks[1].windows(2) {
                for (s, t) in [(0.0, 0.0), (0.5, 0.5), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                    let place = [a[0] + s * (a[1] - a[0]), b[0] + t * (b[1] - b[0])];
                    cloud.push((sheet.jet(place)[0], place));
                }
            }
        }
        sheet.cloud = cloud;
        Ok(sheet)
    }

    pub(super) fn origin(&self) -> Point3 {
        self.origin
    }

    fn pole_at(&self, p: Point3) -> Option<(usize, f64)> {
        self.poles
            .iter()
            .find(|(_, _, pole)| p.delta_from(*pole).norm() <= AT_POLE * self.size)
            .map(|&(axis, value, _)| (axis, value))
    }

    pub(super) fn on_pole(&self, p: Point3) -> bool {
        self.pole_at(p).is_some()
    }

    /// The collapsed side a point is on, seen from a place next to it: which place is fixed there,
    /// and its value. Where the surface closes at that side, it is there again after each turn.
    pub(super) fn pole_beside(&self, p: Point3, beside: Place) -> Option<(usize, f64)> {
        let (axis, value) = self.pole_at(p)?;
        let turns = if self.closed[axis] {
            ((beside[axis] - value) / TAU).round()
        } else {
            0.0
        };
        Some((axis, value + turns * TAU))
    }

    fn count(&self, axis: usize) -> usize {
        self.breaks[axis].len() - 1
    }

    /// A place within the surface, and how many turns away it was.
    fn home(&self, axis: usize, value: f64) -> (f64, f64) {
        if !self.closed[axis] {
            return (value.clamp(0.0, TAU), 0.0);
        }
        let turns = (value / TAU).floor();
        ((value - turns * TAU).clamp(0.0, TAU), turns)
    }

    /// The surface at a place, seen from the origin, and its two slopes.
    fn jet(&self, place: Place) -> [Vec3; 3] {
        let at = [0, 1].map(|axis| {
            let (value, _) = self.home(axis, place[axis]);
            let breaks = &self.breaks[axis];
            let i = breaks
                .partition_point(|&start| start <= value)
                .clamp(1, breaks.len() - 1)
                - 1;
            let wide = breaks[i + 1] - breaks[i];
            (i, (value - breaks[i]) / wide, wide)
        });
        let net = &self.pieces[at[0].0 * self.count(1) + at[1].0].net;
        let (a, da) = bernstein(net.len() - 1, at[0].1);
        let (b, db) = bernstein(net[0].len() - 1, at[1].1);
        let mut sums = [[0.0_f64; 4]; 3];
        for (i, row) in net.iter().enumerate() {
            for (j, p) in row.iter().enumerate() {
                for (sum, share) in sums
                    .iter_mut()
                    .zip([a[i] * b[j], da[i] * b[j], a[i] * db[j]])
                {
                    for k in 0..4 {
                        sum[k] += share * p[k];
                    }
                }
            }
        }
        let weight = sums[0][3].recip();
        let here = part(sums[0]).scale(weight);
        let slope =
            |sum: Weighted, wide: f64| vec_sub(part(sum), here.scale(sum[3])).scale(weight / wide);
        [here, slope(sums[1], at[0].2), slope(sums[2], at[1].2)]
    }

    pub(super) fn point(&self, place: Place) -> Point3 {
        self.origin.offset(self.jet(place)[0])
    }

    /// The place of the point of the surface next to `p`, looked for from `last` first.
    pub(super) fn place(&self, p: Point3, last: Option<Place>) -> Place {
        let target = p.delta_from(self.origin);
        let near = last.map(|last| self.settle(target, last));
        if let Some((off, place)) = near
            && off <= SAME * self.size
        {
            return place;
        }
        // From the points of the cloud that are closest.
        let mut starts: Vec<(f64, usize)> = self
            .cloud
            .iter()
            .enumerate()
            .map(|(n, (point, _))| (vec_sub(*point, target).norm(), n))
            .collect();
        let order = |a: &(f64, usize), b: &(f64, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        let few = starts.len().min(STARTS);
        starts.select_nth_unstable_by(few - 1, order);
        starts[..few].sort_unstable_by(order);
        starts[..few]
            .iter()
            .map(|&(_, n)| self.settle(target, self.cloud[n].1))
            .chain(near)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or([0.0, 0.0], |(_, place)| place)
    }

    /// Walk to the nearest point of the surface (Levenberg and Marquardt). Returns how far it is.
    fn settle(&self, target: Vec3, start: Place) -> (f64, Place) {
        let mut at = start;
        let [here, mut by_a, mut by_b] = self.jet(at);
        let mut miss = vec_sub(here, target);
        let mut damp = 0.0_f64;
        for _ in 0..80 {
            let pull = [by_a.dot(miss), by_b.dot(miss)];
            let (aa, ab, bb) = (by_a.dot(by_a), by_a.dot(by_b), by_b.dot(by_b));
            let least = 1e-24 * (aa + bb);
            // A place at the end of an open surface stays there while it is pulled outwards.
            let held = [0, 1].map(|axis| {
                let stiff = [aa, bb][axis] <= least;
                let out =
                    (at[axis] <= 0.0 && pull[axis] > 0.0) || (at[axis] >= TAU && pull[axis] < 0.0);
                stiff || (out && !self.closed[axis])
            });
            let (da, db) = (aa * (1.0 + damp), bb * (1.0 + damp));
            let step = match held {
                [true, true] => break,
                [true, false] => [0.0, -pull[1] / db],
                [false, true] => [-pull[0] / da, 0.0],
                [false, false] => {
                    let whole = da * db - ab * ab;
                    if whole <= 1e-14 * da * db {
                        [-pull[0] / da * 0.5, -pull[1] / db * 0.5]
                    } else {
                        [
                            (ab * pull[1] - db * pull[0]) / whole,
                            (ab * pull[0] - da * pull[1]) / whole,
                        ]
                    }
                }
            };
            let next = [0, 1].map(|axis| {
                let value = at[axis] + step[axis];
                if self.closed[axis] {
                    value
                } else {
                    value.clamp(0.0, TAU)
                }
            });
            let moved = vec_add(by_a.scale(next[0] - at[0]), by_b.scale(next[1] - at[1])).norm();
            let [there, next_a, next_b] = self.jet(next);
            let left = vec_sub(there, target);
            if left.dot(left) < miss.dot(miss) {
                (at, miss, by_a, by_b) = (next, left, next_a, next_b);
                damp *= 0.1;
            } else {
                damp = (damp * 10.0).max(1e-3);
            }
            if moved <= 1e-14 * self.size || damp > 1e9 {
                break;
            }
        }
        (miss.norm(), at)
    }

    /// Bounds within the box between two places.
    pub(super) fn bend(&self, low: Place, high: Place) -> Bend {
        let mut all = Bend::default();
        let spans = [0, 1].map(|axis| {
            let (breaks, count) = (&self.breaks[axis], self.count(axis));
            let (from, turn) = self.home(axis, low[axis]);
            let first = breaks.partition_point(|&b| b <= from).clamp(1, count) - 1;
            let (to, turns) = if self.closed[axis] && high[axis] > low[axis] {
                // A box that ends at the seam does not cross it.
                let turns = (high[axis] / TAU).ceil() - 1.0;
                ((high[axis] - turns * TAU).clamp(0.0, TAU), turns)
            } else {
                self.home(axis, high[axis])
            };
            let last = breaks.partition_point(|&b| b < to).clamp(1, count) - 1;
            let round = ((turns - turn) * count as f64) as usize;
            // More than one turn is all of it.
            first..=(last + round).clamp(first, first + count)
        });
        for axis in 0..2 {
            for line in *spans[axis].start() + 1..=*spans[axis].end() {
                all.kink[axis] += self.kinks[axis][line % self.count(axis)];
                if line.is_multiple_of(self.count(axis)) {
                    all.gap += self.gaps[axis];
                }
            }
        }
        for i in spans[0].clone() {
            for j in spans[1].clone() {
                let piece = &self.pieces[i % self.count(0) * self.count(1) + j % self.count(1)];
                for k in 0..3 {
                    all.second[k] = all.second[k].max(piece.bend.second[k]);
                }
                for k in 0..2 {
                    all.slope[k] = all.slope[k].max(piece.bend.slope[k]);
                }
            }
        }
        all
    }
}
