//! Sound radiated by a vibrating body of revolution, one angular order at a time.
//!
//! A loudspeaker cone in the end of a can, a ringing bell, a buoy, the dished
//! end of a pressure vessel, a hatch on a round tank and a film stretched over
//! a tube are one case: a closed surface `r = r(s), z = z(s)` turned about an
//! axis and moving with the normal velocity `v(s) cos(m theta)`. The angle
//! separates, so the surface integral equation
//!
//! ```text
//! p / 2 = int (p dG/dn' - G dp/dn') dS',   G = exp(i k R) / (4 pi R),
//! dp/dn = i k rho c v,   time factor exp(-i w t)
//! ```
//!
//! is solved on the outline alone, with some tens of unknowns where a
//! triangulated surface needs thousands. The pressure runs through three Gauss
//! nodes on every straight piece of the outline, and the pieces shrink towards
//! its corners, where the exact pressure has an infinite slope.
//!
//! The equation alone also admits the standing waves of the space inside the
//! surface, and near one of their frequencies its solution is worthless. A
//! second set of equations, zero pressure at points inside, excludes them
//! (Schenck, J. Acoust. Soc. Am. 44 (1968) 41-58, "CHIEF"); both sets are met in
//! the least-squares sense.
//!
//! The resistance is found twice: from the pressure on the surface, and from
//! the sound that arrives far away. Far away every direction's contribution is
//! a square, and the angular integrals are Bessel functions, so it stays
//! accurate where a high order hardly radiates and the surface integral has
//! only roundoff left. [`RevolvedBody::loads`] refuses a frequency at which the
//! two disagree.
//!
//! No claim: a body that is not closed, a floor or another body nearby, losses
//! in the gas, motion along the surface.

use crate::helmholtz::gauss_legendre;
use fs_la::eigen_complex::{LuComplex, lu_complex};
use fs_math::{c64::C64, det};
use std::f64::consts::PI;

#[path = "../../fs-math/src/special/disk_modes.rs"]
#[allow(dead_code)]
mod disk_modes;
use disk_modes::bessel_j;

/// Nodes of the pressure on each piece of the outline.
const PER_PIECE: usize = 3;
/// Most unknowns one angular order may have.
pub const MAX_NODES: usize = 900;
/// Highest angular order.
pub const MAX_ORDER: usize = 48;
/// Points inside the body at which the pressure must vanish.
const INSIDE: usize = 16;
/// The surface and the far field may disagree by this share of the resistance,
const POWER_TOLERANCE: f64 = 0.02;
/// beyond this share of the whole impedance.
const SURFACE_FLOOR: f64 = 1e-5;
/// A corner turns the outline by more than this [rad].
const CORNER: f64 = 0.35;
/// Each smaller piece towards a corner has this share of the one before.
const SHRINK: f64 = 0.35;
/// The thinnest layer at a corner, against the side it lies on: thinner ones would drown in the rounding of their ends.
const THINNEST: f64 = 1e-9;

/// One pressure node, standing for the ring that its turn about the axis makes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node {
    pub radius: f64,
    pub height: f64,
    /// Outward normal: its radial and its axial part.
    pub normal: [f64; 2],
    /// Surface that the node stands for, `2 pi r ds`.
    pub area: f64,
}

/// A straight piece of the outline, the gas on its right.
#[derive(Clone, Copy, Debug)]
struct Piece {
    start: [f64; 2],
    end: [f64; 2],
    length: f64,
    normal: [f64; 2],
}

impl Piece {
    fn new(start: [f64; 2], end: [f64; 2]) -> Piece {
        let d = [end[0] - start[0], end[1] - start[1]];
        let length = det::hypot(d[0], d[1]);
        Piece { start, end, length, normal: [d[1] / length, -d[0] / length] }
    }

    /// The point at `t` in [-1, 1].
    fn at(&self, t: f64) -> [f64; 2] {
        let s = 0.5 * (t + 1.0);
        [0, 1].map(|k| self.start[k] + (self.end[k] - self.start[k]) * s)
    }

    /// The nearest point to `x`: its place on [-1, 1] and its distance.
    fn nearest(&self, x: [f64; 2]) -> (f64, f64) {
        let along = (0..2)
            .map(|k| (x[k] - self.start[k]) * (self.end[k] - self.start[k]))
            .sum::<f64>()
            / (self.length * self.length);
        let t = 2.0 * along.clamp(0.0, 1.0) - 1.0;
        let y = self.at(t);
        (t, det::hypot(x[0] - y[0], x[1] - y[1]))
    }
}

/// The normal velocities of one angular order: `shapes[i][node]` times
/// `cos(order theta)`.
#[derive(Clone, Debug)]
pub struct Motion {
    pub order: usize,
    pub shapes: Vec<Vec<f64>>,
}

/// What the gas answers to one [`Motion`], per unit of `rho c`.
#[derive(Clone, Debug)]
pub struct Load {
    pub order: usize,
    /// `int shape_r p_s dS / (rho c)` [m^2], row-major in (r, s). The time
    /// factor is `exp(-i w t)`, so a moved mass is a negative imaginary part.
    pub impedance: Vec<C64>,
    /// Its real part as the sound that arrives far away.
    pub resistance: Vec<f64>,
    /// Largest disagreement of the two on the diagonal, relative to the latter,
    /// beyond the floor of the surface integral.
    pub power_defect: f64,
}

/// One order's equations at the nodes and the points inside, and the factor of
/// their normal equations.
struct Equations {
    matrix: Vec<C64>,
    factor: LuComplex,
    nodes: usize,
}

impl Equations {
    /// The pressure at the nodes for the right-hand side `drive(row)`.
    fn solve(&self, drive: impl Fn(usize) -> C64) -> Vec<C64> {
        let mut p = vec![C64::ZERO; self.nodes];
        for (row, line) in self.matrix.chunks_exact(self.nodes).enumerate() {
            let drive = drive(row);
            for (sum, a) in p.iter_mut().zip(line) {
                *sum = *sum + a.conj() * drive;
            }
        }
        self.factor.solve(&mut p);
        p
    }
}

/// A closed surface of revolution, cut up for wavenumbers up to a highest one.
#[derive(Clone, Debug)]
pub struct RevolvedBody {
    pieces: Vec<Piece>,
    nodes: Vec<Node>,
    inside: Vec<[f64; 2]>,
    highest_k: f64,
    size: f64,
}

/// `0.5, 0.25, 0.75, ...`: the digits of `i` mirrored at the point.
fn mirrored(mut i: usize, base: usize) -> f64 {
    let (mut value, mut share) = (0.0, 1.0);
    while i > 0 {
        share /= base as f64;
        value += share * (i % base) as f64;
        i /= base;
    }
    value
}

/// Every Lagrange polynomial of `nodes` at `t`.
fn lagrange(nodes: &[f64], t: f64) -> [f64; PER_PIECE] {
    let mut out = [1.0; PER_PIECE];
    for (i, value) in out.iter_mut().enumerate() {
        for (j, &node) in nodes.iter().enumerate() {
            if j != i {
                *value *= (t - node) / (nodes[i] - node);
            }
        }
    }
    out
}

/// Gauss rules used along the outline and round the axis.
struct Rules {
    far: (Vec<f64>, Vec<f64>),
    near: (Vec<f64>, Vec<f64>),
    turn: (Vec<f64>, Vec<f64>),
}

/// `int {G, dG/dn'} cos(m theta) dtheta` over a whole turn of the source ring,
/// for `m = 0..=top`, added to `out` times `weight`.
///
/// The panels start as short as the source ring is close and double from
/// there, up to a length that follows the fastest factor.
fn ring(
    x: [f64; 2],
    y: [f64; 2],
    normal: [f64; 2],
    k: f64,
    rule: &(Vec<f64>, Vec<f64>),
    weight: f64,
    out: &mut [[C64; 2]],
) {
    let top = out.len() - 1;
    let (dr, dz) = (y[0] - x[0], y[1] - x[1]);
    let (apart, product) = (dr * dr + dz * dz, x[0] * y[0]);
    let close = if product > 0.0 { (apart / product).sqrt().max(1e-13) } else { PI };
    let longest = 10.0 / (top as f64 + k * x[0].min(y[0])).max(1.0);
    let mut from = 0.0;
    while from < PI {
        let width = close.max(from).min(longest).min(PI - from);
        for (&t, &w) in rule.0.iter().zip(&rule.1) {
            let theta = from + 0.5 * width * (t + 1.0);
            let half = det::sin(0.5 * theta);
            let versine = 2.0 * half * half;
            let distance = (apart + 2.0 * product * versine).sqrt();
            let towards = (dr + x[0] * versine) * normal[0] + dz * normal[1];
            let (sin, cos) = det::sin_cos(k * distance);
            // Both halves of the turn are alike.
            let g = weight * width * w / (4.0 * PI * distance);
            let value = C64::new(cos * g, sin * g);
            let slope = value * C64::new(-1.0 / distance, k).scale(towards / distance);
            let turn = 1.0 - versine;
            let (mut before, mut now) = (turn, 1.0);
            for pair in out.iter_mut() {
                pair[0] = pair[0] + value.scale(now);
                pair[1] = pair[1] + slope.scale(now);
                let next = 2.0 * turn * now - before;
                before = now;
                now = next;
            }
        }
        from += width;
        if PI - from < 1e-12 {
            break;
        }
    }
}

impl RevolvedBody {
    /// The outline runs from the lower end of the axis to the upper one, as
    /// (radius, height) [m]. `refinement` 1, 2, 3 ... cuts it ever finer.
    ///
    /// # Errors
    /// Refuses an outline that does not start and end on the axis, touches it
    /// in between or runs the wrong way round, a wavenumber or refinement that
    /// is not positive, and one that needs more than [`MAX_NODES`] unknowns.
    pub fn new(outline: &[(f64, f64)], highest_k: f64, refinement: usize) -> Result<RevolvedBody, String> {
        let refuse = |what: &str| Err(format!("body of revolution: {what}"));
        let last = outline.len().saturating_sub(1);
        if outline.len() < 3
            || outline.iter().any(|p| !(p.0.is_finite() && p.1.is_finite()))
            || outline[0].0 != 0.0
            || outline[last].0 != 0.0
            || outline[1..last].iter().any(|p| p.0 <= 0.0)
            || outline.windows(2).any(|w| w[0] == w[1])
        {
            return refuse("the outline must leave the axis at its first point and reach it again only at its last");
        }
        let turned: f64 = outline.windows(2).map(|w| 0.5 * (w[0].0 + w[1].0) * (w[1].1 - w[0].1)).sum();
        if turned <= 0.0 {
            return refuse("the outline must run from the lower end of the axis to the upper one");
        }
        if !(highest_k.is_finite() && highest_k > 0.0) || refinement == 0 {
            return refuse("the highest wavenumber and the refinement must be positive");
        }
        let whole: Vec<Piece> =
            outline.windows(2).map(|w| Piece::new([w[0].0, w[0].1], [w[1].0, w[1].1])).collect();
        let widest = outline.iter().fold(0.0f64, |a, p| a.max(p.0));
        let corner = |i: usize| {
            // Between piece i and piece i + 1.
            let (a, b) = (whole[i].normal, whole[i + 1].normal);
            (a[0] * b[1] - a[1] * b[0]).abs() > det::sin(CORNER) || a[0] * b[0] + a[1] * b[1] < 0.0
        };
        let mut pieces = vec![];
        for (i, piece) in whole.iter().enumerate() {
            let wanted = (0.5 * highest_k * piece.length).max(3.0 * piece.length / widest);
            let count = (wanted * refinement as f64).ceil().max(1.0);
            if count > MAX_NODES as f64 {
                return refuse("too many unknowns");
            }
            let mut cuts: Vec<f64> = (0..=count as usize).map(|j| j as f64 / count).collect();
            let layers = 2 + refinement;
            let shares: Vec<f64> = (1..=layers)
                .map(|j| (0..j).fold(1.0 / count, |s, _| s * SHRINK))
                .take_while(|&s| s > THINNEST)
                .collect();
            if i > 0 && corner(i - 1) {
                cuts.extend(shares.iter());
            }
            if i + 1 < whole.len() && corner(i) {
                cuts.extend(shares.iter().map(|s| 1.0 - s));
            }
            cuts.sort_by(f64::total_cmp);
            pieces.extend(cuts.windows(2).map(|w| {
                let end = |s: f64| if s == 0.0 { piece.start } else if s == 1.0 { piece.end } else { piece.at(2.0 * s - 1.0) };
                Piece::new(end(w[0]), end(w[1]))
            }));
        }
        if pieces.len() * PER_PIECE > MAX_NODES {
            return refuse("too many unknowns");
        }
        let (nodes, weights) = gauss_legendre(PER_PIECE);
        let nodes = pieces
            .iter()
            .flat_map(|piece| {
                nodes.iter().zip(&weights).map(|(&t, &w)| {
                    let [radius, height] = piece.at(t);
                    Node { radius, height, normal: piece.normal, area: PI * radius * piece.length * w }
                })
            })
            .collect();
        let (low, high) = outline.iter().fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p.1), a.1.max(p.1)));
        let margin = 0.08 * widest.min(high - low);
        let within = |x: [f64; 2]| {
            let crossings = outline
                .windows(2)
                .filter(|w| (w[0].1 > x[1]) != (w[1].1 > x[1]))
                .filter(|w| w[0].0 + (x[1] - w[0].1) * (w[1].0 - w[0].0) / (w[1].1 - w[0].1) > x[0])
                .count();
            crossings % 2 == 1 && whole.iter().all(|piece| piece.nearest(x).1 > margin)
        };
        let inside: Vec<[f64; 2]> = (1..4000)
            .map(|i| [widest * mirrored(i, 2), low + (high - low) * mirrored(i, 3)])
            .filter(|&x| within(x))
            .take(INSIDE)
            .collect();
        if inside.len() < INSIDE {
            return refuse("too thin for points inside it");
        }
        Ok(RevolvedBody { pieces, nodes, inside, highest_k, size: det::hypot(widest, high - low) })
    }

    #[must_use]
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// The loads of several angular orders at the wavenumber `k` [1/m].
    ///
    /// # Errors
    /// Refuses a wavenumber above the one the outline was cut for, an order
    /// above [`MAX_ORDER`], shapes of another length, a singular system, and a
    /// solution whose power does not arrive far away.
    pub fn loads(&self, k: f64, motions: &[Motion]) -> Result<Vec<Load>, String> {
        let refuse = |what: &str| format!("body of revolution at k = {k}: {what}");
        if !(k.is_finite() && k > 0.0 && k <= self.highest_k) {
            return Err(refuse("the outline was not cut for this wavenumber"));
        }
        let n = self.nodes.len();
        if motions.iter().any(|m| {
            m.order > MAX_ORDER || m.shapes.iter().any(|s| s.len() != n || s.iter().any(|v| !v.is_finite()))
        }) {
            return Err(refuse("an order is too high or a shape does not fit the nodes"));
        }
        let Some(top) = motions.iter().map(|m| m.order).max() else {
            return Ok(vec![]);
        };
        let kernels = self.kernels(k, top);
        motions
            .iter()
            .map(|motion| {
                let load = self.load(k, motion, &kernels, top + 1).map_err(|e| refuse(&e))?;
                if load.power_defect > POWER_TOLERANCE {
                    return Err(refuse(&format!(
                        "order {}: the power at the surface and far away differ by {:.1e}",
                        motion.order, load.power_defect
                    )));
                }
                Ok(load)
            })
            .collect()
    }

    /// Integrals of `G` and `dG/dn'` against every node's own polynomial, at
    /// the nodes and then at the points inside: `[(row * nodes + node) * orders + m]`.
    fn kernels(&self, k: f64, top: usize) -> Vec<[C64; 2]> {
        let (n, orders) = (self.nodes.len(), top + 1);
        let rules = Rules { far: gauss_legendre(12), near: gauss_legendre(20), turn: gauss_legendre(10) };
        let (own, _) = gauss_legendre(PER_PIECE);
        let field = self.nodes.iter().map(|p| [p.radius, p.height]).chain(self.inside.iter().copied());
        let mut out = vec![[C64::ZERO; 2]; (n + self.inside.len()) * n * orders];
        let mut ring_values = vec![[C64::ZERO; 2]; orders];
        for (row, x) in field.enumerate() {
            for (e, piece) in self.pieces.iter().enumerate() {
                let mut add = |t: f64, w: f64| {
                    let y = piece.at(t);
                    ring_values.fill([C64::ZERO; 2]);
                    ring(x, y, piece.normal, k, &rules.turn, 0.5 * piece.length * w * y[0], &mut ring_values);
                    for (i, share) in lagrange(&own, t).into_iter().enumerate() {
                        let at = (row * n + e * PER_PIECE + i) * orders;
                        for (sum, value) in out[at..at + orders].iter_mut().zip(&ring_values) {
                            sum[0] = sum[0] + value[0].scale(share);
                            sum[1] = sum[1] + value[1].scale(share);
                        }
                    }
                };
                let (closest, distance) = if row < n && row / PER_PIECE == e {
                    (own[row % PER_PIECE], 0.0)
                } else {
                    piece.nearest(x)
                };
                if distance > 1.5 * piece.length {
                    for (&t, &w) in rules.far.0.iter().zip(&rules.far.1) {
                        add(t, w);
                    }
                    continue;
                }
                // Points crowd towards the nearest one from both sides.
                for end in [-1.0, 1.0] {
                    let reach: f64 = end - closest;
                    if reach.abs() < 1e-12 {
                        continue;
                    }
                    for (&t, &w) in rules.near.0.iter().zip(&rules.near.1) {
                        let s = 0.5 * (t + 1.0);
                        add(closest + reach * s * s * s * s, reach.abs() * 2.0 * s * s * s * w);
                    }
                }
            }
        }
        out
    }

    /// What plane waves of unit pressure do to the body at rest: they come from
    /// far away, from directions of these cosines to the axis, and are
    /// `exp(-i k d.x)` without the body. The answer is the pressure on the
    /// outline, `[order][direction][node]`; at the angle `theta` from the
    /// direction's own half plane it is the sum over the orders of
    /// `value cos(order theta)`.
    ///
    /// By reciprocity `value` is also how a small source on the surface is heard
    /// far away in that direction, against the same source in free space.
    ///
    /// # Errors
    /// Refuses a wavenumber above the one the outline was cut for, one that
    /// needs an order above [`MAX_ORDER`], a cosine beyond one and a singular
    /// system.
    pub fn under_plane_waves(&self, k: f64, cosines: &[f64]) -> Result<Vec<Vec<Vec<C64>>>, String> {
        let refuse = |what: &str| format!("body of revolution at k = {k}: {what}");
        if !(k.is_finite() && k > 0.0 && k <= self.highest_k) {
            return Err(refuse("the outline was not cut for this wavenumber"));
        }
        if cosines.iter().any(|c| !(c.abs() <= 1.0)) {
            return Err(refuse("a direction's cosine lies beyond one"));
        }
        let sines: Vec<f64> = cosines.iter().map(|c| (1.0 - c * c).sqrt()).collect();
        let widest = self.nodes.iter().fold(0.0f64, |a, p| a.max(p.radius));
        // Orders beyond the wave's own argument fall faster than exponentially.
        let reach = k * widest * sines.iter().fold(0.0f64, |a, &s| a.max(s));
        let top = (reach + 3.0 * reach.cbrt()).ceil() as usize + 3;
        if top > MAX_ORDER {
            return Err(refuse("it needs too high an order"));
        }
        let kernels = self.kernels(k, top);
        let field: Vec<[f64; 2]> =
            self.nodes.iter().map(|p| [p.radius, p.height]).chain(self.inside.iter().copied()).collect();
        (0..=top)
            .map(|m| {
                let equations = self.equations(&kernels, top + 1, m).map_err(|e| refuse(&e))?;
                // exp(-i z cos theta) = sum of (2 - [m = 0]) (-i)^m J_m(z) cos(m theta).
                let turn = [C64::ONE, C64::new(0.0, -1.0), C64::from_re(-1.0), C64::new(0.0, 1.0)][m % 4]
                    .scale(if m == 0 { 1.0 } else { 2.0 });
                Ok(cosines
                    .iter()
                    .zip(&sines)
                    .map(|(cos, sin)| {
                        equations.solve(|row| {
                            let (s, c) = det::sin_cos(-k * field[row][1] * cos);
                            (turn * C64::new(c, s)).scale(bessel_j(m, k * field[row][0] * sin))
                        })
                    })
                    .collect())
            })
            .collect()
    }

    /// How the flat upper end is heard far away, against the same end in an
    /// infinite rigid wall, in directions of these cosines to the axis: the mean
    /// over the end of the free body's pressure from a small source there over
    /// the wall's, both referred to that source. Behind the end's plane the
    /// wall's is that of the mirror image of the direction.
    ///
    /// It is one along the axis for short waves, one half everywhere for long
    /// ones and near one half in the end's own plane for all.
    ///
    /// # Errors
    /// Refuses a body without a flat upper end, and what
    /// [`Self::under_plane_waves`] refuses.
    pub fn end_against_wall(&self, k: f64, cosines: &[f64]) -> Result<Vec<C64>, String> {
        let height = self.pieces[self.pieces.len() - 1].end[1];
        let end: Vec<(usize, &Node)> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, p)| p.normal[1] == 1.0 && (p.height - height).abs() <= 1e-12 * self.size)
            .collect();
        let area: f64 = end.iter().map(|(_, p)| p.area).sum();
        if end.is_empty() {
            return Err("body of revolution: its upper end is not flat".into());
        }
        let lit = self.under_plane_waves(k, cosines)?;
        Ok(cosines
            .iter()
            .enumerate()
            .map(|(direction, &cos)| {
                let sin = (1.0 - cos * cos).sqrt();
                let (s, c) = det::sin_cos(k * height * cos);
                // The angular integral of cos(m theta) exp(i z cos theta) is 2 pi i^m J_m(z).
                let turns = [C64::ONE, C64::new(0.0, 1.0), C64::from_re(-1.0), C64::new(0.0, -1.0)];
                let sum = lit.iter().enumerate().fold(C64::ZERO, |sum, (m, order)| {
                    let part = end.iter().fold(C64::ZERO, |sum, &(node, p)| {
                        sum + order[direction][node].scale(p.area * bessel_j(m, k * p.radius * sin))
                    });
                    sum + turns[m % 4] * part
                });
                (sum * C64::new(c, s)).scale(0.5 / area)
            })
            .collect())
    }

    /// The surface equation of one order and its factor.
    fn equations(&self, kernels: &[[C64; 2]], orders: usize, m: usize) -> Result<Equations, String> {
        let n = self.nodes.len();
        let rows = n + self.inside.len();
        let entry = |row: usize, node: usize| {
            let own = if row == node { C64::from_re(0.5) } else { C64::ZERO };
            own - kernels[(row * n + node) * orders + m][1]
        };
        // Least squares through the normal equations: the system is of the
        // second kind and well conditioned once the points inside are in.
        let matrix: Vec<C64> = (0..rows * n).map(|i| entry(i / n, i % n)).collect();
        let mut normal = vec![C64::ZERO; n * n];
        for row in matrix.chunks_exact(n) {
            for (i, a) in row.iter().enumerate() {
                let a = a.conj();
                for (sum, &b) in normal[i * n..(i + 1) * n].iter_mut().zip(row) {
                    *sum = *sum + a * b;
                }
            }
        }
        let factor = lu_complex(&normal, n).map_err(|_| "singular system".to_string())?;
        Ok(Equations { matrix, factor, nodes: n })
    }

    fn load(&self, k: f64, motion: &Motion, kernels: &[[C64; 2]], orders: usize) -> Result<Load, String> {
        let (n, m) = (self.nodes.len(), motion.order);
        let kernel = |row: usize, node: usize| kernels[(row * n + node) * orders + m];
        let equations = self.equations(kernels, orders, m)?;
        let count = motion.shapes.len();
        // The angular integral of cos^2.
        let share = if m == 0 { 1.0 } else { 0.5 };
        let pressures: Vec<Vec<C64>> = motion
            .shapes
            .iter()
            .map(|shape| {
                equations.solve(|row| {
                    shape.iter().enumerate().fold(C64::ZERO, |sum, (node, &v)| {
                        if v == 0.0 { sum } else { sum - kernel(row, node)[0].scale(v) }
                    }) * C64::new(0.0, k)
                })
            })
            .collect();
        let mut impedance = Vec::with_capacity(count * count);
        for shape in &motion.shapes {
            for p in &pressures {
                impedance.push(self.nodes.iter().zip(shape).zip(p).fold(C64::ZERO, |sum, ((node, &v), p)| {
                    sum + p.scale(share * node.area * v)
                }));
            }
        }
        let resistance = self.far_power(k, motion, &pressures);
        let power_defect = (0..count).fold(0.0f64, |worst, i| {
            let (z, r) = (impedance[i * count + i], resistance[i * count + i]);
            let beyond = (z.re - r).abs() - SURFACE_FLOOR * z.abs();
            if beyond <= 0.0 { worst } else { worst.max(beyond / r) }
        });
        Ok(Load { order: m, impedance, resistance, power_defect })
    }

    /// `Re int F_r F_s* dOmega` of the far pressures `F exp(i k R) / R`.
    fn far_power(&self, k: f64, motion: &Motion, pressures: &[Vec<C64>]) -> Vec<f64> {
        let (m, count) = (motion.order, motion.shapes.len());
        let (cosines, weights) = gauss_legendre((k * self.size).ceil() as usize + m + 16);
        let turn = if m == 0 { 2.0 * PI } else { PI };
        let mut out = vec![0.0; count * count];
        for (&cos, &w) in cosines.iter().zip(&weights) {
            let sin = (1.0 - cos * cos).sqrt();
            let mut far = vec![C64::ZERO; count];
            for (i, node) in self.nodes.iter().enumerate() {
                let reach = k * node.radius * sin;
                let j = bessel_j(m, reach);
                let slope = if m == 0 {
                    -bessel_j(1, reach)
                } else {
                    0.5 * (bessel_j(m - 1, reach) - bessel_j(m + 1, reach))
                };
                let (s, c) = det::sin_cos(-k * node.height * cos);
                let phase = C64::new(c, s).scale(0.5 * k * node.area / (2.0 * PI));
                let across = C64::new(node.normal[1] * cos * j, node.normal[0] * sin * slope);
                for (sum, (shape, p)) in far.iter_mut().zip(motion.shapes.iter().zip(pressures)) {
                    *sum = *sum + phase * (across * p[i] + C64::from_re(j * shape[i]));
                }
            }
            for r in 0..count {
                for s in 0..count {
                    out[r * count + s] += turn * w * (far[r].re * far[s].re + far[r].im * far[s].im);
                }
            }
        }
        out
    }
}

#[cfg(test)]
#[path = "revolved_radiation_tests.rs"]
mod tests;
