//! Section forces and displacements along a member, and their exact extrema.
//!
//! Between loads every section quantity of a linear prismatic member is a
//! polynomial. Recovery starts from the solved state at end i and integrates
//! equilibrium and the section law towards end j, one polynomial segment per
//! load interval. The state it reaches at end j was solved independently, so
//! the mismatch there ([`MemberResponse::closure`]) checks the whole recovery.
//!
//! Plotting stations and extrema are separate operations. Extrema come from
//! the segment polynomials and the discontinuities between them, and no station
//! count is an input to them.

use super::Member;
use super::element::{Element, FreeStrain, LocalLoad, V12, mat_vec};
use fs_plate::shell::stiffened::timoshenko::BeamKind;

/// A scalar section quantity, in member axes.
///
/// Forces act on the cut face whose outward normal is +x, so axial force is
/// positive in tension. Moments are right-handed about the member axes, which
/// gives `dMz/dx = -Vy` and `dMy/dx = +Vz`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SectionQuantity {
    /// Axial force [N], tension positive.
    Axial,
    /// Shear along member y [N].
    ShearY,
    /// Shear along member z [N].
    ShearZ,
    /// Torque about member x [N m].
    Torsion,
    /// Moment about member y [N m].
    MomentY,
    /// Moment about member z [N m].
    MomentZ,
    /// Displacement along member y [m].
    DisplacementY,
    /// Displacement along member z [m].
    DisplacementZ,
    /// Displacement along y measured from the straight line joining the
    /// displaced member ends [m].
    ChordDeflectionY,
    /// Displacement along z measured from the straight line joining the
    /// displaced member ends [m].
    ChordDeflectionZ,
}

/// One extreme value with both one-sided limits at its section.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Extremum {
    /// Distance from end i along the deformable axis [m].
    pub x_m: f64,
    /// The governing value.
    pub value: f64,
    /// Limit from the end-i side.
    pub left: f64,
    /// Limit from the end-j side.
    pub right: f64,
}

/// Largest and smallest value of one quantity over a member.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Extrema {
    /// The algebraic maximum.
    pub maximum: Extremum,
    /// The algebraic minimum.
    pub minimum: Extremum,
}

impl Extrema {
    /// The extremum of larger magnitude; a tie returns the maximum.
    #[must_use]
    pub fn absolute(&self) -> Extremum {
        if self.minimum.value.abs() > self.maximum.value.abs() {
            self.minimum
        } else {
            self.maximum
        }
    }
}

/// Coefficients in ascending powers of the distance from the segment start.
type Poly = [f64; 5];

fn eval(p: &Poly, s: f64) -> f64 {
    p.iter().rev().fold(0.0, |sum, c| sum * s + c)
}

fn derivative(p: &Poly) -> Poly {
    [p[1], 2.0 * p[2], 3.0 * p[3], 4.0 * p[4], 0.0]
}

fn integral(p: &Poly, start: f64) -> Poly {
    [start, p[0], p[1] / 2.0, p[2] / 3.0, p[3] / 4.0]
}

fn scaled(p: &Poly, k: f64) -> Poly {
    p.map(|c| c * k)
}

fn added(a: &Poly, b: &Poly) -> Poly {
    core::array::from_fn(|i| a[i] + b[i])
}

/// Real roots strictly inside `(0, h)`, by bisection between the roots of the
/// derivative. A double root touches zero without a sign change and is also a
/// root of the derivative, so callers looking for extrema lose nothing.
fn interior_roots(p: &Poly, degree: usize, h: f64) -> Vec<f64> {
    if degree == 0 {
        return Vec::new();
    }
    if degree == 1 {
        let root = -p[0] / p[1];
        return if root > 0.0 && root < h {
            vec![root]
        } else {
            Vec::new()
        };
    }
    let mut knots = vec![0.0];
    knots.extend(interior_roots(&derivative(p), degree - 1, h));
    knots.push(h);
    let mut roots = Vec::new();
    for pair in knots.windows(2) {
        let (mut lo, mut hi) = (pair[0], pair[1]);
        let (at_lo, at_hi) = (eval(p, lo), eval(p, hi));
        if at_lo == 0.0 && lo > 0.0 {
            roots.push(lo);
        }
        if !(at_lo * at_hi < 0.0) {
            continue;
        }
        loop {
            let middle = lo + 0.5 * (hi - lo);
            if middle <= lo || middle >= hi {
                break;
            }
            if (eval(p, middle) < 0.0) == (at_lo < 0.0) {
                lo = middle;
            } else {
                hi = middle;
            }
        }
        roots.push(lo);
    }
    roots
}

fn degree(p: &Poly) -> usize {
    p.iter().rposition(|c| *c != 0.0).unwrap_or(0)
}

/// Fields between two consecutive discontinuities.
#[derive(Debug, Clone, PartialEq)]
struct Segment {
    start: f64,
    length: f64,
    /// N, Vy, Vz, T, My, Mz.
    force: [Poly; 6],
    /// u, v, w, theta_x, theta_y, theta_z.
    displacement: [Poly; 6],
}

/// Section response of one member under one load case.
#[derive(Debug, Clone, PartialEq)]
pub struct MemberResponse {
    /// Index of the member in the model.
    pub member: usize,
    /// Deformable length, between the rigid end offsets [m].
    pub length_m: f64,
    /// Member x, y and z axes in global components.
    pub axes: [[f64; 3]; 3],
    /// Forces and moments acting on the member at its two ends, in member axes.
    pub end_forces: [[f64; 6]; 2],
    /// Largest mismatch at end j between the integrated fields and the
    /// independently solved end state (forces, then displacements), relative to
    /// the largest term that went into either of them.
    pub closure: [f64; 2],
    segments: Vec<Segment>,
    /// Displacements along y and z at the two ends, for the chord.
    chord: [[f64; 2]; 2],
}

/// Section values at one plotting station.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Station {
    /// Distance from end i [m].
    pub x_m: f64,
    /// `[N, Vy, Vz, T, My, Mz]`, taken from the end-j side at a discontinuity.
    pub forces: [f64; 6],
    /// `[u, v, w, theta_x, theta_y, theta_z]` in member axes.
    pub displacement: [f64; 6],
}

impl MemberResponse {
    fn segment_at(&self, x: f64) -> usize {
        self.segments
            .iter()
            .rposition(|s| s.start <= x)
            .unwrap_or(0)
    }

    fn field(&self, segment: &Segment, quantity: SectionQuantity) -> Poly {
        use SectionQuantity as Q;
        let chord = |plane: usize| {
            let slope = (self.chord[plane][1] - self.chord[plane][0]) / self.length_m;
            [
                -(self.chord[plane][0] + slope * segment.start),
                -slope,
                0.0,
                0.0,
                0.0,
            ]
        };
        match quantity {
            Q::Axial => segment.force[0],
            Q::ShearY => segment.force[1],
            Q::ShearZ => segment.force[2],
            Q::Torsion => segment.force[3],
            Q::MomentY => segment.force[4],
            Q::MomentZ => segment.force[5],
            Q::DisplacementY => segment.displacement[1],
            Q::DisplacementZ => segment.displacement[2],
            Q::ChordDeflectionY => added(&segment.displacement[1], &chord(0)),
            Q::ChordDeflectionZ => added(&segment.displacement[2], &chord(1)),
        }
    }

    /// Both one-sided limits of a quantity at `x_m`, clamped to the member.
    #[must_use]
    pub fn limits(&self, quantity: SectionQuantity, x_m: f64) -> [f64; 2] {
        let x = x_m.clamp(0.0, self.length_m);
        let right = self.segment_at(x);
        let at = |index: usize| {
            let segment = &self.segments[index];
            eval(&self.field(segment, quantity), x - segment.start)
        };
        let left = if self.segments[right].start == x && right > 0 {
            right - 1
        } else {
            right
        };
        [at(left), at(right)]
    }

    /// Extrema of a quantity over the whole member. Every load, load boundary
    /// and member end is evaluated on both sides, and interior stationary points
    /// come from the segment polynomials.
    #[must_use]
    pub fn extrema(&self, quantity: SectionQuantity) -> Extrema {
        let mut maximum: Option<(f64, f64)> = None;
        let mut minimum: Option<(f64, f64)> = None;
        for (index, segment) in self.segments.iter().enumerate() {
            let p = self.field(segment, quantity);
            let slope = derivative(&p);
            // The end is the next start exactly, so that `limits` sees both
            // sides of a jump there. `start + length` may be a rounding off.
            let end = self
                .segments
                .get(index + 1)
                .map_or(self.length_m, |next| next.start);
            let mut points = vec![(segment.start, 0.0)];
            points.extend(
                interior_roots(&slope, degree(&slope), segment.length)
                    .into_iter()
                    .map(|s| (segment.start + s, s)),
            );
            points.push((end, segment.length));
            for (x, s) in points {
                let value = eval(&p, s);
                if maximum.is_none_or(|(_, best)| value > best) {
                    maximum = Some((x, value));
                }
                if minimum.is_none_or(|(_, best)| value < best) {
                    minimum = Some((x, value));
                }
            }
        }
        let describe = |found: Option<(f64, f64)>| {
            let (x_m, value) = found.unwrap_or((0.0, 0.0));
            let [left, right] = self.limits(quantity, x_m);
            Extremum {
                x_m,
                value,
                left,
                right,
            }
        };
        Extrema {
            maximum: describe(maximum),
            minimum: describe(minimum),
        }
    }

    /// One response over the consecutive pieces of an unbroken member, which
    /// begin at `starts`. The fields stay the exact polynomials of the pieces.
    pub(super) fn joined(pieces: &[Self], starts: &[f64], length_m: f64) -> Self {
        let mut out = pieces[0].clone();
        out.length_m = length_m;
        for (piece, offset) in pieces.iter().zip(starts).skip(1) {
            out.segments.extend(piece.segments.iter().map(|segment| {
                let mut segment = segment.clone();
                segment.start += offset;
                segment
            }));
            out.end_forces[1] = piece.end_forces[1];
            for plane in 0..2 {
                out.chord[plane][1] = piece.chord[plane][1];
                out.closure[plane] = out.closure[plane].max(piece.closure[plane]);
            }
        }
        out
    }

    /// `count` evenly spaced plotting stations, both ends included.
    #[must_use]
    pub fn stations(&self, count: usize) -> Vec<Station> {
        let last = count.max(2) - 1;
        (0..=last)
            .map(|i| {
                let x = if i == last {
                    self.length_m
                } else {
                    self.length_m * i as f64 / last as f64
                };
                let segment = &self.segments[self.segment_at(x)];
                let s = x - segment.start;
                Station {
                    x_m: x,
                    forces: segment.force.map(|p| eval(&p, s)),
                    displacement: segment.displacement.map(|p| eval(&p, s)),
                }
            })
            .collect()
    }

    /// Integrate `f(segment, s)` over the member with five-point Gauss rules,
    /// which are exact for the products of these polynomials.
    fn integrate(&self, f: impl Fn(&Segment, f64) -> f64) -> f64 {
        const RULE: [(f64, f64); 5] = [
            (0.046_910_077_030_668, 0.118_463_442_528_094_54),
            (0.230_765_344_947_158_45, 0.239_314_335_249_683_24),
            (0.5, 0.284_444_444_444_444_44),
            (0.769_234_655_052_841_5, 0.239_314_335_249_683_24),
            (0.953_089_922_969_332, 0.118_463_442_528_094_54),
        ];
        self.segments
            .iter()
            .map(|segment| {
                RULE.iter()
                    .map(|(at, weight)| weight * f(segment, at * segment.length))
                    .sum::<f64>()
                    * segment.length
            })
            .sum()
    }

    /// Elastic strain energy of the section forces [J].
    pub(super) fn strain_energy(&self, member: &Member) -> f64 {
        let s = member.section;
        let shear = match member.kind {
            BeamKind::EulerBernoulli => [0.0; 2],
            BeamKind::Timoshenko(a) => [1.0 / (s.shear_pa * a.y_m2), 1.0 / (s.shear_pa * a.z_m2)],
        };
        let flexibility = [
            1.0 / (s.young_pa * s.area_m2),
            shear[0],
            shear[1],
            1.0 / (s.shear_pa * s.torsion_m4),
            1.0 / (s.young_pa * s.iy_m4),
            1.0 / (s.young_pa * s.iz_m4),
        ];
        0.5 * self.integrate(|segment, at| {
            segment
                .force
                .iter()
                .zip(flexibility)
                .map(|(p, f)| f * eval(p, at).powi(2))
                .sum()
        })
    }

    /// `integral(N e0 + My k0y + Mz k0z)`: twice the work done by free strains.
    pub(super) fn free_strain_work(&self, free: FreeStrain) -> f64 {
        self.integrate(|segment, at| {
            eval(&segment.force[0], at) * free.axial
                + eval(&segment.force[4], at) * free.curvature[0]
                + eval(&segment.force[5], at) * free.curvature[1]
        })
    }

    /// `integral(load . displacement)` of the member loads.
    pub(super) fn load_work(&self, loads: &[LocalLoad]) -> f64 {
        let mut work = 0.0;
        for load in loads {
            match *load {
                LocalLoad::Point { at, force, moment } => {
                    let segment = &self.segments[self.segment_at(at)];
                    let s = at - segment.start;
                    for axis in 0..3 {
                        work += force[axis] * eval(&segment.displacement[axis], s);
                        work += moment[axis] * eval(&segment.displacement[3 + axis], s);
                    }
                }
                LocalLoad::Uniform { from, to, force } => {
                    work += self.integrate(|segment, s| {
                        // Load boundaries are segment boundaries.
                        let middle = segment.start + 0.5 * segment.length;
                        if middle < from || middle > to {
                            return 0.0;
                        }
                        (0..3)
                            .map(|axis| force[axis] * eval(&segment.displacement[axis], s))
                            .sum()
                    });
                }
            }
        }
        work
    }

    /// Mean axial force, and the largest departure from it [N].
    pub(super) fn axial_mean_and_spread(&self) -> (f64, f64) {
        let mean = self.integrate(|segment, s| eval(&segment.force[0], s)) / self.length_m;
        let extrema = self.extrema(SectionQuantity::Axial);
        let spread = (extrema.maximum.value - mean)
            .abs()
            .max((mean - extrema.minimum.value).abs());
        (mean, spread)
    }
}

/// Recover one member from its solved element-end displacements.
pub(super) fn recover(
    index: usize,
    member: &Member,
    element: &Element,
    ends: &V12,
    equivalent: &V12,
    loads: &[LocalLoad],
    free: FreeStrain,
) -> MemberResponse {
    let raw = mat_vec(&element.stiffness, ends);
    let forces: V12 = core::array::from_fn(|i| raw[i] - equivalent[i]);
    let length = element.length;

    let mut cuts = vec![0.0, length];
    for load in loads {
        match *load {
            LocalLoad::Point { at, .. } => cuts.push(at),
            LocalLoad::Uniform { from, to, .. } => cuts.extend([from, to]),
        }
    }
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();

    let s = member.section;
    let (ea, gj) = (s.young_pa * s.area_m2, s.shear_pa * s.torsion_m4);
    let (eiy, eiz) = (s.young_pa * s.iy_m4, s.young_pa * s.iz_m4);
    let slip = match member.kind {
        BeamKind::EulerBernoulli => [0.0; 2],
        BeamKind::Timoshenko(a) => [1.0 / (s.shear_pa * a.y_m2), 1.0 / (s.shear_pa * a.z_m2)],
    };

    // The state on the face at the current cut: section forces, displacements.
    let mut section: [f64; 6] = core::array::from_fn(|i| -forces[i]);
    let mut place: [f64; 6] = core::array::from_fn(|i| ends[i]);
    let jump = |x: f64, section: &mut [f64; 6]| {
        for load in loads {
            if let LocalLoad::Point { at, force, moment } = *load {
                if at == x {
                    for axis in 0..3 {
                        section[axis] -= force[axis];
                        section[3 + axis] -= moment[axis];
                    }
                }
            }
        }
    };
    let mut segments = Vec::with_capacity(cuts.len() - 1);
    for pair in cuts.windows(2) {
        let (start, h) = (pair[0], pair[1] - pair[0]);
        jump(start, &mut section);
        let mut q = [0.0; 3];
        for load in loads {
            if let LocalLoad::Uniform { from, to, force } = *load {
                if from <= start && pair[1] <= to {
                    for axis in 0..3 {
                        q[axis] += force[axis];
                    }
                }
            }
        }
        let line = |c0: f64, c1: f64| [c0, c1, 0.0, 0.0, 0.0];
        let axial = line(section[0], -q[0]);
        let shear_y = line(section[1], -q[1]);
        let shear_z = line(section[2], -q[2]);
        let torsion = line(section[3], 0.0);
        let moment_y = integral(&shear_z, section[4]);
        let moment_z = integral(&scaled(&shear_y, -1.0), section[5]);
        let constant = |c: f64| line(c, 0.0);
        let turn_y = integral(
            &added(&scaled(&moment_y, 1.0 / eiy), &constant(free.curvature[0])),
            place[4],
        );
        let turn_z = integral(
            &added(&scaled(&moment_z, 1.0 / eiz), &constant(free.curvature[1])),
            place[5],
        );
        let u = integral(
            &added(&scaled(&axial, 1.0 / ea), &constant(free.axial)),
            place[0],
        );
        let v = integral(&added(&turn_z, &scaled(&shear_y, slip[0])), place[1]);
        let w = integral(
            &added(&scaled(&turn_y, -1.0), &scaled(&shear_z, slip[1])),
            place[2],
        );
        let twist = integral(&scaled(&torsion, 1.0 / gj), place[3]);
        let segment = Segment {
            start,
            length: h,
            force: [axial, shear_y, shear_z, torsion, moment_y, moment_z],
            displacement: [u, v, w, twist, turn_y, turn_z],
        };
        section = segment.force.map(|p| eval(&p, h));
        place = segment.displacement.map(|p| eval(&p, h));
        segments.push(segment);
    }
    jump(length, &mut section);

    // The largest terms that went into the two sides of each comparison. The
    // sides themselves can be zero, as at the ends of a loaded fixed beam.
    let force_scale = (0..12)
        .map(|i| {
            let size = raw[i].abs().max(equivalent[i].abs());
            if i % 6 < 3 { size * length } else { size }
        })
        .fold(0.0, f64::max);
    let terms = |p: &Poly, h: f64| p.iter().rev().fold(0.0, |sum, c| sum * h + c.abs());
    let move_scale = (0..12)
        .map(|i| {
            if i % 6 < 3 {
                ends[i].abs()
            } else {
                ends[i].abs() * length
            }
        })
        .chain(segments.iter().flat_map(|g| {
            (0..6).map(|i| {
                let size = terms(&g.displacement[i], g.length);
                if i < 3 { size } else { size * length }
            })
        }))
        .fold(0.0, f64::max);
    let ratio = |error: f64, scale: f64| if scale > 0.0 { error / scale } else { error };
    let mut closure = [0.0_f64; 2];
    for i in 0..6 {
        let (to_force, to_move) = if i < 3 { (length, 1.0) } else { (1.0, length) };
        closure[0] = closure[0].max(ratio(
            (section[i] - forces[6 + i]).abs() * to_force,
            force_scale,
        ));
        closure[1] = closure[1].max(ratio((place[i] - ends[6 + i]).abs() * to_move, move_scale));
    }
    MemberResponse {
        member: index,
        length_m: length,
        axes: element.axes,
        end_forces: [
            core::array::from_fn(|i| forces[i]),
            core::array::from_fn(|i| forces[6 + i]),
        ],
        closure,
        segments,
        chord: [[ends[1], ends[7]], [ends[2], ends[8]]],
    }
}
