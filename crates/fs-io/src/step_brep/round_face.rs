//! Meshes one trimmed cylinder, cone, sphere, torus or spline surface of a STEP solid.
//!
//! The face is laid out in a plane: angle and height for a cylinder or cone, both angles for a
//! torus, both parameters for a spline, and for a sphere its stereographic picture from a point
//! that is not on the face. Every corner of a triangle keeps its own place there, so the two sides
//! of a seam may share a vertex. A side of a spline surface that is a single point is laid out as
//! the line it is among the parameters. It is one vertex, and each triangle there sees it halfway
//! between its two other corners.
//!
//! The outline is cut into triangles. Their edges are turned until no corner lies in the circle
//! through its neighbour (Lawson's flips, which end in a Delaunay triangulation). Then the inner
//! edge that bends most is halved, in every triangle that may stray too far from the surface. An
//! edge of the outline belongs to the next face as well and is never touched, so the caller
//! samples it at [`EDGE_SHARE`] of the tolerance.
//!
//! How far a triangle may stray is bounded, not sampled. On a sphere it is the distance from the
//! centre to the triangle. Elsewhere it is the second-order remainder of the surface over the
//! triangle's box in the plane, plus the distance of its corners from the surface.
//! [`SplineSheet`] gives that remainder for a spline.

use super::{
    POLL_STRIDE, StepBrepFace, StepBrepLimits, StepBrepLoop, StepBrepRefusal, StepBrepSurface,
    assemble_loop_vertices, check_cx, cross, orient2d_f64, point_in_polygon_2d, signed_area_2d,
    spline_sheet::SplineSheet, triangulate_2d_loops, unwrap_angle, vec_add,
};
use fs_exec::Cx;
use fs_geom::{Point3, Vec3};
use fs_math::det;
use fs_rep_mesh::point_triangle_distance;
use std::collections::{BTreeMap, VecDeque};
use std::f64::consts::{PI, TAU};

/// The share of the chord tolerance left to the edges of a face that is meshed here. A triangle
/// in a corner of the outline has two edges it cannot split. If each costs a quarter of the
/// tolerance, the two together cost at most (1/2 + 1/2)² of it.
pub(super) const EDGE_SHARE: f64 = 0.25;

type Place = [f64; 2];
/// The vertices of a triangle and their places in the plane.
type Triangle = ([u32; 3], [Place; 3]);

#[derive(Debug, Clone, Copy)]
enum Kind<'a> {
    Cylinder,
    Cone { slope: f64 },
    Sphere,
    Torus { tube: f64 },
    Spline(&'a SplineSheet),
}

/// The plane a face is laid out in.
#[derive(Debug, Clone, Copy)]
struct Sheet<'a> {
    origin: Point3,
    axis: Vec3,
    x: Vec3,
    y: Vec3,
    /// Of the cylinder, of the sphere, of the cone at its origin, or of the middle of the tube.
    radius: f64,
    kind: Kind<'a>,
    /// How far the outline reaches from the origin, the measure for what counts as rounding.
    reach: f64,
    /// -1 on a face seen from inside. The angle then runs backwards, so its loops still turn left.
    sense: f64,
}

impl<'a> Sheet<'a> {
    /// `spline` is the surface of a spline face, cut into its pieces.
    fn new(
        face: &StepBrepFace,
        spline: Option<&'a SplineSheet>,
        rings: &[Vec<u32>],
        positions: &[Point3],
    ) -> Option<Self> {
        let (origin, axis, x, y, radius, kind) = match face.surface {
            StepBrepSurface::Cylinder {
                origin,
                axis,
                x_dir,
                y_dir,
                radius,
            } => (origin, axis, x_dir, y_dir, radius, Kind::Cylinder),
            StepBrepSurface::Cone {
                origin,
                axis,
                x_dir,
                y_dir,
                radius,
                semi_angle_rad,
            } => {
                let slope = det::tan(semi_angle_rad);
                (origin, axis, x_dir, y_dir, radius, Kind::Cone { slope })
            }
            StepBrepSurface::Sphere {
                center,
                axis,
                x_dir,
                y_dir,
                radius,
            } => (center, axis, x_dir, y_dir, radius, Kind::Sphere),
            StepBrepSurface::Torus {
                center,
                axis,
                x_dir,
                y_dir,
                major_radius,
                minor_radius,
            } => (
                center,
                axis,
                x_dir,
                y_dir,
                major_radius,
                Kind::Torus { tube: minor_radius },
            ),
            StepBrepSurface::BSpline(_) => {
                let spline = spline?;
                let [x, y, z] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                    .map(|[x, y, z]| Vec3::new(x, y, z));
                (spline.origin(), z, x, y, spline.size, Kind::Spline(spline))
            }
            StepBrepSurface::Plane { .. } => return None,
        };
        let reach = rings
            .iter()
            .flatten()
            .map(|&v| positions[v as usize].delta_from(origin).norm())
            .fold(0.0, f64::max);
        Some(Self {
            origin,
            axis,
            x,
            y,
            radius,
            kind,
            reach,
            sense: if face.same_sense { 1.0 } else { -1.0 },
        })
    }

    /// The sphere's picture as seen from the point in the direction `from`, which the face must not hold.
    fn seen_from(self, from: Vec3) -> Self {
        let axis = from.scale(-1.0);
        let side = if axis.x.abs() < 0.6 {
            Vec3::new(1.0, 0.0, 0.0)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        let x = cross(axis, side);
        let x = x.scale(x.norm().recip());
        Self {
            axis,
            x,
            y: cross(axis, x).scale(self.sense),
            ..self
        }
    }

    /// Where to look at a sphere from: opposite the mean normal of the face, or through a loop.
    fn outlooks(self, rings: &[Vec<u32>], positions: &[Point3]) -> Vec<Vec3> {
        let normals: Vec<Vec3> = rings
            .iter()
            .map(|ring| {
                let mut sum = Vec3::new(0.0, 0.0, 0.0);
                for (at, &v) in ring.iter().enumerate() {
                    let next = ring[(at + 1) % ring.len()];
                    sum = vec_add(
                        sum,
                        cross(
                            positions[v as usize].delta_from(self.origin),
                            positions[next as usize].delta_from(self.origin),
                        ),
                    );
                }
                sum.scale(self.sense)
            })
            .collect();
        let all = normals
            .iter()
            .fold(Vec3::new(0.0, 0.0, 0.0), |sum, &one| vec_add(sum, one));
        std::iter::once(all.scale(-1.0))
            .chain(normals.iter().flat_map(|one| [one.scale(-1.0), *one]))
            .filter(|one| one.norm() > 1e-9 * self.radius * self.radius)
            .map(|one| one.scale(one.norm().recip()))
            .collect()
    }

    /// Which of the two places come round again after a full turn.
    fn turns(self) -> [bool; 2] {
        match self.kind {
            Kind::Sphere => [false, false],
            Kind::Torus { .. } => [true, true],
            Kind::Cylinder | Kind::Cone { .. } => [true, false],
            Kind::Spline(spline) => spline.closed,
        }
    }

    /// The place a spline has by itself, or back: on a face seen from inside the first is mirrored.
    fn own(self, [a, b]: Place) -> Place {
        [self.sense * a, b]
    }

    /// The box around some places, as a spline has them by itself.
    fn own_box(self, places: &[Place]) -> [Place; 2] {
        let (mut low, mut high) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for &place in places {
            let place = self.own(place);
            for axis in 0..2 {
                low[axis] = low[axis].min(place[axis]);
                high[axis] = high[axis].max(place[axis]);
            }
        }
        [low, high]
    }

    fn on_pole(self, p: Point3) -> bool {
        matches!(self.kind, Kind::Spline(spline) if spline.on_pole(p))
    }

    /// The collapsed side a point is on, next to `beside`: which place is fixed there, and its value.
    fn pole_beside(self, p: Point3, beside: Place) -> Option<(usize, f64)> {
        let Kind::Spline(spline) = self.kind else {
            return None;
        };
        let (axis, value) = spline.pole_beside(p, self.own(beside))?;
        Some((axis, if axis == 0 { self.sense * value } else { value }))
    }

    /// How high the tip of a cone is above its origin.
    fn tip(self) -> Option<f64> {
        match self.kind {
            Kind::Cone { slope } if slope != 0.0 => Some(-self.radius / slope),
            _ => None,
        }
    }

    /// How far a point is from the tip, if it is there within the rounding of a file.
    fn at_tip(self, p: Point3) -> Option<f64> {
        let height = self.tip()?;
        let off = p.delta_from(self.point([0.0, height])).norm();
        (off <= 1e-6 * self.reach).then_some(off)
    }

    /// The place of a point. On a spline it is looked for from the last one first.
    fn place(self, p: Point3, last: Option<Place>) -> Place {
        if let Kind::Spline(spline) = self.kind {
            return self.own(spline.place(p, last.map(|last| self.own(last))));
        }
        let d = p.delta_from(self.origin);
        let (x, y, z) = (d.dot(self.x), d.dot(self.y), d.dot(self.axis));
        match self.kind {
            Kind::Sphere => {
                let wide = 2.0 / (1.0 + z / self.radius);
                [x * wide, y * wide]
            }
            Kind::Torus { .. } => [
                self.sense * det::atan2(y, x),
                det::atan2(z, det::sqrt(x * x + y * y) - self.radius),
            ],
            Kind::Cylinder | Kind::Cone { .. } | Kind::Spline(_) => {
                [self.sense * det::atan2(y, x), z]
            }
        }
    }

    fn point(self, [a, b]: Place) -> Point3 {
        let (radial, height) = match self.kind {
            Kind::Sphere => {
                let far = (a * a + b * b) / (4.0 * self.radius * self.radius);
                let flat = vec_add(self.x.scale(a), self.y.scale(b));
                let whole = vec_add(flat, self.axis.scale(self.radius * (1.0 - far)));
                return self.origin.offset(whole.scale((1.0 + far).recip()));
            }
            Kind::Spline(spline) => return spline.point(self.own([a, b])),
            Kind::Cylinder => (self.radius, b),
            Kind::Cone { slope } => (self.radius + slope * b, b),
            Kind::Torus { tube } => {
                let (sin, cos) = det::sin_cos(b);
                (self.radius + tube * cos, tube * sin)
            }
        };
        let (sin, cos) = det::sin_cos(self.sense * a);
        let around = vec_add(self.x.scale(cos * radial), self.y.scale(sin * radial));
        self.origin.offset(around).offset(self.axis.scale(height))
    }

    /// Upper bounds of the second derivatives by angle twice, by both, and by the other place twice,
    /// for the other place between `low` and `high`. A sphere and a spline are bounded otherwise.
    fn bends(self, low: f64, high: f64) -> [f64; 3] {
        match self.kind {
            Kind::Sphere | Kind::Spline(_) => [f64::INFINITY; 3],
            Kind::Cylinder => [self.radius, 0.0, 0.0],
            Kind::Cone { slope } => {
                let widest = (self.radius + slope * low)
                    .abs()
                    .max((self.radius + slope * high).abs());
                [widest, slope.abs(), 0.0]
            }
            Kind::Torus { tube } => {
                let outside = (high / TAU).floor() >= low / TAU;
                let cos = if outside {
                    1.0
                } else {
                    det::cos(low).max(det::cos(high))
                };
                // Past the axis a tube wider than its bend has the other sign.
                let widest = (self.radius + tube * cos).max(tube - self.radius);
                [widest, tube, tube]
            }
        }
    }

    /// An upper bound of the distance between a flat triangle and the surface.
    fn strays(self, places: &[Place; 3], corners: [Point3; 3]) -> f64 {
        if matches!(self.kind, Kind::Sphere) {
            let [a, b, c] = corners;
            let off = corners
                .iter()
                .map(|p| (p.delta_from(self.origin).norm() - self.radius).abs())
                .fold(0.0, f64::max);
            return off.max(self.radius - point_triangle_distance(self.origin, a, b, c));
        }
        if let Kind::Spline(spline) = self.kind {
            let off = places
                .iter()
                .zip(&corners)
                .map(|(&place, p)| self.point(place).delta_from(*p).norm())
                .fold(0.0, f64::max);
            let [low, high] = self.own_box(places);
            let sides = [high[0] - low[0], high[1] - low[1]];
            return off + spline.bend(low, high).over(sides) / 8.0;
        }
        // Towards the tip a cone's triangle only gets smaller, so its far side is its worst place.
        let mut off = 0.0_f64;
        let (mut low, mut high) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        let mut reach = (f64::INFINITY, f64::NEG_INFINITY);
        for (&place, &p) in places.iter().zip(&corners) {
            reach = (reach.0.min(place[1]), reach.1.max(place[1]));
            if let Some(far) = self.at_tip(p) {
                off = off.max(far);
                continue;
            }
            off = off.max(self.point(place).delta_from(p).norm());
            for axis in 0..2 {
                low[axis] = low[axis].min(place[axis]);
                high[axis] = high[axis].max(place[axis]);
            }
        }
        let [aa, ab, bb] = self.bends(reach.0, reach.1);
        let (a, b) = (high[0] - low[0], high[1] - low[1]);
        off + (aa * a * a + 2.0 * ab * a * b + bb * b * b) / 8.0
    }

    /// How much an edge of a triangle bends: what halving it gains.
    fn bend_of(self, places: [Place; 2], ends: [Point3; 2], triangle: &[Place; 3]) -> f64 {
        if let Kind::Spline(spline) = self.kind {
            let [low, high] = self.own_box(triangle);
            let [p, q] = places;
            let sides = [(p[0] - q[0]).abs(), (p[1] - q[1]).abs()];
            return spline.bend(low, high).over(sides);
        }
        if matches!(self.kind, Kind::Sphere) {
            let d = ends[1].delta_from(ends[0]);
            return d.dot(d);
        }
        if ends.iter().any(|&p| self.at_tip(p).is_some()) {
            return 0.0;
        }
        let [p, q] = places;
        let [aa, ab, bb] = self.bends(p[1].min(q[1]), p[1].max(q[1]));
        let (a, b) = ((p[0] - q[0]).abs(), (p[1] - q[1]).abs());
        aa * a * a + 2.0 * ab * a * b + bb * b * b
    }

    /// Scales under which equal steps bend about equally. A height does not bend at all: the whole
    /// face is then a quarter of a radian high, which gives long triangles up the side.
    fn stretch(self, places: &[Place]) -> [f64; 2] {
        match self.kind {
            Kind::Sphere => [1.0, 1.0],
            Kind::Torus { tube } => [det::sqrt(self.radius), det::sqrt(tube)],
            Kind::Spline(spline) => {
                let [low, high] = self.own_box(places);
                spline.bend(low, high).stretch(self.reach)
            }
            Kind::Cylinder | Kind::Cone { .. } => {
                let (low, high) = places
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), p| {
                        (low.min(p[1]), high.max(p[1]))
                    });
                [1.0, 0.25 / (high - low).max(f64::MIN_POSITIVE)]
            }
        }
    }
}

/// The loops of a face in the plane. A vertex on a seam or a cut has two nodes.
#[derive(Debug, Default)]
struct Outline {
    vertex: Vec<u32>,
    place: Vec<Place>,
    loops: Vec<Vec<u32>>,
    poles: Poles,
}

/// The vertices that are a whole collapsed side, each with the place that is fixed there.
type Poles = BTreeMap<u32, usize>;

impl Outline {
    /// Lay a collapsed side out between the sample before it and the one after it.
    fn along_side(
        &mut self,
        sheet: Sheet<'_>,
        (vertex, point): (u32, Point3),
        between: [Place; 2],
        ring: &mut Vec<u32>,
    ) -> Result<usize, String> {
        let [Some((axis, here)), Some((_, there))] =
            between.map(|beside| sheet.pole_beside(point, beside))
        else {
            return Err("a loop leaves its collapsed side".into());
        };
        if (here - there).abs() > 1e-9 {
            return Err("a loop winds round it through its collapsed side".into());
        }
        let along = 1 - axis;
        let wide = (between[1][along] - between[0][along]).abs();
        for mut place in between.into_iter().take(if wide > 1e-9 { 2 } else { 1 }) {
            place[axis] = here;
            let node = self.node(vertex, place);
            ring.push(node);
        }
        self.poles.insert(vertex, axis);
        Ok(along)
    }

    fn node(&mut self, vertex: u32, place: Place) -> u32 {
        self.vertex.push(vertex);
        self.place.push(place);
        self.vertex.len() as u32 - 1
    }

    fn at(&self, node: u32) -> Place {
        self.place[node as usize]
    }

    fn places(&self, ring: &[u32]) -> Vec<Place> {
        ring.iter().map(|&node| self.at(node)).collect()
    }
}

fn shifted(place: Place, axis: usize, turns: f64) -> Place {
    let mut place = place;
    place[axis] += TAU * turns;
    place
}

/// Lay the loops out so that exactly one goes round the face and the others are holes in it.
fn outline(
    sheet: Sheet<'_>,
    rings: &[Vec<u32>],
    positions: &mut Vec<Point3>,
) -> Result<Outline, String> {
    let turns = sheet.turns();
    let mut out = Outline::default();
    // Loops that go once round, with the place that turns and its direction.
    let mut round: Vec<(Vec<u32>, usize, f64)> = Vec::new();
    for ring in rings {
        let tip = ring
            .iter()
            .position(|&v| sheet.at_tip(positions[v as usize]).is_some());
        let on_pole = |v: u32| sheet.on_pole(positions[v as usize]);
        let pole = ring.iter().position(|&v| on_pole(v));
        if ring.iter().filter(|&&v| on_pole(v)).count() > 2 {
            return Err("a loop comes to its collapsed sides more than twice".into());
        }
        // The tip last: there the angle may jump. So it may along a side that is one point.
        let start = tip.or(pole).map_or(0, |at| at + 1);
        let near = |mut place: Place, last: Place| {
            for axis in 0..2 {
                if turns[axis] {
                    place[axis] = unwrap_angle(place[axis], last[axis]);
                }
            }
            place
        };
        let mut nodes: Vec<u32> = Vec::with_capacity(ring.len());
        // The collapsed side just met, and where the loop goes on after the first of two.
        let (mut met, mut second) = (None, None);
        for step in 0..ring.len() {
            let v = ring[(start + step) % ring.len()];
            if on_pole(v) {
                met = Some((v, positions[v as usize]));
                continue;
            }
            let (passed, last) = (met.take(), nodes.last().map(|&last| out.at(last)));
            let mut place = sheet.place(positions[v as usize], last);
            if let Some(last) = last {
                if tip.is_some() && step + 1 == ring.len() {
                    place[0] = 0.5 * (out.at(nodes[0])[0] + last[0]);
                } else {
                    place = near(place, last);
                }
                if let Some(pole) = passed {
                    let along = out.along_side(sheet, pole, [last, place], &mut nodes)?;
                    second = Some((nodes.len() - 1, along));
                }
            }
            let node = out.node(v, place);
            nodes.push(node);
        }
        if let Some((from, along)) = second.filter(|&(_, along)| turns[along]) {
            // Along a collapsed side of a closed surface there are two ways. The face is on the left.
            let turned = |out: &Outline, way: f64| -> Vec<Place> {
                let mut places = out.places(&nodes);
                for place in &mut places[from..] {
                    *place = shifted(*place, along, way);
                }
                places
            };
            let way = [0.0, 1.0, -1.0]
                .into_iter()
                .find(|&way| signed_area_2d(&turned(&out, way)) > 0.0);
            let places = turned(&out, way.unwrap_or(0.0));
            for (&node, place) in nodes.iter().zip(places) {
                out.place[node as usize] = place;
            }
        }
        if let (Some(pole), Some(&first), Some(&last)) = (met, nodes.first(), nodes.last()) {
            let between = [last, first].map(|node| out.at(node));
            out.along_side(sheet, pole, between, &mut nodes)?;
        }
        let (Some(&first), Some(&last)) = (nodes.first(), nodes.last()) else {
            continue;
        };
        if tip.is_none() && pole.is_none() {
            let last = out.at(last);
            let again = near(sheet.place(positions[ring[0] as usize], Some(last)), last);
            let turned = [0, 1].map(|axis| {
                if turns[axis] {
                    ((again[axis] - out.at(first)[axis]) / TAU).round()
                } else {
                    0.0
                }
            });
            match turned {
                [0.0, 0.0] => {}
                [a, 0.0] if a.abs() == 1.0 => {
                    round.push((nodes, 0, a));
                    continue;
                }
                [0.0, b] if b.abs() == 1.0 => {
                    round.push((nodes, 1, b));
                    continue;
                }
                _ => return Err("a loop winds round it more than once".into()),
            }
        }
        out.loops.push(nodes);
    }
    if !round.is_empty() {
        let whole = cut(sheet, &round, &mut out, positions)?;
        out.loops.push(whole);
    }

    let outer: Vec<usize> = (0..out.loops.len())
        .filter(|&at| signed_area_2d(&out.places(&out.loops[at])) > 0.0)
        .collect();
    let [outer] = outer[..] else {
        return Err(format!(
            "its {} loops make {} outlines instead of one",
            out.loops.len(),
            outer.len()
        ));
    };
    let border = out.places(&out.loops[outer]);
    // A hole may have been laid out a turn away.
    let shifts = |axis: usize| -> &'static [f64] {
        if turns[axis] {
            &[0.0, -1.0, 1.0, -2.0, 2.0]
        } else {
            &[0.0]
        }
    };
    for at in 0..out.loops.len() {
        if at == outer {
            continue;
        }
        let hole = out.loops[at].clone();
        let probe = out.at(hole[0]);
        let shift = shifts(0)
            .iter()
            .flat_map(|&a| shifts(1).iter().map(move |&b| [a, b]))
            .find(|&[a, b]| point_in_polygon_2d(shifted(shifted(probe, 0, a), 1, b), &border))
            .ok_or("a hole lies outside its outline")?;
        for node in hole {
            let place = &mut out.place[node as usize];
            *place = shifted(shifted(*place, 0, shift[0]), 1, shift[1]);
        }
    }
    Ok(out)
}

/// Cut a face that goes once round: between its two rims, or from its one rim to the tip of a cone.
fn cut(
    sheet: Sheet<'_>,
    round: &[(Vec<u32>, usize, f64)],
    out: &mut Outline,
    positions: &mut Vec<Point3>,
) -> Result<Vec<u32>, String> {
    if let [(rim, 0, way)] = round
        && let Some(height) = sheet.tip()
    {
        let [first, level] = out.at(rim[0]);
        if way * (height - level) <= 0.0 || !out.loops.is_empty() {
            return Err("only one loop goes round it, and it is no plain tip of a cone".into());
        }
        let mut whole = rim.clone();
        whole.push(out.node(out.vertex[rim[0] as usize], [first + TAU * way, level]));
        positions.push(sheet.point([0.0, height]));
        whole.push(out.node(positions.len() as u32 - 1, [first + PI * way, height]));
        return Ok(whole);
    }
    let [one, two] = round else {
        return Err(format!("{} loops go round it instead of two", round.len()));
    };
    let axis = one.1;
    if two.1 != axis || one.2 + two.2 != 0.0 {
        return Err("two loops go round it the same way".into());
    }
    // The face is to the left of both rims: `there` turns forward, `back` turns backward.
    let (there, back) = if one.2 > 0.0 {
        (&one.0, &two.0)
    } else {
        (&two.0, &one.0)
    };
    let across = 1 - axis;
    if sheet.turns()[across] {
        // Less than one turn from the first rim to the second, on the side of the face.
        let mean = |ring: &[u32]| {
            ring.iter().map(|&node| out.at(node)[across]).sum::<f64>() / ring.len() as f64
        };
        let left = if axis == 0 { 1.0 } else { -1.0 };
        let turns = -left * (left * (mean(back) - mean(there)) / TAU).floor();
        for &node in back {
            out.place[node as usize] = shifted(out.at(node), across, turns);
        }
    }
    let mut lines: Vec<[Place; 2]> = Vec::new();
    let rims = [(there, 1.0), (back, -1.0)];
    for (ring, way) in rims
        .into_iter()
        .chain(out.loops.iter().map(|ring| (ring, 0.0)))
    {
        for (at, &node) in ring.iter().enumerate() {
            let next = out.at(ring[(at + 1) % ring.len()]);
            let next = if at + 1 == ring.len() {
                shifted(next, axis, way)
            } else {
                next
            };
            lines.push([out.at(node), next]);
        }
    }
    let crosses = |a: Place, b: Place| {
        lines.iter().any(|&[c, d]| {
            [-2.0, -1.0, 0.0, 1.0, 2.0].iter().any(|&turns| {
                let (c, d) = (shifted(c, axis, turns), shifted(d, axis, turns));
                orient2d_f64(a, b, c) * orient2d_f64(a, b, d) < 0.0
                    && orient2d_f64(c, d, a) * orient2d_f64(c, d, b) < 0.0
            })
        })
    };
    // The straightest cut that crosses nothing.
    let mut best: Option<(f64, usize, usize, f64)> = None;
    for (i, &a) in there.iter().enumerate() {
        let a = out.at(a);
        for (j, &b) in back.iter().enumerate() {
            let b = out.at(b);
            let turns = ((a[axis] - b[axis]) / TAU).round();
            let b = shifted(b, axis, turns);
            let slant = (b[axis] - a[axis]).abs();
            if best.is_none_or(|(least, ..)| slant < least) && !crosses(a, b) {
                best = Some((slant, i, j, turns));
            }
        }
    }
    let (_, i, j, turns) = best.ok_or("no cut between its two rims misses the holes")?;
    let mut whole = Vec::with_capacity(there.len() + back.len() + 2);
    let mut walk = |ring: &[u32], from: usize, turns: f64, way: f64| {
        for step in from..=from + ring.len() {
            let node = ring[step % ring.len()];
            let place = shifted(out.at(node), axis, turns + way * (step / ring.len()) as f64);
            whole.push(out.node(out.vertex[node as usize], place));
        }
    };
    walk(there, i, 0.0, 1.0);
    walk(back, j, turns + 1.0, -1.0);
    Ok(whole)
}

/// Triangles by their edges.
struct Net<'a> {
    sheet: Sheet<'a>,
    stretch: [f64; 2],
    triangles: Vec<Triangle>,
    /// The triangle to the left of each edge.
    left: BTreeMap<(u32, u32), usize>,
    poles: Poles,
}

impl<'a> Net<'a> {
    fn new(
        sheet: Sheet<'a>,
        stretch: [f64; 2],
        triangles: Vec<Triangle>,
        poles: Poles,
    ) -> Result<Self, String> {
        let mut net = Self {
            sheet,
            stretch,
            triangles,
            left: BTreeMap::new(),
            poles,
        };
        for n in 0..net.triangles.len() {
            net.triangles[n] = net.placed(net.triangles[n]);
            let [a, b, c] = net.triangles[n].0;
            for edge in [(a, b), (b, c), (c, a)] {
                if edge.0 == edge.1 || net.left.insert(edge, n).is_some() {
                    return Err("its triangles do not fit together".into());
                }
            }
        }
        Ok(net)
    }

    /// A corner on a collapsed side is put halfway between the other two.
    fn placed(&self, (corners, mut places): Triangle) -> Triangle {
        for k in 0..3 {
            if let Some(&axis) = self.poles.get(&corners[k]) {
                let along = 1 - axis;
                places[k][along] = 0.5 * (places[(k + 1) % 3][along] + places[(k + 2) % 3][along]);
            }
        }
        (corners, places)
    }

    /// The places of the ends of an edge. To a collapsed side it goes straight.
    fn ends(&self, [a, b]: [u32; 2], [p, q]: [Place; 2]) -> [Place; 2] {
        let end = |v: u32, own: Place, mut other: Place| match self.poles.get(&v) {
            Some(&axis) => {
                other[axis] = own[axis];
                other
            }
            None => own,
        };
        [end(a, p, q), end(b, q, p)]
    }

    /// The turn between the other two corners of a triangle at the tip of a cone, where the angle
    /// has no value of its own. It is positive if the triangle lies the right way up.
    fn turn_at_tip(&self, (corners, places): Triangle, positions: &[Point3]) -> Option<f64> {
        let tip = |v: u32| self.sheet.at_tip(positions[v as usize]).is_some();
        let at = corners.into_iter().position(tip)?;
        let [tip, p, q] = [0, 1, 2].map(|k| places[(at + k) % 3]);
        Some((q[0] - p[0]) * (tip[1] - p[1]).signum())
    }

    /// Whether a triangle at a tip or a collapsed side has its other two corners side by side, in
    /// order.
    fn opens(&self, triangle: Triangle, positions: &[Point3]) -> bool {
        if let Some(turn) = self.turn_at_tip(triangle, positions) {
            return turn > 1e-9;
        }
        let (_, [p, q, r]) = self.placed(triangle);
        let wide = [q, r]
            .iter()
            .map(|x| (x[0] - p[0]).abs().max((x[1] - p[1]).abs()))
            .fold(0.0, f64::max);
        orient2d_f64(p, q, r) > 1e-9 * wide * wide
    }

    fn put(&mut self, n: usize, triangle: Triangle) {
        let triangle = self.placed(triangle);
        let [a, b, c] = triangle.0;
        for edge in [(a, b), (b, c), (c, a)] {
            self.left.insert(edge, n);
        }
        if n == self.triangles.len() {
            self.triangles.push(triangle);
        } else {
            self.triangles[n] = triangle;
        }
    }

    fn lift(&mut self, n: usize) {
        let [a, b, c] = self.triangles[n].0;
        for edge in [(a, b), (b, c), (c, a)] {
            self.left.remove(&edge);
        }
    }

    /// The triangle turned so that it starts at `first`.
    fn starting(&self, n: usize, first: u32) -> Triangle {
        let ([a, b, c], [p, q, r]) = self.triangles[n];
        if a == first {
            ([a, b, c], [p, q, r])
        } else if b == first {
            ([b, c, a], [q, r, p])
        } else {
            ([c, a, b], [r, p, q])
        }
    }

    /// Turn the edges on the stack, and those beside them, until every one is as it should be.
    /// Returns the triangles that changed.
    fn flip(
        &mut self,
        mut stack: Vec<(u32, u32)>,
        positions: &[Point3],
        cx: &Cx<'_>,
    ) -> Result<Vec<usize>, StepBrepRefusal> {
        let mut changed = Vec::new();
        let mut steps = 0_usize;
        while let Some((a, b)) = stack.pop() {
            if steps.is_multiple_of(POLL_STRIDE) {
                check_cx(cx, "round_face_flips")?;
            }
            steps += 1;
            let (Some(&m), Some(&n)) = (self.left.get(&(a, b)), self.left.get(&(b, a))) else {
                continue;
            };
            let ([_, _, c], [pa, pb, pc]) = self.starting(m, a);
            let ([_, _, d], [qb, qa, qd]) = self.starting(n, b);
            // A tip, or a side that is one point.
            let point = |v: u32| {
                self.poles.contains_key(&v) || self.sheet.at_tip(positions[v as usize]).is_some()
            };
            // The two sides of a seam, before they are sewn together.
            let one_place = positions[a as usize] == positions[b as usize];
            if m == n
                || c == d
                || self.left.contains_key(&(c, d))
                || self.left.contains_key(&(d, c))
                || (!one_place && (point(c) || point(d)))
            {
                continue;
            }
            // The far corner as the first triangle would place it; they may differ by a turn.
            let (here, there) = if point(b) { (pa, qa) } else { (pb, qb) };
            let pd = [qd[0] + here[0] - there[0], qd[1] + here[1] - there[1]];
            let should = if [a, b, c, d].into_iter().any(point) {
                // An edge to such a point goes only where it has nothing on one side of it, and
                // one across from it where its two ends are the same.
                let new = [([a, d, c], [pa, pd, pc]), ([d, b, c], [pd, pb, pc])];
                let opens = |triangle| self.opens(triangle, positions);
                (one_place || !(opens(self.triangles[m]) && opens(self.triangles[n])))
                    && new.into_iter().all(opens)
            } else {
                self.should_turn([pa, pb, pc, pd])
            };
            if !should {
                continue;
            }
            self.lift(m);
            self.lift(n);
            self.put(m, ([a, d, c], [pa, pd, pc]));
            self.put(n, ([d, b, c], [pd, pb, pc]));
            changed.extend([m, n]);
            stack.extend([(a, d), (d, b), (b, c), (c, a)]);
        }
        Ok(changed)
    }

    /// Whether the diagonal ab of the four corners a, d, b, c should become dc.
    fn should_turn(&self, corners: [Place; 4]) -> bool {
        let from = corners[0];
        let [a, b, c, d] = corners.map(|p| {
            [
                (p[0] - from[0]) * self.stretch[0],
                (p[1] - from[1]) * self.stretch[1],
            ]
        });
        let size = [a, b, c, d]
            .iter()
            .flatten()
            .fold(0.0_f64, |size, value| size.max(value.abs()));
        let flat = 1e-12 * size * size;
        if orient2d_f64(a, d, c) <= flat || orient2d_f64(d, b, c) <= flat {
            return false;
        }
        if orient2d_f64(a, b, c).min(orient2d_f64(b, a, d)) <= flat {
            return true;
        }
        let [a, b, c] = [a, b, c].map(|p| [p[0] - d[0], p[1] - d[1]]);
        let [ha, hb, hc] = [a, b, c].map(|p| p[0] * p[0] + p[1] * p[1]);
        let inside = a[0] * (b[1] * hc - hb * c[1]) - a[1] * (b[0] * hc - hb * c[0])
            + ha * (b[0] * c[1] - b[1] * c[0]);
        inside > 1e-12 * size * size * size * size
    }

    fn strays(&self, n: usize, positions: &[Point3]) -> f64 {
        let (vertices, places) = &self.triangles[n];
        self.sheet
            .strays(places, vertices.map(|v| positions[v as usize]))
    }

    /// Whether a triangle lies the right way up.
    fn upright(&self, n: usize, positions: &[Point3]) -> bool {
        let [p, q, r] = self.triangles[n].1;
        self.turn_at_tip(self.triangles[n], positions)
            .unwrap_or_else(|| orient2d_f64(p, q, r))
            > 0.0
    }
}

/// How many times more samples each edge of a spline face needs, so that no triangle has to be
/// smaller than the edge it lies on. A straight edge may need them too: what counts is how far its
/// chords are from the surface between the places of their ends.
pub(super) fn finer_edges(
    face: &StepBrepFace,
    spline: &SplineSheet,
    edge_samples: &[Vec<u32>],
    positions: &[Point3],
    tolerance: f64,
) -> Result<Vec<(usize, usize)>, String> {
    let mut wanted = Vec::new();
    for edge in face.loops.iter().flat_map(|lp| &lp.edges) {
        let samples = &edge_samples[edge.edge_index];
        let mut places: Vec<Option<Place>> = Vec::with_capacity(samples.len());
        let mut last: Option<Place> = None;
        let mut off = 0.0_f64;
        for &v in samples {
            let p = positions[v as usize];
            if spline.on_pole(p) {
                places.push(None);
                continue;
            }
            let mut place = spline.place(p, last);
            off = off.max(spline.point(place).delta_from(p).norm());
            if let Some(last) = last {
                for axis in 0..2 {
                    if spline.closed[axis] {
                        place[axis] = unwrap_angle(place[axis], last[axis]);
                    }
                }
            }
            last = Some(place);
            places.push(last);
        }
        let mut most = 0.0_f64;
        for n in 1..samples.len() {
            // Beside a collapsed side an edge goes straight on to it.
            let (p, q) = match (places[n - 1], places[n]) {
                (Some(p), Some(q)) => (p, q),
                (Some(p), None) | (None, Some(p)) => {
                    let end = samples[if places[n].is_none() { n } else { n - 1 }];
                    let mut q = p;
                    if let Some((axis, value)) = spline.pole_beside(positions[end as usize], p) {
                        q[axis] = value;
                    }
                    (p, q)
                }
                (None, None) => continue,
            };
            let low = [p[0].min(q[0]), p[1].min(q[1])];
            let high = [p[0].max(q[0]), p[1].max(q[1])];
            let bend = spline.bend(low, high);
            most = most.max(bend.over([high[0] - low[0], high[1] - low[1]]) / 8.0);
        }
        let left = EDGE_SHARE * (tolerance - off);
        if left <= 0.0 {
            return Err(format!(
                "one of its edges lies {off} m beside it, more than the {tolerance} m allowed"
            ));
        }
        let times = det::sqrt(most / left).ceil();
        if times > 1.0 {
            wanted.push((edge.edge_index, times.min(1e6) as usize));
        }
    }
    Ok(wanted)
}

/// Whether a loop encloses nothing, because it is a single vertex or walks each of its edges there and
/// back. On a sphere that is a seam that meets no other edge. No other face has it.
fn is_idle(lp: &StepBrepLoop) -> bool {
    lp.edges.iter().all(|one| {
        let same = lp.edges.iter().filter(|e| e.edge_index == one.edge_index);
        same.map(|e| if e.forward { 1 } else { -1 }).sum::<i32>() == 0
    })
}

fn refusal(face: &StepBrepFace, source_fingerprint: u64, what: &str) -> StepBrepRefusal {
    StepBrepRefusal::Geometry {
        source_fingerprint,
        stage: "round_face",
        what: format!(
            "face #{} is a {}, and {what}",
            face.step_id,
            face.surface.kind_label()
        ),
    }
}

/// Mesh a trimmed round or spline face between its sampled edges, which it leaves as they are.
/// Returns the triangles and how far they may be from the surface.
pub(super) fn mesh_round_face(
    face: &StepBrepFace,
    spline: Option<&SplineSheet>,
    edge_samples: &[Vec<u32>],
    positions: &mut Vec<Point3>,
    limits: StepBrepLimits,
    source_fingerprint: u64,
    cx: &Cx<'_>,
) -> Result<(Vec<[u32; 3]>, f64), StepBrepRefusal> {
    let ball = matches!(face.surface, StepBrepSurface::Sphere { .. });
    let rings: Vec<Vec<u32>> = face
        .loops
        .iter()
        .filter(|lp| !(ball && is_idle(lp)))
        .map(|lp| assemble_loop_vertices(lp, edge_samples, true))
        .filter(|ring| ring.len() >= 3)
        .collect();
    if ball && face.loops.iter().all(is_idle) {
        return mesh_whole_ball(face, positions, limits, source_fingerprint, cx);
    }
    let ends = |lp: &StepBrepLoop| assemble_loop_vertices(lp, edge_samples, true).len() == 2;
    let open = matches!(
        face.surface,
        StepBrepSurface::Cylinder { .. } | StepBrepSurface::Cone { .. }
    );
    if open && !face.loops.is_empty() && face.loops.iter().all(ends) {
        // A sliver between two edges along one chord, each within a share d of the tolerance of it.
        // Between them the surface rises by at most (2d)² / 8r, less than d as long as d < 2r, and
        // on a thinner one no point is farther than that from the edges. The faces beside it meet
        // along the chord. On a closed surface it might be all of it but the sliver.
        return Ok((Vec::new(), 2.0 * EDGE_SHARE * limits.chord_tol_m));
    }
    mesh_between(
        face,
        spline,
        &rings,
        positions,
        limits,
        source_fingerprint,
        cx,
    )
}

/// Mesh a ball that is one face: its two halves, between the points of a great circle.
fn mesh_whole_ball(
    face: &StepBrepFace,
    positions: &mut Vec<Point3>,
    limits: StepBrepLimits,
    source_fingerprint: u64,
    cx: &Cx<'_>,
) -> Result<(Vec<[u32; 3]>, f64), StepBrepRefusal> {
    let StepBrepSurface::Sphere {
        center,
        x_dir,
        y_dir,
        radius,
        ..
    } = face.surface
    else {
        return Err(refusal(face, source_fingerprint, "not a ball"));
    };
    // Within a tenth of the radius it is still a ball, however wide the tolerance.
    let limits = StepBrepLimits {
        chord_tol_m: limits.chord_tol_m.min(0.1 * radius),
        ..limits
    };
    // A chord over the angle a rises by less than a² / 8 of the radius.
    let rise = EDGE_SHARE * limits.chord_tol_m / radius;
    let n = (TAU / det::sqrt(8.0 * rise)).ceil() as usize;
    if n > limits.max_curve_segments {
        return Err(StepBrepRefusal::Resource {
            source_fingerprint,
            stage: "round_face",
            what: format!(
                "the ball of face #{} needs {n} segments round it for {} m, more than {}",
                face.step_id, limits.chord_tol_m, limits.max_curve_segments
            ),
        });
    }
    let first = positions.len() as u32;
    for k in 0..n {
        let (sin, cos) = det::sin_cos(TAU * k as f64 / n as f64);
        let arm = vec_add(x_dir.scale(radius * cos), y_dir.scale(radius * sin));
        positions.push(center.offset(arm));
    }
    let ring: Vec<u32> = (first..positions.len() as u32).collect();
    let back: Vec<u32> = ring.iter().rev().copied().collect();
    let (mut triangles, mut strays) = (Vec::new(), 0.0_f64);
    for half in [ring, back] {
        let (made, off) = mesh_between(
            face,
            None,
            &[half],
            positions,
            limits,
            source_fingerprint,
            cx,
        )?;
        triangles.extend(made);
        strays = strays.max(off);
    }
    Ok((triangles, strays))
}

/// Mesh a face between its loops, given as rings of vertices with the face on their left.
fn mesh_between(
    face: &StepBrepFace,
    spline: Option<&SplineSheet>,
    rings: &[Vec<u32>],
    positions: &mut Vec<Point3>,
    limits: StepBrepLimits,
    source_fingerprint: u64,
    cx: &Cx<'_>,
) -> Result<(Vec<[u32; 3]>, f64), StepBrepRefusal> {
    let refused = |what: String| refusal(face, source_fingerprint, &what);
    let mut sheet = Sheet::new(face, spline, rings, positions)
        .ok_or_else(|| refused("not meshed as a round face".into()))?;
    let laid = if matches!(sheet.kind, Kind::Sphere) {
        let mut laid = Err("it has no edge to start from".to_string());
        for from in sheet.outlooks(rings, positions) {
            let view = sheet.seen_from(from);
            let behind = rings.iter().flatten().any(|&v| {
                let d = positions[v as usize].delta_from(view.origin);
                1.0 + d.dot(view.axis) / view.radius < 1e-6
            });
            if behind {
                continue;
            }
            laid = outline(view, rings, positions);
            if laid.is_ok() {
                sheet = view;
                break;
            }
        }
        laid
    } else {
        outline(sheet, rings, positions)
    }
    .map_err(refused)?;

    let stretch = sheet.stretch(&laid.place);
    let nodes: Vec<Point3> = laid.vertex.iter().map(|&v| positions[v as usize]).collect();
    let size = laid.place.iter().fold(0.0_f64, |size, p| {
        size.max((p[0] * stretch[0]).abs())
            .max((p[1] * stretch[1]).abs())
    });
    let flat = triangulate_2d_loops(
        &nodes,
        &laid.loops,
        &|node: u32| {
            let p = laid.at(node);
            [p[0] * stretch[0] / size, p[1] * stretch[1] / size]
        },
        source_fingerprint,
        cx,
    )
    .map_err(|error| match error {
        StepBrepRefusal::Geometry { what, .. } => refused(what),
        other => other,
    })?;
    // First as one flat sheet, then with the two sides of a seam or cut sewn together.
    let triangles = flat
        .into_iter()
        .map(|t| (t, t.map(|node| laid.at(node))))
        .collect();
    let mut net = Net::new(sheet, stretch, triangles, BTreeMap::new()).map_err(refused)?;
    let edges = net.left.keys().copied().collect();
    net.flip(edges, &nodes, cx)?;
    // A triangle that stands on a collapsed side has two corners in one point: it is an edge.
    let is_edge = |(t, places): &Triangle| {
        [(0, 1), (1, 2), (2, 0)].iter().any(|&(k, next)| {
            let same_side = |&axis: &usize| places[k][axis] == places[next][axis];
            t[k] == t[next] && laid.poles.get(&t[k]).is_some_and(same_side)
        })
    };
    let triangles = net
        .triangles
        .into_iter()
        .map(|(t, places)| (t.map(|node| laid.vertex[node as usize]), places))
        .filter(|triangle| !is_edge(triangle))
        .collect();
    let mut net = Net::new(sheet, stretch, triangles, laid.poles).map_err(refused)?;
    let edges = net.left.keys().copied().collect();
    net.flip(edges, positions, cx)?;
    refine(
        &mut net,
        positions,
        limits,
        source_fingerprint,
        &refused,
        cx,
    )?;

    let mut strays = 0.0_f64;
    for n in 0..net.triangles.len() {
        if n.is_multiple_of(POLL_STRIDE) {
            check_cx(cx, "round_face_bound")?;
        }
        if !net.upright(n, positions) {
            return Err(refused("one of its triangles lies upside down".into()));
        }
        strays = strays.max(net.strays(n, positions));
    }
    Ok((net.triangles.into_iter().map(|(t, _)| t).collect(), strays))
}

/// Halve inner edges until no triangle may stray further than the tolerance.
fn refine(
    net: &mut Net<'_>,
    positions: &mut Vec<Point3>,
    limits: StepBrepLimits,
    source_fingerprint: u64,
    refused: &dyn Fn(String) -> StepBrepRefusal,
    cx: &Cx<'_>,
) -> Result<(), StepBrepRefusal> {
    let mut waiting: VecDeque<usize> = (0..net.triangles.len()).collect();
    let mut steps = 0_usize;
    while let Some(n) = waiting.pop_front() {
        if steps.is_multiple_of(POLL_STRIDE) {
            check_cx(cx, "round_face_refine")?;
        }
        steps += 1;
        let strays = net.strays(n, positions);
        if strays <= limits.chord_tol_m {
            continue;
        }
        let (corners, places) = net.triangles[n];
        let mut longest: Option<(f64, u32)> = None;
        let mut rim = 0.0_f64;
        for k in 0..3 {
            let (a, b) = (corners[k], corners[(k + 1) % 3]);
            let [p, q] = net.ends([a, b], [places[k], places[(k + 1) % 3]]);
            let ends = [positions[a as usize], positions[b as usize]];
            if !net.left.contains_key(&(b, a)) {
                // No triangle on an edge of the outline strays less than the edge does by itself.
                let [from, to] = ends;
                rim = rim.max(net.sheet.strays(&[p, q, q], [from, to, to]));
                continue;
            }
            let bend = net.sheet.bend_of([p, q], ends, &places);
            if bend > 0.0 && longest.is_none_or(|(most, _)| bend > most) {
                longest = Some((bend, a));
            }
        }
        let Some((_, first)) = longest.filter(|_| rim <= limits.chord_tol_m) else {
            return Err(refused(format!(
                "its edges alone may stray {strays} m from it, more than the {} m allowed",
                limits.chord_tol_m
            )));
        };
        let ([a, b, c], [pa, pb, pc]) = net.starting(n, first);
        if net.triangles.len() + 2 > limits.max_output_triangles {
            return Err(StepBrepRefusal::Resource {
                source_fingerprint,
                stage: "round_face_refine",
                what: format!(
                    "more than {} triangles for a deviation of {} m",
                    limits.max_output_triangles, limits.chord_tol_m
                ),
            });
        }
        let half = |p: Place, q: Place| [0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])];
        let [from, to] = net.ends([a, b], [pa, pb]);
        let pm = half(from, to);
        let middle = positions.len() as u32;
        let m = net.left[&(b, a)];
        let ([_, _, d], [qb, qa, qd]) = net.starting(m, b);
        if c == d {
            return Err(refused("two of its triangles lie on each other".into()));
        }
        let [from, to] = net.ends([a, b], [qa, qb]);
        let qm = half(from, to);
        positions.push(net.sheet.point(pm));
        net.lift(n);
        net.lift(m);
        let last = net.triangles.len();
        net.put(n, ([a, middle, c], [pa, pm, pc]));
        net.put(m, ([b, middle, d], [qb, qm, qd]));
        net.put(last, ([middle, b, c], [pm, pb, pc]));
        net.put(last + 1, ([middle, a, d], [qm, qa, qd]));
        waiting.extend([n, m, last, last + 1]);
        waiting.extend(net.flip(vec![(c, a), (b, c), (d, b), (a, d)], positions, cx)?);
    }
    Ok(())
}
