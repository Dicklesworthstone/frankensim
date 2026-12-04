//! Geometry admission for separated closed solids in an acoustic scene.

use super::{Point, Triangle, angle, bad, compensated, components, cross, distance, dot, sub};
use crate::{helmholtz::HelmholtzError, panel3d::MAX_SURFACE_PANELS};
use fs_geom::{Aabb, Point3};
use fs_ivl::triangle::intersect;
use fs_rep_mesh::{Bvh, Soup};
use std::ops::ControlFlow;

/// Check the separation of outward, closed acoustic components before their
/// panels are assembled. Each component must be a non-self-intersecting solid.
/// Crossings, touching and nesting refuse. A positive `minimum_clearance_m`
/// also imposes an inclusive Euclidean gap between their triangle surfaces.
pub fn validate_scene_components(
    triangles: &[[[f64; 3]; 3]],
    minimum_clearance_m: f64,
) -> Result<(), HelmholtzError> {
    if triangles.is_empty()
        || triangles.len() > MAX_SURFACE_PANELS
        || !minimum_clearance_m.is_finite()
        || minimum_clearance_m < 0.0
        || triangles
            .iter()
            .flatten()
            .flatten()
            .any(|&x| !x.is_finite() || x.abs() > 1e9)
    {
        return Err(bad("invalid bounded acoustic scene or clearance"));
    }
    let groups = components(triangles)?;
    if groups.len() == 1 {
        return Ok(());
    }
    let mut solids: Vec<_> = groups
        .iter()
        .map(|group| Solid::new(group, triangles))
        .collect();
    let bounds = solids
        .iter()
        .map(|solid| solid.bounds)
        .reduce(|a, b| a.union(&b))
        .expect("closed scene has at least one component");
    let spans = sub(coords(bounds.max), coords(bounds.min));
    let axis = (0..3)
        .max_by(|&a, &b| spans[a].total_cmp(&spans[b]))
        .expect("three spatial axes");
    solids.sort_by(|a, b| coords(a.bounds.min)[axis].total_cmp(&coords(b.bounds.min)[axis]));
    for (i, a) in solids.iter().enumerate() {
        let probe = grow(a.bounds, minimum_clearance_m);
        for b in &solids[i + 1..] {
            if coords(b.bounds.min)[axis] > coords(probe.max)[axis] {
                break;
            }
            if probe.intersection(&b.bounds).is_some() {
                check_pair(a, b, minimum_clearance_m)?;
            }
        }
    }
    Ok(())
}

struct Solid {
    soup: Soup,
    bounds: Aabb,
    bvh: Bvh,
}

impl Solid {
    fn new(group: &[usize], triangles: &[Triangle]) -> Self {
        let mut soup = Soup {
            positions: Vec::with_capacity(3 * group.len()),
            triangles: Vec::with_capacity(group.len()),
        };
        let first = point(triangles[group[0]][0]);
        let mut bounds = Aabb::new(first, first);
        for &i in group {
            let face = triangles[i].map(point);
            bounds = bounds.union(&triangle_box(face));
            let start = soup.positions.len() as u32;
            soup.triangles.push([start, start + 1, start + 2]);
            soup.positions.extend(face);
        }
        let bvh = Bvh::build(&soup);
        Self { soup, bounds, bvh }
    }

    fn excludes(&self, p: Point3) -> bool {
        if !self.bounds.contains(p) {
            return true;
        }
        let (mut sum, mut correction) = (0.0, 0.0);
        for i in 0..self.soup.triangles.len() {
            compensated(
                &mut sum,
                &mut correction,
                angle(coords(p), self.soup.tri(i).map(coords)),
            );
        }
        (sum / super::FOUR_PI).abs() <= 1e-7
    }
}

fn point([x, y, z]: Point) -> Point3 {
    Point3::new(x, y, z)
}

fn coords(p: Point3) -> Point {
    [p.x, p.y, p.z]
}

fn triangle_box([a, b, c]: [Point3; 3]) -> Aabb {
    Aabb::new(a, b).union(&Aabb::new(c, c))
}

fn grow(bounds: Aabb, gap: f64) -> Aabb {
    if gap == 0.0 {
        return bounds;
    }
    // Round outward so the broad phase retains even exact-threshold pairs.
    Aabb {
        min: point(coords(bounds.min).map(|x| (x - gap).next_down())),
        max: point(coords(bounds.max).map(|x| (x + gap).next_up())),
    }
}

fn check_pair(a: &Solid, b: &Solid, gap: f64) -> Result<(), HelmholtzError> {
    let (a, b) = if a.soup.triangles.len() <= b.soup.triangles.len() {
        (a, b)
    } else {
        (b, a)
    };
    for i in 0..a.soup.triangles.len() {
        let face = a.soup.tri(i);
        let bounds = grow(triangle_box(face), gap);
        if let ControlFlow::Break(error) = b.bvh.visit_box(&bounds, |j| {
            let other = b.soup.tri(j);
            if bounds.intersection(&triangle_box(other)).is_some() {
                let (face, other) = (face.map(coords), other.map(coords));
                if intersect(&face, &other).is_some() {
                    return ControlFlow::Break(bad("acoustic scene components intersect or touch"));
                }
                if gap > 0.0 && closer_than(face, other, gap) {
                    return ControlFlow::Break(bad(
                        "acoustic scene components breach the declared clearance",
                    ));
                }
            }
            ControlFlow::Continue(())
        }) {
            return Err(error);
        }
    }
    // With separated boundaries, any vertex of either connected solid
    // determines whether that entire boundary is enclosed by the other.
    if !a.excludes(b.soup.positions[0]) || !b.excludes(a.soup.positions[0]) {
        return Err(bad(
            "acoustic scene components are nested or their separation is unresolved",
        ));
    }
    Ok(())
}

fn closer_than(a: Triangle, b: Triangle, gap: f64) -> bool {
    // A shortest separation uses a vertex and a face, or interiors of edges.
    a.into_iter().any(|p| distance(p, b) < gap)
        || b.into_iter().any(|p| distance(p, a) < gap)
        || (0..3).any(|i| {
            (0..3).any(|j| {
                interior_edge_distance(a[i], a[(i + 1) % 3], b[j], b[(j + 1) % 3])
                    .is_some_and(|d| d < gap)
            })
        })
}

fn interior_edge_distance(a: Point, b: Point, c: Point, d: Point) -> Option<f64> {
    let u = sub(b, a);
    let v = sub(d, c);
    let w = sub(c, a);
    let n = cross(u, v);
    let length = n[0].hypot(n[1]).hypot(n[2]);
    // Parallel closest pairs can be attained at an endpoint of one edge.
    if length == 0.0 {
        return None;
    }
    let normal = n.map(|x| x / length);
    let s = dot(cross(w, v), normal) / length;
    let t = dot(cross(w, u), normal) / length;
    ((0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&t)).then(|| dot(w, normal).abs())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tetra([x, y, z]: Point, size: f64) -> [Triangle; 4] {
        let a = [x, y, z];
        let b = [x + size, y, z];
        let c = [x, y + size, z];
        let d = [x, y, z + size];
        [[a, c, b], [a, b, d], [a, d, c], [b, c, d]]
    }

    fn two_tetra(other: Point, size: f64, gap: f64) -> Result<(), HelmholtzError> {
        let triangles = [tetra([0.0; 3], 4.0), tetra(other, size)].concat();
        validate_scene_components(&triangles, gap)
    }

    #[test]
    fn scene_refuses_crossing_touching_and_nesting() {
        for location in [[3.0, 0.2, 0.2], [4.0, 0.0, 0.0]] {
            assert!(
                two_tetra(location, 1.0, 0.0)
                    .unwrap_err()
                    .to_string()
                    .contains("intersect or touch")
            );
        }
        assert!(
            two_tetra([1.0; 3], 0.25, 0.0)
                .unwrap_err()
                .to_string()
                .contains("nested")
        );
    }

    #[test]
    fn scene_gap_is_inclusive() {
        let gap = 0.25;
        assert!(two_tetra([4.0 + gap, 0.0, 0.0], 1.0, gap).is_ok());
        let shorter = 4.0 + gap * (1.0 - 1e-9);
        assert!(
            two_tetra([shorter, 0.0, 0.0], 1.0, gap)
                .unwrap_err()
                .to_string()
                .contains("declared clearance")
        );
    }

    #[test]
    fn a_gap_between_edge_interiors_is_checked() {
        let gap = 0.25;
        let a = [[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5.0, 1.0, 0.0]];
        let b = [[0.0, -2.0, gap], [0.0, 2.0, gap], [0.0, 2.0, gap + 2.0]];
        assert!(a.into_iter().all(|p| distance(p, b) > gap));
        assert!(b.into_iter().all(|p| distance(p, a) > gap));
        assert!(!closer_than(a, b, gap));
        assert!(closer_than(a, b, gap * (1.0 + 1e-9)));
    }
}
