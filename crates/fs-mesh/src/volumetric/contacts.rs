//! Where flat faces of two joined bodies lie on each other, both get the
//! common part as the same triangles.
//!
//! Bodies drawn one by one share nothing where they touch. A board under a
//! chip has two triangles from corner to corner, the chip two of its own. A
//! joint belongs to the covered part alone, and the rest of the board's face
//! keeps its own boundary law. So both faces are cut along each other's
//! outline: the meshes of the two bodies then match on the common part and
//! touch nowhere else. A corner on a neighbour's edge, and a point where two
//! outlines cross, splits that edge in every facet that has it, so the bodies
//! stay closed.
//!
//! Faces in different planes, however close, are not a contact here. The
//! common plane is tested exactly on the coordinates as given.

use super::walls::{flat_walls, normal_of, plus, rounding, scaled, sides};
use super::{RegionId, RegionSpec, cross3, dot3, sorted2, sorted3, sub3};
use crate::delaunay::MeshError;
use crate::planar::{PlanarError, triangulate};
use fs_exec::Cx;
use fs_ivl::{Sign, orient2d, orient3d};
use std::collections::{BTreeMap, BTreeSet};

/// From one vertex to the next, the face on the left.
type Side = (u32, u32);

/// The vertices on each edge (smaller index first) and how far along it.
type Splits = BTreeMap<[u32; 2], BTreeMap<u32, f64>>;

/// What [`match_joined_faces`] did to a set of bodies.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MatchedFaces {
    /// Points where the outlines of two faces cross. They come after the
    /// input vertices in the vertex table.
    pub crossings: Vec<[f64; 3]>,
    changed: Vec<Changed>,
}

/// Facets of one body and the outward triangles that replace them.
#[derive(Debug, Clone, PartialEq)]
struct Changed {
    region: RegionId,
    before: Vec<[u32; 3]>,
    after: Vec<[u32; 3]>,
}

impl MatchedFaces {
    /// Whether every body is as it was.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.changed.is_empty()
    }

    /// The surface `triangles` of `region` after the cut.
    #[must_use]
    pub fn surface(&self, region: RegionId, triangles: &[[u32; 3]]) -> Vec<[u32; 3]> {
        carried(
            self.changed.iter().filter(|row| row.region == region),
            triangles,
        )
    }

    /// One of the `patches` after the cut, whichever bodies it lies on.
    #[must_use]
    pub fn patch(&self, triangles: &[[u32; 3]]) -> Vec<[u32; 3]> {
        carried(self.changed.iter(), triangles)
    }
}

/// `triangles` with every group of facets it holds replaced. A flat face is
/// only ever cut within one patch, so a patch holds a whole group or none.
fn carried<'a>(rows: impl Iterator<Item = &'a Changed>, triangles: &[[u32; 3]]) -> Vec<[u32; 3]> {
    let listed: BTreeSet<_> = triangles.iter().copied().map(sorted3).collect();
    let mut gone = BTreeSet::new();
    let mut after = Vec::new();
    for row in rows {
        if row.before.iter().all(|facet| listed.contains(facet)) {
            gone.extend(row.before.iter().copied());
            after.extend_from_slice(&row.after);
        }
    }
    let mut kept = triangles.to_vec();
    kept.retain(|&triangle| !gone.contains(&sorted3(triangle)));
    let mut held: BTreeSet<_> = kept.iter().copied().map(sorted3).collect();
    after.retain(|&triangle| held.insert(sorted3(triangle)));
    kept.extend(after);
    kept
}

/// Cuts the flat faces in which the `joined` pairs of `regions` touch.
///
/// Each of `patches` holds the facets the caller addresses as one surface;
/// no cut face reaches over the edge of one. Bodies whose touching faces
/// already have their common part as the same triangles stay bit for bit as
/// they are.
///
/// A corner closer to a neighbour's edge than four times the rounding of
/// single-precision coordinates is on it: the edge then goes through the
/// corner. Two corners that close to each other without being one vertex leave
/// the contact as it is. So do outlines that touch in a single point.
///
/// # Errors
/// [`MeshError::Cancelled`].
pub fn match_joined_faces(
    vertices: &[[f64; 3]],
    regions: &[RegionSpec],
    patches: &[Vec<[u32; 3]>],
    joined: &[(RegionId, RegionId)],
    cx: &Cx<'_>,
) -> Result<MatchedFaces, MeshError> {
    if vertices.is_empty() || joined.is_empty() {
        return Ok(MatchedFaces::default());
    }
    let near = 4.0 * rounding(vertices);
    let sorted = |patch: &Vec<[u32; 3]>| patch.iter().copied().map(sorted3).collect();
    let patches: Vec<BTreeSet<[u32; 3]>> = patches.iter().map(sorted).collect();
    let mut faces = Vec::new();
    for region in regions {
        checkpoint(cx)?;
        if joined
            .iter()
            .any(|&(a, b)| region.id == a || region.id == b)
        {
            faces.extend(faces_of(vertices, region, &patches, near));
        }
    }
    let links = links(vertices, &faces, joined, cx)?;
    let mut sheets = sheets(&faces, &links);
    loop {
        let mut points = vertices.to_vec();
        let mut splits = Splits::new();
        let frames: Vec<Frame> = sheets
            .iter()
            .map(|sheet| Frame::new(vertices, &faces[sheet[0]]))
            .collect();
        let mut unfit = None;
        for (index, (sheet, frame)) in sheets.iter().zip(&frames).enumerate() {
            if !split(sheet, &faces, frame, near, &mut points, &mut splits, cx)? {
                unfit = Some(index);
                break;
            }
        }
        let mut tiles = BTreeMap::new();
        if unfit.is_none() {
            for (index, (sheet, frame)) in sheets.iter().zip(&frames).enumerate() {
                let plane = Plane {
                    frame,
                    points: &points,
                    rims: rims(sheet, &faces, frame, &splits),
                };
                let Some(pieces) = plane.pieces(sheet, &links, near, cx)? else {
                    unfit = Some(index);
                    break;
                };
                for (face, mut pieces) in pieces {
                    if frame.turned(&faces[face]) {
                        pieces.iter_mut().for_each(|tile| tile.swap(1, 2));
                    }
                    tiles.insert(face, pieces);
                }
            }
        }
        // Edges are shared between contacts, so the rest starts afresh.
        if let Some(index) = unfit {
            sheets.remove(index);
            continue;
        }
        return Ok(MatchedFaces {
            crossings: points.split_off(vertices.len()),
            changed: changed(regions, &faces, tiles, &splits),
        });
    }
}

/// A flat stretch of one body's surface.
struct Face {
    region: RegionId,
    /// Outward triangles.
    triangles: Vec<[u32; 3]>,
    rim: Vec<Side>,
    normal: [f64; 3],
    low: [f64; 3],
    high: [f64; 3],
}

fn faces_of(
    vertices: &[[f64; 3]],
    region: &RegionSpec,
    patches: &[BTreeSet<[u32; 3]>],
    near: f64,
) -> Vec<Face> {
    let outward: BTreeMap<[u32; 3], [u32; 3]> =
        region.triangles.iter().map(|&t| (sorted3(t), t)).collect();
    let facets: Vec<[u32; 3]> = outward.keys().copied().collect();
    let walls = flat_walls(
        vertices,
        std::slice::from_ref(region),
        &facets,
        patches,
        near / 4.0,
    );
    let face = |members: &[u32]| {
        let own = |&facet: &u32| outward[&facets[facet as usize]];
        let triangles: Vec<[u32; 3]> = members.iter().map(own).collect();
        let all: BTreeSet<Side> = triangles.iter().flat_map(|&t| sides(t)).collect();
        let inner = |&(u, v): &Side| all.contains(&(v, u));
        let mut area = [0.0; 3];
        let (mut low, mut high) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for &triangle in &triangles {
            area = plus(area, normal_of(vertices, triangle));
            for v in triangle {
                for k in 0..3 {
                    low[k] = low[k].min(vertices[v as usize][k]);
                    high[k] = high[k].max(vertices[v as usize][k]);
                }
            }
        }
        Face {
            region: region.id,
            rim: all.iter().copied().filter(|side| !inner(side)).collect(),
            triangles,
            normal: scaled(area, 1.0 / dot3(area, area).sqrt()),
            low,
            high,
        }
    };
    walls.iter().map(|wall| face(&wall.facets)).collect()
}

/// For each face, the faces of joined bodies in its plane that look at it.
fn links(
    vertices: &[[f64; 3]],
    faces: &[Face],
    joined: &[(RegionId, RegionId)],
    cx: &Cx<'_>,
) -> Result<BTreeMap<usize, BTreeSet<usize>>, MeshError> {
    let at = |v: u32| vertices[v as usize];
    let mut order: Vec<usize> = (0..faces.len()).collect();
    order.sort_by(|&i, &j| faces[i].low[0].total_cmp(&faces[j].low[0]).then(i.cmp(&j)));
    let mut links: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for (rank, &i) in order.iter().enumerate() {
        checkpoint(cx)?;
        let a = &faces[i];
        let [p, q, r] = a.triangles[0].map(at);
        let in_plane = |&v: &u32| orient3d(p, q, r, at(v)) == Sign::Zero;
        for &j in &order[rank + 1..] {
            let b = &faces[j];
            if b.low[0] > a.high[0] {
                break;
            }
            let pair = |&(x, y): &(RegionId, RegionId)| {
                (x, y) == (a.region, b.region) || (y, x) == (a.region, b.region)
            };
            if (1..3).all(|k| a.low[k] <= b.high[k] && b.low[k] <= a.high[k])
                && dot3(a.normal, b.normal) < -0.999
                && joined.iter().any(pair)
                && a.triangles
                    .iter()
                    .chain(&b.triangles)
                    .flatten()
                    .all(in_plane)
            {
                links.entry(i).or_default().insert(j);
                links.entry(j).or_default().insert(i);
            }
        }
    }
    Ok(links)
}

/// Faces that are cut together: linked directly or through a third. Those
/// that already have their common part as the same triangles are left out.
fn sheets(faces: &[Face], links: &BTreeMap<usize, BTreeSet<usize>>) -> Vec<Vec<usize>> {
    let facets = |face: usize| -> BTreeSet<[u32; 3]> {
        let triangles = faces[face].triangles.iter();
        triangles.copied().map(sorted3).collect()
    };
    let matched = |a: usize, b: usize| {
        let (a, b) = (facets(a), facets(b));
        a.is_subset(&b) || b.is_subset(&a)
    };
    let mut seen = BTreeSet::new();
    let mut sheets = Vec::new();
    for &start in links.keys() {
        if !seen.insert(start) {
            continue;
        }
        let mut sheet = vec![start];
        let mut open = vec![start];
        while let Some(face) = open.pop() {
            for &next in &links[&face] {
                if seen.insert(next) {
                    sheet.push(next);
                    open.push(next);
                }
            }
        }
        sheet.sort_unstable();
        if sheet
            .iter()
            .any(|&a| links[&a].iter().any(|&b| !matched(a, b)))
        {
            sheets.push(sheet);
        }
    }
    sheets
}

/// Axes in the plane of a contact.
struct Frame {
    origin: [f64; 3],
    x: [f64; 3],
    y: [f64; 3],
    up: [f64; 3],
}

impl Frame {
    fn new(vertices: &[[f64; 3]], face: &Face) -> Self {
        let (u, v) = face.rim[0];
        let origin = vertices[u as usize];
        let along = sub3(vertices[v as usize], origin);
        let x = scaled(along, 1.0 / dot3(along, along).sqrt());
        Self {
            origin,
            x,
            y: cross3(face.normal, x),
            up: face.normal,
        }
    }

    fn flat(&self, p: [f64; 3]) -> [f64; 2] {
        let d = sub3(p, self.origin);
        [dot3(d, self.x), dot3(d, self.y)]
    }

    /// Whether `face` runs clockwise here, seen from its own outside.
    fn turned(&self, face: &Face) -> bool {
        dot3(face.normal, self.up) < 0.0
    }
}

/// The straight line through an edge.
struct Line {
    start: [f64; 2],
    along: [f64; 2],
    length: f64,
}

impl Line {
    fn new(a: [f64; 2], b: [f64; 2]) -> Self {
        let d = [b[0] - a[0], b[1] - a[1]];
        let length = (d[0] * d[0] + d[1] * d[1]).sqrt();
        Self {
            start: a,
            along: [d[0] / length, d[1] / length],
            length,
        }
    }

    /// How far along the line `p` is, and how far to the left of it.
    fn at(&self, p: [f64; 2]) -> (f64, f64) {
        let d = [p[0] - self.start[0], p[1] - self.start[1]];
        (
            d[0] * self.along[0] + d[1] * self.along[1],
            self.along[0] * d[1] - self.along[1] * d[0],
        )
    }
}

/// Notes which corners of a sheet lie on which of its edges, and adds the
/// points where two edges cross. `false` when two corners, or a corner and an
/// edge's end, are closer than `near` without being one vertex.
fn split(
    sheet: &[usize],
    faces: &[Face],
    frame: &Frame,
    near: f64,
    points: &mut Vec<[f64; 3]>,
    splits: &mut Splits,
    cx: &Cx<'_>,
) -> Result<bool, MeshError> {
    let rims = sheet.iter().flat_map(|&face| &faces[face].rim);
    let edges: BTreeSet<[u32; 2]> = rims.map(|&(u, v)| sorted2(u, v)).collect();
    let edges: Vec<[u32; 2]> = edges.into_iter().collect();
    let corner = |&v: &u32| (v, frame.flat(points[v as usize]));
    let corners: BTreeMap<u32, [f64; 2]> = edges.iter().flatten().map(corner).collect();
    let lines: Vec<Line> = edges
        .iter()
        .map(|[u, v]| Line::new(corners[u], corners[v]))
        .collect();
    let mut made: Vec<([f64; 2], u32)> = Vec::new();
    for (i, (edge, line)) in edges.iter().zip(&lines).enumerate() {
        checkpoint(cx)?;
        for (v, &p) in &corners {
            let (along, left) = line.at(p);
            if edge.contains(v) || left.abs() > near {
                continue;
            }
            if along > near && along < line.length - near {
                let on = splits.entry(*edge).or_default();
                on.insert(*v, along / line.length);
            } else if along >= -near && along <= line.length + near {
                return Ok(false);
            }
        }
        for (other, across) in edges.iter().zip(&lines).skip(i + 1) {
            if other.iter().any(|v| edge.contains(v)) {
                continue;
            }
            let [a, b] = edge.map(|v| across.at(corners[&v]).1);
            let [c, d] = other.map(|v| line.at(corners[&v]).1);
            if [a, b, c, d].iter().any(|left| left.abs() <= near)
                || (a > 0.0) == (b > 0.0)
                || (c > 0.0) == (d > 0.0)
            {
                continue;
            }
            let [p, q] = edge.map(|v| points[v as usize]);
            let t = a / (a - b);
            let crossing = plus(p, scaled(sub3(q, p), t));
            let here = frame.flat(crossing);
            let same =
                |(there, _): &&([f64; 2], u32)| (0..2).all(|k| (here[k] - there[k]).abs() <= near);
            let vertex = if let Some(&(_, vertex)) = made.iter().find(same) {
                vertex
            } else {
                let vertex = u32::try_from(points.len()).expect("counts fit u32");
                points.push(crossing);
                made.push((here, vertex));
                vertex
            };
            splits.entry(*edge).or_default().insert(vertex, t);
            splits
                .entry(*other)
                .or_default()
                .insert(vertex, c / (c - d));
        }
    }
    Ok(true)
}

/// The vertices from `u` to `v`, both included.
fn chain(splits: &Splits, (u, v): Side) -> Vec<u32> {
    let edge = sorted2(u, v);
    let on = splits.get(&edge).into_iter().flatten();
    let mut on: Vec<(f64, u32)> = on.map(|(&vertex, &t)| (t, vertex)).collect();
    on.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut chain = vec![edge[0]];
    chain.extend(on.into_iter().map(|(_, vertex)| vertex));
    chain.push(edge[1]);
    if edge[0] != u {
        chain.reverse();
    }
    chain
}

/// The outline of every face of a sheet, split and counterclockwise in it.
fn rims(
    sheet: &[usize],
    faces: &[Face],
    frame: &Frame,
    splits: &Splits,
) -> BTreeMap<usize, BTreeSet<Side>> {
    let mut rims = BTreeMap::new();
    for &index in sheet {
        let turned = frame.turned(&faces[index]);
        let mut rim = BTreeSet::new();
        for &side in &faces[index].rim {
            for step in chain(splits, side).windows(2) {
                let (u, v) = (step[0], step[1]);
                rim.insert(if turned { (v, u) } else { (u, v) });
            }
        }
        rims.insert(index, rim);
    }
    rims
}

/// Where a side of one face lies in another face.
#[derive(Clone, Copy, PartialEq)]
enum Place {
    Inside,
    Outside,
    /// On its rim, with both faces on the same side of it.
    Along,
    /// On its rim, one face on either side.
    Against,
}

/// One plane of contact with the outlines in it.
struct Plane<'a> {
    frame: &'a Frame,
    points: &'a [[f64; 3]],
    rims: BTreeMap<usize, BTreeSet<Side>>,
}

impl Plane<'_> {
    fn flat(&self, v: u32) -> [f64; 2] {
        self.frame.flat(self.points[v as usize])
    }

    fn place(&self, (u, v): Side, face: usize) -> Place {
        let rim = &self.rims[&face];
        if rim.contains(&(u, v)) {
            return Place::Along;
        }
        if rim.contains(&(v, u)) {
            return Place::Against;
        }
        let (a, b) = (self.flat(u), self.flat(v));
        let middle = [f64::midpoint(a[0], b[0]), f64::midpoint(a[1], b[1])];
        if self.inside(middle, rim) {
            Place::Inside
        } else {
            Place::Outside
        }
    }

    /// Whether `p`, which is on no side, lies in the area `rim` encloses.
    fn inside(&self, p: [f64; 2], rim: &BTreeSet<Side>) -> bool {
        let mut winding = 0;
        for &(u, v) in rim {
            let (a, b) = (self.flat(u), self.flat(v));
            if a[1] <= p[1] && b[1] > p[1] && orient2d(a, b, p) == Sign::Positive {
                winding += 1;
            }
            if a[1] > p[1] && b[1] <= p[1] && orient2d(a, b, p) == Sign::Negative {
                winding -= 1;
            }
        }
        winding != 0
    }

    /// Triangles for the open part of every face and for each part two faces
    /// have in common, which both get. `None` when nothing is in common, when a
    /// part's outline passes a vertex twice, or when a triangle would be no
    /// higher than `near`.
    fn pieces(
        &self,
        sheet: &[usize],
        links: &BTreeMap<usize, BTreeSet<usize>>,
        near: f64,
        cx: &Cx<'_>,
    ) -> Result<Option<BTreeMap<usize, Vec<[u32; 3]>>>, MeshError> {
        let mut pieces: BTreeMap<usize, Vec<[u32; 3]>> = BTreeMap::new();
        let mut in_common = false;
        for &face in sheet {
            let rim = &self.rims[&face];
            let partners = &links[&face];
            let free = |&side: &Side| {
                partners.iter().all(|&partner| {
                    matches!(self.place(side, partner), Place::Outside | Place::Against)
                })
            };
            let mut open: BTreeSet<Side> = rim.iter().copied().filter(free).collect();
            for &partner in partners {
                let borders = |&side: &Side| {
                    self.place(side, face) == Place::Inside
                        && partners.iter().all(|&third| {
                            third == partner || self.place(side, third) == Place::Outside
                        })
                };
                let covered = self.rims[&partner].iter().copied().filter(borders);
                open.extend(covered.map(|(u, v)| (v, u)));
            }
            let Some(tiles) = self.fill(&open, near, cx)? else {
                return Ok(None);
            };
            pieces.entry(face).or_default().extend(tiles);
            for &partner in partners.range(face + 1..) {
                let mine = |&side: &Side| {
                    matches!(self.place(side, partner), Place::Inside | Place::Along)
                };
                let theirs = |&side: &Side| self.place(side, face) == Place::Inside;
                let both = rim.iter().copied().filter(mine);
                let both = both.chain(self.rims[&partner].iter().copied().filter(theirs));
                let Some(tiles) = self.fill(&both.collect(), near, cx)? else {
                    return Ok(None);
                };
                in_common |= !tiles.is_empty();
                pieces.entry(face).or_default().extend(&tiles);
                pieces.entry(partner).or_default().extend(&tiles);
            }
        }
        Ok(in_common.then_some(pieces))
    }

    /// Counterclockwise triangles for the area to the left of `sides`.
    fn fill(
        &self,
        sides: &BTreeSet<Side>,
        near: f64,
        cx: &Cx<'_>,
    ) -> Result<Option<Vec<[u32; 3]>>, MeshError> {
        checkpoint(cx)?;
        let mut next = BTreeMap::new();
        for &(u, v) in sides {
            if next.insert(u, v).is_some() {
                return Ok(None);
            }
        }
        let (mut outer, mut holes) = (Vec::new(), Vec::new());
        while let Some((first, mut at)) = next.pop_first() {
            let mut ring = vec![first];
            while at != first {
                ring.push(at);
                let Some(after) = next.remove(&at) else {
                    return Ok(None);
                };
                at = after;
            }
            if self.area(&ring) > 0.0 {
                outer.push(ring);
            } else {
                holes.push(ring);
            }
        }
        let mut tiles = Vec::new();
        for ring in outer {
            let around = |k: usize| (ring[k], ring[(k + 1) % ring.len()]);
            let rim: BTreeSet<Side> = (0..ring.len()).map(around).collect();
            let mut corners = ring.clone();
            let mut rings = vec![ring.len()];
            for hole in &holes {
                if self.inside(self.flat(hole[0]), &rim) {
                    corners.extend(hole);
                    rings.push(hole.len());
                }
            }
            let at: Vec<[f64; 2]> = corners.iter().map(|&v| self.flat(v)).collect();
            let found = match triangulate(&at, &rings, cx) {
                Ok(found) => found,
                Err(PlanarError::Cancelled) => return Err(MeshError::Cancelled),
                Err(_) => return Ok(None),
            };
            for [a, b, c] in found {
                let height =
                    |from: usize, to: usize, top: usize| Line::new(at[from], at[to]).at(at[top]).1;
                let heights = [height(a, b, c), height(b, c, a), height(c, a, b)];
                if heights.iter().any(|height| height.abs() <= near) {
                    return Ok(None);
                }
                let tile = if heights[0] < 0.0 {
                    [a, c, b]
                } else {
                    [a, b, c]
                };
                tiles.push(tile.map(|k| corners[k]));
            }
        }
        Ok(Some(tiles))
    }

    /// Twice the area of `ring`, negative when it runs clockwise.
    fn area(&self, ring: &[u32]) -> f64 {
        let first = self.flat(ring[0]);
        let from_first = |v: u32| {
            let p = self.flat(v);
            [p[0] - first[0], p[1] - first[1]]
        };
        ring.windows(2)
            .map(|side| {
                let (a, b) = (from_first(side[0]), from_first(side[1]));
                a[0] * b[1] - a[1] * b[0]
            })
            .sum()
    }
}

/// The new triangles of the cut faces, and of every other facet that has a
/// split edge.
fn changed(
    regions: &[RegionSpec],
    faces: &[Face],
    tiles: BTreeMap<usize, Vec<[u32; 3]>>,
    splits: &Splits,
) -> Vec<Changed> {
    let mut rows = Vec::new();
    let mut cut: BTreeMap<RegionId, BTreeSet<[u32; 3]>> = BTreeMap::new();
    for (index, tiles) in tiles {
        let face = &faces[index];
        let before: Vec<[u32; 3]> = face.triangles.iter().copied().map(sorted3).collect();
        cut.entry(face.region).or_default().extend(&before);
        rows.push(Changed {
            region: face.region,
            before,
            after: tiles,
        });
    }
    for region in regions {
        let cut = cut.get(&region.id);
        for &triangle in &region.triangles {
            let facet = sorted3(triangle);
            if cut.is_some_and(|cut| cut.contains(&facet)) {
                continue;
            }
            // Divided as the sorted facet, so that a facet two bodies share
            // stays the same facets for both.
            let mut after = Vec::new();
            fan(facet, splits, &mut after);
            if after.len() > 1 {
                if !sides(triangle).contains(&(facet[0], facet[1])) {
                    after.iter_mut().for_each(|part| part.swap(1, 2));
                }
                rows.push(Changed {
                    region: region.id,
                    before: vec![facet],
                    after,
                });
            }
        }
    }
    rows
}

/// `triangle` with the vertices on its edges, one edge after the other.
fn fan(triangle: [u32; 3], splits: &Splits, into: &mut Vec<[u32; 3]>) {
    for k in 0..3 {
        let (u, v, w) = (triangle[k], triangle[(k + 1) % 3], triangle[(k + 2) % 3]);
        if splits.contains_key(&sorted2(u, v)) {
            for step in chain(splits, (u, v)).windows(2) {
                fan([step[0], step[1], w], splits, into);
            }
            return;
        }
    }
    into.push(triangle);
}

fn checkpoint(cx: &Cx<'_>) -> Result<(), MeshError> {
    cx.checkpoint().map_err(|_| MeshError::Cancelled)
}
