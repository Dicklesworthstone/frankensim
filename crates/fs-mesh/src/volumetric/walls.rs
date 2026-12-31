//! The second way to mesh a body: flat faces whole, points at its own thickness.
//!
//! How a file cuts a flat face into triangles is arbitrary. On a round face (a
//! pin's end, the plate around a drilled hole) the corners lie on one circle,
//! no triangulation is more Delaunay than another, and recovering the file's
//! own diagonals splits them without end. Here a flat stretch of surface is
//! recovered by its outline, with whatever triangles the mesh has inside it.
//!
//! Two things make that work on real files. Coordinates written in single
//! precision leave a flat face off its plane by a rounding error, so vertices
//! are first moved by that much to make it flat. And a face with corners only
//! on its rim gives long thin tets, so points are added on the edges, on the
//! faces and inside, about one wall thickness apart.

use super::{
    AdmittedPlc, RegionKind, RegionSpec, closed_surface_volume, cross3, dot3, region_soup, sorted2,
    sorted3, sub3,
};
use crate::delaunay::{MeshError, Tetrahedralization};
use crate::planar::{PlanarError, triangulate};
use crate::recovery::{
    FacetCorrespondence, FacetRecoveryStats, PolygonalFacet, RecoveryOptions, chain_between,
    recover_facets_from,
};
use fs_exec::Cx;
use fs_geom::Point3;
use fs_rep_mesh::winding_exact;
use std::collections::{BTreeMap, BTreeSet};

/// What was done to a body whose own triangles could not all be recovered.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WholeWalls {
    /// Flat faces of two or more input triangles recovered by their outline.
    pub walls: u32,
    /// Points added on edges, on faces and inside before meshing.
    pub points_added: u32,
    /// The farthest an input vertex was moved to make its faces flat, in the
    /// length unit of the body.
    pub largest_move: f64,
}

impl WholeWalls {
    /// Canonical JSON ledger row.
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            "{{\"walls\":{},\"points_added\":{},\"largest_move\":{}}}",
            self.walls, self.points_added, self.largest_move
        )
    }
}

/// One input facet, or all facets of a flat stretch of surface.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Wall {
    outline: PolygonalFacet,
    /// Its facets, as indices into the sorted facet table, ascending.
    pub(super) facets: Vec<u32>,
}

impl Wall {
    pub(super) fn single(index: u32, facet: [u32; 3]) -> Self {
        Self {
            outline: PolygonalFacet::simple(facet.to_vec()),
            facets: vec![index],
        }
    }

    pub(super) fn outline_edges(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        std::iter::once(&self.outline.outer)
            .chain(&self.outline.holes)
            .flat_map(|ring| (0..ring.len()).map(|k| (ring[k], ring[(k + 1) % ring.len()])))
    }

    /// The plane through the centre of its vertices, across its area vector.
    fn plane(&self, at: &[[f64; 3]], facets: &[[u32; 3]]) -> Plane {
        let mut vertices = BTreeSet::new();
        for &facet in &self.facets {
            vertices.extend(facets[facet as usize]);
        }
        let vertices: Vec<u32> = vertices.into_iter().collect();
        let mut centre = [0.0; 3];
        for &v in &vertices {
            centre = plus(centre, scaled(at[v as usize], 1.0 / vertices.len() as f64));
        }
        // Twice the area vector of the outline, whatever is inside it.
        let mut area = [0.0; 3];
        for (u, v) in self.outline_edges() {
            let (a, b) = (at[u as usize], at[v as usize]);
            area = plus(area, cross3(sub3(a, centre), sub3(b, centre)));
        }
        let size = dot3(area, area).sqrt();
        Plane {
            normal: scaled(area, 1.0 / size),
            centre,
            size,
            vertices,
        }
    }

    /// Two axes across `normal`, the first along the longest edge.
    fn axes(&self, at: &[[f64; 3]], normal: [f64; 3]) -> ([f64; 3], [f64; 3]) {
        let sides = self.outline_edges();
        let sides = sides.map(|(u, v)| sub3(at[v as usize], at[u as usize]));
        let longest = sides.max_by(|a, b| dot3(*a, *a).total_cmp(&dot3(*b, *b)));
        let longest = longest.expect("a wall has edges");
        let x = scaled(longest, 1.0 / dot3(longest, longest).sqrt());
        (x, cross3(normal, x))
    }

    /// Tiles to start this wall's recovery from: the Delaunay triangulation of
    /// the mesh vertices on it. Where the mesh follows the wall they are its
    /// faces, so recovery splits only those over a gap. MEASURED 2026-12-23 on
    /// a plate with ten thin fins, whose nine open walls had gaps at the foot:
    /// started from the input's own triangles, none of which is a face once
    /// points lie on the wall, every round split all of them, to 27,824 added
    /// points with 22 walls still open. They stay the start where rounding
    /// refuses a triangulation.
    pub(super) fn tiles(
        &self,
        points: &[[f64; 3]],
        facets: &[[u32; 3]],
        cx: &Cx<'_>,
    ) -> Result<Vec<[u32; 3]>, MeshError> {
        cx.checkpoint().map_err(|_| MeshError::Cancelled)?;
        let plane = self.plane(points, facets);
        let (x, y) = self.axes(points, plane.normal);
        let flat = |v: u32| {
            let d = sub3(points[v as usize], plane.centre);
            [dot3(d, x), dot3(d, y)]
        };
        let mut on_wall = Vec::new();
        let mut rings = Vec::new();
        for ring in std::iter::once(&self.outline.outer).chain(&self.outline.holes) {
            let before = on_wall.len();
            for k in 0..ring.len() {
                let chain = chain_between(points, ring[k], ring[(k + 1) % ring.len()]);
                on_wall.extend_from_slice(&chain[..chain.len() - 1]);
            }
            rings.push(on_wall.len() - before);
        }
        let rim: Vec<_> = self
            .outline_edges()
            .map(|(u, v)| (flat(u), flat(v)))
            .collect();
        let reach = rim.iter().map(|(p, _)| p[0] * p[0] + p[1] * p[1]);
        let reach = reach.fold(0.0f64, f64::max).sqrt();
        for v in 0..u32::try_from(points.len()).expect("counts fit u32") {
            let height = dot3(plane.normal, sub3(points[v as usize], plane.centre));
            if height.abs() <= 2.0 * FLAT * reach && in_outline(flat(v), &rim, 1e-9 * reach) {
                on_wall.push(v);
            }
        }
        let flattened: Vec<[f64; 2]> = on_wall.iter().map(|&v| flat(v)).collect();
        match triangulate(&flattened, &rings, cx) {
            Ok(tiles) => {
                let named = |tile: [usize; 3]| sorted3(tile.map(|i| on_wall[i]));
                let mut tiles: Vec<[u32; 3]> = tiles.into_iter().map(named).collect();
                tiles.sort_unstable();
                Ok(tiles)
            }
            Err(PlanarError::Cancelled) => Err(MeshError::Cancelled),
            Err(_) => Ok(self.facets.iter().map(|&f| facets[f as usize]).collect()),
        }
    }
}

struct Plane {
    normal: [f64; 3],
    centre: [f64; 3],
    /// Twice the area of the wall.
    size: f64,
    vertices: Vec<u32>,
}

impl Plane {
    fn holds(&self, at: &[[f64; 3]]) -> bool {
        let away = |&v: &u32| sub3(at[v as usize], self.centre);
        let reach = self.vertices.iter().map(|v| dot3(away(v), away(v)));
        let reach = reach.fold(0.0f64, f64::max).sqrt();
        let off = |v: &u32| dot3(self.normal, away(v)).abs();
        self.vertices.iter().all(|v| off(v) <= FLAT * reach)
    }
}

/// How far off its plane a wall's vertex may lie, relative to the wall's own
/// reach. Half of what polygon recovery accepts.
const FLAT: f64 = 5e-13;

/// Points added at the first spacing tried, at most. Each finer spacing after
/// it may use a few times more.
const POINTS: f64 = 10_000.0;

/// How far apart points are added.
#[derive(Debug, Clone, Copy)]
pub(super) enum Apart {
    /// This times the thickness of the wall, or this times the least spacing
    /// that takes no more than [`POINTS`].
    Thicknesses(f64),
    /// This far, in the length unit of the body.
    Length(f64),
}

/// More points than one mesh may get.
#[derive(Debug, Clone, Copy)]
pub(super) struct TooMany {
    pub(super) points: usize,
    pub(super) most: usize,
}

/// `plc` with its flat stretches whole and with points added.
pub(super) fn filled(
    plc: &AdmittedPlc,
    patches: &[BTreeSet<[u32; 3]>],
    apart: Apart,
    cx: &Cx<'_>,
) -> Result<Result<AdmittedPlc, TooMany>, MeshError> {
    let facets = &plc.unique_facets;
    let noise = rounding(&plc.vertices);
    let mut walls = flat_walls(&plc.vertices, &plc.regions, facets, patches, noise);
    let vertices = flattened(&plc.vertices, facets, &walls, noise);
    walls = walls
        .into_iter()
        .flat_map(|wall| {
            if wall.facets.len() == 1 || wall.plane(&vertices, facets).holds(&vertices) {
                return vec![wall];
            }
            let single = |&index: &u32| Wall::single(index, facets[index as usize]);
            wall.facets.iter().map(single).collect()
        })
        .collect();
    walls.sort_by_key(|wall| wall.facets[0]);
    let largest_move = plc
        .vertices
        .iter()
        .zip(&vertices)
        .map(|(a, b)| dot3(sub3(*a, *b), sub3(*a, *b)))
        .fold(0.0f64, f64::max)
        .sqrt();
    let mut plc = AdmittedPlc {
        vertices,
        walls,
        strips: matches!(apart, Apart::Length(_)),
        ..plc.clone()
    };
    let added = match Filling::new(&plc, apart, cx)? {
        Ok(filling) => filling.points(cx)?,
        Err(too_many) => return Ok(Err(too_many)),
    };
    let count = |n: usize| u32::try_from(n).expect("counts fit u32");
    plc.whole = Some(WholeWalls {
        walls: count(
            plc.walls
                .iter()
                .filter(|wall| wall.facets.len() > 1)
                .count(),
        ),
        points_added: count(added.len()),
        largest_move,
    });
    plc.vertices.extend(added);
    plc.unique_segments = segments(&plc.walls);
    Ok(Ok(plc))
}

/// How far off its place a vertex written in single precision may lie.
pub(super) fn rounding(vertices: &[[f64; 3]]) -> f64 {
    let (mut lo, mut hi, mut farthest) = (vertices[0], vertices[0], 0.0f64);
    for p in vertices {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
            farthest = farthest.max(p[k].abs());
        }
    }
    let across = sub3(hi, lo);
    // Three coordinates, each off by up to half of `f32::EPSILON` of itself,
    // put a vertex no farther than this off its place; on a small body far
    // from the origin the body's size limits it.
    let rounding = f64::from(f32::EPSILON) * farthest;
    rounding.min(5e-5 * dot3(across, across).sqrt())
}

/// The edges between walls, each once.
fn segments(walls: &[Wall]) -> Vec<[u32; 2]> {
    let edges = walls.iter().flat_map(Wall::outline_edges);
    let edges: BTreeSet<[u32; 2]> = edges.map(|(u, v)| sorted2(u, v)).collect();
    edges.into_iter().collect()
}

/// Joins edge-adjacent facets that lie in one plane, bound the same regions and
/// belong to the same patches, for vertices off their place by up to `noise`. A
/// stretch whose outline passes a vertex twice stays single facets.
pub(super) fn flat_walls(
    vertices: &[[f64; 3]],
    regions: &[RegionSpec],
    facets: &[[u32; 3]],
    patches: &[BTreeSet<[u32; 3]>],
    noise: f64,
) -> Vec<Wall> {
    let at = |v: u32| vertices[v as usize];
    // The regions and patches of each facet, and the way round its first
    // region has it.
    let mut kin: BTreeMap<[u32; 3], (Vec<usize>, [u32; 3])> = BTreeMap::new();
    for (index, region) in regions.iter().enumerate() {
        for &triangle in &region.triangles {
            let entry = kin.entry(sorted3(triangle));
            entry.or_insert((Vec::new(), triangle)).0.push(index);
        }
    }
    for (index, patch) in patches.iter().enumerate() {
        for facet in patch {
            if let Some((owners, _)) = kin.get_mut(facet) {
                owners.push(regions.len() + index);
            }
        }
    }
    let mut beside: BTreeMap<[u32; 2], Vec<usize>> = BTreeMap::new();
    for (index, facet) in facets.iter().enumerate() {
        for (u, v) in sides(*facet) {
            beside.entry(sorted2(u, v)).or_default().push(index);
        }
    }
    let normal = |facet: usize| {
        let [a, b, c] = facets[facet].map(at);
        cross3(sub3(b, a), sub3(c, a))
    };
    let outward = |facet: usize| normal_of(vertices, kin[&facets[facet]].1);
    let mut order: Vec<usize> = (0..facets.len()).collect();
    let size: Vec<f64> = order.iter().map(|&i| dot3(normal(i), normal(i))).collect();
    order.sort_by(|&i, &j| size[j].total_cmp(&size[i]).then(i.cmp(&j)));
    let mut taken = vec![false; facets.len()];
    let mut walls = Vec::new();
    for start in order {
        if taken[start] {
            continue;
        }
        let n = normal(start);
        let corners = facets[start].map(at);
        // The plane of the first facet carries the error of its three corners,
        // each weighted by the vertex's barycentric share of that corner.
        let in_plane = |v: u32| {
            let mut reach = 1.0;
            for k in 0..3 {
                let (a, b) = (corners[k], corners[(k + 1) % 3]);
                reach += (dot3(n, cross3(sub3(b, a), sub3(at(v), a))) / size[start]).abs();
            }
            let height = dot3(n, sub3(at(v), corners[0]));
            height * height <= (noise * reach) * (noise * reach) * size[start]
        };
        let mut stretch = BTreeSet::from([start]);
        let mut open = vec![start];
        while let Some(index) = open.pop() {
            for (u, v) in sides(facets[index]) {
                let &[i, j] = beside[&sorted2(u, v)].as_slice() else {
                    continue;
                };
                let next = if i == index { j } else { i };
                if !taken[next]
                    && !stretch.contains(&next)
                    && kin[&facets[next]].0 == kin[&facets[index]].0
                    && dot3(outward(next), outward(start)) > 0.0
                    && facets[next].iter().all(|&w| in_plane(w))
                {
                    stretch.insert(next);
                    open.push(next);
                }
            }
        }
        let mut members = Vec::with_capacity(stretch.len());
        let mut oriented = Vec::with_capacity(stretch.len());
        for &index in &stretch {
            taken[index] = true;
            members.push(u32::try_from(index).expect("facet index fits u32"));
            oriented.push(kin[&facets[index]].1);
        }
        match outline(vertices, &oriented, n) {
            Some(outline) if members.len() > 1 => walls.push(Wall {
                outline,
                facets: members,
            }),
            _ => {
                for index in members {
                    walls.push(Wall::single(index, facets[index as usize]));
                }
            }
        }
    }
    walls.sort_by_key(|wall| wall.facets[0]);
    walls
}

/// The boundary rings of a connected set of consistently oriented triangles;
/// `None` when a ring passes a vertex twice.
fn outline(vertices: &[[f64; 3]], triangles: &[[u32; 3]], n: [f64; 3]) -> Option<PolygonalFacet> {
    let all: BTreeSet<(u32, u32)> = triangles.iter().flat_map(|&t| sides(t)).collect();
    let mut next = BTreeMap::new();
    for &(u, v) in &all {
        if !all.contains(&(v, u)) && next.insert(u, v).is_some() {
            return None;
        }
    }
    let mut rings: Vec<(f64, Vec<u32>)> = Vec::new();
    while let Some((first, mut at)) = next.pop_first() {
        let mut ring = vec![first];
        while at != first {
            ring.push(at);
            at = next.remove(&at)?;
        }
        let from_first = |v: u32| sub3(vertices[v as usize], vertices[first as usize]);
        let area: f64 = ring
            .windows(2)
            .map(|side| dot3(n, cross3(from_first(side[0]), from_first(side[1]))))
            .sum();
        rings.push((area.abs(), ring));
    }
    let largest = (0..rings.len()).max_by(|&i, &j| rings[i].0.total_cmp(&rings[j].0))?;
    let (_, outer) = rings.remove(largest);
    let holes = rings.into_iter().map(|(_, ring)| ring).collect();
    Some(PolygonalFacet::with_holes(outer, holes))
}

/// The vertices, each moved the least distance that puts it on the planes of
/// all its joined walls. Nothing moves when every wall is flat already, and no
/// vertex by more than a few times `noise`.
fn flattened(
    vertices: &[[f64; 3]],
    facets: &[[u32; 3]],
    walls: &[Wall],
    noise: f64,
) -> Vec<[f64; 3]> {
    let joined = walls.iter().filter(|wall| wall.facets.len() > 1);
    let mut planes: Vec<Plane> = joined.map(|wall| wall.plane(vertices, facets)).collect();
    if planes.iter().all(|plane| plane.holds(vertices)) {
        return vertices.to_vec();
    }
    planes.sort_by(|a, b| b.size.total_cmp(&a.size));
    let mut at_vertex: BTreeMap<u32, Vec<&Plane>> = BTreeMap::new();
    for plane in &planes {
        for &v in &plane.vertices {
            at_vertex.entry(v).or_default().push(plane);
        }
    }
    let mut moved = vertices.to_vec();
    for (v, planes) in at_vertex {
        let start = vertices[v as usize];
        let mut p = start;
        // The second pass takes out the first one's own rounding.
        for _ in 0..2 {
            let from = p;
            let mut axes: Vec<[f64; 3]> = Vec::new();
            for plane in &planes {
                let mut axis = plane.normal;
                for e in &axes {
                    axis = plus(axis, scaled(*e, -dot3(axis, *e)));
                }
                let length = dot3(axis, axis).sqrt();
                if length > 1e-3 {
                    let axis = scaled(axis, 1.0 / length);
                    let short = dot3(plane.normal, sub3(plane.centre, p));
                    // `p` already lies on the earlier planes; moving along
                    // `axis` keeps it there.
                    p = plus(p, scaled(axis, short / length));
                    axes.push(axis);
                }
            }
            if p == from {
                break;
            }
        }
        let step = sub3(p, start);
        if dot3(step, step) <= (16.0 * noise) * (16.0 * noise) {
            moved[v as usize] = p;
        }
    }
    moved
}

/// Where points go: what each region is, and how far apart its points are.
struct Filling<'a> {
    plc: &'a AdmittedPlc,
    /// Index into the regions, own surface, enclosed volume; smallest first.
    regions: Vec<(usize, fs_rep_mesh::Soup, f64)>,
    /// Spacing per region index: about its thickness for a solid, that of the
    /// solid around it for a cavity, infinite where there is none.
    spacing: Vec<f64>,
    /// Whether the points on an edge lie a little beside their even places
    /// ([`Filling::uneven`]).
    beside: bool,
}

impl<'a> Filling<'a> {
    fn new(
        plc: &'a AdmittedPlc,
        apart: Apart,
        cx: &Cx<'_>,
    ) -> Result<Result<Self, TooMany>, MeshError> {
        let mut regions: Vec<_> = (0..plc.regions.len())
            .map(|index| {
                let soup = region_soup(&plc.vertices, &plc.regions[index]);
                let volume = closed_surface_volume(&soup).abs();
                (index, soup, volume)
            })
            .collect();
        regions.sort_by(|a, b| a.2.total_cmp(&b.2).then(a.0.cmp(&b.0)));
        // Volume and surface of what is really solid: a region without the
        // regions directly inside it, whose surfaces bound it too.
        let mut volume: Vec<f64> = vec![0.0; regions.len()];
        let mut area = volume.clone();
        let mut around: Vec<Option<usize>> = vec![None; regions.len()];
        for (rank, (index, _, own)) in regions.iter().enumerate() {
            cx.checkpoint().map_err(|_| MeshError::Cancelled)?;
            let surface: f64 = plc.regions[*index]
                .triangles
                .iter()
                .map(|t| normal_of(&plc.vertices, *t))
                .map(|n| 0.5 * dot3(n, n).sqrt())
                .sum();
            volume[*index] += own;
            area[*index] += surface;
            let seed = plc.regions[*index].seed;
            if let Some((next, _, _)) = regions[rank + 1..].iter().find(|r| within(&r.1, seed)) {
                volume[*next] -= own;
                area[*next] += surface;
                around[*index] = Some(*next);
            }
        }
        let solid = |index: usize| {
            matches!(plc.regions[index].kind, RegionKind::Solid) && volume[index] > 0.0
        };
        let thickness = |index: usize| 2.0 * volume[index] / area[index];
        let distance = |s: f64, index: usize| match apart {
            Apart::Thicknesses(_) => s * thickness(index),
            Apart::Length(length) => length,
        };
        // Points at `s` thicknesses apart: a triangular grid on the surface,
        // a body-centred one inside.
        let count = |s: f64| -> f64 {
            let one = |index: usize| {
                let h = distance(s, index);
                area[index] / (HEX_ROW * h * h) + 1.3 * volume[index] / (h * h * h)
            };
            (0..regions.len()).filter(|&i| solid(i)).map(one).sum()
        };
        let mut base = 1.0;
        if let Apart::Thicknesses(finer) = apart {
            while count(base) > POINTS {
                base *= 1.1;
            }
            base *= finer;
        }
        let wanted = count(base);
        let most = (4.0 * POINTS).min(plc.policy.max_tets as f64 / 7.0);
        if !wanted.is_finite() || wanted > most {
            return Ok(Err(TooMany {
                points: wanted as usize,
                most: most as usize,
            }));
        }
        let spacing = (0..regions.len())
            .map(|index| match (solid(index), around[index]) {
                (true, _) => distance(base, index),
                (false, Some(next)) if solid(next) => distance(base, next),
                _ => f64::INFINITY,
            })
            .collect();
        Ok(Ok(Self {
            plc,
            regions,
            spacing,
            beside: matches!(apart, Apart::Length(_)),
        }))
    }

    /// How far a point may lie from its even place on each edge; nowhere unless
    /// the caller chose the distance between points.
    ///
    /// The edges along a fillet are parallel. Evenly spaced, their points lie in
    /// planes across it and there on circles, and four points of one circle can
    /// make a tet without volume that no flip removes. A point moved along its
    /// edge gives that tet a height. The strips between the edges must stay
    /// Delaunay all the same: where the surface bends inwards, the points of the
    /// next strip lie above this one by its width times the sine of the bend, and
    /// a move much larger than that puts them inside its spheres.
    fn uneven(&self) -> BTreeMap<[u32; 2], f64> {
        if !self.beside {
            return BTreeMap::new();
        }
        let mut beside: BTreeMap<[u32; 2], Vec<([f64; 3], f64)>> = BTreeMap::new();
        for &facet in &self.plc.unique_facets {
            let n = normal_of(&self.plc.vertices, facet);
            let twice_area = dot3(n, n).sqrt();
            for (u, v) in sides(facet) {
                let side = sub3(self.plc.vertices[v as usize], self.plc.vertices[u as usize]);
                let width = twice_area / dot3(side, side).sqrt();
                let both = beside.entry(sorted2(u, v)).or_default();
                both.push((scaled(n, 1.0 / twice_area), width));
            }
        }
        let far = |both: &[([f64; 3], f64)]| {
            let pairs = both.windows(2).map(|pair| {
                let bend = cross3(pair[0].0, pair[1].0);
                0.25 * pair[0].1.min(pair[1].1) * dot3(bend, bend).sqrt()
            });
            pairs.min_by(f64::total_cmp).unwrap_or(0.0)
        };
        let edges = beside.iter();
        edges.map(|(edge, both)| (*edge, far(both))).collect()
    }

    fn points(&self, cx: &Cx<'_>) -> Result<Vec<[f64; 3]>, MeshError> {
        let mut of_facet = vec![f64::INFINITY; self.plc.unique_facets.len()];
        for (region, spacing) in self.plc.regions.iter().zip(&self.spacing) {
            for &triangle in &region.triangles {
                let index = self.plc.unique_facets.binary_search(&sorted3(triangle));
                let index = index.expect("the facet table holds every region's facets");
                of_facet[index] = of_facet[index].min(*spacing);
            }
        }
        let mut added = Vec::new();
        let mut edges: BTreeMap<[u32; 2], f64> = BTreeMap::new();
        for wall in &self.plc.walls {
            let spacing = of_facet[wall.facets[0] as usize];
            for (u, v) in wall.outline_edges() {
                let least = edges.entry(sorted2(u, v)).or_insert(spacing);
                *least = least.min(spacing);
            }
        }
        let uneven = self.uneven();
        for (edge, ([u, v], spacing)) in (0u32..).zip(edges) {
            let (a, b) = (self.plc.vertices[u as usize], self.plc.vertices[v as usize]);
            let side = sub3(b, a);
            let pieces = (dot3(side, side).sqrt() / spacing).round() as u32;
            let most = uneven.get(&[u, v]).map_or(0.0, |far| far / spacing);
            for j in 1..pieces {
                // Spread evenly over 0 to 1 in both indices.
                let turn = 0.754_877_666 * f64::from(edge) + 0.569_840_291 * f64::from(j);
                let off = most.min(0.02) * (2.0 * turn.fract() - 1.0);
                added.push(plus(
                    a,
                    scaled(side, (f64::from(j) + off) / f64::from(pieces)),
                ));
            }
        }
        for wall in &self.plc.walls {
            cx.checkpoint().map_err(|_| MeshError::Cancelled)?;
            let spacing = of_facet[wall.facets[0] as usize];
            if spacing.is_finite() {
                self.on_wall(wall, spacing, &mut added);
            }
        }
        for (rank, (index, _, _)) in self.regions.iter().enumerate() {
            let solid = matches!(self.plc.regions[*index].kind, RegionKind::Solid);
            if solid && self.spacing[*index].is_finite() {
                self.inside(rank, &mut added, cx)?;
            }
        }
        Ok(added)
    }

    /// A triangular grid over the wall, clear of its outline.
    fn on_wall(&self, wall: &Wall, h: f64, added: &mut Vec<[f64; 3]>) {
        let at = &self.plc.vertices;
        let plane = wall.plane(at, &self.plc.unique_facets);
        let (x, y) = wall.axes(at, plane.normal);
        let flat = |v: u32| {
            let d = sub3(at[v as usize], plane.centre);
            [dot3(d, x), dot3(d, y)]
        };
        let rim: Vec<_> = wall
            .outline_edges()
            .map(|(u, v)| (flat(u), flat(v)))
            .collect();
        let (mut lo, mut hi) = (rim[0].0, rim[0].0);
        for (p, _) in &rim {
            for k in 0..2 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let mut row = 0u32;
        loop {
            let q1 = lo[1] + HEX_ROW * h * f64::from(row);
            if q1 >= hi[1] {
                break;
            }
            let mut q0 = lo[0] + if row % 2 == 1 { 0.5 * h } else { 0.0 };
            while q0 < hi[0] {
                if in_outline([q0, q1], &rim, CLEAR * h) {
                    let p = plus(plane.centre, plus(scaled(x, q0), scaled(y, q1)));
                    added.push(p);
                }
                q0 += h;
            }
            row += 1;
        }
    }

    /// A body-centred grid inside the region and clear of every surface.
    fn inside(&self, rank: usize, added: &mut Vec<[f64; 3]>, cx: &Cx<'_>) -> Result<(), MeshError> {
        let (index, soup, _) = &self.regions[rank];
        let clear = CLEAR * self.spacing[*index];
        let cell = BCC_CELL * self.spacing[*index];
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for t in &self.plc.regions[*index].triangles {
            for &v in t {
                for k in 0..3 {
                    lo[k] = lo[k].min(self.plc.vertices[v as usize][k]);
                    hi[k] = hi[k].max(self.plc.vertices[v as usize][k]);
                }
            }
        }
        let facets: Vec<Facet> = self
            .plc
            .unique_facets
            .iter()
            .map(|f| Facet::new(f.map(|v| self.plc.vertices[v as usize]), clear))
            .collect();
        for half in [0.0, 0.5] {
            let start = lo.map(|l| l + (0.13 + half) * cell);
            let mut p = start;
            while p[2] < hi[2] {
                p[1] = start[1];
                while p[1] < hi[1] {
                    cx.checkpoint().map_err(|_| MeshError::Cancelled)?;
                    p[0] = start[0];
                    while p[0] < hi[0] {
                        if !facets.iter().any(|facet| facet.nearer(p, clear))
                            && within(soup, p)
                            && !self.regions[..rank].iter().any(|r| within(&r.1, p))
                        {
                            added.push(p);
                        }
                        p[0] += cell;
                    }
                    p[1] += cell;
                }
                p[2] += cell;
            }
        }
        Ok(())
    }
}

/// Row height of a triangular grid of unit spacing.
const HEX_ROW: f64 = 0.866_025_403_784_438_6;
/// Cell of a body-centred grid whose nearest points are one apart.
const BCC_CELL: f64 = 1.154_700_538_379_251_5;
/// No added point nearer than this, in spacings, to what bounds it.
const CLEAR: f64 = 0.55;

/// A facet and the box within `clear` of it.
struct Facet {
    corners: [[f64; 3]; 3],
    normal: [f64; 3],
    lo: [f64; 3],
    hi: [f64; 3],
}

impl Facet {
    fn new(corners: [[f64; 3]; 3], clear: f64) -> Self {
        let [a, b, c] = corners;
        Self {
            corners,
            normal: cross3(sub3(b, a), sub3(c, a)),
            lo: [0, 1, 2].map(|k| a[k].min(b[k]).min(c[k]) - clear),
            hi: [0, 1, 2].map(|k| a[k].max(b[k]).max(c[k]) + clear),
        }
    }

    fn nearer(&self, p: [f64; 3], distance: f64) -> bool {
        if (0..3).any(|k| p[k] < self.lo[k] || p[k] > self.hi[k]) {
            return false;
        }
        let [a, b, c] = self.corners;
        let n = self.normal;
        let over = [(a, b), (b, c), (c, a)]
            .iter()
            .all(|(s, t)| dot3(n, cross3(sub3(*t, *s), sub3(p, *s))) >= 0.0);
        if over {
            let height = dot3(n, sub3(p, a));
            return height * height < distance * distance * dot3(n, n);
        }
        [(a, b), (b, c), (c, a)].iter().any(|(s, t)| {
            let (side, d) = (sub3(*t, *s), sub3(p, *s));
            let share = (dot3(d, side) / dot3(side, side)).clamp(0.0, 1.0);
            let off = sub3(d, scaled(side, share));
            dot3(off, off) < distance * distance
        })
    }
}

/// Inside the closed rim and at least `clear` from it.
fn in_outline(q: [f64; 2], rim: &[([f64; 2], [f64; 2])], clear: f64) -> bool {
    let mut inside = false;
    for &(a, b) in rim {
        let (side, d) = ([b[0] - a[0], b[1] - a[1]], [q[0] - a[0], q[1] - a[1]]);
        let length2 = side[0] * side[0] + side[1] * side[1];
        let share = ((d[0] * side[0] + d[1] * side[1]) / length2).clamp(0.0, 1.0);
        let off = [d[0] - share * side[0], d[1] - share * side[1]];
        if off[0] * off[0] + off[1] * off[1] < clear * clear {
            return false;
        }
        if (a[1] > q[1]) != (b[1] > q[1]) && q[0] < a[0] + (q[1] - a[1]) * side[0] / side[1] {
            inside = !inside;
        }
    }
    inside
}

fn within(soup: &fs_rep_mesh::Soup, p: [f64; 3]) -> bool {
    winding_exact(soup, Point3::new(p[0], p[1], p[2])).abs() > 0.5
}

/// Recovers `walls` over the facet table `facets`, starting from `seeds`
/// (tiles of an earlier triangulation) and with `splits` (vertices put on a
/// wall), both keyed by wall. The rows name input facets.
pub(super) fn recover_walls(
    tetra: &mut Tetrahedralization,
    (facets, walls): (&[[u32; 3]], &[Wall]),
    (splits, seeds): (&[(u32, u32)], &[([u32; 3], u32)]),
    strips: bool,
    options: RecoveryOptions,
    cx: &Cx<'_>,
) -> Result<(FacetRecoveryStats, FacetCorrespondence), MeshError> {
    let outlines: Vec<_> = walls.iter().map(|wall| wall.outline.clone()).collect();
    let (stats, table) =
        recover_facets_from(tetra, &outlines, (splits, seeds), strips, options, cx)?;
    let table = attribute_tiles(&tetra.mesh.points, facets, walls, table);
    Ok((stats, table))
}

/// Turns `(tile, wall)` rows into `(tile, facet)` rows: the wall's facet under
/// the tile's centroid.
fn attribute_tiles(
    points: &[[f64; 3]],
    facets: &[[u32; 3]],
    walls: &[Wall],
    mut table: FacetCorrespondence,
) -> FacetCorrespondence {
    for (tile, owner) in &mut table.rows {
        let members = &walls[*owner as usize].facets;
        if let [only] = members.as_slice() {
            *owner = *only;
            continue;
        }
        let [a, b, c] = tile.map(|v| points[v as usize]);
        let centre = [0, 1, 2].map(|k| (a[k] + b[k] + c[k]) / 3.0);
        // The least of the centroid's three area shares: positive inside.
        let depth = |facet: u32| {
            let [p, q, r] = facets[facet as usize].map(|v| points[v as usize]);
            let n = cross3(sub3(q, p), sub3(r, p));
            [(p, q), (q, r), (r, p)]
                .into_iter()
                .map(|(s, t)| dot3(n, cross3(sub3(t, s), sub3(centre, s))) / dot3(n, n))
                .fold(f64::INFINITY, f64::min)
        };
        let under = members
            .iter()
            .map(|&facet| (depth(facet), facet))
            .max_by(|x, y| x.0.total_cmp(&y.0));
        *owner = under.expect("a wall has facets").1;
    }
    table
}

pub(super) fn normal_of(vertices: &[[f64; 3]], triangle: [u32; 3]) -> [f64; 3] {
    let [a, b, c] = triangle.map(|v| vertices[v as usize]);
    cross3(sub3(b, a), sub3(c, a))
}

pub(super) fn sides(f: [u32; 3]) -> [(u32, u32); 3] {
    [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])]
}

pub(super) fn plus(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub(super) fn scaled(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[cfg(test)]
mod tests {
    use super::super::{RegionId, UnverifiedPlc, VolumetricPolicy};
    use super::*;
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, ExecMode, StreamKey};

    #[derive(Default)]
    struct Body {
        vertices: Vec<[f64; 3]>,
        triangles: Vec<[u32; 3]>,
    }

    impl Body {
        /// Two triangles over a rectangle, seen counterclockwise from `out`.
        fn quad(&mut self, corners: [[f64; 3]; 4], out: [f64; 3]) {
            let [a, b, c, d] = corners.map(|p| {
                let known = self.vertices.iter().position(|q| *q == p);
                let index = known.unwrap_or_else(|| {
                    self.vertices.push(p);
                    self.vertices.len() - 1
                });
                u32::try_from(index).expect("few vertices")
            });
            let normal = cross3(sub3(corners[1], corners[0]), sub3(corners[2], corners[0]));
            self.triangles.extend(if dot3(normal, out) > 0.0 {
                [[a, b, c], [a, c, d]]
            } else {
                [[a, c, b], [a, d, c]]
            });
        }
    }

    /// Three fins 1 mm thick and `gap` apart, `high` above a plate `thick`,
    /// 30 mm long [mm].
    fn finned_plate(gap: f64, high: f64, thick: f64) -> Body {
        let mut xs = vec![0.0];
        for fin in 0..3 {
            let x = 4.25 + f64::from(fin) * (1.0 + gap);
            xs.extend([x, x + 1.0]);
        }
        xs.push(3.0 + 2.0 * gap + 8.5);
        let xs: Vec<f64> = xs.into_iter().map(|x| x * 1e-3).collect();
        let (y, base, top) = (0.030, thick * 1e-3, (thick + high) * 1e-3);
        let mut body = Body::default();
        for (strip, x) in xs.windows(2).enumerate() {
            let (l, r) = (x[0], x[1]);
            let fin = strip % 2 == 1;
            for (z, up) in [(0.0, -1.0), (if fin { top } else { base }, 1.0)] {
                let level = [[l, 0.0, z], [r, 0.0, z], [r, y, z], [l, y, z]];
                body.quad(level, [0.0, 0.0, up]);
            }
            for (y, out) in [(0.0, -1.0), (y, 1.0)] {
                let mut end = |from: f64, to: f64| {
                    let corners = [[l, y, from], [r, y, from], [r, y, to], [l, y, to]];
                    body.quad(corners, [0.0, out, 0.0]);
                };
                end(0.0, base);
                if fin {
                    end(base, top);
                }
            }
        }
        let last = xs.len() - 1;
        for (k, &x) in xs.iter().enumerate() {
            let (from, to) = if k == 0 || k == last {
                (0.0, base)
            } else {
                (base, top)
            };
            // A fin's left side and the plate's look towards -x.
            let out = if k == 0 || (k != last && k % 2 == 1) {
                -1.0
            } else {
                1.0
            };
            let side = [[x, 0.0, from], [x, y, from], [x, y, to], [x, 0.0, to]];
            body.quad(side, [out, 0.0, 0.0]);
        }
        body
    }

    /// The points on a fin can leave a gap along its foot that the mesh does
    /// not follow. Closing it takes points in the gap only. Which of these
    /// plates have a gap depends on ties of the Delaunay code: here the first
    /// has one and the second has none. A copy of the method on another code
    /// adds 12, 21 and 30 points, and more than 390 when it starts from the
    /// input's own triangles.
    #[test]
    fn a_gap_in_a_wall_takes_points_only_there() {
        let gate = CancelGate::new_clock_free();
        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            let key = StreamKey {
                seed: 7,
                kernel_id: 1,
                tile: 0,
                iteration: 0,
            };
            let cx = &Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            let mut added = 0;
            for (gap, high, thick) in [(8.5, 20.0, 5.0), (6.0, 30.0, 8.0), (8.5, 25.0, 8.0)] {
                let body = finned_plate(gap, high, thick);
                let regions = vec![RegionSpec {
                    id: RegionId(1),
                    kind: RegionKind::Solid,
                    seed: [0.0021, 0.0147, 0.4e-3 * thick],
                    triangles: body.triangles,
                }];
                let name = format!("fins {gap} mm apart, {high} mm high");
                let plc = UnverifiedPlc::new(body.vertices, regions)
                    .admit(VolumetricPolicy::fixture_default("m"), cx)
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let plc = filled(&plc, &[], Apart::Thicknesses(1.0), cx).expect("not cancelled");
                let recovered = plc
                    .expect("few enough points")
                    .recover(cx)
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let facets = recovered.recovery.facets;
                assert!(facets.unrecovered == 0, "{name}: {}", facets.to_json());
                assert!(
                    facets.steiner_inserted <= 100 && facets.rounds_used <= 3,
                    "{name}: {}",
                    facets.to_json()
                );
                added += facets.steiner_inserted;
            }
            assert!(added > 0, "none of the plates has a gap to close");
        });
    }
}
