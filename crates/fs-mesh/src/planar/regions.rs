//! Planar meshes of several materials: curves the mesh follows inside the
//! domain, one label per region between them, and refinement that keeps both.
//!
//! An interface is a constrained curve with material on both sides, for example
//! the surface of a conductor in its insulation or the face of a board. The
//! mesher treats it as it treats the outline, so no triangle ever crosses it.
//! A region is what remains connected when no constrained edge may be crossed.
//! Labels come from one declared point in every region. A region without a
//! point, or with two, refuses: a label is never guessed.

#[allow(clippy::wildcard_imports)] // This module extends planar's own types and helpers.
use super::*;

/// A curve inside the domain that the mesh must follow.
pub enum Interface<'a> {
    /// A closed curve, for example the surface of a round conductor.
    Closed(Loop<'a>),
    /// Straight pieces between the listed points. Both ends must coincide with
    /// a vertex of the outline or of another interface.
    Open(&'a [[f64; 2]]),
}

/// One point strictly inside a region, and the region's label. Two regions may
/// carry the same label.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegionSeed {
    /// The region's label.
    pub label: u32,
    /// A point strictly inside the region.
    pub point: [f64; 2],
}

/// A domain, its internal curves and the label of every region they make.
pub struct RegionOutline<'a> {
    /// The domain.
    pub outline: PlanarOutline<'a>,
    /// The curves inside it.
    pub interfaces: Vec<Interface<'a>>,
    /// One point and label for each region.
    pub seeds: Vec<RegionSeed>,
}

/// A curve of a [`RegionOutline`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PlanarCurve {
    /// The outline's outer loop.
    Outer,
    /// Index into [`PlanarOutline::holes`].
    Hole(usize),
    /// Index into [`RegionOutline::interfaces`].
    Interface(usize),
}

/// The curve an edge of the mesh lies on, and which of the curve's own segments
/// (the one from its vertex `segment` to the next).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct CurveSegment {
    /// The curve.
    pub curve: PlanarCurve,
    /// The index of the segment's first vertex on the curve.
    pub segment: usize,
}

/// Where a vertex between the ends of a curve's segment belongs, or `None` to
/// leave it on the straight side.
pub type OnCurve<'a> = dyn Fn(CurveSegment, [f64; 2]) -> Option<[f64; 2]> + 'a;

/// A mesh whose triangles each belong to one labelled region.
#[derive(Debug, Clone)]
pub struct RegionMesh {
    /// The triangles.
    pub mesh: PlanarMesh,
    /// The label of each triangle, in the order of `mesh.triangles`.
    pub region_of_triangle: Vec<u32>,
    /// For each interface, for each of its segments, the vertices along it.
    pub interface_chains: Vec<Vec<Vec<usize>>>,
    /// The largest change of a coordinate by rounding to the grid [m].
    pub maximum_rounding_m: f64,
}

/// Interfaces after rounding, as they enter the constrained mesher.
pub(super) struct Constraints<'a> {
    pub interfaces: &'a [Interface<'a>],
    /// Every coordinate is rounded to a multiple of this power of two.
    pub grid_m: f64,
}

/// A normal power of two has an all-zero mantissa.
fn is_power_of_two(x: f64) -> bool {
    x.is_normal() && x > 0.0 && x.to_bits() & ((1u64 << 52) - 1) == 0
}

/// Round to the grid. Scaling by a power of two and rounding are both exact.
/// Returns the largest change of a coordinate.
pub(super) fn round_to_grid(points: &mut [[f64; 2]], grid: f64) -> f64 {
    let mut worst = 0.0_f64;
    for c in points.iter_mut().flatten() {
        // Adding zero turns -0.0 into 0.0, so equal coordinates have equal bits.
        let rounded = (*c / grid).round() * grid + 0.0;
        worst = worst.max((rounded - *c).abs());
        *c = rounded;
    }
    worst
}

fn key(p: [f64; 2]) -> [u64; 2] {
    [(p[0] + 0.0).to_bits(), (p[1] + 0.0).to_bits()]
}

/// Whether two segments touch anywhere but at one common end.
fn meets(p: &[[f64; 2]], s: (usize, usize), t: (usize, usize)) -> bool {
    let common = [s.0, s.1].into_iter().filter(|&v| v == t.0 || v == t.1);
    match common.collect::<Vec<_>>()[..] {
        [] => intersects(p[s.0], p[s.1], p[t.0], p[t.1]),
        [v] => {
            let u = s.0 + s.1 - v;
            let w = t.0 + t.1 - v;
            on_segment(p[v], p[u], p[w]) || on_segment(p[v], p[w], p[u])
        }
        _ => true,
    }
}

/// Add every interface to the constrained segments. Vertices that coincide with
/// one already present are shared. Returns the largest rounding.
#[allow(clippy::too_many_arguments)]
pub(super) fn add(
    constraints: &Constraints<'_>,
    rings: &[Vec<[f64; 2]>],
    limit: usize,
    vertices: &mut Vec<[f64; 2]>,
    segments: &mut Vec<Segment>,
    originals: &mut Vec<(usize, usize)>,
    acute: &mut Vec<usize>,
    cx: &Cx<'_>,
) -> Result<f64, PlanarError> {
    let outline_segments = segments.len();
    let mut ids: BTreeMap<_, _> = vertices
        .iter()
        .enumerate()
        .map(|(i, &p)| (key(p), i))
        .collect();
    let mut worst = 0.0_f64;
    for (k, interface) in constraints.interfaces.iter().enumerate() {
        checkpoint(cx)?;
        let remaining = limit.saturating_sub(vertices.len());
        let (mut points, closed) = match interface {
            Interface::Closed(curve) => (sample(curve, remaining)?.0, true),
            Interface::Open(points) => {
                cap("vertices", points.len(), remaining)?;
                if points.len() < 2 || points.iter().flatten().any(|v| !v.is_finite()) {
                    return Err(PlanarError::InvalidInput(
                        "an open interface needs at least two finite points",
                    ));
                }
                (points.to_vec(), false)
            }
        };
        worst = worst.max(round_to_grid(&mut points, constraints.grid_m));
        let mut chain = Vec::with_capacity(points.len());
        for &p in &points {
            let next = vertices.len();
            let id = *ids.entry(key(p)).or_insert(next);
            if id == next {
                vertices.push(p);
            }
            chain.push(id);
        }
        for i in 0..chain.len() - usize::from(!closed) {
            let (a, b) = (chain[i], chain[(i + 1) % chain.len()]);
            if a == b {
                return Err(PlanarError::InvalidInput("duplicate interface vertex"));
            }
            if let Some(other) = segments
                .iter()
                .find(|s| meets(vertices, (a, b), (s.a, s.b)))
            {
                return Err(PlanarError::CurvesMeet {
                    first: curve_of(other.loop_id, rings.len()),
                    second: PlanarCurve::Interface(k),
                });
            }
            // Nothing is crossed, so the middle decides for the whole segment.
            let middle = [
                f64::midpoint(vertices[a][0], vertices[b][0]),
                f64::midpoint(vertices[a][1], vertices[b][1]),
            ];
            if !inside(middle, &rings[0]) || rings[1..].iter().any(|r| inside(middle, r)) {
                return Err(PlanarError::InterfaceOutside { interface: k });
            }
            originals.push((a, b));
            segments.push(Segment {
                a,
                b,
                source: originals.len() - 1,
                loop_id: rings.len() + k,
            });
        }
    }
    // Every curve through a vertex, to find loose ends and sharp corners.
    let mut around = BTreeMap::<usize, Vec<(usize, bool)>>::new();
    for (i, s) in segments.iter().enumerate() {
        let interface = i >= outline_segments;
        around.entry(s.a).or_default().push((s.b, interface));
        around.entry(s.b).or_default().push((s.a, interface));
    }
    for (&v, neighbours) in &around {
        if neighbours.len() < 2 {
            return Err(PlanarError::InvalidInput(
                "an open interface must end on the outline or on another interface",
            ));
        }
        let sharp = neighbours.iter().enumerate().any(|(i, &(a, first))| {
            neighbours[i + 1..].iter().any(|&(b, second)| {
                let (p, q) = (sub(vertices[a], vertices[v]), sub(vertices[b], vertices[v]));
                (first || second) && dot(p, q) > 0.5 * fs_math::det::sqrt(dot(p, p) * dot(q, q))
            })
        });
        if sharp && !acute.contains(&v) {
            acute.push(v);
        }
    }
    Ok(worst)
}

pub(super) fn curve_of(loop_id: usize, rings: usize) -> PlanarCurve {
    match loop_id {
        0 => PlanarCurve::Outer,
        r if r < rings => PlanarCurve::Hole(r - 1),
        k => PlanarCurve::Interface(k - rings),
    }
}

/// The region of every triangle: a number per connected part of the mesh when
/// no edge in `fixed` may be crossed.
fn parts(triangles: &[[usize; 3]], fixed: &BTreeSet<(usize, usize)>) -> (Vec<usize>, usize) {
    let adjacency = triangulation::edges(triangles);
    let mut part = vec![usize::MAX; triangles.len()];
    let mut count = 0;
    for start in 0..triangles.len() {
        if part[start] != usize::MAX {
            continue;
        }
        part[start] = count;
        let mut stack = vec![start];
        while let Some(t) = stack.pop() {
            let tri = triangles[t];
            for i in 0..3 {
                let e = edge(tri[i], tri[(i + 1) % 3]);
                if fixed.contains(&e) {
                    continue;
                }
                for &(other, _) in &adjacency[&e] {
                    if part[other] == usize::MAX {
                        part[other] = count;
                        stack.push(other);
                    }
                }
            }
        }
        count += 1;
    }
    (part, count)
}

/// Mesh a domain of several materials. Coordinates are first rounded to
/// `coordinate_grid_m`, a power of two, so that a constrained segment can be
/// halved exactly.
///
/// # Errors
/// Everything [`mesh_outline`] refuses; a grid that is no power of two below the
/// largest edge; an interface that leaves the domain, ends in the open or
/// touches another curve anywhere but at a shared vertex; a seed outside the
/// domain or on a curve; two seeds in one region; a region without a seed.
pub fn mesh_regions(
    spec: &RegionOutline<'_>,
    options: &PlanarOptions<'_>,
    coordinate_grid_m: f64,
    cx: &Cx<'_>,
) -> Result<RegionMesh, PlanarError> {
    if !is_power_of_two(coordinate_grid_m) || coordinate_grid_m >= options.maximum_edge_m {
        return Err(PlanarError::InvalidInput(
            "coordinate grid must be a power of two below the maximum edge",
        ));
    }
    let constraints = Constraints {
        interfaces: &spec.interfaces,
        grid_m: coordinate_grid_m,
    };
    let (mesh, interface_chains, maximum_rounding_m) =
        mesh_curves(&spec.outline, Some(&constraints), options, cx)?;
    let mut out = RegionMesh {
        mesh,
        region_of_triangle: Vec::new(),
        interface_chains,
        maximum_rounding_m,
    };
    let fixed: BTreeSet<_> = out.curve_edges()?.into_keys().collect();
    let (part, count) = parts(&out.mesh.triangles, &fixed);
    let mut owner: Vec<Option<usize>> = vec![None; count];
    for (s, seed) in spec.seeds.iter().enumerate() {
        checkpoint(cx)?;
        if !seed.point.iter().all(|c| c.is_finite()) {
            return Err(PlanarError::InvalidInput("a region seed must be finite"));
        }
        let holding: BTreeSet<_> = out
            .mesh
            .triangles
            .iter()
            .zip(&part)
            .filter(|(t, _)| triangulation::contains(&out.mesh.vertices, **t, seed.point))
            .map(|(_, &p)| p)
            .collect();
        match holding.into_iter().collect::<Vec<_>>()[..] {
            [] => return Err(PlanarError::SeedOutside { seed: s }),
            [p] => {
                if let Some(first) = owner[p].replace(s) {
                    return Err(PlanarError::SeedsShareRegion { first, second: s });
                }
            }
            _ => return Err(PlanarError::SeedOnCurve { seed: s }),
        }
    }
    let labels: Vec<Option<u32>> = owner
        .iter()
        .map(|o| o.map(|s| spec.seeds[s].label))
        .collect();
    for (t, &p) in part.iter().enumerate() {
        let label = labels[p].ok_or_else(|| PlanarError::RegionWithoutSeed {
            point: centre(&out.mesh, out.mesh.triangles[t]),
        })?;
        out.region_of_triangle.push(label);
    }
    Ok(out)
}

/// The vertices between the ends of a curve's segment. The mesher puts them on the
/// straight side when it splits one. A vertex that two curves share stays put.
fn within_segments(
    curves: &BTreeMap<(usize, usize), CurveSegment>,
) -> BTreeMap<usize, CurveSegment> {
    let mut at = BTreeMap::<usize, Vec<CurveSegment>>::new();
    for (&(a, b), &on) in curves {
        for v in [a, b] {
            at.entry(v).or_default().push(on);
        }
    }
    at.into_iter()
        .filter_map(|(v, on)| match on[..] {
            [one, other] if one == other => Some((v, one)),
            _ => None,
        })
        .collect()
}

fn centre(mesh: &PlanarMesh, t: [usize; 3]) -> [f64; 2] {
    let p = t.map(|i| mesh.vertices[i]);
    [0, 1].map(|k| (p[0][k] + p[1][k] + p[2][k]) / 3.0)
}

impl RegionMesh {
    /// Every edge of the mesh that lies on a curve, with the curve.
    ///
    /// # Errors
    /// [`PlanarError::Topology`] when the receipt's loops and chains disagree.
    pub fn curve_edges(&self) -> Result<BTreeMap<(usize, usize), CurveSegment>, PlanarError> {
        let receipt = &self.mesh.receipt;
        let mut out = BTreeMap::new();
        let mut chains = receipt.source_segment_chains.iter();
        for (r, ring) in receipt.boundary_loops.iter().enumerate() {
            let curve = curve_of(r, receipt.boundary_loops.len());
            // A loop is its segments one after another, each without its last vertex.
            let (mut covered, mut segment) = (0, 0);
            while covered < ring.len() {
                let chain = chains.next().ok_or(PlanarError::Topology(
                    "a boundary loop is longer than its source segments",
                ))?;
                for pair in chain.windows(2) {
                    out.insert(edge(pair[0], pair[1]), CurveSegment { curve, segment });
                }
                covered += chain.len() - 1;
                segment += 1;
            }
        }
        for (k, interface) in self.interface_chains.iter().enumerate() {
            let curve = PlanarCurve::Interface(k);
            for (segment, chain) in interface.iter().enumerate() {
                for pair in chain.windows(2) {
                    out.insert(edge(pair[0], pair[1]), CurveSegment { curve, segment });
                }
            }
        }
        Ok(out)
    }

    /// The area of every region with this label [m²].
    #[must_use]
    pub fn region_area_m2(&self, label: u32) -> f64 {
        let vertices = &self.mesh.vertices;
        self.mesh
            .triangles
            .iter()
            .zip(&self.region_of_triangle)
            .filter(|(_, l)| **l == label)
            .map(|(t, _)| area(&t.map(|i| vertices[i])))
            .sum()
    }

    /// The shortest edge of the mesh [m].
    #[must_use]
    pub fn shortest_edge_m(&self) -> f64 {
        triangulation::edges(&self.mesh.triangles)
            .into_keys()
            .map(|(a, b)| distance(self.mesh.vertices[a], self.mesh.vertices[b]))
            .fold(f64::INFINITY, f64::min)
    }

    /// Split every triangle into four and keep every label. With `on_curve` each
    /// new vertex halfway along a curve moves onto the true curve, and so does one
    /// where the mesher split a side of the polygon. A ladder of refinements then
    /// converges to the curved geometry. Without it the domain keeps its polygons.
    ///
    /// # Errors
    /// The refusals of [`PlanarMesh::refine_uniform`] except its demand for exactly
    /// collinear midpoints; a nonfinite position; a move that turns a triangle over.
    pub fn refine(
        &self,
        on_curve: Option<&OnCurve<'_>>,
        budget: PlanarBudget,
        cx: &Cx<'_>,
    ) -> Result<Self, PlanarError> {
        let curves = self.curve_edges()?;
        let mut parent = self.mesh.clone();
        if let Some(place) = on_curve {
            for (v, on) in within_segments(&curves) {
                if let Some(p) = place(on, parent.vertices[v]) {
                    if p.iter().any(|x| !x.is_finite()) {
                        return Err(PlanarError::Precision("a vertex moved to no finite place"));
                    }
                    parent.vertices[v] = p;
                }
            }
        }
        let (mesh, midpoint) = parent.split_in_four(budget, cx, &|e, middle| {
            let moved = curves
                .get(&e)
                .and_then(|&c| on_curve.and_then(|f| f(c, middle)));
            Ok(moved.unwrap_or(middle))
        })?;
        let interface_chains = self
            .interface_chains
            .iter()
            .map(|chains| {
                chains
                    .iter()
                    .map(|c| uniform::halved(c, &midpoint))
                    .collect()
            })
            .collect();
        Ok(Self {
            mesh,
            // The four children of a triangle follow one another.
            region_of_triangle: self
                .region_of_triangle
                .iter()
                .flat_map(|&label| [label; 4])
                .collect(),
            interface_chains,
            maximum_rounding_m: self.maximum_rounding_m,
        })
    }
}
