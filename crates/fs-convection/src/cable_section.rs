//! Steady temperatures of cables buried in a layer of insulation, from one
//! cross-section that holds every cable of a bundle.
//!
//! The section is a layer of insulation between two faces, each with a film to
//! its own surroundings, and round or flat parts inside it that may lie in each
//! other: a conductor in its insulation in a jacket. fs-mesh meshes it with one
//! region per part and extrudes the mesh by one layer, and fs-conduction solves
//! that. Heating of one cable by another needs no law of its own: both are in
//! the same section.
//!
//! The ends of the section are adiabatic, so nothing varies along the cables.
//! Its two sides are adiabatic too. Heat that would have spread past them stays
//! in, so a margin that is too small leaves the cables warmer, never colder.
//!
//! The same section is solved on a ladder of meshes, each with half the edge
//! length of the one before and its new vertices on the true curves. The change
//! between the last two meshes is reported with every temperature.

use core::f64::consts::PI;
use core::fmt;
use std::collections::{BTreeMap, BTreeSet};

use fs_conduction::material::{ElementMaterials, MaterialId, MaterialTable};
use fs_conduction::power::PowerMap;
use fs_conduction::{
    ConductionError, ConductionMesh, ConductionProblem, ConductivityModel, ConductivityTable,
    InitialGuess, LinearConfig, Nonlinearity, SolveConfig, StopRule, ThermalBc, ThermalBoundary,
    ThermalBoundaryBuilder, solve,
};
use fs_exec::Cx;
use fs_math::det;
use fs_mesh::planar::{
    CurveSegment, ExtrudedLayer, Interface, LayerFace, Loop, PlanarBudget, PlanarCurve,
    PlanarError, PlanarOptions, PlanarOutline, RegionMesh, RegionOutline, RegionSeed, mesh_regions,
};

/// The most parts one section may hold: sixteen flat cables.
pub const MAX_SECTION_PARTS: usize = 128;
/// The most sides of the polygon that stands for a circle in the first mesh.
pub const MAX_SECTION_CHORDS: usize = 256;
/// The most times a section's mesh may be halved.
pub const MAX_SECTION_REFINEMENTS: usize = 3;
/// The most vertices the finest mesh of a section may have.
pub const MAX_SECTION_VERTICES: usize = 200_000;
/// What a [`SectionReport`] does not say.
pub const SECTION_NO_CLAIM: &str = "steady state only, of long straight parallel cables in one uniform layer; \
the films are the caller's; the change between meshes describes the mesh and says nothing about how well the \
section fits an installation";

/// The label of the insulation layer. Part `i` has label `i + 1`.
const LAYER: u32 = 0;
/// Coordinates are rounded to this power of two, 2^-40 m.
const GRID_M: f64 = 1.0 / 1_099_511_627_776.0;
const MINIMUM_ANGLE_DEG: f64 = 20.0;
/// How fast the edges may grow with the distance from the nearest part.
const GROWTH: f64 = 0.5;
/// The largest part of a covering's thickness that room for its neighbours may take.
const MOST_THINNING: f64 = 0.25;

/// Why no temperature is reported.
#[derive(Debug, Clone, PartialEq)]
pub enum SectionError {
    /// An input this model cannot use.
    Invalid {
        /// The rule that was broken.
        what: &'static str,
    },
    /// Two parts cross or touch, or lie too close for the first mesh. Parts must
    /// lie wholly inside or wholly beside each other.
    TooClose {
        /// One part.
        first: String,
        /// The other.
        second: String,
        /// The room between them, m; negative where they cross.
        gap_m: f64,
    },
    /// A part reaches a face of the layer.
    OutsideLayer {
        /// The part.
        part: String,
    },
    /// A cable's parts do not fit into its jacket.
    DoesNotFit {
        /// The cable.
        cable: String,
        /// The room that is missing across the covering that lacks most, m.
        short_m: f64,
    },
    /// Heat was given for a part the section does not have.
    NoSuchPart {
        /// The name.
        name: String,
    },
    /// The mesher refused.
    Mesh(PlanarError),
    /// The conduction solver refused.
    Conduction(ConductionError),
}

impl fmt::Display for SectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid { what } => write!(f, "cable section: {what}"),
            Self::TooClose {
                first,
                second,
                gap_m,
            } => write!(f, "{first} and {second} leave {gap_m} m between them"),
            Self::OutsideLayer { part } => write!(f, "{part} reaches a face of the layer"),
            Self::DoesNotFit { cable, short_m } => {
                write!(f, "the parts of {cable} lack {short_m} m inside its jacket")
            }
            Self::NoSuchPart { name } => write!(f, "the section has no part {name}"),
            Self::Mesh(source) => write!(f, "cable section: {source}"),
            Self::Conduction(source) => write!(f, "cable section: {source}"),
        }
    }
}

impl core::error::Error for SectionError {}

impl From<PlanarError> for SectionError {
    fn from(source: PlanarError) -> Self {
        Self::Mesh(source)
    }
}

impl From<ConductionError> for SectionError {
    fn from(source: ConductionError) -> Self {
        Self::Conduction(source)
    }
}

/// The outline of a part. The first coordinate runs along the layer, the second
/// from its lower face to its upper one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SectionShape {
    /// A circle.
    Round {
        /// Its centre, m.
        centre_m: [f64; 2],
        /// Its diameter, m.
        diameter_m: f64,
    },
    /// Two straight sides joined by half circles.
    Flat {
        /// Its centre, m.
        centre_m: [f64; 2],
        /// The longer extent, m.
        width_m: f64,
        /// The shorter extent, m.
        height_m: f64,
        /// How far the width is turned from the layer's faces, rad.
        turned_rad: f64,
    },
}

impl SectionShape {
    /// The area inside, m2.
    #[must_use]
    pub fn area_m2(&self) -> f64 {
        match *self {
            Self::Round { diameter_m, .. } => PI * diameter_m * diameter_m / 4.0,
            Self::Flat {
                width_m, height_m, ..
            } => height_m * (PI / 4.0).mul_add(height_m, width_m - height_m),
        }
    }

    fn capsule(&self) -> Result<Capsule, SectionError> {
        let (centre, half_axis, radius, turned) = match *self {
            Self::Round {
                centre_m,
                diameter_m,
            } => (centre_m, 0.0, diameter_m / 2.0, 0.0),
            Self::Flat {
                centre_m,
                width_m,
                height_m,
                turned_rad,
            } => (
                centre_m,
                (width_m - height_m) / 2.0,
                height_m / 2.0,
                turned_rad,
            ),
        };
        let numbers = [centre[0], centre[1], half_axis, radius, turned];
        if numbers.iter().any(|x| !x.is_finite()) || radius <= 0.0 || half_axis < 0.0 {
            return Err(invalid(
                "a part needs a finite place, a positive size and a width no less than its height",
            ));
        }
        let axis = [det::cos(turned) * half_axis, det::sin(turned) * half_axis];
        Ok(Capsule {
            ends: [
                [centre[0] - axis[0], centre[1] - axis[1]],
                [centre[0] + axis[0], centre[1] + axis[1]],
            ],
            radius,
        })
    }
}

/// One part of the section, made of one material.
#[derive(Debug, Clone, PartialEq)]
pub struct SectionPart {
    /// Its name, unique within the section.
    pub name: String,
    /// Its outline. Parts inside it replace what they cover.
    pub shape: SectionShape,
    /// Its thermal conductivity.
    pub conductivity: ConductivityTable,
}

/// What a face of the layer loses heat to. An isothermal face is the limit of a
/// large coefficient.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SectionFace {
    /// The temperature beyond the film, K.
    pub ambient_k: f64,
    /// The film's coefficient, W/(m2 K). Zero lets no heat through.
    pub coefficient_w_m2_k: f64,
}

/// A layer of insulation with parts in it.
#[derive(Debug, Clone, PartialEq)]
pub struct SectionProblem {
    /// Distance between the two faces, m.
    pub depth_m: f64,
    /// The layer's thermal conductivity.
    pub insulation: ConductivityTable,
    /// The face at the second coordinate's zero.
    pub lower: SectionFace,
    /// The face at `depth_m`.
    pub upper: SectionFace,
    /// Insulation beside the outermost parts, up to the adiabatic sides, m.
    pub margin_m: f64,
    /// The parts, in any order.
    pub parts: Vec<SectionPart>,
}

/// Limits of the meshes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SectionControls {
    /// Sides of the polygon that stands for a circle in the first mesh, from 8.
    /// A part close to another gets more.
    pub chords: usize,
    /// How often the first mesh is halved, from 1.
    pub refinements: usize,
    /// The most vertices of the finest mesh.
    pub max_vertices: usize,
}

/// One part's temperatures on the finest mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct PartTemperature {
    /// The part.
    pub name: String,
    /// The mean over the part, K.
    pub mean_k: f64,
    /// Its hottest vertex, K.
    pub hottest_k: f64,
    /// The mean less the mean on the mesh before. The meshes approach the limit
    /// at second order, so about a third of this is still to come.
    pub mesh_change_k: f64,
    /// The heat made in it, W/m.
    pub heat_w_per_m: f64,
    /// Its area in the finest mesh, m2, without the parts inside it.
    pub area_m2: f64,
    /// The same area from its outline.
    pub outline_area_m2: f64,
}

/// One mesh of the ladder.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SectionMesh {
    /// Vertices of the plane section.
    pub vertices: usize,
    /// Its triangles.
    pub triangles: usize,
    /// Its smallest angle, degrees.
    pub minimum_angle_deg: f64,
}

/// A solved section.
#[derive(Debug, Clone, PartialEq)]
pub struct SectionReport {
    /// The parts, in the problem's order.
    pub parts: Vec<PartTemperature>,
    /// Heat that leaves through the lower face, W/m.
    pub lower_w_per_m: f64,
    /// Heat that leaves through the upper face, W/m.
    pub upper_w_per_m: f64,
    /// Heat that leaves less the heat made, W/m.
    pub heat_balance_w_per_m: f64,
    /// The meshes, coarsest first.
    pub meshes: Vec<SectionMesh>,
    /// [`SECTION_NO_CLAIM`].
    pub no_claim: &'static str,
}

impl SectionReport {
    /// The part with this name.
    #[must_use]
    pub fn part(&self, name: &str) -> Option<&PartTemperature> {
        self.parts.iter().find(|part| part.name == name)
    }
}

fn invalid(what: &'static str) -> SectionError {
    SectionError::Invalid { what }
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

fn between(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [b[0] - a[0], b[1] - a[1]]
}

fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0].mul_add(b[0], a[1] * b[1])
}

/// Every point within `radius` of a straight axis: a circle where the ends of
/// the axis agree, a flat shape otherwise.
#[derive(Debug, Clone, Copy)]
struct Capsule {
    ends: [[f64; 2]; 2],
    radius: f64,
}

/// The corners of a polygon, anticlockwise, and for the side that starts at each
/// one the centre of the arc it cuts off. A straight side has none.
type Sides = (Vec<[f64; 2]>, Vec<Option<[f64; 2]>>);

impl Capsule {
    /// The nearest point of the axis, and how far away it is.
    fn nearest(&self, p: [f64; 2]) -> ([f64; 2], f64) {
        let along = between(self.ends[0], self.ends[1]);
        let square = dot(along, along);
        let t = if square > 0.0 {
            (dot(between(self.ends[0], p), along) / square).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let q = [0, 1].map(|k| along[k].mul_add(t, self.ends[0][k]));
        let d = between(q, p);
        (q, det::sqrt(dot(d, d)))
    }
    /// How far a point lies outside; negative inside.
    fn outside(&self, p: [f64; 2]) -> f64 {
        self.nearest(p).1 - self.radius
    }
    /// Whether the ends of another axis lie on two sides of this one's line.
    fn separates(&self, other: &Self) -> bool {
        let along = between(self.ends[0], self.ends[1]);
        let [a, b] = other.ends.map(|p| {
            let d = between(self.ends[0], p);
            along[0].mul_add(d[1], -(along[1] * d[0]))
        });
        a * b < 0.0
    }
    /// The room between two shapes beside each other.
    fn beside(&self, other: &Self) -> f64 {
        let nearest = if self.separates(other) && other.separates(self) {
            0.0
        } else {
            let to = other.ends.map(|p| self.nearest(p).1);
            let from = self.ends.map(|p| other.nearest(p).1);
            to[0].min(to[1]).min(from[0]).min(from[1])
        };
        nearest - self.radius - other.radius
    }
    /// The room left around a shape inside this one.
    fn around(&self, inner: &Self) -> f64 {
        let [a, b] = inner.ends.map(|p| self.nearest(p).1);
        self.radius - inner.radius - a.max(b)
    }

    /// The polygon whose half circles have `chords / 2` sides each.
    fn sides(&self, chords: usize) -> Sides {
        let [a, b] = self.ends;
        let half = chords / 2;
        let along = between(a, b);
        let round = dot(along, along) <= 0.0;
        let axis = if round {
            0.0
        } else {
            det::atan2(along[1], along[0])
        };
        let corner = |centre: [f64; 2], i: usize| {
            let turn = (PI * i as f64).mul_add(1.0 / half as f64, axis - PI / 2.0);
            [
                self.radius.mul_add(det::cos(turn), centre[0]),
                self.radius.mul_add(det::sin(turn), centre[1]),
            ]
        };
        if round {
            let corners = (0..2 * half).map(|i| corner(a, i)).collect();
            return (corners, vec![Some(a); 2 * half]);
        }
        let first = (0..=half).map(|i| corner(b, i));
        let second = (0..=half).map(|i| corner(a, half + i));
        let mut arcs = vec![Some(b); half];
        arcs.push(None);
        arcs.extend(vec![Some(a); half]);
        arcs.push(None);
        (first.chain(second).collect(), arcs)
    }
}

/// The admitted geometry.
struct Layout {
    shapes: Vec<Capsule>,
    /// The part directly around each part.
    parent: Vec<Option<usize>>,
    /// Sides of each part's circle in the first mesh.
    chords: Vec<usize>,
    /// The two sides of the section.
    extent: [f64; 2],
    depth_m: f64,
}

impl Layout {
    fn new(problem: &SectionProblem, controls: &SectionControls) -> Result<Self, SectionError> {
        let parts = &problem.parts;
        if parts.is_empty() || parts.len() > MAX_SECTION_PARTS {
            return Err(invalid("a section holds from 1 to 128 parts"));
        }
        if !positive(problem.depth_m) || !positive(problem.margin_m) {
            return Err(invalid("the depth and the margin must be positive"));
        }
        let names: BTreeSet<_> = parts.iter().map(|part| &part.name).collect();
        if names.len() != parts.len() {
            return Err(invalid("two parts have the same name"));
        }
        let shapes = parts
            .iter()
            .map(|part| part.shape.capsule())
            .collect::<Result<Vec<_>, _>>()?;

        // The nearest curve to each part's, which decides how fine its polygon is.
        let mut closest = Vec::with_capacity(parts.len());
        for (part, shape) in parts.iter().zip(&shapes) {
            let heights = shape.ends.map(|end| end[1]);
            let below = heights[0].min(heights[1]) - shape.radius;
            let above = problem.depth_m - heights[0].max(heights[1]) - shape.radius;
            if below <= 0.0 || above <= 0.0 {
                let part = part.name.clone();
                return Err(SectionError::OutsideLayer { part });
            }
            closest.push((below.min(above), None));
        }
        let mut parent: Vec<Option<usize>> = vec![None; parts.len()];
        for j in 1..parts.len() {
            for i in 0..j {
                let (first, second) = (&shapes[i], &shapes[j]);
                let (holds, held) = (first.around(second), second.around(first));
                let gap = first.beside(second).max(holds).max(held);
                if gap <= 0.0 {
                    return Err(too_close(problem, i, j, gap));
                }
                for (one, other) in [(i, j), (j, i)] {
                    if gap < closest[one].0 {
                        closest[one] = (gap, Some(other));
                    }
                }
                let (inner, outer) = match (holds > 0.0, held > 0.0) {
                    (true, _) => (j, i),
                    (_, true) => (i, j),
                    _ => continue,
                };
                let area = |k: usize| parts[k].shape.area_m2();
                if parent[inner].is_none_or(|p| area(outer) < area(p)) {
                    parent[inner] = Some(outer);
                }
            }
        }

        // A polygon lies inside its circle by at most a quarter of the room there.
        let mut chords = Vec::with_capacity(parts.len());
        for (i, (shape, (gap, other))) in shapes.iter().zip(closest).enumerate() {
            let depth = gap / (4.0 * shape.radius);
            let needed = if depth < 1.0 {
                PI / det::acos(1.0 - depth)
            } else {
                0.0
            };
            if needed > MAX_SECTION_CHORDS as f64 {
                let Some(j) = other else {
                    let part = parts[i].name.clone();
                    return Err(SectionError::OutsideLayer { part });
                };
                return Err(too_close(problem, i, j, gap));
            }
            let sides = controls.chords.max(needed.ceil() as usize);
            chords.push(sides + sides % 2);
        }
        let reach = |sign: f64| {
            shapes
                .iter()
                .flat_map(|s| s.ends.map(|end| sign.mul_add(end[0], s.radius)))
                .fold(f64::NEG_INFINITY, f64::max)
        };
        let extent = [
            -(reach(-1.0) + problem.margin_m),
            reach(1.0) + problem.margin_m,
        ];
        Ok(Self {
            shapes,
            parent,
            chords,
            extent,
            depth_m: problem.depth_m,
        })
    }

    fn inside(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.shapes.len()).filter(move |&k| self.parent[k] == Some(i))
    }

    /// The length of one side of a part's arcs.
    fn chord_m(&self, i: usize) -> f64 {
        2.0 * self.shapes[i].radius * det::sin(PI / self.chords[i] as f64)
    }

    /// A point of a part that lies in none of the parts inside it: halfway from
    /// its edge to the nearest of them, where that is farthest.
    fn seed(&self, i: usize) -> [f64; 2] {
        let shape = &self.shapes[i];
        let mut best = (0.0, shape.ends[0]);
        for p in shape.sides(self.chords[i]).0 {
            let room = self
                .inside(i)
                .map(|k| self.shapes[k].outside(p))
                .fold(2.0 * shape.radius, f64::min);
            if room > best.0 {
                let (q, distance) = shape.nearest(p);
                let inward = room / (2.0 * distance);
                let to = between(p, q);
                best = (room, [0, 1].map(|k| to[k].mul_add(inward, p[k])));
            }
        }
        best.1
    }

    fn mesh(&self, budget: PlanarBudget, cx: &Cx<'_>) -> Result<RegionMesh, SectionError> {
        let [left, right] = self.extent;
        let depth = self.depth_m;
        let rectangle = [[left, 0.0], [right, 0.0], [right, depth], [left, depth]];
        let polygons: Vec<_> = self
            .shapes
            .iter()
            .zip(&self.chords)
            .map(|(shape, &chords)| shape.sides(chords).0)
            .collect();
        let edges: Vec<_> = (0..self.shapes.len()).map(|i| self.chord_m(i)).collect();
        let size = |p: [f64; 2]| {
            self.shapes
                .iter()
                .zip(&edges)
                .map(|(shape, edge)| GROWTH.mul_add(shape.outside(p).abs(), 1.05 * edge))
                .fold(f64::INFINITY, f64::min)
        };
        // No part reaches a corner of the layer.
        let nearest = (0..self.shapes.len())
            .map(|i| self.shapes[i].outside([left, 0.0]))
            .fold(depth, f64::min);
        let corner = [left + nearest / 4.0, nearest / 4.0];
        let mut seeds = vec![RegionSeed {
            label: LAYER,
            point: corner,
        }];
        seeds.extend((0..self.shapes.len()).map(|i| RegionSeed {
            label: label(i),
            point: self.seed(i),
        }));
        let spec = RegionOutline {
            outline: PlanarOutline {
                outer: Loop::Polyline(&rectangle),
                holes: Vec::new(),
            },
            interfaces: polygons
                .iter()
                .map(|p| Interface::Closed(Loop::Polyline(p)))
                .collect(),
            seeds,
        };
        let options = PlanarOptions {
            maximum_edge_m: depth / 3.0,
            minimum_angle_deg: MINIMUM_ANGLE_DEG,
            size_field: Some(&size),
            budget,
        };
        Ok(mesh_regions(&spec, &options, GRID_M, cx)?)
    }

    /// The mesh with half the edge length and its new vertices on the curves.
    fn halve(
        &self,
        mesh: &RegionMesh,
        budget: PlanarBudget,
        cx: &Cx<'_>,
    ) -> Result<RegionMesh, SectionError> {
        let arcs: Vec<_> = self
            .shapes
            .iter()
            .zip(&self.chords)
            .map(|(shape, &chords)| shape.sides(chords).1)
            .collect();
        let onto = |on: CurveSegment, p: [f64; 2]| {
            let PlanarCurve::Interface(i) = on.curve else {
                return None;
            };
            let centre = arcs[i][on.segment]?;
            let from = between(centre, p);
            let scale = self.shapes[i].radius / det::sqrt(dot(from, from));
            Some([0, 1].map(|k| from[k].mul_add(scale, centre[k])))
        };
        Ok(mesh.refine(Some(&onto), budget, cx)?)
    }
}

fn label(part: usize) -> u32 {
    // At most `MAX_SECTION_PARTS`.
    part as u32 + 1
}

fn too_close(problem: &SectionProblem, i: usize, j: usize, gap_m: f64) -> SectionError {
    let [first, second] = [i, j].map(|k| problem.parts[k].name.clone());
    SectionError::TooClose {
        first,
        second,
        gap_m,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Wall {
    Lower,
    Upper,
    Closed,
}

impl Wall {
    const ALL: [Self; 3] = [Self::Lower, Self::Upper, Self::Closed];

    const fn name(self) -> &'static str {
        match self {
            Self::Lower => "lower face",
            Self::Upper => "upper face",
            Self::Closed => "ends and sides",
        }
    }

    /// The wall a face of the extruded section lies on.
    fn of(layer: &ExtrudedLayer, vertices: [u32; 3]) -> Option<Self> {
        match layer.face(vertices)? {
            LayerFace::Start | LayerFace::End => Some(Self::Closed),
            LayerFace::Side(CurveSegment {
                curve: PlanarCurve::Outer,
                segment,
            }) => Some(match segment {
                0 => Self::Lower,
                2 => Self::Upper,
                _ => Self::Closed,
            }),
            LayerFace::Side(_) => None,
        }
    }
}

/// One mesh of the ladder, ready to be solved.
struct Rung {
    solid: ConductionMesh,
    boundary: ThermalBoundary,
    materials: ElementMaterials,
    region_of_tet: Vec<u32>,
    /// The tetrahedra of each part.
    elements: Vec<Vec<usize>>,
    /// The area of each part.
    area_m2: Vec<f64>,
    size: SectionMesh,
}

impl Rung {
    fn new(
        problem: &SectionProblem,
        mesh: &RegionMesh,
        thickness_m: f64,
        cx: &Cx<'_>,
    ) -> Result<Self, SectionError> {
        let layer = mesh.extrude(thickness_m, cx)?;
        let solid = ConductionMesh::new(layer.complex.clone(), layer.positions.clone())?;
        // A face on no wall would be left without a condition, which `finish` refuses.
        let mut builder = ThermalBoundaryBuilder::new(&solid);
        for wall in Wall::ALL {
            let film = match wall {
                Wall::Lower => Some(problem.lower),
                Wall::Upper => Some(problem.upper),
                Wall::Closed => None,
            };
            let condition = match film.filter(|film| film.coefficient_w_m2_k > 0.0) {
                Some(film) => ThermalBc::robin(film.coefficient_w_m2_k, film.ambient_k)?,
                None => ThermalBc::adiabatic(),
            };
            let on =
                |face: &fs_conduction::BoundaryFace| Wall::of(&layer, face.vertices) == Some(wall);
            builder = builder.region(wall.name(), on, condition)?;
        }
        let boundary = builder.finish()?;

        let count = problem.parts.len();
        let tables = core::iter::once(&problem.insulation)
            .chain(problem.parts.iter().map(|part| &part.conductivity));
        let table = MaterialTable::new(
            (0..)
                .map(MaterialId)
                .zip(tables.map(|table| ConductivityModel::isotropic(table.clone()))),
        )?;
        let of_label = (LAYER..=label(count - 1))
            .map(|l| (l, MaterialId(l)))
            .collect();
        let materials = ElementMaterials::from_region_ids(table, &layer.region_of_tet, &of_label)?;
        Ok(Self {
            solid,
            boundary,
            materials,
            elements: (0..count).map(|i| layer.elements(label(i))).collect(),
            area_m2: (0..count).map(|i| mesh.region_area_m2(label(i))).collect(),
            region_of_tet: layer.region_of_tet,
            size: SectionMesh {
                vertices: mesh.mesh.vertices.len(),
                triangles: mesh.mesh.triangles.len(),
                minimum_angle_deg: mesh.mesh.receipt.minimum_angle_deg,
            },
        })
    }

    /// The mean and the hottest vertex of a part.
    fn temperature(&self, part: usize, temperature: &[f64]) -> (f64, f64) {
        let (mut sum, mut volume, mut hottest) = (0.0, 0.0, f64::NEG_INFINITY);
        for &e in &self.elements[part] {
            let v = self.solid.element_volume(e);
            let corners = self.solid.complex().tets[e].map(|i| temperature[i as usize]);
            sum += v * corners.iter().sum::<f64>() / 4.0;
            volume += v;
            hottest = corners.into_iter().fold(hottest, f64::max);
        }
        (sum / volume, hottest)
    }
}

/// A section with its meshes, ready for any distribution of heat.
pub struct Section {
    problem: SectionProblem,
    fallback: ConductivityModel,
    thickness_m: f64,
    /// Each part's area from its outline, without the parts inside it.
    outline_area_m2: Vec<f64>,
    rungs: Vec<Rung>,
}

impl fmt::Debug for Section {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let meshes: Vec<_> = self.rungs.iter().map(|rung| rung.size).collect();
        f.debug_struct("Section")
            .field("problem", &self.problem)
            .field("meshes", &meshes)
            .finish_non_exhaustive()
    }
}

impl Section {
    /// Admit a section and build its meshes.
    ///
    /// # Errors
    /// Everything in [`SectionError`] but `NoSuchPart` and `DoesNotFit`.
    pub fn new(
        cx: &Cx<'_>,
        problem: &SectionProblem,
        controls: &SectionControls,
    ) -> Result<Self, SectionError> {
        if !(8..=MAX_SECTION_CHORDS).contains(&controls.chords)
            || !(1..=MAX_SECTION_REFINEMENTS).contains(&controls.refinements)
            || controls.max_vertices > MAX_SECTION_VERTICES
        {
            return Err(invalid(
                "a section takes 8 to 256 chords, 1 to 3 refinements and at most 200,000 vertices",
            ));
        }
        let films = [problem.lower, problem.upper];
        let stated = |f: &SectionFace| {
            positive(f.ambient_k) && f.coefficient_w_m2_k.is_finite() && f.coefficient_w_m2_k >= 0.0
        };
        if !films.iter().all(stated) || films.iter().all(|f| f.coefficient_w_m2_k == 0.0) {
            return Err(invalid(
                "a face needs a positive temperature and a coefficient that is not negative, and one face must let heat out",
            ));
        }
        let layout = Layout::new(problem, controls)?;
        let budget = PlanarBudget {
            max_vertices: controls.max_vertices,
            max_triangles: 2 * controls.max_vertices,
            max_refinement_steps: controls.max_vertices,
        };
        // Nothing varies along the cables, so any thickness gives the section's
        // answer to within its mesh error. One like the smallest edges of the
        // parts keeps the equations well scaled.
        let thickness_m = (0..layout.shapes.len())
            .map(|i| layout.chord_m(i))
            .fold(f64::INFINITY, f64::min);
        let area = |i: usize| problem.parts[i].shape.area_m2();
        let outline_area_m2 = (0..problem.parts.len())
            .map(|i| area(i) - layout.inside(i).map(area).sum::<f64>())
            .collect();
        let mut mesh = layout.mesh(budget, cx)?;
        let mut rungs = vec![Rung::new(problem, &mesh, thickness_m, cx)?];
        for _ in 0..controls.refinements {
            mesh = layout.halve(&mesh, budget, cx)?;
            rungs.push(Rung::new(problem, &mesh, thickness_m, cx)?);
        }
        Ok(Self {
            fallback: ConductivityModel::isotropic(problem.insulation.clone()),
            problem: problem.clone(),
            thickness_m,
            outline_area_m2,
            rungs,
        })
    }

    /// The temperatures with this heat, in W/m, in the named parts and none in
    /// the others.
    ///
    /// The heat is laid on the vertices of a mesh, so a little of it enters the
    /// elements around a part. The total is as given.
    ///
    /// # Errors
    /// `NoSuchPart`, `Invalid` for heat that is negative or given twice, and
    /// `Conduction`, also where a conductivity is not stated at a temperature
    /// the solution needs.
    pub fn solve(
        &self,
        cx: &Cx<'_>,
        heat_w_per_m: &[(&str, f64)],
    ) -> Result<SectionReport, SectionError> {
        let parts = &self.problem.parts;
        let mut heat = vec![None; parts.len()];
        for &(name, watts) in heat_w_per_m {
            let Some(i) = parts.iter().position(|part| part.name == name) else {
                let name = name.to_owned();
                return Err(SectionError::NoSuchPart { name });
            };
            if !watts.is_finite() || watts < 0.0 || heat[i].is_some() {
                return Err(invalid(
                    "a part's heat is given once, finite and not negative",
                ));
            }
            heat[i] = Some(watts);
        }
        let heat: Vec<f64> = heat.into_iter().map(Option::unwrap_or_default).collect();

        let films = [self.problem.lower, self.problem.upper];
        let open = films.iter().filter(|film| film.coefficient_w_m2_k > 0.0);
        let start = open.map(|film| film.ambient_k).fold(0.0, f64::max);
        let mut earlier: Vec<f64> = Vec::new();
        let mut report = None;
        for rung in &self.rungs {
            let mut density = BTreeMap::from([(LAYER, 0.0)]);
            density.extend((0..parts.len()).map(|i| (label(i), heat[i] / rung.area_m2[i])));
            let source =
                PowerMap::regional_volumetric_source(&rung.solid, &rung.region_of_tet, &density)?;
            let problem = ConductionProblem {
                mesh: &rung.solid,
                boundary: &rung.boundary,
                material: &self.fallback,
                element_materials: Some(&rung.materials),
                source: &source,
            };
            let answer = solve(cx, problem, config(start))?;
            let found: Vec<_> = (0..parts.len())
                .map(|i| rung.temperature(i, &answer.temperature))
                .collect();
            let through = |wall: Wall| {
                let fluxes = answer.report.robin_fluxes.iter();
                let watts: f64 = fluxes
                    .filter(|flux| flux.region == wall.name())
                    .map(|flux| flux.heat_rate_w)
                    .sum();
                watts / self.thickness_m
            };
            let (lower, upper) = (through(Wall::Lower), through(Wall::Upper));
            if !earlier.is_empty() {
                report = Some(SectionReport {
                    parts: parts
                        .iter()
                        .enumerate()
                        .map(|(i, part)| PartTemperature {
                            name: part.name.clone(),
                            mean_k: found[i].0,
                            hottest_k: found[i].1,
                            mesh_change_k: found[i].0 - earlier[i],
                            heat_w_per_m: heat[i],
                            area_m2: rung.area_m2[i],
                            outline_area_m2: self.outline_area_m2[i],
                        })
                        .collect(),
                    lower_w_per_m: lower,
                    upper_w_per_m: upper,
                    heat_balance_w_per_m: lower + upper - heat.iter().sum::<f64>(),
                    meshes: self.rungs.iter().map(|rung| rung.size).collect(),
                    no_claim: SECTION_NO_CLAIM,
                });
            }
            earlier = found.into_iter().map(|(mean, _)| mean).collect();
        }
        report.ok_or_else(|| invalid("a section needs two meshes"))
    }
}

fn config(start_k: f64) -> SolveConfig {
    SolveConfig {
        nonlinearity: Nonlinearity::FixedPoint {
            relaxation: 1.0,
            max_backtracks: 8,
        },
        stop: StopRule {
            residual_rtol: 1e-10,
            residual_atol: 1e-15,
            step_atol: 0.0,
            max_iterations: 60,
        },
        linear: LinearConfig {
            tolerance: 1e-12,
            max_iterations: 60_000,
            restart: 60,
        },
        initial: InitialGuess::Uniform(start_k),
    }
}

/// A flat cable as NM-B is made: two insulated conductors with a bare one in a
/// separator between them, in one row, and a filler in the rest of the jacket.
#[derive(Debug, Clone, PartialEq)]
pub struct FlatCable {
    /// Its name, which starts the name of every part.
    pub id: String,
    /// The jacket's longer extent, m.
    pub width_m: f64,
    /// Its shorter extent, m.
    pub height_m: f64,
    /// The jacket's thickness, m.
    pub jacket_m: f64,
    /// Diameter of the insulated conductors, m.
    pub conductor_diameter_m: f64,
    /// Thickness of their insulation, m.
    pub insulation_m: f64,
    /// Diameter of the bare conductor, m.
    pub bare_diameter_m: f64,
    /// Thickness of the separator around it, m.
    pub separator_m: f64,
    /// The least room drawn between neighbours, m. Parts that touch in the cable
    /// are drawn this far apart. The room is filler and comes from the coverings,
    /// so the cable is warmer for it where the filler conducts worse than they do.
    pub clearance_m: f64,
    /// The conductors' thermal conductivity.
    pub conductor: ConductivityTable,
    /// The insulation's.
    pub insulation: ConductivityTable,
    /// The separator's.
    pub separator: ConductivityTable,
    /// The jacket's.
    pub jacket: ConductivityTable,
    /// The filler's.
    pub filler: ConductivityTable,
}

impl FlatCable {
    /// The names of the two insulated conductors.
    #[must_use]
    pub fn conductors(&self) -> [String; 2] {
        [1, 2].map(|n| format!("{}:conductor-{n}", self.id))
    }

    /// The parts of this cable at a place in a section: `<id>:jacket`,
    /// `:filler`, `:insulation-1` and `-2`, `:conductor-1` and `-2`,
    /// `:separator` and `:bare`.
    ///
    /// # Errors
    /// `Invalid`, and `DoesNotFit` where a covering would have to lose more than
    /// a quarter of its thickness for the stated clearance.
    pub fn parts(
        &self,
        centre_m: [f64; 2],
        turned_rad: f64,
    ) -> Result<Vec<SectionPart>, SectionError> {
        let sizes = [
            self.width_m,
            self.height_m,
            self.jacket_m,
            self.conductor_diameter_m,
            self.insulation_m,
            self.bare_diameter_m,
            self.separator_m,
            self.clearance_m,
        ];
        if !sizes.into_iter().all(positive) {
            return Err(invalid("every dimension of a flat cable must be positive"));
        }
        let [width, height] =
            [self.width_m, self.height_m].map(|x| (-2.0f64).mul_add(self.jacket_m, x));
        let insulated = 2.0f64.mul_add(self.insulation_m, self.conductor_diameter_m);
        let wrapped = 2.0f64.mul_add(self.separator_m, self.bare_diameter_m);
        let row = [
            (insulated, self.insulation_m),
            (wrapped, self.separator_m),
            (insulated, self.insulation_m),
        ];
        let across = (-2.0f64).mul_add(self.clearance_m, height);
        let along = (-4.0f64).mul_add(self.clearance_m, width);
        let drawn = row.map(|(diameter, _)| diameter.min(across));
        let excess = (drawn.iter().sum::<f64>() - along).max(0.0) / 3.0;
        let drawn = drawn.map(|diameter| diameter - excess);
        let short_m = row
            .iter()
            .zip(drawn)
            .map(|(&(stated, covering), drawn)| {
                MOST_THINNING.mul_add(-covering, (stated - drawn) / 2.0)
            })
            .fold(f64::NEG_INFINITY, f64::max);
        if short_m > 0.0 {
            let cable = self.id.clone();
            return Err(SectionError::DoesNotFit { cable, short_m });
        }

        let gap = (width - drawn.iter().sum::<f64>()) / 4.0;
        let axis = [det::cos(turned_rad), det::sin(turned_rad)];
        let mut edge = -width / 2.0;
        let places = drawn.map(|diameter| {
            let middle = edge + gap + diameter / 2.0;
            edge += gap + diameter;
            [0, 1].map(|k| axis[k].mul_add(middle, centre_m[k]))
        });
        let part =
            |name: &str, shape: SectionShape, conductivity: &ConductivityTable| SectionPart {
                name: format!("{}:{name}", self.id),
                shape,
                conductivity: conductivity.clone(),
            };
        let flat = |width_m: f64, height_m: f64| SectionShape::Flat {
            centre_m,
            width_m,
            height_m,
            turned_rad,
        };
        let round = |place: usize, diameter_m: f64| SectionShape::Round {
            centre_m: places[place],
            diameter_m,
        };
        Ok(vec![
            part("jacket", flat(self.width_m, self.height_m), &self.jacket),
            part("filler", flat(width, height), &self.filler),
            part("insulation-1", round(0, drawn[0]), &self.insulation),
            part(
                "conductor-1",
                round(0, self.conductor_diameter_m),
                &self.conductor,
            ),
            part("insulation-2", round(2, drawn[2]), &self.insulation),
            part(
                "conductor-2",
                round(2, self.conductor_diameter_m),
                &self.conductor,
            ),
            part("separator", round(1, drawn[1]), &self.separator),
            part("bare", round(1, self.bare_diameter_m), &self.conductor),
        ])
    }
}
