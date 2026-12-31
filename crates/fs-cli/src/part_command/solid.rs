//! One solid body as two meshes of ten-node tetrahedra, with stiffness and mass, for the questions of what it does when it
//! is held somewhere.
//!
//! `fs-mesh` fills the solid between the facets with points at a chosen distance, the second time [`CLOSER`] times closer, and
//! `fs-solid` assembles the matrices. Both meshes fill the same solid, so what differs between two answers is the error of
//! the mesh.

use std::collections::{BTreeMap, BTreeSet};

use fs_blake3::DomainHasher;
use fs_exec::Cx;
use fs_mesh::{
    RecoveryOptions, RegionId, RegionKind, RegionSpec, UnverifiedPlc, VolumetricPolicy,
    volumetricize,
};
use fs_solid::linear3::tet10::{QuadraticTetProblem, TET10_EDGES, TetQuadrature, promote_p1_to_p2};
use fs_solid::linear3::{
    TetAssemblyBudget, TetElasticAssembly, TetElasticMaterial, TetMaterialField,
};
use fs_sparse::{DirectOrdering, SymbolicLdlt};

/// About as many corners as the coarser mesh gets, beside those of the facets.
pub(super) const POINTS: f64 = 500.0;
/// How many times closer the points of the finer mesh lie.
const CLOSER: f64 = 1.5;
/// Multiplications in one factorization, at most. There are about ten of them in an answer.
const MOST_WORK: u64 = 200_000_000_000;
/// Nodes of a mesh, at most: about as many as the largest meshes within [`MOST_WORK`] have. That work is only known once
/// the matrices stand, and those of a much larger mesh would fill the memory first.
const MOST_NODES: usize = 100_000;

/// A closed surface [m]: its facets face out of what it encloses, and `inside` lies in there.
pub(super) struct Shell {
    pub(super) facets: Vec<[u32; 3]>,
    pub(super) inside: [f64; 3],
}

/// One solid body [m].
pub(super) struct Body {
    pub(super) corners: Vec<[f64; 3]>,
    /// `inside` lies in the material, not in a cavity.
    pub(super) outer: Shell,
    pub(super) cavities: Vec<Shell>,
    pub(super) volume: f64,
    /// Of the outer surface and of the cavities.
    pub(super) area: f64,
}

/// An even material, the same in every direction [SI].
#[derive(Debug, Clone, Copy)]
pub(super) struct Material {
    pub(super) density: f64,
    pub(super) modulus: f64,
    pub(super) poisson: f64,
}

/// The flat faces in the plane where the coordinate `axis` is `at` [m].
#[derive(Debug, Clone, Copy)]
pub(super) struct Side {
    pub(super) axis: usize,
    pub(super) at: f64,
}

/// Why there is no answer, and what to do instead.
#[derive(Debug)]
pub(super) struct Why {
    pub(super) what: String,
    pub(super) fix: &'static str,
}

pub(super) fn why(what: impl std::fmt::Display, fix: &'static str) -> Why {
    let what = what.to_string();
    Why { what, fix }
}

/// The solid between the facets, ready to be computed with [SI].
pub(super) struct Model {
    pub(super) nodes: Vec<[f64; 3]>,
    pub(super) tets: Vec<[usize; 10]>,
    /// The surface: three corners of each facet, then the nodes half way between the first and the second, the second and
    /// the third, and the third and the first.
    skin: Vec<[usize; 6]>,
    /// The mass that moves with each node when all of the part moves alike [kg].
    pub(super) carries: Vec<f64>,
    /// The nodes that do not move.
    pub(super) still: Vec<usize>,
    pub(super) assembly: TetElasticAssembly,
    /// For a factorization of the stiffness.
    pub(super) plan: SymbolicLdlt,
    grain: f64,
}

/// The same solid twice.
pub(super) struct Meshes {
    pub(super) coarse: Model,
    pub(super) fine: Model,
    /// Between the points of the coarser and the finer mesh [m].
    pub(super) apart: [f64; 2],
}

/// The tolerance for a point on a plane: well above the rounding of an STL file, well below any feature.
fn grain(corners: &[[f64; 3]]) -> f64 {
    let far = corners
        .iter()
        .flatten()
        .fold(0.0, |far: f64, x| far.max(x.abs()));
    1e-6 * extent(corners) + 2.4e-7 * far
}

/// The longest side of the box around the part.
pub(super) fn extent(corners: &[[f64; 3]]) -> f64 {
    let side = |axis: usize| {
        let along = corners.iter().map(|p| p[axis]);
        let (low, high) = along.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), x| {
            (low.min(x), high.max(x))
        });
        high - low
    };
    side(0).max(side(1)).max(side(2))
}

fn area([a, b, c]: [[f64; 3]; 3]) -> f64 {
    let (u, v) = (
        [0, 1, 2].map(|k| b[k] - a[k]),
        [0, 1, 2].map(|k| c[k] - a[k]),
    );
    let across = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    0.5 * across.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Facets with their three corners on one line, as CAD programs write them where a corner of one face lies on an edge of the
/// next, have no area, and no tetrahedron can stand on them. Each and the facet across its longest side become the two facets
/// that meet at its middle corner. The surface stays where it is.
pub(super) fn with_area(facets: &mut [[u32; 3]], corners: &[[f64; 3]]) {
    // The facet to the left of each side.
    let mut beside: BTreeMap<[u32; 2], usize> = BTreeMap::new();
    for (n, &[a, b, c]) in facets.iter().enumerate() {
        beside.extend([[a, b], [b, c], [c, a]].map(|side| (side, n)));
    }
    // The place of the middle corner of a facet without area.
    let middle = |facet: [u32; 3]| {
        let at = facet.map(|corner| corners[corner as usize]);
        let across = |k: usize| {
            let (p, q) = (at[(k + 1) % 3], at[(k + 2) % 3]);
            (0..3).map(|axis| (p[axis] - q[axis]).powi(2)).sum::<f64>()
        };
        let middle = (0..3).max_by(|a, b| across(*a).total_cmp(&across(*b)))?;
        (2.0 * area(at) <= 1e-9 * across(middle)).then_some(middle)
    };
    let mut next: Vec<usize> = (0..facets.len()).collect();
    let mut turns = facets.len();
    while let Some(n) = next.pop() {
        let Some(k) = middle(facets[n]) else {
            continue;
        };
        let [b, c, a] = [0, 1, 2].map(|i| facets[n][(k + i) % 3]);
        let Some(&other) = beside.get(&[a, c]) else {
            continue;
        };
        let far = facets[other].into_iter().find(|v| *v != a && *v != c);
        let Some(d) = far.filter(|d| *d != b && !beside.contains_key(&[b, *d])) else {
            continue;
        };
        if turns == 0 {
            break;
        }
        turns -= 1;
        beside.remove(&[a, c]);
        beside.remove(&[c, a]);
        (facets[n], facets[other]) = ([a, b, d], [b, c, d]);
        beside.extend([([b, d], n), ([d, a], n)]);
        beside.extend([[b, c], [c, d], [d, b]].map(|side| (side, other)));
        next.extend([n, other]);
    }
}

impl Body {
    /// How much of its surface lies in the plane of `side` [m^2].
    pub(super) fn on(&self, side: Side) -> f64 {
        let grain = grain(&self.corners);
        std::iter::once(&self.outer)
            .chain(&self.cavities)
            .flat_map(|shell| &shell.facets)
            .map(|facet| facet.map(|corner| self.corners[corner as usize]))
            .filter(|at| at.iter().all(|p| (p[side.axis] - side.at).abs() <= grain))
            .map(area)
            .sum()
    }

    /// How far apart `points` points lie that cover the surface and fill the body evenly.
    fn spacing(&self, points: f64) -> f64 {
        let count = |h: f64| self.area / (0.866 * h * h) + 1.3 * self.volume / (h * h * h);
        let (mut close, mut far) = (0.0, 2.0 * self.area.sqrt());
        for _ in 0..60 {
            let middle = 0.5 * (close + far);
            if count(middle) > points {
                close = middle;
            } else {
                far = middle;
            }
        }
        far
    }
}

impl Model {
    /// The facets of the mesh that lie in a plane.
    pub(super) fn facets_on(&self, side: Side) -> impl Iterator<Item = [usize; 6]> + '_ {
        facets_on(&self.nodes, &self.skin, self.grain, side)
    }

    /// The area of a facet [m^2].
    pub(super) fn area(&self, facet: [usize; 6]) -> f64 {
        area([0, 1, 2].map(|corner| self.nodes[facet[corner]]))
    }
}

fn facets_on<'a>(
    nodes: &'a [[f64; 3]],
    skin: &'a [[usize; 6]],
    grain: f64,
    side: Side,
) -> impl Iterator<Item = [usize; 6]> + 'a {
    let lies = move |node: &usize| (nodes[*node][side.axis] - side.at).abs() <= grain;
    skin.iter()
        .filter(move |facet| facet[..3].iter().all(lies))
        .copied()
}

/// The mesh of `body` whose points lie about `apart` apart.
fn mesh(
    body: &Body,
    material: &Material,
    held: &[Side],
    apart: f64,
    cx: &Cx<'_>,
) -> Result<Model, Why> {
    const REPAIR: &str =
        "export the part again as one solid body, with a somewhat coarser or finer tolerance";
    let region = |id: usize, kind: RegionKind, shell: &Shell| RegionSpec {
        id: RegionId(id as u32),
        kind,
        seed: shell.inside,
        triangles: shell.facets.clone(),
    };
    let mut regions = vec![region(1, RegionKind::Solid, &body.outer)];
    for (index, cavity) in body.cavities.iter().enumerate() {
        regions.push(region(index + 2, RegionKind::Cavity, cavity));
    }
    let policy = VolumetricPolicy {
        length_unit: "m".to_owned(),
        recovery: RecoveryOptions {
            max_steiner: 100_000,
            ..RecoveryOptions::default()
        },
        max_vertices: body.corners.len(),
        max_tets: 1_000_000,
        refinement: None,
    };
    let solid = UnverifiedPlc::new(body.corners.clone(), regions).with_points_apart(apart);
    let meshed = volumetricize(solid, policy, cx).map_err(|error| {
        let what = format!("the solid between its facets could not be meshed: {error}");
        why(what, REPAIR)
    })?;
    let labeled = meshed.labeled();
    let corners = labeled.positions();
    // Only the corners that a tetrahedron uses, in the order of their first use.
    let mut number = vec![usize::MAX; corners.len()];
    let mut own = Vec::new();
    let mut tets = Vec::with_capacity(labeled.tets().len());
    for tet in labeled.tets() {
        tets.push(tet.map(|corner| {
            let slot = &mut number[corner as usize];
            if *slot == usize::MAX {
                *slot = own.len();
                own.push(corners[corner as usize]);
            }
            *slot
        }));
    }
    let refused = |error: &dyn std::fmt::Display| {
        why(format!("its mesh cannot be computed with: {error}"), REPAIR)
    };
    let (nodes, tets) = promote_p1_to_p2(&own, &tets, None, cx).map_err(|error| refused(&error))?;
    let too_large = || {
        let facets = body.outer.facets.len();
        let facets = facets + body.cavities.iter().map(|c| c.facets.len()).sum::<usize>();
        why(
            format!(
                "its {facets} facets need a mesh of {} nodes, which is more than this command computes with",
                nodes.len()
            ),
            "export the part with fewer facets, without small fillets, threads and lettering",
        )
    };
    if nodes.len() > MOST_NODES {
        return Err(too_large());
    }

    let mut halfway = BTreeMap::new();
    for tet in &tets {
        for (edge, [a, b]) in TET10_EDGES.into_iter().enumerate() {
            halfway.insert((tet[a].min(tet[b]), tet[a].max(tet[b])), tet[4 + edge]);
        }
    }
    let mut skin = Vec::with_capacity(labeled.source_faces().len());
    for (face, _) in labeled.source_faces() {
        let [a, b, c] = face.map(|corner| number[corner as usize]);
        let middle = |a: usize, b: usize| halfway.get(&(a.min(b), a.max(b))).copied();
        let (Some(ab), Some(bc), Some(ca)) = (middle(a, b), middle(b, c), middle(c, a)) else {
            return Err(refused(&"a facet of it belongs to no tetrahedron"));
        };
        skin.push([a, b, c, ab, bc, ca]);
    }
    let grain = grain(&body.corners);
    let still: BTreeSet<usize> = held
        .iter()
        .flat_map(|side| facets_on(&nodes, &skin, grain, *side))
        .flatten()
        .collect();
    let still: Vec<usize> = still.into_iter().collect();
    let fixed: Vec<usize> = still
        .iter()
        .flat_map(|node| 3 * node..3 * node + 3)
        .collect();

    let mut identity = DomainHasher::new("org.frankensim.part.material.v1");
    for value in [material.density, material.modulus, material.poisson] {
        identity.update(&value.to_bits().to_le_bytes());
    }
    let state = TetElasticMaterial::try_new(
        material.density,
        material.modulus,
        material.poisson,
        identity.finalize().0,
    );
    let state = state.map_err(|error| {
        let fix = "give the stiffness itself, such as `--young \"70 GPa\" --poisson 0.33`";
        why(error, fix)
    })?;
    let assembly = QuadraticTetProblem {
        nodes_m: &nodes,
        elements: &tets,
        materials: TetMaterialField::Uniform(&state),
        fixed_dofs: &fixed,
        budget: TetAssemblyBudget::standard(),
        // Straight edges: these integrate stiffness and mass exactly.
        quadrature: TetQuadrature {
            stiffness_points_per_dir: 3,
            mass_points_per_dir: 4,
        },
    }
    .assemble(cx)
    .map_err(|error| refused(&error))?;
    let plan = SymbolicLdlt::analyze(&assembly.stiffness, DirectOrdering::Amd)
        .map_err(|error| refused(&error))?;
    if plan.estimated_flops() > MOST_WORK {
        return Err(too_large());
    }
    // Over a tetrahedron with straight edges the shape function of a corner integrates to -V / 20, of an edge to V / 5.
    let mut carries = vec![0.0; nodes.len()];
    for (tet, volume) in tets.iter().zip(&assembly.element_volumes_m3) {
        for (place, node) in tet.iter().enumerate() {
            let share = if place < 4 { -0.05 } else { 0.2 };
            carries[*node] += share * material.density * volume;
        }
    }
    Ok(Model {
        nodes,
        tets,
        skin,
        carries,
        still,
        assembly,
        plan,
        grain,
    })
}

impl Meshes {
    /// Two meshes of `body` with the faces on `held` kept still. The coarser one has about `points` corners beside those of
    /// the facets.
    pub(super) fn new(
        body: &Body,
        material: &Material,
        held: &[Side],
        points: f64,
        cx: &Cx<'_>,
    ) -> Result<Self, Why> {
        let first = body.spacing(points);
        let mut meshes = Self {
            coarse: mesh(body, material, held, first, cx)?,
            fine: mesh(body, material, held, first / CLOSER, cx)?,
            apart: [first, first / CLOSER],
        };
        for _ in 0..2 {
            let closer = meshes.apart[1] / CLOSER;
            if !meshes.alike() {
                break;
            }
            let Ok(finer) = mesh(body, material, held, closer, cx) else {
                break;
            };
            meshes.fine = finer;
            meshes.apart[1] = closer;
        }
        Ok(meshes)
    }

    /// The facets are smaller than the distances asked for, so the two meshes hardly differ and say nothing about the error.
    pub(super) fn alike(&self) -> bool {
        2 * self.fine.tets.len() < 3 * self.coarse.tets.len()
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::kitchen_appliance::with_cx;

    /// G0: a cube whose top has one more corner half way along an edge, cut so that three corners of a facet lie on one line.
    /// The mesher refuses it. Turned, it is meshed and holds the same volume.
    #[test]
    fn a_facet_without_area_is_turned_and_the_part_can_be_held() {
        let mut cube = bar([0.01, 0.01, 0.01]);
        // Corner 8 lies half way between 4 and 5, both on the top.
        cube.corners.push([0.005, 0.0, 0.01]);
        let split = |facets: &mut Vec<[u32; 3]>| {
            let front = facets
                .iter()
                .position(|facet| facet.contains(&4) && facet.contains(&5) && facet.contains(&0))
                .unwrap();
            // The front face gets the corner. The top gets it only as a facet without area.
            let [a, b, c] = facets[front];
            let third = [a, b, c].into_iter().find(|v| *v != 4 && *v != 5).unwrap();
            assert_eq!((third, facets[front]), (0, [0, 5, 4]));
            facets[front] = [0, 5, 8];
            facets.extend([[0, 8, 4], [4, 8, 5]]);
        };
        split(&mut cube.outer.facets);
        let refused = with_cx(1, |cx| mesh(&cube, &STEEL, &[], 0.005, cx)).err();
        assert!(refused.unwrap().what.contains("zero area"));
        with_area(&mut cube.outer.facets, &cube.corners);
        assert_eq!(cube.outer.facets.len(), 14);
        let areas = cube.outer.facets.iter().map(|facet| {
            let at = facet.map(|corner| cube.corners[corner as usize]);
            area(at)
        });
        let (least, whole) = areas.fold((f64::INFINITY, 0.0), |(least, whole), area| {
            (area.min(least), whole + area)
        });
        assert!(
            least > 1e-6 && (whole - 6e-4).abs() < 1e-15,
            "{least} {whole}"
        );
        let model = with_cx(1, |cx| mesh(&cube, &STEEL, &[], 0.005, cx)).unwrap();
        let weighs: f64 = model.carries.iter().sum();
        assert!((weighs / (7800.0 * 1e-6) - 1.0).abs() < 1e-9, "{weighs}");
    }

    pub(in crate::part_command) const STEEL: Material = Material {
        density: 7800.0,
        modulus: 200e9,
        poisson: 0.0,
    };

    /// A box from the origin, as twelve facets.
    pub(in crate::part_command) fn bar([x, y, z]: [f64; 3]) -> Body {
        let corners = (0..8).map(|k| {
            let at = |bit: usize, size: f64| if k & bit == 0 { 0.0 } else { size };
            [at(1, x), at(2, y), at(4, z)]
        });
        let sides = [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ];
        let facets = sides
            .iter()
            .flat_map(|[a, b, c, d]| [[*a, *b, *c], [*a, *c, *d]]);
        Body {
            corners: corners.collect(),
            outer: Shell {
                facets: facets.collect(),
                inside: [0.41 * x, 0.37 * y, 0.52 * z],
            },
            cavities: Vec::new(),
            volume: x * y * z,
            area: 2.0 * (x * y + y * z + z * x),
        }
    }

    /// The meshes most tests ask for: small enough for a build without optimization.
    pub(in crate::part_command) fn meshes(
        body: &Body,
        material: &Material,
        held: &[Side],
    ) -> Meshes {
        meshes_of(body, material, held, 60.0)
    }

    pub(in crate::part_command) fn meshes_of(
        body: &Body,
        material: &Material,
        held: &[Side],
        points: f64,
    ) -> Meshes {
        let meshes = with_cx(3_137, |cx| Meshes::new(body, material, held, points, cx));
        let meshes = meshes.unwrap_or_else(|why| panic!("{}", why.what));
        assert!(!meshes.alike());
        meshes
    }

    #[test]
    fn the_surface_and_the_weight_of_a_mesh_are_those_of_the_body() {
        let body = bar([0.03, 0.01, 0.006]);
        let foot = Side { axis: 2, at: 0.0 };
        let meshes = meshes(&body, &STEEL, &[foot]);
        for mesh in [&meshes.coarse, &meshes.fine] {
            for (axis, at, whole) in [(2, 0.0, 3e-4), (2, 0.006, 3e-4), (0, 0.03, 6e-5)] {
                let side = Side { axis, at };
                let found: f64 = mesh.facets_on(side).map(|facet| mesh.area(facet)).sum();
                assert!((found / whole - 1.0).abs() < 1e-9, "{side:?}: {found}");
                assert!((body.on(side) / whole - 1.0).abs() < 1e-9, "{side:?}");
            }
            let weight: f64 = mesh.carries.iter().sum();
            assert!((weight / (7800.0 * 1.8e-6) - 1.0).abs() < 1e-9, "{weight}");
            assert!(mesh.still.iter().all(|node| mesh.nodes[*node][2] == 0.0));
        }
        assert_eq!(body.on(Side { axis: 2, at: 0.003 }), 0.0);
    }
}
