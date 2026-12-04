//! Conforming local refinement of piecewise-constant aperture fields.

use super::{Aperture, admit_apertures, bad};
use crate::helmholtz::HelmholtzError;
use crate::panel3d::{MAX_SURFACE_PANELS, SpherePanels};
use fs_exec::CancelGate;
use std::collections::{BTreeMap, BTreeSet};

/// Work and extent of an explicit aperture-support refinement.
#[derive(Clone, Copy, Debug)]
pub struct ApertureRefinement {
    /// Number of passes. Each pass bisects the selected support edges.
    pub levels: u8,
    /// Extra rings of neighboring faces to split on both sides of each edge.
    pub neighbor_layers: u8,
    /// Maximum output panels at any pass, including transition triangles.
    pub maximum_panels: usize,
}

#[derive(Clone, Copy)]
struct Face {
    vertices: [usize; 3],
    source_panel: usize,
}

type Edge = [usize; 2];

fn edge(a: usize, b: usize) -> Edge {
    [a.min(b), a.max(b)]
}

fn edges([a, b, c]: [usize; 3]) -> [Edge; 3] {
    [edge(a, b), edge(b, c), edge(c, a)]
}

fn poll(gate: &CancelGate) -> Result<(), HelmholtzError> {
    if gate.is_requested() {
        return Err(HelmholtzError::Cancelled);
    }
    Ok(())
}

/// Bisect the declared aperture support boundaries on a closed triangle mesh,
/// then transfer every original velocity field to all of its parent panel's
/// children. A support boundary separates zero and nonzero values in one of
/// the selected fields. Triangle midpoints stay on the original facets.
///
/// The resulting surface and shapes can be passed to the existing aperture
/// and radiation solvers. Compare independent global and local resolution
/// axes to estimate discretization error, including original faceting.
///
/// # Errors
/// Missing or nonconforming triangles, invalid fields or selection, an
/// absent support boundary, panel-budget exhaustion, or cancellation.
pub fn refine_aperture_supports(
    surface: &SpherePanels,
    apertures: &[Aperture],
    selected_apertures: &[usize],
    options: ApertureRefinement,
    gate: &CancelGate,
) -> Result<(SpherePanels, Vec<Aperture>), HelmholtzError> {
    refine(
        surface,
        apertures,
        Marking::Supports(selected_apertures),
        options,
        gate,
    )
}

/// Split geometry-selected faces once and transfer the source fields to their children.
pub(crate) fn refine_aperture_faces(
    surface: &SpherePanels,
    apertures: &[Aperture],
    marked: &[bool],
    options: ApertureRefinement,
    gate: &CancelGate,
) -> Result<(SpherePanels, Vec<Aperture>), HelmholtzError> {
    refine(surface, apertures, Marking::Faces(marked), options, gate)
}

#[derive(Clone, Copy)]
enum Marking<'a> {
    Supports(&'a [usize]),
    Faces(&'a [bool]),
}

fn refine(
    surface: &SpherePanels,
    apertures: &[Aperture],
    marking: Marking<'_>,
    options: ApertureRefinement,
    gate: &CancelGate,
) -> Result<(SpherePanels, Vec<Aperture>), HelmholtzError> {
    poll(gate)?;
    let triangles = surface
        .triangles()
        .ok_or(bad("aperture refinement requires retained triangles"))?;
    admit_apertures(surface, apertures)?;
    let valid_marking = match marking {
        Marking::Supports(ports) => !ports.is_empty() && ports.iter().all(|&i| i < apertures.len()),
        Marking::Faces(marked) => options.levels == 1 && marked.len() == triangles.len(),
    };
    if options.levels == 0
        || options.maximum_panels < triangles.len()
        || options.maximum_panels > MAX_SURFACE_PANELS
        || !valid_marking
    {
        return Err(bad("invalid aperture refinement selection or panel budget"));
    }

    let mut positions = Vec::new();
    let mut indexed = BTreeMap::new();
    let mut faces = Vec::with_capacity(triangles.len());
    for (source_panel, triangle) in triangles.iter().enumerate() {
        if source_panel % 256 == 0 {
            poll(gate)?;
        }
        let vertices = triangle.map(|point| {
            let key = point.map(|x| if x == 0.0 { 0 } else { x.to_bits() });
            *indexed.entry(key).or_insert_with(|| {
                let index = positions.len();
                positions.push(point);
                index
            })
        });
        faces.push(Face {
            vertices,
            source_panel,
        });
    }
    drop(indexed);

    for _ in 0..options.levels {
        poll(gate)?;
        let mut edge_faces = BTreeMap::new();
        for (i, face) in faces.iter().enumerate() {
            if i % 256 == 0 {
                poll(gate)?;
            }
            let [a, b, c] = face.vertices;
            for [from, to] in [[a, b], [b, c], [c, a]] {
                let pair = edge_faces.entry(edge(from, to)).or_insert([None, None]);
                let direction = usize::from(from > to);
                if pair[direction].replace(i).is_some() {
                    return Err(bad(
                        "aperture refinement requires consistently oriented manifold edges",
                    ));
                }
            }
        }
        let mut marked = match marking {
            Marking::Supports(_) => vec![false; faces.len()],
            Marking::Faces(selected) => selected.to_vec(),
        };
        for &[first, second] in edge_faces.values() {
            let (Some(i), Some(j)) = (first, second) else {
                return Err(bad("aperture refinement requires a closed mesh"));
            };
            if let Marking::Supports(ports) = marking
                && ports.iter().any(|&port| {
                    let shape = &apertures[port].shape;
                    (shape[faces[i].source_panel] != 0.0) != (shape[faces[j].source_panel] != 0.0)
                })
            {
                marked[i] = true;
                marked[j] = true;
            }
        }
        if !marked.iter().any(|&value| value) {
            return Err(bad(match marking {
                Marking::Supports(_) => "selected apertures have no support boundary",
                Marking::Faces(_) => "no faces selected for refinement",
            }));
        }
        for _ in 0..options.neighbor_layers {
            poll(gate)?;
            let old = marked.clone();
            for &[first, second] in edge_faces.values() {
                let (i, j) = (first.unwrap(), second.unwrap());
                if old[i] || old[j] {
                    marked[i] = true;
                    marked[j] = true;
                }
            }
            if marked == old {
                break;
            }
        }
        drop(edge_faces);
        let split: BTreeSet<_> = faces
            .iter()
            .zip(marked)
            .filter(|(_, marked)| *marked)
            .flat_map(|(face, _)| edges(face.vertices))
            .collect();
        // A face acquires exactly one child for each split edge, with two
        // faces sharing every split edge on this admitted closed surface.
        let count = faces.len() + 2 * split.len();
        if count > options.maximum_panels {
            return Err(HelmholtzError::WorkCap { panels: count });
        }
        let midpoints = split
            .into_iter()
            .map(|[a, b]| {
                let p = positions[a];
                let q = positions[b];
                let index = positions.len();
                positions.push(std::array::from_fn(|i| (p[i] + q[i]) * 0.5));
                ([a, b], index)
            })
            .collect::<BTreeMap<_, _>>();
        let mut refined = Vec::with_capacity(count);
        for (i, face) in faces.into_iter().enumerate() {
            if i % 256 == 0 {
                poll(gate)?;
            }
            split_face(face, &midpoints, &mut refined);
        }
        faces = refined;
    }

    poll(gate)?;
    let refined = SpherePanels::from_triangles(
        faces
            .iter()
            .map(|face| face.vertices.map(|i| positions[i]))
            .collect(),
    )
    .map_err(|_| bad("invalid triangle created by aperture refinement"))?;
    let transferred = apertures
        .iter()
        .map(|port| Aperture {
            shape: faces
                .iter()
                .map(|face| port.shape[face.source_panel])
                .collect(),
            reference_point: port.reference_point,
            normal: port.normal,
        })
        .collect();
    poll(gate)?;
    Ok((refined, transferred))
}

fn split_face(face: Face, points: &BTreeMap<Edge, usize>, out: &mut Vec<Face>) {
    let v = face.vertices;
    let mids = edges(v).map(|e| points.get(&e).copied());
    let mut emit = |vertices| out.push(Face { vertices, ..face });
    match mids {
        [None, None, None] => emit(v),
        [Some(m), Some(n), Some(o)] => {
            emit([v[0], m, o]);
            emit([m, v[1], n]);
            emit([o, n, v[2]]);
            emit([m, n, o]);
        }
        _ => {
            // Rotate the single split edge, or the two adjacent split
            // edges, to the beginning of the face's existing winding.
            let two = mids.iter().flatten().count() == 2;
            let i = if two {
                (mids.iter().position(Option::is_none).unwrap() + 1) % 3
            } else {
                mids.iter().position(Option::is_some).unwrap()
            };
            let [a, b, c] = [v[i], v[(i + 1) % 3], v[(i + 2) % 3]];
            let m = mids[i].unwrap();
            emit([a, m, c]);
            if let Some(n) = mids[(i + 1) % 3] {
                emit([m, n, c]);
                emit([m, b, n]);
            } else {
                emit([m, b, c]);
            }
        }
    }
}
