//! Integration tests for `fs_rep_mesh::decompose_closed_shells` (`frankensim-a1etx`).

use fs_geom::Point3;
use fs_rep_mesh::{
    NonManifoldEdgeReason, Soup, decompose_closed_shells, shapes::cube, signed_enclosed_volume,
};
use std::collections::BTreeMap;

fn unit_cube() -> Soup {
    cube(Point3::new(0.5, 0.5, 0.5), 0.5)
}

fn translate(soup: &Soup, dx: f64, dy: f64, dz: f64) -> Soup {
    Soup {
        positions: soup
            .positions
            .iter()
            .map(|p| Point3::new(p.x + dx, p.y + dy, p.z + dz))
            .collect(),
        triangles: soup.triangles.clone(),
    }
}

fn merge_welded(soups: &[Soup]) -> Soup {
    let mut index: BTreeMap<[u64; 3], u32> = BTreeMap::new();
    let mut positions = Vec::new();
    let mut triangles = Vec::new();
    for s in soups {
        for &tri in &s.triangles {
            let mut mapped = [0u32; 3];
            for (slot, &v) in mapped.iter_mut().zip(&tri) {
                let p = s.positions[v as usize];
                let key = [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()];
                *slot = *index.entry(key).or_insert_with(|| {
                    positions.push(p);
                    u32::try_from(positions.len() - 1).unwrap()
                });
            }
            triangles.push(mapped);
        }
    }
    Soup {
        positions,
        triangles,
    }
}

#[test]
fn single_disjoint_face_edge_and_vertex_touching_cubes_decompose_cleanly() {
    let a = unit_cube();
    let one = decompose_closed_shells(&a).expect("single cube");
    assert_eq!(one.shells.len(), 1);
    assert_eq!(one.split_edges, 0);
    assert!(
        (signed_enclosed_volume(&one.shells[0].positions, &one.shells[0].triangles) - 1.0).abs()
            < 1e-12
    );

    // Two disjoint cubes with the second initially inverted.
    let mut b_disjoint = translate(&unit_cube(), 3.0, 0.0, 0.0);
    for tri in &mut b_disjoint.triangles {
        tri.swap(1, 2);
    }
    let two =
        decompose_closed_shells(&merge_welded(&[a.clone(), b_disjoint])).expect("disjoint cubes");
    assert_eq!(two.shells.len(), 2);
    assert_eq!(two.split_edges, 0);
    for sh in &two.shells {
        assert!((signed_enclosed_volume(&sh.positions, &sh.triangles) - 1.0).abs() < 1e-12);
    }

    // Face-touching cubes (opposite-winding shared wall + 4-facet perimeter edges).
    let face_touch = merge_welded(&[a.clone(), translate(&unit_cube(), 1.0, 0.0, 0.0)]);
    let res_face = decompose_closed_shells(&face_touch).expect("face-touching cubes");
    assert_eq!(res_face.shells.len(), 2);
    assert!(res_face.split_edges >= 4);
    for sh in &res_face.shells {
        assert!((signed_enclosed_volume(&sh.positions, &sh.triangles) - 1.0).abs() < 1e-12);
    }

    // Edge-touching cubes (single 4-facet edge).
    let edge_touch = merge_welded(&[a.clone(), translate(&unit_cube(), 1.0, 1.0, 0.0)]);
    let res_edge = decompose_closed_shells(&edge_touch).expect("edge-touching cubes");
    assert_eq!(res_edge.shells.len(), 2);
    assert_eq!(res_edge.split_edges, 1);
    for sh in &res_edge.shells {
        assert!((signed_enclosed_volume(&sh.positions, &sh.triangles) - 1.0).abs() < 1e-12);
    }

    // Vertex-touching cubes (shared corner vertex).
    let vert_touch = merge_welded(&[a, translate(&unit_cube(), 1.0, 1.0, 1.0)]);
    let res_vert = decompose_closed_shells(&vert_touch).expect("vertex-touching cubes");
    assert_eq!(res_vert.shells.len(), 2);
    assert_eq!(res_vert.split_edges, 0);
    for sh in &res_vert.shells {
        assert!((signed_enclosed_volume(&sh.positions, &sh.triangles) - 1.0).abs() < 1e-12);
    }
}

#[test]
fn open_t_junction_and_inverted_touching_cubes_refuse_with_positions() {
    let mut open = unit_cube();
    open.triangles.pop();
    let err = decompose_closed_shells(&open).expect_err("open cube refuses");
    assert_eq!(err.fault_edges.len(), 3);
    assert!(
        err.fault_edges
            .iter()
            .all(|d| d.reason == NonManifoldEdgeReason::Boundary && d.incident_facets == 1)
    );

    // Add a dangling fin triangle sharing one edge -> 3 facets (OddValence) + 2 boundary edges.
    let mut fin = unit_cube();
    let apex = u32::try_from(fin.positions.len()).unwrap();
    fin.positions.push(Point3::new(0.5, 0.5, 2.0));
    let [u, v, _] = fin.triangles[0];
    fin.triangles.push([u, v, apex]);
    let fin_err = decompose_closed_shells(&fin).expect_err("T-junction fin refuses");
    assert!(
        fin_err
            .fault_edges
            .iter()
            .any(|d| d.reason == NonManifoldEdgeReason::OddValence && d.incident_facets == 3)
    );
    assert_eq!(
        fin_err
            .fault_edges
            .iter()
            .filter(|d| d.reason == NonManifoldEdgeReason::Boundary)
            .count(),
        2
    );

    // Inverted touching cube creates inconsistent orientation on shared edges.
    let a = unit_cube();
    let mut b_inv = translate(&unit_cube(), 1.0, 0.0, 0.0);
    for tri in &mut b_inv.triangles {
        tri.swap(1, 2);
    }
    let bad = merge_welded(&[a, b_inv]);
    let bad_err = decompose_closed_shells(&bad).expect_err("inverted touching cubes refuse");
    assert!(!bad_err.fault_edges.is_empty());
    assert!(bad_err.to_string().contains("edge(s) at fault"));
}
