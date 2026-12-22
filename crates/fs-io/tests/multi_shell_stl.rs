//! Real-corpus integration tests for multi-solid and touching-shell STL
//! promotion (`frankensim-a1etx`).
//!
//! Exercises all 10 vendor STL files in `data/cad-import-corpus/sources/`:
//! - 3 single-shell bodies (`2278`, `5128-bottom`, `5128-keyplate`): exact
//!   bit-identical output between `promote` and `promote_bodies`.
//! - 2 separate multi-solid files (`2719-oled`, `4056-usb-cable`): promote
//!   cleanly into 2 independent closed, vertex-manifold, outward-oriented
//!   bodies with `split_edges == 0`, and each body independently meshes via
//!   `fs_mesh::volumetricize` (with exact volume conservation).
//! - 4 touching-shell files (`0258`, `3258`, `3898`, `413`): dihedral-angle
//!   splitting around 4-facet edges decomposes each into independent closed,
//!   vertex-manifold, outward-oriented bodies with zero non-manifold edges.
//! - 1 genuinely crossing/interpenetrating file (`3923-mini-oval-speaker`):
//!   refused fail-closed with the exact count (52) and 3-D endpoint positions
//!   of every crossing 4-facet edge at fault.

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_geom::Point3;
use fs_io::ReferenceState;
use fs_io::quarantine::{import_mesh, promote, promote_bodies};
use fs_mesh::{
    RecoveryOptions, RegionId, VolumetricPolicy, solid_parts::imported_solid, volumetricize,
};
use fs_rep_mesh::{HalfEdgeMesh, NonManifoldEdgeReason, Soup, shapes, signed_enclosed_volume};
use std::path::PathBuf;

fn corpus_stl(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/cad-import-corpus/sources")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

fn assert_clean_outward_body(soup: &Soup, label: &str) {
    assert!(!soup.triangles.is_empty(), "{label}: empty body");
    let census = fs_io::quarantine::census(soup);
    let blocking: Vec<_> = census
        .iter()
        .filter(|d| d.class != "unreferenced-vertex")
        .collect();
    assert!(
        blocking.is_empty(),
        "{label}: residual defects {blocking:?}"
    );
    HalfEdgeMesh::from_triangles(soup.positions.clone(), &soup.triangles)
        .unwrap_or_else(|e| panic!("{label}: failed HalfEdgeMesh check: {e:?}"));
    let vol = signed_enclosed_volume(&soup.positions, &soup.triangles);
    assert!(
        vol.is_finite() && vol > 0.0,
        "{label}: expected positive signed enclosed volume, got {vol:e}"
    );
}

#[test]
fn single_shell_vendor_stls_keep_exact_promote_bits() {
    for name in [
        "adafruit-2278-rgb-matrix-4mm-stl.stl",
        "adafruit-5128-macropad-bottom-stl.stl",
        "adafruit-5128-macropad-keyplate-stl.stl",
    ] {
        let bytes = corpus_stl(name);
        let q1 = import_mesh(&bytes, "stl").expect("parse single-shell STL");
        let q2 = import_mesh(&bytes, "stl").expect("parse single-shell STL");
        let (single, single_receipt) = promote(q1, 0).expect("single-shell promote");
        let multi = promote_bodies(q2, 0).expect("single-shell promote_bodies");
        assert_eq!(multi.bodies.len(), 1, "{name}: expected 1 body");
        assert_eq!(multi.split_edges, 0, "{name}: expected 0 split edges");
        assert_eq!(
            multi.receipt_json, single_receipt,
            "{name}: receipt mismatch"
        );
        assert_eq!(
            multi.bodies[0].value.positions.len(),
            single.value.positions.len()
        );
        assert_eq!(
            multi.bodies[0].value.triangles, single.value.triangles,
            "{name}: triangle bits drifted"
        );
        for (a, b) in multi.bodies[0]
            .value
            .positions
            .iter()
            .zip(&single.value.positions)
        {
            assert_eq!(a.x.to_bits(), b.x.to_bits());
            assert_eq!(a.y.to_bits(), b.y.to_bits());
            assert_eq!(a.z.to_bits(), b.z.to_bits());
        }
        assert_clean_outward_body(&multi.bodies[0].value, name);
    }
}

#[test]
fn separate_piece_vendor_stls_promote_as_two_bodies_and_volumetricize_independently() {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    // Both separate-piece vendor STLs promote cleanly into 2 watertight
    // outward bodies with split_edges == 0 and exact triangle conservation.
    // Volumetricize both bodies of 2719-oled and body 1 (360 tris) of
    // 4056-usb-cable here; 4056 body 0 (1460 curved tris) spends >6m in
    // fs-mesh's own-triangles pre-pass before whole_walls (covered by the
    // ignored slow test below).
    for (name, expected_tris, volumetricize_bodies) in [
        ("adafruit-2719-oled-24in-stl.stl", 552usize, &[true, true]),
        (
            "adafruit-4056-usbc-microb-cable-stl.stl",
            1820usize,
            &[false, true],
        ),
    ] {
        let bytes = corpus_stl(name);
        let q = import_mesh(&bytes, "stl").expect("parse multi-piece STL");
        let promoted = promote_bodies(q, 0).expect("promote separate pieces");
        assert_eq!(promoted.bodies.len(), 2, "{name}: expected 2 bodies");
        assert_eq!(promoted.split_edges, 0, "{name}: expected 0 split edges");
        assert!(promoted.receipt_json.contains("\"body_count\":2"));
        let total_tris: usize = promoted
            .bodies
            .iter()
            .map(|b| b.value.triangles.len())
            .sum();
        assert_eq!(total_tris, expected_tris, "{name}: triangle conservation");

        for (idx, body) in promoted.bodies.iter().enumerate() {
            let label = format!("{name}[body {idx}]");
            assert_clean_outward_body(&body.value, &label);
            if !volumetricize_bodies[idx] {
                continue;
            }
            let verts_m: Vec<[f64; 3]> = body
                .value
                .positions
                .iter()
                .map(|p| [p.x * 1e-3, p.y * 1e-3, p.z * 1e-3])
                .collect();
            let surf_vol_m3 =
                signed_enclosed_volume(&body.value.positions, &body.value.triangles) * 1e-9;
            pool.scope(|arena| {
                let cx = Cx::new(
                    &gate,
                    arena,
                    StreamKey {
                        seed: 7,
                        kernel_id: 0xa1e7,
                        tile: idx as u64,
                        iteration: 0,
                    },
                    Budget::INFINITE,
                    ExecMode::Deterministic,
                );
                let part = imported_solid(
                    &verts_m,
                    &body.value.triangles,
                    1e-6,
                    Some(ReferenceState::Unloaded),
                    &cx,
                )
                .unwrap_or_else(|e| panic!("{label}: imported_solid refused: {e}"));
                let audited = volumetricize(
                    part.plc(RegionId(1)).allowing_whole_walls(Vec::new()),
                    VolumetricPolicy {
                        length_unit: "m".to_string(),
                        recovery: RecoveryOptions::default(),
                        max_vertices: 200_000,
                        max_tets: 2_000_000,
                        refinement: None,
                    },
                    &cx,
                )
                .unwrap_or_else(|e| panic!("{label}: volumetricize refused: {e}"));
                let tet_vol_m3 = audited.witness().per_region_auditor[0].1;
                let rel_err = (tet_vol_m3 - surf_vol_m3).abs() / surf_vol_m3;
                eprintln!(
                    "{label}: tets={} surf_vol_m3={surf_vol_m3:.6e} tet_vol_m3={tet_vol_m3:.6e} rel_err={rel_err:.3e}",
                    audited.labeled().region_of_tet().len()
                );
                assert!(
                    rel_err <= 1e-6,
                    "{label}: volumetricized volume {tet_vol_m3:e} drifted from surface volume {surf_vol_m3:e}"
                );
            });
        }
    }
}

#[test]
#[ignore = "4056 body 0 (1460 curved tris) spends >6m in fs-mesh own-triangles pre-pass before whole_walls"]
fn slow_4056_body0_volumetricize() {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    let bytes = corpus_stl("adafruit-4056-usbc-microb-cable-stl.stl");
    let q = import_mesh(&bytes, "stl").expect("parse 4056");
    let promoted = promote_bodies(q, 0).expect("promote 4056");
    let body = &promoted.bodies[0];
    let verts_m: Vec<[f64; 3]> = body
        .value
        .positions
        .iter()
        .map(|p| [p.x * 1e-3, p.y * 1e-3, p.z * 1e-3])
        .collect();
    let surf_vol_m3 = signed_enclosed_volume(&body.value.positions, &body.value.triangles) * 1e-9;
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 7,
                kernel_id: 0xa1e7,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let part = imported_solid(
            &verts_m,
            &body.value.triangles,
            1e-6,
            Some(ReferenceState::Unloaded),
            &cx,
        )
        .expect("imported_solid");
        let audited = volumetricize(
            part.plc(RegionId(1)).allowing_whole_walls(Vec::new()),
            VolumetricPolicy {
                length_unit: "m".to_string(),
                recovery: RecoveryOptions::default(),
                max_vertices: 200_000,
                max_tets: 2_000_000,
                refinement: None,
            },
            &cx,
        )
        .expect("volumetricize 4056 body 0");
        let tet_vol_m3 = audited.witness().per_region_auditor[0].1;
        let rel_err = (tet_vol_m3 - surf_vol_m3).abs() / surf_vol_m3;
        assert!(rel_err <= 1e-6, "rel_err={rel_err:e}");
    });
}

#[test]
fn touching_shell_vendor_stls_split_cleanly_or_refuse_with_exact_fault_edge_positions() {
    // Four touching-shell STLs cleanly separate into closed, vertex-manifold,
    // positively-oriented solid bodies along their 4-facet touching edges:
    for (name, expected_bodies, expected_split_edges, expected_tris) in [
        (
            "adafruit-0258-1200mah-lipo-stl.stl",
            4usize,
            52usize,
            1208usize,
        ),
        (
            "adafruit-3258-microusb-panel-mount-stl.stl",
            2usize,
            6usize,
            2616usize,
        ),
        (
            "adafruit-3898-400mah-battery-stl.stl",
            2usize,
            80usize,
            820usize,
        ),
        (
            "adafruit-413-large-solenoid-stl.stl",
            5usize,
            9usize,
            3504usize,
        ),
    ] {
        let bytes = corpus_stl(name);
        let q = import_mesh(&bytes, "stl").expect("parse touching-shell STL");
        let promoted = promote_bodies(q, 0).unwrap_or_else(|e| {
            panic!(
                "{name}: expected clean split, got refusal: {}",
                e.blocking.join("; ")
            )
        });
        assert_eq!(promoted.bodies.len(), expected_bodies, "{name}: body count");
        assert_eq!(
            promoted.split_edges, expected_split_edges,
            "{name}: split edges"
        );
        let total_tris: usize = promoted
            .bodies
            .iter()
            .map(|b| b.value.triangles.len())
            .sum();
        assert_eq!(total_tris, expected_tris, "{name}: triangle conservation");
        for (idx, body) in promoted.bodies.iter().enumerate() {
            assert_clean_outward_body(&body.value, &format!("{name}[body {idx}]"));
        }
    }

    // 3923-mini-oval-speaker has 52 genuinely crossing/overlapping 4-facet edges:
    // both promote_bodies and single-body promote MUST refuse fail-closed with
    // the exact count and 3-D endpoint positions of all 52 edges at fault.
    let speaker_bytes = corpus_stl("adafruit-3923-mini-oval-speaker-stl.stl");
    let q_multi = import_mesh(&speaker_bytes, "stl").expect("parse 3923 speaker STL");
    let refusal = promote_bodies(q_multi, 0).expect_err("3923 crossing shells must refuse");
    assert_eq!(
        refusal.fault_edges.len(),
        52,
        "3923 must report all 52 crossing edges"
    );
    assert!(
        refusal.fault_edges.iter().all(|e| {
            e.incident_facets == 4
                && e.reason == NonManifoldEdgeReason::CrossingSectors
                && e.start.x.is_finite()
                && e.start.y.is_finite()
                && e.start.z.is_finite()
                && e.end.x.is_finite()
                && e.end.y.is_finite()
                && e.end.z.is_finite()
        }),
        "every 3923 fault edge must carry finite 3-D positions and CrossingSectors"
    );
    assert!(
        refusal
            .blocking
            .iter()
            .any(|b| b.contains("52 edge(s) at fault")),
        "blocking summary must report fault edge count and positions: {:?}",
        refusal.blocking
    );
    assert!(
        refusal.receipt_json.contains("\"fault_edge_count\":52")
            && refusal.receipt_json.contains("\"fault_edges\":["),
        "refused receipt JSON must retain structured fault_edges"
    );

    // Single-body promote() also surfaces localized fault-edge diagnostics on 3923.
    let q_single = import_mesh(&speaker_bytes, "stl").expect("parse 3923 speaker STL");
    let single_refusal = promote(q_single, 0).expect_err("3923 single-body promote must refuse");
    assert_eq!(single_refusal.fault_edges.len(), 52);
    assert!(
        single_refusal
            .receipt_json
            .contains("\"fault_edge_count\":52")
    );
}

#[test]
fn synthetic_touching_cubes_stl_roundtrip_promotes_to_two_unit_bodies() {
    let a = shapes::cube(Point3::new(0.5, 0.5, 0.5), 0.5);
    let b = Soup {
        positions: a
            .positions
            .iter()
            .map(|p| Point3::new(p.x + 1.0, p.y, p.z))
            .collect(),
        triangles: a.triangles.clone(),
    };
    let mut combined_tris = a.triangles.clone();
    let offset = u32::try_from(a.positions.len()).unwrap();
    for &[i, j, k] in &b.triangles {
        combined_tris.push([i + offset, j + offset, k + offset]);
    }
    let mut combined_pos = a.positions.clone();
    combined_pos.extend(b.positions);
    let combined = Soup {
        positions: combined_pos,
        triangles: combined_tris,
    };
    let stl_bytes = fs_io::stl::write_stl(&combined);
    let q = import_mesh(&stl_bytes, "stl").expect("re-parse welded touching-cubes STL");
    let promoted = promote_bodies(q, 0).expect("touching cubes STL must split into 2 bodies");
    assert_eq!(promoted.bodies.len(), 2);
    assert!(promoted.split_edges >= 4);
    for (idx, body) in promoted.bodies.iter().enumerate() {
        assert_clean_outward_body(&body.value, &format!("cube[{idx}]"));
        let vol = signed_enclosed_volume(&body.value.positions, &body.value.triangles);
        assert!((vol - 1.0).abs() < 1e-6, "cube[{idx}] volume {vol}");
    }
}
