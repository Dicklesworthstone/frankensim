//! Zero-mock integration, metamorphic, adversarial topology, cancellation,
//! and independent-checker mutation tests for P0 NURBS certified sign
//! classification and uniform 1-Lipschitz field publication
//! (`frankensim-sj31i.57.2` and `frankensim-sj31i.57.3`).

#![forbid(unsafe_code)]

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_geom::{Aabb, Point3};
use fs_rep_mesh::shapes::cube;
use fs_rep_mesh::{CertifiedWindingBudget, Soup};
use fs_rep_nurbs::basis::KnotVector;
use fs_rep_nurbs::certified_checker::{
    IndependentNurbsCheckFailure, verify_certified_nurbs_field_chart,
};
use fs_rep_nurbs::certified_distance::{CertifiedDistanceBudget, CertifiedDistanceRefusal};
use fs_rep_nurbs::certified_sign::{
    CertifiedNurbsSdfQuery, CertifiedNurbsShell, NurbsFieldAuthority, NurbsSignIndeterminateReason,
    ShellTopologyRefusal, ThreeValuedSign, UniformFieldChartBudget, admit_closed_shell_topology,
    build_certified_uniform_field_chart, certified_signed_distance_nurbs_shell,
};
use fs_rep_nurbs::surface::NurbsSurface;

fn bilinear_face(
    p00: [f64; 3],
    p10: [f64; 3],
    p01: [f64; 3],
    p11: [f64; 3],
) -> NurbsSurface<f64> {
    let ku = KnotVector::new(vec![0.0, 0.0, 1.0, 1.0], 1).expect("ku");
    let kv = KnotVector::new(vec![0.0, 0.0, 1.0, 1.0], 1).expect("kv");
    let points = vec![vec![p00, p01], vec![p10, p11]];
    let weights = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
    NurbsSurface::new(ku, kv, &points, &weights).expect("face")
}

fn cube_nurbs_patches(center: [f64; 3], half: f64) -> Vec<NurbsSurface<f64>> {
    let [cx, cy, cz] = center;
    let p = |sx: f64, sy: f64, sz: f64| [cx + sx * half, cy + sy * half, cz + sz * half];
    vec![
        bilinear_face(p(-1.0, -1.0, -1.0), p(1.0, -1.0, -1.0), p(-1.0, 1.0, -1.0), p(1.0, 1.0, -1.0)),
        bilinear_face(p(-1.0, -1.0, 1.0), p(1.0, -1.0, 1.0), p(-1.0, 1.0, 1.0), p(1.0, 1.0, 1.0)),
        bilinear_face(p(-1.0, -1.0, -1.0), p(1.0, -1.0, -1.0), p(-1.0, -1.0, 1.0), p(1.0, -1.0, 1.0)),
        bilinear_face(p(-1.0, 1.0, -1.0), p(1.0, 1.0, -1.0), p(-1.0, 1.0, 1.0), p(1.0, 1.0, 1.0)),
        bilinear_face(p(-1.0, -1.0, -1.0), p(-1.0, 1.0, -1.0), p(-1.0, -1.0, 1.0), p(-1.0, 1.0, 1.0)),
        bilinear_face(p(1.0, -1.0, -1.0), p(1.0, 1.0, -1.0), p(1.0, -1.0, 1.0), p(1.0, 1.0, 1.0)),
    ]
}

/// Exact analytic signed distance to axis-aligned cube `[center - half, center + half]`.
fn exact_cube_sdf(q: Point3, center: [f64; 3], half: f64) -> f64 {
    let dx = (q.x - center[0]).abs() - half;
    let dy = (q.y - center[1]).abs() - half;
    let dz = (q.z - center[2]).abs() - half;
    let ox = dx.max(0.0);
    let oy = dy.max(0.0);
    let oz = dz.max(0.0);
    let outside = (ox * ox + oy * oy + oz * oz).sqrt();
    let inside = dx.max(dy).max(dz).min(0.0);
    outside + inside
}

#[test]
fn topology_admission_rejects_open_nonmanifold_pinch_inverted_opposing_and_self_intersecting_shells() {
    let valid_cube = cube(Point3::new(0.0, 0.0, 0.0), 0.5);
    let rec = admit_closed_shell_topology(&valid_cube, None).expect("unit cube admits");
    assert_eq!(rec.component_count, 1);
    assert_eq!(rec.euler_characteristic, 2);
    assert!(rec.component_volumes[0].0 > 0.999 && rec.component_volumes[0].1 < 1.001);

    // 1. Open shell (remove 1 triangle) -> OpenBoundary + unsigned-only fallback.
    let mut open = valid_cube.clone();
    open.triangles.pop();
    assert!(matches!(
        admit_closed_shell_topology(&open, None),
        Err(ShellTopologyRefusal::OpenBoundary { boundary_edges: 3 })
    ));
    let patches = cube_nurbs_patches([0.0, 0.0, 0.0], 0.5);
    let open_shell = CertifiedNurbsShell::new(&patches, open, 1e-4, 4).expect("construct");
    assert!(open_shell.topology_receipt.is_none());
    let q_open = certified_signed_distance_nurbs_shell(
        &open_shell,
        Point3::new(0.0, 0.0, 0.0),
        CertifiedDistanceBudget::default(),
        CertifiedWindingBudget::default(),
        None,
    )
    .expect("unsigned bracket still succeeds");
    assert_eq!(q_open.authority(), NurbsFieldAuthority::UnsignedEnclosure);
    assert!(matches!(
        q_open,
        CertifiedNurbsSdfQuery::IndeterminateSign {
            reason: NurbsSignIndeterminateReason::TopologyNotAdmitted(
                ShellTopologyRefusal::OpenBoundary { .. }
            ),
            ..
        }
    ));

    // 2. Non-manifold fin (extra triangle attached to an existing edge).
    let mut fin = valid_cube.clone();
    let extra_v = fin.positions.len() as u32;
    fin.positions.push(Point3::new(2.0, 0.0, 0.0));
    let [a, b, _] = fin.triangles[0];
    fin.triangles.push([a, b, extra_v]);
    assert!(matches!(
        admit_closed_shell_topology(&fin, None),
        Err(ShellTopologyRefusal::OpenBoundary { .. })
            | Err(ShellTopologyRefusal::NonManifoldEdge { .. })
    ));

    // 3. Bowtie / pinch vertex: two closed outward cubes sharing ONE vertex at origin!
    let c1 = cube(Point3::new(0.5, 0.5, 0.5), 0.5);
    let c2 = cube(Point3::new(-0.5, -0.5, -0.5), 0.5);
    let mut pinch_positions = c1.positions.clone();
    let mut pinch_triangles = c1.triangles.clone();
    let origin_idx_in_c1 = c1
        .positions
        .iter()
        .position(|p| p.x == 0.0 && p.y == 0.0 && p.z == 0.0)
        .expect("c1 has origin") as u32;
    let mut map_c2 = Vec::with_capacity(c2.positions.len());
    for p in &c2.positions {
        if p.x == 0.0 && p.y == 0.0 && p.z == 0.0 {
            map_c2.push(origin_idx_in_c1);
        } else {
            let idx = pinch_positions.len() as u32;
            pinch_positions.push(*p);
            map_c2.push(idx);
        }
    }
    for &[a, b, c] in &c2.triangles {
        pinch_triangles.push([map_c2[a as usize], map_c2[b as usize], map_c2[c as usize]]);
    }
    let pinch = Soup {
        positions: pinch_positions,
        triangles: pinch_triangles,
    };
    assert!(matches!(
        admit_closed_shell_topology(&pinch, None),
        Err(ShellTopologyRefusal::NonManifoldVertexPinch { link_cycles: 2, .. })
    ));

    // 4. Inverted orientation shell (flip winding on all triangles -> negative volume).
    let mut inverted = valid_cube.clone();
    for tri in &mut inverted.triangles {
        tri.swap(1, 2);
    }
    assert!(matches!(
        admit_closed_shell_topology(&inverted, None),
        Err(ShellTopologyRefusal::InvertedOrIndeterminateComponentVolume { component: 0 })
    ));

    // 5. Opposing un-nested multi-component shell: big outward cube (V = +8) +
    //    disjoint small inverted cube (V = -1) => aggregate volume is +7 > 0,
    //    yet per-component admission MUST refuse component 1!
    let big = cube(Point3::new(0.0, 0.0, 0.0), 1.0);
    let mut small_inv = cube(Point3::new(5.0, 0.0, 0.0), 0.5);
    for tri in &mut small_inv.triangles {
        tri.swap(1, 2);
    }
    let off = big.positions.len() as u32;
    let mut opposing_pos = big.positions;
    opposing_pos.extend(small_inv.positions);
    let mut opposing_tri = big.triangles;
    for [a, b, c] in small_inv.triangles {
        opposing_tri.push([a + off, b + off, c + off]);
    }
    let opposing = Soup {
        positions: opposing_pos,
        triangles: opposing_tri,
    };
    assert!(matches!(
        admit_closed_shell_topology(&opposing, None),
        Err(ShellTopologyRefusal::InvertedOrIndeterminateComponentVolume { component: 1 })
    ));

    // 6. Self-intersecting two-cube shell (two overlapping outward cubes).
    let left = cube(Point3::new(0.0, 0.0, 0.0), 0.5);
    let right = cube(Point3::new(0.4, 0.1, 0.1), 0.5);
    let off2 = left.positions.len() as u32;
    let mut cross_pos = left.positions;
    cross_pos.extend(right.positions);
    let mut cross_tri = left.triangles;
    for [a, b, c] in right.triangles {
        cross_tri.push([a + off2, b + off2, c + off2]);
    }
    let crossing = Soup {
        positions: cross_pos,
        triangles: cross_tri,
    };
    assert!(matches!(
        admit_closed_shell_topology(&crossing, None),
        Err(ShellTopologyRefusal::SelfIntersection { .. })
    ));
}

#[test]
fn uniform_1_lipschitz_field_chart_soundness_metamorphic_scaling_and_independent_checker() {
    // Test across two scales (metamorphic scaling + translation invariance).
    for (center, half, domain_pad) in [
        ([0.0, 0.0, 0.0], 0.5, 1.0),
        ([12.5, -4.0, 3.0], 2.5, 5.0),
    ] {
        let patches = cube_nurbs_patches(center, half);
        let cage = cube(Point3::new(center[0], center[1], center[2]), half);
        let shell = CertifiedNurbsShell::new_admitted(&patches, cage, 1e-4 * half, 4, None)
            .expect("admitted closed shell");
        let domain = Aabb::new(
            Point3::new(
                center[0] - domain_pad,
                center[1] - domain_pad,
                center[2] - domain_pad,
            ),
            Point3::new(
                center[0] + domain_pad,
                center[1] + domain_pad,
                center[2] + domain_pad,
            ),
        );
        let chart = build_certified_uniform_field_chart(
            &shell,
            UniformFieldChartBudget {
                domain,
                grid_dims: [5, 5, 5],
                max_cells: 256,
                dist_budget: CertifiedDistanceBudget {
                    tol: 1e-5 * half,
                    ..CertifiedDistanceBudget::default()
                },
                winding_budget: CertifiedWindingBudget::default(),
                unit: "m",
            },
            None,
        )
        .expect("uniform field chart builds");

        assert_eq!(chart.authority, NurbsFieldAuthority::UniformFieldChartAuthority);
        assert_eq!(chart.lipschitz_bound, Some(1.0));
        assert_eq!(chart.cells.len(), 125);

        // Independent checker must confirm 100% of cells, topology, Lipschitz, and hashes!
        let receipt = verify_certified_nurbs_field_chart(&chart, &patches, &shell.cage)
            .expect("independent checker passes");
        assert_eq!(receipt.checked_cells, 125);
        assert!(receipt.inside_cells >= 1, "center cell must be uniformly Inside");
        assert!(receipt.outside_cells >= 20, "far exterior cells must be uniformly Outside");
        assert!(receipt.boundary_or_unknown_cells >= 1);
        assert_eq!(
            receipt.verified_authority,
            NurbsFieldAuthority::UniformFieldChartAuthority
        );

        // Soundness check across 7^3 = 343 dense probe points inside `domain`:
        // true analytic cube SDF MUST lie inside the queried cell's uniform_interval!
        for ix in 0..7 {
            for iy in 0..7 {
                for iz in 0..7 {
                    let fx = (ix as f64 + 0.37) / 7.0;
                    let fy = (iy as f64 + 0.51) / 7.0;
                    let fz = (iz as f64 + 0.73) / 7.0;
                    let q = Point3::new(
                        domain.min.x + fx * (domain.max.x - domain.min.x),
                        domain.min.y + fy * (domain.max.y - domain.min.y),
                        domain.min.z + fz * (domain.max.z - domain.min.z),
                    );
                    let true_sd = exact_cube_sdf(q, center, half);
                    let (cell, sign, (u_lo, u_hi)) =
                        chart.query_uniform(q).expect("in-domain query");
                    if cell.center_authority == NurbsFieldAuthority::GloballyCertifiedSign {
                        assert!(
                            u_lo <= true_sd + 1e-12 && true_sd <= u_hi + 1e-12,
                            "1-Lipschitz uniform bound failed at {q:?}: true_sd={true_sd}, uniform=[{u_lo}, {u_hi}]"
                        );
                    } else {
                        let true_abs = true_sd.abs();
                        assert!(
                            u_lo <= true_abs + 1e-12 && true_abs <= u_hi + 1e-12,
                            "unsigned uniform bound failed at {q:?}: |sd|={true_abs}, uniform=[{u_lo}, {u_hi}]"
                        );
                    }
                    match sign {
                        ThreeValuedSign::Inside => assert!(true_sd < 0.0, "false Inside at {q:?}"),
                        ThreeValuedSign::Outside => {
                            assert!(true_sd > 0.0, "false Outside at {q:?}")
                        }
                        ThreeValuedSign::BoundaryOrUnknown => {}
                    }
                }
            }
        }
    }
}

#[test]
fn independent_checker_catches_all_tamper_coverage_lipschitz_sign_and_laundering_mutants() {
    let patches = cube_nurbs_patches([0.0, 0.0, 0.0], 0.5);
    let cage = cube(Point3::new(0.0, 0.0, 0.0), 0.5);
    let shell = CertifiedNurbsShell::new_admitted(&patches, cage.clone(), 1e-4, 4, None)
        .expect("admitted");
    let budget = UniformFieldChartBudget {
        domain: Aabb::new(Point3::new(-1.0, -1.0, -1.0), Point3::new(1.0, 1.0, 1.0)),
        grid_dims: [3, 3, 3],
        max_cells: 64,
        dist_budget: CertifiedDistanceBudget {
            tol: 1e-5,
            ..CertifiedDistanceBudget::default()
        },
        winding_budget: CertifiedWindingBudget::default(),
        unit: "m",
    };
    let chart = build_certified_uniform_field_chart(&shell, budget, None).expect("chart");
    verify_certified_nurbs_field_chart(&chart, &patches, &cage).expect("baseline valid");

    // Mutant 1: Missing cell (coverage gap).
    let mut missing = chart.clone();
    missing.cells.pop();
    assert!(matches!(
        verify_certified_nurbs_field_chart(&missing, &patches, &cage),
        Err(IndependentNurbsCheckFailure::CoverageGapOrCountMismatch {
            expected: 27,
            actual: 26
        })
    ));

    // Mutant 2: Duplicate cell index.
    let mut dup = chart.clone();
    dup.cells[1] = dup.cells[0].clone();
    assert!(matches!(
        verify_certified_nurbs_field_chart(&dup, &patches, &cage),
        Err(IndependentNurbsCheckFailure::DuplicateCellIndex { .. })
    ));

    // Mutant 3: Reordered cells.
    let mut reordered = chart.clone();
    reordered.cells.swap(0, 1);
    assert!(matches!(
        verify_certified_nurbs_field_chart(&reordered, &patches, &cage),
        Err(IndependentNurbsCheckFailure::CellBoundsMismatch { .. })
    ));

    // Mutant 4: Forged / narrowed Lipschitz envelope (uniform interval tighter than r_cell).
    let mut narrow = chart.clone();
    narrow.cells[0].uniform_interval = narrow.cells[0].center_interval;
    assert!(matches!(
        verify_certified_nurbs_field_chart(&narrow, &patches, &cage),
        Err(IndependentNurbsCheckFailure::LipschitzEnvelopeViolation { .. })
    ));

    // Mutant 5: Unsound sign verdict (flip BoundaryOrUnknown cell to Inside!).
    let mut bad_sign = chart.clone();
    let b_idx = bad_sign
        .cells
        .iter()
        .position(|c| c.sign == ThreeValuedSign::BoundaryOrUnknown)
        .expect("boundary cell present");
    bad_sign.cells[b_idx].sign = ThreeValuedSign::Inside;
    assert!(matches!(
        verify_certified_nurbs_field_chart(&bad_sign, &patches, &cage),
        Err(IndependentNurbsCheckFailure::UnsoundSignVerdict { .. })
    ));

    // Mutant 6: Authority laundering (open shell chart promoted to UniformFieldChartAuthority!).
    let mut open_cage = cage.clone();
    open_cage.triangles.pop();
    let open_shell = CertifiedNurbsShell::new(&patches, open_cage.clone(), 1e-4, 4).expect("open");
    let mut open_chart =
        build_certified_uniform_field_chart(&open_shell, budget, None).expect("unsigned chart");
    assert_eq!(open_chart.authority, NurbsFieldAuthority::UnsignedEnclosure);
    verify_certified_nurbs_field_chart(&open_chart, &patches, &open_cage)
        .expect("honest unsigned chart passes checker");
    open_chart.authority = NurbsFieldAuthority::UniformFieldChartAuthority;
    assert!(matches!(
        verify_certified_nurbs_field_chart(&open_chart, &patches, &open_cage),
        Err(IndependentNurbsCheckFailure::AuthorityLaundering(_))
    ));

    // Mutant 7: Tampered chart hash.
    let mut bad_hash = chart.clone();
    bad_hash.chart_hash.0 ^= 1;
    assert!(matches!(
        verify_certified_nurbs_field_chart(&bad_hash, &patches, &cage),
        Err(IndependentNurbsCheckFailure::HashMismatch(_))
    ));

    // 8. Budget refusal & cooperative Cx cancellation (zero partial authority published).
    let over_budget = UniformFieldChartBudget {
        max_cells: 10,
        ..budget
    };
    assert!(matches!(
        build_certified_uniform_field_chart(&shell, over_budget, None),
        Err(CertifiedDistanceRefusal::InvalidInput(_))
    ));

    let gate = CancelGate::new_clock_free();
    gate.request();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed: 572,
            kernel_id: 572,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        assert!(matches!(
            build_certified_uniform_field_chart(&shell, budget, Some(&cx)),
            Err(CertifiedDistanceRefusal::Cancelled)
        ));
        assert!(matches!(
            admit_closed_shell_topology(&cage, Some(&cx)),
            Err(ShellTopologyRefusal::Cancelled)
        ));
    });
}
