//! Gauntlet G0–G5 conformance, adversarial defect zoo, metamorphic, fault, and
//! independent sheaf cross-examination battery for `fs_geom::cross_examine`
//! (`frankensim-sj31i.45`).

use asupersync::types::Budget;
use fs_evidence::{NumericalCertificate, NumericalKind};
use fs_exec::{CancelGate, Cx, ExecMode, StreamKey};
use fs_geom::fixtures::{BoxChart, LyingSphereChart, SphereChart, TorusChart};
use fs_geom::{
    Aabb, AmbiguityReason, CROSS_EXAMINER_MAX_COORDINATE, CROSS_EXAMINER_VERIFIER_ID,
    CROSS_EXAMINER_VERIFIER_VERSION, Chart, ChartSample, CrossExaminationBudget,
    CrossExaminationConfig, CrossExaminationTheorem, CrossExamineError, CrossExaminerVerdict,
    CrossingOrientation, DefectKind, LocalToGlobalTheoremStatus, MaterialId, MaterialSides,
    MultiplicityBound, OrientedBoundaryMesh, OrientedSurfacePatch, OrientedTriangle, Point3,
    RaySegment, SheafComplex, SheafVerdict, TraceStepClaim, TrimmedPlanarPatch,
    TrimmedSphericalPatch, Vec3, WindingClassification, WindingProbe,
    audit_mesh_topology, compute_interval_winding, cross_examine_chart_rays,
    cross_examine_mesh_rays, cross_examine_mesh_winding, cross_examine_sheaf_certificate,
    cross_examine_trimmed_patches, validate_outside_ray_samples,
};

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    with_gate_cx(&gate, f)
}

fn with_gate_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 0x45_53_4A_33,
                kernel_id: 45,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

/// Outward-oriented closed axis-aligned box `[min, max]` with 8 vertices and 12 triangles.
fn make_box_mesh(
    label: &str,
    min: Point3,
    max: Point3,
    sides: MaterialSides,
) -> OrientedBoundaryMesh {
    let v = vec![
        Point3::new(min.x, min.y, min.z), // 0
        Point3::new(max.x, min.y, min.z), // 1
        Point3::new(max.x, max.y, min.z), // 2
        Point3::new(min.x, max.y, min.z), // 3
        Point3::new(min.x, min.y, max.z), // 4
        Point3::new(max.x, min.y, max.z), // 5
        Point3::new(max.x, max.y, max.z), // 6
        Point3::new(min.x, max.y, max.z), // 7
    ];
    // Outward CCW winding viewed from outside:
    let raw: [([usize; 3], u32); 12] = [
        ([0, 2, 1], 0),
        ([0, 3, 2], 0), // -z
        ([4, 5, 6], 1),
        ([4, 6, 7], 1), // +z
        ([0, 1, 5], 2),
        ([0, 5, 4], 2), // -y
        ([3, 7, 6], 3),
        ([3, 6, 2], 3), // +y
        ([0, 4, 7], 4),
        ([0, 7, 3], 4), // -x
        ([1, 2, 6], 5),
        ([1, 6, 5], 5), // +x
    ];
    let tris = raw
        .into_iter()
        .map(|(verts, pid)| OrientedTriangle::with_materials(verts, sides, pid))
        .collect();
    OrientedBoundaryMesh::new(label, v, tris).expect("valid box mesh")
}

/// Outward-oriented regular octahedron of radius `r` centered at `c`.
fn make_octahedron_mesh(label: &str, c: Point3, r: f64) -> OrientedBoundaryMesh {
    let v = vec![
        Point3::new(c.x + r, c.y, c.z), // 0: +x
        Point3::new(c.x - r, c.y, c.z), // 1: -x
        Point3::new(c.x, c.y + r, c.z), // 2: +y
        Point3::new(c.x, c.y - r, c.z), // 3: -y
        Point3::new(c.x, c.y, c.z + r), // 4: +z
        Point3::new(c.x, c.y, c.z - r), // 5: -z
    ];
    let tris = vec![
        OrientedTriangle::new(0, 2, 4),
        OrientedTriangle::new(2, 1, 4),
        OrientedTriangle::new(1, 3, 4),
        OrientedTriangle::new(3, 0, 4),
        OrientedTriangle::new(2, 0, 5),
        OrientedTriangle::new(1, 2, 5),
        OrientedTriangle::new(3, 1, 5),
        OrientedTriangle::new(0, 3, 5),
    ];
    OrientedBoundaryMesh::new(label, v, tris).expect("valid octahedron")
}

/// Rotate point by an arbitrary orthogonal `SO(3)` matrix and translate.
fn rigid_transform_point(p: Point3, shift: Vec3) -> Point3 {
    // Exact orthonormal matrix from Euler ZYX angles (0.7, -0.4, 0.9) built via
    // Gram-Schmidt / exact sin/cos.
    let (sa, ca) = 0.7_f64.sin_cos();
    let (sb, cb) = (-0.4_f64).sin_cos();
    let (sc, cc) = 0.9_f64.sin_cos();
    let r00 = ca * cb;
    let r01 = ca * sb * sc - sa * cc;
    let r02 = ca * sb * cc + sa * sc;
    let r10 = sa * cb;
    let r11 = sa * sb * sc + ca * cc;
    let r12 = sa * sb * cc - ca * sc;
    let r20 = -sb;
    let r21 = cb * sc;
    let r22 = cb * cc;
    Point3::new(
        r00 * p.x + r01 * p.y + r02 * p.z + shift.x,
        r10 * p.x + r11 * p.y + r12 * p.z + shift.y,
        r20 * p.x + r21 * p.y + r22 * p.z + shift.z,
    )
}

fn transform_mesh(mesh: &OrientedBoundaryMesh, shift: Vec3, scale: f64) -> OrientedBoundaryMesh {
    let verts = mesh
        .vertices()
        .iter()
        .map(|&p| {
            let sp = Point3::new(p.x * scale, p.y * scale, p.z * scale);
            rigid_transform_point(sp, shift)
        })
        .collect();
    OrientedBoundaryMesh::new(
        format!("{}_transformed", mesh.source_id().label),
        verts,
        mesh.triangles().to_vec(),
    )
    .expect("transformed mesh valid")
}

fn transform_ray(ray: RaySegment, shift: Vec3, scale: f64) -> RaySegment {
    let sp0 = Point3::new(ray.start.x * scale, ray.start.y * scale, ray.start.z * scale);
    let sp1 = Point3::new(ray.end.x * scale, ray.end.y * scale, ray.end.z * scale);
    RaySegment {
        start: rigid_transform_point(sp0, shift),
        end: rigid_transform_point(sp1, shift),
        endpoints_outside: ray.endpoints_outside,
    }
}

/// A negated (`-f`) SphereChart simulating a globally inverted implicit surface!
struct InvertedSphereChart {
    inner: SphereChart,
}

impl Chart for InvertedSphereChart {
    fn eval(&self, x: Point3, cx: &Cx<'_>) -> ChartSample {
        let s = self.inner.eval(x, cx);
        let err = match s.error.kind {
            NumericalKind::Exact => NumericalCertificate::exact(-s.signed_distance),
            NumericalKind::Enclosure => NumericalCertificate::enclosure(-s.error.hi, -s.error.lo),
            NumericalKind::Estimate | NumericalKind::NoClaim => NumericalCertificate::no_claim(),
        };
        ChartSample {
            signed_distance: -s.signed_distance,
            gradient: s.gradient.map(|g| g.scale(-1.0)),
            lipschitz: s.lipschitz,
            error: err,
        }
    }

    fn support(&self) -> Aabb {
        self.inner.support()
    }

    fn trace_step_claim(&self) -> TraceStepClaim {
        TraceStepClaim::ExactDistance
    }

    fn name(&self) -> &'static str {
        "test/inverted_sphere"
    }
}

// ============================================================================
// G0: Exact Oriented Ray-Triangle & Interval Solid-Angle Winding Laws
// ============================================================================

#[test]
fn g0_exact_mesh_rays_and_winding_on_closed_polyhedra() {
    let cube = make_box_mesh(
        "unit_cube",
        Point3::new(-1.0, -1.0, -1.0),
        Point3::new(1.0, 1.0, 1.0),
        MaterialSides::default(),
    );
    let rays = vec![
        RaySegment::outside_to_outside(Point3::new(-3.0, 0.13, -0.27), Point3::new(3.0, 0.13, -0.27)),
        RaySegment::outside_to_outside(Point3::new(0.21, -3.0, 0.37), Point3::new(0.21, 3.0, 0.37)),
        RaySegment::outside_to_outside(Point3::new(-0.33, 0.19, -3.0), Point3::new(-0.33, 0.19, 3.0)),
    ];
    let cfg = CrossExaminationConfig::default();

    with_cx(|cx| {
        let rep = cross_examine_mesh_rays(&cube, &rays, &cfg, cx).expect("mesh ray cross-exam");
        match &rep.verdict {
            CrossExaminerVerdict::Corroborated {
                theorem,
                local_to_global,
                ..
            } => {
                assert_eq!(
                    *theorem,
                    CrossExaminationTheorem::ClosedOrientedPolyhedralJordanBrouwer
                );
                assert!(matches!(
                    local_to_global,
                    LocalToGlobalTheoremStatus::ProvedGlobalPolyhedralBoundary {
                        face_count: 12,
                        undirected_edge_count: 18,
                    }
                ));
            }
            other => panic!("expected Corroborated on closed cube, got {other:?}"),
        }
        assert_eq!(rep.crossings.len(), 6);
        for ri in 0..3 {
            let rc: Vec<_> = rep.crossings.iter().filter(|c| c.ray_index == ri).collect();
            assert_eq!(rc.len(), 2);
            assert_eq!(rc[0].orientation, CrossingOrientation::Entering);
            assert_eq!(rc[1].orientation, CrossingOrientation::Exiting);
            assert_eq!(rc[0].multiplicity, MultiplicityBound::Exact(1));
            assert_eq!(rc[1].multiplicity, MultiplicityBound::Exact(1));
            // Exact hit parameters are 2/6 = 1/3 and 4/6 = 2/3.
            assert!(rc[0].t_interval.contains(1.0 / 3.0));
            assert!(rc[1].t_interval.contains(2.0 / 3.0));
            assert!(rc[0].t_interval.width() < 1e-12);
        }

        // Exact interval winding on interior and exterior points!
        let probes = vec![
            WindingProbe::interior(Point3::new(0.0, 0.0, 0.0)),
            WindingProbe::interior(Point3::new(0.7, -0.6, 0.4)),
            WindingProbe::exterior(Point3::new(2.5, 0.0, 0.0)),
            WindingProbe::exterior(Point3::new(-1.5, 1.5, -1.5)),
        ];
        let wrep = cross_examine_mesh_winding(&cube, &probes, &cfg, cx).expect("winding ok");
        assert!(matches!(
            wrep.verdict,
            CrossExaminerVerdict::Corroborated {
                theorem: CrossExaminationTheorem::IntervalSolidAngleWindingPointwise,
                ..
            }
        ));
        assert_eq!(
            wrep.winding_samples[0].classification,
            WindingClassification::CertifiedInteger(1)
        );
        assert!(wrep.winding_samples[0].enclosure.contains(1.0));
        assert!(wrep.winding_samples[0].enclosure.width() < 1e-10);
        assert_eq!(
            wrep.winding_samples[2].classification,
            WindingClassification::CertifiedInteger(0)
        );
        assert!(wrep.winding_samples[2].enclosure.contains(0.0));

        // Exact octahedron winding too!
        let oct = make_octahedron_mesh("oct", Point3::new(0.0, 0.0, 0.0), 1.5);
        let oct_rep = cross_examine_mesh_winding(
            &oct,
            &[
                WindingProbe::interior(Point3::new(0.1, -0.1, 0.2)),
                WindingProbe::exterior(Point3::new(3.0, 0.0, 0.0)),
            ],
            &cfg,
            cx,
        )
        .expect("octahedron winding");
        assert!(matches!(
            oct_rep.verdict,
            CrossExaminerVerdict::Corroborated { .. }
        ));
    });
}

#[test]
fn g0_exact_edge_vertex_coplanar_and_boundary_hits_are_unknown_never_guessed() {
    let cube = make_box_mesh(
        "unit_cube",
        Point3::new(-1.0, -1.0, -1.0),
        Point3::new(1.0, 1.0, 1.0),
        MaterialSides::default(),
    );
    let cfg = CrossExaminationConfig {
        verify_mesh_topology: false,
        ..CrossExaminationConfig::default()
    };

    with_cx(|cx| {
        // 1. Ray passing straight through diagonal shared edge on z = -1 face (`x == y`).
        let edge_ray = [RaySegment::outside_to_outside(
            Point3::new(0.0, 0.0, -3.0),
            Point3::new(0.0, 0.0, 3.0),
        )];
        let r_edge = cross_examine_mesh_rays(&cube, &edge_ray, &cfg, cx).expect("edge ray");
        assert!(
            matches!(
                r_edge.verdict,
                CrossExaminerVerdict::Unknown {
                    reason: AmbiguityReason::BoundaryEdgeOrVertexHit,
                    ..
                }
            ),
            "expected Unknown(BoundaryEdgeOrVertexHit), got {:?}",
            r_edge.verdict
        );

        // 2. Ray lying coplanar with the +z face (`z == 1.0`).
        let coplanar_ray = [RaySegment::general(
            Point3::new(-2.0, 0.25, 1.0),
            Point3::new(2.0, 0.25, 1.0),
        )];
        let r_cop = cross_examine_mesh_rays(&cube, &coplanar_ray, &cfg, cx).expect("coplanar ray");
        assert!(
            matches!(
                r_cop.verdict,
                CrossExaminerVerdict::Unknown {
                    reason: AmbiguityReason::CoplanarSheet,
                    ..
                }
            ),
            "expected Unknown(CoplanarSheet), got {:?}",
            r_cop.verdict
        );

        // 3. Winding query directly on the +z face (`(0.2, 0.3, 1.0)`).
        let w_on = cross_examine_mesh_winding(
            &cube,
            &[WindingProbe::closed_cycle(Point3::new(0.2, 0.3, 1.0))],
            &cfg,
            cx,
        )
        .expect("on-boundary winding");
        assert!(matches!(
            w_on.winding_samples[0].classification,
            WindingClassification::OnBoundary { .. }
        ));
        assert!(matches!(
            w_on.verdict,
            CrossExaminerVerdict::Unknown {
                reason: AmbiguityReason::EndpointOnBoundary,
                ..
            }
        ));
    });
}

// ============================================================================
// G2: Adversarial Defect Zoo — Every Defect Named in frankensim-sj31i.45
// ============================================================================

#[test]
fn g2_adversarial_mesh_defect_zoo_catches_all_seeded_defects() {
    let base = make_box_mesh(
        "cube_base",
        Point3::new(-1.0, -1.0, -1.0),
        Point3::new(1.0, 1.0, 1.0),
        MaterialSides::default(),
    );
    let ray_z = [RaySegment::outside_to_outside(
        Point3::new(-0.33, 0.19, -3.0),
        Point3::new(-0.33, 0.19, 3.0),
    )];
    let no_topo_cfg = CrossExaminationConfig {
        verify_mesh_topology: false,
        ..CrossExaminationConfig::default()
    };
    let full_cfg = CrossExaminationConfig::default();

    with_cx(|cx| {
        // 1. Single flipped face (orientation reversal on +z face!) — ray-only catches it!
        // Notice: Boolean toggle parity sees 2 toggles (even!), while oriented crossing
        // sum is `-1 + (-1) = -2 != 0`!
        let mut flipped_tris = base.triangles().to_vec();
        for t in &mut flipped_tris {
            if t.patch_id == 1 {
                t.vertices.swap(1, 2);
            }
        }
        let flipped_face =
            OrientedBoundaryMesh::new("cube_flipped_top", base.vertices().to_vec(), flipped_tris)
                .expect("valid");
        let r_flip =
            cross_examine_mesh_rays(&flipped_face, &ray_z, &no_topo_cfg, cx).expect("ok");
        match &r_flip.verdict {
            CrossExaminerVerdict::Falsified { defects, .. } => {
                assert!(
                    defects.iter().any(|d| {
                        d.kind == DefectKind::OrientationReversal
                            && d.signed_crossing_sum == Some(-2)
                    }),
                    "expected OrientationReversal with signed_crossing_sum == -2, got {defects:?}"
                );
            }
            other => panic!("expected Falsified on single flipped face, got {other:?}"),
        }

        // 2. Global orientation reversal (ALL faces flipped inside-out!).
        let mut all_flipped = base.triangles().to_vec();
        for t in &mut all_flipped {
            t.vertices.swap(1, 2);
        }
        let inverted =
            OrientedBoundaryMesh::new("cube_inverted", base.vertices().to_vec(), all_flipped)
                .expect("valid");
        let r_inv = cross_examine_mesh_rays(&inverted, &ray_z, &no_topo_cfg, cx).expect("ok");
        assert!(matches!(
            &r_inv.verdict,
            CrossExaminerVerdict::Falsified { defects, .. }
            if defects.iter().any(|d| d.kind == DefectKind::OrientationReversal)
        ));
        let w_inv = cross_examine_mesh_winding(
            &inverted,
            &[WindingProbe::interior(Point3::new(0.0, 0.0, 0.0))],
            &no_topo_cfg,
            cx,
        )
        .expect("ok");
        assert_eq!(
            w_inv.winding_samples[0].classification,
            WindingClassification::CertifiedInteger(-1)
        );
        assert!(matches!(
            &w_inv.verdict,
            CrossExaminerVerdict::Falsified { defects, .. }
            if defects.iter().any(|d| d.kind == DefectKind::OrientationReversal)
        ));

        // 3. Missing sheet / open boundary (remove +z face!).
        let open_tris: Vec<_> = base
            .triangles()
            .iter()
            .copied()
            .filter(|t| t.patch_id != 1)
            .collect();
        let open_cube =
            OrientedBoundaryMesh::new("cube_open_top", base.vertices().to_vec(), open_tris)
                .expect("valid");
        let r_open = cross_examine_mesh_rays(&open_cube, &ray_z, &no_topo_cfg, cx).expect("ok");
        assert!(matches!(
            &r_open.verdict,
            CrossExaminerVerdict::Falsified { defects, .. }
            if defects.iter().any(|d| d.kind == DefectKind::MissingSheetOrOpenBoundary && d.signed_crossing_sum == Some(-1))
        ));
        // Interval solid-angle winding proves NON-INTEGER winding (∂M ≠ 0)!
        let w_open = cross_examine_mesh_winding(
            &open_cube,
            &[WindingProbe::closed_cycle(Point3::new(0.0, 0.0, 0.0))],
            &no_topo_cfg,
            cx,
        )
        .expect("ok");
        assert!(
            matches!(
                w_open.winding_samples[0].classification,
                WindingClassification::ProvenNonInteger { lower_floor: 0 }
            ),
            "missing 1 of 6 faces must yield ProvenNonInteger ≈ 5/6, got {:?}",
            w_open.winding_samples[0]
        );
        assert!(matches!(
            &w_open.verdict,
            CrossExaminerVerdict::Falsified { defects, .. }
            if defects.iter().any(|d| d.kind == DefectKind::MissingSheetOrOpenBoundary)
        ));

        // 4. Coincident double sheet (duplicate +z face, EVEN with opposite orientation
        //    so net signed sum would cancel!).
        let mut dup_tris = base.triangles().to_vec();
        let extra = OrientedTriangle::with_materials(
            [4, 7, 6], // opposite winding on exact same vertices as [4, 6, 7]
            MaterialSides::default(),
            99,
        );
        dup_tris.push(extra);
        let dup_cube =
            OrientedBoundaryMesh::new("cube_coincident", base.vertices().to_vec(), dup_tris)
                .expect("valid");
        let r_dup = cross_examine_mesh_rays(&dup_cube, &ray_z, &no_topo_cfg, cx).expect("ok");
        assert!(matches!(
            &r_dup.verdict,
            CrossExaminerVerdict::Falsified { defects, .. }
            if defects.iter().any(|d| d.kind == DefectKind::CoincidentSheets)
        ));

        // 5. Non-manifold edge (attach an extra fin triangle to edge (4, 5)!).
        let mut nm_verts = base.vertices().to_vec();
        nm_verts.push(Point3::new(0.0, -2.0, 2.0)); // vertex 8
        let mut nm_tris = base.triangles().to_vec();
        nm_tris.push(OrientedTriangle::new(4, 5, 8));
        let nm_cube = OrientedBoundaryMesh::new("cube_nonmanifold", nm_verts, nm_tris).expect("ok");
        let mut work = Default::default();
        let topo = audit_mesh_topology(&nm_cube, &full_cfg.budget, &mut work, cx).expect("ok");
        assert!(!topo.is_closed_oriented_embedded_manifold);
        assert!(
            topo.defects
                .iter()
                .any(|d| d.kind == DefectKind::NonManifoldBoundary)
        );

        // 6. Multi-material interface side mismatch: nested core (MaterialId(2)) inside
        //    outer jacket (MaterialId(1)), then corrupt one core face's outside label!
        let outer = make_box_mesh(
            "outer",
            Point3::new(-2.0, -2.0, -2.0),
            Point3::new(2.0, 2.0, 2.0),
            MaterialSides {
                inside: MaterialId(1),
                outside: MaterialId::EXTERIOR,
            },
        );
        let inner = make_box_mesh(
            "inner",
            Point3::new(-1.0, -1.0, -1.0),
            Point3::new(1.0, 1.0, 1.0),
            MaterialSides {
                inside: MaterialId(2),
                outside: MaterialId(1),
            },
        );
        let offset = outer.vertices().len();
        let mut combined_v = outer.vertices().to_vec();
        combined_v.extend_from_slice(inner.vertices());
        let mut combined_t = outer.triangles().to_vec();
        for t in inner.triangles() {
            combined_t.push(OrientedTriangle::with_materials(
                [
                    t.vertices[0] + offset,
                    t.vertices[1] + offset,
                    t.vertices[2] + offset,
                ],
                t.material_sides,
                t.patch_id + 10,
            ));
        }
        let valid_multi = OrientedBoundaryMesh::new("multi_ok", combined_v.clone(), combined_t.clone())
            .expect("valid");
        let r_multi_ok =
            cross_examine_mesh_rays(&valid_multi, &ray_z, &full_cfg, cx).expect("ok");
        assert!(
            matches!(r_multi_ok.verdict, CrossExaminerVerdict::Corroborated { .. }),
            "consistent nested multi-material mesh should pass, got {:?}",
            r_multi_ok.verdict
        );
        assert_eq!(r_multi_ok.crossings.len(), 4);

        // Corrupt the material side on the inner +z face to `MaterialId(99)`.
        for t in &mut combined_t {
            if t.patch_id == 11 {
                t.material_sides.outside = MaterialId(99);
            }
        }
        let bad_multi = OrientedBoundaryMesh::new("multi_bad", combined_v, combined_t).expect("ok");
        let r_multi_bad =
            cross_examine_mesh_rays(&bad_multi, &ray_z, &no_topo_cfg, cx).expect("ok");
        assert!(matches!(
            &r_multi_bad.verdict,
            CrossExaminerVerdict::Falsified { defects, .. }
            if defects.iter().any(|d| d.kind == DefectKind::MaterialSideMismatch)
        ));
    });
}

#[test]
fn g2_analytic_charts_and_even_multiplicity_grazing_tangency() {
    let sphere = SphereChart {
        center: Point3::new(0.0, 0.0, 0.0),
        radius: 1.0,
    };
    let box_c = BoxChart {
        aabb: Aabb::new(Point3::new(-1.0, -1.0, -1.0), Point3::new(1.0, 1.0, 1.0)),
    };
    let torus = TorusChart {
        center: Point3::new(0.0, 0.0, 0.0),
        major: 2.0,
        minor: 0.5,
    };
    let cfg = CrossExaminationConfig::default();

    with_cx(|cx| {
        // Transverse ray through sphere: 2 exact simple crossings at x = ±1 (t = 1/3, 2/3).
        let s_ray = [RaySegment::outside_to_outside(
            Point3::new(-3.0, 0.0, 0.0),
            Point3::new(3.0, 0.0, 0.0),
        )];
        let sr = cross_examine_chart_rays(&[&sphere], &s_ray, &cfg, cx).expect("sphere ok");
        assert!(matches!(
            sr.verdict,
            CrossExaminerVerdict::Corroborated {
                theorem: CrossExaminationTheorem::ChartIntervalSubdivisionRaySlice,
                ..
            }
        ));
        assert_eq!(sr.crossings.len(), 2);
        assert_eq!(sr.crossings[0].orientation, CrossingOrientation::Entering);
        assert_eq!(sr.crossings[1].orientation, CrossingOrientation::Exiting);
        assert!(sr.crossings[0].t_interval.contains(1.0 / 3.0));
        assert!(sr.crossings[1].t_interval.contains(2.0 / 3.0));

        // Transverse ray through torus through both tube rings along x-axis: 4 crossings
        // at x = -2.5, -1.5, +1.5, +2.5!
        let t_ray = [RaySegment::outside_to_outside(
            Point3::new(-4.0, 0.0, 0.0),
            Point3::new(4.0, 0.0, 0.0),
        )];
        let tr = cross_examine_chart_rays(&[&torus], &t_ray, &cfg, cx).expect("torus ok");
        assert!(matches!(tr.verdict, CrossExaminerVerdict::Corroborated { .. }));
        assert_eq!(tr.crossings.len(), 4);
        assert_eq!(tr.crossings[0].orientation, CrossingOrientation::Entering);
        assert_eq!(tr.crossings[1].orientation, CrossingOrientation::Exiting);
        assert_eq!(tr.crossings[2].orientation, CrossingOrientation::Entering);
        assert_eq!(tr.crossings[3].orientation, CrossingOrientation::Exiting);

        // Transverse ray through BoxChart.
        let br = cross_examine_chart_rays(&[&box_c], &s_ray, &cfg, cx).expect("box ok");
        assert!(matches!(br.verdict, CrossExaminerVerdict::Corroborated { .. }));
        assert_eq!(br.crossings.len(), 2);

        // EVEN-MULTIPLICITY GRAZING TANGENCY on SphereChart:
        // Ray `(-2, 1, 0) -> (+2, 1, 0)` grazes the sphere tangentially at `(0, 1, 0)`.
        // `validate_outside_ray_samples` sees 0 toggles (cannot detect tangency!),
        // whereas our coverage-complete interval subdivision MUST trap it as `Unknown`!
        let tangent_ray = [RaySegment::outside_to_outside(
            Point3::new(-2.0, 1.0, 0.0),
            Point3::new(2.0, 1.0, 0.0),
        )];
        let legacy = validate_outside_ray_samples(
            &[&sphere],
            &[(tangent_ray[0].start, tangent_ray[0].end)],
            64,
            cx,
        )
        .expect("legacy runs");
        assert_eq!(legacy.toggles, 0, "legacy parity sees 0 toggles on tangent ray");

        let tang = cross_examine_chart_rays(&[&sphere], &tangent_ray, &cfg, cx).expect("tangent");
        assert!(
            matches!(
                tang.verdict,
                CrossExaminerVerdict::Unknown {
                    reason: AmbiguityReason::GrazingOrTangent
                        | AmbiguityReason::EvenMultiplicityCandidate,
                    ..
                }
            ),
            "coverage-complete interval cross-examiner MUST report Unknown on grazing tangency, got {:?}",
            tang.verdict
        );

        // Uncertified `LyingSphereChart` (`TraceStepClaim::NoClaim`) -> Unknown, never Corroborated!
        let liar = LyingSphereChart {
            sphere: SphereChart {
                center: Point3::new(0.0, 0.0, 0.0),
                radius: 1.0,
            },
            bias: 0.25,
        };
        let lr = cross_examine_chart_rays(&[&liar], &s_ray, &cfg, cx).expect("liar ok");
        assert!(matches!(
            lr.verdict,
            CrossExaminerVerdict::Unknown {
                reason: AmbiguityReason::UnprovenChartAuthority,
                ..
            }
        ));
    });
}

#[test]
fn g2_trimmed_parametric_patches_slivers_holes_and_singular_poles() {
    // 6 outward-oriented planar patches forming the cube `[-1, 1]^3`.
    let px = TrimmedPlanarPatch::new(
        "px",
        0,
        Point3::new(1.0, -1.0, -1.0),
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(0.0, 0.0, 2.0),
    );
    let nx = TrimmedPlanarPatch::new(
        "nx",
        1,
        Point3::new(-1.0, -1.0, -1.0),
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::new(0.0, 2.0, 0.0),
    );
    let py = TrimmedPlanarPatch::new(
        "py",
        2,
        Point3::new(-1.0, 1.0, -1.0),
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::new(2.0, 0.0, 0.0),
    );
    let ny = TrimmedPlanarPatch::new(
        "ny",
        3,
        Point3::new(-1.0, -1.0, -1.0),
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 2.0),
    );
    let pz = TrimmedPlanarPatch::new(
        "pz",
        4,
        Point3::new(-1.0, -1.0, 1.0),
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(0.0, 2.0, 0.0),
    );
    let nz = TrimmedPlanarPatch::new(
        "nz",
        5,
        Point3::new(-1.0, -1.0, -1.0),
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(2.0, 0.0, 0.0),
    );

    let cfg = CrossExaminationConfig::default();
    let rays = [
        RaySegment::outside_to_outside(Point3::new(0.0, 0.0, -3.0), Point3::new(0.0, 0.0, 3.0)),
        RaySegment::outside_to_outside(Point3::new(-3.0, 0.2, -0.3), Point3::new(3.0, 0.2, -0.3)),
    ];

    with_cx(|cx| {
        // 1. Clean trimmed cube passes with exact machine-precision Krawczyk crossings
        //    (including exact center `(0.5, 0.5)` on `z` ray!).
        let clean: [&dyn OrientedSurfacePatch; 6] = [&px, &nx, &py, &ny, &pz, &nz];
        let rep = cross_examine_trimmed_patches(&clean, &rays, &cfg, cx).expect("trimmed ok");
        assert!(
            matches!(
                rep.verdict,
                CrossExaminerVerdict::Corroborated {
                    theorem: CrossExaminationTheorem::TrimmedPatchIntervalRaySlice,
                    ..
                }
            ),
            "expected Corroborated on closed trimmed cube, got {:?}",
            rep.verdict
        );
        assert_eq!(rep.crossings.len(), 4);
        assert!(rep.crossings[0].t_interval.contains(1.0 / 3.0));
        assert!(rep.crossings[1].t_interval.contains(2.0 / 3.0));

        // 2. Trim hole / sliver leak on +z face: ray through `(0, 0, z)` escapes through
        //    circular hole centered at `(0.5, 0.5)` with radius `0.2`!
        let pz_holed = pz.clone().with_circular_hole(0.5, 0.5, 0.2);
        let holed: [&dyn OrientedSurfacePatch; 6] = [&px, &nx, &py, &ny, &pz_holed, &nz];
        let leak = cross_examine_trimmed_patches(&holed, &rays[..1], &cfg, cx).expect("holed");
        assert!(
            matches!(
                &leak.verdict,
                CrossExaminerVerdict::Falsified { defects, .. }
                if defects.iter().any(|d| d.kind == DefectKind::TrimSliverOrGap)
            ),
            "expected Falsified(TrimSliverOrGap), got {:?}",
            leak.verdict
        );

        // 3. Ray landing directly on the circular trim curve boundary (`u = 0.7, v = 0.5`,
        //    i.e., `x = 0.4, y = 0.0`) -> Unknown(TrimCurveBoundary)!
        let on_trim_ray = [RaySegment::outside_to_outside(
            Point3::new(0.4, 0.0, -3.0),
            Point3::new(0.4, 0.0, 3.0),
        )];
        let trim_hit =
            cross_examine_trimmed_patches(&holed, &on_trim_ray, &cfg, cx).expect("trim hit");
        assert!(
            matches!(
                trim_hit.verdict,
                CrossExaminerVerdict::Unknown {
                    reason: AmbiguityReason::TrimCurveBoundary,
                    ..
                }
            ),
            "expected Unknown(TrimCurveBoundary), got {:?}",
            trim_hit.verdict
        );

        // 4. Curved trimmed spherical patch: interior ray certified via 2D Krawczyk,
        //    pole ray (`θ = 0`) honestly reported as `Unknown(SingularPatchJacobian)`!
        let cap = TrimmedSphericalPatch::new(
            "north_band",
            7,
            Point3::new(0.0, 0.0, 0.0),
            1.0,
            [-0.5, 0.5],
            [0.3, 1.2],
        );
        let sphere_ray = [RaySegment::general(
            Point3::new(2.0, 0.0, 2.0),
            Point3::new(0.0, 0.0, 0.0),
        )];
        let sr = cross_examine_trimmed_patches(&[&cap], &sphere_ray, &cfg, cx).expect("cap ok");
        assert!(matches!(sr.verdict, CrossExaminerVerdict::Corroborated { .. }));
        assert_eq!(sr.crossings.len(), 1);
        assert_eq!(sr.crossings[0].orientation, CrossingOrientation::Entering);

        let singular_cap = TrimmedSphericalPatch::new(
            "pole_cap",
            8,
            Point3::new(0.0, 0.0, 0.0),
            1.0,
            [-1.0, 1.0],
            [0.0, 1.0],
        );
        let pole_ray = [RaySegment::general(
            Point3::new(0.0, 0.0, 2.0),
            Point3::new(0.0, 0.0, 0.0),
        )];
        let pr =
            cross_examine_trimmed_patches(&[&singular_cap], &pole_ray, &cfg, cx).expect("pole ok");
        assert!(
            matches!(
                pr.verdict,
                CrossExaminerVerdict::Unknown {
                    reason: AmbiguityReason::SingularPatchJacobian,
                    ..
                }
            ),
            "expected Unknown(SingularPatchJacobian) at pole θ=0, got {:?}",
            pr.verdict
        );
    });
}

// ============================================================================
// REAL NO-MOCK E2E: Sheaf Seam Certificate Cross-Examination & Independence
// ============================================================================

#[test]
fn e2e_sheaf_cross_examination_corroborates_clean_and_falsifies_seeded_pass() {
    let box_chart_a = BoxChart {
        aabb: Aabb::new(Point3::new(-1.0, -1.0, -1.0), Point3::new(1.0, 1.0, 1.0)),
    };
    let box_chart_b = BoxChart {
        aabb: Aabb::new(Point3::new(-1.0, -1.0, -1.0), Point3::new(1.0, 1.0, 1.0)),
    };
    let clean_mesh = make_box_mesh(
        "box_mesh",
        Point3::new(-1.0, -1.0, -1.0),
        Point3::new(1.0, 1.0, 1.0),
        MaterialSides::default(),
    );
    let rays = [
        RaySegment::outside_to_outside(Point3::new(-3.0, 0.23, -0.17), Point3::new(3.0, 0.23, -0.17)),
        RaySegment::outside_to_outside(Point3::new(-0.31, -3.0, 0.19), Point3::new(-0.31, 3.0, 0.19)),
    ];
    let probes = [
        WindingProbe::interior(Point3::new(0.0, 0.0, 0.0)),
        WindingProbe::exterior(Point3::new(2.5, 0.0, 0.0)),
    ];
    let cfg = CrossExaminationConfig {
        audit_seed: 2026_0045,
        ..CrossExaminationConfig::default()
    };

    with_cx(|cx| {
        // Real production sheaf build -> SheafVerdict::Pass!
        let sheaf =
            SheafComplex::from_charts(&[&box_chart_a, &box_chart_b], cx).expect("sheaf build");
        let sheaf_verdict = sheaf.watertightness(1.0e-3).value;
        assert!(
            matches!(sheaf_verdict, SheafVerdict::Pass { .. }),
            "identical box charts should pass sheaf check, got {sheaf_verdict:?}"
        );

        // 1. Clean cross-examination across mesh + two implicit charts corroborates!
        let ok_rep = cross_examine_sheaf_certificate(
            &sheaf_verdict,
            &[&box_chart_a, &box_chart_b],
            Some(&clean_mesh),
            &[],
            &rays,
            &probes,
            &cfg,
            cx,
        )
        .expect("sheaf cross-exam");
        match &ok_rep.verdict {
            CrossExaminerVerdict::Corroborated {
                theorem,
                local_to_global,
                ..
            } => {
                assert_eq!(
                    *theorem,
                    CrossExaminationTheorem::MultiRepresentationCrossAgreement
                );
                // Conjectural cover bridge NEVER mints default continuum authority!
                match local_to_global {
                    LocalToGlobalTheoremStatus::ConjecturalCoverBridge {
                        is_default_authority,
                        ..
                    } => assert!(!is_default_authority),
                    other => panic!("expected ConjecturalCoverBridge, got {other:?}"),
                }
            }
            other => panic!("expected Corroborated, got {other:?}"),
        }
        // Audit evidential independence flags & structured JSONL!
        assert_eq!(ok_rep.independence.verifier_id, CROSS_EXAMINER_VERIFIER_ID);
        assert_eq!(
            ok_rep.independence.verifier_version,
            CROSS_EXAMINER_VERIFIER_VERSION
        );
        assert!(!ok_rep.independence.reuses_sheaf_samples);
        assert!(!ok_rep.independence.reuses_sheaf_candidate_cells);
        assert!(!ok_rep.independence.reuses_sheaf_residuals);
        let jsonl = ok_rep.to_diagnostic_jsonl();
        assert!(jsonl.contains("\"reuses_sheaf_samples\":false"));
        assert!(jsonl.contains("\"verdict\":\"corroborated\""));
        assert!(jsonl.contains("\"audit_seed\":20260045"));

        // 2. Seeded BROKEN SheafVerdict::Pass: pass a flipped mesh or inverted chart
        //    alongside a `SheafVerdict::Pass` (e.g., forged or blind seam certificate)
        //    -> MUST falsify with `SheafPassContradicted` + underlying defect!
        let mut flipped_tris = clean_mesh.triangles().to_vec();
        for t in &mut flipped_tris {
            t.vertices.swap(1, 2);
        }
        let flipped_mesh =
            OrientedBoundaryMesh::new("flipped_box", clean_mesh.vertices().to_vec(), flipped_tris)
                .expect("valid");
        let bad_rep = cross_examine_sheaf_certificate(
            &sheaf_verdict,
            &[&box_chart_a],
            Some(&flipped_mesh),
            &[],
            &rays,
            &probes,
            &cfg,
            cx,
        )
        .expect("bad sheaf cross-exam");
        match &bad_rep.verdict {
            CrossExaminerVerdict::Falsified { defects, .. } => {
                assert_eq!(defects[0].kind, DefectKind::SheafPassContradicted);
                assert!(
                    defects
                        .iter()
                        .any(|d| d.kind == DefectKind::OrientationReversal)
                );
            }
            other => panic!("expected Falsified(SheafPassContradicted), got {other:?}"),
        }

        // 3. Inverted implicit chart vs honest sphere chart (both claiming sphere of R=1)
        //    contradicts a forged `SheafVerdict::Pass`!
        let s_ok = SphereChart {
            center: Point3::new(0.0, 0.0, 0.0),
            radius: 1.0,
        };
        let s_inv = InvertedSphereChart { inner: s_ok };
        let inv_rep = cross_examine_sheaf_certificate(
            &sheaf_verdict,
            &[&s_ok, &s_inv],
            None,
            &[],
            &[RaySegment::outside_to_outside(
                Point3::new(-3.0, 0.0, 0.0),
                Point3::new(3.0, 0.0, 0.0),
            )],
            &[],
            &cfg,
            cx,
        )
        .expect("inverted chart check");
        assert!(matches!(
            &inv_rep.verdict,
            CrossExaminerVerdict::Falsified { defects, .. }
            if defects[0].kind == DefectKind::SheafPassContradicted
                && defects.iter().any(|d| d.kind == DefectKind::ChartSignContradiction || d.kind == DefectKind::OrientationReversal)
        ));

        // 4. `SheafVerdict::Unknown` cannot be promoted to `Corroborated`!
        let unk_verdict = SheafVerdict::Unknown {
            reported_bounds: vec![((0, 1), 0.0, f64::INFINITY)],
        };
        let unk_rep = cross_examine_sheaf_certificate(
            &unk_verdict,
            &[&box_chart_a],
            Some(&clean_mesh),
            &[],
            &rays,
            &probes,
            &cfg,
            cx,
        )
        .expect("unk check");
        assert!(matches!(unk_rep.verdict, CrossExaminerVerdict::Unknown { .. }));
    });
}

// ============================================================================
// G3: Metamorphic Invariances (Rigid Transform, Scaling, Ray Permutation/Reversal)
// ============================================================================

#[test]
fn g3_metamorphic_rigid_transform_scaling_and_ray_reversal() {
    let cube = make_box_mesh(
        "unit_cube",
        Point3::new(-1.0, -1.0, -1.0),
        Point3::new(1.0, 1.0, 1.0),
        MaterialSides::default(),
    );
    let rays = vec![
        RaySegment::outside_to_outside(Point3::new(-3.0, 0.17, -0.29), Point3::new(3.0, 0.17, -0.29)),
        RaySegment::outside_to_outside(Point3::new(0.23, -3.0, 0.31), Point3::new(0.23, 3.0, 0.31)),
    ];
    let cfg = CrossExaminationConfig::default();

    with_cx(|cx| {
        let base = cross_examine_mesh_rays(&cube, &rays, &cfg, cx).expect("base");
        assert!(matches!(base.verdict, CrossExaminerVerdict::Corroborated { .. }));

        // Rigid motion + uniform unit scaling across 6 orders of magnitude (`1e-3`, `1.0`, `1e3`).
        for &scale in &[1.0e-3, 1.0, 1.0e3] {
            let shift = Vec3::new(17.25 * scale, -8.5 * scale, 4.125 * scale);
            let moved_mesh = transform_mesh(&cube, shift, scale);
            let moved_rays: Vec<_> = rays
                .iter()
                .map(|&r| transform_ray(r, shift, scale))
                .collect();
            let moved = cross_examine_mesh_rays(&moved_mesh, &moved_rays, &cfg, cx).expect("moved");
            assert!(matches!(
                moved.verdict,
                CrossExaminerVerdict::Corroborated { .. }
            ));
            assert_eq!(moved.crossings.len(), base.crossings.len());
            for (a, b) in base.crossings.iter().zip(moved.crossings.iter()) {
                assert_eq!(a.orientation, b.orientation);
                assert!(
                    (a.t_interval.midpoint() - b.t_interval.midpoint()).abs() < 1e-11,
                    "rigid+scale changed ray parameter t: {:?} vs {:?}",
                    a.t_interval,
                    b.t_interval
                );
            }

            // Winding invariance under rigid motion + scale!
            let inner_p = rigid_transform_point(Point3::new(0.2 * scale, -0.1 * scale, 0.3 * scale), shift);
            let outer_p = rigid_transform_point(Point3::new(2.5 * scale, 0.0, 0.0), shift);
            let mut work = Default::default();
            let wi = compute_interval_winding(&moved_mesh, inner_p, &cfg.budget, &mut work, cx)
                .expect("wi");
            let wo = compute_interval_winding(&moved_mesh, outer_p, &cfg.budget, &mut work, cx)
                .expect("wo");
            assert_eq!(wi.classification, WindingClassification::CertifiedInteger(1));
            assert_eq!(wo.classification, WindingClassification::CertifiedInteger(0));
        }

        // Ray reversal & permutation: reversing `start <-> end` preserves verdict,
        // maps `t -> 1 - t`, and maps `Entering <-> Exiting` identically!
        let rev_rays: Vec<_> = rays
            .iter()
            .rev()
            .map(|r| RaySegment {
                start: r.end,
                end: r.start,
                endpoints_outside: r.endpoints_outside,
            })
            .collect();
        let rev = cross_examine_mesh_rays(&cube, &rev_rays, &cfg, cx).expect("rev");
        assert!(matches!(rev.verdict, CrossExaminerVerdict::Corroborated { .. }));
        assert_eq!(rev.crossings.len(), base.crossings.len());
        // Ray 0 of `rev` corresponds to ray 1 of `base`, reversed:
        let b1: Vec<_> = base.crossings.iter().filter(|c| c.ray_index == 1).collect();
        let r0: Vec<_> = rev.crossings.iter().filter(|c| c.ray_index == 0).collect();
        assert_eq!(b1.len(), 2);
        assert_eq!(r0.len(), 2);
        assert!((r0[0].t_interval.midpoint() - (1.0 - b1[1].t_interval.midpoint())).abs() < 1e-12);
        assert!((r0[1].t_interval.midpoint() - (1.0 - b1[0].t_interval.midpoint())).abs() < 1e-12);
    });
}

// ============================================================================
// G4 & G5: Hostile Inputs, Budgets, Cancellation, Bitwise Deterministic Replay
// ============================================================================

#[test]
fn g4_g5_cancellation_hostile_inputs_budgets_and_deterministic_replay() {
    let cube = make_box_mesh(
        "unit_cube",
        Point3::new(-1.0, -1.0, -1.0),
        Point3::new(1.0, 1.0, 1.0),
        MaterialSides::default(),
    );
    let sphere = SphereChart {
        center: Point3::new(0.0, 0.0, 0.0),
        radius: 1.0,
    };
    let ray = [RaySegment::outside_to_outside(
        Point3::new(-3.0, 0.13, -0.27),
        Point3::new(3.0, 0.13, -0.27),
    )];
    let cfg = CrossExaminationConfig::default();

    // 1. Pre-cancelled Cx returns Err(Cancelled) with zero partial publication!
    let cancelled_gate = CancelGate::new();
    cancelled_gate.request();
    with_gate_cx(&cancelled_gate, |cx| {
        assert!(matches!(
            cross_examine_mesh_rays(&cube, &ray, &cfg, cx),
            Err(CrossExamineError::Cancelled { .. })
        ));
        assert!(matches!(
            cross_examine_mesh_winding(
                &cube,
                &[WindingProbe::interior(Point3::new(0.0, 0.0, 0.0))],
                &cfg,
                cx
            ),
            Err(CrossExamineError::Cancelled { .. })
        ));
        assert!(matches!(
            cross_examine_chart_rays(&[&sphere], &ray, &cfg, cx),
            Err(CrossExamineError::Cancelled { .. })
        ));
    });

    // 2. Hostile inputs refuse cleanly without panicking in Shewchuk `orient3d`!
    with_cx(|cx| {
        assert!(matches!(
            OrientedBoundaryMesh::new("empty", vec![], vec![]),
            Err(CrossExamineError::EmptyGeometry)
        ));
        assert!(matches!(
            OrientedBoundaryMesh::new(
                "overflow",
                vec![Point3::new(CROSS_EXAMINER_MAX_COORDINATE * 10.0, 0.0, 0.0)],
                vec![OrientedTriangle::new(0, 0, 0)]
            ),
            Err(CrossExamineError::CoordinateOutOfCertifiedDomain { .. })
        ));
        assert!(matches!(
            OrientedBoundaryMesh::new(
                "nan",
                vec![Point3::new(f64::NAN, 0.0, 0.0)],
                vec![OrientedTriangle::new(0, 0, 0)]
            ),
            Err(CrossExamineError::CoordinateOutOfCertifiedDomain { .. })
        ));
        let zero_ray = [RaySegment::general(
            Point3::new(1.0, 2.0, 3.0),
            Point3::new(1.0, 2.0, 3.0),
        )];
        assert!(matches!(
            cross_examine_mesh_rays(&cube, &zero_ray, &cfg, cx),
            Err(CrossExamineError::DegenerateRay { ray_index: 0 })
        ));

        // Tight budget exhaustion yields Unknown(BudgetExhausted), NEVER Corroborated!
        let tiny_cfg = CrossExaminationConfig {
            budget: CrossExaminationBudget {
                max_subdivisions: 2,
                max_chart_evaluations: 10,
                max_predicate_calls: 2,
                max_solid_angle_terms: 2,
                max_witnesses: 16,
                max_depth: 2,
                min_parameter_width: 1e-6,
            },
            verify_mesh_topology: false,
            ..CrossExaminationConfig::default()
        };
        let b_chart = cross_examine_chart_rays(&[&sphere], &ray, &tiny_cfg, cx).expect("ok");
        assert!(matches!(
            b_chart.verdict,
            CrossExaminerVerdict::Unknown {
                reason: AmbiguityReason::BudgetExhausted,
                ..
            }
        ));
        let b_mesh = cross_examine_mesh_rays(&cube, &ray, &tiny_cfg, cx).expect("ok");
        assert!(matches!(
            b_mesh.verdict,
            CrossExaminerVerdict::Unknown {
                reason: AmbiguityReason::BudgetExhausted,
                ..
            }
        ));

        // 3. Bitwise deterministic replay across independent runs!
        let run_a = cross_examine_mesh_rays(&cube, &ray, &cfg, cx).expect("a");
        let run_b = cross_examine_mesh_rays(&cube, &ray, &cfg, cx).expect("b");
        assert_eq!(run_a, run_b);
        assert_eq!(run_a.to_diagnostic_jsonl(), run_b.to_diagnostic_jsonl());
        assert_eq!(run_a.numerical_certificate.kind, NumericalKind::Exact);

        let cr_a = cross_examine_chart_rays(&[&sphere], &ray, &cfg, cx).expect("ca");
        let cr_b = cross_examine_chart_rays(&[&sphere], &ray, &cfg, cx).expect("cb");
        assert_eq!(cr_a, cr_b);
        assert_eq!(cr_a.to_diagnostic_jsonl(), cr_b.to_diagnostic_jsonl());
    });
}
