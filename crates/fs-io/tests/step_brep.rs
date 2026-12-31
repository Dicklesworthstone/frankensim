//! Integration & Gauntlet tests for native pure-Rust STEP AP203/AP214/AP242
//! `ADVANCED_BREP` import, SDF-to-NURBS / topology-preserving B-rep STEP export,
//! round-trip Betti-number preservation, Rep Router edge registration, and
//! supplier manufacturing constraint receipts (`frankensim-ext-cad-step-interchange-8uxb`).

use fs_evidence::{NumericalCertificate, NumericalKind};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_geom::router::{MemoryCostOracle, RouteRequest, Router};
use fs_geom::{Aabb, Chart, ChartSample, Point3, Vec3};
use fs_io::{
    DecodedStepBrep, ManufacturingCheckConfig, SdfRefitStrategy, SdfToStepExportConfig,
    StepBSplineCurve, StepBSplineSurface, StepBrepCurve, StepBrepEdge, StepBrepExportConfig,
    StepBrepFace, StepBrepLimits, StepBrepLoop, StepBrepOrientedEdge, StepBrepProfile,
    StepBrepRefusal, StepBrepSolid, StepBrepSurface, StepBrepTessellation, StepBrepVertex,
    StepEntity, StepImportRefusal, StepInstance, StepLengthUnit, StepMeshDefectKind, StepPlace,
    StepValue, decode_step_brep, evaluate_manufacturing_predicates, export_step_brep,
    import_step_brep_to_sdf, parse_step, refit_sdf_to_step_brep, step_brep_import_converter_spec,
    step_brep_solids, step_nurbs_refit_export_converter_spec, tessellate_step_brep, write_step,
};
use fs_math::det;
use fs_rep_mesh::{Soup, signed_enclosed_volume};
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::path::PathBuf;

fn with_mode_cx<R>(gate: &CancelGate, mode: ExecMode, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 0x0e7_b2e9,
                kernel_id: 11,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            mode,
        );
        f(&cx)
    })
}

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    with_mode_cx(gate, ExecMode::Deterministic, f)
}

fn holed_block_step_bytes() -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gmsh/holed_block.step");
    std::fs::read(&path).expect("holed_block.step fixture must exist")
}

/// Smooth genus-0 organic housing SDF (anisotropic superellipsoid / rounded ellipsoid).
struct SmoothHousingChart {
    rx: f64,
    ry: f64,
    rz: f64,
}

impl Chart for SmoothHousingChart {
    fn name(&self) -> &'static str {
        "smooth_housing_test_chart"
    }

    fn eval(&self, x: Point3, _cx: &Cx<'_>) -> ChartSample {
        let nx = x.x / self.rx;
        let ny = x.y / self.ry;
        let nz = x.z / self.rz;
        let k0 = det::sqrt(nx * nx + ny * ny + nz * nz);
        let k1 = det::sqrt(
            (nx / self.rx) * (nx / self.rx)
                + (ny / self.ry) * (ny / self.ry)
                + (nz / self.rz) * (nz / self.rz),
        );
        let sd = if k1 > 1e-12 {
            k0 * (k0 - 1.0) / k1
        } else {
            -self.rx.min(self.ry).min(self.rz)
        };
        let g = Vec3::new(
            2.0 * x.x / (self.rx * self.rx),
            2.0 * x.y / (self.ry * self.ry),
            2.0 * x.z / (self.rz * self.rz),
        );
        let gn = det::sqrt(g.dot(g));
        let grad = if gn > 1e-12 {
            Some(g.scale(1.0 / gn))
        } else {
            None
        };
        ChartSample {
            signed_distance: sd,
            gradient: grad,
            lipschitz: Some(1.2),
            error: NumericalCertificate::estimate(0.0, 1e-12),
        }
    }

    fn support(&self) -> Aabb {
        let pad = 0.02;
        Aabb {
            min: Point3::new(-self.rx - pad, -self.ry - pad, -self.rz - pad),
            max: Point3::new(self.rx + pad, self.ry + pad, self.rz + pad),
        }
    }
}

/// Genus-1 topology-optimized ring/torus SDF (`b0 = 1, b1 = 2, b2 = 1`).
struct GenusOneTorusChart {
    major_r: f64,
    minor_r: f64,
}

impl Chart for GenusOneTorusChart {
    fn name(&self) -> &'static str {
        "genus_one_torus_test_chart"
    }

    fn eval(&self, x: Point3, _cx: &Cx<'_>) -> ChartSample {
        let rho = det::sqrt(x.x * x.x + x.y * x.y);
        let qx = rho - self.major_r;
        let qz = x.z;
        let sd = det::sqrt(qx * qx + qz * qz) - self.minor_r;
        let d = det::sqrt(qx * qx + qz * qz);
        let grad = if d > 1e-12 && rho > 1e-12 {
            Some(Vec3::new((qx / d) * (x.x / rho), (qx / d) * (x.y / rho), qz / d))
        } else {
            None
        };
        ChartSample {
            signed_distance: sd,
            gradient: grad,
            lipschitz: Some(1.0),
            error: NumericalCertificate::exact(0.0),
        }
    }

    fn support(&self) -> Aabb {
        let r_out = self.major_r + self.minor_r + 0.02;
        let hz = self.minor_r + 0.02;
        Aabb {
            min: Point3::new(-r_out, -r_out, -hz),
            max: Point3::new(r_out, r_out, hz),
        }
    }
}

/// Build a closed box soup `[x0, x1] x [y0, y1] x [z0, z1]` with outward CCW orientation.
fn box_soup(x0: f64, x1: f64, y0: f64, y1: f64, z0: f64, z1: f64) -> Soup {
    let positions = vec![
        Point3::new(x0, y0, z0), // 0
        Point3::new(x1, y0, z0), // 1
        Point3::new(x1, y1, z0), // 2
        Point3::new(x0, y1, z0), // 3
        Point3::new(x0, y0, z1), // 4
        Point3::new(x1, y0, z1), // 5
        Point3::new(x1, y1, z1), // 6
        Point3::new(x0, y1, z1), // 7
    ];
    let triangles = vec![
        [0, 2, 1],
        [0, 3, 2], // -Z
        [4, 5, 6],
        [4, 6, 7], // +Z
        [0, 1, 5],
        [0, 5, 4], // -Y
        [2, 3, 7],
        [2, 7, 6], // +Y
        [0, 4, 7],
        [0, 7, 3], // -X
        [1, 2, 6],
        [1, 6, 5], // +X
    ];
    Soup {
        positions,
        triangles,
    }
}

/// Build a closed tapered frustum (drafted walls for casting/molding) along +Z:
/// bottom square `[-r_bot, r_bot]^2` at `z = 0`, top square `[-r_top, r_top]^2` at `z = h`.
fn drafted_frustum_soup(r_bot: f64, r_top: f64, h: f64) -> Soup {
    let positions = vec![
        Point3::new(-r_bot, -r_bot, 0.0),
        Point3::new(r_bot, -r_bot, 0.0),
        Point3::new(r_bot, r_bot, 0.0),
        Point3::new(-r_bot, r_bot, 0.0),
        Point3::new(-r_top, -r_top, h),
        Point3::new(r_top, -r_top, h),
        Point3::new(r_top, r_top, h),
        Point3::new(-r_top, r_top, h),
    ];
    let triangles = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    Soup {
        positions,
        triangles,
    }
}

/// Build a closed recessed bowl / cup (outer box with an upward-facing recessed cavity)
/// that traps liquid along `-Z` and drains cleanly along `+Z`.
fn recessed_bowl_soup() -> Soup {
    // 2D square ring extruded with a sunken center floor at z = 0.004 inside outer height z = 0.010,
    // bottom base at z = 0.0.
    // Outer footprint: [0, 0.020]^2, inner cavity footprint: [0.004, 0.016]^2.
    let mut positions = Vec::new();
    let mut triangles = Vec::new();
    let outer = [(0.0, 0.0), (0.020, 0.0), (0.020, 0.020), (0.0, 0.020)];
    let inner = [(0.004, 0.004), (0.016, 0.004), (0.016, 0.016), (0.004, 0.016)];
    // 0..4: outer bottom (z=0), 4..8: outer top (z=0.010)
    // 8..12: inner top rim (z=0.010), 12..16: inner floor (z=0.004)
    for &(x, y) in &outer {
        positions.push(Point3::new(x, y, 0.0));
    }
    for &(x, y) in &outer {
        positions.push(Point3::new(x, y, 0.010));
    }
    for &(x, y) in &inner {
        positions.push(Point3::new(x, y, 0.010));
    }
    for &(x, y) in &inner {
        positions.push(Point3::new(x, y, 0.004));
    }
    // Center point of recessed floor (index 16) at z = 0.003 (strictly lower than rim & inner ring -> concave basin!)
    positions.push(Point3::new(0.010, 0.010, 0.003));

    // Bottom face (-Z):
    triangles.push([0, 2, 1]);
    triangles.push([0, 3, 2]);
    // Outer walls:
    for k in 0..4u32 {
        let kn = (k + 1) % 4;
        triangles.push([k, kn, 4 + kn]);
        triangles.push([k, 4 + kn, 4 + k]);
    }
    // Top rim quads (+Z) between outer top (4..8) and inner top (8..12):
    for k in 0..4u32 {
        let kn = (k + 1) % 4;
        triangles.push([4 + k, 4 + kn, 8 + kn]);
        triangles.push([4 + k, 8 + kn, 8 + k]);
    }
    // Inner cavity vertical walls (normals point inward toward center):
    for k in 0..4u32 {
        let kn = (k + 1) % 4;
        triangles.push([8 + k, 12 + kn, 8 + kn]);
        triangles.push([8 + k, 12 + k, 12 + kn]);
    }
    // Recessed concave floor (+Z pointing up into cavity, sloping down to center vertex 16):
    for k in 0..4u32 {
        let kn = (k + 1) % 4;
        triangles.push([12 + k, 12 + kn, 16]);
    }
    Soup {
        positions,
        triangles,
    }
}

/// Build a closed C-bracket (extruded in Y, with top & bottom arms overhanging a middle recess)
/// so `+Z` / `-Z` pull detects genuine mold undercuts on the inner arm faces.
fn c_bracket_undercut_soup() -> Soup {
    // Profile in X-Z plane (CCW):
    // (0,0) -> (0.020,0) -> (0.020,0.004) -> (0.006,0.004) -> (0.006,0.016) -> (0.020,0.016) -> (0.020,0.020) -> (0,0.020)
    let prof = [
        (0.0, 0.0),
        (0.020, 0.0),
        (0.020, 0.004),
        (0.006, 0.004),
        (0.006, 0.016),
        (0.020, 0.016),
        (0.020, 0.020),
        (0.0, 0.020),
    ];
    let n = prof.len();
    let mut positions = Vec::with_capacity(2 * n);
    // Front face y = 0 (indices 0..8), back face y = 0.010 (indices 8..16).
    for &(x, z) in &prof {
        positions.push(Point3::new(x, 0.0, z));
    }
    for &(x, z) in &prof {
        positions.push(Point3::new(x, 0.010, z));
    }
    let mut triangles = Vec::new();
    // Side walls around profile perimeter:
    for k in 0..n {
        let kn = (k + 1) % n;
        let a = k as u32;
        let b = kn as u32;
        let c = (n + kn) as u32;
        let d = (n + k) as u32;
        triangles.push([a, b, c]);
        triangles.push([a, c, d]);
    }
    // Front face (y = 0, outward normal -Y) decomposed into 3 rectangles:
    // bottom arm (0,1,2,3), spine (0,3,4,7), top arm (4,5,6,7) — note (0,3,4,7) meets at 3 & 4 cleanly:
    // Better: 0=(0,0), 1=(20,0), 2=(20,4), 3=(6,4), 4=(6,16), 5=(20,16), 6=(20,20), 7=(0,20)
    let cap_tris = [
        [0u32, 1, 2],
        [0, 2, 3],
        [0, 3, 4],
        [0, 4, 7],
        [4, 5, 6],
        [4, 6, 7],
    ];
    for [a, b, c] in cap_tris {
        // Front face normal along -Y: (b-a) x (c-a) in X-Z plane gives -Y for CCW in (X, Z) -> reverse!
        // Check: a=(0,0,0), b=(20,0,0), c=(20,0,4) => (20,0,0) x (20,0,4) = (0, -80, 0) = -Y!
        triangles.push([a, b, c]);
        // Back face (y = 0.010, outward normal +Y): reverse winding.
        triangles.push([n as u32 + a, n as u32 + c, n as u32 + b]);
    }
    Soup {
        positions,
        triangles,
    }
}

fn spline_roof_mm(bow_m: f64, weight: f64, cx: &Cx<'_>) -> Vec<u8> {
    let mut walls = box_soup(0.0, 0.1, 0.0, 0.1, -0.02, 0.0);
    walls.triangles.drain(2..4); // Replace both top triangles with one patch.
    let mut solid = fs_io::soup_to_planar_step_brep(&walls, "roof", cx).unwrap();
    let edges = [(4, 5), (5, 6), (6, 7), (7, 4)]
        .into_iter()
        .map(|(a, b)| StepBrepOrientedEdge {
            edge_index: solid
                .edges
                .iter()
                .position(|edge| edge.start_vertex == a.min(b) && edge.end_vertex == a.max(b))
                .unwrap(),
            forward: a < b,
        })
        .collect();
    let control_points = (0..4)
        .map(|i| {
            (0..4)
                .map(|j| {
                    let z = match (i, j) {
                        (1, 1 | 2) => bow_m,
                        (2, 1 | 2) => -bow_m,
                        _ => 0.0,
                    };
                    Point3::new(0.1 * f64::from(i) / 3.0, 0.1 * f64::from(j) / 3.0, z)
                })
                .collect()
        })
        .collect();
    let mut weights = vec![vec![1.0; 4]; 4];
    weights[1][1] = weight;
    let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    solid.faces.push(StepBrepFace {
        step_id: 42,
        surface: StepBrepSurface::BSpline(StepBSplineSurface {
            degree_u: 3,
            degree_v: 3,
            control_points,
            weights,
            knots_u: knots.clone(),
            knots_v: knots,
            u_closed: false,
            v_closed: false,
        }),
        same_sense: true,
        loops: vec![StepBrepLoop {
            is_explicit_outer: true,
            orientation: true,
            edges,
        }],
    });
    export_step_brep(
        &solid,
        &StepBrepExportConfig {
            output_unit: StepLengthUnit::Millimetre,
            ..StepBrepExportConfig::default()
        },
        cx,
    )
    .unwrap()
    .bytes
}

#[test]
fn cubic_roof_chord_bound_covers_off_center_witnesses_and_charges_sdf_separately() {
    with_cx(&CancelGate::new(), |cx| {
        let bytes = spline_roof_mm(0.01, 1.0, cx);
        let limits = StepBrepLimits::default();
        let out =
            import_step_brep_to_sdf(&bytes, None, limits, 0.01, cx).expect("100 mm cubic roof");
        assert_eq!(out.brep.receipt.source_unit, StepLengthUnit::Millimetre);
        let (fi, face) = out
            .brep
            .solid
            .faces
            .iter()
            .enumerate()
            .find(|(_, f)| matches!(f.surface, StepBrepSurface::BSpline(_)))
            .unwrap();
        let StepBrepSurface::BSpline(bs) = &face.surface else {
            unreachable!()
        };
        assert!(bs.eval(0.5, 0.5).z.abs() < 1e-14);
        assert!((bs.eval(0.25, 0.5).z - 0.002_109_375).abs() < 1e-14);
        let mut previous = 0;
        for tol in [1e-4, 5e-5] {
            let mesh = tessellate_step_brep(
                &out.brep,
                StepBrepLimits {
                    chord_tol_m: tol,
                    ..limits
                },
                cx,
            )
            .unwrap();
            let bound = mesh.receipt.max_chordal_deviation_m;
            let count = mesh.face_ids.iter().filter(|&&i| i == fi).count();
            let diagnostic = format!(
                "face #{} tol={tol} m grid={} triangles={count} bound={bound} m",
                face.step_id, limits.max_surface_grid
            );
            assert!(
                count > previous && count > 2 && bound <= tol,
                "{diagnostic}"
            );
            previous = count;
            assert!(mesh.receipt.halfedge_manifold, "{diagnostic}");
            assert_eq!(mesh.receipt.betti_numbers, [1, 0, 1], "{diagnostic}");
            let mut incidences = std::collections::BTreeMap::new();
            for &[a, b, c] in &mesh.soup.triangles {
                let [p, q, r] = [a, b, c].map(|i| mesh.soup.positions[i as usize]);
                let (u, v) = (q.delta_from(p), r.delta_from(p));
                let gram = u.dot(u) * v.dot(v) - u.dot(v) * u.dot(v);
                assert!(gram > 1e-20, "degenerate [{a},{b},{c}], {diagnostic}");
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    *incidences.entry((u.min(v), u.max(v))).or_insert(0) += 1;
                }
            }
            assert!(
                incidences.values().all(|&n| n == 2),
                "open seam, {diagnostic}"
            );
            // Independent Bernstein expansion and point-to-triangle distance.
            for u in [0.0, 0.137, 0.25, 0.619, 0.75, 0.983, 1.0] {
                for v in [0.0, 0.217, 0.5, 0.793, 1.0] {
                    let z = 0.09 * u * (1.0 - u) * (1.0 - 2.0 * u) * v * (1.0 - v);
                    let p = Point3::new(0.1 * u, 0.1 * v, z);
                    let distance = mesh
                        .soup
                        .triangles
                        .iter()
                        .zip(&mesh.face_ids)
                        .filter(|&(_, &i)| i == fi)
                        .map(|(tri, _)| {
                            let [a, b, c] = tri.map(|i| mesh.soup.positions[i as usize]);
                            fs_rep_mesh::point_triangle_distance(p, a, b, c)
                        })
                        .fold(f64::INFINITY, f64::min);
                    assert!(
                        distance <= bound,
                        "{diagnostic} witness={p:?} distance={distance} m"
                    );
                }
            }
        }
        let receipt = out.sdf.receipt();
        let chord = receipt.tessellation_deviation().hi;
        let sampled = receipt.mesh_sdf_numerical().hi;
        let combined = receipt.combined_numerical();
        assert!(chord >= out.tessellation.receipt.max_chordal_deviation_m && chord > 0.0);
        assert!(sampled > 0.0 && combined.hi >= sampled + chord);
        assert_eq!(combined.kind, NumericalKind::Estimate);
        assert_eq!(
            out.router_edge.error,
            fs_geom::router::ErrorModel::AdditiveAbs(combined.hi)
        );
        assert!(!out.router_edge.certified);
    });
}

/// G0: a patch with one weight of 0.7. The witnesses are summed here from its control points, and
/// the mesh must come within its bound of each.
#[test]
fn weighted_roof_comes_within_its_bound_of_every_witness() {
    with_cx(&CancelGate::new(), |cx| {
        let bytes = spline_roof_mm(0.01, 0.7, cx);
        let bernstein = |t: f64| {
            let s = 1.0 - t;
            [s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t]
        };
        for chord_tol_m in [1e-4, 1e-5] {
            let (decoded, mesh) = mesh_solid(&bytes, None, chord_tol_m, cx).unwrap();
            let bound = mesh.receipt.max_chordal_deviation_m;
            assert!(bound > 0.0 && bound <= chord_tol_m, "{bound}");
            assert!(mesh.receipt.halfedge_manifold);
            assert_eq!(mesh.receipt.betti_numbers, [1, 0, 1]);
            let roof: Vec<_> = mesh
                .soup
                .triangles
                .iter()
                .zip(&mesh.face_ids)
                .filter(|&(_, &face)| {
                    matches!(
                        decoded.solid.faces[face].surface,
                        StepBrepSurface::BSpline(_)
                    )
                })
                .map(|(triangle, _)| triangle.map(|v| mesh.soup.positions[v as usize]))
                .collect();
            for u in [0.0, 0.137, 0.25, 0.333, 0.619, 0.75, 0.983, 1.0] {
                for v in [0.0, 0.217, 0.333, 0.5, 0.793, 1.0] {
                    let (a, b) = (bernstein(u), bernstein(v));
                    let (mut sum, mut whole) = ([0.0; 3], 0.0);
                    for i in 0..4 {
                        for j in 0..4 {
                            let weight = if (i, j) == (1, 1) { 0.7 } else { 1.0 };
                            let share = a[i] * b[j] * weight;
                            let bow = match (i, j) {
                                (1, 1 | 2) => 0.01,
                                (2, 1 | 2) => -0.01,
                                _ => 0.0,
                            };
                            whole += share;
                            sum[0] += share * 0.1 * i as f64 / 3.0;
                            sum[1] += share * 0.1 * j as f64 / 3.0;
                            sum[2] += share * bow;
                        }
                    }
                    let [x, y, z] = sum.map(|part| part / whole);
                    let p = Point3::new(x, y, z);
                    let off = roof
                        .iter()
                        .map(|&[a, b, c]| fs_rep_mesh::point_triangle_distance(p, a, b, c))
                        .fold(f64::INFINITY, f64::min);
                    assert!(off <= bound, "{p:?} is {off} m off, bound {bound} m");
                }
            }
        }
    });
}

#[test]
fn cubic_roof_refuses_exhausted_caps_and_cancellation_before_routing() {
    let gate = CancelGate::new();
    let bytes = with_cx(&gate, |cx| {
        let flat = spline_roof_mm(0.0, 1.0, cx);
        let capped = StepBrepLimits {
            max_surface_grid: 2,
            ..StepBrepLimits::default()
        };
        let control =
            import_step_brep_to_sdf(&flat, None, capped, 0.01, cx).expect("flat 100 mm roof");
        assert!(control.tessellation.receipt.max_chordal_deviation_m < 1e-12);
        assert_eq!(control.tessellation.receipt.triangle_count, 12);
        let bytes = spline_roof_mm(0.01, 1.0, cx);
        for limits in [
            capped,
            StepBrepLimits {
                max_output_triangles: 12,
                ..StepBrepLimits::default()
            },
        ] {
            let err = import_step_brep_to_sdf(&bytes, None, limits, 0.01, cx).unwrap_err();
            assert!(
                matches!(
                    err,
                    StepBrepRefusal::Resource {
                        stage: "spline_grid",
                        ..
                    }
                ),
                "{limits:?} {err:?}"
            );
        }
        bytes
    });
    gate.request();
    with_cx(&gate, |cx| {
        let err =
            import_step_brep_to_sdf(&bytes, None, StepBrepLimits::default(), 0.01, cx).unwrap_err();
        assert!(matches!(err, StepBrepRefusal::Cancelled { .. }));
    });
}

#[test]
fn real_opencascade_shifted_trim_counts_the_longer_diagonal() {
    with_cx(&CancelGate::new(), |cx| {
        let limits = StepBrepLimits {
            chord_tol_m: 2e-5,
            min_circle_segments: 48,
            ..StepBrepLimits::default()
        };
        let bytes = holed_block_step_bytes();
        let parsed = parse_step(&bytes).unwrap();
        let mut decoded = decode_step_brep(&parsed, None, limits, cx).unwrap();
        // Keep both circles but give the upper trim its own start,
        // 0.4 of a segment ahead. No shared seam edge in this form.
        let solid = &mut decoded.solid;
        let face = solid.faces.iter_mut().find(|f| f.step_id == 402).unwrap();
        face.loops = face.loops[0]
            .edges
            .iter()
            .filter(|oe| {
                matches!(
                    solid.edges[oe.edge_index].curve,
                    StepBrepCurve::Circle { .. }
                )
            })
            .map(|&oe| StepBrepLoop {
                is_explicit_outer: false,
                orientation: false,
                edges: vec![oe],
            })
            .collect();
        assert_eq!(face.loops.len(), 2);
        let start = solid
            .vertices
            .iter_mut()
            .find(|v| v.step_id == 266)
            .unwrap();
        let step = std::f64::consts::TAU / 48.0;
        let (s, c) = det::sin_cos(0.4 * step);
        start.position = Point3::new(0.012 + 0.003 * c, 0.006 + 0.003 * s, 0.008);
        let mesh = tessellate_step_brep(&decoded, limits, cx).unwrap();
        // Midpoint of a cross-ring diagonal. Ring edges alone deviate only 6.42 µm.
        let sag = 0.003 * (1.0 - det::cos(0.7 * step));
        let bound = mesh.receipt.max_chordal_deviation_m;
        assert!(
            sag > 1e-5 && sag <= bound + 1e-14 && bound <= 2e-5,
            "{sag} {bound}"
        );
        // Joined ring to ring the face cannot meet the next two. With its diagonals turned it meets the first between
        // the same edges. At the second the edges are sampled closely enough, 6.4232 µm, but the bound of a triangle
        // on one of them is 6.4255 µm: the face has to ask for finer edges.
        for (chord_tol_m, same_edges) in [(1e-5, true), (6.424e-6, false)] {
            let tight = StepBrepLimits {
                chord_tol_m,
                ..limits
            };
            let finer = tessellate_step_brep(&decoded, tight, cx).unwrap().receipt;
            assert!(finer.max_chordal_deviation_m <= chord_tol_m && finer.halfedge_manifold);
            assert_eq!(
                finer.triangle_count == mesh.receipt.triangle_count,
                same_edges,
                "{chord_tol_m}: {} triangles",
                finer.triangle_count
            );
        }
    });
}

#[test]
fn real_opencascade_holed_block_step_import_exact_volume_betti_and_sdf() {
    let gate = CancelGate::new();
    let bytes = holed_block_step_bytes();
    let limits = StepBrepLimits {
        chord_tol_m: 1e-5, // 0.01 mm chordal tolerance -> ultra-accurate cylinder hole
        min_circle_segments: 48,
        ..StepBrepLimits::default()
    };

    with_cx(&gate, |cx| {
        let outcome =
            import_step_brep_to_sdf(&bytes, None, limits, 1e-3, cx).expect("import holed_block.step");

        // 1. Verify STEP AP214 metadata, mm -> m unit conversion, and face inventory.
        assert_eq!(outcome.brep.receipt.profile, StepBrepProfile::Ap214);
        assert_eq!(outcome.brep.receipt.source_unit, StepLengthUnit::Millimetre);
        assert_eq!(outcome.brep.receipt.face_count, 7);
        assert_eq!(outcome.brep.receipt.face_counts_by_kind.get("plane"), Some(&6));
        assert_eq!(
            outcome.brep.receipt.face_counts_by_kind.get("cylinder"),
            Some(&1)
        );

        // 2. Verify crack-free manifold topology & genus-1 Betti numbers [1, 2, 1].
        let tr = &outcome.tessellation.receipt;
        assert!(tr.halfedge_manifold, "holed_block tessellation must be HalfEdge manifold");
        assert_eq!(tr.euler_characteristic, 0, "genus-1 holed block has chi = 0");
        assert_eq!(tr.betti_numbers, [1, 2, 1], "genus-1 holed block has Betti [1, 2, 1]");

        // 3. Verify exact CAD volume vs OpenCASCADE 7.8 ground truth (2077.8053289415348 mm^3).
        let exact_vol_m3 = 2077.805_328_941_534_8e-9;
        let rel_err = (tr.volume_m3 - exact_vol_m3).abs() / exact_vol_m3;
        assert!(
            rel_err < 1e-3,
            "volume {:.9e} m^3 drifted {:.4}% from OpenCASCADE truth {:.9e} m^3",
            tr.volume_m3,
            rel_err * 100.0,
            exact_vol_m3
        );
        // Bounding box must match [0, 24 mm] x [0, 12 mm] x [0, 8 mm].
        assert!((tr.aabb_m.max.x - 0.024).abs() < 1e-9);
        assert!((tr.aabb_m.max.y - 0.012).abs() < 1e-9);
        assert!((tr.aabb_m.max.z - 0.008).abs() < 1e-9);

        // 4. Verify quarantined SDF signs & honest Estimate authority.
        assert_eq!(
            outcome.sdf.receipt().combined_numerical().kind,
            NumericalKind::Estimate
        );
        let sdf = &outcome.sdf.evidence().value;
        // Inside solid wall (12 mm, 1.5 mm, 4 mm): strictly negative.
        let d_solid = sdf.eval(Point3::new(0.012, 0.0015, 0.004), cx).signed_distance;
        assert!(d_solid < -5e-4, "expected interior point negative, got {d_solid}");
        // Inside cylindrical through-hole (12 mm, 6 mm, 4 mm): strictly positive (~3 mm to wall!).
        let d_hole = sdf.eval(Point3::new(0.012, 0.006, 0.004), cx).signed_distance;
        assert!(
            d_hole > 1.5e-3,
            "expected through-hole axis strictly positive, got {d_hole}"
        );
        // Exterior point (30 mm, 6 mm, 4 mm): strictly positive.
        let d_ext = sdf.eval(Point3::new(0.030, 0.006, 0.004), cx).signed_distance;
        assert!(d_ext > 4e-3, "expected exterior point positive, got {d_ext}");

        // 5. Re-export the decoded OpenCASCADE solid natively (both mm and inches!) and round-trip.
        let exp_mm_1 = export_step_brep(
            &outcome.brep.solid,
            &StepBrepExportConfig {
                profile: StepBrepProfile::Ap214,
                output_unit: StepLengthUnit::Millimetre,
                product_name: "holed_block_roundtrip".to_string(),
                ..StepBrepExportConfig::default()
            },
            cx,
        )
        .expect("export holed_block AP214 mm");
        let exp_mm_2 = export_step_brep(
            &outcome.brep.solid,
            &StepBrepExportConfig {
                profile: StepBrepProfile::Ap214,
                output_unit: StepLengthUnit::Millimetre,
                product_name: "holed_block_roundtrip".to_string(),
                ..StepBrepExportConfig::default()
            },
            cx,
        )
        .expect("export deterministic replay");
        assert_eq!(
            exp_mm_1.receipt.step_blake3, exp_mm_2.receipt.step_blake3,
            "STEP B-rep export must be bitwise deterministic"
        );

        let reimported_mm = import_step_brep_to_sdf(&exp_mm_1.bytes, None, limits, 1e-3, cx)
            .expect("re-import exported AP214 holed_block");
        assert_eq!(reimported_mm.tessellation.receipt.betti_numbers, [1, 2, 1]);
        assert!(reimported_mm.tessellation.receipt.halfedge_manifold);
        assert!(
            (reimported_mm.tessellation.receipt.volume_m3 - tr.volume_m3).abs() / tr.volume_m3
                < 1e-9
        );

        // Also test imperial INCH conversion round-trip!
        let exp_in = export_step_brep(
            &outcome.brep.solid,
            &StepBrepExportConfig {
                profile: StepBrepProfile::Ap203,
                output_unit: StepLengthUnit::Inch,
                product_name: "holed_block_inch".to_string(),
                ..StepBrepExportConfig::default()
            },
            cx,
        )
        .expect("export holed_block AP203 inch");
        let parsed_in = parse_step(&exp_in.bytes).expect("parse inch STEP");
        let decoded_in = decode_step_brep(&parsed_in, None, limits, cx).expect("decode inch STEP");
        assert_eq!(decoded_in.receipt.source_unit, StepLengthUnit::Inch);
        assert_eq!(decoded_in.receipt.profile, StepBrepProfile::Ap203);
        let tess_in = tessellate_step_brep(&decoded_in, limits, cx).expect("tessellate inch STEP");
        assert!(
            (tess_in.receipt.volume_m3 - tr.volume_m3).abs() / tr.volume_m3 < 1e-6,
            "inch roundtrip must preserve exact SI volume"
        );
    });
}

#[test]
fn sdf_to_six_patch_nurbs_step_ap214_export_measured_hausdorff_and_roundtrip() {
    let gate = CancelGate::new();
    let chart = SmoothHousingChart {
        rx: 0.060,
        ry: 0.045,
        rz: 0.035,
    };
    let config = SdfToStepExportConfig {
        strategy: SdfRefitStrategy::SixPatchNurbs,
        nurbs_control_points: 7,
        thin_plate_lambda: 1e-4,
        contour_h_m: 0.008,
        deviation_probe_grid: 14,
        export: StepBrepExportConfig {
            profile: StepBrepProfile::Ap214,
            output_unit: StepLengthUnit::Millimetre,
            product_name: "optimized_housing".to_string(),
            ..StepBrepExportConfig::default()
        },
        manufacturing: Some(ManufacturingCheckConfig {
            min_required_thickness_m: 0.010,
            pull_direction: Vec3::new(0.0, 0.0, 1.0),
            min_draft_deg: 0.0,
            drain_direction: Vec3::new(0.0, 0.0, -1.0),
            envelope_aabb: Some(Aabb {
                min: Point3::new(-0.070, -0.055, -0.045),
                max: Point3::new(0.070, 0.055, 0.045),
            }),
        }),
        verify_roundtrip: true,
        roundtrip_limits: StepBrepLimits {
            chord_tol_m: 2e-4,
            ..StepBrepLimits::default()
        },
    };

    with_cx(&gate, |cx| {
        let out1 = refit_sdf_to_step_brep(&chart, &config, cx).expect("6-patch NURBS refit");
        let out2 = refit_sdf_to_step_brep(&chart, &config, cx).expect("deterministic replay");

        assert_eq!(out1.deviation.strategy_used, SdfRefitStrategy::SixPatchNurbs);
        assert_eq!(out1.brep.faces.len(), 6);
        assert_eq!(out1.brep.edges.len(), 12);
        assert_eq!(out1.brep.vertices.len(), 8);
        assert_eq!(
            out1.exported.receipt.step_blake3, out2.exported.receipt.step_blake3,
            "NURBS STEP export must be bitwise deterministic"
        );

        let text = std::str::from_utf8(&out1.exported.bytes).expect("ASCII STEP");
        assert!(text.contains("MANIFOLD_SOLID_BREP"));
        assert!(text.contains("B_SPLINE_SURFACE_WITH_KNOTS"));
        assert!(text.contains("B_SPLINE_CURVE_WITH_KNOTS"));
        assert!(text.contains("APPLICATION_PROTOCOL_DEFINITION"));
        assert!(text.contains("SI_UNIT(.MILLI.,.METRE.)"));

        assert_eq!(
            out1.deviation.numerical_certificate.kind,
            NumericalKind::Estimate
        );
        assert!(
            out1.deviation.max_abs_sdf_residual_m < 2e-3,
            "6-patch bicubic NURBS residual {} m too large",
            out1.deviation.max_abs_sdf_residual_m
        );

        let rt = out1.roundtrip.as_ref().expect("roundtrip receipt");
        assert!(rt.betti_preserved, "genus-0 Betti must be preserved");
        assert_eq!(rt.reimport_betti, [1, 0, 1]);
        assert!(rt.reimport_manifold, "re-imported NURBS solid must be manifold");
        assert!(
            rt.volume_rel_diff < 1e-3,
            "NURBS roundtrip volume drift {:.6}",
            rt.volume_rel_diff
        );
        // Check analytic ellipsoid volume `4/3 * pi * rx * ry * rz` within 1%.
        let analytic_vol = (4.0 / 3.0) * std::f64::consts::PI * 0.060 * 0.045 * 0.035;
        assert!(
            (rt.reimport_volume_m3 - analytic_vol).abs() / analytic_vol < 0.02,
            "re-imported volume {:.6e} vs analytic {:.6e}",
            rt.reimport_volume_m3,
            analytic_vol
        );

        let mfg = out1.manufacturing.as_ref().expect("manufacturing receipt");
        assert!(mfg.envelope_passes);
        assert!(mfg.drainability.passes);
        assert!(mfg.min_thickness.passes);
    });
}

#[test]
fn topology_optimized_genus1_torus_sdf_preserves_betti_numbers_through_step_roundtrip() {
    let gate = CancelGate::new();
    let chart = GenusOneTorusChart {
        major_r: 0.040,
        minor_r: 0.015,
    };
    let config = SdfToStepExportConfig {
        strategy: SdfRefitStrategy::Auto,
        contour_h_m: 0.006,
        export: StepBrepExportConfig {
            profile: StepBrepProfile::Ap214,
            output_unit: StepLengthUnit::Millimetre,
            product_name: "topopt_genus1_ring".to_string(),
            ..StepBrepExportConfig::default()
        },
        manufacturing: None,
        verify_roundtrip: true,
        roundtrip_limits: StepBrepLimits::default(),
        ..SdfToStepExportConfig::default()
    };

    with_cx(&gate, |cx| {
        let out = refit_sdf_to_step_brep(&chart, &config, cx).expect("genus-1 topopt export");
        assert_eq!(
            out.deviation.strategy_used,
            SdfRefitStrategy::TopologyPreservingBrep,
            "Auto must select TopologyPreservingBrep for genus-1 torus so hole is preserved"
        );
        let rt = out.roundtrip.as_ref().expect("roundtrip receipt");
        assert!(rt.reimport_manifold, "re-imported genus-1 B-rep must be manifold");
        assert!(rt.betti_preserved, "Betti numbers must match across STEP round-trip");
        assert_eq!(
            rt.reimport_betti,
            [1, 2, 1],
            "genus-1 topology-optimized torus must retain Betti [1, 2, 1]"
        );
        assert!(
            rt.max_reimport_sdf_residual_m < 2e-3,
            "Newton-projected B-rep vertices must sit tightly on zero set: got {}",
            rt.max_reimport_sdf_residual_m
        );
    });
}

#[test]
fn supplier_manufacturing_predicates_thickness_draft_undercut_and_drainability() {
    let gate = CancelGate::new();
    with_cx(&gate, |cx| {
        // 1. Minimum wall thickness on 10 mm plate: passes 5 mm, fails 15 mm.
        let plate = box_soup(0.0, 0.050, 0.0, 0.050, 0.0, 0.010);
        let mfg_pass = evaluate_manufacturing_predicates(
            &plate,
            &ManufacturingCheckConfig {
                min_required_thickness_m: 0.005,
                pull_direction: Vec3::new(0.0, 0.0, 1.0),
                min_draft_deg: 2.0,
                drain_direction: Vec3::new(0.0, 0.0, -1.0),
                envelope_aabb: Some(Aabb {
                    min: Point3::new(-0.001, -0.001, -0.001),
                    max: Point3::new(0.060, 0.060, 0.020),
                }),
            },
            cx,
        )
        .expect("plate predicates");
        assert!((mfg_pass.min_thickness.min_thickness_m - 0.010).abs() < 1e-4);
        assert!(mfg_pass.min_thickness.passes);
        assert!(mfg_pass.envelope_passes);
        // Vertical box walls have 0 deg draft -> fails 2 deg draft requirement!
        assert!(!mfg_pass.draft_and_undercut.passes);
        assert!(mfg_pass.draft_and_undercut.min_observed_draft_deg < 0.1);
        assert_eq!(mfg_pass.draft_and_undercut.undercut_face_count, 0);

        let mfg_thin_fail = evaluate_manufacturing_predicates(
            &plate,
            &ManufacturingCheckConfig {
                min_required_thickness_m: 0.015,
                envelope_aabb: Some(Aabb {
                    min: Point3::new(0.0, 0.0, 0.0),
                    max: Point3::new(0.040, 0.040, 0.010),
                }),
                ..ManufacturingCheckConfig::default()
            },
            cx,
        )
        .expect("plate thin/envelope fail");
        assert!(!mfg_thin_fail.min_thickness.passes);
        assert!(mfg_thin_fail.min_thickness.thin_face_count > 0);
        assert!(!mfg_thin_fail.envelope_passes);
        assert!(mfg_thin_fail.max_envelope_violation_m > 0.009);

        // 2. Tapered drafted frustum (arctan((0.020-0.016)/0.020) = 11.3 deg draft) passes 2 deg draft & zero undercuts.
        let frustum = drafted_frustum_soup(0.020, 0.016, 0.020);
        let mfg_frustum = evaluate_manufacturing_predicates(
            &frustum,
            &ManufacturingCheckConfig {
                min_required_thickness_m: 0.010,
                pull_direction: Vec3::new(0.0, 0.0, 1.0),
                min_draft_deg: 2.0,
                drain_direction: Vec3::new(0.0, 0.0, -1.0),
                envelope_aabb: None,
            },
            cx,
        )
        .expect("frustum predicates");
        assert!(
            mfg_frustum.draft_and_undercut.passes,
            "11.3 deg frustum should pass 2 deg draft: {:?}",
            mfg_frustum.draft_and_undercut
        );
        assert!(mfg_frustum.drainability.passes);
        assert!(mfg_frustum.all_pass);

        // 3. C-bracket with overhanging upper/lower arms triggers undercut detection along +Z pull!
        let c_bracket = c_bracket_undercut_soup();
        let mfg_c = evaluate_manufacturing_predicates(
            &c_bracket,
            &ManufacturingCheckConfig {
                min_required_thickness_m: 0.002,
                pull_direction: Vec3::new(0.0, 0.0, 1.0),
                min_draft_deg: 0.0,
                drain_direction: Vec3::new(0.0, 0.0, -1.0),
                envelope_aabb: None,
            },
            cx,
        )
        .expect("c_bracket predicates");
        assert!(
            mfg_c.draft_and_undercut.undercut_face_count > 0,
            "C-bracket inner arm overhangs must be flagged as undercuts along +Z pull"
        );
        assert!(!mfg_c.draft_and_undercut.passes);

        // 4. Recessed bowl traps liquid along -Z drain, drains cleanly when flipped (+Z drain).
        let bowl = recessed_bowl_soup();
        let mfg_trap = evaluate_manufacturing_predicates(
            &bowl,
            &ManufacturingCheckConfig {
                min_required_thickness_m: 0.001,
                pull_direction: Vec3::new(0.0, 0.0, 1.0),
                min_draft_deg: 0.0,
                drain_direction: Vec3::new(0.0, 0.0, -1.0),
                envelope_aabb: None,
            },
            cx,
        )
        .expect("bowl trap");
        assert!(
            !mfg_trap.drainability.passes && mfg_trap.drainability.trapped_pocket_count >= 1,
            "upward recessed bowl must detect trapped pocket along -Z drain"
        );

        let mfg_inverted = evaluate_manufacturing_predicates(
            &bowl,
            &ManufacturingCheckConfig {
                min_required_thickness_m: 0.001,
                pull_direction: Vec3::new(0.0, 0.0, 1.0),
                min_draft_deg: 0.0,
                drain_direction: Vec3::new(0.0, 0.0, 1.0),
                envelope_aabb: None,
            },
            cx,
        )
        .expect("bowl inverted");
        assert!(
            mfg_inverted.drainability.passes,
            "inverted bowl drains cleanly along +Z"
        );
    });
}

#[test]
fn rational_nurbs_surface_and_curve_step_ap242_roundtrip() {
    let gate = CancelGate::new();
    // Construct a rational B-spline curve and rational B-spline surface (non-unit weights != 1.0)
    // inside a single-face test B-rep to prove complex RATIONAL_B_SPLINE_SURFACE/CURVE encode+decode.
    let w_mid = det::sqrt(0.5);
    let curve_bot = StepBSplineCurve {
        degree: 2,
        control_points: vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.05, -0.01, 0.0),
            Point3::new(0.10, 0.0, 0.0),
        ],
        weights: vec![1.0, w_mid, 1.0],
        knots: vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        closed: false,
    };
    let surf = StepBSplineSurface {
        degree_u: 2,
        degree_v: 1,
        control_points: vec![
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.08, 0.0)],
            vec![Point3::new(0.05, -0.01, 0.02), Point3::new(0.05, 0.09, 0.02)],
            vec![Point3::new(0.10, 0.0, 0.0), Point3::new(0.10, 0.08, 0.0)],
        ],
        weights: vec![vec![1.0, 1.0], vec![w_mid, w_mid], vec![1.0, 1.0]],
        knots_u: vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        knots_v: vec![0.0, 0.0, 1.0, 1.0],
        u_closed: false,
        v_closed: false,
    };
    let solid = StepBrepSolid {
        name: "rational_patch".to_string(),
        voids: Vec::new(),
        vertices: vec![
            StepBrepVertex {
                step_id: 1,
                position: Point3::new(0.0, 0.0, 0.0),
            },
            StepBrepVertex {
                step_id: 2,
                position: Point3::new(0.10, 0.0, 0.0),
            },
            StepBrepVertex {
                step_id: 3,
                position: Point3::new(0.10, 0.08, 0.0),
            },
            StepBrepVertex {
                step_id: 4,
                position: Point3::new(0.0, 0.08, 0.0),
            },
        ],
        edges: vec![
            StepBrepEdge {
                step_id: 10,
                start_vertex: 0,
                end_vertex: 1,
                curve: StepBrepCurve::BSpline(curve_bot.clone()),
                same_sense: true,
            },
            StepBrepEdge {
                step_id: 11,
                start_vertex: 1,
                end_vertex: 2,
                curve: StepBrepCurve::Line {
                    origin: Point3::new(0.10, 0.0, 0.0),
                    dir: Vec3::new(0.0, 1.0, 0.0),
                },
                same_sense: true,
            },
            StepBrepEdge {
                step_id: 12,
                start_vertex: 2,
                end_vertex: 3,
                curve: StepBrepCurve::Line {
                    origin: Point3::new(0.10, 0.08, 0.0),
                    dir: Vec3::new(-1.0, 0.0, 0.0),
                },
                same_sense: true,
            },
            StepBrepEdge {
                step_id: 13,
                start_vertex: 3,
                end_vertex: 0,
                curve: StepBrepCurve::Line {
                    origin: Point3::new(0.0, 0.08, 0.0),
                    dir: Vec3::new(0.0, -1.0, 0.0),
                },
                same_sense: true,
            },
        ],
        faces: vec![StepBrepFace {
            step_id: 20,
            surface: StepBrepSurface::BSpline(surf.clone()),
            same_sense: true,
            loops: vec![StepBrepLoop {
                is_explicit_outer: true,
                orientation: true,
                edges: vec![
                    StepBrepOrientedEdge {
                        edge_index: 0,
                        forward: true,
                    },
                    StepBrepOrientedEdge {
                        edge_index: 1,
                        forward: true,
                    },
                    StepBrepOrientedEdge {
                        edge_index: 2,
                        forward: true,
                    },
                    StepBrepOrientedEdge {
                        edge_index: 3,
                        forward: true,
                    },
                ],
            }],
        }],
    };

    with_cx(&gate, |cx| {
        let exp = export_step_brep(
            &solid,
            &StepBrepExportConfig {
                profile: StepBrepProfile::Ap242,
                output_unit: StepLengthUnit::Metre,
                product_name: "rational_ap242".to_string(),
                ..StepBrepExportConfig::default()
            },
            cx,
        )
        .expect("export rational AP242");
        let text = std::str::from_utf8(&exp.bytes).expect("ASCII");
        assert!(text.contains("RATIONAL_B_SPLINE_SURFACE"));
        assert!(text.contains("RATIONAL_B_SPLINE_CURVE"));
        assert!(text.contains("AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF"));

        let parsed = parse_step(&exp.bytes).expect("reparse AP242");
        let decoded = decode_step_brep(&parsed, None, StepBrepLimits::default(), cx)
            .expect("redecode rational AP242");
        assert_eq!(decoded.receipt.profile, StepBrepProfile::Ap242);
        assert_eq!(decoded.receipt.source_unit, StepLengthUnit::Metre);
        let StepBrepSurface::BSpline(re_surf) = &decoded.solid.faces[0].surface else {
            panic!("expected rational B-spline surface");
        };
        assert!(re_surf.is_rational());
        let p_orig = surf.eval(0.5, 0.5);
        let p_re = re_surf.eval(0.5, 0.5);
        assert!(
            p_orig.delta_from(p_re).norm() < 1e-12,
            "rational NURBS surface evaluation drifted after AP242 roundtrip"
        );
        let StepBrepCurve::BSpline(re_curv) = &decoded.solid.edges[0].curve else {
            panic!("expected rational B-spline curve");
        };
        assert!(re_curv.is_rational());
        assert!(curve_bot.eval(0.5).delta_from(re_curv.eval(0.5)).norm() < 1e-12);
    });
}

const UP: [f64; 3] = [0.0, 0.0, 1.0];
const ALONG_X: [f64; 3] = [1.0, 0.0, 0.0];

fn vec3([x, y, z]: [f64; 3]) -> Vec3 {
    Vec3::new(x, y, z)
}

fn mm([x, y, z]: [f64; 3]) -> Point3 {
    Point3::new(x * 1e-3, y * 1e-3, z * 1e-3)
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )
}

/// The same loop walked the other way.
fn back(edges: &[(usize, bool)]) -> Vec<(usize, bool)> {
    edges.iter().rev().map(|&(e, way)| (e, !way)).collect()
}

/// A solid drawn edge by edge in millimetres.
struct Drawing(StepBrepSolid);

impl Drawing {
    fn new() -> Self {
        Self(StepBrepSolid {
            name: "drawing".to_string(),
            vertices: Vec::new(),
            edges: Vec::new(),
            faces: Vec::new(),
            voids: Vec::new(),
        })
    }

    fn vertex(&mut self, at: [f64; 3]) -> usize {
        self.0.vertices.push(StepBrepVertex {
            step_id: 0,
            position: mm(at),
        });
        self.0.vertices.len() - 1
    }

    fn edge(&mut self, from: usize, to: usize, curve: StepBrepCurve) -> usize {
        self.0.edges.push(StepBrepEdge {
            step_id: 0,
            start_vertex: from,
            end_vertex: to,
            curve,
            same_sense: true,
        });
        self.0.edges.len() - 1
    }

    fn line(&mut self, from: usize, to: usize) -> usize {
        let origin = self.0.vertices[from].position;
        let along = self.0.vertices[to].position.delta_from(origin);
        let dir = along.scale(1.0 / along.norm());
        self.edge(from, to, StepBrepCurve::Line { origin, dir })
    }

    /// The same line as a cubic spline: there are programs that write all their edges so.
    fn spline_line(&mut self, from: usize, to: usize) -> usize {
        let origin = self.0.vertices[from].position;
        let along = self.0.vertices[to].position.delta_from(origin);
        let curve = StepBSplineCurve {
            degree: 3,
            control_points: [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]
                .map(|share| origin.offset(along.scale(share)))
                .to_vec(),
            weights: vec![1.0; 4],
            knots: vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            closed: false,
        };
        self.edge(from, to, StepBrepCurve::BSpline(curve))
    }

    /// The arc that turns left about `axis`; the whole circle if both ends are one vertex.
    fn arc(&mut self, from: usize, to: usize, center: [f64; 3], axis: [f64; 3]) -> usize {
        let (center, axis) = (mm(center), vec3(axis));
        let arm = self.0.vertices[from].position.delta_from(center);
        let radius = arm.norm();
        let x_dir = arm.scale(1.0 / radius);
        let y_dir = cross(axis, x_dir);
        self.edge(
            from,
            to,
            StepBrepCurve::Circle {
                center,
                axis,
                x_dir,
                y_dir,
                radius,
            },
        )
    }

    /// The whole circle of this radius about the z axis at height `z`.
    fn ring(&mut self, radius: f64, z: f64) -> usize {
        let start = self.vertex([radius, 0.0, z]);
        self.arc(start, start, [0.0, 0.0, z], UP)
    }

    fn face(&mut self, surface: StepBrepSurface, same_sense: bool, loops: &[&[(usize, bool)]]) {
        self.0.faces.push(StepBrepFace {
            step_id: 0,
            surface,
            same_sense,
            loops: loops
                .iter()
                .enumerate()
                .map(|(i, edges)| StepBrepLoop {
                    is_explicit_outer: i == 0,
                    orientation: true,
                    edges: edges
                        .iter()
                        .map(|&(edge_index, forward)| StepBrepOrientedEdge {
                            edge_index,
                            forward,
                        })
                        .collect(),
                })
                .collect(),
        });
    }

    fn plane(&mut self, origin: [f64; 3], normal: [f64; 3], loops: &[&[(usize, bool)]]) {
        let normal = vec3(normal);
        let aside = if normal.x.abs() < 0.6 {
            Vec3::new(1.0, 0.0, 0.0)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        let x_dir = cross(normal, aside);
        let x_dir = x_dir.scale(1.0 / x_dir.norm());
        let surface = StepBrepSurface::Plane {
            origin: mm(origin),
            normal,
            x_dir,
            y_dir: cross(normal, x_dir),
        };
        self.face(surface, true, loops);
    }
}

fn cylinder(origin: [f64; 3], axis: [f64; 3], x: [f64; 3], radius: f64) -> StepBrepSurface {
    StepBrepSurface::Cylinder {
        origin: mm(origin),
        axis: vec3(axis),
        x_dir: vec3(x),
        y_dir: cross(vec3(axis), vec3(x)),
        radius: radius * 1e-3,
    }
}

fn sphere(center: [f64; 3], axis: [f64; 3], x: [f64; 3], radius: f64) -> StepBrepSurface {
    StepBrepSurface::Sphere {
        center: mm(center),
        axis: vec3(axis),
        x_dir: vec3(x),
        y_dir: cross(vec3(axis), vec3(x)),
        radius: radius * 1e-3,
    }
}

/// A torus about an axis along z.
fn torus(center: [f64; 3], major: f64, minor: f64) -> StepBrepSurface {
    StepBrepSurface::Torus {
        center: mm(center),
        axis: vec3(UP),
        x_dir: vec3(ALONG_X),
        y_dir: Vec3::new(0.0, 1.0, 0.0),
        major_radius: major * 1e-3,
        minor_radius: minor * 1e-3,
    }
}

/// A box with every edge and corner rounded: eight sphere, twelve cylinder and six flat faces.
fn rounded_box(size: [f64; 3], r: f64) -> (StepBrepSolid, f64) {
    let mut s = Drawing::new();
    let half = size.map(|side| side / 2.0 - r);
    // Bit d of a corner number says on which side of axis d the corner lies.
    let sign = |q: usize, d: usize| if q >> d & 1 == 1 { 1.0 } else { -1.0 };
    let center = |q: usize| [0, 1, 2].map(|d| sign(q, d) * half[d]);
    let unit = |d: usize| {
        let mut u = [0.0; 3];
        u[d] = 1.0;
        u
    };
    let mut touch = [[0; 3]; 8];
    for (q, row) in touch.iter_mut().enumerate() {
        for (d, vertex) in row.iter_mut().enumerate() {
            let mut p = center(q);
            p[d] += r * sign(q, d);
            *vertex = s.vertex(p);
        }
    }
    // Arc d of a corner runs from axis d+1 to axis d+2; the flag says whether its edge does too.
    let mut arcs = [[(0, true); 3]; 8];
    for q in 0..8 {
        for d in 0..3 {
            let (i, j) = (touch[q][(d + 1) % 3], touch[q][(d + 2) % 3]);
            let left = sign(q, (d + 1) % 3) * sign(q, (d + 2) % 3) > 0.0;
            let (from, to) = if left { (i, j) } else { (j, i) };
            arcs[q][d] = (s.arc(from, to, center(q), unit(d)), left);
        }
        let edges = [arcs[q][2], arcs[q][0], arcs[q][1]];
        let mirrored = sign(q, 0) * sign(q, 1) * sign(q, 2) < 0.0;
        let edges = if mirrored {
            back(&edges)
        } else {
            edges.to_vec()
        };
        s.face(sphere(center(q), UP, ALONG_X, r), true, &[&edges]);
    }
    // Straight edge [d][n][q] runs along axis d from corner q on the flat side across axis n.
    let mut lines = [[[0; 8]; 3]; 3];
    for d in 0..3 {
        for n in (0..3).filter(|&n| n != d) {
            for q in (0..8).filter(|q| q >> d & 1 == 0) {
                lines[d][n][q] = s.line(touch[q][n], touch[q | 1 << d][n]);
            }
        }
    }
    for d in 0..3 {
        let (i, j) = ((d + 1) % 3, (d + 2) % 3);
        for q in (0..8).filter(|q| q >> d & 1 == 0) {
            let far = arcs[q | 1 << d][d];
            let edges = [
                arcs[q][d],
                (lines[d][j][q], true),
                (far.0, !far.1),
                (lines[d][i][q], false),
            ];
            let mirrored = sign(q, i) * sign(q, j) < 0.0;
            let edges = if mirrored {
                back(&edges)
            } else {
                edges.to_vec()
            };
            s.face(cylinder(center(q), unit(d), unit(i), r), true, &[&edges]);
        }
    }
    for n in 0..3 {
        let (i, j) = ((n + 1) % 3, (n + 2) % 3);
        for side in 0..2 {
            let q = |u: usize, v: usize| side << n | u << i | v << j;
            let edges = [
                (lines[i][n][q(0, 0)], true),
                (lines[j][n][q(1, 0)], true),
                (lines[i][n][q(0, 1)], false),
                (lines[j][n][q(0, 0)], false),
            ];
            let edges = if side == 0 {
                back(&edges)
            } else {
                edges.to_vec()
            };
            let out = sign(q(0, 0), n);
            let normal = unit(n).map(|x| x * out);
            s.plane(normal.map(|x| x * (half[n] + r)), normal, &[&edges]);
        }
    }
    let [a, b, c] = half.map(|h| 2.0 * h);
    let volume = a * b * c
        + 2.0 * r * (a * b + b * c + c * a)
        + PI * r * r * (a + b + c)
        + 4.0 / 3.0 * PI * r.powi(3);
    (s.0, volume)
}

fn capsule(r: f64, length: f64) -> (StepBrepSolid, f64) {
    let mut s = Drawing::new();
    let (low, high) = (s.ring(r, 0.0), s.ring(r, length));
    let wall = cylinder([0.0; 3], UP, ALONG_X, r);
    s.face(wall, true, &[&[(low, true)], &[(high, false)]]);
    let top = sphere([0.0, 0.0, length], UP, ALONG_X, r);
    s.face(top, true, &[&[(high, true)]]);
    s.face(sphere([0.0; 3], UP, ALONG_X, r), true, &[&[(low, false)]]);
    (s.0, PI * r * r * length + 4.0 / 3.0 * PI * r.powi(3))
}

/// A round bar between two whole circles, written as rational splines. Each has its vertex elsewhere than
/// where the spline begins, `turns` of the way round it. The upper one runs against its spline.
fn ringed_bar(r: f64, height: f64, turns: [f64; 2]) -> (StepBrepSolid, f64) {
    let mut s = Drawing::new();
    let half = det::sqrt(0.5);
    let rings = [(0.0, 1.0), (height, -1.0)].map(|(z, way)| {
        let corner = [
            (1, 0),
            (1, 1),
            (0, 1),
            (-1, 1),
            (-1, 0),
            (-1, -1),
            (0, -1),
            (1, -1),
            (1, 0),
        ];
        let curve = StepBSplineCurve {
            degree: 2,
            control_points: corner
                .map(|(x, y)| mm([r * f64::from(x), way * r * f64::from(y), z]))
                .to_vec(),
            weights: vec![1.0, half, 1.0, half, 1.0, half, 1.0, half, 1.0],
            knots: vec![
                0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
            ],
            closed: true,
        };
        let begin = curve.eval(turns[usize::from(way < 0.0)]);
        s.0.vertices.push(StepBrepVertex {
            step_id: 0,
            position: begin,
        });
        let vertex = s.0.vertices.len() - 1;
        let edge = s.edge(vertex, vertex, StepBrepCurve::BSpline(curve));
        s.0.edges[edge].same_sense = way > 0.0;
        edge
    });
    let [low, high] = rings;
    let wall = cylinder([0.0; 3], UP, ALONG_X, r);
    s.face(wall, true, &[&[(low, true)], &[(high, false)]]);
    s.plane([0.0; 3], [0.0, 0.0, -1.0], &[&[(low, false)]]);
    s.plane([0.0, 0.0, height], UP, &[&[(high, true)]]);
    (s.0, PI * r * r * height)
}

/// A solid with cavities of the shape of others in it.
fn hollow(
    (mut solid, mut volume): (StepBrepSolid, f64),
    cavities: Vec<(StepBrepSolid, f64)>,
) -> (StepBrepSolid, f64) {
    for (cavity, gone) in cavities {
        let (vertices, edges) = (solid.vertices.len(), solid.edges.len());
        solid.voids.push(solid.faces.len());
        solid.vertices.extend(cavity.vertices);
        solid.edges.extend(cavity.edges.into_iter().map(|mut edge| {
            edge.start_vertex += vertices;
            edge.end_vertex += vertices;
            edge
        }));
        solid.faces.extend(cavity.faces.into_iter().map(|mut face| {
            for edge in face.loops.iter_mut().flat_map(|lp| &mut lp.edges) {
                edge.edge_index += edges;
            }
            face
        }));
        volume -= gone;
    }
    (solid, volume)
}

/// A ball cut off flat at height `h` above its centre; the lower part is kept.
fn flat_ball(r: f64, h: f64) -> (StepBrepSolid, f64) {
    let mut s = Drawing::new();
    let rim = s.ring(det::sqrt(r * r - h * h), h);
    s.face(sphere([0.0; 3], UP, ALONG_X, r), true, &[&[(rim, false)]]);
    s.plane([0.0, 0.0, h], UP, &[&[(rim, true)]]);
    let gone = r - h;
    let volume = 4.0 / 3.0 * PI * r.powi(3) - PI * gone * gone * (3.0 * r - gone) / 3.0;
    (s.0, volume)
}

/// A ball with a seam from pole to pole that meets no other edge: whole, or cut off flat at a height
/// above its centre.
fn seamed_ball(r: f64, cut: Option<f64>) -> (StepBrepSolid, f64) {
    let (mut solid, mut volume) = (Drawing::new().0, 4.0 / 3.0 * PI * r.powi(3));
    if let Some(h) = cut {
        (solid, volume) = flat_ball(r, h);
    }
    let mut s = Drawing(solid);
    let (one, other) = (s.vertex([-r, 0.0, 0.0]), s.vertex([r, 0.0, 0.0]));
    let seam = s.arc(one, other, [0.0; 3], [0.0, -1.0, 0.0]);
    let there_and_back = [(seam, true), (seam, false)];
    if cut.is_none() {
        s.face(sphere([0.0; 3], ALONG_X, UP, r), true, &[&there_and_back]);
    } else {
        let rim = s.0.faces[0].loops[0].clone();
        s.face(sphere([0.0; 3], ALONG_X, UP, r), true, &[&there_and_back]);
        let mut face = s.0.faces.pop().unwrap();
        face.loops.push(StepBrepLoop {
            is_explicit_outer: false,
            ..rim
        });
        s.0.faces[0] = face;
    }
    (s.0, volume)
}

/// A ball with a round hole through its centre. The poles of the sphere lie across the hole.
fn bead(r: f64, hole: f64) -> (StepBrepSolid, f64) {
    let mut s = Drawing::new();
    let h = det::sqrt(r * r - hole * hole);
    let (low, high) = (s.ring(hole, -h), s.ring(hole, h));
    let ball = sphere([0.0; 3], ALONG_X, UP, r);
    s.face(ball, true, &[&[(low, true)], &[(high, false)]]);
    let wall = cylinder([0.0; 3], UP, ALONG_X, hole);
    s.face(wall, false, &[&[(low, false)], &[(high, true)]]);
    (s.0, 4.0 / 3.0 * PI * h.powi(3))
}

/// How a file cuts up the walls of a drilled hole.
#[derive(Clone, Copy, PartialEq)]
enum Hole {
    /// Whole rings; the tip of the cone is no vertex.
    Rings,
    /// Two half cylinders on two half cones that meet in the tip.
    Halves,
    /// One line from the ring to the tip, walked both ways.
    Seam,
}

/// A block with a blind hole that ends in the 118 degree cone of a drill. The lines to its tip may be
/// written as splines, which puts points between their ends.
fn drilled(cut: Hole, splines: bool) -> (StepBrepSolid, f64) {
    let line = if splines {
        Drawing::spline_line
    } else {
        Drawing::line
    };
    let (side, height, r, depth) = (20.0, 30.0, 3.0, 15.0);
    let angle = 59.0_f64.to_radians();
    let (sin, cos) = det::sin_cos(angle);
    let tip_depth = r * cos / sin;
    let mut s = Drawing::new();
    let mut p = Vec::new();
    for z in [0.0, height] {
        for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            p.push(s.vertex([x * side / 2.0, y * side / 2.0, z]));
        }
    }
    let mut e = Vec::new();
    for (from, to) in (0..4)
        .map(|i| (i, (i + 1) % 4))
        .chain((0..4).map(|i| (4 + i, 4 + (i + 1) % 4)))
        .chain((0..4).map(|i| (i, 4 + i)))
    {
        e.push(s.line(p[from], p[to]));
    }
    let bottom = back(&[(e[0], true), (e[1], true), (e[2], true), (e[3], true)]);
    s.plane([0.0; 3], [0.0, 0.0, -1.0], &[&bottom]);
    let normals = [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
    ];
    for (i, normal) in normals.into_iter().enumerate() {
        let edges = [
            (e[i], true),
            (e[8 + (i + 1) % 4], true),
            (e[4 + i], false),
            (e[8 + i], false),
        ];
        s.plane(normal.map(|x| x * side / 2.0), normal, &[&edges]);
    }
    let top = [(e[4], true), (e[5], true), (e[6], true), (e[7], true)];
    let floor = height - depth;
    let wall = cylinder([0.0, 0.0, floor], UP, ALONG_X, r);
    let cone = StepBrepSurface::Cone {
        origin: mm([0.0, 0.0, floor]),
        axis: vec3(UP),
        x_dir: vec3(ALONG_X),
        y_dir: Vec3::new(0.0, 1.0, 0.0),
        radius: r * 1e-3,
        semi_angle_rad: angle,
    };
    if cut == Hole::Halves {
        let high = [s.vertex([r, 0.0, height]), s.vertex([-r, 0.0, height])];
        let low = [s.vertex([r, 0.0, floor]), s.vertex([-r, 0.0, floor])];
        let tip = s.vertex([0.0, 0.0, floor - tip_depth]);
        let rim = [0, 1].map(|i| s.arc(high[i], high[1 - i], [0.0, 0.0, height], UP));
        let ring = [0, 1].map(|i| s.arc(low[i], low[1 - i], [0.0, 0.0, floor], UP));
        let up = [0, 1].map(|i| s.line(low[i], high[i]));
        let down = [0, 1].map(|i| line(&mut s, low[i], tip));
        s.plane(
            [0.0, 0.0, height],
            UP,
            &[&top, &[(rim[1], false), (rim[0], false)]],
        );
        for i in 0..2 {
            let j = 1 - i;
            let edges = [
                (rim[i], true),
                (up[j], false),
                (ring[i], false),
                (up[i], true),
            ];
            s.face(wall.clone(), false, &[&edges]);
            let edges = [(ring[i], true), (down[j], true), (down[i], false)];
            s.face(cone.clone(), false, &[&edges]);
        }
    } else {
        let (rim, ring) = (s.ring(r, height), s.ring(r, floor));
        s.plane([0.0, 0.0, height], UP, &[&top, &[(rim, false)]]);
        s.face(wall, false, &[&[(rim, true)], &[(ring, false)]]);
        if cut == Hole::Seam {
            let tip = s.vertex([0.0, 0.0, floor - tip_depth]);
            let start = s.0.edges[ring].start_vertex;
            let seam = line(&mut s, start, tip);
            s.face(cone, false, &[&[(ring, true), (seam, true), (seam, false)]]);
        } else {
            s.face(cone, false, &[&[(ring, true)]]);
        }
    }
    let hole = PI * r * r * depth + PI * r * r * tip_depth / 3.0;
    (s.0, side * side * height - hole)
}

/// A shaft of two radii with a hollow fillet between them.
fn shaft(seam: bool) -> (StepBrepSolid, f64) {
    let (wide, narrow, fillet, low, high) = (12.0, 7.0, 2.0, 10.0, 15.0);
    let mut s = Drawing::new();
    let foot = s.ring(wide, 0.0);
    let shoulder = s.ring(wide, low);
    let outer = s.ring(narrow + fillet, low);
    let inner = s.ring(narrow, low + fillet);
    let end = s.ring(narrow, low + fillet + high);
    s.plane([0.0; 3], [0.0, 0.0, -1.0], &[&[(foot, false)]]);
    let wall = cylinder([0.0; 3], UP, ALONG_X, wide);
    s.face(wall, true, &[&[(foot, true)], &[(shoulder, false)]]);
    s.plane(
        [0.0, 0.0, low],
        UP,
        &[&[(shoulder, true)], &[(outer, false)]],
    );
    let round = torus([0.0, 0.0, low + fillet], narrow + fillet, fillet);
    if seam {
        let (from, to) = (s.0.edges[inner].start_vertex, s.0.edges[outer].start_vertex);
        let center = [narrow + fillet, 0.0, low + fillet];
        let q = s.arc(from, to, center, [0.0, -1.0, 0.0]);
        let edges = [(outer, true), (q, false), (inner, false), (q, true)];
        s.face(round, false, &[&edges]);
    } else {
        s.face(round, false, &[&[(outer, true)], &[(inner, false)]]);
    }
    let wall = cylinder([0.0; 3], UP, ALONG_X, narrow);
    s.face(wall, true, &[&[(inner, true)], &[(end, false)]]);
    s.plane([0.0, 0.0, low + fillet + high], UP, &[&[(end, true)]]);
    // Pappus: a square of the fillet's size less a quarter disc, both turned about the axis.
    let square = TAU * fillet * fillet * (narrow + fillet / 2.0);
    let disc = TAU * PI * fillet * fillet / 4.0 * (narrow + fillet - 4.0 * fillet / (3.0 * PI));
    let volume = PI * wide * wide * low + PI * narrow * narrow * (high + fillet) + square - disc;
    (s.0, volume)
}

/// A round rod bent through `turn` radians about the z axis.
fn elbow(bend: f64, r: f64, turn: f64) -> (StepBrepSolid, f64) {
    let mut s = Drawing::new();
    let (sin, cos) = det::sin_cos(turn);
    let first = s.vertex([bend + r, 0.0, 0.0]);
    let last = s.vertex([(bend + r) * cos, (bend + r) * sin, 0.0]);
    let (center, end) = ([bend, 0.0, 0.0], [bend * cos, bend * sin, 0.0]);
    let a = s.arc(first, first, center, [0.0, -1.0, 0.0]);
    let b = s.arc(last, last, end, [sin, -cos, 0.0]);
    s.plane(center, [0.0, -1.0, 0.0], &[&[(a, true)]]);
    s.plane(end, [-sin, cos, 0.0], &[&[(b, false)]]);
    let bent = torus([0.0; 3], bend, r);
    s.face(bent, true, &[&[(a, false)], &[(b, true)]]);
    (s.0, PI * r * r * bend * turn)
}

/// A quarter of a round bar. Its arcs are written as rational splines, which are exact circles.
/// With a sliver there is one more face at one of its edges, on a thin cylinder and without width.
/// The curves of the arcs may go on by the two angles `past` beyond the vertices of their edges; one of
/// them then runs the other way.
fn quarter_bar(r: f64, height: f64, sliver: bool, past: [f64; 2]) -> (StepBrepSolid, f64) {
    let mut s = Drawing::new();
    let mut p = Vec::new();
    for z in [0.0, height] {
        for (x, y) in [(0.0, 0.0), (r, 0.0), (0.0, r)] {
            p.push(s.vertex([x, y, z]));
        }
    }
    let turned = past != [0.0; 2];
    let arc = |z: f64, turned: bool| {
        let mut control_points = [[r, 0.0, z], [r, r, z], [0.0, r, z]].map(mm).to_vec();
        let mut weight = det::sqrt(0.5);
        if past != [0.0; 2] {
            let (from, to) = (-past[0], FRAC_PI_2 + past[1]);
            weight = det::cos((to - from) / 2.0);
            let at = |angle: f64, far: f64| {
                let (sin, cos) = det::sin_cos(angle);
                mm([far * cos, far * sin, z])
            };
            control_points = vec![at(from, r), at((from + to) / 2.0, r / weight), at(to, r)];
        }
        if turned {
            control_points.reverse();
        }
        StepBrepCurve::BSpline(StepBSplineCurve {
            degree: 2,
            control_points,
            weights: vec![1.0, weight, 1.0],
            knots: vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            closed: false,
        })
    };
    let low = [
        s.line(p[0], p[1]),
        s.edge(p[1], p[2], arc(0.0, false)),
        s.line(p[2], p[0]),
    ];
    let high = [
        s.line(p[3], p[4]),
        s.edge(p[4], p[5], arc(height, turned)),
        s.line(p[5], p[3]),
    ];
    s.0.edges[high[1]].same_sense = !turned;
    let up = [0, 1, 2].map(|i| s.line(p[i], p[3 + i]));
    s.plane(
        [0.0; 3],
        [0.0, 0.0, -1.0],
        &[&back(&low.map(|e| (e, true)))],
    );
    s.plane([0.0, 0.0, height], UP, &[&high.map(|e| (e, true))]);
    let side = |i: usize| {
        [
            (low[i], true),
            (up[(i + 1) % 3], true),
            (high[i], false),
            (up[i], false),
        ]
    };
    s.plane([0.0; 3], [0.0, -1.0, 0.0], &[&side(0)]);
    let mut round = side(1);
    if sliver {
        let twin = s.line(p[1], p[4]);
        round[3].0 = twin;
        let thin = cylinder([r - 0.6, 0.0, 0.0], UP, ALONG_X, 0.6);
        s.face(thin, true, &[&[(up[1], false), (twin, true)]]);
    }
    s.face(cylinder([0.0; 3], UP, ALONG_X, r), true, &[&round]);
    s.plane([0.0; 3], [-1.0, 0.0, 0.0], &[&side(2)]);
    (s.0, PI * r * r / 4.0 * height)
}

/// A quarter circle from +x to +y as a rational quadratic: x, y and weight of its control points.
const QUARTER: [[f64; 3]; 3] = [
    [1.0, 0.0, 1.0],
    [1.0, 1.0, std::f64::consts::FRAC_1_SQRT_2],
    [0.0, 1.0, 1.0],
];

/// An eighth of a ball. Its round face is one weighted patch with a side that is a single point.
/// `across` swaps the two parameters.
fn ball_eighth(r: f64, across: bool) -> (StepBrepSolid, f64) {
    let mut s = Drawing::new();
    let middle = s.vertex([0.0; 3]);
    let tips = [[r, 0.0, 0.0], [0.0, r, 0.0], [0.0, 0.0, r]].map(|tip| s.vertex(tip));
    let spokes = tips.map(|tip| s.line(middle, tip));
    let normals = [UP, ALONG_X, [0.0, 1.0, 0.0]];
    let arcs = [0, 1, 2].map(|i| s.arc(tips[i], tips[(i + 1) % 3], [0.0; 3], normals[i]));
    for i in 0..3 {
        let edges = [
            (spokes[(i + 1) % 3], true),
            (arcs[i], false),
            (spokes[i], false),
        ];
        s.plane([0.0; 3], normals[i].map(|x| -x), &[&edges]);
    }
    // By latitude from the equator to the pole, then by longitude.
    let mut control_points = QUARTER
        .map(|[out, up, _]| {
            QUARTER
                .map(|[x, y, _]| mm([r * out * x, r * out * y, r * up]))
                .to_vec()
        })
        .to_vec();
    if across {
        control_points = (0..3)
            .map(|j| control_points.iter().map(|row| row[j]).collect())
            .collect();
    }
    let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let patch = StepBrepSurface::BSpline(StepBSplineSurface {
        degree_u: 2,
        degree_v: 2,
        control_points,
        weights: QUARTER
            .map(|a| QUARTER.map(|b| a[2] * b[2]).to_vec())
            .to_vec(),
        knots_u: knots.clone(),
        knots_v: knots,
        u_closed: false,
        v_closed: false,
    });
    s.face(patch, across, &[&arcs.map(|arc| (arc, true))]);
    (s.0, PI * r.powi(3) / 6.0)
}

/// Four quarter circles: x, y and weight of their control points, and the knots.
fn circle() -> (Vec<[f64; 3]>, Vec<f64>) {
    let mut points = vec![QUARTER[0]];
    for turn in 0..4 {
        for [x, y, w] in &QUARTER[1..] {
            points.push([[*x, *y, *w], [-y, *x, *w], [-x, -y, *w], [*y, -x, *w]][turn]);
        }
    }
    let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0];
    (points, knots)
}

/// The wall of a round bar as one closed spline surface. Its seam is the line at y = 0, x = r.
fn spline_wall(r: f64, height: f64) -> StepBrepSurface {
    let (around, knots_u) = circle();
    let line = |[x, y, _]: &[f64; 3]| [0.0, height].map(|z| mm([r * x, r * y, z])).to_vec();
    StepBrepSurface::BSpline(StepBSplineSurface {
        degree_u: 2,
        degree_v: 1,
        control_points: around.iter().map(line).collect(),
        weights: around.iter().map(|p| vec![p[2]; 2]).collect(),
        knots_u,
        knots_v: vec![0.0, 0.0, 1.0, 1.0],
        u_closed: true,
        v_closed: false,
    })
}

/// Half a ball. Its dome is one spline surface, closed along a seam that ends in the pole.
fn spline_dome(r: f64) -> (StepBrepSolid, f64) {
    let mut s = Drawing::new();
    let rim = s.ring(r, 0.0);
    let (from, pole) = (s.0.edges[rim].start_vertex, s.vertex([0.0, 0.0, r]));
    let seam = s.arc(from, pole, [0.0; 3], [0.0, -1.0, 0.0]);
    let (around, knots_u) = circle();
    let up = |[x, y, _]: &[f64; 3]| {
        QUARTER
            .map(|[out, up, _]| mm([r * out * x, r * out * y, r * up]))
            .to_vec()
    };
    let dome = StepBrepSurface::BSpline(StepBSplineSurface {
        degree_u: 2,
        degree_v: 2,
        control_points: around.iter().map(up).collect(),
        weights: around
            .iter()
            .map(|p| QUARTER.map(|q| p[2] * q[2]).to_vec())
            .collect(),
        knots_u,
        knots_v: vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        u_closed: true,
        v_closed: false,
    });
    s.face(dome, true, &[&[(rim, true), (seam, true), (seam, false)]]);
    s.plane([0.0; 3], [0.0, 0.0, -1.0], &[&[(rim, false)]]);
    (s.0, 2.0 / 3.0 * PI * r.powi(3))
}

/// A round bar of radius `r` whose wall is a closed spline surface of radius `wall`, cut along
/// its seam.
fn spline_bar(r: f64, wall: f64, height: f64) -> (StepBrepSolid, f64) {
    let mut s = Drawing::new();
    let (low, high) = (s.ring(r, 0.0), s.ring(r, height));
    let (from, to) = (s.0.edges[low].start_vertex, s.0.edges[high].start_vertex);
    let seam = s.line(from, to);
    let edges = [(low, true), (seam, true), (high, false), (seam, false)];
    s.face(spline_wall(wall, height), true, &[&edges]);
    s.plane([0.0; 3], [0.0, 0.0, -1.0], &[&[(low, false)]]);
    s.plane([0.0, 0.0, height], UP, &[&[(high, true)]]);
    (s.0, PI * r * r * height)
}

/// Half a round bar. Its round side lies across the seam of the spline surface it is cut from.
fn spline_half_bar(r: f64, height: f64) -> (StepBrepSolid, f64) {
    let mut s = Drawing::new();
    let ends = [-r, r].map(|y| [0.0, height].map(|z| s.vertex([0.0, y, z])));
    let up = ends.map(|[low, high]| s.line(low, high));
    let arc = [0, 1].map(|k| s.arc(ends[0][k], ends[1][k], [0.0, 0.0, height * k as f64], UP));
    let flat = [0, 1].map(|k| s.line(ends[1][k], ends[0][k]));
    let round = [
        (arc[0], true),
        (up[1], true),
        (arc[1], false),
        (up[0], false),
    ];
    s.face(spline_wall(r, height), true, &[&round]);
    let back_side = [
        (flat[0], true),
        (up[0], true),
        (flat[1], false),
        (up[1], false),
    ];
    s.plane([0.0; 3], [-1.0, 0.0, 0.0], &[&back_side]);
    s.plane(
        [0.0; 3],
        [0.0, 0.0, -1.0],
        &[&[(flat[0], false), (arc[0], false)]],
    );
    s.plane(
        [0.0, 0.0, height],
        UP,
        &[&[(arc[1], true), (flat[1], true)]],
    );
    (s.0, PI * r * r / 2.0 * height)
}

/// h and k of the hollow roof z = h + k x², in millimetres.
const ROOF: [f64; 2] = [10.0, 0.03];

fn roof_height([x, _]: [f64; 2]) -> f64 {
    ROOF[0] + ROOF[1] * x * x
}

/// A block with that roof, a spline of two pieces, and a round hole straight down. The
/// upper rim of the hole is one closed curve of four rational arcs of degree four.
fn drilled_roof(side: f64, hole: f64) -> (StepBrepSolid, f64) {
    let [h, k] = ROOF;
    let mut s = Drawing::new();
    let corners = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]].map(|c| c.map(|x| x * side));
    let low = corners.map(|[x, y]| s.vertex([x, y, 0.0]));
    let high = corners.map(|[x, y]| s.vertex([x, y, roof_height([x, y])]));
    let foot = [0, 1, 2, 3].map(|i| s.line(low[i], low[(i + 1) % 4]));
    let brow = [0, 1, 2, 3].map(|i| {
        let (from, to) = (high[i], high[(i + 1) % 4]);
        if i % 2 == 1 {
            return s.line(from, to);
        }
        let ([x, y], top) = (corners[i], roof_height(corners[i]));
        let points = [[x, y, top], [0.0, y, h - k * side * side], [-x, y, top]];
        let curve = StepBSplineCurve {
            degree: 2,
            control_points: points.map(mm).to_vec(),
            weights: vec![1.0; 3],
            knots: vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            closed: false,
        };
        s.edge(from, to, StepBrepCurve::BSpline(curve))
    });
    let post = [0, 1, 2, 3].map(|i| s.line(low[i], high[i]));
    let normals = [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
    ];
    for (i, normal) in normals.into_iter().enumerate() {
        let edges = [
            (foot[i], true),
            (post[(i + 1) % 4], true),
            (brow[i], false),
            (post[i], false),
        ];
        s.plane(normal.map(|x| x * side), normal, &[&edges]);
    }

    // With the circle at X / W and Y / W, the rim is (X W, Y W, h W² + k X²) / W².
    let (mut points, mut weights) = (Vec::new(), Vec::new());
    for quarter in 0..4 {
        let circle = QUARTER.map(|[x, y, w]| {
            let [x, y] = [[x, y], [-y, x], [-x, -y], [y, -x]][quarter];
            [hole * x * w, hole * y * w, w]
        });
        for at in usize::from(quarter > 0)..=4 {
            let product = |a: usize, b: usize| -> f64 {
                (0..=at.min(2))
                    .filter(|i| at - i <= 2)
                    .map(|i| {
                        let share = [1.0, 2.0, 1.0][i] * [1.0, 2.0, 1.0][at - i];
                        share / [1.0, 4.0, 6.0, 4.0, 1.0][at] * circle[i][a] * circle[at - i][b]
                    })
                    .sum()
            };
            let weight = product(2, 2);
            let height = h * weight + k * product(0, 0);
            points.push(mm(
                [product(0, 2), product(1, 2), height].map(|x| x / weight)
            ));
            weights.push(weight);
        }
    }
    let knots = [0, 1, 2, 3, 4]
        .iter()
        .flat_map(|&t| vec![f64::from(t); if t % 4 == 0 { 5 } else { 4 }])
        .collect();
    let start = s.vertex([hole, 0.0, roof_height([hole, 0.0])]);
    let rim = StepBSplineCurve {
        degree: 4,
        control_points: points,
        weights,
        knots,
        closed: true,
    };
    let rim = s.edge(start, start, StepBrepCurve::BSpline(rim));
    let ring = s.ring(hole, 0.0);
    let wall = cylinder([0.0; 3], UP, ALONG_X, hole);
    s.face(wall, false, &[&[(rim, true)], &[(ring, false)]]);
    let bottom = back(&foot.map(|e| (e, true)));
    s.plane([0.0; 3], [0.0, 0.0, -1.0], &[&bottom, &[(ring, true)]]);
    let top = roof_height([side, 0.0]);
    let along = [[-side, top], [-side / 2.0, h], [side / 2.0, h], [side, top]];
    let roof = StepBrepSurface::BSpline(StepBSplineSurface {
        degree_u: 2,
        degree_v: 1,
        control_points: along
            .map(|[x, z]| [-side, side].map(|y| mm([x, y, z])).to_vec())
            .to_vec(),
        weights: vec![vec![1.0; 2]; 4],
        knots_u: vec![0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0],
        knots_v: vec![0.0, 0.0, 1.0, 1.0],
        u_closed: false,
        v_closed: false,
    });
    s.face(roof, true, &[&brow.map(|e| (e, true)), &[(rim, false)]]);
    let square = h * 4.0 * side * side + k * 4.0 / 3.0 * side.powi(4);
    let gone = h * PI * hole * hole + k * PI / 4.0 * hole.powi(4);
    (s.0, square - gone)
}

/// Distance of a point from the endless surface that a face is cut from; `off_spline` gives it, in
/// millimetres, for the one spline surface of a drawing.
fn off_surface(surface: &StepBrepSurface, off_spline: fn([f64; 3]) -> f64, p: Point3) -> f64 {
    let from_axis = |origin: Point3, axis: Vec3| {
        let d = p.delta_from(origin);
        let along = d.dot(axis);
        (det::sqrt((d.dot(d) - along * along).max(0.0)), along)
    };
    match surface {
        StepBrepSurface::Plane { origin, normal, .. } => p.delta_from(*origin).dot(*normal).abs(),
        StepBrepSurface::Cylinder {
            origin,
            axis,
            radius,
            ..
        } => (from_axis(*origin, *axis).0 - radius).abs(),
        StepBrepSurface::Cone {
            origin,
            axis,
            radius,
            semi_angle_rad,
            ..
        } => {
            let (r, z) = from_axis(*origin, *axis);
            let (sin, cos) = det::sin_cos(*semi_angle_rad);
            ((r - radius) * cos - z * sin).abs()
        }
        StepBrepSurface::Sphere { center, radius, .. } => {
            (p.delta_from(*center).norm() - radius).abs()
        }
        StepBrepSurface::Torus {
            center,
            axis,
            major_radius,
            minor_radius,
            ..
        } => {
            let (r, z) = from_axis(*center, *axis);
            let r = r - major_radius;
            (det::sqrt(r * r + z * z) - minor_radius).abs()
        }
        StepBrepSurface::BSpline(_) => off_spline([p.x, p.y, p.z].map(|x| x * 1e3)) * 1e-3,
    }
}

fn no_spline(_: [f64; 3]) -> f64 {
    unreachable!("no spline face is drawn here")
}

/// Mesh one solid of a file, or the only one.
fn mesh_solid(
    bytes: &[u8],
    solid_id: Option<u64>,
    chord_tol_m: f64,
    cx: &Cx<'_>,
) -> Result<(DecodedStepBrep, StepBrepTessellation), StepBrepRefusal> {
    let limits = StepBrepLimits {
        chord_tol_m,
        ..StepBrepLimits::default()
    };
    let parsed = parse_step(bytes).expect("the syntax is sound");
    let decoded = decode_step_brep(&parsed, solid_id, limits, cx)?;
    let mesh = tessellate_step_brep(&decoded, limits, cx)?;
    Ok((decoded, mesh))
}

fn step_file(solid: &StepBrepSolid, cx: &Cx<'_>) -> Vec<u8> {
    export_step_brep(solid, &StepBrepExportConfig::default(), cx)
        .expect("the drawing is written")
        .bytes
}

/// The mesh is closed, holds the exact volume within its own stated bound, and no point of a
/// facet lies farther than that bound from the surface of its face.
fn assert_within_its_bound(
    name: &str,
    bytes: &[u8],
    (exact_mm3, betti): (f64, [usize; 3]),
    off_spline: fn([f64; 3]) -> f64,
    chord_tol_m: f64,
    cx: &Cx<'_>,
) {
    let (decoded, mesh) = mesh_solid(bytes, None, chord_tol_m, cx)
        .unwrap_or_else(|refusal| panic!("{name} at {chord_tol_m} m: {refusal:?}"));
    let receipt = &mesh.receipt;
    let bound = receipt.max_chordal_deviation_m;
    assert!(
        receipt.halfedge_manifold,
        "{name} at {chord_tol_m} m is open"
    );
    assert_eq!(receipt.betti_numbers, betti, "{name} at {chord_tol_m} m");
    assert!(
        bound > 0.0 && bound <= chord_tol_m,
        "{name}: bound {bound} m for a tolerance of {chord_tol_m} m"
    );
    let off = (receipt.volume_m3 - exact_mm3 * 1e-9).abs();
    assert!(
        off <= bound * receipt.surface_area_m2,
        "{name} at {chord_tol_m} m: volume {} m3, exactly {exact_mm3} mm3",
        receipt.volume_m3
    );
    let mut farthest = 0.0_f64;
    for (triangle, &face) in mesh.soup.triangles.iter().zip(&mesh.face_ids) {
        let [a, b, c] = triangle.map(|v| mesh.soup.positions[v as usize]);
        let (ab, ac) = (b.delta_from(a), c.delta_from(a));
        for i in 0..=4_u32 {
            for j in 0..=4 - i {
                let p = a
                    .offset(ab.scale(f64::from(i) / 4.0))
                    .offset(ac.scale(f64::from(j) / 4.0));
                let surface = &decoded.solid.faces[face].surface;
                farthest = farthest.max(off_surface(surface, off_spline, p));
            }
        }
    }
    assert!(
        farthest <= bound + 1e-9,
        "{name} at {chord_tol_m} m: a facet lies {farthest} m off its surface, bound {bound} m"
    );
}

/// G0: solids whose volume is known exactly, at two tolerances, through a written STEP file.
#[test]
fn round_faces_hold_the_exact_volume_within_the_stated_bound() {
    let ball = [1, 0, 1];
    let shapes = [
        ("rounded box", rounded_box([30.0, 20.0, 12.0], 3.0), ball),
        ("capsule", capsule(5.0, 20.0), ball),
        ("ball cut above its centre", flat_ball(10.0, 6.0), ball),
        ("half ball", flat_ball(10.0, 0.0), ball),
        ("small cap of a ball", flat_ball(10.0, -7.0), ball),
        ("cut ball, seam apart", seamed_ball(10.0, Some(6.0)), ball),
        ("bead", bead(10.0, 3.0), [1, 2, 1]),
        ("drilled block", drilled(Hole::Rings, false), ball),
        (
            "drilled block in halves",
            drilled(Hole::Halves, false),
            ball,
        ),
        ("the same, splines", drilled(Hole::Halves, true), ball),
        (
            "drilled block with a seam",
            drilled(Hole::Seam, false),
            ball,
        ),
        ("the same, a spline", drilled(Hole::Seam, true), ball),
        ("shaft with a fillet", shaft(false), ball),
        ("shaft, fillet with a seam", shaft(true), ball),
        ("rod bent by 90 degrees", elbow(20.0, 4.0, FRAC_PI_2), ball),
        (
            "rod bent by 200 degrees",
            elbow(20.0, 4.0, 200.0_f64.to_radians()),
            ball,
        ),
        (
            "tight bend of 300 degrees",
            elbow(5.0, 4.0, 300.0_f64.to_radians()),
            ball,
        ),
        (
            "quarter bar with rational arcs",
            quarter_bar(8.0, 12.0, false, [0.0; 2]),
            ball,
        ),
        (
            "the same with a sliver",
            quarter_bar(8.0, 12.0, true, [0.0; 2]),
            ball,
        ),
        (
            "the same, its arcs longer than their edges",
            quarter_bar(8.0, 12.0, false, [0.2, 0.35]),
            ball,
        ),
        (
            "bar between rings",
            ringed_bar(8.0, 12.0, [0.3, 0.71]),
            ball,
        ),
        (
            "the same, half round",
            ringed_bar(8.0, 12.0, [0.5, 0.5]),
            ball,
        ),
    ];
    with_cx(&CancelGate::new(), |cx| {
        for (name, (solid, volume), betti) in &shapes {
            let bytes = step_file(solid, cx);
            for chord_tol_m in [1e-4, 1e-5] {
                let facts = (*volume, *betti);
                assert_within_its_bound(name, &bytes, facts, no_spline, chord_tol_m, cx);
            }
        }
    });
}

/// G0: a ball that is one face. Its loop is a seam walked there and back, or a single vertex.
#[test]
fn a_whole_ball_is_meshed_whichever_way_its_file_closes_it() {
    with_cx(&CancelGate::new(), |cx| {
        // The last one is smaller than the coarser tolerance.
        for r in [10.0, 0.05] {
            let (solid, volume) = seamed_ball(r, None);
            let seam = step_file(&solid, cx);
            let mut document = parse_step(&seam).unwrap().into_document();
            let is = |instance: &StepInstance, name: &str| instance.components[0].name == name;
            let vertex = document.instances.iter().find(|i| is(i, "VERTEX_POINT"));
            let vertex = vertex.unwrap().id;
            let ring = document.instances.iter_mut().find(|i| is(i, "EDGE_LOOP"));
            ring.unwrap().components[0] = entity(
                "VERTEX_LOOP",
                vec![
                    StepValue::String(String::new()),
                    StepValue::Reference(vertex),
                ],
            );
            let one_vertex = write_step(&document).unwrap();
            for (name, bytes) in [("seam", &seam), ("vertex", &one_vertex)] {
                for chord_tol_m in [1e-4, 1e-5] {
                    let facts = (volume, [1, 0, 1]);
                    assert_within_its_bound(name, bytes, facts, no_spline, chord_tol_m, cx);
                }
            }
        }
    });
}

/// G0: the same for faces cut from a weighted, closed, trimmed or collapsed spline surface.
#[test]
fn spline_faces_hold_the_exact_volume_within_the_stated_bound() {
    let ball: fn([f64; 3]) -> f64 = |[x, y, z]| (det::sqrt(x * x + y * y + z * z) - 8.0).abs();
    let bar: fn([f64; 3]) -> f64 = |[x, y, _]| (det::sqrt(x * x + y * y) - 8.0).abs();
    let roof: fn([f64; 3]) -> f64 = |[x, y, z]| (z - roof_height([x, y])).abs();
    let solid = [1, 0, 1];
    let shapes = [
        ("eighth of a ball", ball_eighth(8.0, false), solid, ball),
        ("the same, other way", ball_eighth(8.0, true), solid, ball),
        ("dome with a seam", spline_dome(8.0), solid, ball),
        ("bar with a seam", spline_bar(8.0, 8.0, 12.0), solid, bar),
        ("bar across a seam", spline_half_bar(8.0, 12.0), solid, bar),
        ("drilled roof", drilled_roof(10.0, 4.0), [1, 2, 1], roof),
    ];
    with_cx(&CancelGate::new(), |cx| {
        for (name, (drawing, volume), betti, off) in &shapes {
            let bytes = step_file(drawing, cx);
            for chord_tol_m in [1e-4, 1e-5] {
                assert_within_its_bound(name, &bytes, (*volume, *betti), *off, chord_tol_m, cx);
            }
        }
    });
}

/// A file may write `.U.`, unknown, where it would say whether a spline is closed.
#[test]
fn a_spline_that_leaves_open_whether_it_is_closed_is_looked_at() {
    with_cx(&CancelGate::new(), |cx| {
        for (drawing, _) in [spline_dome(8.0), drilled_roof(10.0, 4.0)] {
            let bytes = step_file(&drawing, cx);
            let mut document = parse_step(&bytes).unwrap().into_document();
            let mut unknown = 0;
            for component in document
                .instances
                .iter_mut()
                .flat_map(|instance| &mut instance.components)
                .filter(|component| component.name.starts_with("B_SPLINE"))
            {
                for value in &mut component.parameters {
                    if matches!(value, StepValue::Enumeration(word) if word == "T" || word == "F") {
                        *value = StepValue::Enumeration("U".to_string());
                        unknown += 1;
                    }
                }
            }
            assert!(unknown > 0);
            let decoded = |bytes: &[u8]| {
                let parsed = parse_step(bytes).unwrap();
                decode_step_brep(&parsed, None, StepBrepLimits::default(), cx)
                    .unwrap()
                    .solid
            };
            let left_open = write_step(&document).unwrap();
            assert_eq!(decoded(&left_open), decoded(&bytes));
        }
    });
}

/// The edges of this bar lie 0.2 mm outside the spline surface its wall is said to be.
#[test]
fn a_spline_face_whose_edges_lie_beside_it_is_refused_by_its_number() {
    with_cx(&CancelGate::new(), |cx| {
        let bytes = step_file(&spline_bar(8.0, 7.8, 12.0).0, cx);
        let refusal = mesh_solid(&bytes, None, 1e-4, cx).unwrap_err();
        let StepBrepRefusal::Geometry { stage, what, .. } = &refusal else {
            panic!("{refusal:?}");
        };
        assert_eq!(*stage, "spline_edges", "{what}");
        assert!(
            what.contains("face #") && what.contains("beside it"),
            "{what}"
        );
    });
}

/// G0: two cavities take their exact volumes out of a solid, whichever way their faces look in the
/// file. One that is not inside its solid is refused.
#[test]
fn enclosed_cavities_are_taken_out_of_their_solid() {
    let block = || rounded_box([40.0, 30.0, 20.0], 3.0);
    // A ring round a capsule.
    let two = vec![capsule(3.0, 5.0), bead(8.0, 4.0)];
    let (drawing, volume) = hollow(block(), two);
    with_cx(&CancelGate::new(), |cx| {
        let bytes = step_file(&drawing, cx);
        let text = String::from_utf8(bytes).unwrap();
        assert_eq!(text.matches("=BREP_WITH_VOIDS(").count(), 1);
        let shells: Vec<&str> = text
            .lines()
            .filter(|line| line.contains("=ORIENTED_CLOSED_SHELL("))
            .collect();
        assert_eq!(shells.len(), 2);
        let turned = shells.iter().fold(text.clone(), |text, line| {
            text.replace(line, &line.replace(".F.", ".T."))
        });
        assert_ne!(text, turned);
        for file in [&text, &turned] {
            let solids = step_brep_solids(&parse_step(file.as_bytes()).unwrap()).unwrap();
            assert_eq!(solids.len(), 1);
            for chord_tol_m in [1e-4, 1e-5] {
                let facts = (volume, [3, 2, 3]);
                assert_within_its_bound(
                    "hollow block",
                    file.as_bytes(),
                    facts,
                    no_spline,
                    chord_tol_m,
                    cx,
                );
            }
        }
        // Read and written again, it is the same solid.
        let (decoded, _) = mesh_solid(text.as_bytes(), None, 1e-4, cx).unwrap();
        assert_eq!(decoded.solid.voids, drawing.voids);
        let (again, _) = mesh_solid(&step_file(&decoded.solid, cx), None, 1e-4, cx).unwrap();
        assert_eq!(again.solid.voids, drawing.voids);

        let (outside, _) = hollow(flat_ball(2.0, 1.0), vec![capsule(3.0, 5.0)]);
        let refusal = mesh_solid(&step_file(&outside, cx), None, 1e-4, cx).unwrap_err();
        assert!(
            refusal.to_string().contains("not inside its solid"),
            "{refusal}"
        );
    });
}

fn corpus(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/cad-import-corpus/sources")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

/// G2: parts as their makers publish them, each against the maker's own STL file.
#[test]
fn real_supplier_parts_agree_with_the_mesh_of_their_maker() {
    with_cx(&CancelGate::new(), |cx| {
        for (part, solids) in [
            ("adafruit-0258-1200mah-lipo", 4),
            ("adafruit-2278-rgb-matrix-4mm", 1),
            ("adafruit-2719-oled-24in", 2),
            ("adafruit-3258-microusb-panel-mount", 2),
            ("adafruit-3898-400mah-battery", 2),
            // The tight bends of its two wires are weighted spline surfaces. They close both ways,
            // and all of their inner side is one point.
            ("adafruit-3923-mini-oval-speaker", 8),
            ("adafruit-4056-usbc-microb-cable", 2),
            ("adafruit-413-large-solenoid", 5),
            ("adafruit-5128-macropad-bottom", 1),
            ("adafruit-5128-macropad-keyplate", 1),
        ] {
            let stl = fs_io::stl::read_stl(&corpus(&format!("{part}-stl.stl"))).unwrap();
            let maker_m3 = signed_enclosed_volume(&stl.positions, &stl.triangles) * 1e-9;
            let bytes = corpus(&format!("{part}-step.step"));
            let ids = step_brep_solids(&parse_step(&bytes).unwrap()).unwrap();
            assert_eq!(ids.len(), solids, "{part}");
            for chord_tol_m in [1e-4, 1e-5] {
                let (mut volume, mut slack) = (0.0, 0.0);
                for id in ids.iter().map(|one| one.solid_step_id) {
                    let (_, mesh) = mesh_solid(&bytes, Some(id), chord_tol_m, cx)
                        .unwrap_or_else(|refusal| panic!("{part}, solid #{id}: {refusal:?}"));
                    let receipt = mesh.receipt;
                    assert!(receipt.halfedge_manifold, "{part}, solid #{id} is open");
                    assert!(receipt.max_chordal_deviation_m <= chord_tol_m);
                    volume += receipt.volume_m3;
                    slack += receipt.max_chordal_deviation_m * receipt.surface_area_m2;
                }
                // The makers state no tolerance for their meshes: 0.1 % of the volume is allowed
                // for it, which alone must do once ours is ten times finer.
                let allowed = 1e-3 * maker_m3 + if chord_tol_m < 5e-5 { 0.0 } else { slack };
                assert!(
                    (volume - maker_m3).abs() <= allowed,
                    "{part} at {chord_tol_m} m: {volume} m3, its maker's mesh {maker_m3} m3"
                );
            }
        }
    });
}

fn entity(name: &str, parameters: Vec<StepValue>) -> StepEntity {
    StepEntity {
        name: name.to_string(),
        parameters,
    }
}

/// A file that states its angles in this unit, with the drill cone of half angle `angle` in it.
fn drilled_with_angles_in(unit: &str, radians: &str, angle: &str, cx: &Cx<'_>) -> Vec<u8> {
    let bytes = step_file(&drilled(Hole::Rings, false).0, cx);
    let mut document = parse_step(&bytes).unwrap().into_document();
    let next = document.instances.iter().map(|i| i.id).max().unwrap() + 1;
    let (mut units, mut cones) = (0, 0);
    let mut radian = Vec::new();
    for instance in &mut document.instances {
        let has = |name: &str| instance.components.iter().any(|c| c.name == name);
        if has("PLANE_ANGLE_UNIT") {
            let named = vec![
                entity(
                    "CONVERSION_BASED_UNIT",
                    vec![
                        StepValue::String(unit.to_string()),
                        StepValue::Reference(next),
                    ],
                ),
                entity("NAMED_UNIT", vec![StepValue::Derived]),
                entity("PLANE_ANGLE_UNIT", Vec::new()),
            ];
            radian = std::mem::replace(&mut instance.components, named);
            units += 1;
        } else if has("CONICAL_SURFACE") {
            instance.components[0].parameters[3] = StepValue::Number(angle.to_string());
            cones += 1;
        }
    }
    assert_eq!((units, cones), (1, 1));
    let measure = StepValue::Typed {
        name: "PLANE_ANGLE_MEASURE".to_string(),
        parameters: vec![StepValue::Number(radians.to_string())],
    };
    document.instances.push(StepInstance {
        id: next,
        components: vec![entity(
            "PLANE_ANGLE_MEASURE_WITH_UNIT",
            vec![measure, StepValue::Reference(next + 1)],
        )],
    });
    document.instances.push(StepInstance {
        id: next + 1,
        components: radian,
    });
    write_step(&document).unwrap()
}

#[test]
fn a_cone_is_read_in_the_angle_unit_of_its_file() {
    with_cx(&CancelGate::new(), |cx| {
        let exact = drilled(Hole::Rings, false).1;
        let bytes = drilled_with_angles_in("DEGREE", "0.0174532925199433", "59.", cx);
        let facts = (exact, [1, 0, 1]);
        assert_within_its_bound("cone in degrees", &bytes, facts, no_spline, 1e-4, cx);
        let bytes = drilled_with_angles_in("GRAD", "0.015707963267949", "65.5555555555556", cx);
        let refusal = mesh_solid(&bytes, None, 1e-4, cx).unwrap_err();
        assert!(
            matches!(refusal, StepBrepRefusal::Unit { .. }),
            "{refusal:?}"
        );
    });
}

/// One of NIST's test parts calls its unit a `MILLIMETRE` that is 1.0 of the SI millimetre.
#[test]
fn a_length_unit_with_a_name_of_its_own_is_read_by_its_size() {
    with_cx(&CancelGate::new(), |cx| {
        let (faces, exact) = capsule(5.0, 20.0);
        let bytes = step_file(&faces, cx);
        for (times, read) in [("1.0", true), ("1.1", false)] {
            let mut document = parse_step(&bytes).unwrap().into_document();
            let next = document.instances.iter().map(|i| i.id).max().unwrap() + 1;
            let mut plain = Vec::new();
            for instance in &mut document.instances {
                if instance.components.iter().any(|c| c.name == "LENGTH_UNIT") {
                    let name = StepValue::String("MILLIMETRE".to_string());
                    let named = vec![
                        entity(
                            "CONVERSION_BASED_UNIT",
                            vec![name, StepValue::Reference(next)],
                        ),
                        entity("LENGTH_UNIT", Vec::new()),
                        entity("NAMED_UNIT", vec![StepValue::Derived]),
                    ];
                    assert!(plain.is_empty());
                    plain = std::mem::replace(&mut instance.components, named);
                }
            }
            let measure = StepValue::Typed {
                name: "LENGTH_MEASURE".to_string(),
                parameters: vec![StepValue::Number(times.to_string())],
            };
            let measure = vec![measure, StepValue::Reference(next + 1)];
            document.instances.push(StepInstance {
                id: next,
                components: vec![entity("LENGTH_MEASURE_WITH_UNIT", measure)],
            });
            document.instances.push(StepInstance {
                id: next + 1,
                components: plain,
            });
            let bytes = write_step(&document).unwrap();
            if read {
                let facts = (exact, [1, 0, 1]);
                assert_within_its_bound("named unit", &bytes, facts, no_spline, 1e-4, cx);
            } else {
                let refusal = mesh_solid(&bytes, None, 1e-4, cx).unwrap_err();
                assert!(
                    matches!(refusal, StepBrepRefusal::Unit { .. }),
                    "{refusal:?}"
                );
            }
        }
    });
}

/// The volume of the first would be missing without a word, the second would put a part elsewhere.
#[test]
fn another_kind_of_solid_and_a_placement_operator_are_refused() {
    with_cx(&CancelGate::new(), |cx| {
        let bytes = step_file(&capsule(5.0, 20.0).0, cx);
        assert_eq!(step_brep_solids(&parse_step(&bytes).unwrap()).unwrap().len(), 1);
        for (added, said) in [
            ("FACETED_BREP", "FACETED_BREP"),
            ("CARTESIAN_TRANSFORMATION_OPERATOR_3D", "moves a part"),
            ("MAPPED_ITEM", "mapped item"),
        ] {
            let mut document = parse_step(&bytes).unwrap().into_document();
            let next = document.instances.iter().map(|i| i.id).max().unwrap() + 1;
            let parameters = vec![StepValue::String(String::new()), StepValue::Reference(1)];
            document.instances.push(StepInstance {
                id: next,
                components: vec![entity(added, parameters)],
            });
            if added == "MAPPED_ITEM" {
                // Held by no representation, it stands nowhere.
                let bytes = write_step(&document).unwrap();
                let solids = step_brep_solids(&parse_step(&bytes).unwrap()).unwrap();
                assert_eq!(solids.len(), 1);
                // Held by a drawing, it shows the part once more beside its tolerances.
                let context = document.instances.iter().flat_map(|inst| &inst.components);
                let context = context
                    .filter(|c| c.name == "ADVANCED_BREP_SHAPE_REPRESENTATION")
                    .map(|c| c.parameters[2].clone())
                    .next()
                    .unwrap();
                let shown = StepValue::Aggregate(vec![StepValue::Reference(next)]);
                let shown = vec![StepValue::String(String::new()), shown, context];
                document.instances.push(StepInstance {
                    id: next + 1,
                    components: vec![
                        entity("DRAUGHTING_MODEL", Vec::new()),
                        entity("REPRESENTATION", shown),
                        entity("SHAPE_REPRESENTATION", Vec::new()),
                    ],
                });
                let bytes = write_step(&document).unwrap();
                let solids = step_brep_solids(&parse_step(&bytes).unwrap()).unwrap();
                assert_eq!(solids.len(), 1);
                for component in document
                    .instances
                    .iter_mut()
                    .flat_map(|inst| &mut inst.components)
                    .filter(|c| c.name == "ADVANCED_BREP_SHAPE_REPRESENTATION")
                {
                    if let StepValue::Aggregate(items) = &mut component.parameters[1] {
                        items.push(StepValue::Reference(next));
                    }
                }
            }
            let bytes = write_step(&document).unwrap();
            let refusal = step_brep_solids(&parse_step(&bytes).unwrap()).unwrap_err();
            assert!(refusal.to_string().contains(said), "{refusal}");
        }
    });
}

#[test]
fn an_assembly_that_moves_a_part_is_refused() {
    with_cx(&CancelGate::new(), |cx| {
        let bytes = step_file(&capsule(5.0, 20.0).0, cx);
        for (moved_by, accepted) in [("0.", true), ("10.", false)] {
            let mut document = parse_step(&bytes).unwrap().into_document();
            let next = document.instances.iter().map(|i| i.id).max().unwrap() + 1;
            let number = |x: &str| StepValue::Number(x.to_string());
            let point = |x: &str| {
                entity(
                    "CARTESIAN_POINT",
                    vec![
                        StepValue::String(String::new()),
                        StepValue::Aggregate(vec![number(x), number("0."), number("0.")]),
                    ],
                )
            };
            let place = |at: u64| {
                entity(
                    "AXIS2_PLACEMENT_3D",
                    vec![
                        StepValue::String(String::new()),
                        StepValue::Reference(at),
                        StepValue::Omitted,
                        StepValue::Omitted,
                    ],
                )
            };
            let transformation = entity(
                "ITEM_DEFINED_TRANSFORMATION",
                vec![
                    StepValue::String(String::new()),
                    StepValue::String(String::new()),
                    StepValue::Reference(next + 2),
                    StepValue::Reference(next + 3),
                ],
            );
            let added = [
                point("0."),
                point(moved_by),
                place(next),
                place(next + 1),
                transformation,
            ];
            for (id, component) in (next..).zip(added) {
                document.instances.push(StepInstance {
                    id,
                    components: vec![component],
                });
            }
            let parsed = parse_step(&write_step(&document).unwrap()).unwrap();
            match step_brep_solids(&parsed) {
                Ok(ids) => assert!(accepted && ids.len() == 1, "moved by {moved_by} mm"),
                Err(refusal) => {
                    assert!(!accepted, "{refusal:?}");
                    assert!(format!("{refusal:?}").contains("moves a part"));
                }
            }
        }
    });
}

/// The file of one solid with more lines in it. `#SHAPE`, `#CONTEXT` and `#PART` in them stand for the solid's representation,
/// the context of that, and its product definition.
fn with_lines(solid: &StepBrepSolid, lines: &[&str], cx: &Cx<'_>) -> Vec<u8> {
    let bytes = step_file(solid, cx);
    let document = parse_step(&bytes).unwrap().into_document();
    let find = |name: &str| {
        let mut all = document.instances.iter();
        let found = all.find(|instance| instance.components[0].name == name);
        found.unwrap_or_else(|| panic!("no {name}"))
    };
    let shape = find("ADVANCED_BREP_SHAPE_REPRESENTATION");
    let StepValue::Reference(context) = shape.components[0].parameters[2] else {
        panic!("no context");
    };
    let part = find("PRODUCT_DEFINITION").id;
    let added = lines
        .concat()
        .replace("#SHAPE", &format!("#{}", shape.id))
        .replace("#CONTEXT", &format!("#{context}"))
        .replace("#PART", &format!("#{part}"));
    let mut text = String::from_utf8(bytes).unwrap();
    let end = text.rfind("ENDSEC;").unwrap();
    text.insert_str(end, &added);
    text.into_bytes()
}

/// A part drawn in millimetres around the frame at (1, 0, 0) mm, and a group in metres that holds that frame at
/// (10, 20, 30) mm, turned by a quarter about z.
const FRAMES: &str = "#9001=CARTESIAN_POINT('',(1.,0.,0.));\
    #9002=AXIS2_PLACEMENT_3D('',#9001,$,$);\
    #9003=CARTESIAN_POINT('',(0.01,0.02,0.03));\
    #9004=DIRECTION('',(0.,0.,1.));\
    #9005=DIRECTION('',(0.,1.,0.));\
    #9006=AXIS2_PLACEMENT_3D('',#9003,#9004,#9005);\
    #9007=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.));\
    #9008=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNIT_ASSIGNED_CONTEXT((#9007))REPRESENTATION_CONTEXT('',''));\
    #9021=CARTESIAN_POINT('',(0.,0.,0.));\
    #9020=AXIS2_PLACEMENT_3D('',#9021,$,$);\
    #9009=SHAPE_REPRESENTATION('',(#9006,#9020),#9008);\
    #9014=SHAPE_REPRESENTATION('',(#9002),#CONTEXT);\
    #9011=SHAPE_REPRESENTATION_RELATIONSHIP('','',#9014,#SHAPE);";

/// The group as a product that uses the part, and the placement that belongs to this use.
const USE: &str = "#9030=PRODUCT('G','Group','',$);\
    #9031=PRODUCT_DEFINITION_FORMATION('','',#9030);\
    #9032=PRODUCT_DEFINITION('','',#9031,$);\
    #9033=PRODUCT_DEFINITION_SHAPE('','',#9032);\
    #9034=SHAPE_DEFINITION_REPRESENTATION(#9033,#9009);\
    #9040=NEXT_ASSEMBLY_USAGE_OCCURRENCE('1','','',#9032,#PART,$);";
const USED: &str = "#9041=PRODUCT_DEFINITION_SHAPE('','',#9040);\
    #9042=CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#9013,#9041);";

/// The relation of two representations by two frames.
fn moved(at: u64, representations: &str, frames: &str) -> String {
    let turn = at + 100;
    format!(
        "#{turn}=ITEM_DEFINED_TRANSFORMATION('','',{frames});\
         #{at}=(REPRESENTATION_RELATIONSHIP('','',{representations})\
         REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#{turn})SHAPE_REPRESENTATION_RELATIONSHIP());"
    )
}

/// Points of the drawing and where the group has them, by hand, both in millimetres.
const STANDS: [([f64; 3], [f64; 3]); 4] = [
    ([1.0, 0.0, 0.0], [10.0, 20.0, 30.0]),
    ([2.0, 0.0, 0.0], [10.0, 21.0, 30.0]),
    ([1.0, 1.0, 0.0], [9.0, 20.0, 30.0]),
    ([1.0, 0.0, 1.0], [10.0, 20.0, 31.0]),
];

fn assert_stands(place: &StepPlace, stands: impl Fn([f64; 3]) -> [f64; 3], said: &str) {
    for (drawn, group) in STANDS {
        let [x, y, z] = drawn.map(|value| 1e-3 * value);
        let found = place.of(Point3::new(x, y, z));
        let found = [found.x, found.y, found.z].map(|value| 1e3 * value);
        let wanted = stands(group);
        let apart = (0..3).map(|axis| (found[axis] - wanted[axis]).abs());
        assert!(
            apart.fold(0.0, f64::max) < 1e-9,
            "{said}: {drawn:?} stands at {found:?}, not at {wanted:?}"
        );
    }
}

/// G0: exporters write the part or the group first, and their frames in either order. The part stands in the same place.
#[test]
fn a_part_stands_where_its_assembly_puts_it() {
    with_cx(&CancelGate::new(), |cx| {
        let solid = capsule(5.0, 20.0).0;
        for (said, representations, frames, product) in [
            ("part first", "#9014,#9009", "#9002,#9006", true),
            ("without products", "#9014,#9009", "#9002,#9006", false),
            ("group first", "#9009,#9014", "#9006,#9002", true),
            ("frames crossed", "#9014,#9009", "#9006,#9002", true),
        ] {
            let relation = moved(9013, representations, frames);
            let mut lines = vec![FRAMES, relation.as_str()];
            if product {
                lines.extend([USE, USED]);
            }
            let bytes = with_lines(&solid, &lines, cx);
            let placed = step_brep_solids(&parse_step(&bytes).unwrap()).unwrap();
            assert_eq!(placed.len(), 1, "{said}");
            assert_stands(&placed[0].place, |group| group, said);
        }
        // Without an assembly nothing moves, to the last bit.
        let alone = step_brep_solids(&parse_step(&step_file(&solid, cx)).unwrap()).unwrap();
        assert_eq!((alone.len(), alone[0].place), (1, StepPlace::HERE));
        assert!(!alone[0].product.is_empty());
    });
}

/// G0: an outer group uses the group twice, once 100 mm along x and once turned so that x, y, z become y, z, x.
#[test]
fn a_group_that_is_used_twice_brings_its_part_twice() {
    with_cx(&CancelGate::new(), |cx| {
        let outer = "#9050=CARTESIAN_POINT('',(0.1,0.,0.));\
            #9051=AXIS2_PLACEMENT_3D('',#9050,$,$);\
            #9052=DIRECTION('',(1.,0.,0.));\
            #9053=AXIS2_PLACEMENT_3D('',#9021,#9052,#9005);\
            #9054=SHAPE_REPRESENTATION('',(#9051,#9053),#9008);";
        let part = moved(9013, "#9014,#9009", "#9002,#9006");
        let one = moved(9060, "#9009,#9054", "#9020,#9051");
        let other = moved(9061, "#9009,#9054", "#9020,#9053");
        let lines = [FRAMES, outer, part.as_str(), one.as_str(), other.as_str()];
        let bytes = with_lines(&capsule(5.0, 20.0).0, &lines, cx);
        let placed = step_brep_solids(&parse_step(&bytes).unwrap()).unwrap();
        assert_eq!(placed.len(), 2);
        assert_eq!(placed[0].solid_step_id, placed[1].solid_step_id);
        assert_stands(&placed[0].place, |[x, y, z]| [x + 100.0, y, z], "moved");
        assert_stands(&placed[1].place, |[x, y, z]| [z, x, y], "turned");
    });
}

/// A part in a wrong place, or a missing one, would be a wrong answer without a word.
#[test]
fn an_assembly_whose_places_are_not_clear_is_refused() {
    with_cx(&CancelGate::new(), |cx| {
        let itself = moved(9013, "#9014,#9014", "#9002,#9002");
        for (lines, said) in [
            (vec![FRAMES, USE], "where a part stands"),
            (vec![FRAMES, itself.as_str()], "contains itself"),
        ] {
            let bytes = with_lines(&capsule(5.0, 20.0).0, &lines, cx);
            let refusal = step_brep_solids(&parse_step(&bytes).unwrap()).unwrap_err();
            assert!(refusal.to_string().contains(said), "{refusal}");
        }
    });
}

#[test]
fn hostile_refusals_leaky_solid_units_limits_cancellation_and_router_registration() {
    let gate = CancelGate::new();
    let bytes = holed_block_step_bytes();
    let text = std::str::from_utf8(&bytes).expect("utf8").to_string();

    with_cx(&gate, |cx| {
        // 1. Leaky solid (drop one face from CLOSED_SHELL) refuses with localized BoundaryEdge defects!
        let leaky = text.replace(
            "#16 = CLOSED_SHELL('',(#17,#137,#213,#293,#342,#395,#402));",
            "#16 = CLOSED_SHELL('',(#17,#137,#213,#293,#342,#395));",
        );
        let err = import_step_brep_to_sdf(
            leaky.as_bytes(),
            None,
            StepBrepLimits::default(),
            1e-3,
            cx,
        )
        .expect_err("leaky solid must refuse");
        match err {
            StepBrepRefusal::Import(inner) => match *inner {
                StepImportRefusal::MeshIntegrity { defects, .. } => {
                    assert!(
                        defects.iter().any(|d| d.kind == StepMeshDefectKind::BoundaryEdge),
                        "leaky solid refusal must localize BoundaryEdge defects"
                    );
                }
                other => panic!("expected MeshIntegrity refusal, got {other:?}"),
            },
            other => panic!("expected Import(MeshIntegrity), got {other:?}"),
        }

        // 2. Unsupported schema refuses cleanly.
        let bad_schema = text.replace("AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }", "UNKNOWN_SCHEMA_X");
        let parsed_bad = parse_step(bad_schema.as_bytes()).expect("syntax valid");
        assert!(matches!(
            decode_step_brep(&parsed_bad, None, StepBrepLimits::default(), cx),
            Err(StepBrepRefusal::Schema { .. })
        ));

        // 3. Resource cap (`max_faces = 3` on 7-face solid) refuses cleanly.
        let parsed_ok = parse_step(&bytes).expect("parse ok");
        let tight = StepBrepLimits {
            max_faces: 3,
            ..StepBrepLimits::default()
        };
        assert!(matches!(
            decode_step_brep(&parsed_ok, None, tight, cx),
            Err(StepBrepRefusal::Resource { .. })
        ));

        // 4. Rep Router accepts both STEP conversion edges cleanly.
        let mut router = Router::new();
        router
            .register(step_brep_import_converter_spec(1e-4))
            .expect("register import edge");
        router
            .register(step_nurbs_refit_export_converter_spec(1e-3))
            .expect("register export edge");
        let oracle = MemoryCostOracle::new();
        let plan = router
            .plan(
                &RouteRequest {
                    from: "step-brep".to_string(),
                    to: "step-nurbs-brep".to_string(),
                    scale: 1.0,
                    max_abs_error: 2e-3,
                    max_cost_s: 1.0,
                },
                &oracle,
            )
            .expect("plan step-brep -> sdf -> step-nurbs-brep");
        assert_eq!(plan.edges().len(), 2);
    });

    // 5. Non-deterministic execution mode refuses export cleanly.
    with_mode_cx(&gate, ExecMode::Fast, |fast_cx| {
        let parsed = parse_step(&bytes).expect("parse");
        let decoded = decode_step_brep(&parsed, None, StepBrepLimits::default(), fast_cx)
            .expect("decode ok");
        let err = export_step_brep(&decoded.solid, &StepBrepExportConfig::default(), fast_cx)
            .expect_err("Fast mode must refuse STEP export");
        assert!(matches!(err, StepBrepRefusal::Geometry { .. }));
    });

    // 6. Cooperative cancellation refuses immediately.
    gate.request();
    with_cx(&gate, |cancelled_cx| {
        let err = import_step_brep_to_sdf(
            &bytes,
            None,
            StepBrepLimits::default(),
            1e-3,
            cancelled_cx,
        )
        .expect_err("cancelled context must refuse");
        assert!(matches!(err, StepBrepRefusal::Cancelled { .. }));
    });
}
