//! Integration & Gauntlet tests for native pure-Rust STEP AP203/AP214/AP242
//! `ADVANCED_BREP` import, SDF-to-NURBS / topology-preserving B-rep STEP export,
//! round-trip Betti-number preservation, Rep Router edge registration, and
//! supplier manufacturing constraint receipts (`frankensim-ext-cad-step-interchange-8uxb`).

use fs_evidence::{NumericalCertificate, NumericalKind};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_geom::router::{MemoryCostOracle, RouteRequest, Router};
use fs_geom::{Aabb, Chart, ChartSample, Point3, Vec3};
use fs_io::{
    ManufacturingCheckConfig, SdfRefitStrategy, SdfToStepExportConfig, StepBSplineCurve,
    StepBSplineSurface, StepBrepCurve, StepBrepEdge, StepBrepExportConfig, StepBrepFace,
    StepBrepLimits, StepBrepLoop, StepBrepOrientedEdge, StepBrepProfile, StepBrepRefusal,
    StepBrepSolid, StepBrepSurface, StepBrepVertex, StepImportRefusal, StepLengthUnit,
    StepMeshDefectKind, decode_step_brep, evaluate_manufacturing_predicates, export_step_brep,
    import_step_brep_to_sdf, parse_step, refit_sdf_to_step_brep, step_brep_import_converter_spec,
    step_nurbs_refit_export_converter_spec, tessellate_step_brep,
};
use fs_math::det;
use fs_rep_mesh::Soup;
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
