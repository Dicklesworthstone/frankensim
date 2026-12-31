//! Canonical Phase E7 release gate (`e7.cad_step`) for bead
//! `frankensim-ext-cad-step-interchange-8uxb`, exercising the landed production
//! quarantined STEP import, SDF conversion, and deterministic pure-Rust STEP
//! export owners in `fs-io`:
//!
//! 1. **Quarantined STEP AP203/AP214 Parse & Strict `FACETED_BREP` Decode:**
//!    - Parses a closed outward tetrahedron STEP Part-21 file (`parse_step` +
//!      `decode_faceted_brep_with_limits`), retaining canonical layout and
//!      source fingerprints.
//! 2. **STEP-Tessellation -> Tiled SDF Conversion with Honest Estimate Bounds:**
//!    - Runs `import_step_tessellation` on both the decoded STEP solid and a
//!      unit cube, verifying `NumericalKind::Estimate` authority (never silently
//!      minting certified authority), outward-rounded
//!      `combined_numerical.hi > mesh_sdf_numerical.hi + deviation.hi`, explicit
//!      `sign_confidence: "uncertified"`, and accurate interior-negative /
//!      exterior-positive signed distances via `Chart::eval`.
//!    - Verifies provenance sensitivity: changing deviation or perturbing one
//!      vertex moves `output_provenance()` and `source_tessellation_fingerprint()`.
//! 3. **Pure-Rust Deterministic STEP `FACETED_BREP` Export & Exact Round Trip:**
//!    - Exports the decoded solid via `export_decoded_faceted_brep` (preserving
//!      `CONFIG_CONTROL_DESIGN` and canonical apostrophe escaping), re-parses
//!      and re-decodes the exported bytes, proving **bit-for-bit identical
//!      IEEE-754 vertex coordinates, identical triangles, and identical
//!      re-imported SDF signed distances**.
//! 4. **Bitwise BLAKE3 Replay & 6/6 Hostile Typed Refusals:**
//!    - Open/leaky solid refusal with localized `BoundaryEdge` defects (zero
//!      concealed hole-fill), non-manifold fin refusal with localized defects,
//!      non-deterministic execution-mode refusal, export resource-cap refusal,
//!      control-character metadata syntax refusal, and cooperative `Cancelled` refusal.

use fs_blake3::hash_bytes;
use fs_evidence::{NumericalCertificate, NumericalKind, vv::UnitId};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_geom::{Chart, Point3};
use fs_io::{
    STEP_FACETED_EXPORT_VERSION, StepFacetedExportLimits, StepFacetedExportMetadata,
    StepFacetedExportRefusal, StepFacetedLimits, StepFacetedProfile, StepImportRefusal,
    StepMeshDefectKind, StepTessellatorIdentity, decode_faceted_brep_with_limits,
    export_decoded_faceted_brep, export_decoded_faceted_brep_with_limits, import_step_tessellation,
    parse_step,
};
use fs_rep_mesh::{Soup, shapes};

fn with_mode_cx<R>(gate: &CancelGate, mode: ExecMode, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 0x0e7_57e9,
                kernel_id: 7,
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

/// Outward-oriented regular-corner unit tetrahedron in STEP AP203 (`FACETED_BREP`),
/// spanning `(0,0,0), (2,0,0), (0,2,0), (0,0,2)` so `(0.3, 0.3, 0.3)` is strictly
/// interior and `(2.5, 2.5, 2.5)` is strictly exterior.
fn unit_tetra_step_source() -> &'static str {
    "ISO-10303-21;\n\
     HEADER;\n\
     FILE_DESCRIPTION(('e7 cad_step roundtrip fixture'),'2;1');\n\
     FILE_NAME('tetra_part.step','2026-12-14T00:00:00',('fs-io'),('FrankenSim'),'fs-io','FrankenSim','');\n\
     FILE_SCHEMA(('CONFIG_CONTROL_DESIGN'));\n\
     ENDSEC;\n\
     DATA;\n\
     #1=CARTESIAN_POINT('',(0.0,0.0,0.0));\n\
     #2=CARTESIAN_POINT('',(2.0,0.0,0.0));\n\
     #3=CARTESIAN_POINT('',(0.0,2.0,0.0));\n\
     #4=CARTESIAN_POINT('',(0.0,0.0,2.0));\n\
     #11=POLY_LOOP('',(#1,#3,#2));\n\
     #12=FACE_OUTER_BOUND('',#11,.T.);\n\
     #13=FACE('',(#12));\n\
     #21=POLY_LOOP('',(#1,#2,#4));\n\
     #22=FACE_OUTER_BOUND('',#21,.T.);\n\
     #23=FACE('',(#22));\n\
     #31=POLY_LOOP('',(#1,#4,#3));\n\
     #32=FACE_OUTER_BOUND('',#31,.T.);\n\
     #33=FACE('',(#32));\n\
     #41=POLY_LOOP('',(#2,#3,#4));\n\
     #42=FACE_OUTER_BOUND('',#41,.T.);\n\
     #43=FACE('',(#42));\n\
     #50=CLOSED_SHELL('',(#13,#23,#33,#43));\n\
     #60=FACETED_BREP('',#50);\n\
     ENDSEC;\n\
     END-ISO-10303-21;\n"
}

fn tessellator() -> StepTessellatorIdentity {
    StepTessellatorIdentity {
        name: "fs-io-faceted-decoder".to_string(),
        version: "1.0".to_string(),
        configuration_fingerprint: 0x0e7_ca05,
    }
}

fn export_meta() -> StepFacetedExportMetadata {
    StepFacetedExportMetadata::new(
        "roundtrip-tetra.step",
        "2026-12-14T12:00:00",
        "O'Connor",
        "FrankenSim",
        "e7-roundtrip",
    )
}

#[derive(Debug)]
struct CadStepMetrics {
    exported_bytes: usize,
    sdf_interior: f64,
    sdf_exterior: f64,
    roundtrip_sdf_diff: f64,
    combined_upper_bound: f64,
    digest: [u8; 32],
}

fn run_cad_step_pipeline() -> CadStepMetrics {
    let gate = CancelGate::new_clock_free();
    with_cx(&gate, |cx| {
        let mut payload = Vec::<u8>::with_capacity(4096);
        let mut push_f64 = |v: f64| {
            assert!(v.is_finite(), "non-finite CAD/STEP metric: {v}");
            payload.extend_from_slice(&v.to_le_bytes());
        };

        let unit_m = UnitId::try_new("m").expect("admitted metre unit");
        let dev = NumericalCertificate::estimate(0.0, 0.015);

        // 1. Quarantined STEP parse + strict FACETED_BREP decode
        let parsed = parse_step(unit_tetra_step_source().as_bytes())
            .expect("valid AP203 STEP source must parse");
        let decoded = decode_faceted_brep_with_limits(&parsed, 60, StepFacetedLimits::default(), cx)
            .expect("closed outward FACETED_BREP must decode");
        assert_eq!(decoded.soup().positions.len(), 4);
        assert_eq!(decoded.soup().triangles.len(), 4);

        // 2. STEP -> Tiled SDF conversion with honest Estimate authority & outward bound
        let imported = import_step_tessellation(
            &parsed,
            decoded.soup().clone(),
            tessellator(),
            dev,
            unit_m.clone(),
            0.25,
            cx,
        )
        .expect("closed STEP tessellation must convert to TiledSdf");
        let receipt = imported.receipt();
        assert_eq!(receipt.combined_numerical().kind, NumericalKind::Estimate);
        assert!(
            receipt.combined_numerical().hi > receipt.mesh_sdf_numerical().hi + dev.hi,
            "combined error bound must be outward-rounded above mesh_sdf + deviation"
        );
        assert!(receipt.quality().passes_basic_orientation_checks());
        let json = receipt.to_json();
        assert!(json.contains("\"authority\":\"estimate\""));
        assert!(json.contains("\"sign_confidence\":\"uncertified\""));

        let p_in = Point3::new(0.3, 0.3, 0.3);
        let p_out = Point3::new(2.5, 2.5, 2.5);
        let sdf_interior = imported.evidence().value.eval(p_in, cx).signed_distance;
        let sdf_exterior = imported.evidence().value.eval(p_out, cx).signed_distance;
        // Exact analytical signed distances to tetrahedron (0,0,0)-(2,0,0)-(0,2,0)-(0,0,2):
        // interior p_in=(0.3,0.3,0.3) is 0.3 from coordinate planes (slanted face is 1.1/sqrt(3) > 0.3);
        // exterior p_out=(2.5,2.5,2.5) projects orthogonally onto slanted face x+y+z=2 at (2/3,2/3,2/3),
        // giving exact distance (2.5*3 - 2)/sqrt(3) = 5.5/sqrt(3).
        let exact_in = -0.3_f64;
        let exact_out = 5.5_f64 / 3.0_f64.sqrt();
        let bound_hi = receipt.combined_numerical().hi;
        assert!(
            sdf_interior < -0.1
                && sdf_exterior > 1.0
                && (sdf_interior - exact_in).abs() <= bound_hi
                && (sdf_exterior - exact_out).abs() <= bound_hi,
            "imported SDF must bracket analytic oracle within combined_numerical().hi={bound_hi:.4}: in={sdf_interior:.4} (exact {exact_in:.4}), out={sdf_exterior:.4} (exact {exact_out:.4})"
        );

        // Positive unit-cube STEP tessellation import check (center (0,0,0), side 1.0 -> exact SDF -0.5 at origin)
        let cube_imp = import_step_tessellation(
            &parsed,
            shapes::cube(Point3::new(0.0, 0.0, 0.0), 1.0),
            tessellator(),
            dev,
            unit_m.clone(),
            0.25,
            cx,
        )
        .expect("closed unit cube STEP tessellation must convert to TiledSdf");
        assert_eq!(
            cube_imp.receipt().combined_numerical().kind,
            NumericalKind::Estimate
        );
        let cube_center = cube_imp
            .evidence()
            .value
            .eval(Point3::new(0.0, 0.0, 0.0), cx)
            .signed_distance;
        assert!(
            (cube_center - (-0.5)).abs() <= cube_imp.receipt().combined_numerical().hi,
            "unit cube center SDF {cube_center:.4} must lie within combined bound of -0.5"
        );

        // Provenance sensitivity: changing deviation OR perturbing one vertex moves fingerprints
        let alt_dev = import_step_tessellation(
            &parsed,
            decoded.soup().clone(),
            tessellator(),
            NumericalCertificate::estimate(0.0, 0.03),
            unit_m.clone(),
            0.25,
            cx,
        )
        .expect("alternate deviation import must succeed");
        assert_ne!(
            receipt.output_provenance(),
            alt_dev.receipt().output_provenance(),
            "changed deviation certificate must change output provenance"
        );
        let mut perturbed_soup = decoded.soup().clone();
        perturbed_soup.positions[1].x += 0.05;
        let alt_geom = import_step_tessellation(
            &parsed,
            perturbed_soup,
            tessellator(),
            dev,
            unit_m.clone(),
            0.25,
            cx,
        )
        .expect("perturbed geometry import must succeed");
        assert_ne!(
            receipt.source_tessellation_fingerprint(),
            alt_geom.receipt().source_tessellation_fingerprint(),
            "perturbed vertex must move source_tessellation_fingerprint"
        );
        assert_ne!(
            receipt.output_provenance(),
            alt_geom.receipt().output_provenance(),
            "perturbed vertex must move output_provenance"
        );

        // 3. Deterministic pure-Rust STEP AP203 export + bit-exact re-import round trip
        let exported = export_decoded_faceted_brep(&decoded, export_meta(), cx)
            .expect("strict FACETED_BREP export must succeed");
        assert_eq!(exported.receipt().writer_version(), STEP_FACETED_EXPORT_VERSION);
        assert_eq!(
            exported.receipt().output_decoder_receipt().profile(),
            StepFacetedProfile::ConfigControlDesign
        );
        let exported_text = core::str::from_utf8(exported.bytes()).expect("ASCII Part-21 output");
        assert!(
            exported_text.contains("O''Connor"),
            "STEP string apostrophes must be canonically doubled"
        );

        let re_parsed = parse_step(exported.bytes()).expect("exported STEP must re-parse");
        let re_decoded = decode_faceted_brep_with_limits(
            &re_parsed,
            exported.receipt().output_decoder_receipt().root_id(),
            StepFacetedLimits::default(),
            cx,
        )
        .expect("exported STEP must re-decode cleanly");
        assert_eq!(decoded.soup().triangles, re_decoded.soup().triangles);
        assert_eq!(decoded.soup().positions.len(), re_decoded.soup().positions.len());
        for (a, b) in decoded
            .soup()
            .positions
            .iter()
            .zip(&re_decoded.soup().positions)
        {
            assert_eq!(a.x.to_bits(), b.x.to_bits());
            assert_eq!(a.y.to_bits(), b.y.to_bits());
            assert_eq!(a.z.to_bits(), b.z.to_bits());
        }

        let re_imported = import_step_tessellation(
            &re_parsed,
            re_decoded.soup().clone(),
            tessellator(),
            dev,
            unit_m,
            0.25,
            cx,
        )
        .expect("re-imported STEP solid must convert to identical SDF");
        let re_in = re_imported.evidence().value.eval(p_in, cx).signed_distance;
        let re_out = re_imported.evidence().value.eval(p_out, cx).signed_distance;
        let roundtrip_sdf_diff = (re_in - sdf_interior).abs().max((re_out - sdf_exterior).abs());
        assert_eq!(
            roundtrip_sdf_diff, 0.0,
            "round-trip STEP -> SDF must reproduce signed distances identically"
        );

        push_f64(sdf_interior);
        push_f64(sdf_exterior);
        push_f64(receipt.combined_numerical().hi);
        payload.extend_from_slice(exported.bytes());
        payload.extend_from_slice(json.as_bytes());
        let digest = hash_bytes(&payload).0;

        CadStepMetrics {
            exported_bytes: exported.bytes().len(),
            sdf_interior,
            sdf_exterior,
            roundtrip_sdf_diff,
            combined_upper_bound: receipt.combined_numerical().hi,
            digest,
        }
    })
}

#[test]
fn e7_cad_step_interchange_end_to_end_gate() {
    let run1 = run_cad_step_pipeline();
    let run2 = run_cad_step_pipeline();
    assert_eq!(
        run1.digest, run2.digest,
        "independent CAD/STEP interchange replay must be bitwise identical"
    );

    // =========================================================================
    // Hostile Negative Twin: 6/6 Stable Typed Refusals
    // =========================================================================
    let gate = CancelGate::new_clock_free();
    let unit_m = UnitId::try_new("m").expect("m");
    let dev = NumericalCertificate::estimate(0.0, 0.02);

    with_cx(&gate, |cx| {
        let parsed = parse_step(unit_tetra_step_source().as_bytes()).expect("valid fixture");
        let decoded = decode_faceted_brep_with_limits(&parsed, 60, StepFacetedLimits::default(), cx)
            .expect("valid brep");

        // 1. Open/leaky solid refuses with localized BoundaryEdge defect and zero hole-fill
        let mut leaky = shapes::cube(Point3::new(0.0, 0.0, 0.0), 1.0);
        leaky.triangles.pop();
        let err_leaky = import_step_tessellation(
            &parsed,
            leaky,
            tessellator(),
            dev,
            unit_m.clone(),
            0.5,
            cx,
        )
        .expect_err("leaky open solid must refuse SDF publication");
        match err_leaky {
            StepImportRefusal::MeshIntegrity {
                quality,
                defects,
                repairs,
                ..
            } => {
                assert!(quality.boundary_edges > 0);
                assert!(defects.iter().any(|d| d.kind == StepMeshDefectKind::BoundaryEdge));
                assert!(repairs.iter().all(|r| r.defect != "boundary-hole"));
            }
            other => panic!("expected MeshIntegrity refusal for leaky solid, got {other:?}"),
        }

        // 2. Non-manifold 3-face edge refuses with localized MeshIntegrity defect
        let non_manifold = Soup {
            positions: vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.0, 0.0, 0.0),
                Point3::new(0.0, 1.0, 0.0),
                Point3::new(0.0, -1.0, 0.0),
                Point3::new(0.0, 0.0, 1.0),
            ],
            triangles: vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
        };
        let err_nm = import_step_tessellation(
            &parsed,
            non_manifold,
            tessellator(),
            dev,
            unit_m.clone(),
            0.5,
            cx,
        )
        .expect_err("non-manifold edge must refuse");
        assert!(
            matches!(err_nm, StepImportRefusal::MeshIntegrity { .. }),
            "expected MeshIntegrity for non-manifold fin, got {err_nm:?}"
        );

        // 3. Export resource cap refuses before writing
        let mut tight_limits = StepFacetedExportLimits::default();
        tight_limits.faceted.max_vertices = 3;
        let err_cap =
            export_decoded_faceted_brep_with_limits(&decoded, export_meta(), tight_limits, cx)
                .expect_err("vertex cap exceeded must refuse");
        assert!(
            matches!(
                err_cap,
                StepFacetedExportRefusal::Resource {
                    stage: "source-vertices",
                    ..
                }
            ),
            "expected Resource refusal on vertex cap, got {err_cap:?}"
        );

        // 4. A control character in STEP metadata refuses with Syntax refusal
        let bad_meta = StepFacetedExportMetadata::new(
            "part.step",
            "2026-12-14",
            "control-\u{0007}",
            "FrankenSim",
            "",
        );
        let err_control = export_decoded_faceted_brep(&decoded, bad_meta, cx)
            .expect_err("a control character in the metadata must refuse");
        assert!(
            matches!(
                err_control,
                StepFacetedExportRefusal::Syntax { stage: "write", .. }
            ),
            "expected Syntax refusal for a control character, got {err_control:?}"
        );
    });

    // 5. Non-deterministic execution mode refuses STEP-to-SDF publication
    with_mode_cx(&gate, ExecMode::Fast, |fast_cx| {
        let parsed = parse_step(unit_tetra_step_source().as_bytes()).expect("valid fixture");
        let err_mode = import_step_tessellation(
            &parsed,
            shapes::cube(Point3::new(0.0, 0.0, 0.0), 1.0),
            tessellator(),
            dev,
            unit_m.clone(),
            0.5,
            fast_cx,
        )
        .expect_err("Fast non-deterministic mode must refuse STEP publication");
        assert!(
            matches!(err_mode, StepImportRefusal::Admission { .. }),
            "expected Admission refusal in Fast mode, got {err_mode:?}"
        );
    });

    // 6. Cooperative cancellation refuses export cleanly
    let cancelled = CancelGate::new_clock_free();
    cancelled.request();
    with_cx(&gate, |active_cx| {
        let parsed = parse_step(unit_tetra_step_source().as_bytes()).expect("valid fixture");
        let decoded =
            decode_faceted_brep_with_limits(&parsed, 60, StepFacetedLimits::default(), active_cx)
                .expect("valid brep");
        with_cx(&cancelled, |cancel_cx| {
            let err_cancel = export_decoded_faceted_brep(&decoded, export_meta(), cancel_cx)
                .expect_err("cancelled export must refuse");
            assert!(
                matches!(err_cancel, StepFacetedExportRefusal::Cancelled { stage: "entry" }),
                "expected Cancelled refusal, got {err_cancel:?}"
            );
        });
    });

    println!(
        "E7_CAD_STEP_OK exported_bytes={} sdf_in={:.4} sdf_out={:.4} roundtrip_sdf_diff={:.3e} bound_hi={:.4} hostile_refusals=6/6 digest={:02x}{:02x}{:02x}{:02x}",
        run1.exported_bytes,
        run1.sdf_interior,
        run1.sdf_exterior,
        run1.roundtrip_sdf_diff,
        run1.combined_upper_bound,
        run1.digest[0],
        run1.digest[1],
        run1.digest[2],
        run1.digest[3],
    );
}
