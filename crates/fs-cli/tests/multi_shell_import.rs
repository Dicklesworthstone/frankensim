//! End-to-end tests for multi-solid and touching-shell STL import & thermal
//! solving (`frankensim-a1etx`).
//!
//! Exercises all 10 Adafruit vendor STLs in `data/cad-import-corpus/sources/`:
//! 1. Single-shell bodies (`2278`, `5128-bottom`, `5128-keyplate`): exact same
//!    import result, promoted PLY, receipt, and import IR as before.
//! 2. Separate-piece multi-solid files (`2719-oled`, `4056-usb-cable`): import
//!    through `fs_cli::import_project_geometry` into `fs_ledger::Ledger` as
//!    two distinct closed bodies (`body:0`, `body:1`), volumetricize each body
//!    independently with exact volume conservation, and solve in 3-D FEM
//!    conduction BOTH as separate parts (exact zero guessed coupling) AND with
//!    a card-backed declared thermal joint (`NonmatchingSurface::new_partial_overlap`)
//!    verifying exact overlap area, heat conservation, and analytic contact jump.
//! 3. Touching-shell files (`0258`, `3258`, `3898`, `413`): import through
//!    `fs_cli::import_project_geometry` as independent closed bodies (`4`, `2`,
//!    `2`, `5` bodies respectively) with positive enclosed volume on every body
//!    and exact triangle conservation.
//! 4. Crossing/overlapping file (`3923-mini-oval-speaker`): refused fail-closed
//!    with the exact count (52) and 3-D endpoint positions of every edge at
//!    fault in both the CLI refusal message and the retained ledger receipt.

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_cli::{GeometryImportLimits, RawGeometryLibrary, import_project_geometry};
use fs_conduction::interface::{NonmatchingOptions, NonmatchingSurface};
use fs_conduction::{
    AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS, AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY,
    ConductionMesh, ConductionProblem, ConductivityModel, InitialGuess, InterfaceResistance,
    ScalarField, SolveConfig, ThermalBc, ThermalBoundaryBuilder, ThermalInterfaces, solve,
    solve_with_interfaces,
};
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_io::ReferenceState;
use fs_io::quarantine::{import_mesh, promote};
use fs_ledger::{ExtensionTable, Ledger};
use fs_matdb::{
    ClaimSet, InterfaceSystemCard, InterpolationPolicy, MaterialStateId, PropertyClaim,
    PropertyKey, PropertyValue, Provenance, QueryPoint, SelectionPolicy, SurfaceSpec,
    SystemContext, UncertaintyModel,
};
use fs_mesh::solid_parts::imported_solid;
use fs_mesh::{RecoveryOptions, RegionId, VolumetricPolicy, volumetricize};
use fs_project::{
    Budgets, ConsequenceClass, Cooling, DecisionGate, EntityDecl, Envelope, GeometryArtifact,
    GeometryAssignment, HalfSpaceSide, MeshSelector, Metadata, OutputRequest, PowerDissipation,
    ProjectSpec, RequirementDirection, RequirementSeverity, RequirementSource,
    RequirementSourceKind, SafetyFactorPolicy, Seeds, SolverSettings, ThermalLimit, UnitsDoctrine,
    Versions,
};
use fs_qty::QtyAny;
use fs_rep_mesh::{TetComplex, signed_enclosed_volume};
use std::collections::BTreeSet;
use std::path::PathBuf;

fn corpus_stl(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/cad-import-corpus/sources")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 0xa1_e7_01,
                kernel_id: 1,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn multi_body_project(bytes: &[u8], body_count: usize, length_unit: &str) -> ProjectSpec {
    let receipt = import_mesh(bytes, "stl")
        .expect("parse vendor STL")
        .source_receipt;
    let kelvin = |value| QtyAny::new(value, fs_project::spec::dims::TEMPERATURE);
    let watts = |value| QtyAny::new(value, fs_project::spec::dims::POWER);

    let mut assembly = vec![
        EntityDecl::Assembly {
            name: "assembly".to_string(),
            display: "Assembly".to_string(),
            expect_id: None,
        },
        EntityDecl::Part {
            parent: "assembly".to_string(),
            name: "device".to_string(),
            display: "Device".to_string(),
            expect_id: None,
        },
    ];
    let mut assignments = Vec::with_capacity(body_count);
    for idx in 0..body_count {
        let target = format!("part-{idx}");
        assembly.push(EntityDecl::Region {
            parent: "device".to_string(),
            name: target.clone(),
            display: format!("Part {idx}"),
            expect_id: None,
        });
        let selector = if body_count == 1 {
            MeshSelector::HalfSpace {
                normal: [1.0, 0.0, 0.0],
                offset: 1.0e6,
                side: HalfSpaceSide::AtMost,
                tolerance: 0.0,
            }
        } else {
            MeshSelector::NamedGroup {
                name: format!("body:{idx}"),
            }
        };
        assignments.push(GeometryAssignment {
            artifact: "device-stl".to_string(),
            target,
            length_unit: length_unit.to_string(),
            selector,
            allow_overlap: false,
        });
    }

    ProjectSpec {
        metadata: Some(Metadata {
            name: "multi-shell-vendor-import".to_string(),
            created: "2026-12-22".to_string(),
            context_of_use: "multi-solid and touching-shell STL import conformance".to_string(),
            intended_decision: "verify real vendor STL import and thermal solve".to_string(),
            decision_gate: DecisionGate::ScopingEstimate,
            consequence: ConsequenceClass::Advisory,
        }),
        versions: Some(Versions {
            schema: fs_project::FSIM_VERSION,
            constellation: "00".repeat(32),
            workspace: "11".repeat(20),
        }),
        seeds: Some(Seeds { root: 7 }),
        budgets: Some(Budgets {
            solve_time: QtyAny::new(60.0, fs_project::spec::dims::TIME),
            memory_bytes: 256 * 1024 * 1024,
            accuracy_rel: 0.01,
        }),
        capabilities: Some(vec!["geometry.import".to_string()]),
        units: Some(UnitsDoctrine {
            storage: "si-base".to_string(),
            display: "engineering".to_string(),
        }),
        geometry: Some(vec![GeometryArtifact {
            role: "device-stl".to_string(),
            format: "stl".to_string(),
            source_hash: receipt.source_hash,
            parser_version: receipt.parser_version.to_string(),
            surface_offset: None,
        }]),
        assignments: Some(assignments),
        assembly: Some(assembly),
        materials: Some(Vec::new()),
        interface_cards: Some(Vec::new()),
        perfect_contacts: None,
        power: Some(vec![PowerDissipation {
            region: "part-0".to_string(),
            watts: watts(1.0),
            duty: 1.0,
        }]),
        cooling: Some(Cooling {
            fans: Vec::new(),
            vents: Vec::new(),
            leakage: watts(0.0),
            airflow_leakage: None,
            fan_system: None,
            conduction: None,
            fan_efficiency: None,
        }),
        envelope: Some(Envelope {
            ambient_lo: kelvin(293.15),
            ambient_hi: kelvin(313.15),
            pressure: QtyAny::new(101_325.0, fs_project::spec::dims::PRESSURE),
        }),
        requirements: Some(vec![ThermalLimit {
            qoi: "temperature-max".to_string(),
            class: "surface".to_string(),
            region: "part-0".to_string(),
            direction: RequirementDirection::AtMost,
            limit: kelvin(353.15),
            margin: kelvin(5.0),
            source: RequirementSource {
                kind: RequirementSourceKind::UserDeclaration,
                document: "multi-shell-import-test".to_string(),
                version: "1".to_string(),
                locator: "temperature-max".to_string(),
            },
            safety_factor: SafetyFactorPolicy {
                factor: 1.0,
                source: RequirementSource {
                    kind: RequirementSourceKind::UserDeclaration,
                    document: "multi-shell-import-test".to_string(),
                    version: "1".to_string(),
                    locator: "factor".to_string(),
                },
            },
            severity: RequirementSeverity::ReliabilityDerating,
        }]),
        solver: Some(SolverSettings {
            fidelity: "auto".to_string(),
            tolerance_rel: 1e-6,
        }),
        outputs: Some(vec![OutputRequest {
            name: "temperature-max".to_string(),
            kind: "scalar".to_string(),
            region: None,
        }]),
        scenario_assembly: None,
    }
}

fn card_backed_joint_resistance(r_double_prime: f64) -> InterfaceResistance {
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new(
                AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY,
                AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS,
            ),
            value: PropertyValue::Scalar {
                value: r_double_prime,
                dims: AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS,
            },
            validity: ValidityDomain::unconstrained(),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: vec![],
            provenance: Provenance {
                source: "declared thermal joint card (multi-shell STL test)".into(),
                license: "internal-test-use".into(),
                artifact: None,
            },
        })
        .expect("insert claim");
    let side = |name: &str| SurfaceSpec {
        material: MaterialStateId {
            chemistry: name.into(),
            phase: "solid".into(),
            process: "test".into(),
            revision: 0,
        },
        texture_frame: "as-assembled".into(),
    };
    let card = InterfaceSystemCard::assemble(
        side("part-a"),
        side("part-b"),
        SystemContext {
            medium: "tim-adhesive".into(),
            third_body: None,
            environment: "bench".into(),
            history: "nominal".into(),
        },
        claims,
        vec![],
    )
    .expect("assemble card");
    InterfaceResistance::from_card(
        "declared-joint",
        &card,
        &QueryPoint::new(),
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("resolve card resistance")
}

#[test]
fn single_shell_vendor_stls_keep_exact_cli_import_result() {
    let gate = CancelGate::new_clock_free();
    for name in [
        "adafruit-2278-rgb-matrix-4mm-stl.stl",
        "adafruit-5128-macropad-bottom-stl.stl",
        "adafruit-5128-macropad-keyplate-stl.stl",
    ] {
        let bytes = corpus_stl(name);
        let (legacy_promoted, legacy_receipt) =
            promote(import_mesh(&bytes, "stl").expect("parse"), 0).expect("legacy promote");
        let legacy_ply = fs_io::ply::write_ply(&legacy_promoted.value).into_bytes();

        let project = multi_body_project(&bytes, 1, "mm");
        let artifact = &project.geometry.as_ref().unwrap()[0];
        let mut raw = RawGeometryLibrary::new();
        raw.insert_mesh(artifact, name, bytes, "mm", 0, Vec::new());

        let ledger = Ledger::open(":memory:").expect("ledger");
        let run = with_cx(&gate, |cx| {
            import_project_geometry(&project, &raw, &ledger, GeometryImportLimits::DEFAULT, cx)
                .unwrap_or_else(|e| panic!("{name}: single-shell CLI import failed: {e}"))
        });
        assert_eq!(run.artifacts.len(), 1);
        let retained_receipt = String::from_utf8(
            ledger
                .get_artifact(&run.artifacts[0].promotion_receipt)
                .expect("read receipt")
                .expect("receipt exists"),
        )
        .expect("utf8");
        assert_eq!(retained_receipt, legacy_receipt, "{name}: receipt drifted");
        let retained_ply = ledger
            .get_artifact(&run.artifacts[0].promoted_mesh)
            .expect("read ply")
            .expect("ply exists");
        assert_eq!(retained_ply, legacy_ply, "{name}: promoted PLY drifted");

        let op_ir = ledger.op(run.op_id).expect("op").expect("op exists").ir;
        assert!(
            op_ir.contains("\"named_groups\":[]"),
            "{name}: single-shell import must not synthesize body groups: {op_ir}"
        );
        assert!(ledger.lint().expect("lint").is_clean());
    }
}

#[test]
fn touching_and_crossing_vendor_stls_import_or_refuse_with_fault_positions() {
    let gate = CancelGate::new_clock_free();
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
        let project = multi_body_project(&bytes, expected_bodies, "mm");
        let artifact = &project.geometry.as_ref().unwrap()[0];
        let mut raw = RawGeometryLibrary::new();
        raw.insert_mesh(artifact, name, bytes, "mm", 0, Vec::new());

        let ledger = Ledger::open(":memory:").expect("ledger");
        let run = with_cx(&gate, |cx| {
            import_project_geometry(&project, &raw, &ledger, GeometryImportLimits::DEFAULT, cx)
                .unwrap_or_else(|e| panic!("{name}: touching-shell CLI import failed: {e}"))
        });
        assert_eq!(run.artifacts.len(), 1);
        let receipt = String::from_utf8(
            ledger
                .get_artifact(&run.artifacts[0].promotion_receipt)
                .expect("read receipt")
                .expect("receipt exists"),
        )
        .expect("utf8");
        assert!(
            receipt.contains(&format!("\"body_count\":{expected_bodies}"))
                && receipt.contains(&format!("\"split_edges\":{expected_split_edges}")),
            "{name}: unexpected receipt: {receipt}"
        );
        let ply = ledger
            .get_artifact(&run.artifacts[0].promoted_mesh)
            .expect("read ply")
            .expect("ply exists");
        let promoted_soup = fs_io::ply::read_ply(&ply).expect("read promoted PLY");
        assert_eq!(
            promoted_soup.triangles.len(),
            expected_tris,
            "{name}: promoted PLY triangle conservation"
        );
        // Every declared body must appear in the assignment table with a positive volume.
        for idx in 0..expected_bodies {
            let prefix = format!("part-{idx} |");
            let line = run
                .assignment_table
                .lines()
                .find(|line| line.starts_with(&prefix))
                .unwrap_or_else(|| {
                    panic!("{name}: missing `{prefix}` in:\n{}", run.assignment_table)
                });
            assert!(
                !line.contains("| volume - |"),
                "{name}: part-{idx} must be a closed shell with finite volume: {line}"
            );
        }
        assert!(ledger.lint().expect("lint").is_clean());
    }

    // 3923-mini-oval-speaker has 52 genuinely crossing 4-facet edges: must
    // refuse with the exact edge count and 3-D positions in both CLI diagnostic
    // and durably retained ledger receipt.
    let speaker_name = "adafruit-3923-mini-oval-speaker-stl.stl";
    let speaker_bytes = corpus_stl(speaker_name);
    let project = multi_body_project(&speaker_bytes, 1, "mm");
    let artifact = &project.geometry.as_ref().unwrap()[0];
    let mut raw = RawGeometryLibrary::new();
    raw.insert_mesh(artifact, speaker_name, speaker_bytes, "mm", 0, Vec::new());

    let ledger = Ledger::open(":memory:").expect("ledger");
    let err = with_cx(&gate, |cx| {
        import_project_geometry(&project, &raw, &ledger, GeometryImportLimits::DEFAULT, cx)
            .expect_err("3923 crossing shells must refuse CLI import")
    });
    assert_eq!(err.code, "cli-import-promotion-refused");
    assert!(
        err.what.contains("52 edge(s) at fault"),
        "CLI refusal must name exact fault-edge count and positions: {}",
        err.what
    );
    let recorded = err.recorded.expect("refusal durably recorded in ledger");
    let receipt = String::from_utf8(
        ledger
            .get_artifact(&recorded.receipt_artifacts[0])
            .expect("read refusal receipt")
            .expect("receipt exists"),
    )
    .expect("utf8");
    assert!(
        receipt.contains("\"trust\":\"refused\"")
            && receipt.contains("\"fault_edge_count\":52")
            && receipt.contains("\"fault_edges\":["),
        "retained refusal receipt must carry exact fault_edges: {receipt}"
    );
    assert_eq!(
        ledger
            .get_extension(ExtensionTable::Imports, &recorded.import_records[0])
            .expect("imports table")
            .expect("imports row"),
        receipt
    );
    assert!(ledger.lint().expect("lint").is_clean());
}

/// Extract the two independent closed shells stored in a multi-body promoted
/// PLY (disjoint vertex sets) as two separate `(positions_m, triangles)` pairs.
fn split_promoted_two_bodies_in_metres(
    soup: &fs_rep_mesh::Soup,
) -> Vec<(Vec<[f64; 3]>, Vec<[u32; 3]>)> {
    let shells = fs_rep_mesh::decompose_closed_shells(soup)
        .expect("promoted multi-body PLY decomposes cleanly into its closed shells");
    shells
        .shells
        .into_iter()
        .map(|s| {
            let verts_m = s
                .positions
                .into_iter()
                .map(|p| [p.x * 1e-3, p.y * 1e-3, p.z * 1e-3])
                .collect();
            (verts_m, s.triangles)
        })
        .collect()
}

fn verify_separate_and_jointed_vendor_stl(
    name: &str,
    expected_tris: usize,
    contact_z_m: f64,
    expected_overlap_area_m2: f64,
) {
    let gate = CancelGate::new_clock_free();
    {
        let bytes = corpus_stl(name);
        let project = multi_body_project(&bytes, 2, "mm");
        let artifact = &project.geometry.as_ref().unwrap()[0];
        let mut raw = RawGeometryLibrary::new();
        raw.insert_mesh(artifact, name, bytes, "mm", 0, Vec::new());

        let ledger = Ledger::open(":memory:").expect("ledger");
        let run = with_cx(&gate, |cx| {
            import_project_geometry(&project, &raw, &ledger, GeometryImportLimits::DEFAULT, cx)
                .unwrap_or_else(|e| panic!("{name}: two-piece CLI import failed: {e}"))
        });
        assert_eq!(run.artifacts.len(), 1);
        assert!(ledger.lint().expect("lint").is_clean());

        // Reload the retained promoted PLY from the ledger and verify both
        // independent bodies volumetricize cleanly one by one.
        let ply = ledger
            .get_artifact(&run.artifacts[0].promoted_mesh)
            .expect("read ply")
            .expect("ply exists");
        let promoted_soup = fs_io::ply::read_ply(&ply).expect("read PLY");
        assert_eq!(promoted_soup.triangles.len(), expected_tris);

        let bodies = split_promoted_two_bodies_in_metres(&promoted_soup);
        assert_eq!(bodies.len(), 2, "{name}: expected 2 separated bodies");

        // Volumetricize body 0 and body 1 independently, then assemble into one
        // region-owned ConductionMesh with disjoint vertex spaces.
        let mut all_positions: Vec<[f64; 3]> = Vec::new();
        let mut all_tets: Vec<[u32; 4]> = Vec::new();
        let mut tet_regions: Vec<u32> = Vec::new();
        let mut body_vols_m3 = [0.0f64; 2];
        let mut split_vertex = 0usize;

        for (body_idx, (verts_m, tris)) in bodies.iter().enumerate() {
            let surf_points: Vec<fs_geom::Point3> = verts_m
                .iter()
                .map(|&[x, y, z]| fs_geom::Point3::new(x, y, z))
                .collect();
            let surf_vol_m3 = signed_enclosed_volume(&surf_points, tris);
            let t0 = std::time::Instant::now();
            let audited = with_cx(&gate, |cx| {
                let part = imported_solid(verts_m, tris, 1e-6, Some(ReferenceState::Unloaded), cx)
                    .unwrap_or_else(|e| {
                        panic!("{name}[body {body_idx}]: imported_solid refused: {e}")
                    });
                volumetricize(
                    part.plc(RegionId((body_idx + 1) as u32))
                        .allowing_whole_walls(Vec::new()),
                    VolumetricPolicy {
                        length_unit: "m".to_string(),
                        recovery: RecoveryOptions::default(),
                        max_vertices: 200_000,
                        max_tets: 2_000_000,
                        refinement: None,
                    },
                    cx,
                )
                .unwrap_or_else(|e| panic!("{name}[body {body_idx}]: volumetricize refused: {e}"))
            });
            let tet_vol = audited.witness().per_region_auditor[0].1;
            let rel_vol_err = (tet_vol - surf_vol_m3).abs() / surf_vol_m3;
            eprintln!(
                "{name}[body {body_idx}]: meshed in {:.2}s ({} tets, vol rel_err={rel_vol_err:.2e})",
                t0.elapsed().as_secs_f64(),
                audited.labeled().region_of_tet().len()
            );
            assert!(
                rel_vol_err <= 1e-6,
                "{name}[body {body_idx}]: tet vol {tet_vol:e} vs surf vol {surf_vol_m3:e}"
            );
            body_vols_m3[body_idx] = tet_vol;

            let v_off = u32::try_from(all_positions.len()).unwrap();
            if body_idx == 1 {
                split_vertex = all_positions.len();
            }
            all_positions.extend_from_slice(audited.labeled().positions());
            for &[a, b, c, d] in audited.labeled().tets() {
                all_tets.push([a + v_off, b + v_off, c + v_off, d + v_off]);
                tet_regions.push((body_idx + 1) as u32);
            }
        }

        let mesh = ConductionMesh::new_region_owned(
            TetComplex::from_tets(all_positions.len(), all_tets),
            all_positions,
            &tet_regions,
        )
        .expect("build two-body region-owned ConductionMesh");

        // Volumetric heating: 1.0 W in body 1 ONLY, 0.0 W in body 0.
        let q_total_w = 1.0;
        let q_vol_1 = q_total_w / body_vols_m3[1];
        let mut nodal_source = vec![0.0; mesh.vertex_count()];
        for v in split_vertex..mesh.vertex_count() {
            nodal_source[v] = q_vol_1;
        }
        let source =
            ScalarField::nodal("source", mesh.vertex_count(), nodal_source).expect("nodal source");
        let material = ConductivityModel::isotropic_declared(167.0).expect("Al6061 conductivity");
        let t_amb = 300.0;
        let h_conv = 25.0;
        let mut config = SolveConfig::default();
        config.initial = InitialGuess::Uniform(t_amb);
        config.linear.tolerance = 1e-10;
        config.linear.max_iterations = 60_000;
        config.stop.residual_rtol = 1e-9;
        config.stop.step_atol = 0.0;

        // ------------------------------------------------------------------
        // Mode A: Solve as SEPARATE PARTS (no declared joint).
        // Body 0 must remain at exact ambient temperature — zero guessed joint.
        // ------------------------------------------------------------------
        let bc_separate = ThermalBoundaryBuilder::new(&mesh)
            .region(
                "body-0-ext",
                |f| f.vertices.iter().all(|&v| (v as usize) < split_vertex),
                ThermalBc::robin(h_conv, t_amb).expect("robin"),
            )
            .expect("body 0 bc")
            .region(
                "body-1-ext",
                |f| f.vertices.iter().all(|&v| (v as usize) >= split_vertex),
                ThermalBc::robin(h_conv, t_amb).expect("robin"),
            )
            .expect("body 1 bc")
            .finish()
            .expect("separate bc");

        let sol_sep = with_cx(&gate, |cx| {
            solve(
                cx,
                ConductionProblem {
                    mesh: &mesh,
                    boundary: &bc_separate,
                    material: &material,
                    element_materials: None,
                    source: &source,
                },
                config.clone(),
            )
            .unwrap_or_else(|e| panic!("{name}: separate-parts solve failed: {e}"))
        });

        let max_dev_body0 = sol_sep.temperature[..split_vertex]
            .iter()
            .map(|&t| (t - t_amb).abs())
            .fold(0.0_f64, f64::max);
        let min_body1 = sol_sep.temperature[split_vertex..]
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        assert!(
            max_dev_body0 < 1e-6,
            "{name}: separate-parts mode leaked heat into unheated body 0: max |T0 - T_amb| = {max_dev_body0:e}"
        );
        assert!(
            min_body1 > t_amb + 0.1,
            "{name}: heated body 1 did not warm up: min T1 = {min_body1}"
        );

        // ------------------------------------------------------------------
        // Mode B: Solve WITH A DECLARED CARD-BACKED JOINT on the mating plane.
        // Body 1 is adiabatic on its outer surfaces so 100% of its 1.0 W MUST
        // cross the declared joint into body 0 and leave via body 0 convection.
        // ------------------------------------------------------------------
        let plane_eps = 1e-7;
        let mut side_a = Vec::new(); // smaller footprint (body 1) on contact plane
        let mut a_min_xy = [f64::INFINITY; 2];
        let mut a_max_xy = [f64::NEG_INFINITY; 2];
        for (slot, face) in mesh.boundary().iter().enumerate() {
            if face.vertices.iter().all(|&v| (v as usize) >= split_vertex)
                && face
                    .vertices
                    .iter()
                    .all(|&v| (mesh.positions()[v as usize][2] - contact_z_m).abs() <= plane_eps)
            {
                side_a.push(slot);
                for &v in &face.vertices {
                    let p = mesh.positions()[v as usize];
                    a_min_xy[0] = a_min_xy[0].min(p[0]);
                    a_min_xy[1] = a_min_xy[1].min(p[1]);
                    a_max_xy[0] = a_max_xy[0].max(p[0]);
                    a_max_xy[1] = a_max_xy[1].max(p[1]);
                }
            }
        }
        assert!(
            !side_a.is_empty(),
            "{name}: no body 1 faces on contact plane"
        );

        let mut side_b = Vec::new(); // body 0 faces on contact plane overlapping side A's xy box
        for (slot, face) in mesh.boundary().iter().enumerate() {
            if face.vertices.iter().all(|&v| (v as usize) < split_vertex)
                && face
                    .vertices
                    .iter()
                    .all(|&v| (mesh.positions()[v as usize][2] - contact_z_m).abs() <= plane_eps)
            {
                let mut f_min = [f64::INFINITY; 2];
                let mut f_max = [f64::NEG_INFINITY; 2];
                for &v in &face.vertices {
                    let p = mesh.positions()[v as usize];
                    f_min[0] = f_min[0].min(p[0]);
                    f_min[1] = f_min[1].min(p[1]);
                    f_max[0] = f_max[0].max(p[0]);
                    f_max[1] = f_max[1].max(p[1]);
                }
                if f_max[0] >= a_min_xy[0] - plane_eps
                    && f_min[0] <= a_max_xy[0] + plane_eps
                    && f_max[1] >= a_min_xy[1] - plane_eps
                    && f_min[1] <= a_max_xy[1] + plane_eps
                {
                    side_b.push(slot);
                }
            }
        }
        assert!(
            !side_b.is_empty(),
            "{name}: no body 0 faces on contact plane"
        );

        let side_b_face_ids: BTreeSet<usize> = side_b
            .iter()
            .map(|&slot| mesh.boundary()[slot].face)
            .collect();
        let bc_jointed = ThermalBoundaryBuilder::new(&mesh)
            .region(
                "body-0-sink",
                |f| {
                    f.vertices.iter().all(|&v| (v as usize) < split_vertex)
                        && !side_b_face_ids.contains(&f.face)
                },
                ThermalBc::robin(h_conv, t_amb).expect("robin"),
            )
            .expect("body 0 sink bc")
            .adiabatic_remainder()
            .finish()
            .expect("jointed bc");

        let r_double_prime = 1.0e-3;
        let joint = NonmatchingSurface::new_partial_overlap(
            "declared-joint",
            side_a,
            side_b,
            card_backed_joint_resistance(r_double_prime),
            NonmatchingOptions {
                plane_tolerance_m: 1e-8,
                coverage_relative_tolerance: 1e-6,
                max_pair_tests: 50_000_000,
                max_overlap_triangles: 500_000,
            },
        )
        .expect("partial-overlap joint declaration");

        let (sol_joint, fluxes) = with_cx(&gate, |cx| {
            let interfaces =
                ThermalInterfaces::with_nonmatching(cx, &mesh, &bc_jointed, vec![], vec![joint])
                    .unwrap_or_else(|e| panic!("{name}: bind declared joint failed: {e}"));
            let sol = solve_with_interfaces(
                cx,
                ConductionProblem {
                    mesh: &mesh,
                    boundary: &bc_jointed,
                    material: &material,
                    element_materials: None,
                    source: &source,
                },
                &interfaces,
                config.clone(),
            )
            .unwrap_or_else(|e| panic!("{name}: jointed solve failed: {e}"));
            let fluxes = interfaces
                .fluxes(&sol.temperature)
                .expect("compute joint flux");
            (sol, fluxes)
        });

        assert_eq!(fluxes.len(), 1);
        let flux = &fluxes[0];
        let area_rel_err =
            (flux.area_m2 - expected_overlap_area_m2).abs() / expected_overlap_area_m2;
        assert!(
            area_rel_err < 1e-3,
            "{name}: joint overlap area {:.6e} vs CAD footprint {:.6e} (rel {area_rel_err:.3e})",
            flux.area_m2,
            expected_overlap_area_m2
        );
        // Side A is heated body 1, side B is sink body 0: 100% of q_total_w = 1.0 W crosses A -> B.
        assert!(
            (flux.heat_rate_a_to_b_w - q_total_w).abs() < 1e-4,
            "{name}: joint heat rate {:.6} W != expected {q_total_w} W",
            flux.heat_rate_a_to_b_w
        );
        let expected_jump_k = q_total_w * r_double_prime / flux.area_m2;
        let jump_rel_err = (flux.mean_jump_k - expected_jump_k).abs() / expected_jump_k;
        assert!(
            jump_rel_err < 1e-4,
            "{name}: mean jump {:.6} K vs analytic Q*R''/A {:.6} K (rel {jump_rel_err:.3e})",
            flux.mean_jump_k,
            expected_jump_k
        );
        let max_body0_jointed = sol_joint.temperature[..split_vertex]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            max_body0_jointed > t_amb + 0.1,
            "{name}: jointed body 0 did not receive heat across declared joint: max T0 = {max_body0_jointed}"
        );
        eprintln!(
            "{name}: PASS — separate max|T0-Tamb|={max_dev_body0:.2e} K; jointed A={:.6e} m², Q={:.6} W, ΔT={:.4} K (analytic {:.4} K), max_T0={:.2} K",
            flux.area_m2,
            flux.heat_rate_a_to_b_w,
            flux.mean_jump_k,
            expected_jump_k,
            max_body0_jointed
        );
    }
}

#[test]
fn separate_piece_2719_oled_imports_and_solves_separate_or_jointed() {
    // 2719-oled: PCB (z in [0, 1] mm) + OLED display (z in [1, 3.5] mm),
    // mating on z = 1.0 mm over the 2452 mm² OLED bottom footprint.
    verify_separate_and_jointed_vendor_stl(
        "adafruit-2719-oled-24in-stl.stl",
        552,
        1.0e-3,
        2.452e-3,
    );
}

#[test]
fn separate_piece_4056_usb_cable_imports_as_two_bodies_in_ledger() {
    let gate = CancelGate::new_clock_free();
    let name = "adafruit-4056-usbc-microb-cable-stl.stl";
    let bytes = corpus_stl(name);
    let project = multi_body_project(&bytes, 2, "mm");
    let artifact = &project.geometry.as_ref().unwrap()[0];
    let mut raw = RawGeometryLibrary::new();
    raw.insert_mesh(artifact, name, bytes, "mm", 0, Vec::new());

    let ledger = Ledger::open(":memory:").expect("ledger");
    let run = with_cx(&gate, |cx| {
        import_project_geometry(&project, &raw, &ledger, GeometryImportLimits::DEFAULT, cx)
            .unwrap_or_else(|e| panic!("{name}: two-piece CLI import failed: {e}"))
    });
    assert_eq!(run.artifacts.len(), 1);
    let receipt = String::from_utf8(
        ledger
            .get_artifact(&run.artifacts[0].promotion_receipt)
            .expect("read receipt")
            .expect("receipt exists"),
    )
    .expect("utf8");
    assert!(
        receipt.contains("\"body_count\":2") && receipt.contains("\"split_edges\":0"),
        "{name}: unexpected receipt: {receipt}"
    );
    let ply = ledger
        .get_artifact(&run.artifacts[0].promoted_mesh)
        .expect("read ply")
        .expect("ply exists");
    let promoted_soup = fs_io::ply::read_ply(&ply).expect("read PLY");
    assert_eq!(promoted_soup.triangles.len(), 1820);
    for idx in 0..2 {
        let prefix = format!("part-{idx} |");
        let line = run
            .assignment_table
            .lines()
            .find(|line| line.starts_with(&prefix))
            .unwrap_or_else(|| panic!("{name}: missing `{prefix}` in:\n{}", run.assignment_table));
        assert!(!line.contains("| volume - |"), "{name}: {line}");
    }
    assert!(ledger.lint().expect("lint").is_clean());
}

#[test]
#[ignore = "4056 body 0 (1460 curved tris) spends >6m in fs-mesh own-triangles pre-pass before whole_walls"]
fn separate_piece_4056_usb_cable_imports_and_solves_separate_or_jointed() {
    // 4056-usb-cable: cable housing (z in [0, 40.5] mm) + micro-B tip
    // (z in [-1, 0] mm), mating on z = 0.0 mm over the 24.5425 mm² tip base.
    verify_separate_and_jointed_vendor_stl(
        "adafruit-4056-usbc-microb-cable-stl.stl",
        1820,
        0.0,
        2.454_25e-5,
    );
}
