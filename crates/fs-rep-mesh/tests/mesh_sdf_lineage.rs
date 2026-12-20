//! Content-complete mesh-to-SDF conversion lineage & Rep Router transport
//! integration tests (`frankensim-epic-foundations-huq.10.1`).

use std::collections::BTreeMap;
use std::sync::Arc;

use asupersync::types::Budget;
use fs_evidence::NumericalKind;
use fs_exec::{CancelGate, Cx, ExecMode, StreamKey};
use fs_geom::{
    CANONICAL_GEOMETRY_UNITS_FRAME_V1, Chart, ChartArtifact, ConverterSpec, EdgeOutcome,
    ErrorModel, LineageBudget, MemoryCostOracle, Point3, RouteRequest, Router,
    TransportEdgeRunner,
};
use fs_rep_mesh::{DcOptions, MeshChart, dual_contour, mesh_soup_content_digest, mesh_to_sdf, shapes};
use fs_rep_sdf::TILED_SDF_ARTIFACT_SCHEMA_V1;

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0x1010_0002,
                kernel_id: 102,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

#[test]
fn mesh_to_sdf_lineage_distinguishes_geometry_and_target_h_and_replays_identically() {
    with_cx(|cx| {
        let cube_a = MeshChart::new(shapes::cube(Point3::new(0.0, 0.0, 0.0), 0.5));
        let cube_b = MeshChart::new(shapes::cube(Point3::new(0.0, 0.0, 0.0), 0.75));
        assert_eq!(cube_a.name(), cube_b.name(), "both charts share name 'mesh'");

        let ev_a1 = mesh_to_sdf(&cube_a, 0.25, cx).expect("mesh->sdf a coarse");
        let ev_a1_replay = mesh_to_sdf(&cube_a, 0.25, cx).expect("mesh->sdf a replay");
        let ev_a2 = mesh_to_sdf(&cube_a, 0.15, cx).expect("mesh->sdf a fine");
        let ev_b = mesh_to_sdf(&cube_b, 0.25, cx).expect("mesh->sdf b coarse");

        // Replay is bitwise identical on both TiledSdf bytes and Evidence provenance.
        assert_eq!(ev_a1.provenance, ev_a1_replay.provenance);
        assert_eq!(
            ev_a1.value.canonical_bytes(),
            ev_a1_replay.value.canonical_bytes()
        );
        // Same chart name with different geometry or different target_h never collides.
        assert_ne!(ev_a1.provenance, ev_b.provenance);
        assert_ne!(ev_a1.value.content_digest(), ev_b.value.content_digest());
        assert_ne!(ev_a1.provenance, ev_a2.provenance);
        assert_ne!(
            mesh_soup_content_digest(cube_a.soup(), cube_a.name(), cube_a.support()),
            mesh_soup_content_digest(cube_b.soup(), cube_b.name(), cube_b.support())
        );

        // Honesty discipline preserved: generic mesh winding sign stays Estimate.
        assert_eq!(ev_a1.numerical.kind, NumericalKind::Estimate);
        assert_eq!(ev_a1.value.abstract_distance_kind(), NumericalKind::Estimate);
    });
}

#[test]
fn mesh_to_tiled_sdf_to_sampled_sdf_executes_through_canonical_rep_router() {
    struct MeshToTiledSdfRunner {
        mesh: Arc<MeshChart>,
        target_h: f64,
    }
    impl TransportEdgeRunner for MeshToTiledSdfRunner {
        fn convert(&self, _input: &ChartArtifact, cx: &Cx<'_>) -> Result<EdgeOutcome, String> {
            let ev = mesh_to_sdf(&self.mesh, self.target_h, cx).map_err(|e| format!("{e:?}"))?;
            let policy = ev.provenance;
            let qoi = ev.qoi;
            let hi = ev.numerical.hi;
            let sdf = ev.value;
            let bytes = sdf.canonical_bytes();
            let artifact = ChartArtifact::new(
                "tiled_sdf",
                TILED_SDF_ARTIFACT_SCHEMA_V1,
                CANONICAL_GEOMETRY_UNITS_FRAME_V1,
                bytes,
                Some(Arc::new(sdf)),
            )
            .map_err(|e| e.to_string())?;
            EdgeOutcome::estimated(qoi, 0.0, hi, policy, 0.05)
                .and_then(|o| o.with_artifact(artifact, policy))
                .map_err(|e| e.to_string())
        }
    }

    struct TiledSdfToMeshRunner {
        dc_h: f64,
    }
    impl TransportEdgeRunner for TiledSdfToMeshRunner {
        fn convert(&self, input: &ChartArtifact, cx: &Cx<'_>) -> Result<EdgeOutcome, String> {
            let chart = input
                .chart()
                .ok_or_else(|| "missing live TiledSdf chart".to_string())?;
            let (soup, stats) = dual_contour(chart.as_ref(), DcOptions::sharp(self.dc_h), cx)
                .map_err(|e| format!("{e:?}"))?;
            if soup.triangles.is_empty() {
                return Err("dual_contour extracted empty mesh".to_string());
            }
            let reconstructed = MeshChart::new(soup);
            let dst_digest = mesh_soup_content_digest(
                reconstructed.soup(),
                reconstructed.name(),
                reconstructed.support(),
            );
            let policy = fs_evidence::ProvenanceHash::chain(
                "convert/tiled-sdf-to-mesh-dc/v1",
                &[
                    input.content_digest(),
                    fs_evidence::ProvenanceHash::of_bytes(&self.dc_h.to_bits().to_le_bytes()),
                    fs_evidence::ProvenanceHash::of_bytes(&(stats.triangles as u64).to_le_bytes()),
                    dst_digest,
                ],
            );
            let mut bytes = Vec::with_capacity(
                32 + reconstructed.soup().positions.len() * 24
                    + reconstructed.soup().triangles.len() * 12,
            );
            bytes.extend_from_slice(&dst_digest.0.to_le_bytes());
            for p in &reconstructed.soup().positions {
                bytes.extend_from_slice(&p.x.to_bits().to_le_bytes());
                bytes.extend_from_slice(&p.y.to_bits().to_le_bytes());
                bytes.extend_from_slice(&p.z.to_bits().to_le_bytes());
            }
            for &[a, b, c] in &reconstructed.soup().triangles {
                bytes.extend_from_slice(&a.to_le_bytes());
                bytes.extend_from_slice(&b.to_le_bytes());
                bytes.extend_from_slice(&c.to_le_bytes());
            }
            let artifact = ChartArtifact::new(
                "mesh_reconstructed",
                "fs-rep-mesh/soup-artifact/v1",
                CANONICAL_GEOMETRY_UNITS_FRAME_V1,
                bytes,
                Some(Arc::new(reconstructed)),
            )
            .map_err(|e| e.to_string())?;
            let est_err = (3.0_f64.sqrt() * self.dc_h).min(0.5);
            EdgeOutcome::estimated(est_err, 0.0, est_err, policy, 0.05)
                .and_then(|o| o.with_artifact(artifact, policy))
                .map_err(|e| e.to_string())
        }
    }

    with_cx(|cx| {
        let mesh = Arc::new(MeshChart::new(shapes::cube(Point3::new(0.0, 0.0, 0.0), 0.5)));
        let soup_digest = mesh_soup_content_digest(mesh.soup(), mesh.name(), mesh.support());
        let src_artifact = ChartArtifact::new(
            "mesh",
            "fs-rep-mesh/soup/v1",
            CANONICAL_GEOMETRY_UNITS_FRAME_V1,
            soup_digest.0.to_le_bytes().to_vec(),
            Some(mesh.clone()),
        )
        .unwrap();

        let mut router = Router::new();
        router
            .register(ConverterSpec {
                from: "mesh".to_string(),
                to: "tiled_sdf".to_string(),
                name: "mesh->tiled_sdf/v2".to_string(),
                base_cost_s: 0.1,
                error: ErrorModel::AdditiveAbs(1.0),
                certified: false,
            })
            .unwrap();
        router
            .register(ConverterSpec {
                from: "tiled_sdf".to_string(),
                to: "mesh_reconstructed".to_string(),
                name: "tiled_sdf->mesh/dc-v1".to_string(),
                base_cost_s: 0.1,
                error: ErrorModel::AdditiveAbs(0.6),
                certified: false,
            })
            .unwrap();

        let mut oracle = MemoryCostOracle::new();
        let plan = router
            .plan(
                &RouteRequest {
                    from: "mesh".to_string(),
                    to: "mesh_reconstructed".to_string(),
                    scale: 0.5,
                    max_abs_error: 2.0,
                    max_cost_s: 1.0,
                },
                &oracle,
            )
            .unwrap();
        let runners: BTreeMap<String, Box<dyn TransportEdgeRunner>> = BTreeMap::from([
            (
                "mesh->tiled_sdf/v2".to_string(),
                Box::new(MeshToTiledSdfRunner {
                    mesh: mesh.clone(),
                    target_h: 0.25,
                }) as Box<dyn TransportEdgeRunner>,
            ),
            (
                "tiled_sdf->mesh/dc-v1".to_string(),
                Box::new(TiledSdfToMeshRunner { dc_h: 0.25 }) as Box<dyn TransportEdgeRunner>,
            ),
        ]);

        let routed = router
            .execute_transport(
                &plan,
                src_artifact,
                &runners,
                &mut oracle,
                LineageBudget::default(),
                cx,
            )
            .expect("2-edge mesh -> tiled_sdf -> mesh_reconstructed round trip must succeed");
        assert_eq!(routed.intermediate_artifacts().len(), 1);
        assert_eq!(routed.intermediate_artifacts()[0].repr_kind(), "tiled_sdf");
        assert_eq!(routed.destination_artifact().repr_kind(), "mesh_reconstructed");
        assert_eq!(routed.witness_dag().nodes.len(), 2);
        routed.verify().unwrap();
    });
}
