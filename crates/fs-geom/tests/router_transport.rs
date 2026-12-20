//! Comprehensive Gauntlet G0-G5 tests for `frankensim-epic-foundations-huq.10.1`:
//! - Content-complete SampledSdf lineage & canonical bytes round-trip/tamper refusals
//! - Typed ChartArtifact transport, multi-edge chains, two representation round trips,
//!   and rooted ConversionWitnessDag closure verification
//! - Hostile/tamper/missing/extra/duplicate/wrong-type/authority/budget/cancellation
//!   refusals with zero partial oracle commit

use std::collections::BTreeMap;
use std::sync::Arc;

use asupersync::types::Budget;
use fs_evidence::{Evidence, ProvenanceHash};
use fs_exec::{CancelGate, Cx, ExecMode, StreamKey};
use fs_geom::fixtures::{BoxChart, SphereChart};
use fs_geom::{
    Aabb, CANONICAL_GEOMETRY_UNITS_FRAME_V1, Chart, ChartArtifact, Convert, ConverterSpec,
    CostOracle, EdgeOutcome, ErrBudget, ErrorModel, ExecuteErrorKind, LineageBudget,
    MemoryCostOracle, Point3, RouteRequest, Router, SampledSdf, SampledSdfDecodeError,
    TransportEdgeRunner,
};

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0x1010_0001,
                kernel_id: 101,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn sphere_artifact(radius: f64) -> ChartArtifact {
    let sphere = SphereChart {
        center: Point3::new(0.0, 0.0, 0.0),
        radius,
    };
    let mut bytes = b"fs-geom/frep-sphere/v1:".to_vec();
    bytes.extend_from_slice(&radius.to_bits().to_le_bytes());
    ChartArtifact::new(
        "frep",
        "fs-geom/frep-sphere/v1",
        CANONICAL_GEOMETRY_UNITS_FRAME_V1,
        bytes,
        Some(Arc::new(sphere)),
    )
    .expect("valid sphere frep artifact")
}

struct RealSampledSdfRunner {
    budget: ErrBudget,
    target_repr: &'static str,
    cost_s: f64,
}

impl TransportEdgeRunner for RealSampledSdfRunner {
    fn convert(&self, input: &ChartArtifact, cx: &Cx<'_>) -> Result<EdgeOutcome, String> {
        let chart = input
            .chart()
            .ok_or_else(|| "missing live Chart on input ChartArtifact".to_string())?;
        struct DynChart<'a>(&'a dyn Chart);
        impl Chart for DynChart<'_> {
            fn eval(&self, x: Point3, cx: &Cx<'_>) -> fs_geom::ChartSample {
                self.0.eval(x, cx)
            }
            fn support(&self) -> Aabb {
                self.0.support()
            }
            fn trace_step_claim(&self) -> fs_geom::TraceStepClaim {
                self.0.trace_step_claim()
            }
            fn name(&self) -> &'static str {
                self.0.name()
            }
            fn differentiability(&self) -> fs_geom::Differentiability {
                self.0.differentiability()
            }
        }
        let cert = DynChart(chart.as_ref())
            .convert(self.budget, cx)
            .map_err(|d| d.to_string())?;
        let ev = cert.into_evidence();
        let policy = ev.provenance;
        let qoi = ev.qoi;
        let lo = ev.numerical.lo;
        let hi = ev.numerical.hi;
        let sdf = ev.value;
        let bytes = sdf.canonical_bytes();
        let artifact = ChartArtifact::new(
            self.target_repr,
            fs_geom::SAMPLED_SDF_ARTIFACT_SCHEMA_V1,
            CANONICAL_GEOMETRY_UNITS_FRAME_V1,
            bytes,
            Some(Arc::new(sdf)),
        )
        .map_err(|e| e.to_string())?;
        let scalar = Evidence::enclosed(qoi, lo, hi, policy)
            .certified()
            .map_err(|e| format!("{e:?}"))?;
        EdgeOutcome::certified(scalar, self.cost_s)
            .and_then(|o| o.with_artifact(artifact, policy))
            .map_err(|e| e.to_string())
    }
}

struct SyntheticTransformRunner {
    target_repr: String,
    tag: &'static [u8],
    error_abs: f64,
    cost_s: f64,
    certified: bool,
    omit_artifact: bool,
    tamper_digest: bool,
}

impl TransportEdgeRunner for SyntheticTransformRunner {
    fn convert(&self, input: &ChartArtifact, _cx: &Cx<'_>) -> Result<EdgeOutcome, String> {
        let mut bytes = Vec::with_capacity(self.tag.len() + input.canonical_bytes().len());
        bytes.extend_from_slice(self.tag);
        bytes.extend_from_slice(input.canonical_bytes());
        let policy = ProvenanceHash::chain(
            "test-transform-policy/v1",
            &[ProvenanceHash::of_bytes(self.tag), input.content_digest()],
        );
        let outcome = if self.certified {
            let scalar = Evidence::enclosed(self.error_abs, 0.0, self.error_abs, policy)
                .certified()
                .map_err(|e| format!("{e:?}"))?;
            EdgeOutcome::certified(scalar, self.cost_s).map_err(|e| e.to_string())?
        } else {
            EdgeOutcome::estimated(self.error_abs, 0.0, self.error_abs, policy, self.cost_s)
                .map_err(|e| e.to_string())?
        };
        if self.omit_artifact {
            return Ok(outcome);
        }
        let artifact = if self.tamper_digest {
            let mut tampered = bytes.clone();
            tampered[0] ^= 0xFF;
            ChartArtifact::from_declared_digest(
                self.target_repr.clone(),
                "test/tampered/v1",
                CANONICAL_GEOMETRY_UNITS_FRAME_V1,
                tampered,
                ProvenanceHash::of_bytes(&bytes),
                None,
            )
            .map_err(|e| e.to_string())?
        } else {
            ChartArtifact::new(
                self.target_repr.clone(),
                "test/transform-artifact/v1",
                CANONICAL_GEOMETRY_UNITS_FRAME_V1,
                bytes,
                input.chart().cloned(),
            )
            .map_err(|e| e.to_string())?
        };
        if self.tamper_digest {
            // Bypass EdgeOutcome::with_artifact check? EdgeOutcome::with_artifact refuses tampered
            // artifacts directly — verify that boundary too!
            return outcome.with_artifact(artifact, policy).map_err(|e| e.to_string());
        }
        outcome
            .with_artifact(artifact, policy)
            .map_err(|e| e.to_string())
    }
}

#[test]
fn sampled_sdf_provenance_commits_to_geometry_policy_and_roundtrips_canonical_bytes() {
    with_cx(|cx| {
        let s1 = SphereChart {
            center: Point3::new(0.0, 0.0, 0.0),
            radius: 0.5,
        };
        let s2 = SphereChart {
            center: Point3::new(0.0, 0.0, 0.0),
            radius: 0.75,
        };
        assert_eq!(s1.name(), s2.name(), "same chart name");

        let b_coarse = ErrBudget { abs_sd_error: 0.25 };
        let b_fine = ErrBudget { abs_sd_error: 0.12 };

        let ev_s1 = s1.convert(b_coarse, cx).unwrap().into_evidence();
        let ev_s1_replay = s1.convert(b_coarse, cx).unwrap().into_evidence();
        let ev_s2 = s2.convert(b_coarse, cx).unwrap().into_evidence();
        let ev_s1_fine = s1.convert(b_fine, cx).unwrap().into_evidence();
        let clip_a = Aabb {
            min: Point3::new(-0.4, -0.4, -0.4),
            max: Point3::new(0.4, 0.4, 0.4),
        };
        let clip_b = Aabb {
            min: Point3::new(-0.3, -0.3, -0.3),
            max: Point3::new(0.3, 0.3, 0.3),
        };
        let ev_clip_a = s1.convert_clipped(b_coarse, clip_a, cx).unwrap();
        let ev_clip_b = s1.convert_clipped(b_coarse, clip_b, cx).unwrap();

        // Replay determinism: exact bytes and provenance.
        assert_eq!(ev_s1.provenance, ev_s1_replay.provenance);
        assert_eq!(ev_s1.value.canonical_bytes(), ev_s1_replay.value.canonical_bytes());

        // Same-name different-geometry, different-budget, and different-clip NEVER collide.
        assert_ne!(ev_s1.provenance, ev_s2.provenance);
        assert_ne!(ev_s1.value.content_digest(), ev_s2.value.content_digest());
        assert_ne!(ev_s1.provenance, ev_s1_fine.provenance);
        assert_ne!(ev_s1.provenance, ev_clip_a.provenance);
        assert_ne!(ev_clip_a.provenance, ev_clip_b.provenance);

        // Canonical bytes decode round-trip preserves exact queries and digest.
        let bytes = ev_s1.value.canonical_bytes();
        let decoded = SampledSdf::from_canonical_bytes(&bytes).expect("valid decode");
        assert_eq!(decoded.content_digest(), ev_s1.value.content_digest());
        let probe = Point3::new(0.15, -0.2, 0.05);
        assert_eq!(
            decoded.eval(probe, cx).signed_distance.to_bits(),
            ev_s1.value.eval(probe, cx).signed_distance.to_bits()
        );

        // Adversarial decode refusals: truncation, trailing byte, unknown schema.
        assert!(matches!(
            SampledSdf::from_canonical_bytes(&bytes[..bytes.len() - 4]),
            Err(SampledSdfDecodeError::Truncated { .. })
        ));
        let mut with_trailing = bytes.clone();
        with_trailing.push(0x42);
        assert!(matches!(
            SampledSdf::from_canonical_bytes(&with_trailing),
            Err(SampledSdfDecodeError::TrailingBytes { remaining: 1 })
        ));
        let mut bad_schema = bytes;
        bad_schema[8] ^= 0x01;
        assert!(matches!(
            SampledSdf::from_canonical_bytes(&bad_schema),
            Err(SampledSdfDecodeError::UnknownSchema { .. })
        ));
    });
}

#[test]
fn execute_transport_handles_identity_one_edge_multi_edge_and_two_round_trips() {
    with_cx(|cx| {
        let mut router = Router::new();
        router
            .register(ConverterSpec {
                from: "frep".to_string(),
                to: "sdf".to_string(),
                name: "frep->sdf/sampled".to_string(),
                base_cost_s: 0.05,
                error: ErrorModel::AdditiveAbs(0.25),
                certified: true,
            })
            .unwrap();
        router
            .register(ConverterSpec {
                from: "sdf".to_string(),
                to: "voxel".to_string(),
                name: "sdf->voxel/pack".to_string(),
                base_cost_s: 0.02,
                error: ErrorModel::AdditiveAbs(0.05),
                certified: true,
            })
            .unwrap();
        router
            .register(ConverterSpec {
                from: "voxel".to_string(),
                to: "frep_rt".to_string(),
                name: "voxel->frep_rt/reconstruct".to_string(),
                base_cost_s: 0.03,
                error: ErrorModel::AdditiveAbs(0.05),
                certified: true,
            })
            .unwrap();

        let mut oracle = MemoryCostOracle::new();

        // 0. Identity route (frep -> frep): 0 edges, 0 intermediates, verified witness DAG.
        let id_plan = router
            .plan(
                &RouteRequest {
                    from: "frep".to_string(),
                    to: "frep".to_string(),
                    scale: 1.0,
                    max_abs_error: 0.0,
                    max_cost_s: 1.0,
                },
                &oracle,
            )
            .unwrap();
        let src = sphere_artifact(0.5);
        let id_routed = router
            .execute_transport(
                &id_plan,
                src.clone(),
                &BTreeMap::new(),
                &mut oracle,
                LineageBudget::default(),
                cx,
            )
            .unwrap();
        assert!(id_routed.intermediate_artifacts().is_empty());
        assert_eq!(
            id_routed.destination_artifact().content_digest(),
            src.content_digest()
        );
        id_routed.verify().unwrap();

        // 1. One-edge real Convert<SampledSdf> route (frep -> sdf).
        let plan_1 = router
            .plan(
                &RouteRequest {
                    from: "frep".to_string(),
                    to: "sdf".to_string(),
                    scale: 0.5,
                    max_abs_error: 0.30,
                    max_cost_s: 1.0,
                },
                &oracle,
            )
            .unwrap();
        let runners: BTreeMap<String, Box<dyn TransportEdgeRunner>> = BTreeMap::from([
            (
                "frep->sdf/sampled".to_string(),
                Box::new(RealSampledSdfRunner {
                    budget: ErrBudget { abs_sd_error: 0.25 },
                    target_repr: "sdf",
                    cost_s: 0.04,
                }) as Box<dyn TransportEdgeRunner>,
            ),
            (
                "sdf->voxel/pack".to_string(),
                Box::new(SyntheticTransformRunner {
                    target_repr: "voxel".to_string(),
                    tag: b"VOX1:",
                    error_abs: 0.04,
                    cost_s: 0.02,
                    certified: true,
                    omit_artifact: false,
                    tamper_digest: false,
                }) as Box<dyn TransportEdgeRunner>,
            ),
            (
                "voxel->frep_rt/reconstruct".to_string(),
                Box::new(SyntheticTransformRunner {
                    target_repr: "frep_rt".to_string(),
                    tag: b"FRT1:",
                    error_abs: 0.03,
                    cost_s: 0.03,
                    certified: true,
                    omit_artifact: false,
                    tamper_digest: false,
                }) as Box<dyn TransportEdgeRunner>,
            ),
        ]);

        let r1_a = router
            .execute_transport(
                &plan_1,
                src.clone(),
                &runners,
                &mut oracle,
                LineageBudget::default(),
                cx,
            )
            .unwrap();
        assert_eq!(r1_a.destination_artifact().repr_kind(), "sdf");
        assert!(r1_a.intermediate_artifacts().is_empty());
        assert_eq!(r1_a.witness_dag().nodes.len(), 1);
        r1_a.verify().unwrap();
        let dst_chart = r1_a
            .destination_artifact()
            .chart()
            .expect("live destination chart transported");
        let true_sd = SphereChart {
            center: Point3::new(0.0, 0.0, 0.0),
            radius: 0.5,
        }
        .eval(Point3::new(0.2, 0.1, 0.0), cx)
        .signed_distance;
        let routed_sd = dst_chart
            .eval(Point3::new(0.2, 0.1, 0.0), cx)
            .signed_distance;
        assert!((routed_sd - true_sd).abs() <= r1_a.chain().receipt().numerical.hi);

        // 2. Multi-edge round trip (frep -> sdf -> voxel -> frep_rt) retains both intermediates
        //    and composes error bounds deterministically across replay.
        let mut oracle_rt1 = MemoryCostOracle::new();
        let mut oracle_rt2 = MemoryCostOracle::new();
        let plan_3 = router
            .plan(
                &RouteRequest {
                    from: "frep".to_string(),
                    to: "frep_rt".to_string(),
                    scale: 0.5,
                    max_abs_error: 0.40,
                    max_cost_s: 1.0,
                },
                &oracle_rt1,
            )
            .unwrap();
        let rt_a = router
            .execute_transport(
                &plan_3,
                src.clone(),
                &runners,
                &mut oracle_rt1,
                LineageBudget::default(),
                cx,
            )
            .unwrap();
        let rt_b = router
            .execute_transport(
                &plan_3,
                src,
                &runners,
                &mut oracle_rt2,
                LineageBudget::default(),
                cx,
            )
            .unwrap();
        assert_eq!(rt_a.intermediate_artifacts().len(), 2);
        assert_eq!(rt_a.intermediate_artifacts()[0].repr_kind(), "sdf");
        assert_eq!(rt_a.intermediate_artifacts()[1].repr_kind(), "voxel");
        assert_eq!(rt_a.destination_artifact().repr_kind(), "frep_rt");
        assert_eq!(rt_a.witness_dag().nodes.len(), 3);
        assert_eq!(rt_a.witness_dag().root_id, rt_b.witness_dag().root_id);
        assert_eq!(
            rt_a.destination_artifact().canonical_bytes(),
            rt_b.destination_artifact().canonical_bytes()
        );
        rt_a.verify().unwrap();

        // Second distinct representation round trip: BoxChart (different geometry) produces
        // distinct witness root and destination digest through the exact same router.
        let box_chart = BoxChart {
            aabb: Aabb {
                min: Point3::new(-0.4, -0.4, -0.4),
                max: Point3::new(0.4, 0.4, 0.4),
            },
        };
        let box_src = ChartArtifact::new(
            "frep",
            "fs-geom/frep-box/v1",
            CANONICAL_GEOMETRY_UNITS_FRAME_V1,
            b"fs-geom/frep-box/v1:0.4".to_vec(),
            Some(Arc::new(box_chart)),
        )
        .unwrap();
        let mut oracle_box = MemoryCostOracle::new();
        let rt_box = router
            .execute_transport(
                &plan_3,
                box_src,
                &runners,
                &mut oracle_box,
                LineageBudget::default(),
                cx,
            )
            .unwrap();
        assert_ne!(rt_box.witness_dag().root_id, rt_a.witness_dag().root_id);
        assert_ne!(
            rt_box.destination_artifact().content_digest(),
            rt_a.destination_artifact().content_digest()
        );
        rt_box.verify().unwrap();

        // Hostile closure checks: missing, extra, duplicate, or tampered intermediate MUST refuse!
        assert_eq!(
            rt_a.witness_dag()
                .verify_closure(
                    rt_a.source_artifact(),
                    &rt_a.intermediate_artifacts()[..1],
                    rt_a.destination_artifact()
                )
                .unwrap_err()
                .kind,
            ExecuteErrorKind::ArtifactMismatch
        );
        let mut extra = rt_a.intermediate_artifacts().to_vec();
        extra.push(rt_a.intermediate_artifacts()[0].clone());
        assert_eq!(
            rt_a.witness_dag()
                .verify_closure(rt_a.source_artifact(), &extra, rt_a.destination_artifact())
                .unwrap_err()
                .kind,
            ExecuteErrorKind::ArtifactMismatch
        );
        let dup = vec![
            rt_a.intermediate_artifacts()[0].clone(),
            rt_a.intermediate_artifacts()[0].clone(),
        ];
        assert_eq!(
            rt_a.witness_dag()
                .verify_closure(rt_a.source_artifact(), &dup, rt_a.destination_artifact())
                .unwrap_err()
                .kind,
            ExecuteErrorKind::ArtifactMismatch
        );
        let tampered_dst = ChartArtifact::from_declared_digest(
            "frep_rt",
            rt_a.destination_artifact().schema_id(),
            CANONICAL_GEOMETRY_UNITS_FRAME_V1,
            b"corrupted-bytes".to_vec(),
            rt_a.destination_artifact().content_digest(),
            None,
        )
        .unwrap();
        assert_eq!(
            rt_a.witness_dag()
                .verify_closure(
                    rt_a.source_artifact(),
                    rt_a.intermediate_artifacts(),
                    &tampered_dst
                )
                .unwrap_err()
                .kind,
            ExecuteErrorKind::ArtifactMismatch
        );
    });
}

#[test]
fn execute_transport_refuses_missing_wrong_kind_authority_budget_and_cancel_without_oracle_commit() {
    let mut router = Router::new();
    let spec1 = ConverterSpec {
        from: "a".to_string(),
        to: "b".to_string(),
        name: "a->b".to_string(),
        base_cost_s: 0.1,
        error: ErrorModel::AdditiveAbs(0.1),
        certified: true,
    };
    let spec2 = ConverterSpec {
        from: "b".to_string(),
        to: "c".to_string(),
        name: "b->c".to_string(),
        base_cost_s: 0.1,
        error: ErrorModel::AdditiveAbs(0.1),
        certified: true,
    };
    router.register(spec1.clone()).unwrap();
    router.register(spec2.clone()).unwrap();

    let src = ChartArtifact::new(
        "a",
        "test/a/v1",
        CANONICAL_GEOMETRY_UNITS_FRAME_V1,
        b"source-a-payload-0123456789".to_vec(),
        None,
    )
    .unwrap();

    with_cx(|cx| {
        let mut oracle = MemoryCostOracle::new();
        let plan = router
            .plan(
                &RouteRequest {
                    from: "a".to_string(),
                    to: "c".to_string(),
                    scale: 1.0,
                    max_abs_error: 0.5,
                    max_cost_s: 1.0,
                },
                &oracle,
            )
            .unwrap();

        // 1. Missing artifact -> MissingArtifact, zero oracle commit.
        let runners_missing: BTreeMap<String, Box<dyn TransportEdgeRunner>> = BTreeMap::from([
            (
                "a->b".to_string(),
                Box::new(SyntheticTransformRunner {
                    target_repr: "b".to_string(),
                    tag: b"B:",
                    error_abs: 0.05,
                    cost_s: 0.05,
                    certified: true,
                    omit_artifact: true,
                    tamper_digest: false,
                }) as Box<dyn TransportEdgeRunner>,
            ),
            (
                "b->c".to_string(),
                Box::new(SyntheticTransformRunner {
                    target_repr: "c".to_string(),
                    tag: b"C:",
                    error_abs: 0.05,
                    cost_s: 0.05,
                    certified: true,
                    omit_artifact: false,
                    tamper_digest: false,
                }) as Box<dyn TransportEdgeRunner>,
            ),
        ]);
        let err = router
            .execute_transport(
                &plan,
                src.clone(),
                &runners_missing,
                &mut oracle,
                LineageBudget::default(),
                cx,
            )
            .unwrap_err();
        assert_eq!(err.kind, ExecuteErrorKind::MissingArtifact);
        assert_eq!(oracle.measured_cost_s(&spec1).unwrap(), None);

        // 2. Wrong destination repr_kind -> ArtifactMismatch, zero oracle commit.
        let runners_wrong_kind: BTreeMap<String, Box<dyn TransportEdgeRunner>> = BTreeMap::from([
            (
                "a->b".to_string(),
                Box::new(SyntheticTransformRunner {
                    target_repr: "wrong_kind".to_string(),
                    tag: b"B:",
                    error_abs: 0.05,
                    cost_s: 0.05,
                    certified: true,
                    omit_artifact: false,
                    tamper_digest: false,
                }) as Box<dyn TransportEdgeRunner>,
            ),
            (
                "b->c".to_string(),
                Box::new(SyntheticTransformRunner {
                    target_repr: "c".to_string(),
                    tag: b"C:",
                    error_abs: 0.05,
                    cost_s: 0.05,
                    certified: true,
                    omit_artifact: false,
                    tamper_digest: false,
                }) as Box<dyn TransportEdgeRunner>,
            ),
        ]);
        let err = router
            .execute_transport(
                &plan,
                src.clone(),
                &runners_wrong_kind,
                &mut oracle,
                LineageBudget::default(),
                cx,
            )
            .unwrap_err();
        assert_eq!(err.kind, ExecuteErrorKind::ArtifactMismatch);
        assert_eq!(oracle.measured_cost_s(&spec1).unwrap(), None);

        // 3. Invalid authority (certified edge returns estimated) -> Evidence, zero oracle commit.
        let runners_weak: BTreeMap<String, Box<dyn TransportEdgeRunner>> = BTreeMap::from([
            (
                "a->b".to_string(),
                Box::new(SyntheticTransformRunner {
                    target_repr: "b".to_string(),
                    tag: b"B:",
                    error_abs: 0.05,
                    cost_s: 0.05,
                    certified: false,
                    omit_artifact: false,
                    tamper_digest: false,
                }) as Box<dyn TransportEdgeRunner>,
            ),
            (
                "b->c".to_string(),
                Box::new(SyntheticTransformRunner {
                    target_repr: "c".to_string(),
                    tag: b"C:",
                    error_abs: 0.05,
                    cost_s: 0.05,
                    certified: true,
                    omit_artifact: false,
                    tamper_digest: false,
                }) as Box<dyn TransportEdgeRunner>,
            ),
        ]);
        let err = router
            .execute_transport(
                &plan,
                src.clone(),
                &runners_weak,
                &mut oracle,
                LineageBudget::default(),
                cx,
            )
            .unwrap_err();
        assert_eq!(err.kind, ExecuteErrorKind::Evidence);
        assert_eq!(oracle.measured_cost_s(&spec1).unwrap(), None);

        // 4. Lineage node & byte budget exhaustion -> LineageBudgetExceeded, zero oracle commit.
        let runners_ok: BTreeMap<String, Box<dyn TransportEdgeRunner>> = BTreeMap::from([
            (
                "a->b".to_string(),
                Box::new(SyntheticTransformRunner {
                    target_repr: "b".to_string(),
                    tag: b"B:",
                    error_abs: 0.05,
                    cost_s: 0.05,
                    certified: true,
                    omit_artifact: false,
                    tamper_digest: false,
                }) as Box<dyn TransportEdgeRunner>,
            ),
            (
                "b->c".to_string(),
                Box::new(SyntheticTransformRunner {
                    target_repr: "c".to_string(),
                    tag: b"C:",
                    error_abs: 0.05,
                    cost_s: 0.05,
                    certified: true,
                    omit_artifact: false,
                    tamper_digest: false,
                }) as Box<dyn TransportEdgeRunner>,
            ),
        ]);
        let err_nodes = router
            .execute_transport(
                &plan,
                src.clone(),
                &runners_ok,
                &mut oracle,
                LineageBudget {
                    max_lineage_nodes: 1,
                    max_lineage_bytes: 1024 * 1024,
                },
                cx,
            )
            .unwrap_err();
        assert_eq!(err_nodes.kind, ExecuteErrorKind::LineageBudgetExceeded);
        assert!(err_nodes.detail.contains("consumed=2"));
        assert_eq!(oracle.measured_cost_s(&spec1).unwrap(), None);

        let err_bytes = router
            .execute_transport(
                &plan,
                src.clone(),
                &runners_ok,
                &mut oracle,
                LineageBudget {
                    max_lineage_nodes: 16,
                    max_lineage_bytes: 40,
                },
                cx,
            )
            .unwrap_err();
        assert_eq!(err_bytes.kind, ExecuteErrorKind::LineageBudgetExceeded);
        assert_eq!(oracle.measured_cost_s(&spec1).unwrap(), None);
    });

    // 5. Cancellation before edge execution refuses with Cancelled & leaves oracle untouched.
    let gate = CancelGate::new();
    gate.request();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 9,
                kernel_id: 9,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let mut oracle = MemoryCostOracle::new();
        let plan = router
            .plan(
                &RouteRequest {
                    from: "a".to_string(),
                    to: "c".to_string(),
                    scale: 1.0,
                    max_abs_error: 0.5,
                    max_cost_s: 1.0,
                },
                &oracle,
            )
            .unwrap();
        let err = router
            .execute_transport(
                &plan,
                src,
                &BTreeMap::new(),
                &mut oracle,
                LineageBudget::default(),
                &cx,
            )
            .unwrap_err();
        assert_eq!(err.kind, ExecuteErrorKind::Cancelled);
        assert_eq!(oracle.measured_cost_s(&spec1).unwrap(), None);
        assert_eq!(oracle.measured_cost_s(&spec2).unwrap(), None);
    });
}
