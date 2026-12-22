//! Selective stage reuse, lossless payload codecs, persistent mesh cache, and
//! fork input extraction for the 7-stage thermal `solve` pipeline
//! (bead `frankensim-rc-1109-root-3gc12.29.30`).

use std::cell::RefCell;
use std::collections::BTreeMap;

use fs_airflow::{BranchFlow, CertifiedOperatingBracket, OperatingPoint};
use fs_blake3::{ContentHash, hash_bytes};
use fs_conduction::{
    ConductionMesh, ConductionReport, ConductionSolution, EnergyBalance, ProvenanceClass,
    StopReason,
};
use fs_evidence::{
    Evidence, ModelEvidence, NumericalCertificate, NumericalKind, ProvenanceHash,
    SensitivitySummary, StatisticalCertificate, ValidityDomain,
};
use fs_exec::{CancelGate, Cx};
use fs_io::NamedFaceGroup;
use fs_ivl::Interval;
use fs_ledger::Ledger;
use fs_mesh::AuditedLabeledTetComplex;
use fs_project::DecodedProject;
use fs_qty::{Pressure, VolumetricFlowRate};
use fs_rep_mesh::TetComplex;

use super::{
    ConductionStageProduct, EvidenceWork, FlowNetworkHandoff, ImportIrLimits, ImportIrSource,
    ImportPromotionPolicy, InputPropagation, InvocationWorkLedger, LadderDiscretization,
    PropagatedTerm, QoiProgressSummary, QoiStageInputs, QoiStageProduct, ResumeProof,
    SOLVE_DRIVER_VERSION, SolveDriverState, SolveOutcome, SolveRefusal, SolveRunId, SolveStage,
    StageContext, ThermalSolvePipeline, ThermalStageCommit, VerifiedImport,
    import_verify_receipt, load_latest_state, radiation, run_solve_inner_with_recompute,
    temperature_maximum_region,
};
use crate::cards::CardPackSet;
use crate::import::{GeometryImportLimits, RawGeometryLibrary, ReusedImportBinding};
use crate::json_read::JsonValue;
use crate::recompute_fork::{
    BinDec, BinEnc, ConductionStageKeys, ExactStageLookup, MeshCacheLookup, RecomputeOptions,
    SlackCandidateEntry, SlackStageLookup, StageRecomputeDisposition, StageRecomputeRecord,
    insufficient_slack_refusal, lookup_cached_mesh, lookup_exact_stage, lookup_slack_stage,
    restamp_receipt_binding, solve_assign_key, solve_conduction_keys, solve_flow_network_key,
    solve_import_verify_key, solve_material_resolve_key, solve_qoi_key, stage_code_version_hash,
    store_cached_mesh, store_slack_candidate, store_stage_entry, unwrap_stage_payload,
};
use crate::stage_driver::{RetainedSideArtifact, StageExecution, StageSessionView};
use crate::Diagnostic;

const IMPORT_PAYLOAD_MAGIC: &[u8; 8] = b"FSIMPC1\0";
const TEXT_PAYLOAD_MAGIC: &[u8; 8] = b"FSTXTC1\0";
const FLOW_PAYLOAD_MAGIC: &[u8; 8] = b"FSFLWC1\0";
const COND_PAYLOAD_MAGIC: &[u8; 8] = b"FSCNDC1\0";
const QOI_PAYLOAD_MAGIC: &[u8; 8] = b"FSQOIC1\0";

thread_local! {
    static LAST_MESH_REUSE: RefCell<(bool, f64)> = const { RefCell::new((false, 0.0)) };
}

pub(super) fn reset_last_mesh_reuse() {
    LAST_MESH_REUSE.with(|cell| *cell.borrow_mut() = (false, 0.0));
}

pub(super) fn take_last_mesh_reuse() -> (bool, f64) {
    LAST_MESH_REUSE.with(|cell| {
        let val = *cell.borrow();
        *cell.borrow_mut() = (false, 0.0);
        val
    })
}

/// Persistent ledger-backed volumetric mesh lookup/store invoked by `volumetricize_memo`.
pub(super) fn volumetricize_with_ledger_cache(
    ledger: &Ledger,
    run: SolveRunId,
    mesh_key: ContentHash,
    positions: Vec<[f64; 3]>,
    regions: Vec<fs_mesh::RegionSpec>,
    policy: fs_mesh::VolumetricPolicy,
    cx: &Cx<'_>,
) -> Result<AuditedLabeledTetComplex, fs_mesh::VolumetricError> {
    if let MeshCacheLookup::Hit { audited, wall_s } = lookup_cached_mesh(ledger, &mesh_key) {
        cx.checkpoint()
            .map_err(|_| fs_mesh::VolumetricError::Mesh(fs_mesh::MeshError::Cancelled))?;
        LAST_MESH_REUSE.with(|cell| {
            let mut m = cell.borrow_mut();
            m.0 = true;
            m.1 += wall_s;
        });
        return Ok(audited);
    }
    let started = std::time::Instant::now();
    let audited =
        fs_mesh::volumetricize(fs_mesh::UnverifiedPlc::new(positions, regions), policy, cx)?;
    let elapsed = started.elapsed().as_secs_f64();
    let _ = store_cached_mesh(ledger, &mesh_key, &run.to_hex(), &audited, elapsed);
    Ok(audited)
}

/// Extracted inputs of a completed solve run recovered solely from the ledger for `fork`.
pub(crate) struct ExtractedSolveInputs {
    pub(crate) project: DecodedProject,
    pub(crate) cards: CardPackSet,
    verified_imports: Vec<VerifiedImport>,
    import_sources: Vec<ImportIrSource>,
    import_limits: ImportIrLimits,
}

/// Recover a completed solve run's canonical project, card packs, and verified
/// import metadata directly from `ledger` without requiring original disk paths.
pub(crate) fn extract_solve_inputs_from_ledger(
    ledger: &Ledger,
    run_id_hex: &str,
) -> Result<ExtractedSolveInputs, SolveRefusal> {
    let run = SolveRunId::parse_hex(run_id_hex).ok_or_else(|| {
        SolveRefusal::plain(
            "cli-fork-run-id",
            format!("`{run_id_hex}` is not a 64-hex run id"),
            "pass a completed solve or assembly run id",
        )
    })?;
    let gate = CancelGate::new_clock_free();
    let work_ledger = InvocationWorkLedger::default();
    let work = EvidenceWork::new(&gate, None, &work_ledger);
    let verified = load_latest_state(ledger, run, work, ResumeProof::SealedEvidence)?;
    let limits = verified.context.import_limits.ok_or_else(|| {
        SolveRefusal::plain(
            "cli-fork-import-missing",
            "parent run has no retained import metadata",
            "fork from a run that completed import-verify",
        )
    })?;
    let project = verified.attestation.project.clone();
    Ok(ExtractedSolveInputs {
        project,
        cards: verified.cards,
        verified_imports: verified.context.verified_imports,
        import_sources: verified.context.import_sources,
        import_limits: limits,
    })
}

/// Re-run geometry import from the parent's retained raw geometry bytes when
/// a fork mutates geometry assignments (`--set assign-offset=...`).
pub(crate) fn reimport_retained_geometry_for_fork(
    ledger: &Ledger,
    spec: &fs_project::ProjectSpec,
    parent: &ExtractedSolveInputs,
) -> Result<(), Diagnostic> {
    let parent_imports = &parent.verified_imports;
    let parent_sources = &parent.import_sources;
    let parent_limits = parent.import_limits;
    let geometry = spec.geometry.as_deref().unwrap_or(&[]);
    if geometry.len() != parent_imports.len() || geometry.len() != parent_sources.len() {
        return Err(Diagnostic::new(
            "fork",
            "cli-fork-reimport-cardinality",
            "geometry cardinality changed relative to parent import",
            "re-run `frankensim import` for the new geometry files",
        ));
    }
    let mut raw = RawGeometryLibrary::new();
    for ((decl, entry), src) in geometry.iter().zip(parent_imports).zip(parent_sources) {
        let bytes = ledger
            .get_artifact(&entry.raw_source)
            .map_err(|e| {
                Diagnostic::new(
                    "fork",
                    "cli-fork-reimport-read",
                    format!("reading retained raw geometry failed: {e}"),
                    "repair or re-import geometry",
                )
            })?
            .ok_or_else(|| {
                Diagnostic::new(
                    "fork",
                    "cli-fork-reimport-missing",
                    format!("retained raw geometry {} is missing", entry.raw_source.to_hex()),
                    "re-run `frankensim import`",
                )
            })?;
        match src.promotion_policy {
            ImportPromotionPolicy::Mesh { max_hole_edges } => {
                raw.insert_mesh(
                    decl,
                    entry.role.clone(),
                    bytes,
                    src.length_unit.clone(),
                    max_hole_edges,
                    src.named_groups.clone(),
                );
            }
            ImportPromotionPolicy::FacetedStep {
                root_id,
                target_h_bits,
            } => {
                raw.insert_faceted_step(
                    decl,
                    entry.role.clone(),
                    bytes,
                    root_id,
                    src.length_unit.clone(),
                    f64::from_bits(target_h_bits),
                    src.named_groups.clone(),
                );
            }
        }
    }
    let limits = GeometryImportLimits {
        max_sources: parent_limits.max_sources,
        max_source_bytes: parent_limits.max_source_bytes,
        max_total_source_bytes: parent_limits.max_total_source_bytes,
        assignment: fs_io::AssignmentLimits {
            max_mesh_vertices: parent_limits.max_mesh_vertices,
            max_mesh_faces: parent_limits.max_mesh_faces,
            max_requests: parent_limits.max_requests,
            max_named_groups: parent_limits.max_named_groups,
            max_group_faces: parent_limits.max_group_faces,
            max_selected_faces: parent_limits.max_selected_faces,
            max_predicate_tests: parent_limits.max_predicate_tests,
            max_label_bytes: parent_limits.max_label_bytes,
        },
    };
    let gate = CancelGate::new_clock_free();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    let res = pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            fs_exec::StreamKey {
                seed: spec.seeds.as_ref().map_or(0, |s| s.root),
                kernel_id: 0x66_73_63_6c_69_69_6d_70,
                tile: 0,
                iteration: 0,
            },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        );
        crate::import_project_geometry(spec, &raw, ledger, limits, &cx)
    });
    res.map(|_| ()).map_err(|e| {
        Diagnostic::new(
            "fork",
            e.code,
            format!("re-evaluating assignments on retained geometry failed: {}", e.what),
            e.fix,
        )
    })
}

/// Run a thermal `solve` with explicit [`RecomputeOptions`].
pub(crate) fn solve_project_with_recompute(
    project: &DecodedProject,
    cards: &CardPackSet,
    ledger: &Ledger,
    recompute_opts: RecomputeOptions,
    progress_sink: &mut Vec<String>,
) -> Result<SolveOutcome, SolveRefusal> {
    let gate = CancelGate::new_clock_free();
    let start = std::time::Instant::now();
    let mut clock = || start.elapsed().as_secs_f64();
    run_solve_inner_with_recompute(
        ledger,
        &gate,
        &mut clock,
        project,
        cards,
        progress_sink,
        None,
        recompute_opts,
    )
}

// ---------------------------------------------------------------------------
// Per-stage state and deferred cache write-back (records true wall_s)
// ---------------------------------------------------------------------------

struct PendingWrite {
    stage: SolveStage,
    input_key: ContentHash,
    code_version_hash: ContentHash,
    achieved_error: f64,
    required_tolerance: f64,
    payload_bytes: Vec<u8>,
    side_artifacts: Vec<(String, ContentHash, Vec<u8>)>,
    slack_family: Option<(ContentHash, SlackCandidateEntry)>,
}

#[derive(Default)]
pub(super) struct ThermalRecomputeState {
    pub(super) records: Vec<StageRecomputeRecord>,
    import_verify_key: Option<ContentHash>,
    material_key: Option<ContentHash>,
    flow_key: Option<ContentHash>,
    conduction_effective_key: Option<ContentHash>,
    pending: Option<PendingWrite>,
}

impl ThermalRecomputeState {
    pub(super) fn flush_pending(&mut self, ledger: &Ledger, run_hex: &str, elapsed_s: f64) {
        let Some(p) = self.pending.take() else {
            return;
        };
        let side_refs: Vec<(String, ContentHash, &[u8])> = p
            .side_artifacts
            .iter()
            .map(|(k, h, b)| (k.clone(), *h, b.as_slice()))
            .collect();
        if let Ok(exact_key) = store_stage_entry(
            ledger,
            "solve",
            p.stage.name(),
            p.input_key,
            p.code_version_hash,
            p.achieved_error,
            p.required_tolerance,
            elapsed_s,
            run_hex,
            &p.payload_bytes,
            &side_refs,
        ) && let Some((family_key, mut cand)) = p.slack_family
        {
            cand.exact_key = exact_key;
            let _ = store_slack_candidate(ledger, "solve", p.stage.name(), &family_key, cand);
        }
    }
}

/// Dispatch one thermal `solve` stage through `fs-recompute` lookup before falling
/// back to fresh computation.
#[allow(clippy::too_many_lines)]
pub(super) fn execute_or_reuse_stage(
    pipeline: &mut ThermalSolvePipeline<'_>,
    stage: SolveStage,
    session: &StageSessionView<'_>,
    state: &SolveDriverState,
    context: &mut StageContext,
) -> Result<StageExecution<ThermalStageCommit>, SolveRefusal> {
    let run_hex = pipeline.run.to_hex();
    let project_hash_hex = pipeline.project_hash.to_hex();
    let code = stage_code_version_hash("solve", SOLVE_DRIVER_VERSION, stage.name());

    match stage {
        SolveStage::ImportVerify => {
            let key = solve_import_verify_key(pipeline.spec);
            pipeline.recompute_state.import_verify_key = Some(key);
            let mut miss_reason = "miss".to_string();
            match lookup_exact_stage(pipeline.ledger, "solve", stage.name(), &key, &code, 0.0) {
                ExactStageLookup::Hit {
                    entry,
                    payload_bytes,
                    slack,
                } => {
                    if let Ok(inner) = unwrap_stage_payload(&payload_bytes)
                        && let Ok(decoded) = decode_import_payload(inner)
                        && let Ok((import_op, import_summary)) = ensure_import_binding_for_project(
                            pipeline.ledger,
                            pipeline.spec,
                            pipeline.project_hash,
                            &decoded,
                        )
                    {
                        context.import_op = Some(import_op);
                        context.import_summary = Some(import_summary);
                        context.verified_imports = decoded.verified_imports.clone();
                        context.import_sources = decoded.import_sources.clone();
                        context.import_limits = Some(decoded.import_limits);
                        let receipt = import_verify_receipt(
                            pipeline.run,
                            pipeline.project_hash,
                            import_op,
                            &context.verified_imports,
                            pipeline.work,
                        )
                        .map_err(|_| {
                            SolveRefusal::staged(
                                "cli-solve-import-reuse",
                                stage,
                                "failed to format reused import-verify receipt",
                                "re-run import",
                            )
                        })?;
                        pipeline.recompute_state.records.push(StageRecomputeRecord {
                            stage: stage.name().to_string(),
                            input_hash: key.to_hex(),
                            disposition: StageRecomputeDisposition::ReusedExact {
                                source_run: entry.recorded_by_run,
                            },
                            slack: Some(slack),
                            seconds_saved: entry.wall_s,
                            mesh_reused: false,
                            mesh_seconds_saved: 0.0,
                        });
                        return Ok(StageExecution {
                            receipt_json: receipt,
                            side_artifacts: Vec::new(),
                            on_commit: ThermalStageCommit::default(),
                        });
                    }
                    miss_reason = "corrupted-artifact".to_string();
                }
                ExactStageLookup::Corrupted { .. } => {
                    miss_reason = "corrupted-artifact".to_string();
                }
                ExactStageLookup::ToleranceTightened { .. } | ExactStageLookup::Miss => {}
            }
            if pipeline.recompute_opts.stage_reuse_forced(stage.name()) {
                return Err(insufficient_slack_refusal(
                    stage.name(),
                    Some(run_hex),
                    f64::INFINITY,
                    0.0,
                    "hash",
                    &miss_reason,
                ));
            }
            let receipt = pipeline.stage_import_verify(session, context)?;
            if let (Some(import_op), Some(import_summary), Some(limits)) = (
                context.import_op,
                context.import_summary,
                context.import_limits,
            ) {
                let (source_labels, assignment_table) = read_summary_labels_and_table(
                    pipeline.ledger,
                    import_summary,
                    &context.verified_imports,
                );
                let payload = encode_import_payload(&ImportPayload {
                    import_op,
                    import_summary,
                    verified_imports: context.verified_imports.clone(),
                    import_sources: context.import_sources.clone(),
                    import_limits: limits,
                    source_labels,
                    assignment_table,
                });
                let mut side_artifacts = Vec::new();
                for v in &context.verified_imports {
                    for (kind, hash) in [
                        ("geometry-source", v.raw_source),
                        ("geometry-import-receipt", v.promotion_receipt),
                        ("geometry-mesh-ply", v.promoted_mesh),
                        ("geometry-assignment-report", v.assignment_report),
                    ] {
                        if let Ok(Some(bytes)) = pipeline.ledger.get_artifact(&hash) {
                            side_artifacts.push((kind.to_string(), hash, bytes));
                        }
                    }
                }
                pipeline.recompute_state.pending = Some(PendingWrite {
                    stage,
                    input_key: key,
                    code_version_hash: code,
                    achieved_error: 0.0,
                    required_tolerance: 0.0,
                    payload_bytes: payload,
                    side_artifacts,
                    slack_family: None,
                });
            }
            pipeline.recompute_state.records.push(StageRecomputeRecord {
                stage: stage.name().to_string(),
                input_hash: key.to_hex(),
                disposition: StageRecomputeDisposition::Ran {
                    reason: miss_reason,
                },
                slack: None,
                seconds_saved: 0.0,
                mesh_reused: false,
                mesh_seconds_saved: 0.0,
            });
            Ok(StageExecution {
                receipt_json: receipt,
                side_artifacts: Vec::new(),
                on_commit: ThermalStageCommit::default(),
            })
        }

        SolveStage::Assign => {
            let imp_key = pipeline
                .recompute_state
                .import_verify_key
                .unwrap_or_else(|| solve_import_verify_key(pipeline.spec));
            let ver_hashes = verified_import_hashes(&context.verified_imports);
            let key = solve_assign_key(pipeline.spec, imp_key, &ver_hashes);
            let mut miss_reason = "miss".to_string();
            match lookup_exact_stage(pipeline.ledger, "solve", stage.name(), &key, &code, 0.0) {
                ExactStageLookup::Hit {
                    entry,
                    payload_bytes,
                    slack,
                } => {
                    if let Ok(inner) = unwrap_stage_payload(&payload_bytes)
                        && let Ok(cached_receipt) = decode_text_payload(inner)
                    {
                        let receipt = restamp_receipt_binding(&cached_receipt, &run_hex, None);
                        pipeline.recompute_state.records.push(StageRecomputeRecord {
                            stage: stage.name().to_string(),
                            input_hash: key.to_hex(),
                            disposition: StageRecomputeDisposition::ReusedExact {
                                source_run: entry.recorded_by_run,
                            },
                            slack: Some(slack),
                            seconds_saved: entry.wall_s,
                            mesh_reused: false,
                            mesh_seconds_saved: 0.0,
                        });
                        return Ok(StageExecution {
                            receipt_json: receipt,
                            side_artifacts: Vec::new(),
                            on_commit: ThermalStageCommit::default(),
                        });
                    }
                    miss_reason = "corrupted-artifact".to_string();
                }
                ExactStageLookup::Corrupted { .. } => {
                    miss_reason = "corrupted-artifact".to_string();
                }
                ExactStageLookup::ToleranceTightened { .. } | ExactStageLookup::Miss => {}
            }
            if pipeline.recompute_opts.stage_reuse_forced(stage.name()) {
                return Err(insufficient_slack_refusal(
                    stage.name(),
                    Some(run_hex),
                    f64::INFINITY,
                    0.0,
                    "hash",
                    &miss_reason,
                ));
            }
            let receipt = pipeline.stage_assign(context)?;
            pipeline.recompute_state.pending = Some(PendingWrite {
                stage,
                input_key: key,
                code_version_hash: code,
                achieved_error: 0.0,
                required_tolerance: 0.0,
                payload_bytes: encode_text_payload(&receipt),
                side_artifacts: Vec::new(),
                slack_family: None,
            });
            pipeline.recompute_state.records.push(StageRecomputeRecord {
                stage: stage.name().to_string(),
                input_hash: key.to_hex(),
                disposition: StageRecomputeDisposition::Ran {
                    reason: miss_reason,
                },
                slack: None,
                seconds_saved: 0.0,
                mesh_reused: false,
                mesh_seconds_saved: 0.0,
            });
            Ok(StageExecution {
                receipt_json: receipt,
                side_artifacts: Vec::new(),
                on_commit: ThermalStageCommit::default(),
            })
        }

        SolveStage::MaterialResolve => {
            let key = solve_material_resolve_key(pipeline.spec, pipeline.cards);
            pipeline.recompute_state.material_key = Some(key);
            let mut miss_reason = "miss".to_string();
            match lookup_exact_stage(pipeline.ledger, "solve", stage.name(), &key, &code, 0.0) {
                ExactStageLookup::Hit {
                    entry,
                    payload_bytes,
                    slack,
                } => {
                    if let Ok(inner) = unwrap_stage_payload(&payload_bytes)
                        && let Ok(cached_receipt) = decode_text_payload(inner)
                    {
                        let mut side_artifacts = Vec::with_capacity(entry.side_artifacts.len());
                        let mut ok = true;
                        for side in &entry.side_artifacts {
                            if let Ok(Some(bytes)) = pipeline.ledger.get_artifact(&side.hash)
                                && let Some(static_kind) = static_side_kind(&side.kind)
                            {
                                side_artifacts.push(RetainedSideArtifact {
                                    kind: static_kind,
                                    artifact: side.hash,
                                    bytes,
                                });
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            let receipt = restamp_receipt_binding(&cached_receipt, &run_hex, None);
                            pipeline.recompute_state.records.push(StageRecomputeRecord {
                                stage: stage.name().to_string(),
                                input_hash: key.to_hex(),
                                disposition: StageRecomputeDisposition::ReusedExact {
                                    source_run: entry.recorded_by_run,
                                },
                                slack: Some(slack),
                                seconds_saved: entry.wall_s,
                                mesh_reused: false,
                                mesh_seconds_saved: 0.0,
                            });
                            return Ok(StageExecution {
                                receipt_json: receipt,
                                side_artifacts,
                                on_commit: ThermalStageCommit::default(),
                            });
                        }
                    }
                    miss_reason = "corrupted-artifact".to_string();
                }
                ExactStageLookup::Corrupted { .. } => {
                    miss_reason = "corrupted-artifact".to_string();
                }
                ExactStageLookup::ToleranceTightened { .. } | ExactStageLookup::Miss => {}
            }
            if pipeline.recompute_opts.stage_reuse_forced(stage.name()) {
                return Err(insufficient_slack_refusal(
                    stage.name(),
                    Some(run_hex),
                    f64::INFINITY,
                    0.0,
                    "hash",
                    &miss_reason,
                ));
            }
            let (receipt, side_artifacts) = pipeline.stage_material_resolve()?;
            let sides_to_store: Vec<(String, ContentHash, Vec<u8>)> = side_artifacts
                .iter()
                .map(|s| (s.kind.to_string(), s.artifact, s.bytes.clone()))
                .collect();
            pipeline.recompute_state.pending = Some(PendingWrite {
                stage,
                input_key: key,
                code_version_hash: code,
                achieved_error: 0.0,
                required_tolerance: 0.0,
                payload_bytes: encode_text_payload(&receipt),
                side_artifacts: sides_to_store,
                slack_family: None,
            });
            pipeline.recompute_state.records.push(StageRecomputeRecord {
                stage: stage.name().to_string(),
                input_hash: key.to_hex(),
                disposition: StageRecomputeDisposition::Ran {
                    reason: miss_reason,
                },
                slack: None,
                seconds_saved: 0.0,
                mesh_reused: false,
                mesh_seconds_saved: 0.0,
            });
            Ok(StageExecution {
                receipt_json: receipt,
                side_artifacts,
                on_commit: ThermalStageCommit::default(),
            })
        }

        SolveStage::FlowNetwork => {
            let key = solve_flow_network_key(pipeline.spec);
            pipeline.recompute_state.flow_key = Some(key);
            let mut miss_reason = "miss".to_string();
            match lookup_exact_stage(pipeline.ledger, "solve", stage.name(), &key, &code, 0.0) {
                ExactStageLookup::Hit {
                    entry,
                    payload_bytes,
                    slack,
                } => {
                    if let Ok(inner) = unwrap_stage_payload(&payload_bytes)
                        && let Ok((cached_receipt, handoff)) = decode_flow_payload(inner)
                    {
                        context.flow_network = handoff;
                        let receipt = restamp_receipt_binding(&cached_receipt, &run_hex, None);
                        pipeline.recompute_state.records.push(StageRecomputeRecord {
                            stage: stage.name().to_string(),
                            input_hash: key.to_hex(),
                            disposition: StageRecomputeDisposition::ReusedExact {
                                source_run: entry.recorded_by_run,
                            },
                            slack: Some(slack),
                            seconds_saved: entry.wall_s,
                            mesh_reused: false,
                            mesh_seconds_saved: 0.0,
                        });
                        return Ok(StageExecution {
                            receipt_json: receipt,
                            side_artifacts: Vec::new(),
                            on_commit: ThermalStageCommit::default(),
                        });
                    }
                    miss_reason = "corrupted-artifact".to_string();
                }
                ExactStageLookup::Corrupted { .. } => {
                    miss_reason = "corrupted-artifact".to_string();
                }
                ExactStageLookup::ToleranceTightened { .. } | ExactStageLookup::Miss => {}
            }
            if pipeline.recompute_opts.stage_reuse_forced(stage.name()) {
                return Err(insufficient_slack_refusal(
                    stage.name(),
                    Some(run_hex),
                    f64::INFINITY,
                    0.0,
                    "hash",
                    &miss_reason,
                ));
            }
            let receipt = pipeline.stage_flow_network(context)?;
            let payload = encode_flow_payload(&receipt, context.flow_network.as_ref());
            pipeline.recompute_state.pending = Some(PendingWrite {
                stage,
                input_key: key,
                code_version_hash: code,
                achieved_error: 0.0,
                required_tolerance: 0.0,
                payload_bytes: payload,
                side_artifacts: Vec::new(),
                slack_family: None,
            });
            pipeline.recompute_state.records.push(StageRecomputeRecord {
                stage: stage.name().to_string(),
                input_hash: key.to_hex(),
                disposition: StageRecomputeDisposition::Ran {
                    reason: miss_reason,
                },
                slack: None,
                seconds_saved: 0.0,
                mesh_reused: false,
                mesh_seconds_saved: 0.0,
            });
            Ok(StageExecution {
                receipt_json: receipt,
                side_artifacts: Vec::new(),
                on_commit: ThermalStageCommit::default(),
            })
        }

        SolveStage::Conduction => {
            let ver_hashes = verified_import_hashes(&context.verified_imports);
            let mat_key = pipeline
                .recompute_state
                .material_key
                .unwrap_or_else(|| solve_material_resolve_key(pipeline.spec, pipeline.cards));
            let flow_key = pipeline
                .recompute_state
                .flow_key
                .unwrap_or_else(|| solve_flow_network_key(pipeline.spec));
            let cond_keys =
                solve_conduction_keys(pipeline.spec, pipeline.cards, &ver_hashes, mat_key, flow_key);

            let mut miss_reason = "miss".to_string();
            let mut slack_failure: Option<(f64, f64, String, String)> = None;

            // 1. Exact input match (tolerance checked via fs_recompute::Store::can_skip).
            match lookup_exact_stage(
                pipeline.ledger,
                "solve",
                stage.name(),
                &cond_keys.exact_key,
                &cond_keys.code_version_hash,
                cond_keys.solver_tolerance_rel,
            ) {
                ExactStageLookup::Hit {
                    entry,
                    payload_bytes,
                    slack,
                } => {
                    if let Ok(inner) = unwrap_stage_payload(&payload_bytes)
                        && let Ok((cached_receipt, qoi_inputs)) = decode_conduction_payload(inner)
                        && let Some(side_artifacts) =
                            rehydrate_side_artifacts(pipeline.ledger, &entry.side_artifacts)
                    {
                        let receipt = restamp_receipt_binding(&cached_receipt, &run_hex, None);
                        pipeline.recompute_state.conduction_effective_key =
                            Some(cond_keys.exact_key);
                        pipeline.recompute_state.records.push(StageRecomputeRecord {
                            stage: stage.name().to_string(),
                            input_hash: cond_keys.exact_key.to_hex(),
                            disposition: StageRecomputeDisposition::ReusedExact {
                                source_run: entry.recorded_by_run,
                            },
                            slack: Some(slack),
                            seconds_saved: entry.wall_s,
                            mesh_reused: true,
                            mesh_seconds_saved: 0.0,
                        });
                        return Ok(StageExecution {
                            receipt_json: receipt,
                            side_artifacts,
                            on_commit: ThermalStageCommit {
                                qoi_inputs: Some(qoi_inputs),
                                qoi_progress: None,
                            },
                        });
                    }
                    miss_reason = "corrupted-artifact".to_string();
                }
                ExactStageLookup::ToleranceTightened { deficit } => {
                    miss_reason = "tolerance-tightened".to_string();
                    slack_failure = Some((deficit, 0.0, "rel".to_string(), miss_reason.clone()));
                }
                ExactStageLookup::Corrupted { .. } => {
                    miss_reason = "corrupted-artifact".to_string();
                }
                ExactStageLookup::Miss => {}
            }

            // 2. Slack-certified reuse when scalar inputs moved within tolerance slack.
            if slack_failure.is_none()
                && miss_reason != "corrupted-artifact"
                && pipeline.recompute_opts.allow_slack_reuse
                && cond_keys.is_linear_single_inlet_steady
                && !cond_keys.scalars.is_empty()
            {
                let req_tol_k = conduction_required_tolerance_k(pipeline.spec, &cond_keys, None);
                match lookup_slack_stage(
                    pipeline.ledger,
                    "solve",
                    stage.name(),
                    &cond_keys.family_key,
                    &cond_keys.code_version_hash,
                    &cond_keys.scalars,
                    req_tol_k,
                    Some(cond_keys.solver_tolerance_rel),
                ) {
                    SlackStageLookup::Skip {
                        entry,
                        payload_bytes,
                        bound,
                        slack_left,
                        unit,
                        certificate_row,
                    } => {
                        if let Ok(inner) = unwrap_stage_payload(&payload_bytes)
                            && let Ok((cached_receipt, qoi_inputs)) =
                                decode_conduction_payload(inner)
                            && let Some(side_artifacts) =
                                rehydrate_side_artifacts(pipeline.ledger, &entry.side_artifacts)
                        {
                            let receipt = restamp_receipt_binding(&cached_receipt, &run_hex, None);
                            // Key QoI uniquely to this slack-reused run so QoI evaluates fresh.
                            pipeline.recompute_state.conduction_effective_key =
                                Some(hash_bytes(format!("slack:{run_hex}").as_bytes()));
                            pipeline.recompute_state.records.push(StageRecomputeRecord {
                                stage: stage.name().to_string(),
                                input_hash: cond_keys.exact_key.to_hex(),
                                disposition: StageRecomputeDisposition::ReusedSlack {
                                    source_run: entry.recorded_by_run,
                                    margin: bound,
                                    slack_left,
                                    unit,
                                    certificate_row,
                                },
                                slack: Some(slack_left),
                                seconds_saved: entry.wall_s,
                                mesh_reused: true,
                                mesh_seconds_saved: 0.0,
                            });
                            return Ok(StageExecution {
                                receipt_json: receipt,
                                side_artifacts,
                                on_commit: ThermalStageCommit {
                                    qoi_inputs: Some(qoi_inputs),
                                    qoi_progress: None,
                                },
                            });
                        }
                        miss_reason = "corrupted-artifact".to_string();
                    }
                    SlackStageLookup::InsufficientSlack {
                        bound,
                        available_slack,
                        unit,
                        reason,
                    } => {
                        miss_reason = reason.clone();
                        slack_failure = Some((bound, available_slack, unit, reason));
                    }
                    SlackStageLookup::Corrupted { .. } => {
                        miss_reason = "corrupted-artifact".to_string();
                    }
                    SlackStageLookup::Miss => {}
                }
            }

            // Refuse if caller explicitly demanded reuse with insufficient slack.
            if pipeline.recompute_opts.stage_reuse_forced(stage.name())
                || (pipeline.recompute_opts.force_slack_reuse && slack_failure.is_some())
            {
                let (bound, avail, unit, reason) = slack_failure.unwrap_or((
                    f64::INFINITY,
                    0.0,
                    "K".to_string(),
                    miss_reason.clone(),
                ));
                return Err(insufficient_slack_refusal(
                    stage.name(),
                    Some(run_hex),
                    bound,
                    avail,
                    &unit,
                    &reason,
                ));
            }

            // 3. Execute conduction freshly (still reusing persistent volumetric mesh cache!).
            reset_last_mesh_reuse();
            let ConductionStageProduct {
                receipt,
                artifacts,
                qoi_inputs,
            } = pipeline.stage_conduction(context, state)?;
            let (mesh_reused, mesh_seconds_saved) = take_last_mesh_reuse();

            let payload = encode_conduction_payload(&receipt, &qoi_inputs);
            let sides_to_store: Vec<(String, ContentHash, Vec<u8>)> = artifacts
                .iter()
                .map(|s| (s.kind.to_string(), s.artifact, s.bytes.clone()))
                .collect();

            // Compute certified slack metadata & linear sensitivities when exact linearity holds.
            let slack_family = build_conduction_slack_candidate(
                pipeline.spec,
                &cond_keys,
                &qoi_inputs,
                &run_hex,
            );
            let remaining_slack = slack_family
                .as_ref()
                .map(|(_, c)| (c.required_tolerance - c.achieved_error).max(0.0));

            pipeline.recompute_state.conduction_effective_key = Some(cond_keys.exact_key);
            pipeline.recompute_state.pending = Some(PendingWrite {
                stage,
                input_key: cond_keys.exact_key,
                code_version_hash: cond_keys.code_version_hash,
                // Store solver_tolerance_rel as achieved_error for exact tolerance tightening
                // policing: tightening tolerance_rel below what this run solved to forces recompute.
                achieved_error: cond_keys.solver_tolerance_rel,
                required_tolerance: cond_keys.solver_tolerance_rel,
                payload_bytes: payload,
                side_artifacts: sides_to_store,
                slack_family,
            });
            pipeline.recompute_state.records.push(StageRecomputeRecord {
                stage: stage.name().to_string(),
                input_hash: cond_keys.exact_key.to_hex(),
                disposition: StageRecomputeDisposition::Ran {
                    reason: miss_reason,
                },
                slack: remaining_slack,
                seconds_saved: 0.0,
                mesh_reused,
                mesh_seconds_saved,
            });
            Ok(StageExecution {
                receipt_json: receipt,
                side_artifacts: artifacts,
                on_commit: ThermalStageCommit {
                    qoi_inputs: Some(qoi_inputs),
                    qoi_progress: None,
                },
            })
        }

        SolveStage::Qoi => {
            let cond_solution = context
                .qoi_inputs
                .as_ref()
                .map(|q| q.solution_artifact)
                .unwrap_or_else(|| hash_bytes(b"no-solution"));
            let cond_eff = pipeline
                .recompute_state
                .conduction_effective_key
                .unwrap_or(cond_solution);
            let flow_key = pipeline
                .recompute_state
                .flow_key
                .unwrap_or_else(|| solve_flow_network_key(pipeline.spec));
            let key = solve_qoi_key(pipeline.spec, cond_solution, cond_eff, flow_key);
            let cond_receipt_hex = state
                .completed
                .get(SolveStage::Conduction.ordinal() as usize)
                .map(|c| c.receipt.to_hex());

            let mut miss_reason = "miss".to_string();
            match lookup_exact_stage(pipeline.ledger, "solve", stage.name(), &key, &code, 0.0) {
                ExactStageLookup::Hit {
                    entry,
                    payload_bytes,
                    slack,
                } => {
                    if let Ok(inner) = unwrap_stage_payload(&payload_bytes)
                        && let Ok((cached_receipt, progress)) = decode_qoi_payload(inner)
                    {
                        let mut receipt = restamp_receipt_binding(
                            &cached_receipt,
                            &run_hex,
                            Some(&project_hash_hex),
                        );
                        // Also keep lineage.project and lineage.conduction_receipt synchronized
                        // with this run's exact sealed conduction receipt.
                        receipt = replace_lineage_fields(
                            &receipt,
                            &project_hash_hex,
                            cond_receipt_hex.as_deref(),
                        );
                        pipeline.recompute_state.records.push(StageRecomputeRecord {
                            stage: stage.name().to_string(),
                            input_hash: key.to_hex(),
                            disposition: StageRecomputeDisposition::ReusedExact {
                                source_run: entry.recorded_by_run,
                            },
                            slack: Some(slack),
                            seconds_saved: entry.wall_s,
                            mesh_reused: false,
                            mesh_seconds_saved: 0.0,
                        });
                        return Ok(StageExecution {
                            receipt_json: receipt,
                            side_artifacts: Vec::new(),
                            on_commit: ThermalStageCommit {
                                qoi_inputs: None,
                                qoi_progress: Some(progress),
                            },
                        });
                    }
                    miss_reason = "corrupted-artifact".to_string();
                }
                ExactStageLookup::Corrupted { .. } => {
                    miss_reason = "corrupted-artifact".to_string();
                }
                ExactStageLookup::ToleranceTightened { .. } | ExactStageLookup::Miss => {}
            }
            if pipeline.recompute_opts.stage_reuse_forced(stage.name()) {
                return Err(insufficient_slack_refusal(
                    stage.name(),
                    Some(run_hex),
                    f64::INFINITY,
                    0.0,
                    "hash",
                    &miss_reason,
                ));
            }
            let QoiStageProduct { receipt, progress } = pipeline.stage_qoi(context, state)?;
            pipeline.recompute_state.pending = Some(PendingWrite {
                stage,
                input_key: key,
                code_version_hash: code,
                achieved_error: 0.0,
                required_tolerance: 0.0,
                payload_bytes: encode_qoi_payload(&receipt, progress),
                side_artifacts: Vec::new(),
                slack_family: None,
            });
            pipeline.recompute_state.records.push(StageRecomputeRecord {
                stage: stage.name().to_string(),
                input_hash: key.to_hex(),
                disposition: StageRecomputeDisposition::Ran {
                    reason: miss_reason,
                },
                slack: None,
                seconds_saved: 0.0,
                mesh_reused: false,
                mesh_seconds_saved: 0.0,
            });
            Ok(StageExecution {
                receipt_json: receipt,
                side_artifacts: Vec::new(),
                on_commit: ThermalStageCommit {
                    qoi_inputs: None,
                    qoi_progress: Some(progress),
                },
            })
        }

        SolveStage::Report => {
            let key = hash_bytes(format!("report:{run_hex}:{project_hash_hex}").as_bytes());
            let product = pipeline.stage_report(state)?;
            pipeline.recompute_state.records.push(StageRecomputeRecord {
                stage: stage.name().to_string(),
                input_hash: key.to_hex(),
                disposition: StageRecomputeDisposition::Ran {
                    reason: "always-seal".to_string(),
                },
                slack: None,
                seconds_saved: 0.0,
                mesh_reused: false,
                mesh_seconds_saved: 0.0,
            });
            Ok(StageExecution {
                receipt_json: product.receipt,
                side_artifacts: product.artifacts,
                on_commit: ThermalStageCommit::default(),
            })
        }
    }
}

fn replace_lineage_fields(
    receipt: &str,
    project_hash_hex: &str,
    conduction_receipt_hex: Option<&str>,
) -> String {
    let mut out = replace_json_field(receipt, "\"project\":\"", project_hash_hex);
    if let Some(cond) = conduction_receipt_hex {
        out = replace_json_field(&out, "\"conduction_receipt\":\"", cond);
    }
    out
}

fn replace_json_field(src: &str, prefix: &str, new_val: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(pos) = rest.find(prefix) {
        let start = pos + prefix.len();
        if let Some(end) = rest[start..].find('"') {
            out.push_str(&rest[..start]);
            out.push_str(new_val);
            rest = &rest[start + end..];
        } else {
            break;
        }
    }
    out.push_str(rest);
    out
}

fn conduction_required_tolerance_k(
    spec: &fs_project::ProjectSpec,
    cond_keys: &ConductionStageKeys,
    observed_t_max_k: Option<f64>,
) -> f64 {
    let inlet_k = cond_keys
        .scalars
        .iter()
        .find(|(k, _)| k == "inlet_k")
        .map_or(293.15, |(_, v)| *v);
    let delta_t = observed_t_max_k
        .map_or(10.0, |t| (t - inlet_k).abs().max(1.0));
    let mut tol = (cond_keys.accuracy_rel * delta_t).max(1e-6);
    // Cap strictly below half the nominal margin to any declared temperature limit
    // so a slack skip can never flip a requirement verdict.
    if let (Some(t_max), Some(reqs)) = (observed_t_max_k, &spec.requirements) {
        for r in reqs {
            let eff_limit = r.limit.value - r.margin.value;
            let headroom = (eff_limit - t_max).abs();
            if headroom.is_finite() {
                tol = tol.min(0.5 * headroom);
            }
        }
    }
    tol.max(0.0)
}

fn build_conduction_slack_candidate(
    spec: &fs_project::ProjectSpec,
    cond_keys: &ConductionStageKeys,
    qoi_inputs: &QoiStageInputs,
    run_hex: &str,
) -> Option<(ContentHash, SlackCandidateEntry)> {
    if !cond_keys.is_linear_single_inlet_steady || cond_keys.scalars.is_empty() {
        return None;
    }
    let region_name = temperature_maximum_region(spec)?;
    let region_id = *qoi_inputs.region_ids.get(region_name)?;
    let mut t_max = f64::NEG_INFINITY;
    for (tet_idx, &reg) in qoi_inputs.element_regions.iter().enumerate() {
        if reg == region_id {
            for &v in &qoi_inputs.mesh.complex().tets[tet_idx] {
                let tv = qoi_inputs.solution.temperature[v as usize];
                if tv > t_max {
                    t_max = tv;
                }
            }
        }
    }
    if !t_max.is_finite() {
        return None;
    }
    let power_w = cond_keys
        .scalars
        .iter()
        .find(|(k, _)| k == "power_w")
        .map(|(_, v)| *v)?;
    let inlet_k = cond_keys
        .scalars
        .iter()
        .find(|(k, _)| k == "inlet_k")
        .map(|(_, v)| *v)?;
    // Exact linear response sensitivity: for single-region linear steady forced
    // convection without radiation/phase-change, T_max - T_inlet = R_th * P,
    // so |∂T_max/∂P| = |T_max - T_inlet| / P and |∂T_max/∂T_inlet| = 1.0.
    // Multiply by 1.05 to absorb any floating-point / coupled-air rounding.
    let l_power = 1.05 * ((t_max - inlet_k).abs() / power_w.max(1e-12));
    let l_inlet = 1.05;
    let achieved_k = qoi_inputs
        .solver_algebraic
        .as_ref()
        .and_then(PropagatedTerm::half_width)
        .unwrap_or(0.0)
        + qoi_inputs
            .roundoff
            .as_ref()
            .and_then(PropagatedTerm::half_width)
            .unwrap_or(0.0);
    let req_tol_k = conduction_required_tolerance_k(spec, cond_keys, Some(t_max));
    if !(l_power.is_finite() && achieved_k.is_finite() && req_tol_k.is_finite()) {
        return None;
    }
    Some((
        cond_keys.family_key,
        SlackCandidateEntry {
            exact_key: String::new(),
            recorded_by_run: run_hex.to_string(),
            scalar_inputs: cond_keys.scalars.clone(),
            sensitivities: vec![
                ("power_w".to_string(), l_power),
                ("inlet_k".to_string(), l_inlet),
            ],
            achieved_error: achieved_k.max(0.0),
            required_tolerance: req_tol_k,
            burned_slack: 0.0,
            unit: "K".to_string(),
        },
    ))
}

fn verified_import_hashes(imports: &[VerifiedImport]) -> Vec<ContentHash> {
    let mut out = Vec::with_capacity(imports.len() * 4);
    for v in imports {
        out.push(v.raw_source);
        out.push(v.promotion_receipt);
        out.push(v.promoted_mesh);
        out.push(v.assignment_report);
    }
    out
}

fn static_side_kind(kind: &str) -> Option<&'static str> {
    match kind {
        super::MATERIAL_USAGE_KIND => Some(super::MATERIAL_USAGE_KIND),
        super::CONDUCTION_SOLUTION_KIND => Some(super::CONDUCTION_SOLUTION_KIND),
        super::CONDUCTION_FIELD_VTU_KIND => Some(super::CONDUCTION_FIELD_VTU_KIND),
        super::CONDUCTION_INTERFACE_EVIDENCE_KIND => Some(super::CONDUCTION_INTERFACE_EVIDENCE_KIND),
        _ => None,
    }
}

fn rehydrate_side_artifacts(
    ledger: &Ledger,
    refs: &[crate::recompute_fork::StageSideArtifactRef],
) -> Option<Vec<RetainedSideArtifact>> {
    let mut out = Vec::with_capacity(refs.len());
    for r in refs {
        let kind = static_side_kind(&r.kind)?;
        let bytes = ledger.get_artifact(&r.hash).ok()??;
        out.push(RetainedSideArtifact {
            kind,
            artifact: r.hash,
            bytes,
        });
    }
    Some(out)
}

fn read_summary_labels_and_table(
    ledger: &Ledger,
    summary_hash: ContentHash,
    imports: &[VerifiedImport],
) -> (Vec<String>, String) {
    let default_labels = imports.iter().map(|v| v.role.clone()).collect::<Vec<_>>();
    let Ok(Some(bytes)) = ledger.get_artifact(&summary_hash) else {
        return (default_labels, String::new());
    };
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return (default_labels, String::new());
    };
    let Ok(root) = JsonValue::parse(text) else {
        return (default_labels, String::new());
    };
    let table = root
        .str_field("assignment_table")
        .unwrap_or("")
        .to_string();
    let labels = root
        .get("artifacts")
        .and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .enumerate()
                .map(|(i, row)| {
                    row.str_field("source_label")
                        .map(str::to_string)
                        .unwrap_or_else(|| {
                            default_labels
                                .get(i)
                                .cloned()
                                .unwrap_or_else(|| "reused".to_string())
                        })
                })
                .collect::<Vec<_>>()
        })
        .filter(|v| v.len() == imports.len())
        .unwrap_or(default_labels);
    (labels, table)
}

fn ensure_import_binding_for_project(
    ledger: &Ledger,
    spec: &fs_project::ProjectSpec,
    project_hash: ContentHash,
    payload: &ImportPayload,
) -> Result<(i64, ContentHash), String> {
    // Check if the cached import summary already targets this exact project_hash.
    if let Ok(Some(bytes)) = ledger.get_artifact(&payload.import_summary)
        && let Ok(text) = std::str::from_utf8(&bytes)
        && let Ok(root) = JsonValue::parse(text)
        && root.str_field("project_hash") == Some(project_hash.to_hex().as_str())
    {
        return Ok((payload.import_op, payload.import_summary));
    }
    // Otherwise bind the exact existing raw_source/promotion_receipt/promoted_mesh/
    // assignment_report hashes onto this forked project_hash with zero re-parsing.
    let mut bindings = Vec::with_capacity(payload.verified_imports.len());
    for ((entry, src), label) in payload
        .verified_imports
        .iter()
        .zip(&payload.import_sources)
        .zip(&payload.source_labels)
    {
        let (max_hole_edges, step_policy) = match src.promotion_policy {
            ImportPromotionPolicy::Mesh { max_hole_edges } => (Some(max_hole_edges), None),
            ImportPromotionPolicy::FacetedStep {
                root_id,
                target_h_bits,
            } => (None, Some((root_id, f64::from_bits(target_h_bits)))),
        };
        bindings.push(ReusedImportBinding {
            role: entry.role.clone(),
            source_label: label.clone(),
            source_identity: entry.source_identity.clone(),
            raw_source: entry.raw_source,
            promotion_receipt: entry.promotion_receipt,
            promoted_mesh: entry.promoted_mesh,
            assignment_report: entry.assignment_report,
            length_unit: src.length_unit.clone(),
            named_groups: src.named_groups.clone(),
            max_hole_edges,
            step_policy,
        });
    }
    let limits = GeometryImportLimits {
        max_sources: payload.import_limits.max_sources,
        max_source_bytes: payload.import_limits.max_source_bytes,
        max_total_source_bytes: payload.import_limits.max_total_source_bytes,
        assignment: fs_io::AssignmentLimits {
            max_mesh_vertices: payload.import_limits.max_mesh_vertices,
            max_mesh_faces: payload.import_limits.max_mesh_faces,
            max_requests: payload.import_limits.max_requests,
            max_named_groups: payload.import_limits.max_named_groups,
            max_group_faces: payload.import_limits.max_group_faces,
            max_selected_faces: payload.import_limits.max_selected_faces,
            max_predicate_tests: payload.import_limits.max_predicate_tests,
            max_label_bytes: payload.import_limits.max_label_bytes,
        },
    };
    crate::import::link_reused_import_for_project(
        ledger,
        spec,
        project_hash,
        limits,
        &bindings,
        &payload.assignment_table,
    )
    .map_err(|e| format!("{}: {}", e.code, e.what))
}

// ---------------------------------------------------------------------------
// Exact lossless IEEE-754 binary codecs for stage payloads
// ---------------------------------------------------------------------------

struct ImportPayload {
    import_op: i64,
    import_summary: ContentHash,
    verified_imports: Vec<VerifiedImport>,
    import_sources: Vec<ImportIrSource>,
    import_limits: ImportIrLimits,
    source_labels: Vec<String>,
    assignment_table: String,
}

fn encode_import_payload(p: &ImportPayload) -> Vec<u8> {
    let mut enc = BinEnc::new(IMPORT_PAYLOAD_MAGIC);
    enc.put_i64(p.import_op);
    enc.put_hash(&p.import_summary);
    enc.put_usize(p.verified_imports.len());
    for v in &p.verified_imports {
        enc.put_str(&v.role);
        enc.put_str(&v.source_identity);
        enc.put_hash(&v.raw_source);
        enc.put_hash(&v.promotion_receipt);
        enc.put_hash(&v.promoted_mesh);
        enc.put_hash(&v.assignment_report);
    }
    enc.put_usize(p.import_sources.len());
    for s in &p.import_sources {
        enc.put_str(&s.length_unit);
        enc.put_usize(s.named_groups.len());
        for g in &s.named_groups {
            enc.put_str(&g.name);
            enc.put_usize(g.faces.len());
            for &f in &g.faces {
                enc.put_u32(f);
            }
        }
        match s.promotion_policy {
            ImportPromotionPolicy::Mesh { max_hole_edges } => {
                enc.put_u8(0);
                enc.put_usize(max_hole_edges);
            }
            ImportPromotionPolicy::FacetedStep {
                root_id,
                target_h_bits,
            } => {
                enc.put_u8(1);
                enc.put_u64(root_id);
                enc.put_u64(target_h_bits);
            }
        }
    }
    let l = p.import_limits;
    enc.put_usize(l.max_sources);
    enc.put_usize(l.max_source_bytes);
    enc.put_usize(l.max_total_source_bytes);
    enc.put_usize(l.max_mesh_vertices);
    enc.put_usize(l.max_mesh_faces);
    enc.put_usize(l.max_requests);
    enc.put_usize(l.max_named_groups);
    enc.put_usize(l.max_group_faces);
    enc.put_usize(l.max_selected_faces);
    enc.put_u64(l.max_predicate_tests);
    enc.put_usize(l.max_label_bytes);
    enc.put_usize(p.source_labels.len());
    for lbl in &p.source_labels {
        enc.put_str(lbl);
    }
    enc.put_str(&p.assignment_table);
    enc.into_bytes()
}

fn decode_import_payload(bytes: &[u8]) -> Result<ImportPayload, String> {
    let mut dec = BinDec::new(bytes, IMPORT_PAYLOAD_MAGIC)?;
    let import_op = dec.get_i64()?;
    let import_summary = dec.get_hash()?;
    let n_v = dec.get_usize(1024)?;
    let mut verified_imports = Vec::with_capacity(n_v);
    for _ in 0..n_v {
        verified_imports.push(VerifiedImport {
            role: dec.get_str(4096)?,
            source_identity: dec.get_str(4096)?,
            raw_source: dec.get_hash()?,
            promotion_receipt: dec.get_hash()?,
            promoted_mesh: dec.get_hash()?,
            assignment_report: dec.get_hash()?,
        });
    }
    let n_s = dec.get_usize(1024)?;
    let mut import_sources = Vec::with_capacity(n_s);
    for _ in 0..n_s {
        let length_unit = dec.get_str(64)?;
        let n_g = dec.get_usize(65_536)?;
        let mut named_groups = Vec::with_capacity(n_g);
        for _ in 0..n_g {
            let name = dec.get_str(4096)?;
            let n_f = dec.get_usize(4_000_000)?;
            let mut faces = Vec::with_capacity(n_f);
            for _ in 0..n_f {
                faces.push(dec.get_u32()?);
            }
            named_groups.push(NamedFaceGroup { name, faces });
        }
        let promotion_policy = match dec.get_u8()? {
            0 => ImportPromotionPolicy::Mesh {
                max_hole_edges: dec.get_usize(usize::MAX)?,
            },
            1 => ImportPromotionPolicy::FacetedStep {
                root_id: dec.get_u64()?,
                target_h_bits: dec.get_u64()?,
            },
            other => return Err(format!("invalid promotion policy tag {other}")),
        };
        import_sources.push(ImportIrSource {
            length_unit,
            named_groups,
            promotion_policy,
        });
    }
    let import_limits = ImportIrLimits {
        max_sources: dec.get_usize(usize::MAX)?,
        max_source_bytes: dec.get_usize(usize::MAX)?,
        max_total_source_bytes: dec.get_usize(usize::MAX)?,
        max_mesh_vertices: dec.get_usize(usize::MAX)?,
        max_mesh_faces: dec.get_usize(usize::MAX)?,
        max_requests: dec.get_usize(usize::MAX)?,
        max_named_groups: dec.get_usize(usize::MAX)?,
        max_group_faces: dec.get_usize(usize::MAX)?,
        max_selected_faces: dec.get_usize(usize::MAX)?,
        max_predicate_tests: dec.get_u64()?,
        max_label_bytes: dec.get_usize(usize::MAX)?,
    };
    let n_l = dec.get_usize(1024)?;
    let mut source_labels = Vec::with_capacity(n_l);
    for _ in 0..n_l {
        source_labels.push(dec.get_str(4096)?);
    }
    let assignment_table = dec.get_str(1_048_576)?;
    dec.finish()?;
    Ok(ImportPayload {
        import_op,
        import_summary,
        verified_imports,
        import_sources,
        import_limits,
        source_labels,
        assignment_table,
    })
}

fn encode_text_payload(receipt: &str) -> Vec<u8> {
    let mut enc = BinEnc::new(TEXT_PAYLOAD_MAGIC);
    enc.put_str(receipt);
    enc.into_bytes()
}

fn decode_text_payload(bytes: &[u8]) -> Result<String, String> {
    let mut dec = BinDec::new(bytes, TEXT_PAYLOAD_MAGIC)?;
    let receipt = dec.get_str(16 * 1024 * 1024)?;
    dec.finish()?;
    Ok(receipt)
}

fn encode_numerical(enc: &mut BinEnc, n: &NumericalCertificate) {
    enc.put_u8(match n.kind {
        NumericalKind::Exact => 0,
        NumericalKind::Enclosure => 1,
        NumericalKind::Estimate => 2,
        NumericalKind::NoClaim => 3,
    });
    enc.put_f64(n.lo);
    enc.put_f64(n.hi);
}

fn decode_numerical(dec: &mut BinDec<'_>) -> Result<NumericalCertificate, String> {
    let kind = match dec.get_u8()? {
        0 => NumericalKind::Exact,
        1 => NumericalKind::Enclosure,
        2 => NumericalKind::Estimate,
        3 => NumericalKind::NoClaim,
        other => return Err(format!("invalid NumericalKind tag {other}")),
    };
    Ok(NumericalCertificate {
        kind,
        lo: dec.get_f64()?,
        hi: dec.get_f64()?,
    })
}

fn encode_model_evidence(enc: &mut BinEnc, m: &ModelEvidence) {
    enc.put_usize(m.cards.len());
    for c in &m.cards {
        enc.put_str(c);
    }
    enc.put_usize(m.assumptions.len());
    for a in &m.assumptions {
        enc.put_str(a);
    }
    enc.put_usize(m.validity.bounds().len());
    for (k, &(lo, hi)) in m.validity.bounds() {
        enc.put_str(k);
        enc.put_f64(lo);
        enc.put_f64(hi);
    }
    enc.put_f64(m.discrepancy_rel);
    enc.put_bool(m.in_domain);
}

fn decode_model_evidence(dec: &mut BinDec<'_>) -> Result<ModelEvidence, String> {
    let n_c = dec.get_usize(4096)?;
    let mut cards = Vec::with_capacity(n_c);
    for _ in 0..n_c {
        cards.push(dec.get_str(4096)?);
    }
    let n_a = dec.get_usize(4096)?;
    let mut assumptions = Vec::with_capacity(n_a);
    for _ in 0..n_a {
        assumptions.push(dec.get_str(4096)?);
    }
    let n_b = dec.get_usize(1024)?;
    let mut validity = ValidityDomain::unconstrained();
    for _ in 0..n_b {
        let k = dec.get_str(1024)?;
        let lo = dec.get_f64()?;
        let hi = dec.get_f64()?;
        validity = validity.with(k, lo, hi);
    }
    let discrepancy_rel = dec.get_f64()?;
    let in_domain = dec.get_bool()?;
    Ok(ModelEvidence {
        cards,
        assumptions,
        validity,
        discrepancy_rel,
        in_domain,
    })
}

fn encode_flow_payload(receipt: &str, handoff: Option<&FlowNetworkHandoff>) -> Vec<u8> {
    let mut enc = BinEnc::new(FLOW_PAYLOAD_MAGIC);
    enc.put_str(receipt);
    match handoff {
        None => enc.put_bool(false),
        Some(h) => {
            enc.put_bool(true);
            enc.put_f64(h.air_density_kg_m3);
            let op = &h.operating;
            enc.put_f64(op.flow.value.value());
            enc.put_f64(op.flow.qoi);
            encode_numerical(&mut enc, &op.flow.numerical);
            encode_model_evidence(&mut enc, &op.flow.model);
            enc.put_u64(op.flow.provenance.0);

            enc.put_f64(op.pressure.value.value());
            enc.put_f64(op.pressure.qoi);
            encode_numerical(&mut enc, &op.pressure.numerical);
            encode_model_evidence(&mut enc, &op.pressure.model);
            enc.put_u64(op.pressure.provenance.0);

            enc.put_f64(op.nominal_root.flow.lo());
            enc.put_f64(op.nominal_root.flow.hi());
            enc.put_usize(op.nominal_root.boxes_examined);
            enc.put_f64(op.leakage_fraction);

            enc.put_usize(op.branches.len());
            for b in &op.branches {
                enc.put_str(&b.path);
                enc.put_bool(b.leakage);
                enc.put_f64(b.flow.value.value());
                enc.put_f64(b.flow.qoi);
                encode_numerical(&mut enc, &b.flow.numerical);
                encode_model_evidence(&mut enc, &b.flow.model);
                enc.put_u64(b.flow.provenance.0);
            }
        }
    }
    enc.into_bytes()
}

fn decode_flow_payload(bytes: &[u8]) -> Result<(String, Option<FlowNetworkHandoff>), String> {
    let mut dec = BinDec::new(bytes, FLOW_PAYLOAD_MAGIC)?;
    let receipt = dec.get_str(16 * 1024 * 1024)?;
    let handoff = if dec.get_bool()? {
        let air_density_kg_m3 = dec.get_f64()?;
        let flow = Evidence {
            value: VolumetricFlowRate::new(dec.get_f64()?),
            qoi: dec.get_f64()?,
            numerical: decode_numerical(&mut dec)?,
            statistical: StatisticalCertificate::None,
            model: decode_model_evidence(&mut dec)?,
            sensitivity: SensitivitySummary::default(),
            provenance: ProvenanceHash(dec.get_u64()?),
            adjoint_ref: None,
        };
        let pressure = Evidence {
            value: Pressure::new(dec.get_f64()?),
            qoi: dec.get_f64()?,
            numerical: decode_numerical(&mut dec)?,
            statistical: StatisticalCertificate::None,
            model: decode_model_evidence(&mut dec)?,
            sensitivity: SensitivitySummary::default(),
            provenance: ProvenanceHash(dec.get_u64()?),
            adjoint_ref: None,
        };
        let root_lo = dec.get_f64()?;
        let root_hi = dec.get_f64()?;
        let boxes_examined = dec.get_usize(1_000_000)?;
        let leakage_fraction = dec.get_f64()?;
        let n_br = dec.get_usize(4096)?;
        let mut branches = Vec::with_capacity(n_br);
        for _ in 0..n_br {
            let path = dec.get_str(4096)?;
            let leakage = dec.get_bool()?;
            let br_flow = Evidence {
                value: VolumetricFlowRate::new(dec.get_f64()?),
                qoi: dec.get_f64()?,
                numerical: decode_numerical(&mut dec)?,
                statistical: StatisticalCertificate::None,
                model: decode_model_evidence(&mut dec)?,
                sensitivity: SensitivitySummary::default(),
                provenance: ProvenanceHash(dec.get_u64()?),
                adjoint_ref: None,
            };
            branches.push(BranchFlow {
                path,
                flow: br_flow,
                leakage,
            });
        }
        Some(FlowNetworkHandoff {
            operating: OperatingPoint {
                flow,
                pressure,
                nominal_root: CertifiedOperatingBracket {
                    flow: Interval::new(root_lo, root_hi),
                    boxes_examined,
                },
                branches,
                leakage_fraction,
            },
            air_density_kg_m3,
        })
    } else {
        None
    };
    dec.finish()?;
    Ok((receipt, handoff))
}

fn encode_propagated_term(enc: &mut BinEnc, term: &PropagatedTerm) {
    match term {
        PropagatedTerm::Measured {
            half_width_k,
            method,
            detail,
            vertices,
        } => {
            enc.put_u8(0);
            enc.put_f64(*half_width_k);
            enc.put_str(method);
            enc.put_str(detail);
            enc.put_usize(vertices.len());
            for (k, v) in vertices {
                enc.put_str(k);
                enc.put_f64(*v);
            }
        }
        PropagatedTerm::Unmeasured { reason } => {
            enc.put_u8(1);
            enc.put_str(reason);
        }
        PropagatedTerm::UnmeasuredWithDetail { reason, detail } => {
            enc.put_u8(2);
            enc.put_str(reason);
            enc.put_str(detail);
        }
    }
}

fn static_propagated_method(raw: &str) -> Result<&'static str, String> {
    match raw {
        "interval-vertex-resolve" => Ok("interval-vertex-resolve"),
        "componentwise-adjoint-roundoff-bound" => Ok("componentwise-adjoint-roundoff-bound"),
        "tolerance-tightening-resolve" => Ok("tolerance-tightening-resolve"),
        "outward-linear-maximum-enclosure" => Ok("outward-linear-maximum-enclosure"),
        "outward-coupled-linear-maximum-enclosure" => {
            Ok("outward-coupled-linear-maximum-enclosure")
        }
        "joint-state-resistance-corner-resolve" => Ok("joint-state-resistance-corner-resolve"),
        other => Err(format!("unrecognized PropagatedTerm method `{other}`")),
    }
}

fn decode_propagated_term(dec: &mut BinDec<'_>) -> Result<PropagatedTerm, String> {
    match dec.get_u8()? {
        0 => {
            let half_width_k = dec.get_f64()?;
            let method_raw = dec.get_str(256)?;
            let method = static_propagated_method(&method_raw)?;
            let detail = dec.get_str(1_048_576)?;
            let n_v = dec.get_usize(4096)?;
            let mut vertices = Vec::with_capacity(n_v);
            for _ in 0..n_v {
                vertices.push((dec.get_str(4096)?, dec.get_f64()?));
            }
            Ok(PropagatedTerm::Measured {
                half_width_k,
                method,
                detail,
                vertices,
            })
        }
        1 => Ok(PropagatedTerm::Unmeasured {
            reason: dec.get_str(1_048_576)?,
        }),
        2 => Ok(PropagatedTerm::UnmeasuredWithDetail {
            reason: dec.get_str(1_048_576)?,
            detail: dec.get_str(1_048_576)?,
        }),
        other => Err(format!("invalid PropagatedTerm tag {other}")),
    }
}

fn encode_conduction_payload(receipt: &str, q: &QoiStageInputs) -> Vec<u8> {
    let mut enc = BinEnc::new(COND_PAYLOAD_MAGIC);
    enc.put_str(receipt);

    // Mesh geometry & topology.
    let positions = q.mesh.positions();
    enc.put_usize(positions.len());
    for p in positions {
        enc.put_f64(p[0]);
        enc.put_f64(p[1]);
        enc.put_f64(p[2]);
    }
    let tets = &q.mesh.complex().tets;
    enc.put_usize(tets.len());
    for t in tets {
        for &idx in t {
            enc.put_u32(idx);
        }
    }
    enc.put_usize(q.element_regions.len());
    for &r in &q.element_regions {
        enc.put_u32(r);
    }
    enc.put_usize(q.region_ids.len());
    for (k, &v) in &q.region_ids {
        enc.put_str(k);
        enc.put_u32(v);
    }

    // Solution temperatures & essential ConductionReport fields consumed by QoI.
    enc.put_usize(q.solution.temperature.len());
    for &t in &q.solution.temperature {
        enc.put_f64(t);
    }
    let rep = &q.solution.report;
    enc.put_usize(rep.iterations);
    enc.put_f64(rep.final_residual);
    enc.put_f64(rep.residual_threshold);
    enc.put_u8(match rep.stop_reason {
        StopReason::ResidualTolerance => 0,
        StopReason::StepTolerance => 1,
    });
    enc.put_f64(rep.energy.source_w);
    enc.put_f64(rep.energy.neumann_out_w);
    enc.put_f64(rep.energy.robin_out_w);
    enc.put_f64(rep.energy.dirichlet_in_w);
    enc.put_f64(rep.energy.closure_w);
    enc.put_f64(rep.energy.scale_w);
    enc.put_u8(match rep.material_provenance {
        ProvenanceClass::MatdbReceipts => 0,
        ProvenanceClass::Declared => 1,
    });
    enc.put_usize(rep.material_receipts);
    match rep.element_material_identity {
        Some(id) => {
            enc.put_bool(true);
            enc.put_u64(id);
        }
        None => enc.put_bool(false),
    }
    enc.put_usize(rep.free_dofs);
    enc.put_usize(rep.elements);
    enc.put_hash(&q.solution_artifact);

    // Optional discretization, propagation, roundoff, solver_algebraic, radiation_sensitivity.
    match &q.discretization {
        Some(d) => {
            enc.put_bool(true);
            enc.put_f64(d.half_width_k);
            enc.put_str(d.status);
            match d.order {
                Some(o) => {
                    enc.put_bool(true);
                    enc.put_f64(o);
                }
                None => enc.put_bool(false),
            }
            enc.put_usize(d.rungs);
        }
        None => enc.put_bool(false),
    }
    match &q.propagation {
        Some(p) => {
            enc.put_bool(true);
            enc.put_f64(p.nominal_k);
            encode_propagated_term(&mut enc, &p.boundary);
            encode_propagated_term(&mut enc, &p.model_form);
            encode_propagated_term(&mut enc, &p.solver_algebraic);
            encode_propagated_term(&mut enc, &p.parameters);
            encode_propagated_term(&mut enc, &p.geometry);
            enc.put_f64(p.interaction_excess_k);
        }
        None => enc.put_bool(false),
    }
    match &q.roundoff {
        Some(t) => {
            enc.put_bool(true);
            encode_propagated_term(&mut enc, t);
        }
        None => enc.put_bool(false),
    }
    match &q.solver_algebraic {
        Some(t) => {
            enc.put_bool(true);
            encode_propagated_term(&mut enc, t);
        }
        None => enc.put_bool(false),
    }
    match &q.radiation_sensitivity {
        Some(radiation::RadiationSensitivity::Measured { on_k, off_k }) => {
            enc.put_u8(1);
            enc.put_f64(*on_k);
            enc.put_f64(*off_k);
        }
        Some(radiation::RadiationSensitivity::Unavailable { reason }) => {
            enc.put_u8(2);
            enc.put_str(reason);
        }
        None => enc.put_u8(0),
    }
    enc.put_usize(q.surface_slots.len());
    for (name, slots) in &q.surface_slots {
        enc.put_str(name);
        enc.put_usize(slots.len());
        for &s in slots {
            enc.put_usize(s);
        }
    }
    enc.into_bytes()
}

fn decode_conduction_payload(bytes: &[u8]) -> Result<(String, QoiStageInputs), String> {
    let mut dec = BinDec::new(bytes, COND_PAYLOAD_MAGIC)?;
    let receipt = dec.get_str(32 * 1024 * 1024)?;

    let n_pos = dec.get_usize(4_000_000)?;
    let mut positions = Vec::with_capacity(n_pos);
    for _ in 0..n_pos {
        positions.push([dec.get_f64()?, dec.get_f64()?, dec.get_f64()?]);
    }
    let n_tets = dec.get_usize(8_000_000)?;
    let mut tets = Vec::with_capacity(n_tets);
    for _ in 0..n_tets {
        tets.push([
            dec.get_u32()?,
            dec.get_u32()?,
            dec.get_u32()?,
            dec.get_u32()?,
        ]);
    }
    let n_er = dec.get_usize(8_000_000)?;
    let mut element_regions = Vec::with_capacity(n_er);
    for _ in 0..n_er {
        element_regions.push(dec.get_u32()?);
    }
    let n_ri = dec.get_usize(4096)?;
    let mut region_ids = BTreeMap::new();
    for _ in 0..n_ri {
        let k = dec.get_str(1024)?;
        let v = dec.get_u32()?;
        region_ids.insert(k, v);
    }

    let complex = TetComplex::from_tets(positions.len(), tets);
    let mesh = ConductionMesh::new_region_owned(complex, positions, &element_regions)
        .map_err(|e| format!("rebuilding cached ConductionMesh failed: {e}"))?;

    let n_temp = dec.get_usize(4_000_000)?;
    let mut temperature = Vec::with_capacity(n_temp);
    for _ in 0..n_temp {
        temperature.push(dec.get_f64()?);
    }
    let iterations = dec.get_usize(1_000_000)?;
    let final_residual = dec.get_f64()?;
    let residual_threshold = dec.get_f64()?;
    let stop_reason = match dec.get_u8()? {
        0 => StopReason::ResidualTolerance,
        1 => StopReason::StepTolerance,
        other => return Err(format!("invalid StopReason tag {other}")),
    };
    let energy = EnergyBalance {
        source_w: dec.get_f64()?,
        neumann_out_w: dec.get_f64()?,
        robin_out_w: dec.get_f64()?,
        dirichlet_in_w: dec.get_f64()?,
        closure_w: dec.get_f64()?,
        scale_w: dec.get_f64()?,
    };
    let material_provenance = match dec.get_u8()? {
        0 => ProvenanceClass::MatdbReceipts,
        1 => ProvenanceClass::Declared,
        other => return Err(format!("invalid ProvenanceClass tag {other}")),
    };
    let material_receipts = dec.get_usize(1_000_000)?;
    let element_material_identity = if dec.get_bool()? {
        Some(dec.get_u64()?)
    } else {
        None
    };
    let free_dofs = dec.get_usize(4_000_000)?;
    let elements = dec.get_usize(8_000_000)?;
    let solution_artifact = dec.get_hash()?;

    let discretization = if dec.get_bool()? {
        let half_width_k = dec.get_f64()?;
        let status_raw = dec.get_str(128)?;
        let status: &'static str = match status_raw.as_str() {
            "observed-order" => "observed-order",
            "converged-exactly" => "converged-exactly",
            "data-range" => "data-range",
            "adaptive-enrichment" => "adaptive-enrichment",
            "transient-space-time" => "transient-space-time",
            "guaranteed-range" => "guaranteed-range",
            other => return Err(format!("unrecognized discretization status `{other}`")),
        };
        let order = if dec.get_bool()? {
            Some(dec.get_f64()?)
        } else {
            None
        };
        let rungs = dec.get_usize(1024)?;
        Some(LadderDiscretization {
            half_width_k,
            status,
            order,
            rungs,
        })
    } else {
        None
    };

    let propagation = if dec.get_bool()? {
        Some(InputPropagation {
            nominal_k: dec.get_f64()?,
            boundary: decode_propagated_term(&mut dec)?,
            model_form: decode_propagated_term(&mut dec)?,
            solver_algebraic: decode_propagated_term(&mut dec)?,
            parameters: decode_propagated_term(&mut dec)?,
            geometry: decode_propagated_term(&mut dec)?,
            interaction_excess_k: dec.get_f64()?,
        })
    } else {
        None
    };
    let roundoff = if dec.get_bool()? {
        Some(decode_propagated_term(&mut dec)?)
    } else {
        None
    };
    let solver_algebraic = if dec.get_bool()? {
        Some(decode_propagated_term(&mut dec)?)
    } else {
        None
    };
    let radiation_sensitivity = match dec.get_u8()? {
        0 => None,
        1 => Some(radiation::RadiationSensitivity::Measured {
            on_k: dec.get_f64()?,
            off_k: dec.get_f64()?,
        }),
        2 => Some(radiation::RadiationSensitivity::Unavailable {
            reason: dec.get_str(1_048_576)?,
        }),
        other => return Err(format!("invalid radiation_sensitivity tag {other}")),
    };
    let n_ss = dec.get_usize(4096)?;
    let mut surface_slots = BTreeMap::new();
    for _ in 0..n_ss {
        let name = dec.get_str(1024)?;
        let n_sl = dec.get_usize(4_000_000)?;
        let mut slots = Vec::with_capacity(n_sl);
        for _ in 0..n_sl {
            slots.push(dec.get_usize(usize::MAX)?);
        }
        surface_slots.insert(name, slots);
    }
    dec.finish()?;

    let solution = ConductionSolution {
        temperature,
        report: ConductionReport {
            iterations,
            residual_history: Vec::new(),
            final_residual,
            residual_threshold,
            stop_reason,
            linear: Vec::new(),
            energy,
            material_provenance,
            material_receipts,
            element_material_identity,
            interface_fluxes: Vec::new(),
            robin_fluxes: Vec::new(),
            free_dofs,
            elements,
        },
    };
    Ok((
        receipt,
        QoiStageInputs {
            mesh,
            solution,
            element_regions,
            region_ids,
            solution_artifact,
            discretization,
            propagation,
            roundoff,
            solver_algebraic,
            radiation_sensitivity,
            surface_slots,
        },
    ))
}

fn encode_qoi_payload(receipt: &str, progress: QoiProgressSummary) -> Vec<u8> {
    let mut enc = BinEnc::new(QOI_PAYLOAD_MAGIC);
    enc.put_str(receipt);
    enc.put_usize(progress.qoi_count);
    enc.put_str(progress.verdict);
    match progress.weakest_term {
        Some(w) => {
            enc.put_bool(true);
            enc.put_str(w);
        }
        None => enc.put_bool(false),
    }
    enc.put_usize(progress.budget_terms_measured);
    enc.put_usize(progress.budget_terms_total);
    enc.into_bytes()
}

fn decode_qoi_payload(bytes: &[u8]) -> Result<(String, QoiProgressSummary), String> {
    let mut dec = BinDec::new(bytes, QOI_PAYLOAD_MAGIC)?;
    let receipt = dec.get_str(16 * 1024 * 1024)?;
    let qoi_count = dec.get_usize(1024)?;
    let verdict_raw = dec.get_str(64)?;
    let verdict: &'static str = match verdict_raw.as_str() {
        "satisfied" => "satisfied",
        "violated" => "violated",
        "indeterminate" => "indeterminate",
        "compliant" => "compliant",
        "non-compliant" => "non-compliant",
        "inconclusive" => "inconclusive",
        "not-assessed" => "not-assessed",
        other => return Err(format!("unrecognized QoI verdict `{other}`")),
    };
    let weakest_term = if dec.get_bool()? {
        let w = dec.get_str(64)?;
        let ws: &'static str = match w.as_str() {
            "all-eight-no-data" => "all-eight-no-data",
            "none-no-data" => "none-no-data",
            "some-no-data" => "some-no-data",
            "discretization" => "discretization",
            "model-form" => "model-form",
            "boundary" => "boundary",
            "parameters" => "parameters",
            "geometry" => "geometry",
            "solver" => "solver",
            "roundoff" => "roundoff",
            "measurement" => "measurement",
            other => return Err(format!("unrecognized weakest_term `{other}`")),
        };
        Some(ws)
    } else {
        None
    };
    let budget_terms_measured = dec.get_usize(64)?;
    let budget_terms_total = dec.get_usize(64)?;
    dec.finish()?;
    Ok((
        receipt,
        QoiProgressSummary {
            qoi_count,
            verdict,
            weakest_term,
            budget_terms_measured,
            budget_terms_total,
        },
    ))
}
