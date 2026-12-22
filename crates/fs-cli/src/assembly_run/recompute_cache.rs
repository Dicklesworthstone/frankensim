//! Selective stage reuse, lossless codecs, and fork input extraction for the
//! 6-stage `.fsim` assembly pipeline (`admit -> lower -> plan -> run -> probe -> report`)
//! (bead `frankensim-rc-1109-root-3gc12.29.30`).

use fs_blake3::{ContentHash, hash_bytes};
use fs_exec::CancelGate;
use fs_ledger::Ledger;

use super::budget::{EvaluatedQoiBudget, QOI_BUDGET_KIND};
use super::report::{EvaluatedProbe, PROBE_SERIES_KIND, RunTrace};
use super::{
    ASSEMBLY_DRIVER_VERSION, ASSEMBLY_TRACE_KIND, AssemblyAnalysisMode, AssemblyCancelPlan,
    AssemblyCtx, AssemblyPipeline, AssemblyResumeAttestor, AssemblyStage, StageCommit,
    run_assembly_with_options,
};
use crate::cards::CardPackSet;
use crate::recompute_fork::{
    AssemblyStageKeys, BinDec, BinEnc, ExactStageLookup, RecomputeOptions, SlackCandidateEntry,
    SlackStageLookup, StageRecomputeDisposition, StageRecomputeRecord, assembly_stage_keys,
    insufficient_slack_refusal, lookup_exact_stage, lookup_slack_stage, stage_input_key_hash,
    store_slack_candidate, store_stage_entry, unwrap_stage_payload,
};
use crate::solve::{EvidenceWork, InvocationWorkLedger, SolveOutcome, SolveRefusal, SolveRunId};
use crate::stage_driver::{
    RetainedSideArtifact, StageDescriptor, StageExecution, discover_and_attest_resume,
};

const ASM_LOWER_MAGIC: &[u8; 8] = b"FSASML1\0";
const ASM_PLAN_MAGIC: &[u8; 8] = b"FSASMP1\0";
const ASM_RUN_MAGIC: &[u8; 8] = b"FSASMR1\0";
const ASM_PROBE_MAGIC: &[u8; 8] = b"FSASMQ1\0";

/// Extracted inputs of a completed assembly run recovered solely from the ledger for `fork`.
pub(crate) struct ExtractedAssemblyInputs {
    pub(crate) source_bytes: Vec<u8>,
    pub(crate) cards: CardPackSet,
    pub(crate) analysis: AssemblyAnalysisMode,
}

/// Recover a completed assembly run's canonical source, card packs, and analysis
/// mode directly from `ledger`. Returns `None` if `run_id_hex` is not an assembly run.
pub(crate) fn extract_assembly_inputs_from_ledger(
    ledger: &Ledger,
    run_id_hex: &str,
) -> Option<ExtractedAssemblyInputs> {
    let run = SolveRunId::parse_hex(run_id_hex)?;
    let (gate, inv) = (CancelGate::new_clock_free(), InvocationWorkLedger::default());
    let v = discover_and_attest_resume(
        ledger,
        run,
        EvidenceWork::new(&gate, None, &inv),
        &mut AssemblyResumeAttestor,
    )
    .ok()?;
    Some(ExtractedAssemblyInputs {
        source_bytes: v.admitted.canonical_source,
        cards: v.packs,
        analysis: v.analysis,
    })
}

/// Run an assembly source with explicit [`RecomputeOptions`].
pub(crate) fn run_assembly_with_recompute(
    source: &[u8],
    packs: &CardPackSet,
    analysis: AssemblyAnalysisMode,
    ledger: &Ledger,
    recompute_opts: RecomputeOptions,
    progress_sink: &mut Vec<String>,
) -> Result<SolveOutcome, SolveRefusal> {
    let started = std::time::Instant::now();
    let mut clock = || started.elapsed().as_secs_f64();
    let (outcome, mut progress) = run_assembly_with_options(
        ledger,
        source,
        packs,
        analysis,
        &mut clock,
        AssemblyCancelPlan::default(),
        recompute_opts,
    )?;
    progress_sink.append(&mut progress);
    Ok(outcome)
}

struct PendingAsmWrite {
    stage: AssemblyStage,
    input_key: ContentHash,
    code_version_hash: ContentHash,
    payload_bytes: Vec<u8>,
    side_artifacts: Vec<(String, ContentHash, Vec<u8>)>,
    slack_family: Option<(ContentHash, SlackCandidateEntry)>,
}

pub(super) struct AssemblyRecomputeState {
    pub(super) keys: AssemblyStageKeys,
    pub(super) records: Vec<StageRecomputeRecord>,
    run_effective_trace: Option<ContentHash>,
    pending: Option<PendingAsmWrite>,
}

impl AssemblyRecomputeState {
    pub(super) fn new(
        source: &[u8],
        packs: &CardPackSet,
        analysis: AssemblyAnalysisMode,
    ) -> Self {
        Self {
            keys: assembly_stage_keys(source, packs, analysis, ASSEMBLY_DRIVER_VERSION),
            records: Vec::new(),
            run_effective_trace: None,
            pending: None,
        }
    }

    pub(super) fn disabled() -> Self {
        Self {
            keys: AssemblyStageKeys {
                lower_key: hash_bytes(b""),
                plan_key: hash_bytes(b""),
                run_exact_key: hash_bytes(b""),
                run_family_key: hash_bytes(b""),
                probe_decl_hash: hash_bytes(b""),
                code_version_lower: hash_bytes(b""),
                code_version_plan: hash_bytes(b""),
                code_version_run: hash_bytes(b""),
                code_version_probe: hash_bytes(b""),
                scalars: Vec::new(),
            },
            records: Vec::new(),
            run_effective_trace: None,
            pending: None,
        }
    }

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
            "assembly",
            p.stage.name(),
            p.input_key,
            p.code_version_hash,
            0.0,
            0.0,
            elapsed_s,
            run_hex,
            &p.payload_bytes,
            &side_refs,
        ) && let Some((family_key, mut cand)) = p.slack_family
        {
            cand.exact_key = exact_key;
            let _ = store_slack_candidate(ledger, "assembly", p.stage.name(), &family_key, cand);
        }
    }
}

fn static_asm_side_kind(kind: &str) -> Option<&'static str> {
    match kind {
        Ledger::LOWERING_RECEIPT_ARTIFACT_KIND => Some(Ledger::LOWERING_RECEIPT_ARTIFACT_KIND),
        Ledger::EXECUTION_PLAN_ARTIFACT_KIND => Some(Ledger::EXECUTION_PLAN_ARTIFACT_KIND),
        Ledger::CAUSALIZATION_AUDIT_ARTIFACT_KIND => {
            Some(Ledger::CAUSALIZATION_AUDIT_ARTIFACT_KIND)
        }
        Ledger::WINDOW_LEDGER_ARTIFACT_KIND => Some(Ledger::WINDOW_LEDGER_ARTIFACT_KIND),
        ASSEMBLY_TRACE_KIND => Some(ASSEMBLY_TRACE_KIND),
        PROBE_SERIES_KIND => Some(PROBE_SERIES_KIND),
        QOI_BUDGET_KIND => Some(QOI_BUDGET_KIND),
        _ => None,
    }
}

fn rehydrate_asm_sides(
    ledger: &Ledger,
    refs: &[crate::recompute_fork::StageSideArtifactRef],
) -> Option<Vec<RetainedSideArtifact>> {
    let mut out = Vec::with_capacity(refs.len());
    for r in refs {
        let kind = static_asm_side_kind(&r.kind)?;
        let bytes = ledger.get_artifact(&r.hash).ok()??;
        out.push(RetainedSideArtifact {
            kind,
            artifact: r.hash,
            bytes,
        });
    }
    Some(out)
}

/// Try to satisfy an assembly stage (`Lower`, `Plan`, `Run`, `Probe`) from the
/// durable `fs-recompute` cache before computing freshly.
pub(super) fn try_reuse_assembly_stage(
    pipe: &mut AssemblyPipeline<'_>,
    stage: AssemblyStage,
    ctx: &AssemblyCtx,
) -> Result<Option<StageExecution<StageCommit>>, SolveRefusal> {
    let Some(ledger) = pipe.ledger else {
        return Ok(None);
    };
    let run_hex = pipe.run.to_hex();
    match stage {
        AssemblyStage::Admit | AssemblyStage::Report => Ok(None),

        AssemblyStage::Lower => {
            let key = pipe.recompute_state.keys.lower_key;
            let code = pipe.recompute_state.keys.code_version_lower;
            match lookup_exact_stage(ledger, "assembly", "lower", &key, &code, 0.0) {
                ExactStageLookup::Hit {
                    entry,
                    payload_bytes,
                    slack,
                } => {
                    if let Ok(inner) = unwrap_stage_payload(&payload_bytes)
                        && let Ok((receipt_json, receipt_hash)) = decode_lower_payload(inner)
                        && let Some(side_artifacts) =
                            rehydrate_asm_sides(ledger, &entry.side_artifacts)
                    {
                        pipe.recompute_state.records.push(StageRecomputeRecord {
                            stage: "lower".to_string(),
                            input_hash: key.to_hex(),
                            disposition: StageRecomputeDisposition::ReusedExact {
                                source_run: entry.recorded_by_run,
                            },
                            slack: Some(slack),
                            seconds_saved: entry.wall_s,
                            mesh_reused: false,
                            mesh_seconds_saved: 0.0,
                        });
                        return Ok(Some(StageExecution {
                            receipt_json,
                            side_artifacts,
                            on_commit: StageCommit::Lower {
                                lowered: None,
                                receipt_hash,
                            },
                        }));
                    }
                }
                ExactStageLookup::Corrupted { .. } => {
                    if pipe.recompute_opts.stage_reuse_forced("lower") {
                        return Err(insufficient_slack_refusal(
                            "lower",
                            Some(run_hex),
                            f64::INFINITY,
                            0.0,
                            "hash",
                            "corrupted-artifact",
                        ));
                    }
                    return Ok(None);
                }
                ExactStageLookup::ToleranceTightened { .. } | ExactStageLookup::Miss => {}
            }
            if pipe.recompute_opts.stage_reuse_forced("lower") {
                return Err(insufficient_slack_refusal(
                    "lower",
                    Some(run_hex),
                    f64::INFINITY,
                    0.0,
                    "hash",
                    "input-changed",
                ));
            }
            Ok(None)
        }

        AssemblyStage::Plan => {
            let key = pipe.recompute_state.keys.plan_key;
            let code = pipe.recompute_state.keys.code_version_plan;
            match lookup_exact_stage(ledger, "assembly", "plan", &key, &code, 0.0) {
                ExactStageLookup::Hit {
                    entry,
                    payload_bytes,
                    slack,
                } => {
                    if let Ok(inner) = unwrap_stage_payload(&payload_bytes)
                        && let Ok((receipt_json, plan_hash, plan_artifact)) =
                            decode_plan_payload(inner)
                        && let Some(side_artifacts) =
                            rehydrate_asm_sides(ledger, &entry.side_artifacts)
                    {
                        pipe.recompute_state.records.push(StageRecomputeRecord {
                            stage: "plan".to_string(),
                            input_hash: key.to_hex(),
                            disposition: StageRecomputeDisposition::ReusedExact {
                                source_run: entry.recorded_by_run,
                            },
                            slack: Some(slack),
                            seconds_saved: entry.wall_s,
                            mesh_reused: false,
                            mesh_seconds_saved: 0.0,
                        });
                        return Ok(Some(StageExecution {
                            receipt_json,
                            side_artifacts,
                            on_commit: StageCommit::Plan {
                                plan_hash,
                                plan_artifact,
                            },
                        }));
                    }
                }
                ExactStageLookup::Corrupted { .. } => {
                    if pipe.recompute_opts.stage_reuse_forced("plan") {
                        return Err(insufficient_slack_refusal(
                            "plan",
                            Some(run_hex),
                            f64::INFINITY,
                            0.0,
                            "hash",
                            "corrupted-artifact",
                        ));
                    }
                    return Ok(None);
                }
                ExactStageLookup::ToleranceTightened { .. } | ExactStageLookup::Miss => {}
            }
            if pipe.recompute_opts.stage_reuse_forced("plan") {
                return Err(insufficient_slack_refusal(
                    "plan",
                    Some(run_hex),
                    f64::INFINITY,
                    0.0,
                    "hash",
                    "input-changed",
                ));
            }
            Ok(None)
        }

        AssemblyStage::Run => {
            let key = pipe.recompute_state.keys.run_exact_key;
            let code = pipe.recompute_state.keys.code_version_run;
            let mut miss_reason = "miss".to_string();
            let mut slack_failure: Option<(f64, f64, String, String)> = None;

            match lookup_exact_stage(ledger, "assembly", "run", &key, &code, 0.0) {
                ExactStageLookup::Hit {
                    entry,
                    payload_bytes,
                    slack,
                } => {
                    if let Ok(inner) = unwrap_stage_payload(&payload_bytes)
                        && let Ok((
                            receipt_json,
                            trace,
                            ledger_artifact,
                            energy_residual_j,
                            largest_energy_defect_j,
                        )) = decode_run_payload(inner)
                        && let Some(side_artifacts) =
                            rehydrate_asm_sides(ledger, &entry.side_artifacts)
                    {
                        pipe.recompute_state.run_effective_trace =
                            side_artifacts.last().map(|s| s.artifact);
                        pipe.recompute_state.records.push(StageRecomputeRecord {
                            stage: "run".to_string(),
                            input_hash: key.to_hex(),
                            disposition: StageRecomputeDisposition::ReusedExact {
                                source_run: entry.recorded_by_run,
                            },
                            slack: Some(slack),
                            seconds_saved: entry.wall_s,
                            mesh_reused: false,
                            mesh_seconds_saved: 0.0,
                        });
                        return Ok(Some(StageExecution {
                            receipt_json,
                            side_artifacts,
                            on_commit: StageCommit::Run {
                                trace,
                                ledger_artifact,
                                energy_residual_j,
                                largest_energy_defect_j,
                            },
                        }));
                    }
                    miss_reason = "corrupted-artifact".to_string();
                }
                ExactStageLookup::Corrupted { .. } => {
                    miss_reason = "corrupted-artifact".to_string();
                }
                ExactStageLookup::ToleranceTightened { .. } | ExactStageLookup::Miss => {}
            }

            // Slack-certified lookup when a constant source moved within tolerance slack.
            if miss_reason != "corrupted-artifact"
                && pipe.recompute_opts.allow_slack_reuse
                && !pipe.recompute_state.keys.scalars.is_empty()
            {
                let fam_key = pipe.recompute_state.keys.run_family_key;
                let scalars = pipe.recompute_state.keys.scalars.clone();
                match lookup_slack_stage(
                    ledger,
                    "assembly",
                    "run",
                    &fam_key,
                    &code,
                    &scalars,
                    f64::INFINITY,
                    None,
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
                            && let Ok((
                                receipt_json,
                                trace,
                                ledger_artifact,
                                energy_residual_j,
                                largest_energy_defect_j,
                            )) = decode_run_payload(inner)
                            && let Some(side_artifacts) =
                                rehydrate_asm_sides(ledger, &entry.side_artifacts)
                        {
                            pipe.recompute_state.run_effective_trace =
                                Some(hash_bytes(format!("asm-slack:{run_hex}").as_bytes()));
                            pipe.recompute_state.records.push(StageRecomputeRecord {
                                stage: "run".to_string(),
                                input_hash: key.to_hex(),
                                disposition: StageRecomputeDisposition::ReusedSlack {
                                    source_run: entry.recorded_by_run,
                                    margin: bound,
                                    slack_left,
                                    unit,
                                    certificate_row,
                                },
                                slack: Some(slack_left),
                                seconds_saved: entry.wall_s,
                                mesh_reused: false,
                                mesh_seconds_saved: 0.0,
                            });
                            return Ok(Some(StageExecution {
                                receipt_json,
                                side_artifacts,
                                on_commit: StageCommit::Run {
                                    trace,
                                    ledger_artifact,
                                    energy_residual_j,
                                    largest_energy_defect_j,
                                },
                            }));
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

            if pipe.recompute_opts.stage_reuse_forced("run")
                || (pipe.recompute_opts.force_slack_reuse && slack_failure.is_some())
            {
                let (bound, avail, unit, reason) = slack_failure.unwrap_or((
                    f64::INFINITY,
                    0.0,
                    "SI".to_string(),
                    miss_reason,
                ));
                return Err(insufficient_slack_refusal(
                    "run",
                    Some(run_hex),
                    bound,
                    avail,
                    &unit,
                    &reason,
                ));
            }
            Ok(None)
        }

        AssemblyStage::Probe => {
            let trace_hash = pipe
                .recompute_state
                .run_effective_trace
                .unwrap_or_else(|| hash_bytes(b"no-trace"));
            let req_hash = hash_bytes(format!("{:?}", &pipe.admitted.requirements).as_bytes());
            let code = pipe.recompute_state.keys.code_version_probe;
            let key = stage_input_key_hash(
                "assembly",
                "probe",
                vec![trace_hash, pipe.recompute_state.keys.probe_decl_hash, req_hash],
                Vec::new(),
                code,
                0,
            );
            let _ = ctx;
            match lookup_exact_stage(ledger, "assembly", "probe", &key, &code, 0.0) {
                ExactStageLookup::Hit {
                    entry,
                    payload_bytes,
                    slack,
                } => {
                    if let Ok(inner) = unwrap_stage_payload(&payload_bytes)
                        && let Ok((receipt_json, series_artifact, probes, qoi_budget)) =
                            decode_probe_payload(inner)
                        && let Some(side_artifacts) =
                            rehydrate_asm_sides(ledger, &entry.side_artifacts)
                    {
                        pipe.recompute_state.records.push(StageRecomputeRecord {
                            stage: "probe".to_string(),
                            input_hash: key.to_hex(),
                            disposition: StageRecomputeDisposition::ReusedExact {
                                source_run: entry.recorded_by_run,
                            },
                            slack: Some(slack),
                            seconds_saved: entry.wall_s,
                            mesh_reused: false,
                            mesh_seconds_saved: 0.0,
                        });
                        return Ok(Some(StageExecution {
                            receipt_json,
                            side_artifacts,
                            on_commit: StageCommit::Probe {
                                series_artifact,
                                probes,
                                qoi_budget,
                            },
                        }));
                    }
                }
                ExactStageLookup::Corrupted { .. } => {
                    if pipe.recompute_opts.stage_reuse_forced("probe") {
                        return Err(insufficient_slack_refusal(
                            "probe",
                            Some(run_hex),
                            f64::INFINITY,
                            0.0,
                            "hash",
                            "corrupted-artifact",
                        ));
                    }
                    return Ok(None);
                }
                ExactStageLookup::ToleranceTightened { .. } | ExactStageLookup::Miss => {}
            }
            if pipe.recompute_opts.stage_reuse_forced("probe") {
                return Err(insufficient_slack_refusal(
                    "probe",
                    Some(run_hex),
                    f64::INFINITY,
                    0.0,
                    "hash",
                    "input-changed",
                ));
            }
            Ok(None)
        }
    }
}

/// Queue a freshly executed assembly stage for durable cache persistence once
/// its measured wall time is known.
pub(super) fn record_fresh_assembly_stage(
    pipe: &mut AssemblyPipeline<'_>,
    stage: AssemblyStage,
    exec: &StageExecution<StageCommit>,
) {
    let run_hex = pipe.run.to_hex();
    let sides: Vec<(String, ContentHash, Vec<u8>)> = exec
        .side_artifacts
        .iter()
        .map(|s| (s.kind.to_string(), s.artifact, s.bytes.clone()))
        .collect();
    match (stage, &exec.on_commit) {
        (AssemblyStage::Admit, _) => {
            pipe.recompute_state.records.push(StageRecomputeRecord {
                stage: "admit".to_string(),
                input_hash: pipe.admitted.source_hash.to_hex(),
                disposition: StageRecomputeDisposition::Ran {
                    reason: "always-admit".to_string(),
                },
                slack: None,
                seconds_saved: 0.0,
                mesh_reused: false,
                mesh_seconds_saved: 0.0,
            });
        }
        (AssemblyStage::Lower, StageCommit::Lower { receipt_hash, .. }) => {
            let key = pipe.recompute_state.keys.lower_key;
            let code = pipe.recompute_state.keys.code_version_lower;
            pipe.recompute_state.pending = Some(PendingAsmWrite {
                stage,
                input_key: key,
                code_version_hash: code,
                payload_bytes: encode_lower_payload(&exec.receipt_json, *receipt_hash),
                side_artifacts: sides,
                slack_family: None,
            });
            pipe.recompute_state.records.push(StageRecomputeRecord {
                stage: "lower".to_string(),
                input_hash: key.to_hex(),
                disposition: StageRecomputeDisposition::Ran {
                    reason: "miss".to_string(),
                },
                slack: None,
                seconds_saved: 0.0,
                mesh_reused: false,
                mesh_seconds_saved: 0.0,
            });
        }
        (
            AssemblyStage::Plan,
            StageCommit::Plan {
                plan_hash,
                plan_artifact,
            },
        ) => {
            let key = pipe.recompute_state.keys.plan_key;
            let code = pipe.recompute_state.keys.code_version_plan;
            pipe.recompute_state.pending = Some(PendingAsmWrite {
                stage,
                input_key: key,
                code_version_hash: code,
                payload_bytes: encode_plan_payload(&exec.receipt_json, plan_hash, *plan_artifact),
                side_artifacts: sides,
                slack_family: None,
            });
            pipe.recompute_state.records.push(StageRecomputeRecord {
                stage: "plan".to_string(),
                input_hash: key.to_hex(),
                disposition: StageRecomputeDisposition::Ran {
                    reason: "miss".to_string(),
                },
                slack: None,
                seconds_saved: 0.0,
                mesh_reused: false,
                mesh_seconds_saved: 0.0,
            });
        }
        (
            AssemblyStage::Run,
            StageCommit::Run {
                trace,
                ledger_artifact,
                energy_residual_j,
                largest_energy_defect_j,
            },
        ) => {
            let key = pipe.recompute_state.keys.run_exact_key;
            let code = pipe.recompute_state.keys.code_version_run;
            pipe.recompute_state.run_effective_trace = exec.side_artifacts.last().map(|s| s.artifact);
            let slack_family = build_assembly_run_slack_candidate(pipe, trace, &run_hex);
            let slack_val = slack_family
                .as_ref()
                .map(|(_, c)| (c.required_tolerance - c.achieved_error).max(0.0));
            pipe.recompute_state.pending = Some(PendingAsmWrite {
                stage,
                input_key: key,
                code_version_hash: code,
                payload_bytes: encode_run_payload(
                    &exec.receipt_json,
                    trace,
                    *ledger_artifact,
                    *energy_residual_j,
                    *largest_energy_defect_j,
                ),
                side_artifacts: sides,
                slack_family,
            });
            pipe.recompute_state.records.push(StageRecomputeRecord {
                stage: "run".to_string(),
                input_hash: key.to_hex(),
                disposition: StageRecomputeDisposition::Ran {
                    reason: "miss".to_string(),
                },
                slack: slack_val,
                seconds_saved: 0.0,
                mesh_reused: false,
                mesh_seconds_saved: 0.0,
            });
        }
        (
            AssemblyStage::Probe,
            StageCommit::Probe {
                series_artifact,
                probes,
                qoi_budget,
            },
        ) => {
            let trace_hash = pipe
                .recompute_state
                .run_effective_trace
                .unwrap_or_else(|| hash_bytes(b"no-trace"));
            let req_hash = hash_bytes(format!("{:?}", &pipe.admitted.requirements).as_bytes());
            let code = pipe.recompute_state.keys.code_version_probe;
            let key = stage_input_key_hash(
                "assembly",
                "probe",
                vec![trace_hash, pipe.recompute_state.keys.probe_decl_hash, req_hash],
                Vec::new(),
                code,
                0,
            );
            let budget_raw = qoi_budget.as_ref().and_then(|(h, _)| {
                exec.side_artifacts
                    .iter()
                    .find(|s| s.kind == QOI_BUDGET_KIND)
                    .map(|s| (*h, s.bytes.as_slice()))
            });
            pipe.recompute_state.pending = Some(PendingAsmWrite {
                stage,
                input_key: key,
                code_version_hash: code,
                payload_bytes: encode_probe_payload(
                    &exec.receipt_json,
                    *series_artifact,
                    probes,
                    budget_raw,
                ),
                side_artifacts: sides,
                slack_family: None,
            });
            pipe.recompute_state.records.push(StageRecomputeRecord {
                stage: "probe".to_string(),
                input_hash: key.to_hex(),
                disposition: StageRecomputeDisposition::Ran {
                    reason: "miss".to_string(),
                },
                slack: None,
                seconds_saved: 0.0,
                mesh_reused: false,
                mesh_seconds_saved: 0.0,
            });
        }
        (AssemblyStage::Report, _) => {
            pipe.recompute_state.records.push(StageRecomputeRecord {
                stage: "report".to_string(),
                input_hash: hash_bytes(format!("asm-report:{run_hex}").as_bytes()).to_hex(),
                disposition: StageRecomputeDisposition::Ran {
                    reason: "always-seal".to_string(),
                },
                slack: None,
                seconds_saved: 0.0,
                mesh_reused: false,
                mesh_seconds_saved: 0.0,
            });
        }
        _ => {}
    }
}

fn build_assembly_run_slack_candidate(
    pipe: &AssemblyPipeline<'_>,
    trace: &RunTrace,
    run_hex: &str,
) -> Option<(ContentHash, SlackCandidateEntry)> {
    // Only offer linear source-scaling slack on single constant-source assemblies
    // without contact/nonlinear interfaces.
    let inp = pipe.admitted.draft.input();
    if pipe.recompute_state.keys.scalars.len() != 1 || !inp.interfaces.is_empty() {
        return None;
    }
    let (src_name, src_val) = &pipe.recompute_state.keys.scalars[0];
    if !src_val.is_finite() || src_val.abs() < 1e-12 {
        return None;
    }
    let mut max_abs = 0.0_f64;
    for samples in trace.entities.values() {
        for s in samples {
            for v in [
                s.position_m,
                s.velocity_m_s,
                s.turn_rad,
                s.angular_velocity_rad_s,
                s.temperature_k,
                s.heat_rate_w,
                s.pressure_pa,
            ]
            .into_iter()
            .flatten()
            {
                if v.is_finite() {
                    max_abs = max_abs.max(v.abs());
                }
            }
        }
    }
    if !max_abs.is_finite() || max_abs <= 0.0 {
        return None;
    }
    // Linear proportionality upper bound (1.05x safety margin) with 1% tolerance.
    let l_bound = 1.05 * (max_abs / src_val.abs());
    let req_tol = 0.01 * max_abs;
    Some((
        pipe.recompute_state.keys.run_family_key,
        SlackCandidateEntry {
            exact_key: String::new(),
            recorded_by_run: run_hex.to_string(),
            scalar_inputs: vec![(src_name.clone(), *src_val)],
            sensitivities: vec![(src_name.clone(), l_bound)],
            achieved_error: 0.0,
            required_tolerance: req_tol,
            burned_slack: 0.0,
            unit: "SI".to_string(),
        },
    ))
}

// ---------------------------------------------------------------------------
// Exact binary codecs for assembly stage payloads
// ---------------------------------------------------------------------------

fn encode_lower_payload(receipt_json: &str, receipt_hash: ContentHash) -> Vec<u8> {
    let mut enc = BinEnc::new(ASM_LOWER_MAGIC);
    enc.put_str(receipt_json);
    enc.put_hash(&receipt_hash);
    enc.into_bytes()
}

fn decode_lower_payload(bytes: &[u8]) -> Result<(String, ContentHash), String> {
    let mut dec = BinDec::new(bytes, ASM_LOWER_MAGIC)?;
    let receipt = dec.get_str(16 * 1024 * 1024)?;
    let hash = dec.get_hash()?;
    dec.finish()?;
    Ok((receipt, hash))
}

fn encode_plan_payload(receipt_json: &str, plan_hash: &str, plan_artifact: ContentHash) -> Vec<u8> {
    let mut enc = BinEnc::new(ASM_PLAN_MAGIC);
    enc.put_str(receipt_json);
    enc.put_str(plan_hash);
    enc.put_hash(&plan_artifact);
    enc.into_bytes()
}

fn decode_plan_payload(bytes: &[u8]) -> Result<(String, String, ContentHash), String> {
    let mut dec = BinDec::new(bytes, ASM_PLAN_MAGIC)?;
    let receipt = dec.get_str(16 * 1024 * 1024)?;
    let plan_hash = dec.get_str(256)?;
    let plan_artifact = dec.get_hash()?;
    dec.finish()?;
    Ok((receipt, plan_hash, plan_artifact))
}

fn encode_run_payload(
    receipt_json: &str,
    trace: &RunTrace,
    ledger_artifact: Option<ContentHash>,
    energy_residual_j: Option<f64>,
    largest_energy_defect_j: Option<f64>,
) -> Vec<u8> {
    let mut enc = BinEnc::new(ASM_RUN_MAGIC);
    enc.put_str(receipt_json);
    enc.put_str(&trace.to_json());
    match ledger_artifact {
        Some(h) => {
            enc.put_bool(true);
            enc.put_hash(&h);
        }
        None => enc.put_bool(false),
    }
    match energy_residual_j {
        Some(v) => {
            enc.put_bool(true);
            enc.put_f64(v);
        }
        None => enc.put_bool(false),
    }
    match largest_energy_defect_j {
        Some(v) => {
            enc.put_bool(true);
            enc.put_f64(v);
        }
        None => enc.put_bool(false),
    }
    enc.into_bytes()
}

fn decode_run_payload(
    bytes: &[u8],
) -> Result<(String, RunTrace, Option<ContentHash>, Option<f64>, Option<f64>), String> {
    let mut dec = BinDec::new(bytes, ASM_RUN_MAGIC)?;
    let receipt = dec.get_str(16 * 1024 * 1024)?;
    let trace_json = dec.get_str(64 * 1024 * 1024)?;
    let trace = RunTrace::from_json(&trace_json).map_err(|e| e.what)?;
    let ledger_artifact = if dec.get_bool()? {
        Some(dec.get_hash()?)
    } else {
        None
    };
    let energy_residual_j = if dec.get_bool()? {
        Some(dec.get_f64()?)
    } else {
        None
    };
    let largest_energy_defect_j = if dec.get_bool()? {
        Some(dec.get_f64()?)
    } else {
        None
    };
    dec.finish()?;
    Ok((
        receipt,
        trace,
        ledger_artifact,
        energy_residual_j,
        largest_energy_defect_j,
    ))
}

fn encode_probe_payload(
    receipt_json: &str,
    series_artifact: ContentHash,
    probes: &[EvaluatedProbe],
    qoi_budget_raw: Option<(ContentHash, &[u8])>,
) -> Vec<u8> {
    let mut enc = BinEnc::new(ASM_PROBE_MAGIC);
    enc.put_str(receipt_json);
    enc.put_hash(&series_artifact);
    enc.put_usize(probes.len());
    for p in probes {
        enc.put_str(&p.name);
        enc.put_str(&p.kind);
        enc.put_str(&p.unit);
        enc.put_usize(p.values.len());
        for &v in &p.values {
            enc.put_f64(v);
        }
        enc.put_f64(p.final_value);
        enc.put_f64(p.peak_value);
    }
    match qoi_budget_raw {
        Some((h, raw_bytes)) => {
            enc.put_bool(true);
            enc.put_hash(&h);
            enc.put_bytes(raw_bytes);
        }
        None => enc.put_bool(false),
    }
    enc.into_bytes()
}

fn decode_probe_payload(
    bytes: &[u8],
) -> Result<
    (
        String,
        ContentHash,
        Vec<EvaluatedProbe>,
        Option<(ContentHash, EvaluatedQoiBudget)>,
    ),
    String,
> {
    let mut dec = BinDec::new(bytes, ASM_PROBE_MAGIC)?;
    let receipt = dec.get_str(16 * 1024 * 1024)?;
    let series_artifact = dec.get_hash()?;
    let n_p = dec.get_usize(4096)?;
    let mut probes = Vec::with_capacity(n_p);
    for _ in 0..n_p {
        let name = dec.get_str(1024)?;
        let kind = dec.get_str(256)?;
        let unit = dec.get_str(256)?;
        let n_v = dec.get_usize(4_000_000)?;
        let mut values = Vec::with_capacity(n_v);
        for _ in 0..n_v {
            values.push(dec.get_f64()?);
        }
        let final_value = dec.get_f64()?;
        let peak_value = dec.get_f64()?;
        probes.push(EvaluatedProbe {
            name,
            kind,
            unit,
            values,
            final_value,
            peak_value,
        });
    }
    let qoi_budget = if dec.get_bool()? {
        let h = dec.get_hash()?;
        let json = dec.get_str(16 * 1024 * 1024)?;
        let b = EvaluatedQoiBudget::from_json(&json).map_err(|e| e.what)?;
        Some((h, b))
    } else {
        None
    };
    dec.finish()?;
    Ok((receipt, series_artifact, probes, qoi_budget))
}
