//! Durable execution admission for canonical long-job requests.

use super::{
    CancelGate, Charge, GatePhase, Governor, IDEMPOTENCY_AGENT_DOMAIN, Inner, PauseAcknowledgement,
    PauseRequestId, RetainedEvidence, SubmissionRequestId, SubmissionRequestIdIdentitySource,
    SubmitOutcome, bounded_request_digest, capability_token_identity,
    submission_request_authority_identity,
};
use crate::long_job::LongJobCheckpointOwner;
use crate::{
    CapabilityToken, CoreLease, CoreLeaseBook, IssuerPolicy, LongJobBudget, LongJobRequest,
    SessionError, SessionGrant, SessionId,
};
use fs_blake3::{ContentHash, hash_bytes, hash_domain};
use fs_exec::{
    DrainFinalizeError, DrainFinalizeReport, DrainTracker, DrainWorker, RunId, solver::envelope,
};
use fs_ledger::session_registry::{
    SOLVER_STATE_ARTIFACT_KIND, SolverCheckpointClaim, SolverCheckpointReceipt,
};
use fs_ledger::{
    KnownStateSemantics, Ledger, MAX_RUNTIME_STATE_CHECKPOINT_BYTES, RUNTIME_STATE_ARTIFACT_KIND,
    StateCheckpointClaim, StateSlotId,
};
use fs_package::ReceiptTransportProfile;
use std::sync::Arc;

const CHECKPOINT_TYPE: u64 = u64::from_le_bytes(*b"FSJOBCKP");
const CHECKPOINT_SCHEMA: u32 = 1;
const HASH_BYTES: usize = 32;
const BINDING_BYTES: usize = HASH_BYTES * 2;
const MAX_BINDING_ENVELOPE_BYTES: u64 = (envelope::HEADER_LEN + BINDING_BYTES) as u64;
const RESUME_KEY_DOMAIN: &str = "org.frankensim.fs-session.long-job-resume-key.v1";
const STATE_SLOT_DOMAIN: &str = "org.frankensim.fs-session.long-job-state-slot.v1";

/// The live cancellation and drain authority of one admitted long-job callback.
pub struct LongJobExecution<'a> {
    governor: &'a Governor,
    request: SubmissionRequestId,
    gate: &'a CancelGate,
}

impl LongJobExecution<'_> {
    /// The cancellation gate for this admitted generation.
    #[must_use]
    pub const fn gate(&self) -> &CancelGate {
        self.gate
    }

    /// Track workers of this callback under its exact generation's gate.
    #[must_use]
    pub fn drain_tracker(&self, run: RunId) -> LongJobDrainTracker<'_> {
        LongJobDrainTracker {
            governor: self.governor,
            source: self.request,
            workers: DrainTracker::new(run, self.gate),
        }
    }
}

/// Worker drain tracking bound to an admitted long-job callback.
pub struct LongJobDrainTracker<'a> {
    governor: &'a Governor,
    source: SubmissionRequestId,
    workers: DrainTracker<'a>,
}

impl LongJobDrainTracker<'_> {
    /// Register a worker and retain its guard until it has stopped accessing the state.
    ///
    /// # Errors
    /// A finalized tracker or an unrepresentable worker count refuses registration.
    pub fn register_worker(&self) -> Result<DrainWorker<'_, '_>, DrainFinalizeError> {
        self.workers.register_worker()
    }

    /// Bind the owner state to the live pause and a fully drained worker set.
    ///
    /// # Errors
    /// Refuses a foreign or stale pause, an unrequested gate, or a missing or
    /// incompletely drained worker set.
    pub fn finalize<S>(
        self,
        pause: PauseRequestId,
        state: S,
    ) -> Result<DrainedLongJobState<S>, SessionError> {
        let inner = self.governor.inner.lock().expect("governor lock");
        if pause.governor_id != self.source.governor_id
            || pause.session != self.source.session
            || pause.gate_generation != self.source.generation
            || !inner
                .pending_pause
                .get(&pause.session.0)
                .is_some_and(|row| row.request_id == pause)
        {
            return Err(pause_mismatch(
                pause,
                "long-job drain does not match the pending pause",
            ));
        }
        drop(inner);
        let report = self
            .workers
            .finalize()
            .map_err(|error| SessionError::Submission {
                what: format!("long job {} drain: {error}", self.source.content_hash),
            })?;
        Ok(DrainedLongJobState {
            source: self.source,
            pause,
            state,
            report,
        })
    }
}

/// Owner state captured at the exact admitted submission's fully drained pause.
pub struct DrainedLongJobState<S> {
    source: SubmissionRequestId,
    pause: PauseRequestId,
    state: S,
    report: DrainFinalizeReport,
}

pub(super) struct LongJobAdmission<'a> {
    pub(super) budget: LongJobBudget,
    grant: &'a SessionGrant,
    leases: &'a CoreLeaseBook,
}

pub(super) struct RunningLongJob<'a> {
    pub(super) gate: Arc<CancelGate>,
    pub(super) previous_resources: LongJobResources,
    _lease: CoreLease<'a>,
}

// At most MAX_IDEMPOTENCY_KEYS_PER_SESSION requests can be pending. The
// sum of their u64 reservations fits in u128 even before grant checks.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct LongJobResources {
    core_ns: u128,
    memory_bytes: u128,
    wall_ns: u128,
    cores: u128,
}

impl LongJobResources {
    pub(super) const fn retained_bytes(budget: Option<LongJobBudget>) -> usize {
        if budget.is_some() {
            // Charge one aggregate entry per pending job conservatively.
            size_of::<LongJobBudget>() + size_of::<Self>()
        } else {
            0
        }
    }

    pub(super) fn with(self, budget: LongJobBudget) -> Self {
        Self {
            core_ns: self.core_ns + u128::from(budget.core_nanoseconds()),
            memory_bytes: self.memory_bytes + u128::from(budget.memory_bytes()),
            wall_ns: self.wall_ns + u128::from(budget.wall_nanoseconds()),
            cores: self.cores + u128::from(budget.max_parallel_cores()),
        }
    }

    pub(super) fn release(inner: &mut Inner, session: u64, budget: LongJobBudget) {
        let active = inner
            .long_job_reservations
            .get_mut(&session)
            .expect("pending long job has a reservation");
        active.core_ns -= u128::from(budget.core_nanoseconds());
        active.memory_bytes -= u128::from(budget.memory_bytes());
        active.wall_ns -= u128::from(budget.wall_nanoseconds());
        active.cores -= u128::from(budget.max_parallel_cores());
        if *active == Self::default() {
            inner.long_job_reservations.remove(&session);
        }
    }
}

// The registered grant and meter use finite binary64 seconds. Scale their
// significands in integers so floating-point rounding cannot grant an
// extra nanosecond at admission. Grants round down and usage rounds up.
fn nanoseconds_bound(seconds: f64, round_up: bool) -> u128 {
    debug_assert!(seconds.is_finite() && seconds >= 0.0);
    let bits = seconds.to_bits();
    #[allow(clippy::cast_possible_truncation)]
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1 << 52) - 1);
    let significand = fraction | (u64::from(exponent != 0) << 52);
    let scaled = u128::from(significand) * 1_000_000_000;
    let shift = exponent.max(1) - 1075;
    let magnitude = shift.unsigned_abs();
    if shift >= 0 {
        if magnitude >= u128::BITS || scaled > (u128::MAX >> magnitude) {
            return u128::MAX;
        }
        return scaled << magnitude;
    }
    let integral = scaled.checked_shr(magnitude).unwrap_or(0);
    let integral_scaled = integral.checked_shl(magnitude).unwrap_or(0);
    integral + u128::from(round_up && integral_scaled != scaled)
}

fn time_remaining(grant: f64, used: f64) -> u128 {
    let lower_grant = nanoseconds_bound(grant, false);
    let upper_usage = nanoseconds_bound(used, true);
    if lower_grant == u128::MAX && upper_usage == u128::MAX {
        // When both counters exceed the integer range, nearby binary64
        // values subtract exactly. A larger separation still saturates.
        return nanoseconds_bound((grant - used).max(0.0), false);
    }
    lower_grant.saturating_sub(upper_usage)
}

#[cfg(test)]
mod tests {
    use super::{nanoseconds_bound, time_remaining};

    #[test]
    fn time_admission_rounds_fractional_nanoseconds_outward() {
        assert_eq!(nanoseconds_bound(1.0, false), 1_000_000_000);
        assert_eq!(nanoseconds_bound(0.5e-9, false), 0);
        assert_eq!(nanoseconds_bound(0.5e-9, true), 1);
        assert_eq!(nanoseconds_bound(f64::from_bits(1), true), 1);
        assert_eq!(time_remaining(1.0, 0.25), 750_000_000);

        let large = 2.0_f64.powi(100);
        assert_eq!(time_remaining(large, large), 0);
        assert_eq!(
            time_remaining(large.next_up(), large),
            (1_u128 << 48) * 1_000_000_000
        );
    }
}

impl<'a> LongJobAdmission<'a> {
    pub(super) fn acquire(
        &self,
        inner: &Inner,
        token: &CapabilityToken,
    ) -> Result<RunningLongJob<'a>, SessionError> {
        let session = token.session.0;
        let gate = inner
            .gates
            .get(&session)
            .cloned()
            .ok_or(SessionError::UngatedSession { id: session })?;
        let used = inner
            .meters
            .get(&session)
            .expect("registered session has meters");
        let reserved = inner
            .long_job_reservations
            .get(&session)
            .copied()
            .unwrap_or_default();
        for (resource, requested, available) in [
            (
                "core-nanoseconds",
                self.budget.core_nanoseconds(),
                time_remaining(token.core_s, used.core_s).saturating_sub(reserved.core_ns),
            ),
            (
                "memory-bytes",
                self.budget.memory_bytes(),
                u128::from(token.mem_bytes).saturating_sub(reserved.memory_bytes),
            ),
            (
                "wall-nanoseconds",
                self.budget.wall_nanoseconds(),
                time_remaining(token.wall_s, used.wall_s).saturating_sub(reserved.wall_ns),
            ),
            (
                "parallel-cores",
                self.budget.max_parallel_cores(),
                u128::from(token.cores).saturating_sub(reserved.cores),
            ),
        ] {
            if u128::from(requested) > available {
                return Err(SessionError::LimitExceeded {
                    resource,
                    observed_at_least: usize::try_from(requested).unwrap_or(usize::MAX),
                    limit: usize::try_from(available).unwrap_or(usize::MAX),
                });
            }
        }
        let lease = self
            .leases
            .reserve_verified_cores(self.grant, self.budget.max_parallel_cores())?;
        Ok(RunningLongJob {
            gate,
            previous_resources: reserved,
            _lease: lease,
        })
    }
}

impl Governor {
    /// Run or replay one generation's durable long-job submission. The
    /// stable caller key selects a slot and the whole job identity binds
    /// its payload, including the exact model and receipt schemas.
    ///
    /// The owner supplies canonical program text and cooperative executor
    /// work. The executor receives its admitted budget and the live session
    /// gate, polls that gate, and reports actual use through `Charge`.
    /// Admission reserves resources across pending long jobs and meters
    /// the observed charge through the normal session governor.
    ///
    /// # Errors
    /// Refuses a stale or mismatched grant, unauthorized operator, wrong
    /// program hash, ungated or draining session, insufficient resources,
    /// conflicting key, or unavailable durable claim before invoking work.
    #[allow(clippy::too_many_arguments)] // Explicit authority, exact request, and executor boundary.
    pub fn submit_long_job_once_durable(
        &self,
        ledger: &fs_ledger::Ledger,
        job: &LongJobRequest,
        agent_key: &str,
        canonical_program: &str,
        grant: &SessionGrant,
        policy: &dyn IssuerPolicy,
        leases: &CoreLeaseBook,
        now_ns: i64,
        work: impl FnOnce(&CancelGate, LongJobBudget) -> Charge,
    ) -> Result<SubmitOutcome, SessionError> {
        self.submit_checkpointed_long_job_once_durable(
            ledger,
            job,
            agent_key,
            canonical_program,
            grant,
            policy,
            leases,
            now_ns,
            |execution, budget| work(execution.gate(), budget),
        )
    }

    /// Run or replay a long job whose owner needs to capture a resumable pause.
    /// Worker drain tracking comes from the admitted callback's execution.
    ///
    /// # Errors
    /// The same admission and durable publication refusals as
    /// [Self::submit_long_job_once_durable].
    #[allow(clippy::too_many_arguments)] // Same authority boundary as a plain long job.
    pub fn submit_checkpointed_long_job_once_durable(
        &self,
        ledger: &Ledger,
        job: &LongJobRequest,
        agent_key: &str,
        canonical_program: &str,
        grant: &SessionGrant,
        policy: &dyn IssuerPolicy,
        leases: &CoreLeaseBook,
        now_ns: i64,
        work: impl FnOnce(LongJobExecution<'_>, LongJobBudget) -> Charge,
    ) -> Result<SubmitOutcome, SessionError> {
        let request_id =
            self.authorize_long_job(job, agent_key, canonical_program, grant, policy, now_ns)?;
        let ledger_instance_id = self.recovery_ledger(ledger)?;
        let budget = job.budget();
        self.submit_durable_bound(
            ledger,
            ledger_instance_id,
            request_id,
            request_id.request_hash,
            Some(LongJobAdmission {
                budget,
                grant,
                leases,
            }),
            |gate| {
                let execution = LongJobExecution {
                    governor: self,
                    request: request_id,
                    gate: gate.expect("admitted long job owns a gate"),
                };
                Ok(work(execution, budget))
            },
        )
    }

    /// Persist an owner's typed state and attest it at one requested pause.
    ///
    /// Capture `drained` from this job's admitted callback while handling
    /// the pending pause. Flush the submission terminal before calling this
    /// method. The returned solver receipt is the evidence to pass to
    /// [Self::acknowledge_pause]. Repeating the same write is idempotent.
    ///
    /// # Errors
    /// Refuses an unknown pause, foreign ledger, wrong owner or source job,
    /// oversized checkpoint, codec failure, or conflicting drain receipt.
    #[allow(clippy::too_many_arguments)] // Explicit admitted job, pause, and owner state.
    pub fn record_long_job_checkpoint<O: LongJobCheckpointOwner>(
        &self,
        ledger: &Ledger,
        job: &LongJobRequest,
        agent_key: &str,
        pause: PauseRequestId,
        owner: &O,
        drained: &DrainedLongJobState<O::State>,
    ) -> Result<SolverCheckpointReceipt, SessionError> {
        self.recovery_ledger(ledger)?;
        if drained.pause != pause {
            return Err(pause_mismatch(
                pause,
                "long-job drain belongs to a different pause",
            ));
        }
        let session_open = {
            let inner = self.inner.lock().expect("governor lock");
            let session = pause.session.0;
            let pending = inner
                .pending_pause
                .get(&session)
                .is_some_and(|row| row.request_id == pause);
            let complete = inner
                .completed_pause
                .get(&session)
                .is_some_and(|row| row.request_id == pause);
            if pause.governor_id != self.id || !(pending || complete) {
                return Err(SessionError::PauseRequestMismatch {
                    id: session,
                    requested_ordinal: pause.requested_ordinal,
                });
            }
            Self::current_open_identity(&inner, pause.session)?
        };
        let key_hash = long_job_key(agent_key)?;
        let source = drained.source.content_hash;
        if drained.source.request_hash != job.content_hash()
            || (drained.source.key_hash != key_hash
                && drained.source.key_hash != resume_key(key_hash, pause.gate_generation))
        {
            return Err(pause_mismatch(
                pause,
                "long-job drain belongs to a different submission",
            ));
        }
        self.verified_long_job_source(ledger, job, key_hash, session_open, pause, source)?;
        let (known, limit) = owner_contract(job, owner)?;
        let encoded = owner
            .encode(&drained.state)
            .map_err(|error| checkpoint_failure(job, error))?;
        if u64::try_from(encoded.len()).unwrap_or(u64::MAX) > limit {
            return Err(SessionError::LimitExceeded {
                resource: "long_job_checkpoint_bytes",
                limit: usize::try_from(limit).unwrap_or(usize::MAX),
                observed_at_least: encoded.len(),
            });
        }
        let artifact = ledger
            .put_artifact(RUNTIME_STATE_ARTIFACT_KIND, &encoded, None)
            .map_err(|error| checkpoint_failure(job, error))?;
        let checkpoint = ledger
            .record_state_checkpoint(StateCheckpointClaim {
                state_slot: checkpoint_slot(source, pause),
                semantics: known,
                runtime_state_artifact: artifact.hash,
            })
            .map_err(|error| checkpoint_failure(job, error))?;
        let binding = hash_pair(source, checkpoint.content_hash());
        let snapshot = envelope::seal(
            CHECKPOINT_TYPE,
            CHECKPOINT_SCHEMA,
            drained.report.run().0,
            &binding,
        );
        let solver_artifact = ledger
            .put_artifact(SOLVER_STATE_ARTIFACT_KIND, &snapshot, None)
            .map_err(|error| checkpoint_failure(job, error))?;
        ledger
            .attest_solver_checkpoint(SolverCheckpointClaim {
                session: pause.session.0,
                pause_authority: pause.checkpoint_authority(),
                gate_generation: pause.gate_generation,
                solver_state_artifact: solver_artifact.hash,
                drain_report: &drained.report,
            })
            .map_err(|error| checkpoint_failure(job, error))
    }

    /// Run the next generation from the exact owner checkpoint or replay its
    /// durable terminal. Keep the original agent key across every generation.
    ///
    /// Call this after the acknowledgement and activation are durable. On
    /// reopen, pass the acknowledgement recovered against the retained
    /// solver checkpoint. New work decodes under the resource reservation
    /// and receives the admitted generation's live drain authority.
    ///
    /// # Errors
    /// Refuses changed authority, source job, model, owner, or pause before
    /// execution. Verification or decode failures under admission are
    /// retained as failed submission terminals and never call the executor.
    #[allow(clippy::too_many_arguments)] // Explicit resume authority, owner, and executor boundary.
    pub fn resume_long_job_once_durable<O: LongJobCheckpointOwner>(
        &self,
        ledger: &Ledger,
        job: &LongJobRequest,
        agent_key: &str,
        canonical_program: &str,
        grant: &SessionGrant,
        policy: &dyn IssuerPolicy,
        leases: &CoreLeaseBook,
        now_ns: i64,
        acknowledgement: &PauseAcknowledgement,
        owner: &O,
        work: impl FnOnce(O::State, LongJobExecution<'_>, LongJobBudget) -> Charge,
    ) -> Result<SubmitOutcome, SessionError> {
        let base =
            self.authorize_long_job(job, agent_key, canonical_program, grant, policy, now_ns)?;
        let ledger_instance = self.recovery_ledger(ledger)?;
        let (known, limit) = owner_contract(job, owner)?;
        let pause = acknowledgement.request_id;
        let generation = acknowledgement.resume_generation;
        if pause.governor_id != self.id
            || pause.session != base.session
            || pause.gate_generation.checked_add(1) != Some(generation)
        {
            return Err(SessionError::ResumeAcknowledgementMismatch { id: base.session.0 });
        }
        let (checkpoint, snapshot) = ledger
            .solver_checkpoint_with_artifact_bounded(
                pause.checkpoint_authority(),
                MAX_BINDING_ENVELOPE_BYTES,
            )
            .map_err(|error| checkpoint_failure(job, error))?
            .ok_or_else(|| checkpoint_failure(job, "solver checkpoint is missing"))?;
        let evidence = RetainedEvidence::capture(&checkpoint.content_hash().to_hex());
        if acknowledgement.event.checkpoint.as_ref() != Some(&evidence)
            || checkpoint.session() != base.session.0
            || checkpoint.gate_generation() != pause.gate_generation
        {
            return Err(SessionError::ResumeAcknowledgementMismatch { id: base.session.0 });
        }
        let (binding, _) = envelope::open(&snapshot, CHECKPOINT_TYPE, CHECKPOINT_SCHEMA)
            .map_err(|error| checkpoint_failure(job, error))?;
        let (source, state) = decode_binding(job, binding)?;
        self.verified_long_job_source(
            ledger,
            job,
            base.key_hash,
            base.session_open,
            pause,
            source,
        )?;
        let state_slot = checkpoint_slot(source, pause);
        let state_receipt = ledger
            .state_checkpoint_receipt(state, known)
            .map_err(|error| checkpoint_failure(job, error))?
            .ok_or_else(|| checkpoint_failure(job, "owner state receipt is missing"))?;
        if state_receipt.state_slot() != state_slot {
            return Err(checkpoint_failure(
                job,
                "owner state belongs to a different pause slot",
            ));
        }
        let request_id = self.long_job_id_at(
            base.session,
            base.session_open,
            generation,
            resume_key(base.key_hash, generation),
            job,
        );
        let claim_exists = ledger
            .session_mutation_claim(&request_id.content_hash)
            .map_err(|error| checkpoint_failure(job, error))?
            .is_some();
        let needs_activation = {
            let inner = self.inner.lock().expect("governor lock");
            inner.gate_generations.get(&base.session.0) == Some(&generation)
                && inner.gate_phases.get(&base.session.0) == Some(&GatePhase::ReadyToResume)
        };
        if needs_activation || !claim_exists {
            let activation = self.recover_resume_activation(ledger, acknowledgement)?;
            let authority = activation.activation_id().content_hash();
            if ledger
                .session_terminal(&authority)
                .map_err(|error| checkpoint_failure(job, error))?
                .is_none()
            {
                return Err(SessionError::RecoveryRequired {
                    kind: super::recovery::KIND_RESUME_ACTIVATION,
                    authority,
                });
            }
        }
        let budget = job.budget();
        self.submit_durable_bound(
            ledger,
            ledger_instance,
            request_id,
            request_id.request_hash,
            Some(LongJobAdmission {
                budget,
                grant,
                leases,
            }),
            |gate| {
                let gate = gate.expect("admitted long job owns a gate");
                let checkpoint = ledger
                    .load_state_checkpoint_bounded(state, known, limit)
                    .map_err(|error| checkpoint_failure(job, error))?
                    .ok_or_else(|| checkpoint_failure(job, "owner state receipt is missing"))?;
                if checkpoint.receipt() != &state_receipt {
                    return Err(checkpoint_failure(
                        job,
                        "owner state belongs to a different pause slot",
                    ));
                }
                let state = owner
                    .decode(checkpoint.state_bytes())
                    .map_err(|error| checkpoint_failure(job, error))?;
                if gate.is_requested() {
                    return Err(SessionError::SessionGateDraining {
                        id: base.session.0,
                        generation,
                    });
                }
                let execution = LongJobExecution {
                    governor: self,
                    request: request_id,
                    gate,
                };
                Ok(work(state, execution, budget))
            },
        )
    }

    fn authorize_long_job(
        &self,
        job: &LongJobRequest,
        agent_key: &str,
        canonical_program: &str,
        grant: &SessionGrant,
        policy: &dyn IssuerPolicy,
        now_ns: i64,
    ) -> Result<SubmissionRequestId, SessionError> {
        grant.verify_fresh(policy, now_ns)?;
        let session = grant.session();
        if !grant.grants_op(job.operator()) {
            return Err(SessionError::UngrantedVerb {
                session: session.0,
                verb: job.operator().to_owned(),
            });
        }
        let token_hash = capability_token_identity(&grant.admitted_token());
        let request_hash = job.content_hash();
        if token_hash != capability_token_identity(&self.token(session)?) {
            return Err(SessionError::MutationAuthorityMismatch {
                kind: "long-job-grant",
                id: request_hash,
            });
        }
        let mut request_id = self.submission_request_id(session, agent_key, canonical_program)?;
        let observed = hash_bytes(canonical_program.as_bytes());
        if observed != job.canonical_program_hash() {
            return Err(SessionError::Submission {
                what: format!(
                    "long job {request_hash} binds canonical program {} but admission received {observed}",
                    job.canonical_program_hash()
                ),
            });
        }
        // The existing slot is independent of the payload. Bind the payload
        // to the domain-separated job identity so a plain submission for the
        // same program cannot replay or replace this long job.
        request_id.request_hash = request_hash;
        Ok(request_id)
    }

    fn long_job_id_at(
        &self,
        session: SessionId,
        session_open: ContentHash,
        generation: u64,
        key_hash: ContentHash,
        job: &LongJobRequest,
    ) -> SubmissionRequestId {
        let source = SubmissionRequestIdIdentitySource {
            governor_id: self.id,
            session: session.0,
            session_open,
            generation,
            key_hash,
            request_hash: job.content_hash(),
        };
        SubmissionRequestId {
            governor_id: source.governor_id,
            session,
            session_open,
            generation,
            key_hash,
            request_hash: source.request_hash,
            content_hash: submission_request_authority_identity(&source),
        }
    }

    fn verified_long_job_source(
        &self,
        ledger: &Ledger,
        job: &LongJobRequest,
        key_hash: ContentHash,
        session_open: ContentHash,
        pause: PauseRequestId,
        expected: ContentHash,
    ) -> Result<(), SessionError> {
        let generation = pause.gate_generation;
        for key in [key_hash, resume_key(key_hash, generation)] {
            let id = self.long_job_id_at(pause.session, session_open, generation, key, job);
            if expected != id.content_hash {
                continue;
            }
            if ledger
                .session_terminal(&id.content_hash)
                .map_err(|error| checkpoint_failure(job, error))?
                .is_none()
            {
                continue;
            }
            if matches!(
                self.recover_submission_bound(ledger, id, id.request_hash)?,
                SubmitOutcome::Duplicate { .. }
            ) {
                return Ok(());
            }
            return Err(checkpoint_failure(
                job,
                "prior long job has no successful terminal",
            ));
        }
        Err(checkpoint_failure(
            job,
            "prior long job has no matching durable terminal",
        ))
    }
}

fn pause_mismatch(pause: PauseRequestId, reason: &'static str) -> SessionError {
    SessionError::PauseCheckpointMismatch {
        id: pause.session.0,
        requested_ordinal: pause.requested_ordinal,
        reason,
    }
}

fn long_job_key(agent_key: &str) -> Result<ContentHash, SessionError> {
    bounded_request_digest(
        "idempotency_agent_key_bytes",
        IDEMPOTENCY_AGENT_DOMAIN,
        agent_key,
    )
}

fn resume_key(key_hash: ContentHash, generation: u64) -> ContentHash {
    let mut bytes = [0; HASH_BYTES + size_of::<u64>()];
    bytes[..HASH_BYTES].copy_from_slice(key_hash.as_bytes());
    bytes[HASH_BYTES..].copy_from_slice(&generation.to_le_bytes());
    hash_domain(RESUME_KEY_DOMAIN, &bytes)
}

fn hash_pair(first: ContentHash, second: ContentHash) -> [u8; BINDING_BYTES] {
    let mut bytes = [0; BINDING_BYTES];
    bytes[..HASH_BYTES].copy_from_slice(first.as_bytes());
    bytes[HASH_BYTES..].copy_from_slice(second.as_bytes());
    bytes
}

fn checkpoint_slot(source: ContentHash, pause: PauseRequestId) -> StateSlotId {
    let bytes = hash_pair(source, pause.checkpoint_authority());
    StateSlotId::from_content_hash(hash_domain(STATE_SLOT_DOMAIN, &bytes))
}

fn decode_binding(
    job: &LongJobRequest,
    bytes: &[u8],
) -> Result<(ContentHash, ContentHash), SessionError> {
    let (source, state) = bytes
        .split_first_chunk::<HASH_BYTES>()
        .ok_or_else(|| checkpoint_failure(job, "solver checkpoint source binding is truncated"))?;
    let state = state.try_into().map_err(|_| {
        checkpoint_failure(job, "solver checkpoint state binding has incorrect length")
    })?;
    Ok((ContentHash(*source), ContentHash(state)))
}

fn owner_contract<'a>(
    job: &LongJobRequest,
    owner: &'a impl LongJobCheckpointOwner,
) -> Result<(KnownStateSemantics<'a>, u64), SessionError> {
    let descriptor = owner.resume_descriptor();
    let known = owner.state_semantics();
    if owner.kind() != job.kind()
        || owner.model() != job.model()
        || descriptor.content_hash() != job.model().resume_schema().descriptor_hash()
        || known.state_schema_version != job.model().state_schema_version()
    {
        return Err(checkpoint_failure(
            job,
            format_args!(
                "owner law {} v{} state schema v{} or receipt {} does not match the admitted model",
                known.law_id,
                known.law_version,
                known.state_schema_version,
                descriptor.content_hash()
            ),
        ));
    }
    let ReceiptTransportProfile::CanonicalBytes { maximum_bytes } = descriptor.transport() else {
        return Err(checkpoint_failure(
            job,
            "owner has no canonical state byte transport",
        ));
    };
    Ok((known, maximum_bytes.min(MAX_RUNTIME_STATE_CHECKPOINT_BYTES)))
}

fn checkpoint_failure(job: &LongJobRequest, error: impl std::fmt::Display) -> SessionError {
    SessionError::Submission {
        what: format!(
            "long job {} model {} v{} state schema v{} checkpoint: {error}",
            job.content_hash(),
            job.model().family(),
            job.model().model_version(),
            job.model().state_schema_version()
        ),
    }
}
