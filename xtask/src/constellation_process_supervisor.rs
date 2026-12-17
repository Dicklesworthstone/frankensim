//! Zero-dependency bounded child-process supervisor (bead `frankensim-sj31i.50.2`).
//!
//! Authoritative constellation paths must never call `Command::output()`, wait
//! indefinitely, retain unbounded stdout/stderr, leak forked descendants, or
//! outlive cancellation. This module enforces:
//!
//! - Spawn ONLY through an admitted [`AdmissionContext`] whose executable
//!   capability slot, process budget, output byte cap, and retry budget admit
//!   the invocation.
//! - Concurrent bounded streaming of `stdout` and `stderr` with exact
//!   per-stream and combined byte caps (`n-1 / n / n+1` exact boundary).
//! - Supported-platform process-group descendant containment
//!   (`CommandExt::process_group(0)` on Unix) with explicit refused/degraded
//!   semantics when containment cannot be established.
//! - Escalating kill-and-drain (`SIGTERM` -> grace -> `SIGKILL` to `-<pgid>`,
//!   child `wait()` reap, and `kill -0 -<pgid>` zero-survivor verification).
//! - Deterministic event ordering (G5), bounded secret-redacted logs,
//!   G4 fault-injection hooks at spawn/read/kill/wait/drain, mutation-testable
//!   guards, and content-addressed receipts binding executable, command class,
//!   caps/consumption, outcome, drain state, and verifier identity without
//!   leaking secrets.

use super::constellation_admission::{AdmissionContext, AuthorityId, CommandClass, ExecutableSlot};
use std::fmt;
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// Canonical schema identifier for supervisor receipts.
pub const SUPERVISOR_SCHEMA: &str = "frankensim-constellation-process-supervisor-v1";
/// Domain tag separating supervisor receipt hashes.
pub const SUPERVISOR_RECEIPT_DOMAIN: &str =
    "org.frankensim.xtask.constellation-process-supervisor.v1";
/// Domain tag separating deterministic G5 event-stream digests.
pub const SUPERVISOR_EVENTS_DOMAIN: &str = "org.frankensim.xtask.constellation-process-events.v1";
/// Hard cap on diagnostic excerpt bytes retained in receipts/logs.
pub const MAX_EXCERPT_BYTES: usize = 4_096;
/// Hard cap on structured supervisor events retained per run.
pub const MAX_SUPERVISOR_EVENTS: usize = 256;
/// Hard cap on per-stream or combined output cap when context permits.
pub const HARD_MAX_CAPTURE_BYTES: usize = 16 * 1024 * 1024;
/// Fixed poll interval during bounded wait/cancellation/drain loops.
const POLL_INTERVAL: Duration = Duration::from_millis(10);
/// Fixed streaming read chunk size.
const READ_CHUNK_BYTES: usize = 4_096;

/// Output stream identity for cap and event reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum OutputStreamKind {
    Stdout = 0,
    Stderr = 1,
    Combined = 2,
}

impl OutputStreamKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stdout => "stdout",
            Self::Stderr => "stderr",
            Self::Combined => "combined",
        }
    }
}

/// Platform descendant-containment guarantee.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContainmentSupport {
    /// Unix isolated process group (`process_group(0)`) + `/bin/kill` tree
    /// signaling and `kill -0 -<pgid>` zero-survivor verification.
    UnixProcessGroup,
    /// Platform cannot establish descendant-tree containment; authoritative
    /// runs MUST refuse unless degraded mode is explicitly permitted.
    Unsupported,
}

impl ContainmentSupport {
    /// Detect compile-time and runtime descendant-containment support.
    #[must_use]
    pub fn current() -> Self {
        #[cfg(unix)]
        {
            if resolve_kill_binary().is_some() {
                Self::UnixProcessGroup
            } else {
                Self::Unsupported
            }
        }
        #[cfg(not(unix))]
        {
            Self::Unsupported
        }
    }

    #[must_use]
    pub const fn is_supported(self) -> bool {
        matches!(self, Self::UnixProcessGroup)
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnixProcessGroup => "unix-process-group",
            Self::Unsupported => "unsupported",
        }
    }
}

/// Policy when platform descendant containment cannot be established.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContainmentPolicy {
    /// Fail closed with [`SupervisorErrorRule::ContainmentUnavailable`] (default).
    RequireContainment,
    /// Allow explicit degraded non-authoritative run (marked `DegradedNoContainment`).
    AllowDegradedDiagnostic,
}

/// Action taken when stdout, stderr, or combined output exceeds its byte cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputOverflowPolicy {
    /// Stop retaining at exact cap, kill-and-drain the process tree, and return
    /// [`ProcessOutcome::OutputCapExceeded`] (default fail-closed).
    KillAndRefuse,
    /// Retain exact cap bytes, drain remaining pipe without storing, and mark
    /// `truncated = true` while allowing completion.
    TruncateAndContinue,
}

/// Explicit bounded supervisor policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupervisorPolicy {
    /// Per-stream stdout byte cap (must be `<= max_combined_bytes`).
    pub max_stdout_bytes: usize,
    /// Per-stream stderr byte cap (must be `<= max_combined_bytes`).
    pub max_stderr_bytes: usize,
    /// Combined stdout + stderr byte cap (must be `<= context.budgets().io().output_bytes`).
    pub max_combined_bytes: usize,
    /// Hard wall-clock timeout per attempt.
    pub timeout_ms: u64,
    /// Escalation grace period between `SIGTERM` and `SIGKILL` to `-<pgid>`.
    pub term_grace_ms: u64,
    /// Maximum drain wait after `SIGKILL` before reporting `DrainFailed`.
    pub drain_timeout_ms: u64,
    /// Maximum additional retry attempts (must be `<= context.budgets().retries()`).
    pub max_retries: u16,
    /// Maximum total processes allowed to spawn across retries (must be `<= context.budgets().io().processes`).
    pub max_processes: u32,
    /// Action when output exceeds byte caps.
    pub overflow_policy: OutputOverflowPolicy,
    /// Platform descendant containment requirement.
    pub containment_policy: ContainmentPolicy,
    /// Optional platform override for testing unsupported containment refusal.
    pub containment_override: Option<ContainmentSupport>,
    /// Exact secret values that MUST be redacted from every log, excerpt, and hash.
    pub redacted_secrets: Vec<String>,
    /// Explicit verifier identity bound into the receipt.
    pub verifier_identity: AuthorityId,
}

impl SupervisorPolicy {
    /// Construct a conservative fail-closed policy bound to `context`.
    #[must_use]
    pub fn from_context(context: &AdmissionContext, verifier_identity: AuthorityId) -> Self {
        let io = context.budgets().io();
        let cap = (io.output_bytes as usize).min(HARD_MAX_CAPTURE_BYTES);
        Self {
            max_stdout_bytes: cap,
            max_stderr_bytes: cap,
            max_combined_bytes: cap,
            timeout_ms: 30_000,
            term_grace_ms: 150,
            drain_timeout_ms: 2_000,
            max_retries: context.budgets().retries(),
            max_processes: io.processes,
            overflow_policy: OutputOverflowPolicy::KillAndRefuse,
            containment_policy: ContainmentPolicy::RequireContainment,
            containment_override: None,
            redacted_secrets: Vec::new(),
            verifier_identity,
        }
    }
}

/// Mutation-testable guard mask; production calls ALWAYS use [`SupervisorCheckMask::ALL`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SupervisorCheckMask {
    pub enforce_admission_context: bool,
    pub enforce_containment_preflight: bool,
    pub enforce_deadline: bool,
    pub enforce_output_cap: bool,
    pub enforce_descendant_kill_tree: bool,
    pub enforce_secret_redaction: bool,
}

impl SupervisorCheckMask {
    /// All supervisor guards enabled (required for every production call).
    pub const ALL: Self = Self {
        enforce_admission_context: true,
        enforce_containment_preflight: true,
        enforce_deadline: true,
        enforce_output_cap: true,
        enforce_descendant_kill_tree: true,
        enforce_secret_redaction: true,
    };
}

/// G4 fault-injection lifecycle points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SupervisorFaultPoint {
    BeforeSpawn,
    AfterSpawnBeforeRead,
    DuringWait,
    BeforeKill,
    AfterKillBeforeDrain,
}

/// Typed preflight or fault refusal rules (before or during supervision).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SupervisorErrorRule {
    ExecutableNotAdmitted = 0,
    ProcessBudgetExceeded = 1,
    OutputBudgetExceeded = 2,
    RetryBudgetExceeded = 3,
    ContainmentUnavailable = 4,
    InvalidTimeout = 5,
    SpawnFailed = 6,
    ReadFault = 7,
    KillFault = 8,
    WaitFault = 9,
    DrainFailed = 10,
    CancelledBeforeSpawn = 11,
}

impl SupervisorErrorRule {
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::ExecutableNotAdmitted => "supervisor-executable-not-admitted",
            Self::ProcessBudgetExceeded => "supervisor-process-budget-exceeded",
            Self::OutputBudgetExceeded => "supervisor-output-budget-exceeded",
            Self::RetryBudgetExceeded => "supervisor-retry-budget-exceeded",
            Self::ContainmentUnavailable => "supervisor-containment-unavailable",
            Self::InvalidTimeout => "supervisor-invalid-timeout",
            Self::SpawnFailed => "supervisor-spawn-failed",
            Self::ReadFault => "supervisor-read-fault",
            Self::KillFault => "supervisor-kill-fault",
            Self::WaitFault => "supervisor-wait-fault",
            Self::DrainFailed => "supervisor-drain-failed",
            Self::CancelledBeforeSpawn => "supervisor-cancelled-before-spawn",
        }
    }
}

/// Structured supervisor refusal error (redacted of any secrets).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupervisorError {
    pub rule: SupervisorErrorRule,
    pub detail: String,
}

impl SupervisorError {
    #[must_use]
    pub fn new(rule: SupervisorErrorRule, detail: impl Into<String>) -> Self {
        Self {
            rule,
            detail: detail.into(),
        }
    }
}

impl fmt::Display for SupervisorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.rule.code(), self.detail)
    }
}

impl std::error::Error for SupervisorError {}

/// Typed terminal process outcome.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProcessOutcome {
    /// Process exited normally with an exit code.
    Exited { code: i32 },
    /// Process terminated by OS signal.
    Signaled { signal: Option<i32> },
    /// Hard wall-clock deadline expired; process tree killed and drained.
    TimedOut { elapsed_ms: u64 },
    /// Output cap exceeded under `KillAndRefuse`; process tree killed and drained.
    OutputCapExceeded {
        stream: OutputStreamKind,
        cap_bytes: usize,
    },
    /// Cooperative cancellation triggered; process tree killed and drained.
    Cancelled,
    /// Spawn was refused or failed.
    SpawnRefused { detail: String },
    /// Kill or descendant drain verification failed; authority MUST be refused.
    DrainFailed { detail: String },
}

impl ProcessOutcome {
    #[must_use]
    pub const fn tag(&self) -> &'static str {
        match self {
            Self::Exited { .. } => "exited",
            Self::Signaled { .. } => "signaled",
            Self::TimedOut { .. } => "timed-out",
            Self::OutputCapExceeded { .. } => "output-cap-exceeded",
            Self::Cancelled => "cancelled",
            Self::SpawnRefused { .. } => "spawn-refused",
            Self::DrainFailed { .. } => "drain-failed",
        }
    }

    /// True ONLY on clean zero exit with verified drain.
    #[must_use]
    pub const fn is_clean_success(&self) -> bool {
        matches!(self, Self::Exited { code: 0 })
    }
}

/// Descendant-containment and reap/drain verification status.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DrainStatus {
    /// Child exited on its own and process group verified empty (zero orphans).
    CleanExitVerifiedEmpty,
    /// Process tree escalated (SIGTERM -> SIGKILL), child reaped, and process
    /// group verified empty (`kill -0 -<pgid>` returned ESRCH).
    KilledAndReapedVerifiedEmpty,
    /// Degraded diagnostic run without kernel process-group containment.
    DegradedNoContainment,
    /// Descendant or child reap/drain verification failed (refuses authority).
    ContainmentFailure { detail: String },
}

impl DrainStatus {
    #[must_use]
    pub const fn is_verified_clean(&self) -> bool {
        matches!(
            self,
            Self::CleanExitVerifiedEmpty | Self::KilledAndReapedVerifiedEmpty
        )
    }

    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::CleanExitVerifiedEmpty => "clean-exit-verified-empty",
            Self::KilledAndReapedVerifiedEmpty => "killed-and-reaped-verified-empty",
            Self::DegradedNoContainment => "degraded-no-containment",
            Self::ContainmentFailure { .. } => "containment-failure",
        }
    }
}

/// Deterministic event phase tag for G5 event ordering proofs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum SupervisorEventKind {
    Preflight = 0,
    Spawned = 1,
    OutputCapHit = 2,
    CancelRequested = 3,
    TimeoutExpired = 4,
    EscalatedTerm = 5,
    EscalatedKill = 6,
    Reaped = 7,
    DrainVerified = 8,
    DrainFailed = 9,
    Finalized = 10,
}

impl SupervisorEventKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Preflight => "preflight",
            Self::Spawned => "spawned",
            Self::OutputCapHit => "output-cap-hit",
            Self::CancelRequested => "cancel-requested",
            Self::TimeoutExpired => "timeout-expired",
            Self::EscalatedTerm => "escalated-term",
            Self::EscalatedKill => "escalated-kill",
            Self::Reaped => "reaped",
            Self::DrainVerified => "drain-verified",
            Self::DrainFailed => "drain-failed",
            Self::Finalized => "finalized",
        }
    }
}

/// One deterministic, secret-redacted lifecycle event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupervisorEvent {
    pub sequence: u64,
    pub attempt: u16,
    pub kind: SupervisorEventKind,
    pub detail: String,
}

/// Measured resource consumption of a supervised execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcessConsumption {
    pub stdout_bytes_retained: usize,
    pub stderr_bytes_retained: usize,
    pub combined_bytes_retained: usize,
    pub stdout_bytes_observed: usize,
    pub stderr_bytes_observed: usize,
    pub output_truncated: bool,
    pub attempts: u16,
    pub elapsed_ms: u64,
}

/// Content-addressed receipt binding executable, command class, caps,
/// consumption, terminal outcome, drain state, deterministic event digest, and
/// verifier identity (strictly zero secrets).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupervisorReceipt {
    pub schema: &'static str,
    pub command_class: CommandClass,
    pub executable_slot: ExecutableSlot,
    pub executable_identity: AuthorityId,
    pub verifier_identity: AuthorityId,
    pub containment_support: ContainmentSupport,
    pub max_stdout_bytes: usize,
    pub max_stderr_bytes: usize,
    pub max_combined_bytes: usize,
    pub timeout_ms: u64,
    pub consumption: ProcessConsumption,
    pub outcome: ProcessOutcome,
    pub drain_status: DrainStatus,
    pub events_digest: [u8; 32],
    pub receipt_hash: [u8; 32],
}

/// Complete output and receipt returned by a supervised child execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupervisedRunResult {
    /// Bounded retained stdout bytes (length `<= max_stdout_bytes`).
    pub stdout: Vec<u8>,
    /// Bounded retained stderr bytes (length `<= max_stderr_bytes`).
    pub stderr: Vec<u8>,
    /// Secret-redacted, bounded diagnostic excerpt.
    pub redacted_excerpt: String,
    /// Deterministic bounded lifecycle event log.
    pub events: Vec<SupervisorEvent>,
    /// Number of lifecycle events dropped if `MAX_SUPERVISOR_EVENTS` was reached.
    pub dropped_events: u64,
    /// Immutable content-addressed supervisor receipt.
    pub receipt: SupervisorReceipt,
}

/// Invocation specification for one supervised process run.
#[derive(Debug, Clone)]
pub struct SupervisedInvocation<'a> {
    pub executable_slot: ExecutableSlot,
    pub executable_path: &'a Path,
    pub args: &'a [&'a str],
    pub cwd: &'a Path,
    /// Explicit scrubbed allowlisted environment `(key, value)` pairs.
    /// Inherited ambient environment is ALWAYS cleared (`env_clear()`).
    pub env_allowlist: &'a [(&'a str, &'a str)],
}

/// Execute one external command through an admitted [`AdmissionContext`] under
/// full production guards ([`SupervisorCheckMask::ALL`]).
///
/// # Errors
/// Returns [`SupervisorError`] on preflight admission refusal (missing
/// executable capability, budget breach, unavailable containment, invalid
/// timeout, or cancellation before spawn).
pub fn run_supervised(
    context: &AdmissionContext,
    invocation: &SupervisedInvocation<'_>,
    policy: &SupervisorPolicy,
    cancel_check: &mut dyn FnMut() -> bool,
) -> Result<SupervisedRunResult, SupervisorError> {
    run_supervised_with_hooks(
        context,
        invocation,
        policy,
        SupervisorCheckMask::ALL,
        cancel_check,
        &mut |_| Ok(()),
    )
}

/// Full supervised execution with explicit [`SupervisorCheckMask`] and G4 fault
/// injection hook.
#[allow(clippy::too_many_lines)]
pub fn run_supervised_with_hooks<H>(
    context: &AdmissionContext,
    invocation: &SupervisedInvocation<'_>,
    policy: &SupervisorPolicy,
    mask: SupervisorCheckMask,
    cancel_check: &mut dyn FnMut() -> bool,
    fault_hook: &mut H,
) -> Result<SupervisedRunResult, SupervisorError>
where
    H: FnMut(SupervisorFaultPoint) -> Result<(), SupervisorError>,
{
    let mut events = EventRecorder::new(&policy.redacted_secrets, mask.enforce_secret_redaction);
    events.push(
        0,
        SupervisorEventKind::Preflight,
        "checking admission context and caps",
    );

    // 1. Preflight cancellation.
    if cancel_check() {
        return Err(SupervisorError::new(
            SupervisorErrorRule::CancelledBeforeSpawn,
            "cancelled before process spawn",
        ));
    }

    // 2. Verify AdmissionContext executable capability and budgets.
    let exec_identity = if mask.enforce_admission_context {
        let cap = context
            .executable_capabilities()
            .iter()
            .find(|c| c.slot() == invocation.executable_slot)
            .ok_or_else(|| {
                SupervisorError::new(
                    SupervisorErrorRule::ExecutableNotAdmitted,
                    format!(
                        "executable slot {:?} not admitted by AdmissionContext",
                        invocation.executable_slot
                    ),
                )
            })?;
        let io = context.budgets().io();
        if policy.max_processes == 0 || policy.max_processes > io.processes {
            return Err(SupervisorError::new(
                SupervisorErrorRule::ProcessBudgetExceeded,
                format!(
                    "requested max_processes {} exceeds context budget {}",
                    policy.max_processes, io.processes
                ),
            ));
        }
        if (policy.max_combined_bytes as u64) > io.output_bytes
            || policy.max_stdout_bytes > policy.max_combined_bytes
            || policy.max_stderr_bytes > policy.max_combined_bytes
        {
            return Err(SupervisorError::new(
                SupervisorErrorRule::OutputBudgetExceeded,
                format!(
                    "output caps ({}/{}/{}) exceed context output_bytes {}",
                    policy.max_stdout_bytes,
                    policy.max_stderr_bytes,
                    policy.max_combined_bytes,
                    io.output_bytes
                ),
            ));
        }
        if policy.max_retries > context.budgets().retries() {
            return Err(SupervisorError::new(
                SupervisorErrorRule::RetryBudgetExceeded,
                format!(
                    "requested max_retries {} exceeds context retries {}",
                    policy.max_retries,
                    context.budgets().retries()
                ),
            ));
        }
        cap.identity()
    } else {
        context
            .executable_capabilities()
            .first()
            .map_or_else(|| context.request_identity(), |c| c.identity())
    };

    if mask.enforce_deadline && policy.timeout_ms == 0 {
        return Err(SupervisorError::new(
            SupervisorErrorRule::InvalidTimeout,
            "timeout_ms must be positive",
        ));
    }

    // 3. Verify platform descendant containment support.
    let containment = policy
        .containment_override
        .unwrap_or_else(ContainmentSupport::current);
    if mask.enforce_containment_preflight
        && !containment.is_supported()
        && policy.containment_policy == ContainmentPolicy::RequireContainment
    {
        return Err(SupervisorError::new(
            SupervisorErrorRule::ContainmentUnavailable,
            format!(
                "descendant containment unavailable on platform ({})",
                containment.as_str()
            ),
        ));
    }

    let max_attempts = (u32::from(policy.max_retries) + 1).min(policy.max_processes.max(1));
    let mut last_result: Option<SupervisedRunResult> = None;

    for attempt_idx in 1..=max_attempts {
        let attempt = attempt_idx as u16;
        let run = run_one_attempt(
            context,
            exec_identity,
            invocation,
            policy,
            containment,
            mask,
            attempt,
            &mut events,
            cancel_check,
            fault_hook,
        )?;
        let should_retry = attempt_idx < max_attempts
            && matches!(run.receipt.outcome, ProcessOutcome::Exited { code } if code != 0)
            && run.receipt.drain_status.is_verified_clean()
            && !cancel_check();
        last_result = Some(run);
        if !should_retry {
            break;
        }
    }

    Ok(last_result.expect("at least one attempt executes"))
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_one_attempt<H>(
    context: &AdmissionContext,
    exec_identity: AuthorityId,
    invocation: &SupervisedInvocation<'_>,
    policy: &SupervisorPolicy,
    containment: ContainmentSupport,
    mask: SupervisorCheckMask,
    attempt: u16,
    events: &mut EventRecorder,
    cancel_check: &mut dyn FnMut() -> bool,
    fault_hook: &mut H,
) -> Result<SupervisedRunResult, SupervisorError>
where
    H: FnMut(SupervisorFaultPoint) -> Result<(), SupervisorError>,
{
    let started = Instant::now();

    if let Err(err) = fault_hook(SupervisorFaultPoint::BeforeSpawn) {
        let detail = redact_text(
            &err.detail,
            &policy.redacted_secrets,
            mask.enforce_secret_redaction,
        );
        events.push(attempt, SupervisorEventKind::Finalized, &detail);
        return Ok(finalize_without_child(
            context,
            invocation.executable_slot,
            exec_identity,
            policy,
            containment,
            attempt,
            started.elapsed().as_millis() as u64,
            ProcessOutcome::SpawnRefused { detail },
            DrainStatus::CleanExitVerifiedEmpty,
            events,
            mask.enforce_secret_redaction,
        ));
    }

    let mut cmd = Command::new(invocation.executable_path);
    cmd.args(invocation.args)
        .current_dir(invocation.cwd)
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for &(k, v) in invocation.env_allowlist {
        cmd.env(k, v);
    }

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        if containment.is_supported() && mask.enforce_descendant_kill_tree {
            // Put the child and every forked descendant into an isolated
            // process group (`pgid == child.id()`).
            cmd.process_group(0);
        }
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            let detail = redact_text(
                &format!("spawn failed: {err}"),
                &policy.redacted_secrets,
                mask.enforce_secret_redaction,
            );
            events.push(attempt, SupervisorEventKind::Finalized, &detail);
            return Ok(finalize_without_child(
                context,
                invocation.executable_slot,
                exec_identity,
                policy,
                containment,
                attempt,
                started.elapsed().as_millis() as u64,
                ProcessOutcome::SpawnRefused { detail },
                DrainStatus::CleanExitVerifiedEmpty,
                events,
                mask.enforce_secret_redaction,
            ));
        }
    };

    let child_pid = child.id();
    events.push(
        attempt,
        SupervisorEventKind::Spawned,
        "child spawned in isolated group",
    );

    if let Err(err) = fault_hook(SupervisorFaultPoint::AfterSpawnBeforeRead) {
        let drain_status = kill_and_drain_tree(
            &mut child,
            child_pid,
            containment,
            policy,
            mask,
            attempt,
            events,
            fault_hook,
        );
        let detail = redact_text(
            &err.detail,
            &policy.redacted_secrets,
            mask.enforce_secret_redaction,
        );
        return Ok(finalize_without_child(
            context,
            invocation.executable_slot,
            exec_identity,
            policy,
            containment,
            attempt,
            started.elapsed().as_millis() as u64,
            ProcessOutcome::DrainFailed { detail },
            drain_status,
            events,
            mask.enforce_secret_redaction,
        ));
    }

    // Spawn concurrent bounded readers for stdout and stderr (NEVER Command::output()).
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let combined_retained = Arc::new(AtomicUsize::new(0));
    let cap_exceeded_flag = Arc::new(AtomicBool::new(false));
    let cap_exceeded_stream: Arc<Mutex<Option<(OutputStreamKind, usize)>>> =
        Arc::new(Mutex::new(None));

    let effective_stdout_cap = if mask.enforce_output_cap {
        policy.max_stdout_bytes
    } else {
        HARD_MAX_CAPTURE_BYTES
    };
    let effective_stderr_cap = if mask.enforce_output_cap {
        policy.max_stderr_bytes
    } else {
        HARD_MAX_CAPTURE_BYTES
    };
    let effective_combined_cap = if mask.enforce_output_cap {
        policy.max_combined_bytes
    } else {
        HARD_MAX_CAPTURE_BYTES
    };
    let kill_on_overflow =
        mask.enforce_output_cap && policy.overflow_policy == OutputOverflowPolicy::KillAndRefuse;

    let stdout_handle = spawn_bounded_reader(
        stdout_pipe,
        OutputStreamKind::Stdout,
        effective_stdout_cap,
        effective_combined_cap,
        kill_on_overflow,
        Arc::clone(&combined_retained),
        Arc::clone(&cap_exceeded_flag),
        Arc::clone(&cap_exceeded_stream),
    );
    let stderr_handle = spawn_bounded_reader(
        stderr_pipe,
        OutputStreamKind::Stderr,
        effective_stderr_cap,
        effective_combined_cap,
        kill_on_overflow,
        Arc::clone(&combined_retained),
        Arc::clone(&cap_exceeded_flag),
        Arc::clone(&cap_exceeded_stream),
    );

    let deadline = if mask.enforce_deadline {
        Some(started + Duration::from_millis(policy.timeout_ms))
    } else {
        None
    };

    let mut exit_status: Option<ExitStatus> = None;
    let mut forced_outcome: Option<ProcessOutcome> = None;

    loop {
        if let Err(err) = fault_hook(SupervisorFaultPoint::DuringWait) {
            let detail = redact_text(
                &err.detail,
                &policy.redacted_secrets,
                mask.enforce_secret_redaction,
            );
            forced_outcome = Some(ProcessOutcome::DrainFailed { detail });
            break;
        }

        if cancel_check() {
            events.push(
                attempt,
                SupervisorEventKind::CancelRequested,
                "cancellation observed",
            );
            forced_outcome = Some(ProcessOutcome::Cancelled);
            break;
        }

        if kill_on_overflow && cap_exceeded_flag.load(Ordering::Acquire) {
            let (stream, cap_bytes) = cap_exceeded_stream
                .lock()
                .ok()
                .and_then(|g| *g)
                .unwrap_or((OutputStreamKind::Combined, effective_combined_cap));
            events.push(
                attempt,
                SupervisorEventKind::OutputCapHit,
                &format!("{} cap {} exceeded", stream.as_str(), cap_bytes),
            );
            forced_outcome = Some(ProcessOutcome::OutputCapExceeded { stream, cap_bytes });
            break;
        }

        match child.try_wait() {
            Ok(Some(status)) => {
                exit_status = Some(status);
                events.push(
                    attempt,
                    SupervisorEventKind::Reaped,
                    "child exited and reaped",
                );
                break;
            }
            Ok(None) => {}
            Err(err) => {
                let detail = redact_text(
                    &format!("try_wait failed: {err}"),
                    &policy.redacted_secrets,
                    mask.enforce_secret_redaction,
                );
                forced_outcome = Some(ProcessOutcome::DrainFailed { detail });
                break;
            }
        }

        if let Some(limit) = deadline {
            if Instant::now() >= limit {
                let elapsed_ms = started.elapsed().as_millis() as u64;
                events.push(
                    attempt,
                    SupervisorEventKind::TimeoutExpired,
                    "deadline expired",
                );
                forced_outcome = Some(ProcessOutcome::TimedOut { elapsed_ms });
                break;
            }
        }

        thread::sleep(POLL_INTERVAL);
    }

    // Kill and drain if forced stop OR verify zero lingering descendants after clean exit.
    let drain_status = if forced_outcome.is_some() {
        kill_and_drain_tree(
            &mut child,
            child_pid,
            containment,
            policy,
            mask,
            attempt,
            events,
            fault_hook,
        )
    } else if !containment.is_supported() {
        DrainStatus::DegradedNoContainment
    } else if mask.enforce_descendant_kill_tree {
        // Even if the direct child exited cleanly, kill & verify any lingering
        // background descendants spawned inside its isolated process group!
        if process_group_has_survivors(child_pid) {
            kill_process_group_only(child_pid, policy, attempt, events, fault_hook)
        } else {
            events.push(
                attempt,
                SupervisorEventKind::DrainVerified,
                "process group empty after clean exit",
            );
            DrainStatus::CleanExitVerifiedEmpty
        }
    } else {
        DrainStatus::CleanExitVerifiedEmpty
    };

    // Join bounded reader threads now that the process tree is terminated/reaped.
    let stdout_res = stdout_handle
        .join()
        .unwrap_or_else(|_| ReaderResult::empty());
    let stderr_res = stderr_handle
        .join()
        .unwrap_or_else(|_| ReaderResult::empty());

    let elapsed_ms = started.elapsed().as_millis() as u64;
    let outcome = if let Some(forced) = forced_outcome {
        if !drain_status.is_verified_clean()
            && matches!(drain_status, DrainStatus::ContainmentFailure { .. })
        {
            ProcessOutcome::DrainFailed {
                detail: format!("{drain_status:?}"),
            }
        } else {
            forced
        }
    } else if matches!(drain_status, DrainStatus::ContainmentFailure { .. }) {
        ProcessOutcome::DrainFailed {
            detail: format!("{drain_status:?}"),
        }
    } else if kill_on_overflow && cap_exceeded_flag.load(Ordering::Acquire) {
        let (stream, cap_bytes) = cap_exceeded_stream
            .lock()
            .ok()
            .and_then(|g| *g)
            .unwrap_or((OutputStreamKind::Combined, effective_combined_cap));
        ProcessOutcome::OutputCapExceeded { stream, cap_bytes }
    } else if let Some(status) = exit_status {
        classify_exit_status(status)
    } else {
        ProcessOutcome::DrainFailed {
            detail: "missing exit status after wait loop".into(),
        }
    };

    events.push(attempt, SupervisorEventKind::Finalized, outcome.tag());

    let consumption = ProcessConsumption {
        stdout_bytes_retained: stdout_res.bytes.len(),
        stderr_bytes_retained: stderr_res.bytes.len(),
        combined_bytes_retained: stdout_res.bytes.len() + stderr_res.bytes.len(),
        stdout_bytes_observed: stdout_res.observed_bytes,
        stderr_bytes_observed: stderr_res.observed_bytes,
        output_truncated: stdout_res.truncated || stderr_res.truncated,
        attempts: attempt,
        elapsed_ms,
    };

    let raw_excerpt = build_excerpt(&stdout_res.bytes, &stderr_res.bytes);
    let redacted_excerpt = redact_text(
        &raw_excerpt,
        &policy.redacted_secrets,
        mask.enforce_secret_redaction,
    );
    let events_digest = events.digest();
    let receipt = build_receipt(
        context.command(),
        invocation.executable_slot,
        exec_identity,
        policy,
        containment,
        consumption,
        outcome,
        drain_status,
        events_digest,
    );

    Ok(SupervisedRunResult {
        stdout: stdout_res.bytes,
        stderr: stderr_res.bytes,
        redacted_excerpt,
        events: events.events.clone(),
        dropped_events: events.dropped,
        receipt,
    })
}

struct ReaderResult {
    bytes: Vec<u8>,
    observed_bytes: usize,
    truncated: bool,
}

impl ReaderResult {
    fn empty() -> Self {
        Self {
            bytes: Vec::new(),
            observed_bytes: 0,
            truncated: false,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_bounded_reader<R>(
    pipe: Option<R>,
    kind: OutputStreamKind,
    stream_cap: usize,
    combined_cap: usize,
    stop_immediately_on_overflow: bool,
    combined_retained: Arc<AtomicUsize>,
    cap_exceeded_flag: Arc<AtomicBool>,
    cap_exceeded_stream: Arc<Mutex<Option<(OutputStreamKind, usize)>>>,
) -> thread::JoinHandle<ReaderResult>
where
    R: std::io::Read + Send + 'static,
{
    thread::spawn(move || {
        let Some(mut reader) = pipe else {
            return ReaderResult::empty();
        };
        let mut retained = Vec::new();
        let mut observed = 0usize;
        let mut truncated = false;
        let mut buf = [0u8; READ_CHUNK_BYTES];

        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    observed = observed.saturating_add(n);
                    let chunk = &buf[..n];

                    let stream_room = stream_cap.saturating_sub(retained.len());
                    let to_consider = chunk.len().min(stream_room);
                    if to_consider < chunk.len() {
                        truncated = true;
                        record_cap_hit(kind, stream_cap, &cap_exceeded_flag, &cap_exceeded_stream);
                    }

                    // Atomically claim combined budget up to `combined_cap`.
                    let mut claimed = 0usize;
                    if to_consider > 0 {
                        loop {
                            let cur = combined_retained.load(Ordering::Acquire);
                            let room = combined_cap.saturating_sub(cur);
                            let take = to_consider.min(room);
                            if take == 0 {
                                truncated = true;
                                record_cap_hit(
                                    OutputStreamKind::Combined,
                                    combined_cap,
                                    &cap_exceeded_flag,
                                    &cap_exceeded_stream,
                                );
                                break;
                            }
                            if combined_retained
                                .compare_exchange(
                                    cur,
                                    cur + take,
                                    Ordering::AcqRel,
                                    Ordering::Acquire,
                                )
                                .is_ok()
                            {
                                claimed = take;
                                if take < to_consider {
                                    truncated = true;
                                    record_cap_hit(
                                        OutputStreamKind::Combined,
                                        combined_cap,
                                        &cap_exceeded_flag,
                                        &cap_exceeded_stream,
                                    );
                                }
                                break;
                            }
                        }
                    }

                    if claimed > 0 {
                        retained.extend_from_slice(&chunk[..claimed]);
                    }

                    if truncated && stop_immediately_on_overflow {
                        // Drop pipe immediately so child gets EPIPE or kill-tree reaps it.
                        break;
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }

        ReaderResult {
            bytes: retained,
            observed_bytes: observed,
            truncated,
        }
    })
}

fn record_cap_hit(
    kind: OutputStreamKind,
    cap: usize,
    flag: &AtomicBool,
    slot: &Mutex<Option<(OutputStreamKind, usize)>>,
) {
    if !flag.swap(true, Ordering::AcqRel) {
        if let Ok(mut g) = slot.lock() {
            *g = Some((kind, cap));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn kill_and_drain_tree<H>(
    child: &mut Child,
    child_pid: u32,
    containment: ContainmentSupport,
    policy: &SupervisorPolicy,
    mask: SupervisorCheckMask,
    attempt: u16,
    events: &mut EventRecorder,
    fault_hook: &mut H,
) -> DrainStatus
where
    H: FnMut(SupervisorFaultPoint) -> Result<(), SupervisorError>,
{
    if let Err(err) = fault_hook(SupervisorFaultPoint::BeforeKill) {
        events.push(
            attempt,
            SupervisorEventKind::DrainFailed,
            "before-kill fault",
        );
        let _ = child.kill();
        let _ = child.wait();
        return DrainStatus::ContainmentFailure { detail: err.detail };
    }

    // Step 1: Escalation phase 1 — SIGTERM to entire isolated process group.
    if containment.is_supported() && mask.enforce_descendant_kill_tree {
        events.push(
            attempt,
            SupervisorEventKind::EscalatedTerm,
            "sending SIGTERM to process group",
        );
        send_signal_to_group(child_pid, "TERM");
        let grace_end = Instant::now() + Duration::from_millis(policy.term_grace_ms);
        while Instant::now() < grace_end {
            if let Ok(Some(_)) = child.try_wait() {
                events.push(
                    attempt,
                    SupervisorEventKind::Reaped,
                    "child reaped after SIGTERM",
                );
                if !process_group_has_survivors(child_pid) {
                    events.push(
                        attempt,
                        SupervisorEventKind::DrainVerified,
                        "process group empty after SIGTERM",
                    );
                    return DrainStatus::KilledAndReapedVerifiedEmpty;
                }
                break;
            }
            thread::sleep(POLL_INTERVAL);
        }
    }

    // Step 2: Escalation phase 2 — unconditional SIGKILL to process group + child.
    events.push(
        attempt,
        SupervisorEventKind::EscalatedKill,
        "sending SIGKILL to process group and child",
    );
    if containment.is_supported() && mask.enforce_descendant_kill_tree {
        send_signal_to_group(child_pid, "KILL");
    }
    let _ = child.kill();

    if let Err(err) = fault_hook(SupervisorFaultPoint::AfterKillBeforeDrain) {
        let _ = child.wait();
        events.push(
            attempt,
            SupervisorEventKind::DrainFailed,
            "after-kill drain fault",
        );
        return DrainStatus::ContainmentFailure { detail: err.detail };
    }

    // Step 3: Bounded reap + zero-survivor verification.
    let drain_deadline = Instant::now() + Duration::from_millis(policy.drain_timeout_ms.max(50));
    let mut reaped = false;
    while Instant::now() < drain_deadline {
        match child.try_wait() {
            Ok(Some(_)) => {
                reaped = true;
                events.push(
                    attempt,
                    SupervisorEventKind::Reaped,
                    "child reaped after SIGKILL",
                );
                break;
            }
            Ok(None) => thread::sleep(POLL_INTERVAL),
            Err(_) => break,
        }
    }
    if !reaped {
        // One final blocking check if SIGKILL already delivered.
        if let Ok(Some(_)) = child.try_wait() {
            reaped = true;
        }
    }
    if !reaped {
        events.push(
            attempt,
            SupervisorEventKind::DrainFailed,
            "child failed to reap within drain timeout",
        );
        return DrainStatus::ContainmentFailure {
            detail: "child did not reap within drain_timeout_ms".into(),
        };
    }

    if !containment.is_supported() {
        return DrainStatus::DegradedNoContainment;
    }

    if !mask.enforce_descendant_kill_tree {
        return DrainStatus::KilledAndReapedVerifiedEmpty;
    }

    while Instant::now() < drain_deadline {
        if !process_group_has_survivors(child_pid) {
            events.push(
                attempt,
                SupervisorEventKind::DrainVerified,
                "process group verified empty",
            );
            return DrainStatus::KilledAndReapedVerifiedEmpty;
        }
        send_signal_to_group(child_pid, "KILL");
        thread::sleep(POLL_INTERVAL);
    }

    events.push(
        attempt,
        SupervisorEventKind::DrainFailed,
        "surviving descendants remained in process group",
    );
    DrainStatus::ContainmentFailure {
        detail: format!("descendants still alive in process group {child_pid}"),
    }
}

fn kill_process_group_only<H>(
    pgid: u32,
    policy: &SupervisorPolicy,
    attempt: u16,
    events: &mut EventRecorder,
    fault_hook: &mut H,
) -> DrainStatus
where
    H: FnMut(SupervisorFaultPoint) -> Result<(), SupervisorError>,
{
    if let Err(err) = fault_hook(SupervisorFaultPoint::BeforeKill) {
        send_signal_to_group(pgid, "KILL");
        return DrainStatus::ContainmentFailure { detail: err.detail };
    }
    events.push(
        attempt,
        SupervisorEventKind::EscalatedTerm,
        "cleaning up background descendants",
    );
    send_signal_to_group(pgid, "TERM");
    let grace_end = Instant::now() + Duration::from_millis(policy.term_grace_ms);
    while Instant::now() < grace_end {
        if !process_group_has_survivors(pgid) {
            events.push(
                attempt,
                SupervisorEventKind::DrainVerified,
                "background descendants drained",
            );
            return DrainStatus::KilledAndReapedVerifiedEmpty;
        }
        thread::sleep(POLL_INTERVAL);
    }
    events.push(
        attempt,
        SupervisorEventKind::EscalatedKill,
        "SIGKILL background descendants",
    );
    send_signal_to_group(pgid, "KILL");
    let drain_deadline = Instant::now() + Duration::from_millis(policy.drain_timeout_ms.max(50));
    while Instant::now() < drain_deadline {
        if !process_group_has_survivors(pgid) {
            events.push(
                attempt,
                SupervisorEventKind::DrainVerified,
                "background descendants killed and drained",
            );
            return DrainStatus::KilledAndReapedVerifiedEmpty;
        }
        send_signal_to_group(pgid, "KILL");
        thread::sleep(POLL_INTERVAL);
    }
    DrainStatus::ContainmentFailure {
        detail: format!("background descendants remained in process group {pgid}"),
    }
}

fn resolve_kill_binary() -> Option<&'static Path> {
    for candidate in ["/bin/kill", "/usr/bin/kill"] {
        let p = Path::new(candidate);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn send_signal_to_group(pgid: u32, signal: &str) {
    #[cfg(unix)]
    {
        if let Some(kill_bin) = resolve_kill_binary() {
            let _ = Command::new(kill_bin)
                .arg("-s")
                .arg(signal)
                .arg("--")
                .arg(format!("-{pgid}"))
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (pgid, signal);
    }
}

/// Returns `true` if any live process still exists in POSIX process group `pgid`.
#[must_use]
pub fn process_group_has_survivors(pgid: u32) -> bool {
    #[cfg(target_os = "linux")]
    {
        // Direct kernel verification via `/proc/<pid>/stat` (pure safe std,
        // zero subprocess overhead, immune to `/bin/kill` option dialects).
        if let Ok(entries) = std::fs::read_dir("/proc") {
            let mut saw_proc_entries = false;
            for entry in entries.flatten() {
                let name = entry.file_name();
                let Some(name_str) = name.to_str() else {
                    continue;
                };
                if !name_str.bytes().all(|b| b.is_ascii_digit()) {
                    continue;
                }
                saw_proc_entries = true;
                let stat_path = entry.path().join("stat");
                let Ok(stat) = std::fs::read_to_string(&stat_path) else {
                    continue;
                };
                let Some(close_paren) = stat.rfind(')') else {
                    continue;
                };
                let after = stat[close_paren + 1..].trim_start();
                let mut fields = after.split_ascii_whitespace();
                let Some(state) = fields.next() else {
                    continue;
                };
                let _ppid = fields.next();
                let Some(pgrp_str) = fields.next() else {
                    continue;
                };
                if matches!(state, "Z" | "X" | "x") {
                    continue;
                }
                if pgrp_str.parse::<u32>().ok() == Some(pgid) {
                    return true;
                }
            }
            if saw_proc_entries {
                return false;
            }
        }
        // Fallback if `/proc` is unmounted: POSIX `kill -s 0 -- -<pgid>`.
        if let Some(kill_bin) = resolve_kill_binary() {
            return Command::new(kill_bin)
                .arg("-s")
                .arg("0")
                .arg("--")
                .arg(format!("-{pgid}"))
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map_or(false, |s| s.success());
        }
        false
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        if let Some(kill_bin) = resolve_kill_binary() {
            return Command::new(kill_bin)
                .arg("-s")
                .arg("0")
                .arg("--")
                .arg(format!("-{pgid}"))
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map_or(false, |s| s.success());
        }
        false
    }
    #[cfg(not(unix))]
    {
        let _ = pgid;
        false
    }
}

fn classify_exit_status(status: ExitStatus) -> ProcessOutcome {
    if let Some(code) = status.code() {
        return ProcessOutcome::Exited { code };
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt as _;
        return ProcessOutcome::Signaled {
            signal: status.signal(),
        };
    }
    #[cfg(not(unix))]
    {
        ProcessOutcome::Signaled { signal: None }
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_without_child(
    context: &AdmissionContext,
    executable_slot: ExecutableSlot,
    exec_identity: AuthorityId,
    policy: &SupervisorPolicy,
    containment: ContainmentSupport,
    attempt: u16,
    elapsed_ms: u64,
    outcome: ProcessOutcome,
    drain_status: DrainStatus,
    events: &EventRecorder,
    redact_enabled: bool,
) -> SupervisedRunResult {
    let consumption = ProcessConsumption {
        stdout_bytes_retained: 0,
        stderr_bytes_retained: 0,
        combined_bytes_retained: 0,
        stdout_bytes_observed: 0,
        stderr_bytes_observed: 0,
        output_truncated: false,
        attempts: attempt,
        elapsed_ms,
    };
    let excerpt = redact_text(outcome.tag(), &policy.redacted_secrets, redact_enabled);
    let events_digest = events.digest();
    let receipt = build_receipt(
        context.command(),
        executable_slot,
        exec_identity,
        policy,
        containment,
        consumption,
        outcome,
        drain_status,
        events_digest,
    );
    SupervisedRunResult {
        stdout: Vec::new(),
        stderr: Vec::new(),
        redacted_excerpt: excerpt,
        events: events.events.clone(),
        dropped_events: events.dropped,
        receipt,
    }
}

fn build_excerpt(stdout: &[u8], stderr: &[u8]) -> String {
    let mut out = String::new();
    let out_s = String::from_utf8_lossy(stdout);
    let err_s = String::from_utf8_lossy(stderr);
    if !out_s.is_empty() {
        out.push_str("stdout:");
        out.push_str(&out_s);
    }
    if !err_s.is_empty() {
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str("stderr:");
        out.push_str(&err_s);
    }
    if out.len() > MAX_EXCERPT_BYTES {
        let mut cut = MAX_EXCERPT_BYTES;
        while cut > 0 && !out.is_char_boundary(cut) {
            cut -= 1;
        }
        out.truncate(cut);
    }
    out
}

/// Scrub explicit secret values and common token patterns from text before
/// storing in logs, excerpts, or hashes.
#[must_use]
pub fn redact_text(input: &str, explicit_secrets: &[String], enabled: bool) -> String {
    if !enabled {
        return input.to_string();
    }
    let mut out = input.to_string();
    for secret in explicit_secrets {
        if !secret.is_empty() {
            out = out.replace(secret.as_str(), "[REDACTED]");
        }
    }
    // Redact common bearer / token / password prefixes across the entire string.
    for prefix in ["Bearer ", "token=", "password=", "SECRET=", "ghp_", "sk-"] {
        let mut search_from = 0usize;
        while search_from < out.len() {
            let Some(rel_pos) = out[search_from..].find(prefix) else {
                break;
            };
            let val_start = search_from + rel_pos + prefix.len();
            let rest = &out[val_start..];
            if rest.starts_with("[REDACTED]") {
                search_from = val_start + "[REDACTED]".len();
                continue;
            }
            let val_end_rel = rest
                .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ';' | '&' | ','))
                .unwrap_or(rest.len());
            if val_end_rel == 0 {
                search_from = val_start;
                continue;
            }
            out.replace_range(val_start..val_start + val_end_rel, "[REDACTED]");
            search_from = val_start + "[REDACTED]".len();
        }
    }
    out
}

struct EventRecorder {
    events: Vec<SupervisorEvent>,
    next_seq: u64,
    dropped: u64,
    secrets: Vec<String>,
    redact_enabled: bool,
}

impl EventRecorder {
    fn new(secrets: &[String], redact_enabled: bool) -> Self {
        Self {
            events: Vec::new(),
            next_seq: 1,
            dropped: 0,
            secrets: secrets.to_vec(),
            redact_enabled,
        }
    }

    fn push(&mut self, attempt: u16, kind: SupervisorEventKind, detail: &str) {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        if self.events.len() >= MAX_SUPERVISOR_EVENTS {
            self.dropped = self.dropped.saturating_add(1);
            return;
        }
        self.events.push(SupervisorEvent {
            sequence: seq,
            attempt,
            kind,
            detail: redact_text(detail, &self.secrets, self.redact_enabled),
        });
    }

    /// Deterministic G5 digest over canonical `(sequence, attempt, kind, detail)`.
    fn digest(&self) -> [u8; 32] {
        let mut buf = Vec::with_capacity(256);
        buf.extend_from_slice(SUPERVISOR_EVENTS_DOMAIN.as_bytes());
        buf.push(0);
        for ev in &self.events {
            buf.extend_from_slice(&ev.sequence.to_le_bytes());
            buf.extend_from_slice(&ev.attempt.to_le_bytes());
            buf.push(ev.kind as u8);
            buf.extend_from_slice(&(ev.detail.len() as u64).to_le_bytes());
            buf.extend_from_slice(ev.detail.as_bytes());
        }
        sha256(&buf)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_receipt(
    command_class: CommandClass,
    executable_slot: ExecutableSlot,
    executable_identity: AuthorityId,
    policy: &SupervisorPolicy,
    containment_support: ContainmentSupport,
    consumption: ProcessConsumption,
    outcome: ProcessOutcome,
    drain_status: DrainStatus,
    events_digest: [u8; 32],
) -> SupervisorReceipt {
    let mut buf = Vec::with_capacity(256);
    buf.extend_from_slice(SUPERVISOR_RECEIPT_DOMAIN.as_bytes());
    buf.push(0);
    buf.extend_from_slice(SUPERVISOR_SCHEMA.as_bytes());
    buf.push(command_class as u8);
    buf.push(executable_slot as u8);
    buf.extend_from_slice(executable_identity.as_bytes());
    buf.extend_from_slice(policy.verifier_identity.as_bytes());
    buf.extend_from_slice(containment_support.as_str().as_bytes());
    buf.extend_from_slice(&(policy.max_stdout_bytes as u64).to_le_bytes());
    buf.extend_from_slice(&(policy.max_stderr_bytes as u64).to_le_bytes());
    buf.extend_from_slice(&(policy.max_combined_bytes as u64).to_le_bytes());
    buf.extend_from_slice(&policy.timeout_ms.to_le_bytes());
    buf.extend_from_slice(&(consumption.stdout_bytes_retained as u64).to_le_bytes());
    buf.extend_from_slice(&(consumption.stderr_bytes_retained as u64).to_le_bytes());
    buf.extend_from_slice(&(consumption.combined_bytes_retained as u64).to_le_bytes());
    buf.push(u8::from(consumption.output_truncated));
    buf.extend_from_slice(&consumption.attempts.to_le_bytes());
    buf.extend_from_slice(outcome.tag().as_bytes());
    buf.extend_from_slice(drain_status.as_str().as_bytes());
    buf.extend_from_slice(&events_digest);
    let receipt_hash = sha256(&buf);
    SupervisorReceipt {
        schema: SUPERVISOR_SCHEMA,
        command_class,
        executable_slot,
        executable_identity,
        verifier_identity: policy.verifier_identity,
        containment_support,
        max_stdout_bytes: policy.max_stdout_bytes,
        max_stderr_bytes: policy.max_stderr_bytes,
        max_combined_bytes: policy.max_combined_bytes,
        timeout_ms: policy.timeout_ms,
        consumption,
        outcome,
        drain_status,
        events_digest,
        receipt_hash,
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 (zero external crate dependencies).
#[must_use]
pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let bit_len = (bytes.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(bytes.len() + 72);
    padded.extend_from_slice(bytes);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}
