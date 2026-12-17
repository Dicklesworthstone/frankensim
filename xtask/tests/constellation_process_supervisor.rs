//! Real no-mock G0/G4/G5/mutation tests for the zero-dependency constellation
//! process supervisor (bead `frankensim-sj31i.50.2`).

#[allow(dead_code)]
#[path = "../src/constellation_admission.rs"]
mod constellation_admission;
#[allow(dead_code)]
#[path = "../src/constellation_process_supervisor.rs"]
mod constellation_process_supervisor;

use constellation_admission::{
    AdmissionBudgets, AdmissionContext, AdmissionContextSpec, AuthorityId, CommandClass,
    ComputeBudget, CxBinding, DeadlineBudget, ExecutableCapability, ExecutableSlot, FetchAuthority,
    IoBudget, NetworkBudget, PathCapability, PathSlot, PublicationAuthority, TrustAnchorState,
};
use constellation_process_supervisor::{
    ContainmentPolicy, ContainmentSupport, DrainStatus, OutputOverflowPolicy, OutputStreamKind,
    ProcessOutcome, SUPERVISOR_SCHEMA, SupervisedInvocation, SupervisorCheckMask, SupervisorError,
    SupervisorErrorRule, SupervisorEventKind, SupervisorFaultPoint, SupervisorPolicy,
    run_supervised, run_supervised_with_hooks,
};

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("fs_sup_{tag}_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("mkdir temp");
        Self { path: p }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn id(byte: u8) -> AuthorityId {
    AuthorityId::try_from_bytes([byte; 32]).expect("nonzero authority id")
}

fn shell_context(processes: u32, output_bytes: u64, retries: u16) -> AdmissionContext {
    let budgets = AdmissionBudgets::new(
        DeadlineBudget::new(id(4), 1_000),
        ComputeBudget {
            work_units: 100,
            memory_bytes: 1_000_000,
        },
        IoBudget {
            processes,
            files: 32,
            output_bytes,
        },
        NetworkBudget {
            requests: 0,
            bytes: 0,
        },
        retries,
    );
    AdmissionContext::try_new(AdmissionContextSpec {
        request_identity: id(1),
        command: CommandClass::ShellVerifyOnly,
        fetch: FetchAuthority::Offline,
        publication: PublicationAuthority::Prohibited,
        cx: CxBinding::try_new(id(2), id(3), id(4), 16).expect("cx"),
        budgets,
        trust_anchor: TrustAnchorState::Anchored {
            identity: id(40),
            generation: 1,
        },
        path_capabilities: &[
            PathCapability::new(PathSlot::WorkspaceRoot, id(10)),
            PathCapability::new(PathSlot::ConstellationLock, id(11)),
        ],
        executable_capabilities: &[
            ExecutableCapability::new(ExecutableSlot::Git, id(20)),
            ExecutableCapability::new(ExecutableSlot::Shell, id(21)),
        ],
    })
    .expect("valid shell context")
}

fn sh_path() -> &'static Path {
    Path::new("/bin/sh")
}

fn clean_env() -> &'static [(&'static str, &'static str)] {
    &[("PATH", "/usr/bin:/bin"), ("LC_ALL", "C")]
}

fn never_cancel() -> bool {
    false
}

#[cfg(unix)]
#[test]
fn admission_context_budgets_and_containment_preflight_enforced() {
    let tmp = TempDir::new("preflight");
    let ctx = shell_context(2, 64, 1);
    let mut cancel = never_cancel;

    // 1. Unadmitted executable slot (Dsr not in ShellVerifyOnly) refused
    let policy = SupervisorPolicy::from_context(&ctx, id(99));
    let inv_bad_slot = SupervisedInvocation {
        executable_slot: ExecutableSlot::Dsr,
        executable_path: sh_path(),
        args: &["-c", "echo hi"],
        cwd: &tmp.path,
        env_allowlist: clean_env(),
    };
    let err = run_supervised(&ctx, &inv_bad_slot, &policy, &mut cancel)
        .expect_err("unadmitted slot must refuse");
    assert_eq!(err.rule, SupervisorErrorRule::ExecutableNotAdmitted);

    // 2. Output cap exceeding AdmissionContext output_bytes refused
    let mut over_out = SupervisorPolicy::from_context(&ctx, id(99));
    over_out.max_combined_bytes = 65;
    over_out.max_stdout_bytes = 65;
    let inv = SupervisedInvocation {
        executable_slot: ExecutableSlot::Shell,
        executable_path: sh_path(),
        args: &["-c", "echo hi"],
        cwd: &tmp.path,
        env_allowlist: clean_env(),
    };
    let err = run_supervised(&ctx, &inv, &over_out, &mut cancel)
        .expect_err("output cap > context budget refused");
    assert_eq!(err.rule, SupervisorErrorRule::OutputBudgetExceeded);

    // 3. Process budget exceeding context refused
    let mut over_proc = SupervisorPolicy::from_context(&ctx, id(99));
    over_proc.max_processes = 3;
    let err = run_supervised(&ctx, &inv, &over_proc, &mut cancel)
        .expect_err("max_processes > context budget refused");
    assert_eq!(err.rule, SupervisorErrorRule::ProcessBudgetExceeded);

    // 4. Retry budget exceeding context refused
    let mut over_retry = SupervisorPolicy::from_context(&ctx, id(99));
    over_retry.max_retries = 2;
    let err = run_supervised(&ctx, &inv, &over_retry, &mut cancel)
        .expect_err("max_retries > context budget refused");
    assert_eq!(err.rule, SupervisorErrorRule::RetryBudgetExceeded);

    // 5. Unsupported containment refused under RequireContainment, allowed under AllowDegradedDiagnostic
    let mut no_cont = SupervisorPolicy::from_context(&ctx, id(99));
    no_cont.containment_override = Some(ContainmentSupport::Unsupported);
    let err = run_supervised(&ctx, &inv, &no_cont, &mut cancel)
        .expect_err("unsupported containment must refuse");
    assert_eq!(err.rule, SupervisorErrorRule::ContainmentUnavailable);

    no_cont.containment_policy = ContainmentPolicy::AllowDegradedDiagnostic;
    let degraded = run_supervised(&ctx, &inv, &no_cont, &mut cancel)
        .expect("explicit degraded diagnostic mode runs");
    assert_eq!(
        degraded.receipt.drain_status,
        DrainStatus::DegradedNoContainment
    );
}

#[cfg(unix)]
#[test]
fn output_caps_exact_n_minus_1_n_and_n_plus_1_and_flood() {
    let tmp = TempDir::new("caps");
    let ctx = shell_context(4, 1_024, 0);
    let mut cancel = never_cancel;

    // Exact cap N = 10 bytes: test N-1 (9), N (10), and N+1 (11)
    let mut policy = SupervisorPolicy::from_context(&ctx, id(99));
    policy.max_stdout_bytes = 10;
    policy.max_stderr_bytes = 10;
    policy.max_combined_bytes = 10;

    // N - 1 = 9 bytes -> clean pass
    let r_n_minus_1 = run_supervised(
        &ctx,
        &SupervisedInvocation {
            executable_slot: ExecutableSlot::Shell,
            executable_path: sh_path(),
            args: &["-c", "printf '123456789'"],
            cwd: &tmp.path,
            env_allowlist: clean_env(),
        },
        &policy,
        &mut cancel,
    )
    .expect("n-1 passes");
    assert_eq!(r_n_minus_1.stdout, b"123456789");
    assert_eq!(r_n_minus_1.receipt.outcome, ProcessOutcome::Exited { code: 0 });
    assert!(!r_n_minus_1.receipt.consumption.output_truncated);

    // N = 10 bytes -> clean pass
    let r_n = run_supervised(
        &ctx,
        &SupervisedInvocation {
            executable_slot: ExecutableSlot::Shell,
            executable_path: sh_path(),
            args: &["-c", "printf '1234567890'"],
            cwd: &tmp.path,
            env_allowlist: clean_env(),
        },
        &policy,
        &mut cancel,
    )
    .expect("exact n passes");
    assert_eq!(r_n.stdout, b"1234567890");
    assert_eq!(r_n.receipt.outcome, ProcessOutcome::Exited { code: 0 });
    assert!(!r_n.receipt.consumption.output_truncated);

    // N + 1 = 11 bytes under KillAndRefuse -> OutputCapExceeded with exact 10 retained
    let r_n_plus_1 = run_supervised(
        &ctx,
        &SupervisedInvocation {
            executable_slot: ExecutableSlot::Shell,
            executable_path: sh_path(),
            args: &["-c", "printf '12345678901'"],
            cwd: &tmp.path,
            env_allowlist: clean_env(),
        },
        &policy,
        &mut cancel,
    )
    .expect("n+1 produces typed refusal outcome");
    assert_eq!(r_n_plus_1.stdout.len(), 10);
    assert!(r_n_plus_1.receipt.consumption.output_truncated);
    assert!(matches!(
        r_n_plus_1.receipt.outcome,
        ProcessOutcome::OutputCapExceeded {
            stream: OutputStreamKind::Stdout | OutputStreamKind::Combined,
            cap_bytes: 10
        }
    ));

    // N + 1 under TruncateAndContinue -> Exited(0), exact 10 retained, truncated=true
    let mut trunc_policy = policy.clone();
    trunc_policy.overflow_policy = OutputOverflowPolicy::TruncateAndContinue;
    let r_trunc = run_supervised(
        &ctx,
        &SupervisedInvocation {
            executable_slot: ExecutableSlot::Shell,
            executable_path: sh_path(),
            args: &["-c", "printf '12345678901'"],
            cwd: &tmp.path,
            env_allowlist: clean_env(),
        },
        &trunc_policy,
        &mut cancel,
    )
    .expect("truncate continues cleanly");
    assert_eq!(r_trunc.stdout, b"1234567890");
    assert!(r_trunc.receipt.consumption.output_truncated);
    assert_eq!(r_trunc.receipt.outcome, ProcessOutcome::Exited { code: 0 });

    // Real unbounded output flood killed & bounded cleanly
    let mut flood_policy = SupervisorPolicy::from_context(&ctx, id(99));
    flood_policy.max_stdout_bytes = 512;
    flood_policy.max_stderr_bytes = 512;
    flood_policy.max_combined_bytes = 512;
    flood_policy.timeout_ms = 5_000;
    let r_flood = run_supervised(
        &ctx,
        &SupervisedInvocation {
            executable_slot: ExecutableSlot::Shell,
            executable_path: sh_path(),
            args: &[
                "-c",
                "while :; do printf 'AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA'; done",
            ],
            cwd: &tmp.path,
            env_allowlist: clean_env(),
        },
        &flood_policy,
        &mut cancel,
    )
    .expect("flood terminates bounded");
    assert!(r_flood.stdout.len() <= 512);
    assert!(r_flood.receipt.consumption.output_truncated);
    assert!(matches!(
        r_flood.receipt.outcome,
        ProcessOutcome::OutputCapExceeded { .. }
    ));
    assert!(r_flood.receipt.drain_status.is_verified_clean());
}

#[cfg(unix)]
#[test]
fn hangs_ignored_sigterm_and_forked_descendants_are_killed_and_reaped() {
    let tmp = TempDir::new("killtree");
    let ctx = shell_context(4, 4_096, 0);
    let mut cancel = never_cancel;

    // 1. Child ignores SIGTERM and forks a sleeping grandchild; both MUST die!
    let pid_file = tmp.path.join("grandchild.pid");
    let script = format!(
        "trap '' TERM; sleep 60 & echo $! > '{}'; sleep 60",
        pid_file.display()
    );
    let mut policy = SupervisorPolicy::from_context(&ctx, id(99));
    policy.timeout_ms = 250;
    policy.term_grace_ms = 100;
    policy.drain_timeout_ms = 2_000;

    let res = run_supervised(
        &ctx,
        &SupervisedInvocation {
            executable_slot: ExecutableSlot::Shell,
            executable_path: sh_path(),
            args: &["-c", &script],
            cwd: &tmp.path,
            env_allowlist: clean_env(),
        },
        &policy,
        &mut cancel,
    )
    .expect("hang with ignored SIGTERM & forked descendant terminates");

    assert!(matches!(res.receipt.outcome, ProcessOutcome::TimedOut { .. }));
    assert_eq!(
        res.receipt.drain_status,
        DrainStatus::KilledAndReapedVerifiedEmpty
    );
    // Verify escalation path included both SIGTERM and SIGKILL.
    assert!(res.events.iter().any(|e| e.kind == SupervisorEventKind::EscalatedTerm));
    assert!(res.events.iter().any(|e| e.kind == SupervisorEventKind::EscalatedKill));

    // Confirm the forked grandchild PID itself is truly dead (kill -0 fails!).
    if let Ok(pid_txt) = fs::read_to_string(&pid_file) {
        let gpid = pid_txt.trim();
        if !gpid.is_empty() {
            let alive = Command::new("/bin/kill")
                .arg("-0")
                .arg(gpid)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map_or(false, |s| s.success());
            assert!(!alive, "forked grandchild PID {gpid} must NOT outlive supervisor drain");
        }
    }
}

#[cfg(unix)]
#[test]
fn cancellation_race_kills_and_drains_cleanly() {
    let tmp = TempDir::new("cancel");
    let ctx = shell_context(2, 4_096, 0);
    let mut policy = SupervisorPolicy::from_context(&ctx, id(99));
    policy.timeout_ms = 10_000;
    policy.term_grace_ms = 80;

    let flag = Arc::new(AtomicBool::new(false));
    let flag_bg = Arc::clone(&flag);
    let canceller = thread::spawn(move || {
        thread::sleep(Duration::from_millis(100));
        flag_bg.store(true, Ordering::Release);
    });

    let mut cancel = || flag.load(Ordering::Acquire);
    let res = run_supervised(
        &ctx,
        &SupervisedInvocation {
            executable_slot: ExecutableSlot::Shell,
            executable_path: sh_path(),
            args: &["-c", "sleep 30"],
            cwd: &tmp.path,
            env_allowlist: clean_env(),
        },
        &policy,
        &mut cancel,
    )
    .expect("cancelled process drains cleanly");
    canceller.join().expect("join canceller");

    assert_eq!(res.receipt.outcome, ProcessOutcome::Cancelled);
    assert_eq!(
        res.receipt.drain_status,
        DrainStatus::KilledAndReapedVerifiedEmpty
    );
    assert!(res.receipt.consumption.elapsed_ms < 4_000);
}

#[cfg(unix)]
#[test]
fn malformed_binary_output_secret_redaction_and_retries() {
    let tmp = TempDir::new("redact_retry");
    let ctx = shell_context(3, 4_096, 2);
    let mut cancel = never_cancel;

    let mut policy = SupervisorPolicy::from_context(&ctx, id(99));
    policy.redacted_secrets = vec!["SUPER_CUSTOM_SECRET_999".into()];

    // Emit invalid UTF-8 + Bearer + token= + custom secret
    let res = run_supervised(
        &ctx,
        &SupervisedInvocation {
            executable_slot: ExecutableSlot::Shell,
            executable_path: sh_path(),
            args: &[
                "-c",
                "printf '\\377\\376Bearer abc123xyz token=tok987 SUPER_CUSTOM_SECRET_999 Bearer secondsecret\\n'",
            ],
            cwd: &tmp.path,
            env_allowlist: clean_env(),
        },
        &policy,
        &mut cancel,
    )
    .expect("malformed binary output handled cleanly");

    assert_eq!(res.receipt.outcome, ProcessOutcome::Exited { code: 0 });
    assert!(!res.redacted_excerpt.contains("abc123xyz"));
    assert!(!res.redacted_excerpt.contains("tok987"));
    assert!(!res.redacted_excerpt.contains("SUPER_CUSTOM_SECRET_999"));
    assert!(!res.redacted_excerpt.contains("secondsecret"));
    assert!(res.redacted_excerpt.contains("[REDACTED]"));

    // Bounded retries: fail on attempt 1, succeed on attempt 2 using marker file
    let marker = tmp.path.join("tried_once");
    let script = format!(
        "if [ -f '{}' ]; then echo ok; exit 0; else touch '{}'; exit 7; fi",
        marker.display(),
        marker.display()
    );
    let retried = run_supervised(
        &ctx,
        &SupervisedInvocation {
            executable_slot: ExecutableSlot::Shell,
            executable_path: sh_path(),
            args: &["-c", &script],
            cwd: &tmp.path,
            env_allowlist: clean_env(),
        },
        &policy,
        &mut cancel,
    )
    .expect("retry succeeds on attempt 2");
    assert_eq!(retried.receipt.outcome, ProcessOutcome::Exited { code: 0 });
    assert_eq!(retried.receipt.consumption.attempts, 2);
}

#[cfg(unix)]
#[test]
fn g4_fault_injection_and_g5_deterministic_event_ordering() {
    let tmp = TempDir::new("g4_g5");
    let ctx = shell_context(4, 4_096, 0);
    let policy = SupervisorPolicy::from_context(&ctx, id(77));
    let mut cancel = never_cancel;

    let inv = SupervisedInvocation {
        executable_slot: ExecutableSlot::Shell,
        executable_path: sh_path(),
        args: &["-c", "printf deterministic"],
        cwd: &tmp.path,
        env_allowlist: clean_env(),
    };

    // G5 deterministic event ordering & receipt identity across two identical runs
    let r1 = run_supervised(&ctx, &inv, &policy, &mut cancel).expect("run 1");
    let r2 = run_supervised(&ctx, &inv, &policy, &mut cancel).expect("run 2");
    assert_eq!(r1.receipt.schema, SUPERVISOR_SCHEMA);
    assert_eq!(r1.receipt.command_class, CommandClass::ShellVerifyOnly);
    assert_eq!(r1.receipt.executable_slot, ExecutableSlot::Shell);
    assert_eq!(r1.receipt.verifier_identity, id(77));
    assert_eq!(r1.events, r2.events);
    assert_eq!(r1.receipt.events_digest, r2.receipt.events_digest);
    assert_eq!(r1.receipt.receipt_hash, r2.receipt.receipt_hash);

    // G4 fault injection at BeforeSpawn, AfterSpawnBeforeRead, DuringWait, BeforeKill, AfterKillBeforeDrain
    let fault_inv = SupervisedInvocation {
        executable_slot: ExecutableSlot::Shell,
        executable_path: sh_path(),
        args: &["-c", "sleep 2"],
        cwd: &tmp.path,
        env_allowlist: clean_env(),
    };
    let mut fast_policy = policy.clone();
    fast_policy.timeout_ms = 120;
    fast_policy.term_grace_ms = 40;

    for point in [
        SupervisorFaultPoint::BeforeSpawn,
        SupervisorFaultPoint::AfterSpawnBeforeRead,
        SupervisorFaultPoint::DuringWait,
        SupervisorFaultPoint::BeforeKill,
        SupervisorFaultPoint::AfterKillBeforeDrain,
    ] {
        let mut fired = false;
        let out = run_supervised_with_hooks(
            &ctx,
            &fault_inv,
            &fast_policy,
            SupervisorCheckMask::ALL,
            &mut cancel,
            &mut |p| {
                if p == point && !fired {
                    fired = true;
                    return Err(SupervisorError::new(
                        SupervisorErrorRule::DrainFailed,
                        format!("injected G4 fault at {point:?}"),
                    ));
                }
                Ok(())
            },
        )
        .expect("fault yields typed non-success outcome");
        assert!(
            !out.receipt.outcome.is_clean_success(),
            "G4 fault at {point:?} must never report clean success"
        );
    }
}

#[cfg(unix)]
#[test]
fn mutation_tests_kill_every_dropped_supervisor_guard() {
    let tmp = TempDir::new("mutations");
    let ctx = shell_context(2, 64, 0);
    let mut cancel = never_cancel;

    // 1. AdmissionContext guard (unadmitted Dsr slot)
    let policy = SupervisorPolicy::from_context(&ctx, id(88));
    let bad_slot_inv = SupervisedInvocation {
        executable_slot: ExecutableSlot::Dsr,
        executable_path: sh_path(),
        args: &["-c", "printf ok"],
        cwd: &tmp.path,
        env_allowlist: clean_env(),
    };
    assert!(run_supervised(&ctx, &bad_slot_inv, &policy, &mut cancel).is_err());
    let mut m = SupervisorCheckMask::ALL;
    m.enforce_admission_context = false;
    assert!(
        run_supervised_with_hooks(&ctx, &bad_slot_inv, &policy, m, &mut cancel, &mut |_| Ok(()))
            .is_ok()
    );

    // 2. Containment preflight guard
    let mut unsup = policy.clone();
    unsup.containment_override = Some(ContainmentSupport::Unsupported);
    let ok_inv = SupervisedInvocation {
        executable_slot: ExecutableSlot::Shell,
        executable_path: sh_path(),
        args: &["-c", "printf ok"],
        cwd: &tmp.path,
        env_allowlist: clean_env(),
    };
    assert!(run_supervised(&ctx, &ok_inv, &unsup, &mut cancel).is_err());
    let mut m = SupervisorCheckMask::ALL;
    m.enforce_containment_preflight = false;
    assert!(
        run_supervised_with_hooks(&ctx, &ok_inv, &unsup, m, &mut cancel, &mut |_| Ok(())).is_ok()
    );

    // 3. Deadline guard (timeout_ms = 0 = unbounded wait!)
    let mut zero_t = policy.clone();
    zero_t.timeout_ms = 0;
    assert!(run_supervised(&ctx, &ok_inv, &zero_t, &mut cancel).is_err());
    let mut m = SupervisorCheckMask::ALL;
    m.enforce_deadline = false;
    assert!(
        run_supervised_with_hooks(&ctx, &ok_inv, &zero_t, m, &mut cancel, &mut |_| Ok(())).is_ok()
    );

    // 4. Output cap guard (11 bytes under 10-byte cap)
    let mut cap10 = policy.clone();
    cap10.max_stdout_bytes = 10;
    cap10.max_stderr_bytes = 10;
    cap10.max_combined_bytes = 10;
    let eleven_inv = SupervisedInvocation {
        executable_slot: ExecutableSlot::Shell,
        executable_path: sh_path(),
        args: &["-c", "printf '12345678901'"],
        cwd: &tmp.path,
        env_allowlist: clean_env(),
    };
    let refused = run_supervised(&ctx, &eleven_inv, &cap10, &mut cancel).expect("capped run");
    assert!(matches!(
        refused.receipt.outcome,
        ProcessOutcome::OutputCapExceeded { .. }
    ));
    let mut m = SupervisorCheckMask::ALL;
    m.enforce_output_cap = false;
    let leaked =
        run_supervised_with_hooks(&ctx, &eleven_inv, &cap10, m, &mut cancel, &mut |_| Ok(()))
            .expect("mutated uncapped run");
    assert_eq!(leaked.stdout.len(), 11);
    assert_eq!(leaked.receipt.outcome, ProcessOutcome::Exited { code: 0 });

    // 5. Secret redaction guard
    let mut sec_pol = policy.clone();
    sec_pol.redacted_secrets = vec!["TOP_SECRET_VALUE".into()];
    let sec_inv = SupervisedInvocation {
        executable_slot: ExecutableSlot::Shell,
        executable_path: sh_path(),
        args: &["-c", "printf 'TOP_SECRET_VALUE'"],
        cwd: &tmp.path,
        env_allowlist: clean_env(),
    };
    let safe = run_supervised(&ctx, &sec_inv, &sec_pol, &mut cancel).expect("redacted run");
    assert!(!safe.redacted_excerpt.contains("TOP_SECRET_VALUE"));
    let mut m = SupervisorCheckMask::ALL;
    m.enforce_secret_redaction = false;
    let unsafe_run =
        run_supervised_with_hooks(&ctx, &sec_inv, &sec_pol, m, &mut cancel, &mut |_| Ok(()))
            .expect("mutated unredacted run");
    assert!(unsafe_run.redacted_excerpt.contains("TOP_SECRET_VALUE"));
}
