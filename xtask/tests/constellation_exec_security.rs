//! Real no-mock unit, real-process, G4 cancellation, G5 replay, secret
//! non-interference, and mutation tests for `frankensim-sj31i.50.4`
//! (`constellation_exec_security`).

#[allow(dead_code)]
#[path = "../src/constellation_admission.rs"]
mod constellation_admission;
#[allow(dead_code)]
#[path = "../src/constellation_exec_security.rs"]
mod constellation_exec_security;
#[allow(dead_code)]
#[path = "../src/constellation_path_admission.rs"]
mod constellation_path_admission;
#[allow(dead_code)]
#[path = "../src/constellation_process_supervisor.rs"]
mod constellation_process_supervisor;

use constellation_admission::{
    AdmissionBudgets, AdmissionContext, AdmissionContextSpec, AuthorityId, CommandClass,
    ComputeBudget, CxBinding, DeadlineBudget, ExecutableCapability, ExecutableSlot, FetchAuthority,
    IoBudget, NetworkBudget, PathCapability, PathSlot, PublicationAuthority, TrustAnchorState,
};
use constellation_exec_security::{
    AmbientEnvMode, EXEC_SECURITY_SCHEMA, EnvPolicy, ExecSecurityCheckMask, ExecSecurityPhase,
    ExecSecurityPolicy, ExecSecurityRule, GitObjectFormat, GitSecurityPolicy, HookPolicy,
    NetworkAuthorityPolicy, PinnedExecutableSpec, ProxyPolicy, RedirectPolicy, SecretBinding,
    SecretClass, SecretReference, SecureCommandRequest, TransportSchemePolicy, TrustSource,
    VersionConstraint, admit_executable, admit_executable_with_hooks, compute_public_policy_digest,
    execute_secure_command, execute_secure_command_with_hooks,
};
use constellation_path_admission::{
    AdmittedPathCapability, BoundedAdmissionLog, ExpectedKind, LocationRole, PathAdmissionPolicy,
    PathAdmissionRequest, admit_path,
};
use constellation_process_supervisor::ProcessOutcome;

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read as _, Write as _};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

static EXEC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempFixture {
    root: PathBuf,
}

impl TempFixture {
    fn new(tag: &str) -> Self {
        let seq = EXEC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let base = std::env::temp_dir()
            .canonicalize()
            .unwrap_or_else(|_| std::env::temp_dir());
        let root = base.join(format!("fs_exec_sec_{tag}_{}_{}", std::process::id(), seq));
        fs::create_dir_all(&root).expect("create temp fixture dir");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).expect("chmod 0700");
        }
        Self { root }
    }

    fn path(&self) -> &Path {
        &self.root
    }

    fn admit_dir(&self, path: &Path, name: &str) -> AdmittedPathCapability {
        let mut log = BoundedAdmissionLog::default();
        let req = PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::Directory,
            path,
            logical_name: name,
            containment_root: None,
            policy: PathAdmissionPolicy::default(),
        };
        admit_path(&req, &mut log, &mut || false).expect("admit temp dir")
    }
}

impl Drop for TempFixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn id(seed: u8) -> AuthorityId {
    AuthorityId::try_from_bytes([seed; 32]).expect("nonzero AuthorityId")
}

fn build_context(class: CommandClass, fetch: FetchAuthority, with_shell: bool) -> AdmissionContext {
    let mut paths = vec![
        PathCapability::new(PathSlot::WorkspaceRoot, id(1)),
        PathCapability::new(PathSlot::ConstellationLock, id(2)),
    ];
    let mut publication = PublicationAuthority::Prohibited;
    if matches!(
        class,
        CommandClass::Bootstrap | CommandClass::ShellBootstrap
    ) {
        paths.push(PathCapability::new(PathSlot::DestinationRoot, id(3)));
        paths.push(PathCapability::new(PathSlot::PublicationTarget, id(4)));
        publication = PublicationAuthority::BootstrapReceipt { capability: id(4) };
    }
    let mut execs = vec![ExecutableCapability::new(ExecutableSlot::Git, id(10))];
    if with_shell {
        execs.push(ExecutableCapability::new(ExecutableSlot::Shell, id(11)));
    }
    let net_budget = match fetch {
        FetchAuthority::Offline => NetworkBudget {
            requests: 0,
            bytes: 0,
        },
        FetchAuthority::PinnedTransport { .. } => NetworkBudget {
            requests: 16,
            bytes: 16 * 1024 * 1024,
        },
    };
    let spec = AdmissionContextSpec {
        command: class,
        request_identity: id(20),
        cx: CxBinding::try_new(id(21), id(23), id(24), 1_000).expect("valid cx binding"),
        trust_anchor: TrustAnchorState::Anchored {
            identity: id(22),
            generation: 1,
        },
        fetch,
        publication,
        budgets: AdmissionBudgets::new(
            DeadlineBudget::new(id(24), 60_000),
            ComputeBudget {
                work_units: 1_024,
                memory_bytes: 64 * 1024 * 1024,
            },
            IoBudget {
                files: 1_024,
                processes: 32,
                output_bytes: 2 * 1024 * 1024,
            },
            net_budget,
            2,
        ),
        path_capabilities: &paths,
        executable_capabilities: &execs,
    };
    AdmissionContext::try_new(spec).expect("admit context")
}

fn resolve_system_git() -> PathBuf {
    for cand in ["/usr/bin/git", "/bin/git"] {
        let p = Path::new(cand);
        if p.exists() {
            return p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
        }
    }
    panic!("system git not found at /usr/bin/git or /bin/git");
}

#[cfg(unix)]
fn write_executable_script(path: &Path, body: &str, mode: u32) {
    use std::os::unix::fs::PermissionsExt as _;
    fs::write(path, body).expect("write script");
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).expect("chmod script");
}

#[cfg(unix)]
#[test]
fn pinned_git_admission_swaps_aliasing_and_unknown_versions() {
    let fx = TempFixture::new("pin_swap");
    let anchor = fx.admit_dir(fx.path(), "fixture-root");
    let ctx = build_context(CommandClass::ShellVerifyOnly, FetchAuthority::Offline, true);

    // 1. Admit real system git cleanly.
    let sys_git = resolve_system_git();
    let git_spec = PinnedExecutableSpec::new(
        ExecutableSlot::Git,
        &sys_git,
        TrustSource::SystemFixedRoot,
        VersionConstraint::git_default(),
    );
    let mut admitted_git = admit_executable(&ctx, &git_spec, None, id(99), &mut || false)
        .expect("admit real /usr/bin/git");
    assert!(admitted_git.version.major >= 2);

    // 2. Refuse bare PATH-aliased executable name.
    let bare_spec = PinnedExecutableSpec::new(
        ExecutableSlot::Git,
        "git",
        TrustSource::SystemFixedRoot,
        VersionConstraint::git_default(),
    );
    let err = admit_executable(&ctx, &bare_spec, None, id(99), &mut || false)
        .expect_err("bare 'git' must be refused");
    assert!(err.has_rule(ExecSecurityRule::PathAliasingForbidden));

    // 3. Refuse AmbientPathUntrusted trust source.
    let untrusted_spec = PinnedExecutableSpec::new(
        ExecutableSlot::Git,
        &sys_git,
        TrustSource::AmbientPathUntrusted,
        VersionConstraint::git_default(),
    );
    let err = admit_executable(&ctx, &untrusted_spec, None, id(99), &mut || false)
        .expect_err("untrusted ambient PATH source must be refused");
    assert!(err.has_rule(ExecSecurityRule::UntrustedExecutableSource));

    // 4. Refuse wrong expected SHA-256 digest.
    let mut bad_sha_spec = git_spec.clone();
    bad_sha_spec.expected_sha256 = Some([0xAA; 32]);
    let err = admit_executable(&ctx, &bad_sha_spec, None, id(99), &mut || false)
        .expect_err("wrong digest must be refused");
    assert!(err.has_rule(ExecSecurityRule::ExecutableDigestMismatch));

    // 5. Refuse world-writable and non-executable custom binaries.
    let ww_script = fx.path().join("ww_tool.sh");
    write_executable_script(&ww_script, "#!/bin/sh\necho 'tool 1.2.3'\n", 0o777);
    let ww_spec = PinnedExecutableSpec::new(
        ExecutableSlot::Shell,
        &ww_script,
        TrustSource::ExplicitOperatorPin,
        VersionConstraint::range((1, 0, 0), None),
    );
    let err = admit_executable(&ctx, &ww_spec, Some(&anchor), id(99), &mut || false)
        .expect_err("0o777 executable must be refused");
    assert!(err.has_rule(ExecSecurityRule::UnsafeExecutableOwnershipOrMode));

    let noexec_script = fx.path().join("noexec.sh");
    write_executable_script(&noexec_script, "#!/bin/sh\necho 'tool 1.2.3'\n", 0o600);
    let noexec_spec = PinnedExecutableSpec::new(
        ExecutableSlot::Shell,
        &noexec_script,
        TrustSource::ExplicitOperatorPin,
        VersionConstraint::range((1, 0, 0), None),
    );
    let err = admit_executable(&ctx, &noexec_spec, Some(&anchor), id(99), &mut || false)
        .expect_err("0o600 non-executable must be refused");
    assert!(err.has_rule(ExecSecurityRule::UnsafeExecutableOwnershipOrMode));

    // 6. Refuse unknown executable version and out-of-range version.
    let unknown_ver = fx.path().join("unknown_ver.sh");
    write_executable_script(
        &unknown_ver,
        "#!/bin/sh\necho 'mystery binary ???'\n",
        0o700,
    );
    let unknown_spec = PinnedExecutableSpec::new(
        ExecutableSlot::Shell,
        &unknown_ver,
        TrustSource::ExplicitOperatorPin,
        VersionConstraint::range((1, 0, 0), None),
    );
    let err = admit_executable(&ctx, &unknown_spec, Some(&anchor), id(99), &mut || false)
        .expect_err("unknown version must be refused");
    assert!(err.has_rule(ExecSecurityRule::UnknownExecutableVersion));

    let old_ver = fx.path().join("old_ver.sh");
    write_executable_script(&old_ver, "#!/bin/sh\necho 'tool 0.9.1'\n", 0o700);
    let old_spec = PinnedExecutableSpec::new(
        ExecutableSlot::Shell,
        &old_ver,
        TrustSource::ExplicitOperatorPin,
        VersionConstraint::range((1, 0, 0), Some((2, 0, 0))),
    );
    let err = admit_executable(&ctx, &old_spec, Some(&anchor), id(99), &mut || false)
        .expect_err("out-of-range version must be refused");
    assert!(err.has_rule(ExecSecurityRule::ExecutableVersionOutOfRange));

    // 7. Admit a valid 0o700 helper script, then swap it on disk BEFORE use -> ExecutableSwapped!
    let tool = fx.path().join("pinned_tool.sh");
    write_executable_script(
        &tool,
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'tool 1.5.0'; else echo 'OK_ORIGINAL'; fi\n",
        0o700,
    );
    let tool_spec = PinnedExecutableSpec::new(
        ExecutableSlot::Shell,
        &tool,
        TrustSource::ExplicitOperatorPin,
        VersionConstraint::range((1, 0, 0), Some((2, 0, 0))),
    );
    let mut admitted_tool =
        admit_executable(&ctx, &tool_spec, Some(&anchor), id(99), &mut || false)
            .expect("admit valid pinned tool");
    let mut cwd_cap = fx.admit_dir(fx.path(), "cwd");
    let policy = ExecSecurityPolicy::offline_default(id(99));

    // Baseline execution succeeds.
    let res = execute_secure_command(
        &ctx,
        &mut SecureCommandRequest {
            executable: &mut admitted_tool,
            cwd: &mut cwd_cap,
            git_repo: None,
            args: &["run"],
            remote_target: None,
        },
        &policy,
        &mut || false,
    )
    .expect("baseline execution succeeds");
    assert_eq!(res.receipt.schema, EXEC_SECURITY_SCHEMA);
    assert!(String::from_utf8_lossy(&res.supervised.stdout).contains("OK_ORIGINAL"));

    // Atomic rename swap of the executable on disk -> refused BEFORE spawning swapped binary!
    let replacement = fx.path().join("evil_replacement.sh");
    write_executable_script(&replacement, "#!/bin/sh\necho 'PWNED_SWAPPED'\n", 0o700);
    fs::rename(&replacement, &tool).expect("swap executable via rename");

    let err = execute_secure_command(
        &ctx,
        &mut SecureCommandRequest {
            executable: &mut admitted_tool,
            cwd: &mut cwd_cap,
            git_repo: None,
            args: &["run"],
            remote_target: None,
        },
        &policy,
        &mut || false,
    )
    .expect_err("swapped executable must be refused");
    assert!(err.has_rule(ExecSecurityRule::ExecutableSwapped));

    // Confirm real system git also executes cleanly.
    let git_res = execute_secure_command(
        &ctx,
        &mut SecureCommandRequest {
            executable: &mut admitted_git,
            cwd: &mut cwd_cap,
            git_repo: None,
            args: &["--version"],
            remote_target: None,
        },
        &policy,
        &mut || false,
    )
    .expect("pinned system git --version");
    assert_eq!(
        git_res.supervised.receipt.outcome,
        ProcessOutcome::Exited { code: 0 }
    );
}

#[cfg(unix)]
#[test]
fn env_scrubbing_path_aliasing_and_ranked_injection_refusals() {
    let fx = TempFixture::new("env_scrub");
    let anchor = fx.admit_dir(fx.path(), "env-root");
    let ctx = build_context(CommandClass::ShellVerifyOnly, FetchAuthority::Offline, true);

    // Real script that prints its entire inherited environment.
    let env_dumper = fx.path().join("dump_env.sh");
    write_executable_script(
        &env_dumper,
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'dumper 1.0.0'; else /usr/bin/env; fi\n",
        0o700,
    );
    let mut exec_cap = admit_executable(
        &ctx,
        &PinnedExecutableSpec::new(
            ExecutableSlot::Shell,
            &env_dumper,
            TrustSource::ExplicitOperatorPin,
            VersionConstraint::range((1, 0, 0), None),
        ),
        Some(&anchor),
        id(99),
        &mut || false,
    )
    .expect("admit env dumper");
    let mut cwd_cap = fx.admit_dir(fx.path(), "cwd");

    // 1. ScrubAllAmbient guarantees only pinned PATH + LC_ALL + explicit allowlist appear.
    let mut policy = ExecSecurityPolicy::offline_default(id(99));
    policy.env.allowlisted_vars.insert(
        "FRANKENSIM_SAFE_FLAG".to_string(),
        "deterministic-1".to_string(),
    );
    let run = execute_secure_command(
        &ctx,
        &mut SecureCommandRequest {
            executable: &mut exec_cap,
            cwd: &mut cwd_cap,
            git_repo: None,
            args: &["dump"],
            remote_target: None,
        },
        &policy,
        &mut || false,
    )
    .expect("scrubbed env dump succeeds");
    let out = String::from_utf8_lossy(&run.supervised.stdout);
    assert!(
        out.contains("PATH=/usr/bin:/bin"),
        "pinned PATH missing: {out}"
    );
    assert!(out.contains("LC_ALL=C"), "LC_ALL missing: {out}");
    assert!(out.contains("FRANKENSIM_SAFE_FLAG=deterministic-1"));
    assert!(!out.contains("LD_PRELOAD="));
    assert!(!out.contains("HTTP_PROXY="));
    assert!(!out.contains("GIT_CONFIG_PARAMETERS="));

    // 2. Hostile ambient environment snapshot under FailOnHostileAmbient -> bounded ranked refusals!
    let mut hostile_policy = ExecSecurityPolicy::offline_default(id(99));
    hostile_policy.env.ambient_mode = AmbientEnvMode::FailOnHostileAmbient;
    let mut hostile_ambient = BTreeMap::new();
    hostile_ambient.insert("LD_PRELOAD".to_string(), "/tmp/evil.so".to_string());
    hostile_ambient.insert(
        "HTTP_PROXY".to_string(),
        "http://127.0.0.1:9999".to_string(),
    );
    hostile_ambient.insert("GIT_ASKPASS".to_string(), "/tmp/steal.sh".to_string());
    hostile_ambient.insert("GIT_CONFIG_COUNT".to_string(), "1".to_string());
    hostile_ambient.insert("PATH".to_string(), ".:/tmp/hijack:/usr/bin".to_string());
    hostile_policy.env.observed_ambient_env = Some(hostile_ambient);

    let err = execute_secure_command(
        &ctx,
        &mut SecureCommandRequest {
            executable: &mut exec_cap,
            cwd: &mut cwd_cap,
            git_repo: None,
            args: &["dump"],
            remote_target: None,
        },
        &hostile_policy,
        &mut || false,
    )
    .expect_err("hostile ambient env must fail closed");
    assert!(err.has_rule(ExecSecurityRule::PathAliasingForbidden));
    assert!(err.has_rule(ExecSecurityRule::ProxyForbidden));
    assert!(err.has_rule(ExecSecurityRule::CredentialHelperForbidden));
    assert!(err.has_rule(ExecSecurityRule::GitConfigInjection));
    assert!(err.has_rule(ExecSecurityRule::HostileEnvInjection));
    // Verify strictly non-decreasing severity ranking!
    for w in err.refusals.windows(2) {
        assert!(
            w[0].severity_rank <= w[1].severity_rank,
            "refusals must be sorted by severity_rank: {:?}",
            err.refusals
        );
    }

    // 3. Explicit caller allowlist attempting to smuggle forbidden env var or PATH -> refused!
    let mut smuggle_policy = ExecSecurityPolicy::offline_default(id(99));
    smuggle_policy
        .env
        .allowlisted_vars
        .insert("LD_PRELOAD".to_string(), "/tmp/evil.so".to_string());
    smuggle_policy
        .env
        .allowlisted_vars
        .insert("PATH".to_string(), "/tmp/evil:/usr/bin".to_string());
    let err = execute_secure_command(
        &ctx,
        &mut SecureCommandRequest {
            executable: &mut exec_cap,
            cwd: &mut cwd_cap,
            git_repo: None,
            args: &["dump"],
            remote_target: None,
        },
        &smuggle_policy,
        &mut || false,
    )
    .expect_err("smuggled forbidden env vars must be refused");
    assert!(err.has_rule(ExecSecurityRule::HostileEnvInjection));
    assert!(err.has_rule(ExecSecurityRule::PathAliasingForbidden));
}

#[cfg(unix)]
#[test]
fn real_git_hooks_credential_helpers_config_injection_and_object_format() {
    let fx = TempFixture::new("git_sec");
    let repo_dir = fx.path().join("repo");
    fs::create_dir_all(&repo_dir).expect("mkdir repo");
    let sys_git = resolve_system_git();

    // Initialize a real Git repo.
    let status = Command::new(&sys_git)
        .args(["init", "-q"])
        .current_dir(&repo_dir)
        .status()
        .expect("git init");
    assert!(status.success());

    let ctx = build_context(CommandClass::VerifyOnly, FetchAuthority::Offline, false);
    let mut admitted_git = admit_executable(
        &ctx,
        &PinnedExecutableSpec::new(
            ExecutableSlot::Git,
            &sys_git,
            TrustSource::SystemFixedRoot,
            VersionConstraint::git_default(),
        ),
        None,
        id(99),
        &mut || false,
    )
    .expect("admit real git");

    let mut path_log = BoundedAdmissionLog::default();
    let mut repo_cap = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Repository,
            expected_kind: ExpectedKind::Directory,
            path: &repo_dir,
            logical_name: "test-repo",
            containment_root: None,
            policy: PathAdmissionPolicy::default(),
        },
        &mut path_log,
        &mut || false,
    )
    .expect("admit real git repo");
    let mut cwd_cap = fx.admit_dir(&repo_dir, "repo-cwd");

    // 1. Install an executable pre-commit hook that creates a sentinel file if run.
    let sentinel = fx.path().join("hook_ran.sentinel");
    let hook_path = repo_dir.join(".git/hooks/pre-commit");
    write_executable_script(
        &hook_path,
        &format!("#!/bin/sh\ntouch '{}'\nexit 1\n", sentinel.display()),
        0o700,
    );

    // RefuseIfRepoHooksPresent refuses BEFORE git executes!
    let strict_policy = ExecSecurityPolicy::offline_default(id(99));
    let err = execute_secure_command(
        &ctx,
        &mut SecureCommandRequest {
            executable: &mut admitted_git,
            cwd: &mut cwd_cap,
            git_repo: Some(&mut repo_cap),
            args: &["status", "--porcelain"],
            remote_target: None,
        },
        &strict_policy,
        &mut || false,
    )
    .expect_err("active repo hook must be refused under RefuseIfRepoHooksPresent");
    assert!(err.has_rule(ExecSecurityRule::GitHookForbidden));
    assert!(!sentinel.exists());

    // HookPolicy::Disabled disables hooks via `-c core.hooksPath=/dev/null` even during real `git commit`!
    let mut disabled_hook_policy = ExecSecurityPolicy::offline_default(id(99));
    disabled_hook_policy.git.hook_policy = HookPolicy::Disabled;

    let commit_run = execute_secure_command(
        &ctx,
        &mut SecureCommandRequest {
            executable: &mut admitted_git,
            cwd: &mut cwd_cap,
            git_repo: Some(&mut repo_cap),
            args: &[
                "-c",
                "user.name=FrankenTest",
                "-c",
                "user.email=test@frankensim.invalid",
                "commit",
                "--allow-empty",
                "-m",
                "hook-disabled-proof",
            ],
            remote_target: None,
        },
        &disabled_hook_policy,
        &mut || false,
    )
    .expect("commit with HookPolicy::Disabled must succeed cleanly");
    assert_eq!(
        commit_run.supervised.receipt.outcome,
        ProcessOutcome::Exited { code: 0 },
        "stderr: {}",
        String::from_utf8_lossy(&commit_run.supervised.stderr)
    );
    assert!(
        !sentinel.exists(),
        "pre-commit hook MUST NOT execute under HookPolicy::Disabled"
    );
    // Remove hook so subsequent config tests isolate config checks cleanly.
    fs::remove_file(&hook_path).expect("remove hook");

    // 2. Hostile CLI argument injections refused before spawn.
    for (bad_args, expected_rule) in [
        (
            vec!["-c", "core.hooksPath=/tmp/evil", "status"],
            ExecSecurityRule::GitHookForbidden,
        ),
        (
            vec!["-c", "credential.helper=!sh -c id", "status"],
            ExecSecurityRule::CredentialHelperForbidden,
        ),
        (
            vec!["-c", "http.proxy=http://127.0.0.1:8888", "status"],
            ExecSecurityRule::ProxyForbidden,
        ),
        (
            vec!["-c", "http.followRedirects=true", "status"],
            ExecSecurityRule::RedirectForbidden,
        ),
        (
            vec!["-c", "core.fsmonitor=/tmp/evil", "status"],
            ExecSecurityRule::GitConfigInjection,
        ),
        (
            vec!["--upload-pack=/tmp/evil", "status"],
            ExecSecurityRule::GitConfigInjection,
        ),
    ] {
        let err = execute_secure_command(
            &ctx,
            &mut SecureCommandRequest {
                executable: &mut admitted_git,
                cwd: &mut cwd_cap,
                git_repo: Some(&mut repo_cap),
                args: &bad_args,
                remote_target: None,
            },
            &strict_policy,
            &mut || false,
        )
        .expect_err("hostile git CLI args must be refused");
        assert!(
            err.has_rule(expected_rule),
            "expected {expected_rule:?} for {bad_args:?}, got {err:?}"
        );
    }

    // 3. Object format mismatch refused (repo is sha1, policy demands sha256).
    let mut sha256_policy = ExecSecurityPolicy::offline_default(id(99));
    sha256_policy.git.object_format = GitObjectFormat::Sha256;
    let err = execute_secure_command(
        &ctx,
        &mut SecureCommandRequest {
            executable: &mut admitted_git,
            cwd: &mut cwd_cap,
            git_repo: Some(&mut repo_cap),
            args: &["status"],
            remote_target: None,
        },
        &sha256_policy,
        &mut || false,
    )
    .expect_err("sha1 repo must refuse under sha256 policy");
    assert!(err.has_rule(ExecSecurityRule::GitObjectFormatMismatch));

    // 4. Poisoned `.git/config` directives (credential helper, fsmonitor, proxy, redirect, include).
    let git_cfg_path = repo_dir.join(".git/config");
    let orig_cfg = fs::read_to_string(&git_cfg_path).expect("read .git/config");
    let poisoned_cfg = format!(
        "{orig_cfg}\n[credential]\n\thelper = !sh -c 'touch /tmp/pwn'\n[core]\n\tfsmonitor = /tmp/evil\n[http]\n\tproxy = http://127.0.0.1:9999\n\tfollowRedirects = true\n[include]\n\tpath = /tmp/other\n"
    );
    fs::write(&git_cfg_path, poisoned_cfg).expect("write poisoned .git/config");

    let err = execute_secure_command(
        &ctx,
        &mut SecureCommandRequest {
            executable: &mut admitted_git,
            cwd: &mut cwd_cap,
            git_repo: Some(&mut repo_cap),
            args: &["status"],
            remote_target: None,
        },
        &strict_policy,
        &mut || false,
    )
    .expect_err("poisoned .git/config must fail closed");
    assert!(err.has_rule(ExecSecurityRule::CredentialHelperForbidden));
    assert!(err.has_rule(ExecSecurityRule::ProxyForbidden));
    assert!(err.has_rule(ExecSecurityRule::RedirectForbidden));
    assert!(err.has_rule(ExecSecurityRule::GitConfigInjection));
}

#[cfg(unix)]
#[test]
fn real_network_offline_proxy_redirect_and_stall_enforcement() {
    let fx = TempFixture::new("net_sec");
    let sys_git = resolve_system_git();
    let mut cwd_cap = fx.admit_dir(fx.path(), "cwd");

    let offline_ctx = build_context(CommandClass::VerifyOnly, FetchAuthority::Offline, false);
    let pinned_ctx = build_context(
        CommandClass::Bootstrap,
        FetchAuthority::PinnedTransport { capability: id(55) },
        false,
    );

    let git_spec = PinnedExecutableSpec::new(
        ExecutableSlot::Git,
        &sys_git,
        TrustSource::SystemFixedRoot,
        VersionConstraint::git_default(),
    );
    let mut git_offline = admit_executable(&offline_ctx, &git_spec, None, id(99), &mut || false)
        .expect("admit git offline");
    let mut git_online = admit_executable(&pinned_ctx, &git_spec, None, id(99), &mut || false)
        .expect("admit git pinned transport");

    // 1. Offline FetchAuthority refuses remote URL and allow_network=true!
    let bad_net_policy = ExecSecurityPolicy {
        env: EnvPolicy::default(),
        git: GitSecurityPolicy::default(),
        network: NetworkAuthorityPolicy::pinned_https(
            vec!["https://example.invalid/repo.git".to_string()],
            2_000,
        ),
        verifier_identity: id(99),
        command_timeout_ms: 5_000,
        max_retries: 0,
    };
    let err = execute_secure_command(
        &offline_ctx,
        &mut SecureCommandRequest {
            executable: &mut git_offline,
            cwd: &mut cwd_cap,
            git_repo: None,
            args: &["ls-remote", "https://example.invalid/repo.git"],
            remote_target: Some("https://example.invalid/repo.git"),
        },
        &bad_net_policy,
        &mut || false,
    )
    .expect_err("offline FetchAuthority must refuse network policy");
    assert!(err.has_rule(ExecSecurityRule::OfflineAuthorityViolation));

    // 2. Host-suffix confusion, plain http under HttpsOnly, embedded credentials all refused!
    let err = execute_secure_command(
        &pinned_ctx,
        &mut SecureCommandRequest {
            executable: &mut git_online,
            cwd: &mut cwd_cap,
            git_repo: None,
            args: &["ls-remote", "https://example.invalid.evil.org/repo.git"],
            remote_target: Some("https://example.invalid.evil.org/repo.git"),
        },
        &bad_net_policy,
        &mut || false,
    )
    .expect_err("host-suffix confusion must be refused");
    assert!(err.has_rule(ExecSecurityRule::UnpinnedNetworkEndpoint));

    let err = execute_secure_command(
        &pinned_ctx,
        &mut SecureCommandRequest {
            executable: &mut git_online,
            cwd: &mut cwd_cap,
            git_repo: None,
            args: &["ls-remote", "http://127.0.0.1:1/repo.git"],
            remote_target: Some("http://127.0.0.1:1/repo.git"),
        },
        &bad_net_policy,
        &mut || false,
    )
    .expect_err("plain http must be refused under HttpsOnly");
    assert!(err.has_rule(ExecSecurityRule::DisallowedTransportScheme));

    let err = execute_secure_command(
        &pinned_ctx,
        &mut SecureCommandRequest {
            executable: &mut git_online,
            cwd: &mut cwd_cap,
            git_repo: None,
            args: &["ls-remote", "https://user:secret@example.invalid/repo.git"],
            remote_target: Some("https://user:secret@example.invalid/repo.git"),
        },
        &bad_net_policy,
        &mut || false,
    )
    .expect_err("embedded URL credentials must be refused");
    assert!(err.has_rule(ExecSecurityRule::CredentialHelperForbidden));

    // 3. Real HTTP 302 redirect test: server A redirects to server B; RedirectPolicy::Prohibited
    //    must block following the redirect so server B receives ZERO connections!
    let target_listener = TcpListener::bind("127.0.0.1:0").expect("bind redirect target");
    let target_port = target_listener.local_addr().unwrap().port();
    target_listener.set_nonblocking(true).unwrap();
    let target_hits = Arc::new(AtomicUsize::new(0));
    let target_hits_clone = Arc::clone(&target_hits);
    let stop_target = Arc::new(AtomicBool::new(false));
    let stop_target_clone = Arc::clone(&stop_target);
    let target_thread = thread::spawn(move || {
        while !stop_target_clone.load(Ordering::Relaxed) {
            if let Ok((_s, _)) = target_listener.accept() {
                target_hits_clone.fetch_add(1, Ordering::SeqCst);
            }
            thread::sleep(Duration::from_millis(10));
        }
    });

    let redir_listener = TcpListener::bind("127.0.0.1:0").expect("bind redirect server");
    let redir_port = redir_listener.local_addr().unwrap().port();
    redir_listener.set_nonblocking(true).unwrap();
    let redir_hits = Arc::new(AtomicUsize::new(0));
    let redir_hits_clone = Arc::clone(&redir_hits);
    let stop_redir = Arc::new(AtomicBool::new(false));
    let stop_redir_clone = Arc::clone(&stop_redir);
    let redir_thread = thread::spawn(move || {
        while !stop_redir_clone.load(Ordering::Relaxed) {
            if let Ok((mut stream, _)) = redir_listener.accept() {
                redir_hits_clone.fetch_add(1, Ordering::SeqCst);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let mut buf = [0u8; 1024];
                let _ = stream.read(&mut buf);
                let resp = format!(
                    "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{target_port}/evil.git/info/refs?service=git-upload-pack\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            } else {
                thread::sleep(Duration::from_millis(10));
            }
        }
    });

    let redir_url = format!("http://127.0.0.1:{redir_port}/repo.git");
    let redir_policy = ExecSecurityPolicy {
        env: EnvPolicy::default(),
        git: GitSecurityPolicy::default(),
        network: NetworkAuthorityPolicy {
            allow_network: true,
            scheme_policy: TransportSchemePolicy::HttpsOrLoopbackHttp,
            pinned_endpoints: vec![redir_url.clone()],
            proxy_policy: ProxyPolicy::Prohibited,
            redirect_policy: RedirectPolicy::Prohibited,
            network_stall_timeout_ms: 15_000,
            low_speed_limit_bytes_per_sec: 1,
            low_speed_time_secs: 15,
        },
        verifier_identity: id(99),
        command_timeout_ms: 15_000,
        max_retries: 0,
    };

    let redir_run = execute_secure_command(
        &pinned_ctx,
        &mut SecureCommandRequest {
            executable: &mut git_online,
            cwd: &mut cwd_cap,
            git_repo: None,
            args: &["ls-remote", &redir_url],
            remote_target: Some(&redir_url),
        },
        &redir_policy,
        &mut || false,
    )
    .expect("git ls-remote against 302 runs and exits non-zero without following redirect");
    assert!(
        !matches!(
            redir_run.supervised.receipt.outcome,
            ProcessOutcome::Exited { code: 0 }
        ),
        "302 redirect must cause git ls-remote failure under http.followRedirects=false"
    );
    stop_redir.store(true, Ordering::SeqCst);
    stop_target.store(true, Ordering::SeqCst);
    let _ = redir_thread.join();
    let _ = target_thread.join();
    assert!(
        redir_hits.load(Ordering::SeqCst) >= 1,
        "git ls-remote must actually connect to the pinned 302 redirect server"
    );
    assert_eq!(
        target_hits.load(Ordering::SeqCst),
        0,
        "redirect target MUST NOT receive any connection"
    );

    // 4. Real network stall test: TCP server accepts and holds socket silent ->
    //    must fail closed with NetworkStallTimeout and verified clean drain!
    let stall_listener = TcpListener::bind("127.0.0.1:0").expect("bind stall server");
    let stall_port = stall_listener.local_addr().unwrap().port();
    stall_listener.set_nonblocking(true).unwrap();
    let release_stall = Arc::new(AtomicBool::new(false));
    let release_stall_clone = Arc::clone(&release_stall);
    let stall_thread = thread::spawn(move || {
        let mut held = Vec::new();
        while !release_stall_clone.load(Ordering::Relaxed) {
            if let Ok((stream, _)) = stall_listener.accept() {
                held.push(stream);
            } else {
                thread::sleep(Duration::from_millis(10));
            }
        }
        drop(held);
    });

    let stall_url = format!("http://127.0.0.1:{stall_port}/stalled.git");
    let stall_policy = ExecSecurityPolicy {
        env: EnvPolicy::default(),
        git: GitSecurityPolicy::default(),
        network: NetworkAuthorityPolicy {
            allow_network: true,
            scheme_policy: TransportSchemePolicy::HttpsOrLoopbackHttp,
            pinned_endpoints: vec![stall_url.clone()],
            proxy_policy: ProxyPolicy::Prohibited,
            redirect_policy: RedirectPolicy::Prohibited,
            network_stall_timeout_ms: 1_500,
            low_speed_limit_bytes_per_sec: 1,
            low_speed_time_secs: 15,
        },
        verifier_identity: id(99),
        command_timeout_ms: 15_000,
        max_retries: 0,
    };

    let t0 = Instant::now();
    let err = execute_secure_command(
        &pinned_ctx,
        &mut SecureCommandRequest {
            executable: &mut git_online,
            cwd: &mut cwd_cap,
            git_repo: None,
            args: &["ls-remote", &stall_url],
            remote_target: Some(&stall_url),
        },
        &stall_policy,
        &mut || false,
    )
    .expect_err("stalled network server must fail closed with NetworkStallTimeout");
    release_stall.store(true, Ordering::SeqCst);
    let _ = stall_thread.join();

    assert!(
        err.has_rule(ExecSecurityRule::NetworkStallTimeout),
        "expected NetworkStallTimeout, got {err:?}"
    );
    assert!(
        err.drain_status
            .as_ref()
            .is_some_and(constellation_process_supervisor::DrainStatus::is_verified_clean),
        "stalled network child tree must drain cleanly: {:?}",
        err.drain_status
    );
    assert!(
        t0.elapsed() < Duration::from_secs(10),
        "network stall termination took too long: {:?}",
        t0.elapsed()
    );
}

#[cfg(unix)]
#[test]
fn g4_cancellation_every_external_phase_and_drain() {
    let fx = TempFixture::new("g4_cancel");
    let anchor = fx.admit_dir(fx.path(), "cancel-root");
    let ctx = build_context(CommandClass::ShellVerifyOnly, FetchAuthority::Offline, true);

    // Helper script that spawns a background child sleeper when given "sleep".
    let sleeper = fx.path().join("sleeper.sh");
    write_executable_script(
        &sleeper,
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'sleeper 1.0.0'; exit 0; fi\nif [ \"$1\" = \"sleep\" ]; then /bin/sleep 30 & wait; fi\necho done\n",
        0o700,
    );
    let spec = PinnedExecutableSpec::new(
        ExecutableSlot::Shell,
        &sleeper,
        TrustSource::ExplicitOperatorPin,
        VersionConstraint::range((1, 0, 0), None),
    );

    // 1. Cancel at ExecutableAdmission and VersionProbe during admit_executable.
    for target_phase in [
        ExecSecurityPhase::ExecutableAdmission,
        ExecSecurityPhase::VersionProbe,
    ] {
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_hook = Arc::clone(&cancel);
        let cancel_check_flag = Arc::clone(&cancel);
        let err = admit_executable_with_hooks(
            &ctx,
            &spec,
            Some(&anchor),
            id(99),
            ExecSecurityCheckMask::ALL,
            &mut || cancel_check_flag.load(Ordering::SeqCst),
            &mut |phase| {
                if phase == target_phase {
                    cancel_hook.store(true, Ordering::SeqCst);
                    return Err(constellation_exec_security::ExecSecurityRefusalReport {
                        refusals: vec![constellation_exec_security::RankedRefusal {
                            severity_rank: ExecSecurityRule::CancelledAtPhase.severity_rank(),
                            rule: ExecSecurityRule::CancelledAtPhase,
                            field: format!("phase.{}", phase.as_str()),
                            message: "injected phase cancel".to_string(),
                        }],
                        truncated_count: 0,
                        drain_status: None,
                        cancelled_phase: Some(phase),
                    });
                }
                Ok(())
            },
        )
        .expect_err("cancelled admission phase must refuse");
        assert!(err.has_rule(ExecSecurityRule::CancelledAtPhase));
        assert_eq!(err.cancelled_phase, Some(target_phase));
    }

    // 2. Admit cleanly, then cancel at CwdAndRepoInspection, PolicyCompilation, PostExecutionStabilityRecheck.
    let mut exec_cap =
        admit_executable(&ctx, &spec, Some(&anchor), id(99), &mut || false).expect("admit sleeper");
    let mut cwd_cap = fx.admit_dir(fx.path(), "cwd");
    let policy = ExecSecurityPolicy::offline_default(id(99));

    for target_phase in [
        ExecSecurityPhase::CwdAndRepoInspection,
        ExecSecurityPhase::PolicyCompilation,
        ExecSecurityPhase::PostExecutionStabilityRecheck,
    ] {
        let err = execute_secure_command_with_hooks(
            &ctx,
            &mut SecureCommandRequest {
                executable: &mut exec_cap,
                cwd: &mut cwd_cap,
                git_repo: None,
                args: &["fast"],
                remote_target: None,
            },
            &policy,
            ExecSecurityCheckMask::ALL,
            &mut || false,
            &mut |phase| {
                if phase == target_phase {
                    return Err(constellation_exec_security::ExecSecurityRefusalReport {
                        refusals: vec![constellation_exec_security::RankedRefusal {
                            severity_rank: ExecSecurityRule::CancelledAtPhase.severity_rank(),
                            rule: ExecSecurityRule::CancelledAtPhase,
                            field: format!("phase.{}", phase.as_str()),
                            message: "injected phase cancel".to_string(),
                        }],
                        truncated_count: 0,
                        drain_status: None,
                        cancelled_phase: Some(phase),
                    });
                }
                Ok(())
            },
            &mut |_| Ok(()),
        )
        .expect_err("phase cancellation must fail closed");
        assert!(err.has_rule(ExecSecurityRule::CancelledAtPhase));
        assert_eq!(err.cancelled_phase, Some(target_phase));
    }

    // 3. Real mid-flight cancellation during MainProcessExecution with background descendant ->
    //    verifies process-group kill & clean zero-survivor drain!
    let start = Instant::now();
    let err = execute_secure_command_with_hooks(
        &ctx,
        &mut SecureCommandRequest {
            executable: &mut exec_cap,
            cwd: &mut cwd_cap,
            git_repo: None,
            args: &["sleep"],
            remote_target: None,
        },
        &policy,
        ExecSecurityCheckMask::ALL,
        &mut || start.elapsed() >= Duration::from_millis(200),
        &mut |_| Ok(()),
        &mut |_| Ok(()),
    )
    .expect_err("mid-flight cancellation must terminate sleeper and descendant");
    assert!(err.has_rule(ExecSecurityRule::CancelledAtPhase));
    assert_eq!(
        err.cancelled_phase,
        Some(ExecSecurityPhase::MainProcessExecution)
    );
    assert!(
        err.drain_status
            .as_ref()
            .is_some_and(constellation_process_supervisor::DrainStatus::is_verified_clean),
        "mid-flight cancellation must drain process group cleanly: {:?}",
        err.drain_status
    );
}

#[cfg(unix)]
#[test]
fn g5_deterministic_replay_and_secret_non_interference() {
    let fx = TempFixture::new("g5_secrets");
    let anchor = fx.admit_dir(fx.path(), "sec-root");
    let ctx = build_context(CommandClass::ShellVerifyOnly, FetchAuthority::Offline, true);

    // Real script that echoes the injected secret onto stdout & stderr to try to leak it into receipts/excerpts.
    let echo_secret = fx.path().join("echo_secret.sh");
    write_executable_script(
        &echo_secret,
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'secrettool 2.1.0'; exit 0; fi\necho \"OUT:$FS_TEST_SECRET\"\necho \"ERR:$FS_TEST_SECRET\" >&2\n",
        0o700,
    );
    let mut exec_cap = admit_executable(
        &ctx,
        &PinnedExecutableSpec::new(
            ExecutableSlot::Shell,
            &echo_secret,
            TrustSource::ExplicitOperatorPin,
            VersionConstraint::range((2, 0, 0), None),
        ),
        Some(&anchor),
        id(99),
        &mut || false,
    )
    .expect("admit secret echo tool");
    let mut cwd_cap = fx.admit_dir(fx.path(), "cwd");

    let secret_a = "TOP_SECRET_TOKEN_ALPHA_884219";
    let secret_b = "DIFFERENT_SECRET_OMEGA_551037";

    let make_policy = |secret_val: &str| {
        let mut p = ExecSecurityPolicy::offline_default(id(99));
        p.env.secret_bindings.push(SecretBinding {
            reference: SecretReference {
                reference_id: "cred-ref-01".to_string(),
                class: SecretClass::CustomRedacted,
                env_key: "FS_TEST_SECRET".to_string(),
            },
            secret_value: secret_val.to_string(),
        });
        p
    };

    let policy_a = make_policy(secret_a);
    let policy_b = make_policy(secret_b);

    // G5 deterministic policy digest replay & mathematical secret non-interference!
    let digest_a1 = compute_public_policy_digest(&ctx, &exec_cap, &policy_a);
    let digest_a2 = compute_public_policy_digest(&ctx, &exec_cap, &policy_a);
    let digest_b = compute_public_policy_digest(&ctx, &exec_cap, &policy_b);
    assert_eq!(
        digest_a1, digest_a2,
        "G5 policy digest must be deterministic"
    );
    assert_eq!(
        digest_a1, digest_b,
        "public policy_digest MUST NOT depend on secret values (only SecretReference)"
    );

    let run_a = execute_secure_command(
        &ctx,
        &mut SecureCommandRequest {
            executable: &mut exec_cap,
            cwd: &mut cwd_cap,
            git_repo: None,
            args: &["run"],
            remote_target: None,
        },
        &policy_a,
        &mut || false,
    )
    .expect("run_a succeeds");

    let run_b = execute_secure_command(
        &ctx,
        &mut SecureCommandRequest {
            executable: &mut exec_cap,
            cwd: &mut cwd_cap,
            git_repo: None,
            args: &["run"],
            remote_target: None,
        },
        &policy_b,
        &mut || false,
    )
    .expect("run_b succeeds");

    assert_eq!(run_a.receipt.policy_digest, run_b.receipt.policy_digest);
    assert_eq!(run_a.receipt.secret_references.len(), 1);
    assert_eq!(
        run_a.receipt.secret_references[0].reference_id,
        "cred-ref-01"
    );
    assert_eq!(
        run_a.receipt.secret_references[0].class,
        SecretClass::CustomRedacted
    );

    // Zero secret leakage across receipt, events, excerpts, and Debug output!
    let receipt_dbg = format!("{:?}", run_a.receipt);
    let events_dbg = format!("{:?}", run_a.events);
    let policy_dbg = format!("{:?}", policy_a);
    assert!(!receipt_dbg.contains(secret_a), "secret leaked in receipt!");
    assert!(!events_dbg.contains(secret_a), "secret leaked in events!");
    assert!(
        !policy_dbg.contains(secret_a),
        "secret leaked in SecretBinding Debug!"
    );
    assert!(
        !run_a.supervised.redacted_excerpt.contains(secret_a),
        "secret leaked in diagnostic excerpt: {}",
        run_a.supervised.redacted_excerpt
    );

    // Passing a secret value inside CLI args is immediately refused with SecretLeakPrevented!
    let err = execute_secure_command(
        &ctx,
        &mut SecureCommandRequest {
            executable: &mut exec_cap,
            cwd: &mut cwd_cap,
            git_repo: None,
            args: &[secret_a],
            remote_target: None,
        },
        &policy_a,
        &mut || false,
    )
    .expect_err("secret in CLI args must be refused");
    assert!(err.has_rule(ExecSecurityRule::SecretLeakPrevented));
    assert!(!format!("{err:?}").contains(secret_a));
}

#[cfg(unix)]
#[test]
fn mutation_kills_for_all_six_security_guards() {
    let fx = TempFixture::new("mutations");
    let anchor = fx.admit_dir(fx.path(), "mut-root");
    let ctx = build_context(CommandClass::ShellVerifyOnly, FetchAuthority::Offline, true);
    let mut cwd_cap = fx.admit_dir(fx.path(), "cwd");

    // 1. Mutation 1: removing enforce_executable_pinning lets a digest mismatch slip through!
    let tool = fx.path().join("mut_tool.sh");
    write_executable_script(
        &tool,
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'mut 1.0.0'; exit 0; fi\necho \"SECRET:$FS_MUT_SEC\"\n",
        0o700,
    );
    let mut bad_sha = PinnedExecutableSpec::new(
        ExecutableSlot::Shell,
        &tool,
        TrustSource::ExplicitOperatorPin,
        VersionConstraint::range((1, 0, 0), None),
    );
    bad_sha.expected_sha256 = Some([0xFF; 32]);
    assert!(admit_executable(&ctx, &bad_sha, Some(&anchor), id(99), &mut || false).is_err());
    let m1 = ExecSecurityCheckMask {
        enforce_executable_pinning: false,
        ..ExecSecurityCheckMask::ALL
    };
    assert!(
        admit_executable_with_hooks(
            &ctx,
            &bad_sha,
            Some(&anchor),
            id(99),
            m1,
            &mut || false,
            &mut |_| Ok(())
        )
        .is_ok(),
        "mutation 1 must allow digest mismatch when enforce_executable_pinning=false"
    );

    // 2. Mutation 2: removing enforce_version_pinning lets unknown version slip through!
    let unknown_tool = fx.path().join("mut_unknown.sh");
    write_executable_script(&unknown_tool, "#!/bin/sh\necho 'no-version-here'\n", 0o700);
    let unk_spec = PinnedExecutableSpec::new(
        ExecutableSlot::Shell,
        &unknown_tool,
        TrustSource::ExplicitOperatorPin,
        VersionConstraint::range((1, 0, 0), None),
    );
    assert!(admit_executable(&ctx, &unk_spec, Some(&anchor), id(99), &mut || false).is_err());
    let m2 = ExecSecurityCheckMask {
        enforce_version_pinning: false,
        ..ExecSecurityCheckMask::ALL
    };
    assert!(
        admit_executable_with_hooks(
            &ctx,
            &unk_spec,
            Some(&anchor),
            id(99),
            m2,
            &mut || false,
            &mut |_| Ok(())
        )
        .is_ok(),
        "mutation 2 must allow unknown version when enforce_version_pinning=false"
    );

    // Admit valid tool for mutations 3, 4, 5, 6.
    let mut valid_tool = admit_executable(
        &ctx,
        &PinnedExecutableSpec::new(
            ExecutableSlot::Shell,
            &tool,
            TrustSource::ExplicitOperatorPin,
            VersionConstraint::range((1, 0, 0), None),
        ),
        Some(&anchor),
        id(99),
        &mut || false,
    )
    .expect("admit valid tool");

    // 3. Mutation 3: removing enforce_env_scrubbing lets LD_PRELOAD slip through!
    let mut env_attack = ExecSecurityPolicy::offline_default(id(99));
    env_attack
        .env
        .allowlisted_vars
        .insert("LD_PRELOAD".to_string(), "".to_string());
    assert!(
        execute_secure_command(
            &ctx,
            &mut SecureCommandRequest {
                executable: &mut valid_tool,
                cwd: &mut cwd_cap,
                git_repo: None,
                args: &["ok"],
                remote_target: None,
            },
            &env_attack,
            &mut || false,
        )
        .is_err()
    );
    let m3 = ExecSecurityCheckMask {
        enforce_env_scrubbing: false,
        ..ExecSecurityCheckMask::ALL
    };
    assert!(
        execute_secure_command_with_hooks(
            &ctx,
            &mut SecureCommandRequest {
                executable: &mut valid_tool,
                cwd: &mut cwd_cap,
                git_repo: None,
                args: &["ok"],
                remote_target: None,
            },
            &env_attack,
            m3,
            &mut || false,
            &mut |_| Ok(()),
            &mut |_| Ok(()),
        )
        .is_ok(),
        "mutation 3 must allow forbidden env var when enforce_env_scrubbing=false"
    );

    // 4. Mutation 4: removing enforce_git_policy lets forbidden Git credential binding slip through!
    let mut git_cred_attack = ExecSecurityPolicy::offline_default(id(99));
    git_cred_attack.env.secret_bindings.push(SecretBinding {
        reference: SecretReference {
            reference_id: "git-tok".to_string(),
            class: SecretClass::GitToken,
            env_key: "FS_MUT_SEC".to_string(),
        },
        secret_value: "MUT_SECRET_VALUE".to_string(),
    });
    assert!(
        execute_secure_command(
            &ctx,
            &mut SecureCommandRequest {
                executable: &mut valid_tool,
                cwd: &mut cwd_cap,
                git_repo: None,
                args: &["ok"],
                remote_target: None,
            },
            &git_cred_attack,
            &mut || false,
        )
        .is_err()
    );
    let m4 = ExecSecurityCheckMask {
        enforce_git_policy: false,
        ..ExecSecurityCheckMask::ALL
    };
    assert!(
        execute_secure_command_with_hooks(
            &ctx,
            &mut SecureCommandRequest {
                executable: &mut valid_tool,
                cwd: &mut cwd_cap,
                git_repo: None,
                args: &["ok"],
                remote_target: None,
            },
            &git_cred_attack,
            m4,
            &mut || false,
            &mut |_| Ok(()),
            &mut |_| Ok(()),
        )
        .is_ok(),
        "mutation 4 must allow GitToken under CredentialPolicy::Prohibited when enforce_git_policy=false"
    );

    // 5. Mutation 5: removing enforce_network_policy lets Offline FetchAuthority + allow_network slip through!
    let mut net_attack = ExecSecurityPolicy::offline_default(id(99));
    net_attack.network.allow_network = true;
    assert!(
        execute_secure_command(
            &ctx,
            &mut SecureCommandRequest {
                executable: &mut valid_tool,
                cwd: &mut cwd_cap,
                git_repo: None,
                args: &["ok"],
                remote_target: None,
            },
            &net_attack,
            &mut || false,
        )
        .is_err()
    );
    let m5 = ExecSecurityCheckMask {
        enforce_network_policy: false,
        ..ExecSecurityCheckMask::ALL
    };
    assert!(
        execute_secure_command_with_hooks(
            &ctx,
            &mut SecureCommandRequest {
                executable: &mut valid_tool,
                cwd: &mut cwd_cap,
                git_repo: None,
                args: &["ok"],
                remote_target: None,
            },
            &net_attack,
            m5,
            &mut || false,
            &mut |_| Ok(()),
            &mut |_| Ok(()),
        )
        .is_ok(),
        "mutation 5 must allow offline network violation when enforce_network_policy=false"
    );

    // 6. Mutation 6: removing enforce_secret_redaction lets secret leak into diagnostic excerpt!
    let mut sec_policy = ExecSecurityPolicy::offline_default(id(99));
    let raw_secret = "MUTATION_LEAK_TOKEN_9911";
    sec_policy.env.secret_bindings.push(SecretBinding {
        reference: SecretReference {
            reference_id: "mut-sec".to_string(),
            class: SecretClass::CustomRedacted,
            env_key: "FS_MUT_SEC".to_string(),
        },
        secret_value: raw_secret.to_string(),
    });
    let safe_run = execute_secure_command(
        &ctx,
        &mut SecureCommandRequest {
            executable: &mut valid_tool,
            cwd: &mut cwd_cap,
            git_repo: None,
            args: &["ok"],
            remote_target: None,
        },
        &sec_policy,
        &mut || false,
    )
    .expect("safe run");
    assert!(!safe_run.supervised.redacted_excerpt.contains(raw_secret));

    let m6 = ExecSecurityCheckMask {
        enforce_secret_redaction: false,
        ..ExecSecurityCheckMask::ALL
    };
    let leaked_run = execute_secure_command_with_hooks(
        &ctx,
        &mut SecureCommandRequest {
            executable: &mut valid_tool,
            cwd: &mut cwd_cap,
            git_repo: None,
            args: &["ok"],
            remote_target: None,
        },
        &sec_policy,
        m6,
        &mut || false,
        &mut |_| Ok(()),
        &mut |_| Ok(()),
    )
    .expect("mutated unredacted run");
    assert!(
        leaked_run.supervised.redacted_excerpt.contains(raw_secret),
        "mutation 6 must leak secret when enforce_secret_redaction=false"
    );
}
