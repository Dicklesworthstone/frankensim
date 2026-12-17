//! Zero-dependency constellation execution security policy (bead `frankensim-sj31i.50.4`).
//!
//! Ambient `PATH`, environment variables, Git configuration, hooks, credential
//! helpers, proxies, and network access can alter source or verification
//! semantics without appearing in receipts. This module defines one fail-closed
//! executable and ambient-authority policy consumed before every supervised
//! child process:
//!
//! - **Pinned executables:** absolute path only (no `PATH` aliasing), descriptor-
//!   bound admission via [`super::constellation_path_admission`], SHA-256
//!   content pinning over the open descriptor, unsafe ownership/mode rejection,
//!   explicit trust source, supervised version probing with closed semver
//!   constraints (unknown versions refused), and before/after swap detection.
//! - **Scrubbed allowlisted environment:** ambient environment is never
//!   inherited (`env_clear()` in supervisor); authority-changing variables
//!   (`LD_PRELOAD`, `DYLD_*`, `GIT_*`, `HTTP_PROXY`, `SSH_ASKPASS`, `BASH_ENV`,
//!   etc.) and `PATH`-shadowing injections are refused with ranked refusals.
//! - **Git security policy:** full system/global config isolation, explicit
//!   object-format binding (`sha1` / `sha256`), hook disabling + optional
//!   repo-hook presence refusal, credential-helper prohibition, bounded static
//!   inspection of repository `.git/config` for dangerous directives, and CLI
//!   argument injection blocking.
//! - **Network authority reconciliation:** strictly reconciled against
//!   [`FetchAuthority`] from [`AdmissionContext`]; enforces offline prohibition,
//!   pinned endpoints & allowed schemes, proxy prohibition or explicit pin,
//!   redirect prohibition or bounded same-host policy, and bounded network-stall
//!   timeouts with verified kill-tree drain.
//! - **Secret non-interference:** secrets are passed via [`SecretBinding`];
//!   receipts, public policy digests, logs, and diagnostic excerpts retain ONLY
//!   [`SecretReference`] metadata (`reference_id`, `class`, `env_key`) and
//!   never secret values.
//! - **G4 cancellation, G5 deterministic replay, and mutation-testable guards**
//!   via [`ExecSecurityCheckMask`].
//!
//! Pure `std`, `#![forbid(unsafe_code)]`, compatible with Rust 2021 and 2024
//! (path-included by both `xtask` and standalone `tools/bootstrap`).

use super::constellation_admission::{
    AdmissionContext, AuthorityId, CommandClass, ExecutableSlot, FetchAuthority,
};
use super::constellation_path_admission::{
    AdmittedPathCapability, BoundedAdmissionLog, ExpectedKind, LocationRole, OwnershipPolicy,
    PathAdmissionPolicy, PathAdmissionRequest, admit_path,
};
use super::constellation_process_supervisor::{
    DrainStatus, ProcessOutcome, SupervisedInvocation, SupervisedRunResult, SupervisorCheckMask,
    SupervisorFaultPoint, SupervisorPolicy, run_supervised_with_hooks,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{Read as _, Seek as _, SeekFrom};
use std::path::{Path, PathBuf};

/// Canonical schema identifier for execution-security receipts.
pub const EXEC_SECURITY_SCHEMA: &str = "frankensim-constellation-exec-security-v1";
/// Domain tag separating pinned executable authority identities.
pub const EXEC_IDENTITY_DOMAIN: &str = "org.frankensim.xtask.constellation-exec-identity.v1";
/// Domain tag separating deterministic G5 public policy digests.
pub const EXEC_POLICY_DOMAIN: &str = "org.frankensim.xtask.constellation-exec-policy.v1";
/// Domain tag separating execution-security receipt hashes.
pub const EXEC_RECEIPT_DOMAIN: &str = "org.frankensim.xtask.constellation-exec-receipt.v1";

/// Maximum executable file bytes hashed via streaming read.
pub const MAX_EXEC_FILE_BYTES: u64 = 128 * 1024 * 1024;
/// Maximum `.git/config` bytes inspected before failing closed.
pub const MAX_GIT_CONFIG_BYTES: usize = 256 * 1024;
/// Maximum allowlisted environment entries per invocation.
pub const MAX_ALLOWLIST_ENV_ENTRIES: usize = 64;
/// Maximum secret references bound to one invocation.
pub const MAX_SECRET_REFS: usize = 32;
/// Maximum caller-supplied arguments per invocation.
pub const MAX_INVOCATION_ARGS: usize = 128;
/// Maximum ranked refusals retained in one refusal report.
pub const MAX_RANKED_REFUSALS: usize = 64;
/// Maximum structured security events retained in one receipt.
pub const MAX_SECURITY_EVENTS: usize = 128;
/// Maximum diagnostic excerpt bytes retained.
pub const MAX_DIAGNOSTIC_EXCERPT_BYTES: usize = 2_048;

/// Closed set of trust sources for a pinned executable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum TrustSource {
    /// Fixed root-owned OS system binary root (e.g. `/usr/bin/git`).
    SystemFixedRoot = 0,
    /// Operator-pinned absolute executable with explicit ownership & digest.
    ExplicitOperatorPin = 1,
    /// Pinned toolchain executable inside an admitted workspace/toolchain root.
    WorkspaceToolchain = 2,
    /// Ambient `PATH` resolution — ALWAYS REFUSED for authoritative execution.
    AmbientPathUntrusted = 3,
}

impl TrustSource {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SystemFixedRoot => "system-fixed-root",
            Self::ExplicitOperatorPin => "explicit-operator-pin",
            Self::WorkspaceToolchain => "workspace-toolchain",
            Self::AmbientPathUntrusted => "ambient-path-untrusted",
        }
    }
}

/// Parsed semantic version `(major, minor, patch)` extracted from an executable's
/// version probe output.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ParsedSemVer {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
    pub raw_line: String,
}

impl ParsedSemVer {
    #[must_use]
    pub const fn tuple(&self) -> (u32, u32, u32) {
        (self.major, self.minor, self.patch)
    }

    #[must_use]
    pub fn canonical_string(&self) -> String {
        format!("{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Closed version-range policy for a pinned executable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VersionConstraint {
    /// Minimum inclusive `(major, minor, patch)`.
    pub min_inclusive: (u32, u32, u32),
    /// Optional exclusive upper bound `(major, minor, patch)`.
    pub max_exclusive: Option<(u32, u32, u32)>,
    /// Optional required lowercase token in the version line (e.g. `"git"`).
    pub required_token: Option<String>,
    /// Whether an unparseable/unknown version line may be admitted (default `false`).
    pub allow_unknown: bool,
}

impl VersionConstraint {
    /// Conservative Git version policy (`>= 2.20.0`, requires `"git"` token, refuses unknown).
    #[must_use]
    pub fn git_default() -> Self {
        Self {
            min_inclusive: (2, 20, 0),
            max_exclusive: None,
            required_token: Some("git".to_string()),
            allow_unknown: false,
        }
    }

    /// Any explicit semver range requiring a parsed version.
    #[must_use]
    pub fn range(min_inclusive: (u32, u32, u32), max_exclusive: Option<(u32, u32, u32)>) -> Self {
        Self {
            min_inclusive,
            max_exclusive,
            required_token: None,
            allow_unknown: false,
        }
    }
}

/// Specification for pinning and admitting one executable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedExecutableSpec {
    pub slot: ExecutableSlot,
    /// Must be an absolute path; bare names or relative paths are refused as PATH aliasing.
    pub path: PathBuf,
    pub trust_source: TrustSource,
    /// Optional expected SHA-256 digest of the executable's bytes.
    pub expected_sha256: Option<[u8; 32]>,
    pub version_constraint: VersionConstraint,
    /// Arguments passed to probe the executable's version (default `["--version"]`).
    pub version_probe_args: Vec<String>,
    /// Explicit UID allowlist. When empty, defaults to `[0]` for `SystemFixedRoot`
    /// and `[current_owner_uid]` (from admitted anchor or file owner checked against
    /// safe non-writable mode) for operator/workspace pins.
    pub allowed_uids: Vec<u32>,
    /// Hard wall-clock timeout (ms) for the version probe subprocess.
    pub version_probe_timeout_ms: u64,
}

impl PinnedExecutableSpec {
    #[must_use]
    pub fn new(
        slot: ExecutableSlot,
        path: impl Into<PathBuf>,
        trust_source: TrustSource,
        version_constraint: VersionConstraint,
    ) -> Self {
        Self {
            slot,
            path: path.into(),
            trust_source,
            expected_sha256: None,
            version_constraint,
            version_probe_args: vec!["--version".to_string()],
            allowed_uids: Vec::new(),
            version_probe_timeout_ms: 5_000,
        }
    }
}

/// Live descriptor-pinned executable capability established by [`admit_executable`].
#[derive(Debug)]
pub struct AdmittedExecutable {
    pub slot: ExecutableSlot,
    pub capability: AdmittedPathCapability,
    pub content_sha256: [u8; 32],
    pub executable_authority_id: AuthorityId,
    pub version: ParsedSemVer,
    pub trust_source: TrustSource,
    pub version_probe_receipt_hash: [u8; 32],
}

/// Redacted secret classification retained in public receipts (never secret values).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum SecretClass {
    GitToken = 0,
    SshKeyPassphrase = 1,
    HttpAuthHeader = 2,
    ProxyCredential = 3,
    CustomRedacted = 4,
}

impl SecretClass {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GitToken => "git-token",
            Self::SshKeyPassphrase => "ssh-key-passphrase",
            Self::HttpAuthHeader => "http-auth-header",
            Self::ProxyCredential => "proxy-credential",
            Self::CustomRedacted => "custom-redacted",
        }
    }
}

/// Public, non-secret reference metadata recorded in receipts and public policy hashes.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct SecretReference {
    pub reference_id: String,
    pub class: SecretClass,
    pub env_key: String,
}

/// Runtime binding pairing a public [`SecretReference`] with private secret bytes.
///
/// `Debug` is manually implemented to guarantee `secret_value` can never be printed
/// even through `{:?}` formatting.
#[derive(Clone, PartialEq, Eq)]
pub struct SecretBinding {
    pub reference: SecretReference,
    pub secret_value: String,
}

impl fmt::Debug for SecretBinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecretBinding")
            .field("reference", &self.reference)
            .field("secret_value", &"[REDACTED]")
            .finish()
    }
}

/// How ambient inherited environment snapshots are handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AmbientEnvMode {
    /// Always clear inherited environment (`env_clear()`), scrub ambient vars,
    /// and refuse any caller-allowlisted forbidden/authority-changing var.
    ScrubAllAmbient = 0,
    /// Additionally inspect `observed_ambient_env` (or live `std::env::vars()`)
    /// and fail closed if hostile authority-changing vars or PATH shadowing appear.
    FailOnHostileAmbient = 1,
}

impl AmbientEnvMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ScrubAllAmbient => "scrub-all-ambient",
            Self::FailOnHostileAmbient => "fail-on-hostile-ambient",
        }
    }
}

/// Scrubbed allowlisted environment policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnvPolicy {
    /// Minimal deterministic `PATH` passed to the child (default `"/usr/bin:/bin"`).
    /// Relative entries (`.`, empty segment, non-absolute) are refused.
    pub pinned_path: String,
    /// Explicit allowlisted non-secret `(key, value)` environment variables.
    pub allowlisted_vars: BTreeMap<String, String>,
    /// Private secret bindings injected ONLY into the scrubbed child environment
    /// and NEVER written to receipts, public policy hashes, logs, or excerpts.
    pub secret_bindings: Vec<SecretBinding>,
    /// How ambient inherited state is handled.
    pub ambient_mode: AmbientEnvMode,
    /// Optional explicit ambient snapshot audited under `FailOnHostileAmbient`
    /// (when `None`, inspects the live process environment).
    pub observed_ambient_env: Option<BTreeMap<String, String>>,
}

impl Default for EnvPolicy {
    fn default() -> Self {
        Self {
            pinned_path: "/usr/bin:/bin".to_string(),
            allowlisted_vars: BTreeMap::new(),
            secret_bindings: Vec::new(),
            ambient_mode: AmbientEnvMode::ScrubAllAmbient,
            observed_ambient_env: None,
        }
    }
}

/// Git repository object-hash format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum GitObjectFormat {
    Sha1 = 0,
    Sha256 = 1,
}

impl GitObjectFormat {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sha1 => "sha1",
            Self::Sha256 => "sha256",
        }
    }
}

/// Git hook execution policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum HookPolicy {
    /// Force `-c core.hooksPath=/dev/null` and reject hook config/arg injection.
    Disabled = 0,
    /// Force `-c core.hooksPath=/dev/null`, reject injection, AND fail closed if
    /// any executable hook file exists under `<repo>/.git/hooks/`.
    RefuseIfRepoHooksPresent = 1,
}

impl HookPolicy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::RefuseIfRepoHooksPresent => "refuse-if-repo-hooks-present",
        }
    }
}

/// Git credential and helper policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CredentialPolicy {
    /// Prohibit all credential helpers, askpass scripts, and interactive prompts.
    Prohibited,
    /// Permit ONLY explicitly referenced secret IDs (still prohibits ambient
    /// credential helpers and interactive prompts).
    ScopedSecretReference { allowed_ref_ids: Vec<String> },
}

impl CredentialPolicy {
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Prohibited => "prohibited",
            Self::ScopedSecretReference { .. } => "scoped-secret-reference",
        }
    }
}

/// Explicit Git isolation, object-format, hook, and credential policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitSecurityPolicy {
    pub object_format: GitObjectFormat,
    pub hook_policy: HookPolicy,
    pub credential_policy: CredentialPolicy,
    /// Isolate system/global Git config and attributes (`GIT_CONFIG_NOSYSTEM=1`,
    /// `GIT_ATTR_NOSYSTEM=1`, `GIT_CONFIG_GLOBAL=/dev/null`, `GIT_CONFIG_SYSTEM=/dev/null`).
    pub isolate_system_and_global_config: bool,
    /// Statically inspect `<repo>/.git/config` and refuse hostile directives.
    pub inspect_repo_config: bool,
    /// Disable `core.fsmonitor`, `core.untrackedCache`, `core.symlinks`, `core.sshCommand`,
    /// `core.gitProxy`, `core.pager`, and `protocol.ext.allow=never`.
    pub harden_core_directives: bool,
}

impl Default for GitSecurityPolicy {
    fn default() -> Self {
        Self {
            object_format: GitObjectFormat::Sha1,
            hook_policy: HookPolicy::RefuseIfRepoHooksPresent,
            credential_policy: CredentialPolicy::Prohibited,
            isolate_system_and_global_config: true,
            inspect_repo_config: true,
            harden_core_directives: true,
        }
    }
}

/// Closed set of allowed transport schemes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum TransportSchemePolicy {
    /// No transport allowed at all (offline).
    None = 0,
    /// Local `file://` mirror only (admitted local path).
    LocalFileMirrorOnly = 1,
    /// `https://` only (refuses `http://`, `git://`, `ssh://`, `ext::`, `fd::`).
    HttpsOnly = 2,
    /// `https://` plus loopback `http://127.0.0.1` / `http://[::1]` (for local no-mock tests).
    HttpsOrLoopbackHttp = 3,
}

impl TransportSchemePolicy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::LocalFileMirrorOnly => "local-file-mirror-only",
            Self::HttpsOnly => "https-only",
            Self::HttpsOrLoopbackHttp => "https-or-loopback-http",
        }
    }
}

/// Proxy authority policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProxyPolicy {
    /// All proxies prohibited; refuses ambient/config/arg proxy directives and forces empty `http.proxy=`.
    Prohibited,
    /// Only one explicitly pinned proxy URL is permitted (ambient proxy vars still refused).
    PinnedProxy { proxy_url: String },
}

impl ProxyPolicy {
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Prohibited => "prohibited",
            Self::PinnedProxy { .. } => "pinned-proxy",
        }
    }
}

/// HTTP redirect policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum RedirectPolicy {
    /// Never follow redirects (`-c http.followRedirects=false`).
    Prohibited = 0,
    /// Only initial same-origin HTTPS redirect allowed (`-c http.followRedirects=initial`),
    /// never arbitrary redirect chains.
    InitialOnly = 1,
}

impl RedirectPolicy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Prohibited => "prohibited",
            Self::InitialOnly => "initial-only",
        }
    }
}

/// Network and fetch authority policy reconciled against [`FetchAuthority`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NetworkAuthorityPolicy {
    /// Whether this invocation requests network/transport access at all.
    pub allow_network: bool,
    /// Allowed transport schemes.
    pub scheme_policy: TransportSchemePolicy,
    /// Explicitly pinned allowed remote URL prefixes (when `allow_network` is true).
    pub pinned_endpoints: Vec<String>,
    /// Proxy behavior.
    pub proxy_policy: ProxyPolicy,
    /// HTTP redirect behavior.
    pub redirect_policy: RedirectPolicy,
    /// Hard timeout (ms) for network stall termination & kill-tree drain.
    pub network_stall_timeout_ms: u64,
    /// Git `http.lowSpeedLimit` bytes/sec floor (0 disables Git-side low-speed abort; supervisor still bounds).
    pub low_speed_limit_bytes_per_sec: u32,
    /// Git `http.lowSpeedTime` seconds window.
    pub low_speed_time_secs: u32,
}

impl NetworkAuthorityPolicy {
    /// Strictly offline policy (`protocol.allow=never`, zero proxies, zero redirects).
    #[must_use]
    pub fn offline() -> Self {
        Self {
            allow_network: false,
            scheme_policy: TransportSchemePolicy::None,
            pinned_endpoints: Vec::new(),
            proxy_policy: ProxyPolicy::Prohibited,
            redirect_policy: RedirectPolicy::Prohibited,
            network_stall_timeout_ms: 5_000,
            low_speed_limit_bytes_per_sec: 1,
            low_speed_time_secs: 5,
        }
    }

    /// Pinned-transport HTTPS policy with zero proxies and zero redirects.
    #[must_use]
    pub fn pinned_https(pinned_endpoints: Vec<String>, stall_timeout_ms: u64) -> Self {
        Self {
            allow_network: true,
            scheme_policy: TransportSchemePolicy::HttpsOnly,
            pinned_endpoints,
            proxy_policy: ProxyPolicy::Prohibited,
            redirect_policy: RedirectPolicy::Prohibited,
            network_stall_timeout_ms: stall_timeout_ms,
            low_speed_limit_bytes_per_sec: 1,
            low_speed_time_secs: ((stall_timeout_ms.max(1_000) + 999) / 1_000) as u32,
        }
    }
}

/// Complete execution security policy bound into every supervised invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecSecurityPolicy {
    pub env: EnvPolicy,
    pub git: GitSecurityPolicy,
    pub network: NetworkAuthorityPolicy,
    pub verifier_identity: AuthorityId,
    /// Optional execution timeout override (otherwise bounded by network/default timeout).
    pub command_timeout_ms: u64,
    /// Explicit retry count bounded by `AdmissionContext.budgets().retries()` (default `0`).
    pub max_retries: u16,
}

impl ExecSecurityPolicy {
    #[must_use]
    pub fn offline_default(verifier_identity: AuthorityId) -> Self {
        Self {
            env: EnvPolicy::default(),
            git: GitSecurityPolicy::default(),
            network: NetworkAuthorityPolicy::offline(),
            verifier_identity,
            command_timeout_ms: 15_000,
            max_retries: 0,
        }
    }
}

/// Mutation-testable guard mask; production calls ALWAYS use [`ExecSecurityCheckMask::ALL`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecSecurityCheckMask {
    pub enforce_executable_pinning: bool,
    pub enforce_version_pinning: bool,
    pub enforce_env_scrubbing: bool,
    pub enforce_git_policy: bool,
    pub enforce_network_policy: bool,
    pub enforce_secret_redaction: bool,
}

impl ExecSecurityCheckMask {
    /// All execution-security guards enabled (mandatory for production).
    pub const ALL: Self = Self {
        enforce_executable_pinning: true,
        enforce_version_pinning: true,
        enforce_env_scrubbing: true,
        enforce_git_policy: true,
        enforce_network_policy: true,
        enforce_secret_redaction: true,
    };
}

/// External lifecycle phases for G4 cancellation & fault injection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ExecSecurityPhase {
    ExecutableAdmission = 0,
    VersionProbe = 1,
    CwdAndRepoInspection = 2,
    PolicyCompilation = 3,
    MainProcessExecution = 4,
    PostExecutionStabilityRecheck = 5,
}

impl ExecSecurityPhase {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExecutableAdmission => "executable-admission",
            Self::VersionProbe => "version-probe",
            Self::CwdAndRepoInspection => "cwd-and-repo-inspection",
            Self::PolicyCompilation => "policy-compilation",
            Self::MainProcessExecution => "main-process-execution",
            Self::PostExecutionStabilityRecheck => "post-execution-stability-recheck",
        }
    }
}

/// Closed, severity-ranked refusal rules for execution security.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum ExecSecurityRule {
    // Rank 0 (critical authority/tamper violations)
    ExecutableSwapped = 0,
    ExecutableDigestMismatch = 1,
    SecretLeakPrevented = 2,
    OfflineAuthorityViolation = 3,
    // Rank 1 (path/executable/ownership hijack)
    PathAliasingForbidden = 4,
    UntrustedExecutableSource = 5,
    UnsafeExecutableOwnershipOrMode = 6,
    ExecutableNotRegularFile = 7,
    ExecutableSlotNotAdmitted = 8,
    // Rank 2 (hook / credential / proxy / redirect / transport escalation)
    GitHookForbidden = 9,
    CredentialHelperForbidden = 10,
    ProxyForbidden = 11,
    RedirectForbidden = 12,
    DisallowedTransportScheme = 13,
    UnpinnedNetworkEndpoint = 14,
    // Rank 3 (environment / config / argument injection)
    HostileEnvInjection = 15,
    GitConfigInjection = 16,
    GitObjectFormatMismatch = 17,
    // Rank 4 (version / bounds / runtime failures)
    UnknownExecutableVersion = 18,
    ExecutableVersionOutOfRange = 19,
    NetworkStallTimeout = 20,
    PolicyLimitExceeded = 21,
    CancelledAtPhase = 22,
    SupervisorOrIoFailure = 23,
}

impl ExecSecurityRule {
    /// Deterministic severity rank (`0` = highest priority).
    #[must_use]
    pub const fn severity_rank(self) -> u8 {
        match self {
            Self::ExecutableSwapped
            | Self::ExecutableDigestMismatch
            | Self::SecretLeakPrevented
            | Self::OfflineAuthorityViolation => 0,
            Self::PathAliasingForbidden
            | Self::UntrustedExecutableSource
            | Self::UnsafeExecutableOwnershipOrMode
            | Self::ExecutableNotRegularFile
            | Self::ExecutableSlotNotAdmitted => 1,
            Self::GitHookForbidden
            | Self::CredentialHelperForbidden
            | Self::ProxyForbidden
            | Self::RedirectForbidden
            | Self::DisallowedTransportScheme
            | Self::UnpinnedNetworkEndpoint => 2,
            Self::HostileEnvInjection
            | Self::GitConfigInjection
            | Self::GitObjectFormatMismatch => 3,
            Self::UnknownExecutableVersion
            | Self::ExecutableVersionOutOfRange
            | Self::NetworkStallTimeout
            | Self::PolicyLimitExceeded
            | Self::CancelledAtPhase
            | Self::SupervisorOrIoFailure => 4,
        }
    }

    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::ExecutableSwapped => "exec-swapped",
            Self::ExecutableDigestMismatch => "exec-digest-mismatch",
            Self::SecretLeakPrevented => "exec-secret-leak-prevented",
            Self::OfflineAuthorityViolation => "exec-offline-authority-violation",
            Self::PathAliasingForbidden => "exec-path-aliasing-forbidden",
            Self::UntrustedExecutableSource => "exec-untrusted-source",
            Self::UnsafeExecutableOwnershipOrMode => "exec-unsafe-ownership-or-mode",
            Self::ExecutableNotRegularFile => "exec-not-regular-file",
            Self::ExecutableSlotNotAdmitted => "exec-slot-not-admitted",
            Self::GitHookForbidden => "exec-git-hook-forbidden",
            Self::CredentialHelperForbidden => "exec-credential-helper-forbidden",
            Self::ProxyForbidden => "exec-proxy-forbidden",
            Self::RedirectForbidden => "exec-redirect-forbidden",
            Self::DisallowedTransportScheme => "exec-disallowed-transport-scheme",
            Self::UnpinnedNetworkEndpoint => "exec-unpinned-network-endpoint",
            Self::HostileEnvInjection => "exec-hostile-env-injection",
            Self::GitConfigInjection => "exec-git-config-injection",
            Self::GitObjectFormatMismatch => "exec-git-object-format-mismatch",
            Self::UnknownExecutableVersion => "exec-unknown-version",
            Self::ExecutableVersionOutOfRange => "exec-version-out-of-range",
            Self::NetworkStallTimeout => "exec-network-stall-timeout",
            Self::PolicyLimitExceeded => "exec-policy-limit-exceeded",
            Self::CancelledAtPhase => "exec-cancelled-at-phase",
            Self::SupervisorOrIoFailure => "exec-supervisor-or-io-failure",
        }
    }
}

/// One redacted, severity-ranked refusal item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankedRefusal {
    pub severity_rank: u8,
    pub rule: ExecSecurityRule,
    pub field: String,
    pub message: String,
}

/// Bounded, deterministically ranked collection of execution-security refusals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecSecurityRefusalReport {
    pub refusals: Vec<RankedRefusal>,
    pub truncated_count: u64,
    pub drain_status: Option<DrainStatus>,
    pub cancelled_phase: Option<ExecSecurityPhase>,
}

impl ExecSecurityRefusalReport {
    #[must_use]
    pub fn single(
        rule: ExecSecurityRule,
        field: impl Into<String>,
        message: impl Into<String>,
        secrets: &[String],
        redact: bool,
    ) -> Self {
        let mut collector = RefusalCollector::new(secrets, redact);
        collector.push(rule, field, message);
        collector.into_report(None, None)
    }

    #[must_use]
    pub fn has_rule(&self, rule: ExecSecurityRule) -> bool {
        self.refusals.iter().any(|r| r.rule == rule)
    }

    #[must_use]
    pub fn primary_rule(&self) -> Option<ExecSecurityRule> {
        self.refusals.first().map(|r| r.rule)
    }
}

impl fmt::Display for ExecSecurityRefusalReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "execution security refused ({} finding(s), {} truncated)",
            self.refusals.len(),
            self.truncated_count
        )?;
        for item in self.refusals.iter().take(4) {
            write!(
                f,
                "; [rank={} {}] {}: {}",
                item.severity_rank,
                item.rule.code(),
                item.field,
                item.message
            )?;
        }
        Ok(())
    }
}

impl std::error::Error for ExecSecurityRefusalReport {}

struct RefusalCollector<'a> {
    items: Vec<RankedRefusal>,
    truncated_count: u64,
    secrets: &'a [String],
    redact: bool,
}

impl<'a> RefusalCollector<'a> {
    fn new(secrets: &'a [String], redact: bool) -> Self {
        Self {
            items: Vec::new(),
            truncated_count: 0,
            secrets,
            redact,
        }
    }

    fn push(&mut self, rule: ExecSecurityRule, field: impl Into<String>, msg: impl Into<String>) {
        let clean_field = sanitize_text(&field.into(), self.secrets, self.redact, 128);
        let clean_msg = sanitize_text(&msg.into(), self.secrets, self.redact, 384);
        let item = RankedRefusal {
            severity_rank: rule.severity_rank(),
            rule,
            field: clean_field,
            message: clean_msg,
        };
        if self.items.len() >= MAX_RANKED_REFUSALS {
            // Keep highest-severity items bounded.
            self.items.sort_by(|a, b| {
                a.severity_rank
                    .cmp(&b.severity_rank)
                    .then_with(|| (a.rule as u8).cmp(&(b.rule as u8)))
                    .then_with(|| a.field.cmp(&b.field))
                    .then_with(|| a.message.cmp(&b.message))
            });
            if let Some(last) = self.items.last() {
                if item.severity_rank < last.severity_rank {
                    self.items.pop();
                    self.items.push(item);
                }
            }
            self.truncated_count = self.truncated_count.saturating_add(1);
        } else {
            self.items.push(item);
        }
    }

    fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    fn into_report(
        mut self,
        drain_status: Option<DrainStatus>,
        cancelled_phase: Option<ExecSecurityPhase>,
    ) -> ExecSecurityRefusalReport {
        self.items.sort_by(|a, b| {
            a.severity_rank
                .cmp(&b.severity_rank)
                .then_with(|| (a.rule as u8).cmp(&(b.rule as u8)))
                .then_with(|| a.field.cmp(&b.field))
                .then_with(|| a.message.cmp(&b.message))
        });
        self.items
            .dedup_by(|a, b| a.rule == b.rule && a.field == b.field && a.message == b.message);
        ExecSecurityRefusalReport {
            refusals: self.items,
            truncated_count: self.truncated_count,
            drain_status,
            cancelled_phase,
        }
    }
}

/// Bounded structured security event recorded in receipts (strictly zero secrets).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecSecurityEvent {
    pub sequence: u64,
    pub phase: ExecSecurityPhase,
    pub detail: String,
}

/// Public Git policy summary bound into receipts and G5 policy digests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicGitPolicySummary {
    pub object_format: GitObjectFormat,
    pub hook_policy: HookPolicy,
    pub credential_policy: &'static str,
    pub allowed_credential_ref_ids: Vec<String>,
    pub isolate_system_and_global_config: bool,
    pub inspect_repo_config: bool,
    pub harden_core_directives: bool,
}

/// Public network policy summary bound into receipts and G5 policy digests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicNetworkPolicySummary {
    pub fetch_authority_offline: bool,
    pub allow_network: bool,
    pub scheme_policy: TransportSchemePolicy,
    pub pinned_endpoints: Vec<String>,
    pub proxy_policy: &'static str,
    pub pinned_proxy_url: Option<String>,
    pub redirect_policy: RedirectPolicy,
    pub network_stall_timeout_ms: u64,
}

/// Replayable, content-addressed public receipt binding executable identity,
/// scrubbed environment keys, secret references ONLY (never secret values),
/// Git/network policy, and supervisor receipt hash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecSecurityReceipt {
    pub schema: &'static str,
    pub command_class: CommandClass,
    pub executable_slot: ExecutableSlot,
    pub executable_sha256: [u8; 32],
    pub executable_authority_id: AuthorityId,
    pub executable_version: String,
    pub trust_source: TrustSource,
    pub cwd_capability_id: AuthorityId,
    pub pinned_path: String,
    /// Public non-secret allowlisted env keys (sorted).
    pub allowlisted_env_keys: Vec<String>,
    /// Public secret references ONLY (`reference_id`, `class`, `env_key` — NEVER values).
    pub secret_references: Vec<SecretReference>,
    pub git_policy: PublicGitPolicySummary,
    pub network_policy: PublicNetworkPolicySummary,
    /// Deterministic G5 digest of the public policy + executable identity.
    /// Mathematically invariant to secret values!
    pub policy_digest: [u8; 32],
    pub supervisor_receipt_hash: [u8; 32],
    pub version_probe_receipt_hash: [u8; 32],
    /// Deterministic domain-separated SHA-256 over all public receipt fields.
    pub receipt_hash: [u8; 32],
}

/// Complete output of one security-admitted supervised process run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SecureExecResult {
    pub supervised: SupervisedRunResult,
    pub receipt: ExecSecurityReceipt,
    pub events: Vec<ExecSecurityEvent>,
    pub dropped_events: u64,
}

/// Authoritative request to run one pinned command under execution security policy.
#[derive(Debug)]
pub struct SecureCommandRequest<'a> {
    pub executable: &'a mut AdmittedExecutable,
    /// Descriptor-bound admitted working directory capability.
    pub cwd: &'a mut AdmittedPathCapability,
    /// Optional descriptor-bound Git repository capability (inspected for
    /// `.git/config`, hooks, and object format when present or when `cwd` is a repo).
    pub git_repo: Option<&'a mut AdmittedPathCapability>,
    /// Caller-supplied command arguments (scanned for injection; Git hardening flags
    /// are prepended before these arguments for `ExecutableSlot::Git`).
    pub args: &'a [&'a str],
    /// Optional remote URL target for network/scheme/endpoint admission checks.
    pub remote_target: Option<&'a str>,
}

/// Forbidden authority-changing environment variable names (exact match, ASCII
/// case-insensitive for proxy/linker/shell/Git variables).
const FORBIDDEN_ENV_KEYS_UPPER: &[&str] = &[
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "LD_AUDIT",
    "LD_DEBUG",
    "LD_DYNAMIC_WEAK",
    "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH",
    "DYLD_FRAMEWORK_PATH",
    "DYLD_FORCE_FLAT_NAMESPACE",
    "BASH_ENV",
    "ENV",
    "CDPATH",
    "IFS",
    "PROMPT_COMMAND",
    "SHELLOPTS",
    "BASHOPTS",
    "ZDOTDIR",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "NODE_OPTIONS",
    "RUBYOPT",
    "PERL5OPT",
    "RUSTC_WRAPPER",
    "RUSTC_WORKSPACE_WRAPPER",
    "CARGO_BUILD_RUSTC_WRAPPER",
    "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER",
    "SSH_ASKPASS",
    "SSH_ASKPASS_REQUIRE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "FTP_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "CURL_CA_BUNDLE",
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_NAMESPACE",
    "GIT_PREFIX",
    "GIT_REPLACE_REF_BASE",
    "GIT_SHALLOW_FILE",
    "GIT_CEILING_DIRECTORIES",
    "GIT_DISCOVERY_ACROSS_FILESYSTEM",
    "GIT_CONFIG",
    "GIT_CONFIG_COUNT",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_GLOBAL",
    "GIT_CONFIG_SYSTEM",
    "GIT_CONFIG_NOSYSTEM",
    "GIT_ATTR_NOSYSTEM",
    "GIT_ATTR_SOURCE",
    "GIT_TEMPLATE_DIR",
    "GIT_DEFAULT_HASH",
    "GIT_DEFAULT_REF_FORMAT",
    "GIT_REFERENCE_BACKEND",
    "GIT_EXEC_PATH",
    "GIT_EXTERNAL_DIFF",
    "GIT_ASKPASS",
    "GIT_SSH",
    "GIT_SSH_COMMAND",
    "GIT_PROXY_COMMAND",
    "GIT_ALLOW_PROTOCOL",
    "GIT_PROTOCOL_FROM_USER",
    "GIT_TERMINAL_PROMPT",
    "GIT_QUARANTINE_PATH",
    "GIT_SSL_NO_VERIFY",
    "GIT_HTTP_PROXY_AUTHMETHOD",
    "GIT_CONFIG_KEY_0",
    "GIT_CONFIG_VALUE_0",
];

/// Dangerous `.git/config` keys that can execute arbitrary commands, bypass hooks,
/// inject credentials/proxies/redirects, or redirect config via includes.
const DANGEROUS_GIT_CONFIG_KEYS: &[&str] = &[
    "core.hookspath",
    "core.fsmonitor",
    "core.sshcommand",
    "core.gitproxy",
    "core.askpass",
    "core.editor",
    "core.pager",
    "core.alternate",
    "credential.helper",
    "http.proxy",
    "https.proxy",
    "http.sslverify",
    "http.sslcainfo",
    "http.sslcapath",
    "http.extraheader",
    "diff.external",
    "include.path",
];

/// Admit a pinned executable: verifies absolute path (no PATH aliasing),
/// descriptor-bound identity & safe ownership/mode, open-descriptor SHA-256,
/// expected digest (if supplied), and supervised version probe within range.
///
/// Production entrypoint (uses [`ExecSecurityCheckMask::ALL`]).
pub fn admit_executable(
    context: &AdmissionContext,
    spec: &PinnedExecutableSpec,
    anchor_root: Option<&AdmittedPathCapability>,
    verifier_identity: AuthorityId,
    cancel_check: &mut dyn FnMut() -> bool,
) -> Result<AdmittedExecutable, ExecSecurityRefusalReport> {
    admit_executable_with_hooks(
        context,
        spec,
        anchor_root,
        verifier_identity,
        ExecSecurityCheckMask::ALL,
        cancel_check,
        &mut |_| Ok(()),
    )
}

/// Full executable admission with explicit [`ExecSecurityCheckMask`] and G4 phase hook.
#[allow(clippy::too_many_lines)]
pub fn admit_executable_with_hooks<H>(
    context: &AdmissionContext,
    spec: &PinnedExecutableSpec,
    anchor_root: Option<&AdmittedPathCapability>,
    verifier_identity: AuthorityId,
    mask: ExecSecurityCheckMask,
    cancel_check: &mut dyn FnMut() -> bool,
    phase_hook: &mut H,
) -> Result<AdmittedExecutable, ExecSecurityRefusalReport>
where
    H: FnMut(ExecSecurityPhase) -> Result<(), ExecSecurityRefusalReport>,
{
    let no_secrets: Vec<String> = Vec::new();
    let mut refusals = RefusalCollector::new(&no_secrets, mask.enforce_secret_redaction);

    if cancel_check() {
        return Err(ExecSecurityRefusalReport {
            refusals: vec![RankedRefusal {
                severity_rank: ExecSecurityRule::CancelledAtPhase.severity_rank(),
                rule: ExecSecurityRule::CancelledAtPhase,
                field: "phase".to_string(),
                message: "cancelled before executable admission".to_string(),
            }],
            truncated_count: 0,
            drain_status: None,
            cancelled_phase: Some(ExecSecurityPhase::ExecutableAdmission),
        });
    }
    phase_hook(ExecSecurityPhase::ExecutableAdmission)?;

    // 1. Check executable slot admitted by AdmissionContext.
    if mask.enforce_executable_pinning {
        let slot_admitted = context
            .executable_capabilities()
            .iter()
            .any(|c| c.slot() == spec.slot);
        if !slot_admitted {
            refusals.push(
                ExecSecurityRule::ExecutableSlotNotAdmitted,
                "executable.slot",
                format!(
                    "executable slot {:?} is not admitted by AdmissionContext",
                    spec.slot
                ),
            );
        }

        // 2. Reject untrusted ambient PATH source and relative/bare paths.
        if spec.trust_source == TrustSource::AmbientPathUntrusted {
            refusals.push(
                ExecSecurityRule::UntrustedExecutableSource,
                "executable.trust_source",
                "ambient PATH trust source is refused for authoritative execution",
            );
        }
        if !spec.path.is_absolute() {
            refusals.push(
                ExecSecurityRule::PathAliasingForbidden,
                "executable.path",
                format!(
                    "relative or bare executable path '{}' is forbidden (PATH aliasing)",
                    spec.path.display()
                ),
            );
        }
    }

    if !refusals.is_empty() {
        return Err(refusals.into_report(None, None));
    }

    // 3. Admit executable file via descriptor-bound path admission.
    let mut path_policy = PathAdmissionPolicy::default();
    if mask.enforce_executable_pinning {
        path_policy.ownership = OwnershipPolicy {
            allowed_uids: if !spec.allowed_uids.is_empty() {
                spec.allowed_uids.clone()
            } else if spec.trust_source == TrustSource::SystemFixedRoot {
                vec![0]
            } else {
                Vec::new()
            },
            forbid_world_writable: true,
            forbid_group_writable: true,
            forbid_setuid_setgid: true,
            // SystemFixedRoot binaries on Debian/Ubuntu (e.g. /usr/bin/git <-> /usr/lib/git-core/git)
            // may be root-owned distro hardlinks; operator/workspace pins forbid hardlinks.
            forbid_multiple_hardlinks: spec.trust_source != TrustSource::SystemFixedRoot,
        };
    } else {
        path_policy.ownership = OwnershipPolicy {
            allowed_uids: Vec::new(),
            forbid_world_writable: false,
            forbid_group_writable: false,
            forbid_setuid_setgid: false,
            forbid_multiple_hardlinks: false,
        };
    }

    let mut path_log = BoundedAdmissionLog::default();
    let req = PathAdmissionRequest {
        role: LocationRole::Source,
        expected_kind: ExpectedKind::RegularFile,
        path: &spec.path,
        logical_name: slot_label(spec.slot),
        containment_root: anchor_root,
        policy: path_policy,
    };

    let mut cap = match admit_path(&req, &mut path_log, cancel_check) {
        Ok(c) => c,
        Err(e) => {
            let rule = map_path_error_to_exec_rule(e.rule);
            return Err(ExecSecurityRefusalReport::single(
                rule,
                "executable.path",
                e.to_string(),
                &no_secrets,
                mask.enforce_secret_redaction,
            ));
        }
    };

    // 4. Verify Unix execute bit is present and ownership/mode invariants hold.
    if mask.enforce_executable_pinning {
        #[cfg(unix)]
        {
            let mode = cap.identity().mode & 0o7777;
            if (mode & 0o111) == 0 {
                return Err(ExecSecurityRefusalReport::single(
                    ExecSecurityRule::UnsafeExecutableOwnershipOrMode,
                    "executable.mode",
                    format!("executable lacks execute permission bit (mode 0o{mode:04o})"),
                    &no_secrets,
                    mask.enforce_secret_redaction,
                ));
            }
        }
    }

    // 5. Compute streaming SHA-256 directly over the admitted open descriptor.
    let content_sha256 =
        hash_open_file_bounded(cap.descriptor(), MAX_EXEC_FILE_BYTES).map_err(|msg| {
            ExecSecurityRefusalReport::single(
                ExecSecurityRule::SupervisorOrIoFailure,
                "executable.digest",
                msg,
                &no_secrets,
                mask.enforce_secret_redaction,
            )
        })?;

    if mask.enforce_executable_pinning {
        if let Some(expected) = spec.expected_sha256 {
            if expected != content_sha256 {
                return Err(ExecSecurityRefusalReport::single(
                    ExecSecurityRule::ExecutableDigestMismatch,
                    "executable.sha256",
                    format!(
                        "pinned executable digest mismatch: expected {}, observed {}",
                        hex_prefix(&expected),
                        hex_prefix(&content_sha256)
                    ),
                    &no_secrets,
                    mask.enforce_secret_redaction,
                ));
            }
        }
    }

    // 6. Probe executable version through the bounded process supervisor.
    if cancel_check() {
        return Err(ExecSecurityRefusalReport {
            refusals: vec![RankedRefusal {
                severity_rank: ExecSecurityRule::CancelledAtPhase.severity_rank(),
                rule: ExecSecurityRule::CancelledAtPhase,
                field: "phase".to_string(),
                message: "cancelled before executable version probe".to_string(),
            }],
            truncated_count: 0,
            drain_status: None,
            cancelled_phase: Some(ExecSecurityPhase::VersionProbe),
        });
    }
    phase_hook(ExecSecurityPhase::VersionProbe)?;

    let (version, version_probe_receipt_hash) = if mask.enforce_version_pinning {
        probe_executable_version(context, &cap, spec, verifier_identity, mask, cancel_check)?
    } else {
        (
            ParsedSemVer {
                major: 0,
                minor: 0,
                patch: 0,
                raw_line: "version-pinning-bypassed".to_string(),
            },
            [0u8; 32],
        )
    };

    // 7. Re-verify stability after version probe so executable cannot swap between probe and admission.
    if mask.enforce_executable_pinning {
        verify_executable_unchanged(
            &mut cap,
            &content_sha256,
            &no_secrets,
            mask.enforce_secret_redaction,
            cancel_check,
        )?;
    }

    let authority_bytes =
        compute_executable_authority_bytes(spec.slot, &content_sha256, spec.trust_source, &version);
    let executable_authority_id = AuthorityId::try_from_bytes(authority_bytes).map_err(|e| {
        ExecSecurityRefusalReport::single(
            ExecSecurityRule::SupervisorOrIoFailure,
            "executable.authority_id",
            format!("failed to derive executable AuthorityId: {e:?}"),
            &no_secrets,
            mask.enforce_secret_redaction,
        )
    })?;

    Ok(AdmittedExecutable {
        slot: spec.slot,
        capability: cap,
        content_sha256,
        executable_authority_id,
        version,
        trust_source: spec.trust_source,
        version_probe_receipt_hash,
    })
}

/// Compile public policy digest deterministically (G5 replay).
///
/// Guarantees strict secret non-interference: only [`SecretReference`] metadata
/// (`reference_id`, `class`, `env_key`) enters the digest, never `secret_value`.
#[must_use]
pub fn compute_public_policy_digest(
    context: &AdmissionContext,
    executable: &AdmittedExecutable,
    policy: &ExecSecurityPolicy,
) -> [u8; 32] {
    let mut buf = Vec::with_capacity(512);
    buf.extend_from_slice(EXEC_POLICY_DOMAIN.as_bytes());
    buf.push(0);
    buf.extend_from_slice(EXEC_SECURITY_SCHEMA.as_bytes());
    buf.push(context.command() as u8);
    buf.push(executable.slot as u8);
    buf.extend_from_slice(&executable.content_sha256);
    buf.extend_from_slice(executable.executable_authority_id.as_bytes());
    buf.push(executable.trust_source as u8);
    append_len_prefixed(&mut buf, executable.version.canonical_string().as_bytes());

    // Environment policy (public keys/values + secret references ONLY, NEVER secret values).
    append_len_prefixed(&mut buf, policy.env.pinned_path.as_bytes());
    buf.push(policy.env.ambient_mode as u8);
    buf.extend_from_slice(&(policy.env.allowlisted_vars.len() as u32).to_le_bytes());
    for (k, v) in &policy.env.allowlisted_vars {
        append_len_prefixed(&mut buf, k.as_bytes());
        append_len_prefixed(&mut buf, v.as_bytes());
    }
    let mut refs: Vec<&SecretReference> = policy
        .env
        .secret_bindings
        .iter()
        .map(|b| &b.reference)
        .collect();
    refs.sort();
    buf.extend_from_slice(&(refs.len() as u32).to_le_bytes());
    for r in refs {
        append_len_prefixed(&mut buf, r.reference_id.as_bytes());
        buf.push(r.class as u8);
        append_len_prefixed(&mut buf, r.env_key.as_bytes());
    }

    // Git policy.
    buf.push(policy.git.object_format as u8);
    buf.push(policy.git.hook_policy as u8);
    append_len_prefixed(&mut buf, policy.git.credential_policy.as_str().as_bytes());
    if let CredentialPolicy::ScopedSecretReference { allowed_ref_ids } =
        &policy.git.credential_policy
    {
        let mut sorted = allowed_ref_ids.clone();
        sorted.sort();
        buf.extend_from_slice(&(sorted.len() as u32).to_le_bytes());
        for id in sorted {
            append_len_prefixed(&mut buf, id.as_bytes());
        }
    }
    buf.push(u8::from(policy.git.isolate_system_and_global_config));
    buf.push(u8::from(policy.git.inspect_repo_config));
    buf.push(u8::from(policy.git.harden_core_directives));

    // Network policy.
    let fetch_offline = matches!(context.fetch(), FetchAuthority::Offline);
    buf.push(u8::from(fetch_offline));
    buf.push(u8::from(policy.network.allow_network));
    buf.push(policy.network.scheme_policy as u8);
    let mut eps = policy.network.pinned_endpoints.clone();
    eps.sort();
    buf.extend_from_slice(&(eps.len() as u32).to_le_bytes());
    for ep in eps {
        append_len_prefixed(&mut buf, ep.as_bytes());
    }
    append_len_prefixed(&mut buf, policy.network.proxy_policy.as_str().as_bytes());
    if let ProxyPolicy::PinnedProxy { proxy_url } = &policy.network.proxy_policy {
        append_len_prefixed(&mut buf, proxy_url.as_bytes());
    }
    buf.push(policy.network.redirect_policy as u8);
    buf.extend_from_slice(&policy.network.network_stall_timeout_ms.to_le_bytes());
    buf.extend_from_slice(&policy.network.low_speed_limit_bytes_per_sec.to_le_bytes());
    buf.extend_from_slice(&policy.network.low_speed_time_secs.to_le_bytes());
    buf.extend_from_slice(policy.verifier_identity.as_bytes());
    sha256(&buf)
}

/// Execute one pinned command through the full execution-security policy and
/// bounded process supervisor (`ExecSecurityCheckMask::ALL`).
pub fn execute_secure_command(
    context: &AdmissionContext,
    request: &mut SecureCommandRequest<'_>,
    policy: &ExecSecurityPolicy,
    cancel_check: &mut dyn FnMut() -> bool,
) -> Result<SecureExecResult, ExecSecurityRefusalReport> {
    execute_secure_command_with_hooks(
        context,
        request,
        policy,
        ExecSecurityCheckMask::ALL,
        cancel_check,
        &mut |_| Ok(()),
        &mut |_| Ok(()),
    )
}

/// Full execution-security entrypoint with [`ExecSecurityCheckMask`], G4 phase
/// hook, and G4 supervisor fault hook.
#[allow(clippy::too_many_lines)]
pub fn execute_secure_command_with_hooks<PH, FH>(
    context: &AdmissionContext,
    request: &mut SecureCommandRequest<'_>,
    policy: &ExecSecurityPolicy,
    mask: ExecSecurityCheckMask,
    cancel_check: &mut dyn FnMut() -> bool,
    phase_hook: &mut PH,
    supervisor_fault_hook: &mut FH,
) -> Result<SecureExecResult, ExecSecurityRefusalReport>
where
    PH: FnMut(ExecSecurityPhase) -> Result<(), ExecSecurityRefusalReport>,
    FH: FnMut(
        SupervisorFaultPoint,
    ) -> Result<(), super::constellation_process_supervisor::SupervisorError>,
{
    let secrets: Vec<String> = policy
        .env
        .secret_bindings
        .iter()
        .filter(|b| !b.secret_value.is_empty())
        .map(|b| b.secret_value.clone())
        .collect();

    let mut events = SecurityEventRecorder::new(&secrets, mask.enforce_secret_redaction);
    let mut refusals = RefusalCollector::new(&secrets, mask.enforce_secret_redaction);

    // 1. Check cancellation + executable pre-use stability & digest.
    if cancel_check() {
        return Err(cancelled_report(
            ExecSecurityPhase::ExecutableAdmission,
            None,
        ));
    }
    phase_hook(ExecSecurityPhase::ExecutableAdmission)?;
    events.push(
        ExecSecurityPhase::ExecutableAdmission,
        "verifying pinned executable stability before execution",
    );

    if mask.enforce_executable_pinning {
        let slot_admitted = context
            .executable_capabilities()
            .iter()
            .any(|c| c.slot() == request.executable.slot);
        if !slot_admitted {
            refusals.push(
                ExecSecurityRule::ExecutableSlotNotAdmitted,
                "executable.slot",
                format!(
                    "executable slot {:?} not admitted by AdmissionContext",
                    request.executable.slot
                ),
            );
        }
        if request.executable.trust_source == TrustSource::AmbientPathUntrusted {
            refusals.push(
                ExecSecurityRule::UntrustedExecutableSource,
                "executable.trust_source",
                "ambient PATH executable cannot execute authoritatively",
            );
        }
        if let Err(swap_err) = verify_executable_unchanged(
            &mut request.executable.capability,
            &request.executable.content_sha256,
            &secrets,
            mask.enforce_secret_redaction,
            cancel_check,
        ) {
            for r in swap_err.refusals {
                refusals.push(r.rule, r.field, r.message);
            }
        }
    }

    // 2. Inspect CWD stability & optional Git repository config/hooks/objectFormat.
    if cancel_check() {
        return Err(cancelled_report(
            ExecSecurityPhase::CwdAndRepoInspection,
            None,
        ));
    }
    phase_hook(ExecSecurityPhase::CwdAndRepoInspection)?;
    events.push(
        ExecSecurityPhase::CwdAndRepoInspection,
        "verifying cwd capability and repository security invariants",
    );

    if request.cwd.expected_kind() != ExpectedKind::Directory {
        refusals.push(
            ExecSecurityRule::UnsafeExecutableOwnershipOrMode,
            "cwd",
            "explicit cwd capability must be a directory",
        );
    } else {
        let mut path_log = BoundedAdmissionLog::default();
        if let Err(e) = request.cwd.verify_stability(&mut path_log, cancel_check) {
            refusals.push(
                ExecSecurityRule::ExecutableSwapped,
                "cwd",
                format!("cwd stability verification failed: {e}"),
            );
        }
    }

    if let Some(repo_cap) = request.git_repo.as_deref_mut() {
        let mut path_log = BoundedAdmissionLog::default();
        if let Err(e) = repo_cap.verify_stability(&mut path_log, cancel_check) {
            refusals.push(
                ExecSecurityRule::ExecutableSwapped,
                "git_repo",
                format!("repository stability verification failed: {e}"),
            );
        } else if mask.enforce_git_policy {
            inspect_git_repository_security(repo_cap.path(), &policy.git, &mut refusals);
        }
    } else if request.executable.slot == ExecutableSlot::Git
        && mask.enforce_git_policy
        && request.cwd.path().join(".git").exists()
    {
        inspect_git_repository_security(request.cwd.path(), &policy.git, &mut refusals);
    }

    // 3. Policy compilation: environment scrubbing, Git arg hardening, network reconciliation.
    if cancel_check() {
        return Err(cancelled_report(ExecSecurityPhase::PolicyCompilation, None));
    }
    phase_hook(ExecSecurityPhase::PolicyCompilation)?;
    events.push(
        ExecSecurityPhase::PolicyCompilation,
        "compiling scrubbed environment, Git hardening, and network authority",
    );

    if request.args.len() > MAX_INVOCATION_ARGS {
        refusals.push(
            ExecSecurityRule::PolicyLimitExceeded,
            "args",
            format!(
                "argument count {} exceeds cap {}",
                request.args.len(),
                MAX_INVOCATION_ARGS
            ),
        );
    }

    let mut compiled_env = compile_scrubbed_env(&policy.env, &policy.git, mask, &mut refusals);

    validate_network_policy(
        context,
        &policy.network,
        request.remote_target,
        request.args,
        mask,
        &mut refusals,
    );

    let mut final_args: Vec<String> = Vec::new();
    if request.executable.slot == ExecutableSlot::Git {
        if mask.enforce_git_policy {
            validate_git_args(request.args, &policy.git, &policy.network, &mut refusals);
            append_git_hardening(
                &policy.git,
                &policy.network,
                context.fetch(),
                &mut compiled_env,
                &mut final_args,
            );
        }
    }
    for &arg in request.args {
        // Ensure no secret material was accidentally placed in public CLI arguments!
        if mask.enforce_secret_redaction {
            for s in &secrets {
                if !s.is_empty() && arg.contains(s.as_str()) {
                    refusals.push(
                        ExecSecurityRule::SecretLeakPrevented,
                        "args",
                        "secret value must never appear in CLI arguments; use SecretBinding",
                    );
                }
            }
        }
        final_args.push(arg.to_string());
    }

    if !refusals.is_empty() {
        return Err(refusals.into_report(None, None));
    }

    // 4. Execute through the bounded process supervisor (`constellation_process_supervisor`).
    if cancel_check() {
        return Err(cancelled_report(
            ExecSecurityPhase::MainProcessExecution,
            None,
        ));
    }
    phase_hook(ExecSecurityPhase::MainProcessExecution)?;
    events.push(
        ExecSecurityPhase::MainProcessExecution,
        "invoking bounded process supervisor under pinned policy",
    );

    let mut sup_policy = SupervisorPolicy::from_context(context, policy.verifier_identity);
    let effective_timeout_ms = if policy.network.allow_network {
        policy
            .command_timeout_ms
            .min(policy.network.network_stall_timeout_ms)
            .max(1)
    } else {
        policy.command_timeout_ms.max(1)
    };
    sup_policy.timeout_ms = effective_timeout_ms;
    sup_policy.max_retries = policy.max_retries.min(context.budgets().retries());
    sup_policy.redacted_secrets = secrets.clone();

    let arg_refs: Vec<&str> = final_args.iter().map(String::as_str).collect();
    let env_refs: Vec<(&str, &str)> = compiled_env
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let invocation = SupervisedInvocation {
        executable_slot: request.executable.slot,
        executable_path: request.executable.capability.path(),
        args: &arg_refs,
        cwd: request.cwd.path(),
        env_allowlist: &env_refs,
    };

    let sup_mask = SupervisorCheckMask {
        enforce_secret_redaction: mask.enforce_secret_redaction,
        ..SupervisorCheckMask::ALL
    };

    let supervised = run_supervised_with_hooks(
        context,
        &invocation,
        &sup_policy,
        sup_mask,
        cancel_check,
        supervisor_fault_hook,
    )
    .map_err(|err| {
        ExecSecurityRefusalReport::single(
            ExecSecurityRule::SupervisorOrIoFailure,
            "supervisor",
            err.to_string(),
            &secrets,
            mask.enforce_secret_redaction,
        )
    })?;

    // Check cancellation or network stall timeout outcomes from supervisor.
    match supervised.receipt.outcome {
        ProcessOutcome::Cancelled => {
            return Err(cancelled_report(
                ExecSecurityPhase::MainProcessExecution,
                Some(supervised.receipt.drain_status),
            ));
        }
        ProcessOutcome::TimedOut { .. }
            if policy.network.allow_network || request.remote_target.is_some() =>
        {
            let mut rep = ExecSecurityRefusalReport::single(
                ExecSecurityRule::NetworkStallTimeout,
                "network.stall_timeout",
                format!(
                    "network operation stalled and was terminated after {}ms (drain={})",
                    effective_timeout_ms,
                    supervised.receipt.drain_status.as_str()
                ),
                &secrets,
                mask.enforce_secret_redaction,
            );
            rep.drain_status = Some(supervised.receipt.drain_status);
            return Err(rep);
        }
        _ => {}
    }

    // 5. Post-execution stability recheck (catches mid-flight executable swap).
    if cancel_check() {
        return Err(cancelled_report(
            ExecSecurityPhase::PostExecutionStabilityRecheck,
            Some(supervised.receipt.drain_status),
        ));
    }
    phase_hook(ExecSecurityPhase::PostExecutionStabilityRecheck)?;
    events.push(
        ExecSecurityPhase::PostExecutionStabilityRecheck,
        "re-verifying pinned executable stability post-execution",
    );

    if mask.enforce_executable_pinning {
        verify_executable_unchanged(
            &mut request.executable.capability,
            &request.executable.content_sha256,
            &secrets,
            mask.enforce_secret_redaction,
            cancel_check,
        )?;
    }

    // 6. Build deterministic, secret-free public receipt (G5 replayable).
    let policy_digest = compute_public_policy_digest(context, request.executable, policy);
    let cwd_capability_id =
        AuthorityId::try_from_bytes(request.cwd.capability_id()).map_err(|e| {
            ExecSecurityRefusalReport::single(
                ExecSecurityRule::SupervisorOrIoFailure,
                "cwd.capability_id",
                format!("invalid cwd capability id: {e:?}"),
                &secrets,
                mask.enforce_secret_redaction,
            )
        })?;

    let allowlisted_env_keys: Vec<String> = policy.env.allowlisted_vars.keys().cloned().collect();
    let mut secret_references: Vec<SecretReference> = policy
        .env
        .secret_bindings
        .iter()
        .map(|b| b.reference.clone())
        .collect();
    secret_references.sort();

    let allowed_credential_ref_ids = match &policy.git.credential_policy {
        CredentialPolicy::Prohibited => Vec::new(),
        CredentialPolicy::ScopedSecretReference { allowed_ref_ids } => {
            let mut s = allowed_ref_ids.clone();
            s.sort();
            s
        }
    };
    let git_summary = PublicGitPolicySummary {
        object_format: policy.git.object_format,
        hook_policy: policy.git.hook_policy,
        credential_policy: policy.git.credential_policy.as_str(),
        allowed_credential_ref_ids,
        isolate_system_and_global_config: policy.git.isolate_system_and_global_config,
        inspect_repo_config: policy.git.inspect_repo_config,
        harden_core_directives: policy.git.harden_core_directives,
    };

    let mut pinned_endpoints = policy.network.pinned_endpoints.clone();
    pinned_endpoints.sort();
    let pinned_proxy_url = match &policy.network.proxy_policy {
        ProxyPolicy::Prohibited => None,
        ProxyPolicy::PinnedProxy { proxy_url } => Some(proxy_url.clone()),
    };
    let net_summary = PublicNetworkPolicySummary {
        fetch_authority_offline: matches!(context.fetch(), FetchAuthority::Offline),
        allow_network: policy.network.allow_network,
        scheme_policy: policy.network.scheme_policy,
        pinned_endpoints,
        proxy_policy: policy.network.proxy_policy.as_str(),
        pinned_proxy_url,
        redirect_policy: policy.network.redirect_policy,
        network_stall_timeout_ms: policy.network.network_stall_timeout_ms,
    };

    let receipt_hash = compute_receipt_hash(
        context.command(),
        request.executable,
        cwd_capability_id,
        &policy_digest,
        &supervised.receipt.receipt_hash,
        &request.executable.version_probe_receipt_hash,
    );

    let receipt = ExecSecurityReceipt {
        schema: EXEC_SECURITY_SCHEMA,
        command_class: context.command(),
        executable_slot: request.executable.slot,
        executable_sha256: request.executable.content_sha256,
        executable_authority_id: request.executable.executable_authority_id,
        executable_version: request.executable.version.canonical_string(),
        trust_source: request.executable.trust_source,
        cwd_capability_id,
        pinned_path: policy.env.pinned_path.clone(),
        allowlisted_env_keys,
        secret_references,
        git_policy: git_summary,
        network_policy: net_summary,
        policy_digest,
        supervisor_receipt_hash: supervised.receipt.receipt_hash,
        version_probe_receipt_hash: request.executable.version_probe_receipt_hash,
        receipt_hash,
    };

    Ok(SecureExecResult {
        supervised,
        receipt,
        events: events.events,
        dropped_events: events.dropped,
    })
}

/// Parse a `major.minor.patch` (or `major.minor`) version tuple from command output.
///
/// Returns `None` when no valid version token is found (causing fail-closed
/// `UnknownExecutableVersion` unless `allow_unknown` is explicitly set).
#[must_use]
pub fn parse_semver_from_output(
    output: &str,
    required_token: Option<&str>,
) -> Option<ParsedSemVer> {
    let first_line = output
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())?;
    let lower = first_line.to_ascii_lowercase();
    if let Some(req) = required_token {
        if !lower.contains(&req.to_ascii_lowercase()) {
            return None;
        }
    }

    for token in first_line
        .split(|c: char| c.is_whitespace() || c == ',' || c == ';' || c == '(' || c == ')')
    {
        let trimmed = token.trim_start_matches(['v', 'V']);
        let parts: Vec<&str> = trimmed.split('.').collect();
        if parts.len() >= 2 {
            let major = parts[0].parse::<u32>().ok();
            let minor = parts[1].parse::<u32>().ok();
            let patch = if parts.len() >= 3 {
                // Allow suffixes like `2.43.0-rc1` or `2.43.0.windows.1`.
                let digits: String = parts[2].chars().take_while(char::is_ascii_digit).collect();
                if digits.is_empty() {
                    None
                } else {
                    digits.parse::<u32>().ok()
                }
            } else {
                Some(0)
            };
            if let (Some(maj), Some(min), Some(pat)) = (major, minor, patch) {
                return Some(ParsedSemVer {
                    major: maj,
                    minor: min,
                    patch: pat,
                    raw_line: first_line.chars().take(128).collect(),
                });
            }
        }
    }
    None
}

fn probe_executable_version(
    context: &AdmissionContext,
    cap: &AdmittedPathCapability,
    spec: &PinnedExecutableSpec,
    verifier_identity: AuthorityId,
    mask: ExecSecurityCheckMask,
    cancel_check: &mut dyn FnMut() -> bool,
) -> Result<(ParsedSemVer, [u8; 32]), ExecSecurityRefusalReport> {
    let no_secrets: Vec<String> = Vec::new();
    let mut sup_policy = SupervisorPolicy::from_context(context, verifier_identity);
    sup_policy.timeout_ms = spec.version_probe_timeout_ms.max(100);
    sup_policy.max_retries = 0;

    let arg_refs: Vec<&str> = spec.version_probe_args.iter().map(String::as_str).collect();
    let probe_env = [
        ("PATH", "/usr/bin:/bin"),
        ("LC_ALL", "C"),
        ("GIT_CONFIG_NOSYSTEM", "1"),
        ("GIT_CONFIG_GLOBAL", "/dev/null"),
        ("GIT_TERMINAL_PROMPT", "0"),
    ];
    let probe_cwd = cap.path().parent().unwrap_or_else(|| Path::new("/"));
    let invocation = SupervisedInvocation {
        executable_slot: spec.slot,
        executable_path: cap.path(),
        args: &arg_refs,
        cwd: probe_cwd,
        env_allowlist: &probe_env,
    };

    let run = run_supervised_with_hooks(
        context,
        &invocation,
        &sup_policy,
        SupervisorCheckMask::ALL,
        cancel_check,
        &mut |_| Ok(()),
    )
    .map_err(|e| {
        ExecSecurityRefusalReport::single(
            ExecSecurityRule::SupervisorOrIoFailure,
            "executable.version_probe",
            format!("version probe failed to run: {e}"),
            &no_secrets,
            mask.enforce_secret_redaction,
        )
    })?;

    if matches!(run.receipt.outcome, ProcessOutcome::Cancelled) {
        return Err(cancelled_report(
            ExecSecurityPhase::VersionProbe,
            Some(run.receipt.drain_status),
        ));
    }

    if !matches!(run.receipt.outcome, ProcessOutcome::Exited { code: 0 }) {
        return Err(ExecSecurityRefusalReport::single(
            ExecSecurityRule::UnknownExecutableVersion,
            "executable.version",
            format!(
                "version probe did not exit cleanly ({:?})",
                run.receipt.outcome
            ),
            &no_secrets,
            mask.enforce_secret_redaction,
        ));
    }

    let text = String::from_utf8_lossy(&run.stdout);
    let parsed = parse_semver_from_output(&text, spec.version_constraint.required_token.as_deref());

    let Some(ver) = parsed else {
        if spec.version_constraint.allow_unknown {
            return Ok((
                ParsedSemVer {
                    major: 0,
                    minor: 0,
                    patch: 0,
                    raw_line: text
                        .lines()
                        .next()
                        .unwrap_or("")
                        .chars()
                        .take(128)
                        .collect(),
                },
                run.receipt.receipt_hash,
            ));
        }
        return Err(ExecSecurityRefusalReport::single(
            ExecSecurityRule::UnknownExecutableVersion,
            "executable.version",
            format!(
                "executable version output '{}' could not be parsed under constraint",
                text.lines()
                    .next()
                    .unwrap_or("<empty>")
                    .chars()
                    .take(96)
                    .collect::<String>()
            ),
            &no_secrets,
            mask.enforce_secret_redaction,
        ));
    };

    if ver.tuple() < spec.version_constraint.min_inclusive {
        return Err(ExecSecurityRefusalReport::single(
            ExecSecurityRule::ExecutableVersionOutOfRange,
            "executable.version",
            format!(
                "executable version {} is below minimum {:?}",
                ver.canonical_string(),
                spec.version_constraint.min_inclusive
            ),
            &no_secrets,
            mask.enforce_secret_redaction,
        ));
    }
    if let Some(max_ex) = spec.version_constraint.max_exclusive {
        if ver.tuple() >= max_ex {
            return Err(ExecSecurityRefusalReport::single(
                ExecSecurityRule::ExecutableVersionOutOfRange,
                "executable.version",
                format!(
                    "executable version {} meets/exceeds max_exclusive {:?}",
                    ver.canonical_string(),
                    max_ex
                ),
                &no_secrets,
                mask.enforce_secret_redaction,
            ));
        }
    }

    Ok((ver, run.receipt.receipt_hash))
}

fn verify_executable_unchanged(
    cap: &mut AdmittedPathCapability,
    expected_sha256: &[u8; 32],
    secrets: &[String],
    redact: bool,
    cancel_check: &mut dyn FnMut() -> bool,
) -> Result<(), ExecSecurityRefusalReport> {
    let mut path_log = BoundedAdmissionLog::default();
    if let Err(e) = cap.verify_stability(&mut path_log, cancel_check) {
        return Err(ExecSecurityRefusalReport::single(
            ExecSecurityRule::ExecutableSwapped,
            "executable.stability",
            format!("pinned executable changed or swapped since admission: {e}"),
            secrets,
            redact,
        ));
    }
    // Re-open pathname read-only (O_NOFOLLOW on Unix) and re-hash to catch in-place
    // content mutation even if timestamps/size were preserved.
    let fresh = open_readonly_nofollow(cap.path()).map_err(|e| {
        ExecSecurityRefusalReport::single(
            ExecSecurityRule::ExecutableSwapped,
            "executable.reopen",
            format!("failed to reopen pinned executable path: {e}"),
            secrets,
            redact,
        )
    })?;
    let current_sha256 = hash_open_file_bounded(&fresh, MAX_EXEC_FILE_BYTES).map_err(|e| {
        ExecSecurityRefusalReport::single(
            ExecSecurityRule::ExecutableSwapped,
            "executable.rehash",
            e,
            secrets,
            redact,
        )
    })?;
    if &current_sha256 != expected_sha256 {
        return Err(ExecSecurityRefusalReport::single(
            ExecSecurityRule::ExecutableSwapped,
            "executable.sha256",
            format!(
                "executable bytes mutated in place: admitted {}, observed {}",
                hex_prefix(expected_sha256),
                hex_prefix(&current_sha256)
            ),
            secrets,
            redact,
        ));
    }
    Ok(())
}

fn compile_scrubbed_env(
    env_policy: &EnvPolicy,
    git_policy: &GitSecurityPolicy,
    mask: ExecSecurityCheckMask,
    refusals: &mut RefusalCollector<'_>,
) -> Vec<(String, String)> {
    let mut out: BTreeMap<String, String> = BTreeMap::new();

    if env_policy.allowlisted_vars.len() > MAX_ALLOWLIST_ENV_ENTRIES {
        refusals.push(
            ExecSecurityRule::PolicyLimitExceeded,
            "env.allowlisted_vars",
            format!(
                "allowlisted env count {} exceeds cap {}",
                env_policy.allowlisted_vars.len(),
                MAX_ALLOWLIST_ENV_ENTRIES
            ),
        );
    }
    if env_policy.secret_bindings.len() > MAX_SECRET_REFS {
        refusals.push(
            ExecSecurityRule::PolicyLimitExceeded,
            "env.secret_bindings",
            format!(
                "secret binding count {} exceeds cap {}",
                env_policy.secret_bindings.len(),
                MAX_SECRET_REFS
            ),
        );
    }

    if mask.enforce_env_scrubbing {
        // 1. Validate pinned_path has no relative, empty, or dot entries.
        if !env_policy.pinned_path.is_empty() {
            for seg in env_policy.pinned_path.split(':') {
                if seg.is_empty() || !seg.starts_with('/') || seg.contains("..") {
                    refusals.push(
                        ExecSecurityRule::PathAliasingForbidden,
                        "env.pinned_path",
                        format!("unsafe segment '{seg}' in pinned_path"),
                    );
                }
            }
        }

        // 2. Audit ambient environment if FailOnHostileAmbient mode is selected.
        if env_policy.ambient_mode == AmbientEnvMode::FailOnHostileAmbient {
            let ambient_snapshot: BTreeMap<String, String> = match &env_policy.observed_ambient_env
            {
                Some(map) => map.clone(),
                None => std::env::vars().collect(),
            };
            for (k, v) in &ambient_snapshot {
                if is_forbidden_env_key(k) {
                    let rule = classify_forbidden_env_rule(k);
                    refusals.push(
                        rule,
                        format!("ambient_env.{k}"),
                        format!("hostile authority-changing inherited env var '{k}' rejected"),
                    );
                } else if k.eq_ignore_ascii_case("PATH") {
                    for seg in v.split(':') {
                        if seg.is_empty() || seg == "." || !seg.starts_with('/') {
                            refusals.push(
                                ExecSecurityRule::PathAliasingForbidden,
                                "ambient_env.PATH",
                                format!("hostile relative/empty PATH entry '{seg}' in ambient env"),
                            );
                        }
                    }
                }
            }
        }

        // 3. Validate caller-allowlisted vars against forbidden list & control chars.
        for (k, v) in &env_policy.allowlisted_vars {
            if k.is_empty() || k.contains('=') || k.contains('\0') || v.contains('\0') {
                refusals.push(
                    ExecSecurityRule::HostileEnvInjection,
                    format!("env.{k}"),
                    "invalid NUL or '=' character in allowlisted environment variable",
                );
                continue;
            }
            if is_forbidden_env_key(k) {
                let rule = classify_forbidden_env_rule(k);
                refusals.push(
                    rule,
                    format!("env.{k}"),
                    format!("forbidden authority-changing env var '{k}' cannot be allowlisted"),
                );
                continue;
            }
            if k.eq_ignore_ascii_case("PATH") {
                refusals.push(
                    ExecSecurityRule::PathAliasingForbidden,
                    "env.PATH",
                    "PATH cannot be injected via allowlisted_vars; use pinned_path",
                );
                continue;
            }
            out.insert(k.clone(), v.clone());
        }
    } else {
        // Mutation-test bypass: inherit ambient env directly!
        for (k, v) in std::env::vars() {
            out.insert(k, v);
        }
        if let Some(amb) = &env_policy.observed_ambient_env {
            for (k, v) in amb {
                out.insert(k.clone(), v.clone());
            }
        }
        for (k, v) in &env_policy.allowlisted_vars {
            out.insert(k.clone(), v.clone());
        }
    }

    // 4. Bind explicit pinned PATH and C locale.
    if mask.enforce_env_scrubbing {
        out.insert("PATH".to_string(), env_policy.pinned_path.clone());
        out.entry("LC_ALL".to_string())
            .or_insert_with(|| "C".to_string());
    }

    // 5. Inject explicit SecretBindings only into child env (validating credential policy).
    let mut seen_ref_ids = BTreeSet::new();
    for binding in &env_policy.secret_bindings {
        if !seen_ref_ids.insert(binding.reference.reference_id.clone()) {
            refusals.push(
                ExecSecurityRule::PolicyLimitExceeded,
                "env.secret_bindings",
                format!(
                    "duplicate secret reference_id '{}'",
                    binding.reference.reference_id
                ),
            );
            continue;
        }
        if mask.enforce_env_scrubbing && is_forbidden_env_key(&binding.reference.env_key) {
            refusals.push(
                classify_forbidden_env_rule(&binding.reference.env_key),
                format!("secret_binding.{}", binding.reference.reference_id),
                format!(
                    "secret binding targets forbidden env key '{}'",
                    binding.reference.env_key
                ),
            );
            continue;
        }
        if mask.enforce_git_policy
            && matches!(
                binding.reference.class,
                SecretClass::GitToken | SecretClass::SshKeyPassphrase
            )
        {
            match &git_policy.credential_policy {
                CredentialPolicy::Prohibited => {
                    refusals.push(
                        ExecSecurityRule::CredentialHelperForbidden,
                        format!("secret_binding.{}", binding.reference.reference_id),
                        "Git credential secret binding refused under CredentialPolicy::Prohibited",
                    );
                    continue;
                }
                CredentialPolicy::ScopedSecretReference { allowed_ref_ids } => {
                    if !allowed_ref_ids.contains(&binding.reference.reference_id) {
                        refusals.push(
                            ExecSecurityRule::CredentialHelperForbidden,
                            format!("secret_binding.{}", binding.reference.reference_id),
                            format!(
                                "secret reference '{}' not in ScopedSecretReference allowlist",
                                binding.reference.reference_id
                            ),
                        );
                        continue;
                    }
                }
            }
        }
        out.insert(
            binding.reference.env_key.clone(),
            binding.secret_value.clone(),
        );
    }

    out.into_iter().collect()
}

fn inspect_git_repository_security(
    repo_root: &Path,
    git_policy: &GitSecurityPolicy,
    refusals: &mut RefusalCollector<'_>,
) {
    let git_dir = repo_root.join(".git");
    if !git_dir.is_dir() {
        return;
    }

    // 1. Inspect `.git/hooks/` if RefuseIfRepoHooksPresent is enabled.
    if git_policy.hook_policy == HookPolicy::RefuseIfRepoHooksPresent {
        let hooks_dir = git_dir.join("hooks");
        if let Ok(entries) = std::fs::read_dir(&hooks_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                // Standard `.sample` files shipped by `git init` are inert; active hooks have no `.sample`.
                if name_str.ends_with(".sample") {
                    continue;
                }
                if let Ok(meta) = std::fs::symlink_metadata(&path) {
                    if meta.file_type().is_symlink() {
                        refusals.push(
                            ExecSecurityRule::GitHookForbidden,
                            format!("git.hooks.{name_str}"),
                            "symlink hook entry found in repository .git/hooks",
                        );
                    } else if meta.is_file() {
                        #[cfg(unix)]
                        let is_exec = {
                            use std::os::unix::fs::PermissionsExt as _;
                            (meta.permissions().mode() & 0o111) != 0
                        };
                        #[cfg(not(unix))]
                        let is_exec = true;
                        if is_exec {
                            refusals.push(
                                ExecSecurityRule::GitHookForbidden,
                                format!("git.hooks.{name_str}"),
                                format!("executable Git hook '{name_str}' present in repository"),
                            );
                        }
                    }
                }
            }
        }
    }

    // 2. Statically inspect `.git/config` with bounded read.
    if git_policy.inspect_repo_config {
        let config_path = git_dir.join("config");
        if config_path.exists() {
            match read_file_bounded(&config_path, MAX_GIT_CONFIG_BYTES) {
                Ok(raw) => {
                    let text = String::from_utf8_lossy(&raw);
                    audit_git_config_text(&text, git_policy, refusals);
                }
                Err(msg) => {
                    refusals.push(
                        ExecSecurityRule::GitConfigInjection,
                        "git.config",
                        format!("failed bounded read of .git/config: {msg}"),
                    );
                }
            }
        }
    }
}

fn audit_git_config_text(
    text: &str,
    git_policy: &GitSecurityPolicy,
    refusals: &mut RefusalCollector<'_>,
) {
    let mut current_section = String::new();
    let mut observed_object_format: Option<String> = None;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let inner = line[1..line.len() - 1].trim();
            // Extract section name before whitespace or quoted subsection.
            let sec = inner
                .split(|c: char| c.is_whitespace() || c == '"')
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            current_section = sec;
            continue;
        }
        if let Some((k_raw, v_raw)) = line.split_once('=') {
            let key_part = k_raw.trim().to_ascii_lowercase();
            let val_part = v_raw.trim().trim_matches('"').trim();
            let full_key = if current_section.is_empty() {
                key_part.clone()
            } else {
                format!("{current_section}.{key_part}")
            };

            if full_key == "extensions.objectformat" {
                observed_object_format = Some(val_part.to_ascii_lowercase());
            }

            // Check specific high-risk rules first.
            if full_key == "core.hookspath" {
                refusals.push(
                    ExecSecurityRule::GitHookForbidden,
                    "git.config.core.hooksPath",
                    "repository .git/config overrides core.hooksPath",
                );
            } else if full_key == "credential.helper" || full_key == "core.askpass" {
                refusals.push(
                    ExecSecurityRule::CredentialHelperForbidden,
                    format!("git.config.{full_key}"),
                    format!("repository .git/config configures forbidden credential directive '{full_key}'"),
                );
            } else if full_key == "http.proxy"
                || full_key == "https.proxy"
                || (current_section == "remote" && key_part == "proxy")
                || full_key == "core.gitproxy"
            {
                refusals.push(
                    ExecSecurityRule::ProxyForbidden,
                    format!("git.config.{full_key}"),
                    format!(
                        "repository .git/config configures forbidden proxy directive '{full_key}'"
                    ),
                );
            } else if full_key == "http.followredirects" && !val_part.eq_ignore_ascii_case("false")
            {
                refusals.push(
                    ExecSecurityRule::RedirectForbidden,
                    "git.config.http.followRedirects",
                    format!("repository .git/config enables http.followRedirects={val_part}"),
                );
            } else if current_section == "include"
                || current_section == "includeif"
                || current_section == "alias"
                || (current_section == "filter"
                    && (key_part == "clean" || key_part == "smudge" || key_part == "process"))
                || (current_section == "diff" && (key_part == "external" || key_part == "textconv"))
                || (current_section == "remote"
                    && (key_part == "uploadpack" || key_part == "receivepack"))
                || (current_section == "protocol" && key_part == "allow")
                || DANGEROUS_GIT_CONFIG_KEYS.contains(&full_key.as_str())
            {
                refusals.push(
                    ExecSecurityRule::GitConfigInjection,
                    format!("git.config.{full_key}"),
                    format!("dangerous directive '{full_key}' in repository .git/config refused"),
                );
            }
        }
    }

    // Reconcile repository object format (defaults to sha1 when omitted).
    let actual_fmt = observed_object_format.as_deref().unwrap_or("sha1");
    if actual_fmt != git_policy.object_format.as_str() {
        refusals.push(
            ExecSecurityRule::GitObjectFormatMismatch,
            "git.extensions.objectFormat",
            format!(
                "repository object format '{actual_fmt}' does not match pinned policy '{}'",
                git_policy.object_format.as_str()
            ),
        );
    }
}

fn validate_git_args(
    args: &[&str],
    _git_policy: &GitSecurityPolicy,
    network_policy: &NetworkAuthorityPolicy,
    refusals: &mut RefusalCollector<'_>,
) {
    let mut i = 0;
    while i < args.len() {
        let arg = args[i];
        let lower = arg.to_ascii_lowercase();

        // Catch `-c key=val` or `-ckey=val` or `--config-env=...`.
        if arg == "-c" && i + 1 < args.len() {
            audit_git_cli_config_kv(args[i + 1], network_policy, refusals);
            i += 2;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("-c") {
            if !rest.is_empty() && rest.contains('=') {
                audit_git_cli_config_kv(rest, network_policy, refusals);
            }
        }
        if lower.starts_with("--config-env") {
            refusals.push(
                ExecSecurityRule::GitConfigInjection,
                "git.args",
                "Git --config-env injection is forbidden",
            );
        }
        if lower.starts_with("--upload-pack")
            || lower.starts_with("--receive-pack")
            || lower.starts_with("--exec-path")
            || lower.starts_with("--git-dir")
            || lower.starts_with("--work-tree")
        {
            refusals.push(
                ExecSecurityRule::GitConfigInjection,
                "git.args",
                format!("authority-changing Git flag '{arg}' is forbidden"),
            );
        }
        i += 1;
    }
}

fn audit_git_cli_config_kv(
    kv: &str,
    network_policy: &NetworkAuthorityPolicy,
    refusals: &mut RefusalCollector<'_>,
) {
    let (key, val) = kv.split_once('=').unwrap_or((kv, ""));
    let key_lower = key.trim().to_ascii_lowercase();
    if key_lower == "core.hookspath" {
        refusals.push(
            ExecSecurityRule::GitHookForbidden,
            "git.args.-c",
            "CLI injection of core.hooksPath is forbidden",
        );
    } else if key_lower.starts_with("credential.") || key_lower == "core.askpass" {
        refusals.push(
            ExecSecurityRule::CredentialHelperForbidden,
            "git.args.-c",
            format!("CLI injection of credential directive '{key_lower}' is forbidden"),
        );
    } else if key_lower.contains("proxy") {
        if matches!(network_policy.proxy_policy, ProxyPolicy::Prohibited) {
            refusals.push(
                ExecSecurityRule::ProxyForbidden,
                "git.args.-c",
                format!(
                    "CLI proxy directive '{key_lower}' forbidden under ProxyPolicy::Prohibited"
                ),
            );
        }
    } else if key_lower == "http.followredirects" && !val.trim().eq_ignore_ascii_case("false") {
        if network_policy.redirect_policy == RedirectPolicy::Prohibited {
            refusals.push(
                ExecSecurityRule::RedirectForbidden,
                "git.args.-c",
                "CLI http.followRedirects override forbidden under RedirectPolicy::Prohibited",
            );
        }
    } else if key_lower.starts_with("protocol.")
        || key_lower.starts_with("filter.")
        || key_lower.starts_with("alias.")
        || key_lower.starts_with("include")
        || DANGEROUS_GIT_CONFIG_KEYS.contains(&key_lower.as_str())
    {
        refusals.push(
            ExecSecurityRule::GitConfigInjection,
            "git.args.-c",
            format!("CLI Git config injection '{key_lower}' is forbidden"),
        );
    }
}

fn validate_network_policy(
    context: &AdmissionContext,
    net: &NetworkAuthorityPolicy,
    remote_target: Option<&str>,
    args: &[&str],
    mask: ExecSecurityCheckMask,
    refusals: &mut RefusalCollector<'_>,
) {
    if !mask.enforce_network_policy {
        return;
    }

    let is_offline_ctx = matches!(context.fetch(), FetchAuthority::Offline);

    // 1. Reconcile against AdmissionContext::fetch().
    if is_offline_ctx && net.allow_network {
        refusals.push(
            ExecSecurityRule::OfflineAuthorityViolation,
            "network.allow_network",
            "network access requested while AdmissionContext.fetch_authority is Offline",
        );
    }
    if is_offline_ctx
        && matches!(
            net.scheme_policy,
            TransportSchemePolicy::HttpsOnly | TransportSchemePolicy::HttpsOrLoopbackHttp
        )
    {
        refusals.push(
            ExecSecurityRule::OfflineAuthorityViolation,
            "network.scheme_policy",
            "remote network scheme configured under Offline FetchAuthority",
        );
    }
    if is_offline_ctx && !matches!(net.proxy_policy, ProxyPolicy::Prohibited) {
        refusals.push(
            ExecSecurityRule::ProxyForbidden,
            "network.proxy_policy",
            "proxy configured under Offline FetchAuthority",
        );
    }
    if let ProxyPolicy::PinnedProxy { proxy_url } = &net.proxy_policy {
        let lower_proxy = proxy_url.to_ascii_lowercase();
        if proxy_url.is_empty()
            || (!lower_proxy.starts_with("https://") && !lower_proxy.starts_with("http://"))
        {
            refusals.push(
                ExecSecurityRule::ProxyForbidden,
                "network.proxy_policy",
                "pinned proxy URL must use explicit http:// or https:// scheme",
            );
        } else if url_has_embedded_credentials(proxy_url) {
            refusals.push(
                ExecSecurityRule::CredentialHelperForbidden,
                "network.proxy_policy",
                "embedded credentials in pinned proxy URL are forbidden",
            );
        }
    }

    // 2. Inspect explicit remote_target plus any URL-like tokens in args.
    let mut candidate_urls: Vec<&str> = Vec::new();
    if let Some(target) = remote_target {
        candidate_urls.push(target);
    }
    for &arg in args {
        if looks_like_remote_url(arg) && !candidate_urls.contains(&arg) {
            candidate_urls.push(arg);
        }
    }

    for url in candidate_urls {
        if is_offline_ctx || !net.allow_network {
            let is_local_file_allowed = net.scheme_policy
                == TransportSchemePolicy::LocalFileMirrorOnly
                && url.starts_with("file://");
            if !is_local_file_allowed {
                refusals.push(
                    ExecSecurityRule::OfflineAuthorityViolation,
                    "network.remote_target",
                    format!("remote transport URL '{url}' refused in offline mode"),
                );
                continue;
            }
        }

        // Validate transport scheme strictly.
        let lower = url.to_ascii_lowercase();
        let scheme_ok = match net.scheme_policy {
            TransportSchemePolicy::None => false,
            TransportSchemePolicy::LocalFileMirrorOnly => lower.starts_with("file://"),
            TransportSchemePolicy::HttpsOnly => lower.starts_with("https://"),
            TransportSchemePolicy::HttpsOrLoopbackHttp => {
                lower.starts_with("https://")
                    || lower.starts_with("http://127.0.0.1:")
                    || lower.starts_with("http://127.0.0.1/")
                    || lower.starts_with("http://[::1]:")
                    || lower.starts_with("http://[::1]/")
            }
        };
        if !scheme_ok {
            refusals.push(
                ExecSecurityRule::DisallowedTransportScheme,
                "network.scheme",
                format!(
                    "URL '{url}' violates transport scheme policy '{}'",
                    net.scheme_policy.as_str()
                ),
            );
            continue;
        }

        // Check embedded userinfo credentials in URL (e.g. https://user:secret@host/...).
        if url_has_embedded_credentials(url) {
            refusals.push(
                ExecSecurityRule::CredentialHelperForbidden,
                "network.url",
                "embedded credentials in remote URL are forbidden",
            );
        }

        // Require exact authority-and-path-boundary pinned endpoint match when network is enabled.
        if net.allow_network {
            let matched = net
                .pinned_endpoints
                .iter()
                .any(|pin| endpoint_matches_pin(url, pin));
            if !matched {
                refusals.push(
                    ExecSecurityRule::UnpinnedNetworkEndpoint,
                    "network.pinned_endpoints",
                    format!("remote URL '{url}' is not admitted by pinned_endpoints"),
                );
            }
        }
    }
}

fn append_git_hardening(
    git: &GitSecurityPolicy,
    net: &NetworkAuthorityPolicy,
    fetch_authority: FetchAuthority,
    compiled_env: &mut Vec<(String, String)>,
    final_args: &mut Vec<String>,
) {
    #[cfg(unix)]
    const NULL_PATH: &str = "/dev/null";
    #[cfg(windows)]
    const NULL_PATH: &str = "NUL";

    if git.isolate_system_and_global_config {
        compiled_env.push(("GIT_CONFIG_NOSYSTEM".to_string(), "1".to_string()));
        compiled_env.push(("GIT_ATTR_NOSYSTEM".to_string(), "1".to_string()));
        compiled_env.push(("GIT_CONFIG_GLOBAL".to_string(), NULL_PATH.to_string()));
        compiled_env.push(("GIT_CONFIG_SYSTEM".to_string(), NULL_PATH.to_string()));
    }
    compiled_env.push(("GIT_TERMINAL_PROMPT".to_string(), "0".to_string()));

    // Always disable hooks via `-c core.hooksPath=/dev/null`.
    final_args.push("-c".to_string());
    final_args.push(format!("core.hooksPath={NULL_PATH}"));

    // Disable credential helpers cleanly (empty value resets prior chain).
    final_args.push("-c".to_string());
    final_args.push("credential.helper=".to_string());

    if git.harden_core_directives {
        for kv in [
            "core.fsmonitor=false",
            "core.untrackedCache=false",
            "core.symlinks=false",
            "core.pager=cat",
            "core.sshCommand=/bin/false",
            "core.gitProxy=none",
            "advice.detachedHead=false",
            "protocol.ext.allow=never",
            "protocol.fd.allow=never",
        ] {
            final_args.push("-c".to_string());
            final_args.push(kv.to_string());
        }
    }

    // Proxy enforcement.
    match &net.proxy_policy {
        ProxyPolicy::Prohibited => {
            final_args.push("-c".to_string());
            final_args.push("http.proxy=".to_string());
        }
        ProxyPolicy::PinnedProxy { proxy_url } => {
            final_args.push("-c".to_string());
            final_args.push(format!("http.proxy={proxy_url}"));
        }
    }

    // Redirect enforcement.
    final_args.push("-c".to_string());
    match net.redirect_policy {
        RedirectPolicy::Prohibited => final_args.push("http.followRedirects=false".to_string()),
        RedirectPolicy::InitialOnly => final_args.push("http.followRedirects=initial".to_string()),
    }

    // Transport protocol enforcement aligned with FetchAuthority.
    let offline = matches!(fetch_authority, FetchAuthority::Offline) || !net.allow_network;
    if offline {
        final_args.push("-c".to_string());
        final_args.push("protocol.allow=never".to_string());
        if net.scheme_policy == TransportSchemePolicy::LocalFileMirrorOnly {
            final_args.push("-c".to_string());
            final_args.push("protocol.file.allow=always".to_string());
        }
    } else {
        final_args.push("-c".to_string());
        final_args.push("protocol.allow=never".to_string());
        match net.scheme_policy {
            TransportSchemePolicy::None => {}
            TransportSchemePolicy::LocalFileMirrorOnly => {
                final_args.push("-c".to_string());
                final_args.push("protocol.file.allow=always".to_string());
            }
            TransportSchemePolicy::HttpsOnly => {
                final_args.push("-c".to_string());
                final_args.push("protocol.https.allow=always".to_string());
            }
            TransportSchemePolicy::HttpsOrLoopbackHttp => {
                final_args.push("-c".to_string());
                final_args.push("protocol.https.allow=always".to_string());
                final_args.push("-c".to_string());
                final_args.push("protocol.http.allow=always".to_string());
            }
        }
        if net.low_speed_limit_bytes_per_sec > 0 && net.low_speed_time_secs > 0 {
            final_args.push("-c".to_string());
            final_args.push(format!(
                "http.lowSpeedLimit={}",
                net.low_speed_limit_bytes_per_sec
            ));
            final_args.push("-c".to_string());
            final_args.push(format!("http.lowSpeedTime={}", net.low_speed_time_secs));
        }
    }
}

fn is_forbidden_env_key(key: &str) -> bool {
    let upper = key.to_ascii_uppercase();
    if FORBIDDEN_ENV_KEYS_UPPER.contains(&upper.as_str()) {
        return true;
    }
    upper.starts_with("GIT_")
        || upper.starts_with("LD_")
        || upper.starts_with("DYLD_")
        || upper.ends_with("_PROXY")
}

fn classify_forbidden_env_rule(key: &str) -> ExecSecurityRule {
    let upper = key.to_ascii_uppercase();
    if upper.contains("PROXY") {
        ExecSecurityRule::ProxyForbidden
    } else if upper.contains("ASKPASS") {
        ExecSecurityRule::CredentialHelperForbidden
    } else if upper.starts_with("GIT_CONFIG") {
        ExecSecurityRule::GitConfigInjection
    } else {
        ExecSecurityRule::HostileEnvInjection
    }
}

fn looks_like_remote_url(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("git://")
        || lower.starts_with("ssh://")
        || lower.starts_with("ftp://")
        || lower.starts_with("file://")
        || lower.starts_with("ext::")
        || lower.starts_with("fd::")
}

fn url_has_embedded_credentials(url: &str) -> bool {
    if let Some((_, rest)) = url.split_once("://") {
        let authority = rest.split('/').next().unwrap_or("");
        authority.contains('@')
    } else {
        false
    }
}

/// Match `url` against a pinned endpoint without host-suffix confusion
/// (e.g. `https://example.com` must NOT match `https://example.com.evil.org/repo`).
fn endpoint_matches_pin(url: &str, pin: &str) -> bool {
    if pin.is_empty() {
        return false;
    }
    let Some((url_scheme, url_rest)) = url.split_once("://") else {
        return false;
    };
    let Some((pin_scheme, pin_rest)) = pin.split_once("://") else {
        return false;
    };
    if !url_scheme.eq_ignore_ascii_case(pin_scheme) {
        return false;
    }
    let (url_auth, url_path) = match url_rest.find('/') {
        Some(idx) => (&url_rest[..idx], &url_rest[idx..]),
        None => (url_rest, ""),
    };
    let (pin_auth, pin_path) = match pin_rest.find('/') {
        Some(idx) => (&pin_rest[..idx], &pin_rest[idx..]),
        None => (pin_rest, ""),
    };
    if !url_auth.eq_ignore_ascii_case(pin_auth) {
        return false;
    }
    if pin_path.is_empty() || pin_path == "/" {
        return true;
    }
    if url_path == pin_path {
        return true;
    }
    if let Some(tail) = url_path.strip_prefix(pin_path) {
        pin_path.ends_with('/') || tail.starts_with('/')
    } else {
        false
    }
}

fn map_path_error_to_exec_rule(
    rule: super::constellation_path_admission::PathAdmissionRule,
) -> ExecSecurityRule {
    use super::constellation_path_admission::PathAdmissionRule as PR;
    match rule {
        PR::RelativePathForbidden | PR::ParentTraversalForbidden => {
            ExecSecurityRule::PathAliasingForbidden
        }
        PR::SymlinkNotAdmitted | PR::KindMismatch | PR::SpecialFileForbidden => {
            ExecSecurityRule::ExecutableNotRegularFile
        }
        PR::HostileOwnership | PR::HostileMode | PR::HardlinkAliasForbidden => {
            ExecSecurityRule::UnsafeExecutableOwnershipOrMode
        }
        PR::CheckUseSwapDetected | PR::AbaReplacementDetected => {
            ExecSecurityRule::ExecutableSwapped
        }
        PR::CancelledBeforeAuthority => ExecSecurityRule::CancelledAtPhase,
        _ => ExecSecurityRule::SupervisorOrIoFailure,
    }
}

fn slot_label(slot: ExecutableSlot) -> &'static str {
    match slot {
        ExecutableSlot::Git => "exec-git",
        ExecutableSlot::Shell => "exec-shell",
        ExecutableSlot::Dsr => "exec-dsr",
        ExecutableSlot::Rch => "exec-rch",
    }
}

fn cancelled_report(
    phase: ExecSecurityPhase,
    drain_status: Option<DrainStatus>,
) -> ExecSecurityRefusalReport {
    ExecSecurityRefusalReport {
        refusals: vec![RankedRefusal {
            severity_rank: ExecSecurityRule::CancelledAtPhase.severity_rank(),
            rule: ExecSecurityRule::CancelledAtPhase,
            field: format!("phase.{}", phase.as_str()),
            message: format!("cancelled at external phase '{}'", phase.as_str()),
        }],
        truncated_count: 0,
        drain_status,
        cancelled_phase: Some(phase),
    }
}

fn open_readonly_nofollow(path: &Path) -> std::io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "dragonfly"
        ))]
        const O_NOFOLLOW: i32 = 0x0100;
        #[cfg(all(
            target_os = "linux",
            any(target_arch = "x86", target_arch = "x86_64", target_arch = "riscv64")
        ))]
        const O_NOFOLLOW: i32 = 0x20000;
        #[cfg(all(
            target_os = "linux",
            not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "riscv64"))
        ))]
        const O_NOFOLLOW: i32 = 0x10000;
        #[cfg(not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "dragonfly",
            target_os = "linux"
        )))]
        const O_NOFOLLOW: i32 = 0;

        if O_NOFOLLOW != 0 {
            opts.custom_flags(O_NOFOLLOW);
        }
    }
    opts.open(path)
}

fn read_file_bounded(path: &Path, cap: usize) -> Result<Vec<u8>, String> {
    let mut file = open_readonly_nofollow(path).map_err(|e| format!("open failed: {e}"))?;
    let mut buf = Vec::new();
    let mut limited = std::io::Read::by_ref(&mut file).take((cap + 1) as u64);
    limited
        .read_to_end(&mut buf)
        .map_err(|e| format!("read failed: {e}"))?;
    if buf.len() > cap {
        return Err(format!("file exceeds bounded cap of {cap} bytes"));
    }
    Ok(buf)
}

fn hash_open_file_bounded(file: &File, max_bytes: u64) -> Result<[u8; 32], String> {
    let mut handle = file
        .try_clone()
        .map_err(|e| format!("failed to clone executable descriptor: {e}"))?;
    handle
        .seek(SeekFrom::Start(0))
        .map_err(|e| format!("failed to seek executable descriptor: {e}"))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 16_384];
    let mut total: u64 = 0;
    loop {
        let n = handle
            .read(&mut buf)
            .map_err(|e| format!("failed reading executable bytes: {e}"))?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > max_bytes {
            return Err(format!(
                "executable exceeds bounded size cap ({max_bytes} bytes)"
            ));
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize())
}

fn compute_executable_authority_bytes(
    slot: ExecutableSlot,
    content_sha256: &[u8; 32],
    trust_source: TrustSource,
    version: &ParsedSemVer,
) -> [u8; 32] {
    let mut buf = Vec::with_capacity(128);
    buf.extend_from_slice(EXEC_IDENTITY_DOMAIN.as_bytes());
    buf.push(0);
    buf.push(slot as u8);
    buf.extend_from_slice(content_sha256);
    buf.push(trust_source as u8);
    append_len_prefixed(&mut buf, version.canonical_string().as_bytes());
    let mut digest = sha256(&buf);
    if digest == [0u8; 32] {
        digest[0] = 1;
    }
    digest
}

fn compute_receipt_hash(
    command_class: CommandClass,
    executable: &AdmittedExecutable,
    cwd_capability_id: AuthorityId,
    policy_digest: &[u8; 32],
    supervisor_receipt_hash: &[u8; 32],
    version_probe_receipt_hash: &[u8; 32],
) -> [u8; 32] {
    let mut buf = Vec::with_capacity(256);
    buf.extend_from_slice(EXEC_RECEIPT_DOMAIN.as_bytes());
    buf.push(0);
    buf.extend_from_slice(EXEC_SECURITY_SCHEMA.as_bytes());
    buf.push(command_class as u8);
    buf.push(executable.slot as u8);
    buf.extend_from_slice(&executable.content_sha256);
    buf.extend_from_slice(executable.executable_authority_id.as_bytes());
    buf.extend_from_slice(cwd_capability_id.as_bytes());
    buf.extend_from_slice(policy_digest);
    buf.extend_from_slice(supervisor_receipt_hash);
    buf.extend_from_slice(version_probe_receipt_hash);
    sha256(&buf)
}

struct SecurityEventRecorder<'a> {
    events: Vec<ExecSecurityEvent>,
    dropped: u64,
    next_seq: u64,
    secrets: &'a [String],
    redact: bool,
}

impl<'a> SecurityEventRecorder<'a> {
    fn new(secrets: &'a [String], redact: bool) -> Self {
        Self {
            events: Vec::new(),
            dropped: 0,
            next_seq: 0,
            secrets,
            redact,
        }
    }

    fn push(&mut self, phase: ExecSecurityPhase, detail: &str) {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        if self.events.len() >= MAX_SECURITY_EVENTS {
            self.dropped = self.dropped.saturating_add(1);
            return;
        }
        self.events.push(ExecSecurityEvent {
            sequence: seq,
            phase,
            detail: sanitize_text(
                detail,
                self.secrets,
                self.redact,
                MAX_DIAGNOSTIC_EXCERPT_BYTES,
            ),
        });
    }
}

fn sanitize_text(input: &str, secrets: &[String], redact: bool, cap: usize) -> String {
    let mut out = input.to_string();
    if redact {
        for s in secrets {
            if !s.is_empty() {
                out = out.replace(s.as_str(), "[REDACTED]");
            }
        }
    }
    if out.len() > cap {
        let mut end = cap;
        while end > 0 && !out.is_char_boundary(end) {
            end -= 1;
        }
        out.truncate(end);
    }
    out
}

fn append_len_prefixed(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn hex_prefix(digest: &[u8; 32]) -> String {
    format!(
        "{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7]
    )
}

/// Pure-`std` FIPS 180-4 SHA-256 (streaming).
struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_len: u64,
}

impl Sha256 {
    const fn new() -> Self {
        Self {
            state: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            block: [0u8; 64],
            block_len: 0,
            total_len: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.block_len > 0 {
            let need = 64 - self.block_len;
            let take = data.len().min(need);
            self.block[self.block_len..self.block_len + take].copy_from_slice(&data[..take]);
            self.block_len += take;
            data = &data[take..];
            if self.block_len == 64 {
                let blk = self.block;
                self.compress(&blk);
                self.block_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[..64]);
            self.compress(&blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.block[..data.len()].copy_from_slice(data);
            self.block_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.block[self.block_len] = 0x80;
        self.block_len += 1;
        if self.block_len > 56 {
            for b in &mut self.block[self.block_len..64] {
                *b = 0;
            }
            let blk = self.block;
            self.compress(&blk);
            self.block_len = 0;
        }
        for b in &mut self.block[self.block_len..56] {
            *b = 0;
        }
        self.block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.block;
        self.compress(&blk);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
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
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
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
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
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
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}
