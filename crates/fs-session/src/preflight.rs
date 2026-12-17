//! Host-budget preflight, `RULE 1.1` admission ceilings, overflow-safe
//! workspace accounting, module-local transactional retry, and structured
//! typo-suggesting refusal receipts (bead `frankensim-physika-uplift-root-0vyf4.16`).
//!
//! This module composes directly with:
//! - [`fs_substrate::limits`] for safe, no-FFI OS address-space and cgroup CPU
//!   quota probing;
//! - [`crate::Governor`] as its OS-probe + `RULE 1.1` admission ceiling,
//!   pre-allocation byte ledger, and degradation-ladder trigger;
//! - [`crate::Guidance`] via lossless bidirectional conversion
//!   (`From<&Guidance>` and [`ActionableRefusal::to_guidance`]).
//!
//! No-claim boundary: [`HostBudgetLedger`] enforces declared and charged
//! workspace allocations against `RULE 1.1` and startup-probed OS limits; it is
//! not an OS kernel cgroup hard-kill enforcer.

#![deny(unsafe_code)]

use crate::guidance::Guidance;
use crate::token::{CapabilityToken, MAX_LEDGER_SCOPE_BYTES};
use crate::SessionError;
use core::fmt;
use fs_ir::admission::RankedFix;
pub use fs_substrate::limits::{OsLimitProbe, ProbeSource, probe_os_limits};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// Standing `AGENTS.md` RULE 1.1 default host RAM ceiling: 16 GiB.
pub const RULE_1_1_MAX_HOST_BYTES: u64 = 16 * 1024 * 1024 * 1024;
/// Standing `AGENTS.md` RULE 1.1 default concurrent CPU thread/core ceiling: 8.
pub const RULE_1_1_MAX_THREADS: u32 = 8;
/// Standing `AGENTS.md` RULE 1.1 default wall-clock ceiling: 3600 s (1 hour).
pub const RULE_1_1_MAX_WALL_S: u64 = 3_600;
/// Default safety cap on consecutive overflow retries inside one module step.
pub const DEFAULT_MAX_OVERFLOW_RETRIES: u32 = 32;

const OWNER_OVERRIDE_DOMAIN: &str = "org.frankensim.fs-session.owner-budget-override.v1";

// ---------------------------------------------------------------------------
// JSON escaping helper (canonical RFC 8259, deterministic, zero HashMap).
// ---------------------------------------------------------------------------

fn push_json_str(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c <= '\u{1f}' => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_opt_json_str(out: &mut String, value: Option<&str>) {
    match value {
        Some(s) => push_json_str(out, s),
        None => out.push_str("null"),
    }
}

// ---------------------------------------------------------------------------
// Structured refusal receipts & Guidance bridge.
// ---------------------------------------------------------------------------

/// Structured, agent-friendly refusal receipt carrying exact path, fix, and
/// optional byte estimate. Bridges cleanly to [`Guidance`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionableRefusal {
    /// Machine-readable `<module>.<reason>` code.
    pub code: String,
    /// Owning module or subsystem name.
    pub module: String,
    /// Parameter, field, or budget path that failed validation or admission.
    pub path: String,
    /// Human-readable diagnostic explanation.
    pub message: String,
    /// Concrete corrective action with exact valid range, units, or limit.
    pub fix: String,
    /// Optional exact byte estimate (e.g., `used + required_bytes` on budget refusal).
    pub estimate_bytes: Option<u64>,
}

impl ActionableRefusal {
    /// Construct a new structured refusal receipt.
    #[must_use]
    pub fn new(
        code: impl Into<String>,
        module: impl Into<String>,
        path: impl Into<String>,
        message: impl Into<String>,
        fix: impl Into<String>,
        estimate_bytes: Option<u64>,
    ) -> Self {
        Self {
            code: code.into(),
            module: module.into(),
            path: path.into(),
            message: message.into(),
            fix: fix.into(),
            estimate_bytes,
        }
    }

    /// Construct a deterministic typo-suggesting refusal for an unknown key.
    #[must_use]
    pub fn unknown_key(
        module: &str,
        path: &str,
        unknown: &str,
        valid_keys: &[&str],
    ) -> Self {
        let sorted_valid: Vec<&str> = valid_keys
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let valid_list = if sorted_valid.is_empty() {
            "(none)".to_string()
        } else {
            sorted_valid.join(", ")
        };
        let suggestion = suggest_closest_key(unknown, &sorted_valid);
        let (message, fix) = match suggestion {
            Some(best) => (
                format!(
                    "Unknown key '{unknown}'. Did you mean '{best}'? Valid keys are: {valid_list}."
                ),
                format!("Replace '{unknown}' with '{best}' (valid keys: {valid_list})."),
            ),
            None => (
                format!("Unknown key '{unknown}'. Valid keys are: {valid_list}."),
                format!("Use one of the valid keys: {valid_list}."),
            ),
        };
        Self {
            code: format!("{module}.unknown_key"),
            module: module.to_string(),
            path: path.to_string(),
            message,
            fix,
            estimate_bytes: None,
        }
    }

    /// Convert this refusal into FrankenSim's ranked [`Guidance`] teaching error.
    #[must_use]
    pub fn to_guidance(&self) -> Guidance {
        let mut impact = format!("module={} path={}", self.module, self.path);
        if let Some(bytes) = self.estimate_bytes {
            let _ = write!(impact, " estimate_bytes={bytes}");
        }
        Guidance {
            code: self.code.clone(),
            diagnosis: self.message.clone(),
            fixes: vec![RankedFix {
                action: self.fix.clone(),
                predicted_wall_s: None,
                qoi_impact: impact,
            }],
        }
    }

    /// Canonical single-line deterministic JSON matching FrankenSim's `--json`
    /// refusal discipline:
    /// `{"ok":false,"code":"...","module":"...","path":"...","message":"...","fix":"...","estimate":{"bytes":...}}`.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256);
        out.push_str("{\"ok\":false,\"code\":");
        push_json_str(&mut out, &self.code);
        out.push_str(",\"module\":");
        push_json_str(&mut out, &self.module);
        out.push_str(",\"path\":");
        push_json_str(&mut out, &self.path);
        out.push_str(",\"message\":");
        push_json_str(&mut out, &self.message);
        out.push_str(",\"fix\":");
        push_json_str(&mut out, &self.fix);
        out.push_str(",\"estimate\":{\"bytes\":");
        match self.estimate_bytes {
            Some(bytes) => {
                let _ = write!(out, "{bytes}");
            }
            None => out.push_str("null"),
        }
        out.push_str("}}");
        out
    }

    /// Deterministic human-readable text rendering.
    #[must_use]
    pub fn render_text(&self) -> String {
        let mut out = format!(
            "ERROR {} [{}:{}]: {}\nFIX: {}\n",
            self.code, self.module, self.path, self.message, self.fix
        );
        if let Some(bytes) = self.estimate_bytes {
            let _ = writeln!(out, "ESTIMATE_BYTES: {bytes}");
        }
        out
    }
}

impl From<&Guidance> for ActionableRefusal {
    fn from(guidance: &Guidance) -> Self {
        let module = guidance
            .code
            .split(['.', '-'])
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or("fs-session")
            .to_string();
        let fix = guidance.fixes.first().map_or_else(
            || "inspect the diagnostic message and adjust the offending input".to_string(),
            |f| f.action.clone(),
        );
        let estimate_bytes = guidance
            .fixes
            .first()
            .and_then(|f| extract_estimate_bytes(&f.qoi_impact));
        Self {
            code: guidance.code.clone(),
            module,
            path: guidance.code.clone(),
            message: guidance.diagnosis.clone(),
            fix,
            estimate_bytes,
        }
    }
}

fn extract_estimate_bytes(text: &str) -> Option<u64> {
    for token in text.split_whitespace() {
        if let Some(val) = token.strip_prefix("estimate_bytes=")
            && let Ok(parsed) = val.parse::<u64>()
        {
            return Some(parsed);
        }
    }
    None
}

impl fmt::Display for ActionableRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] ({}:{}) {} — fix: {}",
            self.code, self.module, self.path, self.message, self.fix
        )
    }
}

impl std::error::Error for ActionableRefusal {}

// ---------------------------------------------------------------------------
// Pure-Rust true Damerau–Levenshtein distance & deterministic typo suggester.
// ---------------------------------------------------------------------------

/// Compute the true unrestricted Damerau–Levenshtein edit distance between two
/// Unicode strings (insertions, deletions, substitutions, and adjacent
/// transpositions each cost 1).
///
/// Uses the Lowrance–Wagner dynamic program over `Vec<char>` with a `BTreeMap`
/// alphabet table (zero `HashMap`, zero external dependencies). Satisfies
/// identity (`d(a, a) == 0`), symmetry (`d(a, b) == d(b, a)`), and the
/// triangle inequality.
#[must_use]
pub fn damerau_levenshtein_distance(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let m = a_chars.len();
    let n = b_chars.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }

    let max_dist = m + n;
    let stride = n + 2;
    let mut d = vec![0usize; (m + 2) * stride];
    d[0] = max_dist;
    for i in 0..=m {
        d[(i + 1) * stride] = max_dist;
        d[(i + 1) * stride + 1] = i;
    }
    for j in 0..=n {
        d[j + 1] = max_dist;
        d[stride + j + 1] = j;
    }

    let mut da: BTreeMap<char, usize> = BTreeMap::new();
    for i in 1..=m {
        let mut db = 0usize;
        for j in 1..=n {
            let k = da.get(&b_chars[j - 1]).copied().unwrap_or(0);
            let l = db;
            let cost = if a_chars[i - 1] == b_chars[j - 1] {
                db = j;
                0
            } else {
                1
            };
            let sub = d[i * stride + j] + cost;
            let ins = d[(i + 1) * stride + j] + 1;
            let del = d[i * stride + (j + 1)] + 1;
            let trans = d[k * stride + l]
                + i.saturating_sub(k).saturating_sub(1)
                + 1
                + j.saturating_sub(l).saturating_sub(1);
            d[(i + 1) * stride + (j + 1)] = sub.min(ins).min(del).min(trans);
        }
        da.insert(a_chars[i - 1], i);
    }

    d[(m + 1) * stride + (n + 1)]
}

/// Suggest the closest valid key for an unknown identifier using true
/// Damerau–Levenshtein distance with strict deterministic tie-breaking.
///
/// Compares ASCII-lowercased distance first, exact-case distance second, and
/// lexicographical key order third — making the winner invariant to any
/// permutation of `valid_keys`. Returns `None` when `unknown` is empty,
/// `valid_keys` is empty, or every candidate exceeds the similarity threshold.
#[must_use]
pub fn suggest_closest_key<'a>(unknown: &str, valid_keys: &[&'a str]) -> Option<&'a str> {
    let unknown_len = unknown.chars().count();
    if unknown_len == 0 || valid_keys.is_empty() {
        return None;
    }
    let max_allowed = match unknown_len {
        1..=2 => 1,
        3..=5 => 2,
        _ => (unknown_len / 2).clamp(2, 4),
    };
    let unknown_lower = unknown.to_lowercase();

    let mut best: Option<(usize, usize, &'a str)> = None;
    for &candidate in valid_keys {
        if candidate.is_empty() {
            continue;
        }
        let cand_lower = candidate.to_lowercase();
        let ci_dist = damerau_levenshtein_distance(&unknown_lower, &cand_lower);
        if ci_dist > max_allowed {
            continue;
        }
        let exact_dist = damerau_levenshtein_distance(unknown, candidate);
        let key = (ci_dist, exact_dist, candidate);
        if best.is_none_or(|current| key < current) {
            best = Some(key);
        }
    }
    best.map(|(_, _, winner)| winner)
}

// ---------------------------------------------------------------------------
// RULE 1.1 limits, OwnerBudgetOverride, and HostPreflight.
// ---------------------------------------------------------------------------

/// Standing `AGENTS.md` RULE 1.1 host ceiling policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rule11Limits {
    /// Maximum host RAM bytes without explicit written owner override.
    pub max_host_bytes: u64,
    /// Maximum concurrent CPU threads/cores without explicit written owner override.
    pub max_threads: u32,
    /// Maximum wall-clock seconds without explicit written owner override.
    pub max_wall_s: u64,
}

impl Rule11Limits {
    /// Canonical standing limits mandated by `AGENTS.md` RULE 1.1
    /// (`16 GiB`, `8` threads, `3600 s`).
    pub const STANDING: Self = Self {
        max_host_bytes: RULE_1_1_MAX_HOST_BYTES,
        max_threads: RULE_1_1_MAX_THREADS,
        max_wall_s: RULE_1_1_MAX_WALL_S,
    };
}

impl Default for Rule11Limits {
    fn default() -> Self {
        Self::STANDING
    }
}

/// Typed record of explicit written owner authorization overriding one or more
/// `RULE 1.1` default ceilings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnerBudgetOverride {
    /// Human owner identity who granted written approval.
    pub approved_by: String,
    /// Written approval locator (message id, ticket, or dated record).
    pub approval_reference: String,
    /// Override host memory ceiling in bytes (`> 0` when present).
    pub max_host_bytes: Option<u64>,
    /// Override concurrent thread ceiling (`> 0` when present).
    pub max_threads: Option<u32>,
    /// Override wall-clock ceiling in seconds (`> 0` when present).
    pub max_wall_s: Option<u64>,
}

impl OwnerBudgetOverride {
    /// Validate that the override carries non-blank provenance and positive bounds.
    pub fn validate(&self) -> Result<(), ActionableRefusal> {
        if self.approved_by.trim().is_empty() {
            return Err(ActionableRefusal::new(
                "preflight.invalid_owner_override",
                "preflight",
                "override.approved_by",
                "OwnerBudgetOverride requires a non-blank human owner identity in `approved_by`",
                "provide the owner identity who granted written RULE 1.1 approval",
                None,
            ));
        }
        if self.approval_reference.trim().is_empty() {
            return Err(ActionableRefusal::new(
                "preflight.invalid_owner_override",
                "preflight",
                "override.approval_reference",
                "OwnerBudgetOverride requires a non-blank written `approval_reference`",
                "record the dated written approval reference for this RULE 1.1 override",
                None,
            ));
        }
        if self.max_host_bytes == Some(0) {
            return Err(ActionableRefusal::new(
                "preflight.invalid_owner_override",
                "preflight",
                "override.max_host_bytes",
                "OwnerBudgetOverride `max_host_bytes` must be positive when specified",
                "set `max_host_bytes` to a positive integer byte ceiling or omit it",
                None,
            ));
        }
        if self.max_threads == Some(0) {
            return Err(ActionableRefusal::new(
                "preflight.invalid_owner_override",
                "preflight",
                "override.max_threads",
                "OwnerBudgetOverride `max_threads` must be at least 1 when specified",
                "set `max_threads` to a positive thread count or omit it",
                None,
            ));
        }
        if self.max_wall_s == Some(0) {
            return Err(ActionableRefusal::new(
                "preflight.invalid_owner_override",
                "preflight",
                "override.max_wall_s",
                "OwnerBudgetOverride `max_wall_s` must be at least 1 second when specified",
                "set `max_wall_s` to a positive duration in seconds or omit it",
                None,
            ));
        }
        Ok(())
    }

    /// Domain-separated canonical BLAKE3 digest of this written override record.
    #[must_use]
    pub fn digest(&self) -> fs_blake3::ContentHash {
        let mut payload = Vec::new();
        let push_bytes = |buf: &mut Vec<u8>, bytes: &[u8]| {
            buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            buf.extend_from_slice(bytes);
        };
        push_bytes(&mut payload, self.approved_by.as_bytes());
        push_bytes(&mut payload, self.approval_reference.as_bytes());
        match self.max_host_bytes {
            Some(v) => {
                payload.push(1);
                payload.extend_from_slice(&v.to_le_bytes());
            }
            None => payload.push(0),
        }
        match self.max_threads {
            Some(v) => {
                payload.push(1);
                payload.extend_from_slice(&v.to_le_bytes());
            }
            None => payload.push(0),
        }
        match self.max_wall_s {
            Some(v) => {
                payload.push(1);
                payload.extend_from_slice(&v.to_le_bytes());
            }
            None => payload.push(0),
        }
        fs_blake3::hash_domain(OWNER_OVERRIDE_DOMAIN, &payload)
    }
}

/// Receipt emitted when a host resource request clears OS + `RULE 1.1` preflight.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreflightAdmission {
    /// Admitted workspace memory request in bytes.
    pub admitted_bytes: u64,
    /// Admitted concurrent thread/core request.
    pub admitted_threads: u32,
    /// Admitted wall-clock duration in seconds.
    pub admitted_wall_s: u64,
    /// Effective host byte ceiling after combining `RULE 1.1` (or override) and OS limits.
    pub effective_host_bytes: u64,
    /// Effective thread ceiling after combining `RULE 1.1` (or override) and cgroup CPU quota.
    pub effective_threads: u32,
    /// Effective wall-clock ceiling in seconds.
    pub effective_wall_s: u64,
    /// OS limit probe snapshot used for admission.
    pub probe: OsLimitProbe,
    /// BLAKE3 digest of the active written [`OwnerBudgetOverride`], if any.
    pub override_digest: Option<fs_blake3::ContentHash>,
}

impl PreflightAdmission {
    /// Canonical single-line deterministic JSON receipt.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(320);
        let _ = write!(
            out,
            "{{\"ok\":true,\"admitted\":{{\"bytes\":{},\"threads\":{},\"wall_s\":{}}},\"effective_limits\":{{\"max_host_bytes\":{},\"max_threads\":{},\"max_wall_s\":{}}},\"probe\":{},\"override_digest\":",
            self.admitted_bytes,
            self.admitted_threads,
            self.admitted_wall_s,
            self.effective_host_bytes,
            self.effective_threads,
            self.effective_wall_s,
            self.probe.to_json(),
        );
        match self.override_digest {
            Some(hash) => {
                let hex = hash.to_string();
                push_json_str(&mut out, &hex);
            }
            None => out.push_str("null"),
        }
        out.push('}');
        out
    }
}

/// Host admission gate enforcing OS address-space (`RLIMIT_AS`), Linux cgroup
/// CPU quota, and `AGENTS.md` `RULE 1.1` ceilings before large arena construction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostPreflight {
    probe: OsLimitProbe,
    rule_1_1: Rule11Limits,
    owner_override: Option<OwnerBudgetOverride>,
}

impl HostPreflight {
    /// Build a preflight gate from the host's once-per-startup [`probe_os_limits`]
    /// and standing `RULE 1.1` limits (`16 GiB`, `8` threads, `3600 s`).
    #[must_use]
    pub fn from_host() -> Self {
        Self {
            probe: probe_os_limits(),
            rule_1_1: Rule11Limits::STANDING,
            owner_override: None,
        }
    }

    /// Build a deterministic preflight gate with an explicit [`OsLimitProbe`]
    /// (for offline evaluation, container simulation, and Gauntlet tests).
    #[must_use]
    pub const fn with_probe(probe: OsLimitProbe) -> Self {
        Self {
            probe,
            rule_1_1: Rule11Limits::STANDING,
            owner_override: None,
        }
    }

    /// Attach a validated explicit written [`OwnerBudgetOverride`].
    pub fn with_owner_override(
        mut self,
        override_record: OwnerBudgetOverride,
    ) -> Result<Self, ActionableRefusal> {
        override_record.validate()?;
        self.owner_override = Some(override_record);
        Ok(self)
    }

    /// The OS limit probe snapshot held by this preflight gate.
    #[must_use]
    pub const fn probe(&self) -> OsLimitProbe {
        self.probe
    }

    /// Standing `RULE 1.1` base limits.
    #[must_use]
    pub const fn rule_1_1(&self) -> Rule11Limits {
        self.rule_1_1
    }

    /// Installed owner override record, if any.
    #[must_use]
    pub fn owner_override(&self) -> Option<&OwnerBudgetOverride> {
        self.owner_override.as_ref()
    }

    /// Policy memory ceiling before applying any tighter OS address-space bound.
    #[must_use]
    pub fn policy_host_bytes_ceiling(&self) -> u64 {
        self.owner_override
            .as_ref()
            .and_then(|o| o.max_host_bytes)
            .unwrap_or(self.rule_1_1.max_host_bytes)
    }

    /// Effective memory ceiling: `min(policy_ceiling, os_available_address_space)`.
    #[must_use]
    pub fn effective_host_bytes_ceiling(&self) -> u64 {
        let policy = self.policy_host_bytes_ceiling();
        match self.probe.available_address_space_bytes() {
            Some(os_avail) => policy.min(os_avail),
            None => policy,
        }
    }

    /// Policy thread ceiling before applying any tighter Linux cgroup CPU quota.
    #[must_use]
    pub fn policy_threads_ceiling(&self) -> u32 {
        self.owner_override
            .as_ref()
            .and_then(|o| o.max_threads)
            .unwrap_or(self.rule_1_1.max_threads)
    }

    /// Effective thread ceiling: `min(policy_threads, cgroup_cpu_quota_threads)`.
    #[must_use]
    pub fn effective_threads_ceiling(&self) -> u32 {
        let policy = self.policy_threads_ceiling();
        match self.probe.cgroup_cpu_quota_threads {
            Some(quota) => policy.min(quota),
            None => policy,
        }
    }

    /// Effective wall-clock ceiling in seconds.
    #[must_use]
    pub fn effective_wall_s_ceiling(&self) -> u64 {
        self.owner_override
            .as_ref()
            .and_then(|o| o.max_wall_s)
            .unwrap_or(self.rule_1_1.max_wall_s)
    }

    /// Admit a requested `(bytes, threads, wall_s)` budget against `RULE 1.1`
    /// and probed OS limits.
    pub fn check_request(
        &self,
        requested_bytes: u64,
        requested_threads: u32,
        requested_wall_s: u64,
    ) -> Result<PreflightAdmission, ActionableRefusal> {
        if requested_threads == 0 {
            return Err(ActionableRefusal::new(
                "preflight.invalid_threads",
                "preflight",
                "budget.threads",
                "Requested thread count is 0; at least 1 thread is required",
                format!(
                    "set budget.threads to an integer in 1..={} threads",
                    self.effective_threads_ceiling()
                ),
                None,
            ));
        }

        let policy_threads = self.policy_threads_ceiling();
        if requested_threads > policy_threads {
            return Err(ActionableRefusal::new(
                "preflight.rule_1_1_threads_exceeded",
                "preflight",
                "budget.threads",
                format!(
                    "Requested {requested_threads} threads exceeds RULE 1.1 ceiling of {policy_threads} threads without an explicit written owner override"
                ),
                format!(
                    "reduce budget.threads to <= {policy_threads} threads, or supply a written OwnerBudgetOverride"
                ),
                None,
            ));
        }

        if let Some(quota) = self.probe.cgroup_cpu_quota_threads
            && requested_threads > quota
        {
            return Err(ActionableRefusal::new(
                "preflight.cgroup_cpu_quota_exceeded",
                "preflight",
                "budget.threads",
                format!(
                    "Requested {requested_threads} threads exceeds the container cgroup CPU quota of {quota} threads"
                ),
                format!(
                    "reduce budget.threads to <= {quota} threads to match the host cgroup CPU quota"
                ),
                None,
            ));
        }

        let wall_ceiling = self.effective_wall_s_ceiling();
        if requested_wall_s > wall_ceiling {
            return Err(ActionableRefusal::new(
                "preflight.rule_1_1_wall_exceeded",
                "preflight",
                "budget.wall_s",
                format!(
                    "Requested wall limit {requested_wall_s} s exceeds RULE 1.1 ceiling of {wall_ceiling} s without an explicit written owner override"
                ),
                format!(
                    "reduce budget.wall_s to <= {wall_ceiling} s, or supply a written OwnerBudgetOverride"
                ),
                None,
            ));
        }

        let policy_bytes = self.policy_host_bytes_ceiling();
        if requested_bytes > policy_bytes {
            return Err(ActionableRefusal::new(
                "preflight.rule_1_1_memory_exceeded",
                "preflight",
                "budget.mem_bytes",
                format!(
                    "Requested {requested_bytes} bytes exceeds RULE 1.1 host memory ceiling of {policy_bytes} bytes (16 GiB default) without an explicit written owner override"
                ),
                format!(
                    "reduce memory footprint to <= {policy_bytes} bytes (coarsen mesh/grid or reduce table capacity), or supply a written OwnerBudgetOverride"
                ),
                Some(requested_bytes),
            ));
        }

        if let Some(os_avail) = self.probe.available_address_space_bytes()
            && requested_bytes > os_avail
        {
            return Err(ActionableRefusal::new(
                "preflight.address_space_exceeded",
                "preflight",
                "budget.mem_bytes",
                format!(
                    "Requested {requested_bytes} bytes exceeds available OS address space of {os_avail} bytes (source={})",
                    self.probe.source.as_str()
                ),
                format!(
                    "reduce requested workspace to <= {os_avail} bytes or raise process RLIMIT_AS"
                ),
                Some(requested_bytes),
            ));
        }

        Ok(PreflightAdmission {
            admitted_bytes: requested_bytes,
            admitted_threads: requested_threads,
            admitted_wall_s: requested_wall_s,
            effective_host_bytes: self.effective_host_bytes_ceiling(),
            effective_threads: self.effective_threads_ceiling(),
            effective_wall_s: wall_ceiling,
            probe: self.probe,
            override_digest: self.owner_override.as_ref().map(OwnerBudgetOverride::digest),
        })
    }

    /// Admit a [`CapabilityToken`] against OS limits and `RULE 1.1` before
    /// registering a session in [`crate::Governor`].
    pub fn check_capability_token(
        &self,
        token: &CapabilityToken,
    ) -> Result<PreflightAdmission, ActionableRefusal> {
        if !token.wall_s.is_finite() || token.wall_s < 0.0 {
            return Err(ActionableRefusal::new(
                "preflight.invalid_wall_s",
                "preflight",
                "token.wall_s",
                format!(
                    "Capability token wall_s value {} is not finite and non-negative",
                    token.wall_s
                ),
                format!(
                    "set token.wall_s to a finite value in 0..={} s",
                    self.effective_wall_s_ceiling()
                ),
                None,
            ));
        }
        let threads = u32::try_from(token.cores).unwrap_or(u32::MAX);
        let wall_ceil = token.wall_s.ceil();
        let wall_s = if wall_ceil >= u64::MAX as f64 {
            u64::MAX
        } else {
            wall_ceil as u64
        };
        self.check_request(token.mem_bytes, threads, wall_s)
    }

    /// Run preflight admission and materialize a bounded [`HostBudgetLedger`].
    pub fn build_ledger(
        &self,
        requested_bytes: u64,
        requested_threads: u32,
        requested_wall_s: u64,
    ) -> Result<HostBudgetLedger, ActionableRefusal> {
        let admission = self.check_request(requested_bytes, requested_threads, requested_wall_s)?;
        Ok(HostBudgetLedger::new(admission.admitted_bytes, self.probe))
    }
}

// ---------------------------------------------------------------------------
// Overflow-safe HostBudgetLedger.
// ---------------------------------------------------------------------------

/// Accounting delta emitted by [`HostBudgetLedger::reconcile_retained`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetainedDelta {
    /// Previously retained bytes for the module.
    pub previous: u64,
    /// Newly retained bytes for the module.
    pub current: u64,
    /// Net bytes newly charged (`current - previous` when growing).
    pub added: u64,
    /// Net bytes released (`previous - current` when shrinking).
    pub freed: u64,
}

/// Read-only point-in-time snapshot of a [`HostBudgetLedger`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostBudgetSnapshot {
    /// Admitted host memory ceiling in bytes.
    pub host_budget_bytes: u64,
    /// Total currently charged bytes.
    pub used_bytes: u64,
    /// Remaining budget bytes (`host_budget_bytes - used_bytes`).
    pub remaining_bytes: u64,
    /// Remaining OS address-space headroom in bytes, if finite.
    pub available_address_space_bytes: Option<u64>,
    /// Per-module retained workspace bytes (deterministic key order).
    pub retained_by_module: BTreeMap<String, u64>,
}

/// Overflow-safe host workspace budget ledger paired with startup OS address-space
/// headroom.
///
/// Conservation invariant: `used() + remaining() == host_budget()` holds after
/// every charge, release, reconciliation, retry, and rollback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostBudgetLedger {
    host_budget_bytes: u64,
    used_bytes: u64,
    unattributed_bytes: u64,
    retained_by_module: BTreeMap<String, u64>,
    probe: OsLimitProbe,
}

impl HostBudgetLedger {
    /// Construct a fresh ledger capped at `host_budget_bytes` with an OS probe.
    #[must_use]
    pub fn new(host_budget_bytes: u64, probe: OsLimitProbe) -> Self {
        Self {
            host_budget_bytes,
            used_bytes: 0,
            unattributed_bytes: 0,
            retained_by_module: BTreeMap::new(),
            probe,
        }
    }

    /// Construct a fresh ledger capped at `preflight.effective_host_bytes_ceiling()`.
    #[must_use]
    pub fn from_preflight(preflight: &HostPreflight) -> Self {
        Self::new(preflight.effective_host_bytes_ceiling(), preflight.probe())
    }

    /// Configured host budget ceiling in bytes.
    #[must_use]
    pub const fn host_budget(&self) -> u64 {
        self.host_budget_bytes
    }

    /// Total bytes currently charged across all modules and unattributed allocations.
    #[must_use]
    pub const fn used(&self) -> u64 {
        self.used_bytes
    }

    /// Remaining host budget in bytes (`host_budget() - used()`).
    #[must_use]
    pub const fn remaining(&self) -> u64 {
        self.host_budget_bytes - self.used_bytes
    }

    /// Remaining OS address-space headroom in bytes (`probe.available - used`),
    /// or `None` when no finite OS address-space limit was observed.
    #[must_use]
    pub const fn available_address_space(&self) -> Option<u64> {
        match self.probe.available_address_space_bytes() {
            Some(avail) => Some(avail.saturating_sub(self.used_bytes)),
            None => None,
        }
    }

    /// Underlying OS limit probe.
    #[must_use]
    pub const fn probe(&self) -> OsLimitProbe {
        self.probe
    }

    /// Bytes currently attributed to a specific module.
    #[must_use]
    pub fn module_retained(&self, module_id: &str) -> u64 {
        self.retained_by_module
            .get(module_id)
            .copied()
            .unwrap_or(0)
    }

    /// Deterministic map of per-module retained bytes.
    #[must_use]
    pub fn retained_by_module(&self) -> &BTreeMap<String, u64> {
        &self.retained_by_module
    }

    /// Point-in-time snapshot of budget usage and module retention.
    #[must_use]
    pub fn snapshot(&self) -> HostBudgetSnapshot {
        HostBudgetSnapshot {
            host_budget_bytes: self.host_budget_bytes,
            used_bytes: self.used_bytes,
            remaining_bytes: self.remaining(),
            available_address_space_bytes: self.available_address_space(),
            retained_by_module: self.retained_by_module.clone(),
        }
    }

    /// Overflow-free affordability check against BOTH `host_budget` and OS
    /// `available_address_space()`.
    ///
    /// Uses `count > 0 && bytes_per_item > remaining / count` so `u64`
    /// multiplication can never wrap or overflow for any `(bytes_per_item, count)`.
    #[must_use]
    pub const fn can_afford(&self, bytes_per_item: u64, count: u64) -> bool {
        let remaining = self.remaining();
        if count > 0 && bytes_per_item > remaining / count {
            return false;
        }
        if let Some(os_avail) = self.available_address_space()
            && count > 0
            && bytes_per_item > os_avail / count
        {
            return false;
        }
        true
    }

    /// Overflow-free check for an arbitrary `u128` byte demand against BOTH
    /// `host_budget` and OS `available_address_space()`.
    #[must_use]
    pub fn can_afford_u128(&self, total_bytes: u128) -> bool {
        let Ok(bytes) = u64::try_from(total_bytes) else {
            return false;
        };
        self.can_afford(bytes, 1)
    }

    /// Pre-allocation check and unattributed charge for `count` items of
    /// `bytes_per_item` bytes each. Never wraps or overflows `u64`.
    pub fn charge(&mut self, bytes_per_item: u64, count: u64) -> Result<u64, ActionableRefusal> {
        let total = self.check_pre_allocation("host_budget", "allocation", bytes_per_item, count)?;
        self.used_bytes += total;
        self.unattributed_bytes += total;
        Ok(total)
    }

    /// Pre-allocation check and module-attributed charge for `count` items of
    /// `bytes_per_item` bytes each. Never wraps or overflows `u64`.
    pub fn charge_for_module(
        &mut self,
        module_id: &str,
        bytes_per_item: u64,
        count: u64,
    ) -> Result<u64, ActionableRefusal> {
        let total = self.check_pre_allocation(module_id, "workspace", bytes_per_item, count)?;
        self.used_bytes += total;
        let entry = self
            .retained_by_module
            .entry(module_id.to_owned())
            .or_insert(0);
        *entry += total;
        Ok(total)
    }

    /// Release previously charged unattributed bytes. Refuses over-release cleanly.
    pub fn release(&mut self, bytes: u64) -> Result<(), ActionableRefusal> {
        if bytes > self.unattributed_bytes {
            return Err(ActionableRefusal::new(
                "preflight.invalid_release",
                "preflight",
                "host_budget.release",
                format!(
                    "Attempted to release {bytes} unattributed bytes when only {} unattributed bytes are charged",
                    self.unattributed_bytes
                ),
                format!(
                    "release at most {} unattributed bytes or use reconcile_retained for module-attributed buffers",
                    self.unattributed_bytes
                ),
                None,
            ));
        }
        self.unattributed_bytes -= bytes;
        self.used_bytes -= bytes;
        Ok(())
    }

    /// Reconcile a module's retained workspace footprint across step boundaries.
    ///
    /// Frees bytes when `new_retained_bytes < previous`; checks BOTH
    /// `host_budget` and `available_address_space()` before mutating when
    /// `new_retained_bytes > previous`.
    pub fn reconcile_retained(
        &mut self,
        module_id: &str,
        new_retained_bytes: u64,
    ) -> Result<RetainedDelta, ActionableRefusal> {
        let previous = self.module_retained(module_id);
        if new_retained_bytes == previous {
            return Ok(RetainedDelta {
                previous,
                current: new_retained_bytes,
                added: 0,
                freed: 0,
            });
        }
        if new_retained_bytes < previous {
            let freed = previous - new_retained_bytes;
            self.used_bytes -= freed;
            if new_retained_bytes == 0 {
                self.retained_by_module.remove(module_id);
            } else {
                self.retained_by_module
                    .insert(module_id.to_owned(), new_retained_bytes);
            }
            return Ok(RetainedDelta {
                previous,
                current: new_retained_bytes,
                added: 0,
                freed,
            });
        }
        let added = new_retained_bytes - previous;
        self.check_pre_allocation(module_id, "retained_bytes", added, 1)?;
        self.used_bytes += added;
        self.retained_by_module
            .insert(module_id.to_owned(), new_retained_bytes);
        Ok(RetainedDelta {
            previous,
            current: new_retained_bytes,
            added,
            freed: 0,
        })
    }

    /// Map current workspace utilization onto [`crate::Governor`]'s declared
    /// `1..=3` memory-pressure degradation ladder using exact integer ratios:
    /// - `< 75%` -> `None`
    /// - `75%..90%` -> `Some(1)` (`SpillColdArenas`)
    /// - `90%..100%` -> `Some(2)` (`CoarsenAdaptively`)
    /// - `>= 100%` (or exhausted OS address-space headroom) -> `Some(3)` (`PauseSerializeResume`).
    #[must_use]
    pub const fn pressure_level(&self) -> Option<u8> {
        if let Some(os_avail) = self.available_address_space()
            && os_avail == 0
        {
            return Some(3);
        }
        if self.host_budget_bytes == 0 {
            return Some(3);
        }
        let used = self.used_bytes as u128;
        let budget = self.host_budget_bytes as u128;
        if used >= budget {
            Some(3)
        } else if used * 10 >= budget * 9 {
            Some(2)
        } else if used * 4 >= budget * 3 {
            Some(1)
        } else {
            None
        }
    }

    fn check_pre_allocation(
        &self,
        module_id: &str,
        path: &str,
        bytes_per_item: u64,
        count: u64,
    ) -> Result<u64, ActionableRefusal> {
        let remaining = self.remaining();
        let budget_exceeded = count > 0 && bytes_per_item > remaining / count;
        if budget_exceeded {
            let requested_u128 = u128::from(bytes_per_item) * u128::from(count);
            let estimate_u128 = u128::from(self.used_bytes) + requested_u128;
            let estimate_bytes = u64::try_from(estimate_u128).unwrap_or(u64::MAX);
            return Err(ActionableRefusal::new(
                format!("{module_id}.budget_exceeded"),
                module_id,
                path,
                format!(
                    "Allocation of {count} x {bytes_per_item} bytes ({requested_u128} bytes) exceeds remaining host budget ({remaining} bytes remaining of {} bytes; used={})",
                    self.host_budget_bytes, self.used_bytes
                ),
                format!(
                    "reduce requested allocation to fit within {remaining} remaining bytes, or raise host_budget to at least {estimate_bytes} bytes"
                ),
                Some(estimate_bytes),
            ));
        }

        // Because `count == 0 || bytes_per_item <= remaining / count`,
        // `bytes_per_item * count` is mathematically guaranteed <= remaining <= u64::MAX.
        let total = if count == 0 {
            0
        } else {
            bytes_per_item * count
        };

        if let Some(os_avail) = self.available_address_space()
            && count > 0
            && bytes_per_item > os_avail / count
        {
            let estimate_bytes = self.used_bytes.saturating_add(total);
            return Err(ActionableRefusal::new(
                format!("{module_id}.address_space_exceeded"),
                module_id,
                path,
                format!(
                    "Allocation of {total} bytes exceeds remaining OS address-space headroom ({os_avail} bytes available; source={})",
                    self.probe.source.as_str()
                ),
                format!("reduce allocation to <= {os_avail} bytes or raise process RLIMIT_AS"),
                Some(estimate_bytes),
            ));
        }

        Ok(total)
    }
}

// ---------------------------------------------------------------------------
// Module-local transactional overflow & substep-refinement retry protocol.
// ---------------------------------------------------------------------------

/// Step outcome returned by a module participating in [`TransactionalStepDriver`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModuleStepOutcome {
    /// Attempt succeeded; uncommitted outputs are ready to commit.
    Ok,
    /// One or more module-local tables/grids ran out of preallocated capacity.
    Overflow {
        /// Minimum needed row/entry capacity per named table/grid.
        needed_rows: BTreeMap<String, u32>,
        /// Extra host bytes requested outside table-row growth.
        extra_host_bytes: u64,
    },
    /// Stability/CFL condition requires doubling internal substeps and retrying.
    RefineSubsteps,
}

/// Capacity descriptor for one growable table or sparse grid owned by a module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TableCapacity {
    /// Current allocated capacity in rows/entries.
    pub capacity: u32,
    /// Fixed byte cost per row/entry.
    pub bytes_per_row: u64,
    /// Maximum allowed row count (type/index ceiling; defaults to `u32::MAX`).
    pub max_rows: u32,
}

impl TableCapacity {
    /// Create a table capacity descriptor bounded by `u32::MAX` rows.
    #[must_use]
    pub const fn new(capacity: u32, bytes_per_row: u64) -> Self {
        Self {
            capacity,
            bytes_per_row,
            max_rows: u32::MAX,
        }
    }

    /// Narrow the maximum permissible row count for this table.
    #[must_use]
    pub const fn with_max_rows(mut self, max_rows: u32) -> Self {
        self.max_rows = max_rows;
        self
    }
}

/// Strategy selected by [`TransactionalStepDriver`] when admitting table growth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrowthStrategy {
    /// `2x` geometric doubling (clamped to type limits) fit within remaining budget.
    Geometric2x,
    /// `2x` exceeded remaining budget; fell back to exact `1x` requested capacity.
    Exact1xFallback,
}

/// Audit record of one admitted capacity growth inside a transactional step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrowthEvent {
    /// 1-based attempt ordinal that triggered this growth.
    pub attempt: u32,
    /// Whether `2x` geometric growth or `1x` exact fallback was admitted.
    pub strategy: GrowthStrategy,
    /// Map of `table_name -> (old_capacity, new_capacity)` for every grown table.
    pub grown_tables: BTreeMap<String, (u32, u32)>,
    /// Exact extra bytes charged to the [`HostBudgetLedger`].
    pub charged_bytes: u64,
}

/// Completion receipt returned by [`TransactionalStepDriver::execute_module`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepExecutionReceipt {
    /// Module identifier.
    pub module: String,
    /// Total attempts executed (including the final `Ok` attempt).
    pub attempts: u32,
    /// Number of `Overflow` retries admitted.
    pub overflow_retries: u32,
    /// Number of `RefineSubsteps` doublings performed.
    pub substep_refinements: u32,
    /// Initial subdivision count (restored upon `Ok`).
    pub initial_subdivisions: u32,
    /// Peak subdivision count reached during the step.
    pub peak_subdivisions: u32,
    /// Chronological list of admitted table-growth events.
    pub growth_events: Vec<GrowthEvent>,
}

/// Structured failure emitted by [`TransactionalStepDriver::execute_module`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepDriverError {
    /// Even exact `1x` requested capacity exceeded host budget, OS address space,
    /// or table row ceiling. Uncommitted outputs have been rolled back.
    BudgetRefusal(ActionableRefusal),
    /// Module returned `Overflow` without requesting larger capacity, named an
    /// unregistered table, or exceeded the retry guard.
    ProtocolViolation(ActionableRefusal),
    /// `RefineSubsteps` would overflow `u32` or exceed `max_subdivisions`.
    SubstepOverflow(ActionableRefusal),
}

impl StepDriverError {
    /// Borrow the underlying structured [`ActionableRefusal`].
    #[must_use]
    pub const fn as_refusal(&self) -> &ActionableRefusal {
        match self {
            StepDriverError::BudgetRefusal(r)
            | StepDriverError::ProtocolViolation(r)
            | StepDriverError::SubstepOverflow(r) => r,
        }
    }

    /// Consume the error and return its [`ActionableRefusal`].
    #[must_use]
    pub fn into_refusal(self) -> ActionableRefusal {
        match self {
            StepDriverError::BudgetRefusal(r)
            | StepDriverError::ProtocolViolation(r)
            | StepDriverError::SubstepOverflow(r) => r,
        }
    }
}

impl fmt::Display for StepDriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.as_refusal())
    }
}

impl std::error::Error for StepDriverError {}

/// Interface implemented by a solver/physics module driven by
/// [`TransactionalStepDriver`].
pub trait TransactionalModule {
    /// Stable module name for budget attribution and structured refusals.
    fn module_id(&self) -> &str;

    /// Current capacity descriptors for every growable table/grid owned by this module.
    fn table_capacities(&self) -> BTreeMap<String, TableCapacity>;

    /// Roll back all uncommitted rows/metadata appended during the failed attempt
    /// while leaving upstream and prior committed outputs completely intact.
    fn rollback_uncommitted(&mut self);

    /// Grow each named table to its newly admitted capacity. Invoked only after
    /// [`HostBudgetLedger`] has admitted and charged the exact byte delta.
    fn apply_table_growth(&mut self, new_capacities: &BTreeMap<String, u32>);

    /// Execute one attempt of the step with `subdivisions` internal substeps.
    fn try_step(&mut self, subdivisions: u32) -> ModuleStepOutcome;

    /// Commit uncommitted outputs once `try_step` returns [`ModuleStepOutcome::Ok`].
    fn commit_step(&mut self);
}

/// Module-local transactional retry coordinator implementing:
/// - uncommitted rollback on `Overflow` / `RefineSubsteps`;
/// - `2x` geometric growth -> `1x` exact capacity fallback -> fail-closed
///   [`StepDriverError::BudgetRefusal`] with exact `estimate_bytes`;
/// - `!grew` infinite-loop guard -> [`StepDriverError::ProtocolViolation`];
/// - overflow-checked substep doubling (`subdivisions <= u32::MAX / 2`) with
///   automatic reset to `initial_subdivisions` upon completion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransactionalStepDriver {
    initial_subdivisions: u32,
    current_subdivisions: u32,
    max_subdivisions: u32,
    max_overflow_retries: u32,
}

impl Default for TransactionalStepDriver {
    fn default() -> Self {
        Self {
            initial_subdivisions: 1,
            current_subdivisions: 1,
            max_subdivisions: u32::MAX,
            max_overflow_retries: DEFAULT_MAX_OVERFLOW_RETRIES,
        }
    }
}

impl TransactionalStepDriver {
    /// Create a transactional driver with the given initial substep count (`>= 1`).
    pub fn new(initial_subdivisions: u32) -> Result<Self, ActionableRefusal> {
        if initial_subdivisions == 0 {
            return Err(ActionableRefusal::new(
                "step-driver.invalid_subdivisions",
                "step-driver",
                "initial_subdivisions",
                "initial_subdivisions must be at least 1",
                "set initial_subdivisions to an integer in 1..=2147483647",
                None,
            ));
        }
        Ok(Self {
            initial_subdivisions,
            current_subdivisions: initial_subdivisions,
            max_subdivisions: u32::MAX,
            max_overflow_retries: DEFAULT_MAX_OVERFLOW_RETRIES,
        })
    }

    /// Cap the maximum permitted substep count during `RefineSubsteps`.
    pub fn with_max_subdivisions(mut self, max_subdivisions: u32) -> Result<Self, ActionableRefusal> {
        if max_subdivisions < self.initial_subdivisions {
            return Err(ActionableRefusal::new(
                "step-driver.invalid_max_subdivisions",
                "step-driver",
                "max_subdivisions",
                format!(
                    "max_subdivisions ({max_subdivisions}) cannot be smaller than initial_subdivisions ({})",
                    self.initial_subdivisions
                ),
                format!(
                    "set max_subdivisions >= {}",
                    self.initial_subdivisions
                ),
                None,
            ));
        }
        self.max_subdivisions = max_subdivisions;
        Ok(self)
    }

    /// Cap the maximum number of overflow retries permitted within one step.
    pub fn with_max_overflow_retries(
        mut self,
        max_overflow_retries: u32,
    ) -> Result<Self, ActionableRefusal> {
        if max_overflow_retries == 0 {
            return Err(ActionableRefusal::new(
                "step-driver.invalid_max_overflow_retries",
                "step-driver",
                "max_overflow_retries",
                "max_overflow_retries must be at least 1",
                "set max_overflow_retries to an integer in 1..=1024",
                None,
            ));
        }
        self.max_overflow_retries = max_overflow_retries;
        Ok(self)
    }

    /// Configured baseline subdivisions restored after every completed tick.
    #[must_use]
    pub const fn initial_subdivisions(&self) -> u32 {
        self.initial_subdivisions
    }

    /// Current subdivisions value (equals `initial_subdivisions()` between steps).
    #[must_use]
    pub const fn current_subdivisions(&self) -> u32 {
        self.current_subdivisions
    }

    /// Run one transactional module step against `ledger`.
    #[allow(clippy::too_many_lines)] // Single transactional state machine kept cohesive.
    pub fn execute_module<M: TransactionalModule>(
        &mut self,
        module: &mut M,
        ledger: &mut HostBudgetLedger,
    ) -> Result<StepExecutionReceipt, StepDriverError> {
        let module_id = module.module_id().to_owned();
        self.current_subdivisions = self.initial_subdivisions;
        let mut peak_subdivisions = self.initial_subdivisions;
        let mut attempts = 0u32;
        let mut overflow_retries = 0u32;
        let mut substep_refinements = 0u32;
        let mut growth_events = Vec::new();

        loop {
            attempts = attempts.saturating_add(1);
            match module.try_step(self.current_subdivisions) {
                ModuleStepOutcome::Ok => {
                    module.commit_step();
                    self.current_subdivisions = self.initial_subdivisions;
                    return Ok(StepExecutionReceipt {
                        module: module_id,
                        attempts,
                        overflow_retries,
                        substep_refinements,
                        initial_subdivisions: self.initial_subdivisions,
                        peak_subdivisions,
                        growth_events,
                    });
                }
                ModuleStepOutcome::RefineSubsteps => {
                    module.rollback_uncommitted();
                    if self.current_subdivisions > u32::MAX / 2 {
                        let current = self.current_subdivisions;
                        self.current_subdivisions = self.initial_subdivisions;
                        return Err(StepDriverError::SubstepOverflow(ActionableRefusal::new(
                            format!("{module_id}.substeps_overflow"),
                            &module_id,
                            "subdivisions",
                            format!(
                                "Cannot double subdivisions from {current}: exceeds u32::MAX / 2 ({})",
                                u32::MAX / 2
                            ),
                            "reduce outer time step dt or relax stiffness so substeps stay <= u32::MAX / 2",
                            None,
                        )));
                    }
                    let next_subdivisions = self.current_subdivisions * 2;
                    if next_subdivisions > self.max_subdivisions {
                        let current = self.current_subdivisions;
                        let limit = self.max_subdivisions;
                        self.current_subdivisions = self.initial_subdivisions;
                        return Err(StepDriverError::SubstepOverflow(ActionableRefusal::new(
                            format!("{module_id}.substeps_exceeded"),
                            &module_id,
                            "subdivisions",
                            format!(
                                "Doubling subdivisions from {current} to {next_subdivisions} exceeds max_subdivisions ({limit})"
                            ),
                            format!(
                                "reduce outer time step dt or raise max_subdivisions above {next_subdivisions}"
                            ),
                            None,
                        )));
                    }
                    self.current_subdivisions = next_subdivisions;
                    peak_subdivisions = peak_subdivisions.max(next_subdivisions);
                    substep_refinements = substep_refinements.saturating_add(1);
                }
                ModuleStepOutcome::Overflow {
                    needed_rows,
                    extra_host_bytes,
                } => {
                    // Step 1: roll back uncommitted rows/metadata for this module only.
                    module.rollback_uncommitted();

                    if overflow_retries >= self.max_overflow_retries {
                        self.current_subdivisions = self.initial_subdivisions;
                        return Err(StepDriverError::ProtocolViolation(ActionableRefusal::new(
                            format!("{module_id}.overflow_retry_limit"),
                            &module_id,
                            "overflow_retries",
                            format!(
                                "Module '{module_id}' exceeded max_overflow_retries ({}) without completing step",
                                self.max_overflow_retries
                            ),
                            "check module capacity estimation so needed_rows converges within the retry budget",
                            None,
                        )));
                    }

                    let current_caps = module.table_capacities();
                    let valid_table_names: Vec<&str> =
                        current_caps.keys().map(String::as_str).collect();

                    let mut plan_2x: BTreeMap<String, u32> = BTreeMap::new();
                    let mut plan_1x: BTreeMap<String, u32> = BTreeMap::new();
                    let mut delta_2x_u128 = u128::from(extra_host_bytes);
                    let mut delta_1x_u128 = u128::from(extra_host_bytes);
                    let mut any_table_grew = false;

                    for (table_name, &need) in &needed_rows {
                        let Some(table) = current_caps.get(table_name) else {
                            self.current_subdivisions = self.initial_subdivisions;
                            return Err(StepDriverError::ProtocolViolation(
                                ActionableRefusal::unknown_key(
                                    &module_id,
                                    "needed_rows",
                                    table_name,
                                    &valid_table_names,
                                ),
                            ));
                        };
                        if need > table.max_rows {
                            let extra_rows = u128::from(need.saturating_sub(table.capacity));
                            let req_bytes = extra_rows * u128::from(table.bytes_per_row)
                                + u128::from(extra_host_bytes);
                            let estimate_bytes = u64::try_from(
                                u128::from(ledger.used()) + req_bytes,
                            )
                            .unwrap_or(u64::MAX);
                            self.current_subdivisions = self.initial_subdivisions;
                            return Err(StepDriverError::BudgetRefusal(ActionableRefusal::new(
                                format!("{module_id}.table_row_limit_exceeded"),
                                &module_id,
                                format!("tables.{table_name}"),
                                format!(
                                    "Table '{table_name}' needs {need} rows, exceeding its hard limit of {} rows (current capacity={})",
                                    table.max_rows, table.capacity
                                ),
                                format!(
                                    "coarsen discretization or reduce active pairs so '{table_name}' stays <= {} rows",
                                    table.max_rows
                                ),
                                Some(estimate_bytes),
                            )));
                        }
                        if need > table.capacity {
                            any_table_grew = true;
                            let cap_2x = table
                                .capacity
                                .saturating_mul(2)
                                .max(need)
                                .min(table.max_rows);
                            let cap_1x = need;
                            delta_2x_u128 +=
                                u128::from(cap_2x - table.capacity) * u128::from(table.bytes_per_row);
                            delta_1x_u128 +=
                                u128::from(cap_1x - table.capacity) * u128::from(table.bytes_per_row);
                            plan_2x.insert(table_name.clone(), cap_2x);
                            plan_1x.insert(table_name.clone(), cap_1x);
                        }
                    }

                    // Step 4: Infinite-loop guard (!grew => ProtocolViolation).
                    let grew = any_table_grew || extra_host_bytes > 0;
                    if !grew {
                        self.current_subdivisions = self.initial_subdivisions;
                        return Err(StepDriverError::ProtocolViolation(ActionableRefusal::new(
                            format!("{module_id}.protocol_violation"),
                            &module_id,
                            "needed_rows",
                            format!(
                                "Module '{module_id}' returned Overflow without requesting larger table capacity or extra host bytes"
                            ),
                            "return needed_rows strictly greater than current table capacity (or extra_host_bytes > 0) when signaling Overflow",
                            None,
                        )));
                    }

                    // Step 2: Try 2x geometric growth first; fall back to exact 1x if 2x exceeds budget.
                    let (strategy, chosen_plan, chosen_delta_u128) =
                        if ledger.can_afford_u128(delta_2x_u128) {
                            (GrowthStrategy::Geometric2x, plan_2x, delta_2x_u128)
                        } else if ledger.can_afford_u128(delta_1x_u128) {
                            (GrowthStrategy::Exact1xFallback, plan_1x, delta_1x_u128)
                        } else {
                            // Step 3: Even exact 1x exceeds remaining budget or OS address space -> fail closed.
                            let estimate_u128 = u128::from(ledger.used()) + delta_1x_u128;
                            let estimate_bytes =
                                u64::try_from(estimate_u128).unwrap_or(u64::MAX);
                            let table_list = if plan_1x.is_empty() {
                                "extra_host_bytes".to_string()
                            } else {
                                plan_1x
                                    .iter()
                                    .map(|(name, need)| {
                                        let cur = current_caps[name].capacity;
                                        format!("{name} ({cur} -> {need} rows)")
                                    })
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            };
                            let path_label = if plan_1x.is_empty() {
                                "extra_host_bytes".to_string()
                            } else {
                                plan_1x
                                    .keys()
                                    .cloned()
                                    .collect::<Vec<_>>()
                                    .join(",")
                            };
                            self.current_subdivisions = self.initial_subdivisions;
                            return Err(StepDriverError::BudgetRefusal(ActionableRefusal::new(
                                format!("{module_id}.budget_refusal"),
                                &module_id,
                                format!("tables.{path_label}"),
                                format!(
                                    "Module '{module_id}' overflowed [{table_list}]: exact required delta {delta_1x_u128} bytes exceeds remaining host budget ({} bytes remaining of {}; used={})",
                                    ledger.remaining(),
                                    ledger.host_budget(),
                                    ledger.used()
                                ),
                                format!(
                                    "raise host budget to at least {estimate_bytes} bytes (within RULE 1.1 or with written OwnerBudgetOverride), or coarsen problem resolution to shrink [{table_list}]"
                                ),
                                Some(estimate_bytes),
                            )));
                        };

                    let charged_bytes = u64::try_from(chosen_delta_u128)
                        .expect("can_afford_u128 guarantees u64 fit");
                    ledger
                        .charge_for_module(&module_id, charged_bytes, 1)
                        .map_err(StepDriverError::BudgetRefusal)?;

                    let mut grown_tables = BTreeMap::new();
                    for (name, &new_cap) in &chosen_plan {
                        grown_tables.insert(name.clone(), (current_caps[name].capacity, new_cap));
                    }
                    if !chosen_plan.is_empty() {
                        module.apply_table_growth(&chosen_plan);
                    }
                    growth_events.push(GrowthEvent {
                        attempt: attempts,
                        strategy,
                        grown_tables,
                        charged_bytes,
                    });
                    overflow_retries = overflow_retries.saturating_add(1);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Single-source-of-truth ActionableSchema / ParamSchema introspection.
// ---------------------------------------------------------------------------

/// Specification for one parameter belonging to a module schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamSchema {
    /// Canonical parameter key name.
    pub name: String,
    /// Value type identifier (`"u64"`, `"u32"`, `"f64"`, `"string"`, etc.).
    pub value_type: String,
    /// Physical or engineering unit (`"bytes"`, `"threads"`, `"s"`, `"count"`, `"1"`).
    pub units: String,
    /// Inclusive lower bound, if bounded below.
    pub min: Option<String>,
    /// Inclusive upper bound, if bounded above.
    pub max: Option<String>,
    /// Default value when omitted, if optional.
    pub default: Option<String>,
    /// Whether the caller must explicitly provide this parameter.
    pub required: bool,
    /// Concise engineering description of the parameter.
    pub description: String,
}

/// Code-generated single-source-of-truth schema descriptor for a FrankenSim module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionableSchema {
    /// Canonical module name (used by `--help-schema <module>`).
    pub module: String,
    /// Concise summary of module semantics.
    pub summary: String,
    /// Ordered parameter definitions.
    pub params: Vec<ParamSchema>,
    /// Copy-pasteable minimal example generated from code constants.
    pub minimal_example: String,
}

impl ActionableSchema {
    /// Parameter key names in declared order.
    #[must_use]
    pub fn valid_keys(&self) -> Vec<&str> {
        self.params.iter().map(|p| p.name.as_str()).collect()
    }

    /// Validate a set of caller-supplied parameter keys against this schema,
    /// emitting a deterministic typo-suggesting [`ActionableRefusal`] on the
    /// lexicographically first unknown key.
    pub fn validate_keys<'a>(
        &self,
        supplied_keys: impl IntoIterator<Item = &'a str>,
    ) -> Result<(), ActionableRefusal> {
        let valid: Vec<&str> = self.valid_keys();
        let valid_set: BTreeSet<&str> = valid.iter().copied().collect();
        let sorted_supplied: BTreeSet<&str> = supplied_keys.into_iter().collect();
        for key in sorted_supplied {
            if !valid_set.contains(key) {
                return Err(ActionableRefusal::unknown_key(
                    &self.module,
                    key,
                    key,
                    &valid,
                ));
            }
        }
        Ok(())
    }

    /// Canonical single-line deterministic JSON representation.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push_str("{\"ok\":true,\"module\":");
        push_json_str(&mut out, &self.module);
        out.push_str(",\"summary\":");
        push_json_str(&mut out, &self.summary);
        out.push_str(",\"params\":[");
        for (idx, param) in self.params.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":");
            push_json_str(&mut out, &param.name);
            out.push_str(",\"type\":");
            push_json_str(&mut out, &param.value_type);
            out.push_str(",\"units\":");
            push_json_str(&mut out, &param.units);
            out.push_str(",\"min\":");
            push_opt_json_str(&mut out, param.min.as_deref());
            out.push_str(",\"max\":");
            push_opt_json_str(&mut out, param.max.as_deref());
            out.push_str(",\"default\":");
            push_opt_json_str(&mut out, param.default.as_deref());
            let _ = write!(out, ",\"required\":{},\"description\":", param.required);
            push_json_str(&mut out, &param.description);
            out.push('}');
        }
        out.push_str("],\"minimal_example\":");
        push_json_str(&mut out, &self.minimal_example);
        out.push('}');
        out
    }

    /// Deterministic human-readable table for terminal `--help-schema <module>`.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut out = format!("MODULE: {}\nSUMMARY: {}\nPARAMETERS:\n", self.module, self.summary);
        for param in &self.params {
            let min = param.min.as_deref().unwrap_or("-inf");
            let max = param.max.as_deref().unwrap_or("+inf");
            let default = param.default.as_deref().unwrap_or("none");
            let req = if param.required { "required" } else { "optional" };
            let _ = writeln!(
                out,
                "  - {} ({}, units={}, range=[{}, {}], default={}, {}): {}",
                param.name, param.value_type, param.units, min, max, default, req, param.description
            );
        }
        let _ = writeln!(out, "MINIMAL_EXAMPLE:\n  {}", self.minimal_example);
        out
    }
}

/// Code-generated built-in module schemas (single source of truth derived
/// directly from runtime constants so documentation cannot drift by hand).
#[must_use]
pub fn builtin_schemas() -> BTreeMap<&'static str, ActionableSchema> {
    let mut map = BTreeMap::new();

    let max_bytes_s = RULE_1_1_MAX_HOST_BYTES.to_string();
    let max_threads_s = RULE_1_1_MAX_THREADS.to_string();
    let max_wall_s = RULE_1_1_MAX_WALL_S.to_string();
    let max_scope_s = MAX_LEDGER_SCOPE_BYTES.to_string();
    let max_half_u32_s = (u32::MAX / 2).to_string();
    let max_u32_s = u32::MAX.to_string();
    let default_retries_s = DEFAULT_MAX_OVERFLOW_RETRIES.to_string();

    map.insert(
        "preflight",
        ActionableSchema {
            module: "preflight".to_string(),
            summary: "Host OS address-space, cgroup CPU quota, and RULE 1.1 admission ceilings."
                .to_string(),
            params: vec![
                ParamSchema {
                    name: "max_host_bytes".to_string(),
                    value_type: "u64".to_string(),
                    units: "bytes".to_string(),
                    min: Some("1".to_string()),
                    max: Some(max_bytes_s.clone()),
                    default: Some(max_bytes_s.clone()),
                    required: false,
                    description: "Maximum host workspace memory in bytes (RULE 1.1 default 16 GiB)."
                        .to_string(),
                },
                ParamSchema {
                    name: "max_threads".to_string(),
                    value_type: "u32".to_string(),
                    units: "threads".to_string(),
                    min: Some("1".to_string()),
                    max: Some(max_threads_s.clone()),
                    default: Some(max_threads_s.clone()),
                    required: false,
                    description: "Maximum concurrent CPU threads (RULE 1.1 default 8)."
                        .to_string(),
                },
                ParamSchema {
                    name: "max_wall_s".to_string(),
                    value_type: "u64".to_string(),
                    units: "s".to_string(),
                    min: Some("0".to_string()),
                    max: Some(max_wall_s.clone()),
                    default: Some(max_wall_s.clone()),
                    required: false,
                    description: "Maximum wall-clock duration in seconds (RULE 1.1 default 3600 s)."
                        .to_string(),
                },
                ParamSchema {
                    name: "approved_by".to_string(),
                    value_type: "string".to_string(),
                    units: "1".to_string(),
                    min: Some("1".to_string()),
                    max: None,
                    default: None,
                    required: false,
                    description: "Human owner identity for an explicit written OwnerBudgetOverride."
                        .to_string(),
                },
                ParamSchema {
                    name: "approval_reference".to_string(),
                    value_type: "string".to_string(),
                    units: "1".to_string(),
                    min: Some("1".to_string()),
                    max: None,
                    default: None,
                    required: false,
                    description: "Written approval reference backing an OwnerBudgetOverride."
                        .to_string(),
                },
            ],
            minimal_example: format!(
                "{{\"max_host_bytes\":{RULE_1_1_MAX_HOST_BYTES},\"max_threads\":{RULE_1_1_MAX_THREADS},\"max_wall_s\":{RULE_1_1_MAX_WALL_S}}}"
            ),
        },
    );

    map.insert(
        "governor",
        ActionableSchema {
            module: "governor".to_string(),
            summary: "Session resource governor with RULE 1.1 preflight admission and 1..=3 degradation ladder."
                .to_string(),
            params: vec![
                ParamSchema {
                    name: "session".to_string(),
                    value_type: "u64".to_string(),
                    units: "1".to_string(),
                    min: Some("0".to_string()),
                    max: None,
                    default: None,
                    required: true,
                    description: "Unique session identifier.".to_string(),
                },
                ParamSchema {
                    name: "core_s".to_string(),
                    value_type: "f64".to_string(),
                    units: "core-s".to_string(),
                    min: Some("0".to_string()),
                    max: None,
                    default: None,
                    required: true,
                    description: "Finite non-negative CPU core-seconds grant.".to_string(),
                },
                ParamSchema {
                    name: "mem_bytes".to_string(),
                    value_type: "u64".to_string(),
                    units: "bytes".to_string(),
                    min: Some("1".to_string()),
                    max: Some(max_bytes_s),
                    default: None,
                    required: true,
                    description: "Exact integer memory ceiling in bytes.".to_string(),
                },
                ParamSchema {
                    name: "wall_s".to_string(),
                    value_type: "f64".to_string(),
                    units: "s".to_string(),
                    min: Some("0".to_string()),
                    max: Some(max_wall_s),
                    default: None,
                    required: true,
                    description: "Finite non-negative wall-clock grant in seconds.".to_string(),
                },
                ParamSchema {
                    name: "cores".to_string(),
                    value_type: "u64".to_string(),
                    units: "threads".to_string(),
                    min: Some("1".to_string()),
                    max: Some(max_threads_s),
                    default: None,
                    required: true,
                    description: "Maximum concurrent CPU cores admitted for the session."
                        .to_string(),
                },
                ParamSchema {
                    name: "pressure_level".to_string(),
                    value_type: "u8".to_string(),
                    units: "level".to_string(),
                    min: Some("1".to_string()),
                    max: Some("3".to_string()),
                    default: Some("1".to_string()),
                    required: false,
                    description: "Degradation ladder rung (1=spill, 2=coarsen, 3=pause-serialize-resume)."
                        .to_string(),
                },
                ParamSchema {
                    name: "ledger_scope".to_string(),
                    value_type: "string".to_string(),
                    units: "bytes".to_string(),
                    min: Some("1".to_string()),
                    max: Some(max_scope_s),
                    default: None,
                    required: true,
                    description: "Canonical ASCII graphic ledger namespace.".to_string(),
                },
            ],
            minimal_example:
                "{\"session\":1,\"core_s\":60.0,\"mem_bytes\":1073741824,\"wall_s\":300.0,\"cores\":4,\"ledger_scope\":\"sim/run-1\"}"
                    .to_string(),
        },
    );

    map.insert(
        "step-driver",
        ActionableSchema {
            module: "step-driver".to_string(),
            summary: "Module-local transactional overflow (2x -> 1x -> rollback) and substep refinement driver."
                .to_string(),
            params: vec![
                ParamSchema {
                    name: "initial_subdivisions".to_string(),
                    value_type: "u32".to_string(),
                    units: "count".to_string(),
                    min: Some("1".to_string()),
                    max: Some(max_half_u32_s),
                    default: Some("1".to_string()),
                    required: false,
                    description: "Baseline internal substeps restored after each committed tick."
                        .to_string(),
                },
                ParamSchema {
                    name: "max_subdivisions".to_string(),
                    value_type: "u32".to_string(),
                    units: "count".to_string(),
                    min: Some("1".to_string()),
                    max: Some(max_u32_s),
                    default: Some(u32::MAX.to_string()),
                    required: false,
                    description: "Upper ceiling on doubled internal substeps during RefineSubsteps."
                        .to_string(),
                },
                ParamSchema {
                    name: "max_overflow_retries".to_string(),
                    value_type: "u32".to_string(),
                    units: "count".to_string(),
                    min: Some("1".to_string()),
                    max: Some("1024".to_string()),
                    default: Some(default_retries_s),
                    required: false,
                    description: "Guard cap on overflow growth retries within one module step."
                        .to_string(),
                },
            ],
            minimal_example: format!(
                "{{\"initial_subdivisions\":1,\"max_subdivisions\":64,\"max_overflow_retries\":{DEFAULT_MAX_OVERFLOW_RETRIES}}}"
            ),
        },
    );

    map
}

/// Sorted list of built-in module names inspectable via `--help-schema <module>`.
#[must_use]
pub fn builtin_schema_names() -> Vec<&'static str> {
    builtin_schemas().keys().copied().collect()
}

/// Look up a built-in module schema by name, returning a typo-suggesting
/// [`ActionableRefusal`] when `module` is unknown.
pub fn lookup_builtin_schema(module: &str) -> Result<ActionableSchema, ActionableRefusal> {
    let schemas = builtin_schemas();
    if let Some(schema) = schemas.get(module) {
        return Ok(schema.clone());
    }
    let valid: Vec<&str> = schemas.keys().copied().collect();
    Err(ActionableRefusal::unknown_key(
        "help-schema",
        "module",
        module,
        &valid,
    ))
}

// ---------------------------------------------------------------------------
// Error bridge between HostPreflight / HostBudgetLedger and Governor.
// ---------------------------------------------------------------------------

/// Unified failure returned by preflight-gated [`crate::Governor`] methods.
#[derive(Debug, Clone, PartialEq)]
pub enum PreflightSessionError {
    /// Refused by OS address-space, cgroup CPU quota, `RULE 1.1`, or
    /// [`HostBudgetLedger`] pre-allocation checks.
    Preflight(ActionableRefusal),
    /// Refused by [`crate::Governor`] session authority, metering, or capacity rules.
    Session(SessionError),
}

impl PreflightSessionError {
    /// Project any preflight or session error into an [`ActionableRefusal`].
    #[must_use]
    pub fn to_actionable_refusal(&self) -> ActionableRefusal {
        match self {
            PreflightSessionError::Preflight(refusal) => refusal.clone(),
            PreflightSessionError::Session(err) => ActionableRefusal::new(
                "governor.session_error",
                "governor",
                "session",
                err.to_string(),
                "inspect the session authority, token bounds, and governor lifecycle state",
                None,
            ),
        }
    }
}

impl From<ActionableRefusal> for PreflightSessionError {
    fn from(value: ActionableRefusal) -> Self {
        Self::Preflight(value)
    }
}

impl From<SessionError> for PreflightSessionError {
    fn from(value: SessionError) -> Self {
        Self::Session(value)
    }
}

impl fmt::Display for PreflightSessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PreflightSessionError::Preflight(r) => write!(f, "{r}"),
            PreflightSessionError::Session(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for PreflightSessionError {}

// ---------------------------------------------------------------------------
// Gauntlet G0–G5 unit tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Governor, SessionId};
    use fs_substrate::limits::ProbeSource;

    fn unlimited_probe() -> OsLimitProbe {
        OsLimitProbe {
            address_space_limit_bytes: None,
            current_vsize_bytes: None,
            cgroup_cpu_quota_threads: None,
            source: ProbeSource::Fallback,
        }
    }

    fn constrained_probe(limit: u64, vsize: u64, cpu_quota: Option<u32>) -> OsLimitProbe {
        OsLimitProbe {
            address_space_limit_bytes: Some(limit),
            current_vsize_bytes: Some(vsize),
            cgroup_cpu_quota_threads: cpu_quota,
            source: ProbeSource::LinuxProcCgroup,
        }
    }

    // ---- G0: Arithmetic overflow safety & conservation laws ----

    #[test]
    fn g0_host_budget_charge_handles_u64_max_without_wrapping_or_panicking() {
        let mut ledger = HostBudgetLedger::new(1024, unlimited_probe());
        assert_eq!(ledger.used() + ledger.remaining(), ledger.host_budget());

        // Zero count with u64::MAX item size -> 0 bytes charged cleanly.
        assert_eq!(ledger.charge(u64::MAX, 0).expect("0 count"), 0);
        assert_eq!(ledger.used(), 0);
        assert_eq!(ledger.remaining(), 1024);

        // Zero item size with u64::MAX count -> 0 bytes charged cleanly.
        assert_eq!(ledger.charge(0, u64::MAX).expect("0 bytes"), 0);
        assert_eq!(ledger.used(), 0);

        // Overflowing products refuse cleanly without wrapping or mutating state.
        for (bytes, count) in [
            (u64::MAX, 1),
            (u64::MAX, 2),
            (2, u64::MAX),
            (u64::MAX, u64::MAX),
            (1 << 40, 1 << 40),
            (1025, 1),
            (513, 2),
        ] {
            assert!(!ledger.can_afford(bytes, count));
            let err = ledger
                .charge(bytes, count)
                .expect_err("must refuse overflow/over-budget");
            assert!(err.estimate_bytes.is_some());
            assert_eq!(ledger.used(), 0);
            assert_eq!(ledger.remaining(), 1024);
        }

        // Exact boundary fit works, and u64::MAX budget with (u64::MAX, 1) works!
        let mut max_ledger = HostBudgetLedger::new(u64::MAX, unlimited_probe());
        assert_eq!(max_ledger.charge(u64::MAX, 1).expect("exact u64::MAX"), u64::MAX);
        assert_eq!(max_ledger.used(), u64::MAX);
        assert_eq!(max_ledger.remaining(), 0);
        assert!(max_ledger.charge(1, 1).is_err());
    }

    #[test]
    fn g0_reconcile_retained_preserves_conservation_invariant() {
        let mut ledger = HostBudgetLedger::new(10_000, unlimited_probe());
        let check_conservation = |l: &HostBudgetLedger| {
            assert_eq!(l.used() + l.remaining(), l.host_budget());
        };

        let d1 = ledger.reconcile_retained("vdb", 4_000).expect("initial retain");
        assert_eq!(
            d1,
            RetainedDelta {
                previous: 0,
                current: 4_000,
                added: 4_000,
                freed: 0,
            }
        );
        check_conservation(&ledger);

        let d2 = ledger.reconcile_retained("contacts", 3_500).expect("second retain");
        assert_eq!(d2.added, 3_500);
        assert_eq!(ledger.used(), 7_500);
        check_conservation(&ledger);

        // Over-budget reconcile refuses without mutating existing retained bytes.
        let err = ledger
            .reconcile_retained("vdb", 7_000)
            .expect_err("must refuse 10_500 total");
        assert_eq!(err.estimate_bytes, Some(10_500));
        assert_eq!(ledger.module_retained("vdb"), 4_000);
        assert_eq!(ledger.used(), 7_500);
        check_conservation(&ledger);

        // Shrink frees bytes cleanly.
        let d3 = ledger.reconcile_retained("vdb", 1_500).expect("shrink");
        assert_eq!(
            d3,
            RetainedDelta {
                previous: 4_000,
                current: 1_500,
                added: 0,
                freed: 2_500,
            }
        );
        assert_eq!(ledger.used(), 5_000);
        check_conservation(&ledger);

        // Now growing contacts fits in freed budget.
        let d4 = ledger.reconcile_retained("contacts", 8_500).expect("grow into freed");
        assert_eq!(d4.added, 5_000);
        assert_eq!(ledger.used(), 10_000);
        assert_eq!(ledger.remaining(), 0);
        check_conservation(&ledger);

        // Zeroing a module removes its entry and restores full remaining budget.
        let _ = ledger.reconcile_retained("vdb", 0).expect("clear vdb");
        let _ = ledger.reconcile_retained("contacts", 0).expect("clear contacts");
        assert!(ledger.retained_by_module().is_empty());
        assert_eq!(ledger.used(), 0);
        assert_eq!(ledger.remaining(), 10_000);
        check_conservation(&ledger);
    }

    #[test]
    fn g0_address_space_gate_enforced_alongside_host_budget() {
        // Host budget = 1000, but OS RLIMIT_AS = 700 with vsize = 300 -> 400 available.
        let mut ledger = HostBudgetLedger::new(1_000, constrained_probe(700, 300, None));
        assert_eq!(ledger.available_address_space(), Some(400));

        assert_eq!(ledger.charge(100, 3).expect("300 <= 400"), 300);
        assert_eq!(ledger.available_address_space(), Some(100));

        let err = ledger
            .charge(150, 1)
            .expect_err("150 > 100 available address space");
        assert_eq!(err.code, "host_budget.address_space_exceeded");
        assert_eq!(err.estimate_bytes, Some(450));
        assert_eq!(ledger.used(), 300);
        assert_eq!(ledger.used() + ledger.remaining(), 1_000);
    }

    #[test]
    fn g0_damerau_levenshtein_symmetry_triangle_and_typos() {
        let pairs = [
            ("voxle", "voxel", 1),
            ("strenght", "strength", 1),
            ("ca", "abc", 2),
            ("kitten", "sitting", 3),
            ("", "abc", 3),
            ("same", "same", 0),
        ];
        for (a, b, expected) in pairs {
            assert_eq!(damerau_levenshtein_distance(a, b), expected, "{a} vs {b}");
            assert_eq!(
                damerau_levenshtein_distance(a, b),
                damerau_levenshtein_distance(b, a),
                "symmetry failed for {a} vs {b}"
            );
        }
        // Triangle inequality check.
        assert!(
            damerau_levenshtein_distance("ca", "abc")
                <= damerau_levenshtein_distance("ca", "ac")
                    + damerau_levenshtein_distance("ac", "abc")
        );

        let keys = ["voxel", "strength", "density", "viscosity"];
        assert_eq!(suggest_closest_key("voxle", &keys), Some("voxel"));
        assert_eq!(suggest_closest_key("strenght", &keys), Some("strength"));
        assert_eq!(suggest_closest_key("zzzzzzzzzzzz", &keys), None);

        // Deterministic lexicographical tie-breaking: "cat" is distance 1 from "bat", "hat", "mat".
        let tied = ["mat", "hat", "bat"];
        assert_eq!(suggest_closest_key("cat", &tied), Some("bat"));
    }

    // ---- G1: Transactional Retry Oracles ----

    struct MockModule {
        id: String,
        cap: u32,
        bytes_per_row: u64,
        required_rows: u32,
        required_subdivisions: u32,
        committed_upstream_rows: Vec<u32>,
        committed_local_rows: Vec<u32>,
        uncommitted_local_rows: Vec<u32>,
        rollbacks: u32,
        buggy_no_growth_overflow: bool,
    }

    impl MockModule {
        fn new(cap: u32, bytes_per_row: u64, required_rows: u32) -> Self {
            Self {
                id: "contact_solver".to_string(),
                cap,
                bytes_per_row,
                required_rows,
                required_subdivisions: 1,
                committed_upstream_rows: vec![101, 102, 103],
                committed_local_rows: vec![7],
                uncommitted_local_rows: Vec::new(),
                rollbacks: 0,
                buggy_no_growth_overflow: false,
            }
        }
    }

    impl TransactionalModule for MockModule {
        fn module_id(&self) -> &str {
            &self.id
        }

        fn table_capacities(&self) -> BTreeMap<String, TableCapacity> {
            let mut m = BTreeMap::new();
            m.insert(
                "contacts".to_string(),
                TableCapacity::new(self.cap, self.bytes_per_row),
            );
            m
        }

        fn rollback_uncommitted(&mut self) {
            self.uncommitted_local_rows.clear();
            self.rollbacks += 1;
        }

        fn apply_table_growth(&mut self, new_capacities: &BTreeMap<String, u32>) {
            if let Some(&new_cap) = new_capacities.get("contacts") {
                self.cap = new_cap;
            }
        }

        fn try_step(&mut self, subdivisions: u32) -> ModuleStepOutcome {
            // Simulate partial writes during attempt before discovering overflow/instability.
            self.uncommitted_local_rows.push(999);
            if self.buggy_no_growth_overflow {
                let mut needed = BTreeMap::new();
                needed.insert("contacts".to_string(), self.cap);
                return ModuleStepOutcome::Overflow {
                    needed_rows: needed,
                    extra_host_bytes: 0,
                };
            }
            if subdivisions < self.required_subdivisions {
                return ModuleStepOutcome::RefineSubsteps;
            }
            if self.cap < self.required_rows {
                let mut needed = BTreeMap::new();
                needed.insert("contacts".to_string(), self.required_rows);
                return ModuleStepOutcome::Overflow {
                    needed_rows: needed,
                    extra_host_bytes: 0,
                };
            }
            ModuleStepOutcome::Ok
        }

        fn commit_step(&mut self) {
            self.committed_local_rows
                .append(&mut self.uncommitted_local_rows);
        }
    }

    #[test]
    fn g1_transactional_driver_2x_growth_when_budget_permits() {
        // cap 10 -> need 15, bytes_per_row = 100, budget = 2500 -> grows 2x to 20.
        let mut ledger = HostBudgetLedger::new(2_500, unlimited_probe());
        ledger
            .reconcile_retained("contact_solver", 1_000)
            .expect("initial capacity");
        let mut module = MockModule::new(10, 100, 15);
        let mut driver = TransactionalStepDriver::new(1).expect("driver");

        let receipt = driver
            .execute_module(&mut module, &mut ledger)
            .expect("2x growth succeeds");
        assert_eq!(module.cap, 20);
        assert_eq!(receipt.attempts, 2);
        assert_eq!(receipt.overflow_retries, 1);
        assert_eq!(receipt.growth_events.len(), 1);
        assert_eq!(receipt.growth_events[0].strategy, GrowthStrategy::Geometric2x);
        assert_eq!(receipt.growth_events[0].charged_bytes, 1_000);
        assert_eq!(module.rollbacks, 1);
        assert_eq!(module.committed_upstream_rows, vec![101, 102, 103]);
        assert_eq!(module.committed_local_rows, vec![7, 999]);
        assert_eq!(ledger.used(), 2_000);
        assert_eq!(ledger.remaining(), 500);
        assert_eq!(ledger.used() + ledger.remaining(), ledger.host_budget());
    }

    #[test]
    fn g1_transactional_driver_exact_1x_fallback_when_2x_exceeds_budget() {
        // cap 10 -> need 15, budget allows 16 rows (1600 bytes) -> 2x (20) fails, 1x (15) fits!
        let mut ledger = HostBudgetLedger::new(1_600, unlimited_probe());
        ledger
            .reconcile_retained("contact_solver", 1_000)
            .expect("initial capacity");
        let mut module = MockModule::new(10, 100, 15);
        let mut driver = TransactionalStepDriver::new(1).expect("driver");

        let receipt = driver
            .execute_module(&mut module, &mut ledger)
            .expect("1x fallback succeeds");
        assert_eq!(module.cap, 15);
        assert_eq!(receipt.growth_events.len(), 1);
        assert_eq!(
            receipt.growth_events[0].strategy,
            GrowthStrategy::Exact1xFallback
        );
        assert_eq!(receipt.growth_events[0].charged_bytes, 500);
        assert_eq!(ledger.used(), 1_500);
        assert_eq!(ledger.remaining(), 100);
        assert_eq!(ledger.used() + ledger.remaining(), ledger.host_budget());
    }

    #[test]
    fn g1_transactional_driver_fails_closed_with_exact_estimate_and_rollback() {
        // cap 10 -> need 15, budget allows only 12 rows (1200 bytes) -> refuses with estimate 1500.
        let mut ledger = HostBudgetLedger::new(1_200, unlimited_probe());
        ledger
            .reconcile_retained("contact_solver", 1_000)
            .expect("initial capacity");
        let mut module = MockModule::new(10, 100, 15);
        let mut driver = TransactionalStepDriver::new(1).expect("driver");

        let err = driver
            .execute_module(&mut module, &mut ledger)
            .expect_err("must fail closed");
        let StepDriverError::BudgetRefusal(refusal) = err else {
            panic!("expected BudgetRefusal, got {err:?}");
        };
        assert_eq!(refusal.estimate_bytes, Some(1_500));
        assert!(refusal.message.contains("contacts"));
        assert!(refusal.fix.contains("1500"));
        // Uncommitted rows rolled back, upstream and prior committed rows untouched!
        assert!(module.uncommitted_local_rows.is_empty());
        assert_eq!(module.committed_upstream_rows, vec![101, 102, 103]);
        assert_eq!(module.committed_local_rows, vec![7]);
        assert_eq!(module.cap, 10);
        assert_eq!(ledger.used(), 1_000);
        assert_eq!(ledger.remaining(), 200);
        assert_eq!(ledger.used() + ledger.remaining(), ledger.host_budget());
    }

    #[test]
    fn g1_transactional_driver_refine_substeps_doubles_and_resets_on_ok() {
        let mut ledger = HostBudgetLedger::new(2_000, unlimited_probe());
        let mut module = MockModule::new(10, 100, 10);
        module.required_subdivisions = 8; // 2 -> 4 -> 8
        let mut driver = TransactionalStepDriver::new(2).expect("driver");

        let receipt = driver
            .execute_module(&mut module, &mut ledger)
            .expect("refinement succeeds");
        assert_eq!(receipt.initial_subdivisions, 2);
        assert_eq!(receipt.peak_subdivisions, 8);
        assert_eq!(receipt.substep_refinements, 2);
        assert_eq!(receipt.attempts, 3);
        assert_eq!(module.rollbacks, 2);
        // Must reset back to initial subdivisions upon Ok.
        assert_eq!(driver.current_subdivisions(), 2);
    }

    // ---- G3: Metamorphic invariance ----

    #[test]
    fn g3_suggest_closest_key_is_permutation_invariant() {
        let base = ["beta", "alpha", "gamma", "delta", "bat", "hat", "mat", "cat_a", "cat_b"];
        let permutations = [
            vec!["beta", "alpha", "gamma", "delta", "bat", "hat", "mat", "cat_a", "cat_b"],
            vec!["cat_b", "mat", "hat", "bat", "delta", "gamma", "alpha", "beta", "cat_a"],
            vec!["hat", "cat_a", "beta", "mat", "cat_b", "bat", "alpha", "delta", "gamma"],
            vec!["gamma", "delta", "cat_b", "cat_a", "mat", "hat", "bat", "beta", "alpha"],
        ];
        for probe in ["cat", "alpa", "bet", "gmma", "cat_x", "dleta"] {
            let expected = suggest_closest_key(probe, &base);
            for perm in &permutations {
                assert_eq!(
                    suggest_closest_key(probe, perm),
                    expected,
                    "permutation changed winner for '{probe}'"
                );
            }
        }
    }

    // ---- G4: Faults, ProtocolViolation, RULE 1.1 enforcement & overrides ----

    #[test]
    fn g4_protocol_violation_prevents_infinite_overflow_loop() {
        let mut ledger = HostBudgetLedger::new(10_000, unlimited_probe());
        let mut module = MockModule::new(10, 100, 10);
        module.buggy_no_growth_overflow = true;
        let mut driver = TransactionalStepDriver::new(1).expect("driver");

        let err = driver
            .execute_module(&mut module, &mut ledger)
            .expect_err("buggy no-growth overflow must terminate immediately");
        assert!(matches!(err, StepDriverError::ProtocolViolation(_)));
        assert_eq!(module.rollbacks, 1);
    }

    #[test]
    fn g4_substep_overflow_guard_refuses_above_u32_max_half() {
        let mut ledger = HostBudgetLedger::new(10_000, unlimited_probe());
        let mut module = MockModule::new(10, 100, 10);
        module.required_subdivisions = u32::MAX;
        let start = (u32::MAX / 2) + 1;
        let mut driver = TransactionalStepDriver::new(start).expect("driver");

        let err = driver
            .execute_module(&mut module, &mut ledger)
            .expect_err("must refuse u32 overflow on RefineSubsteps");
        assert!(matches!(err, StepDriverError::SubstepOverflow(_)));
        assert_eq!(driver.current_subdivisions(), start);
    }

    #[test]
    fn g4_rule_1_1_refuses_unapproved_memory_threads_wall_and_admits_owner_override() {
        let preflight = HostPreflight::with_probe(unlimited_probe());

        // > 16 GiB refused without override.
        let mem_err = preflight
            .check_request(RULE_1_1_MAX_HOST_BYTES + 1, 4, 60)
            .expect_err("must refuse > 16 GiB");
        assert_eq!(mem_err.code, "preflight.rule_1_1_memory_exceeded");
        assert_eq!(mem_err.estimate_bytes, Some(RULE_1_1_MAX_HOST_BYTES + 1));
        assert!(mem_err.to_json().contains("\"ok\":false"));

        // > 8 cores refused without override.
        let cpu_err = preflight
            .check_request(1024, RULE_1_1_MAX_THREADS + 1, 60)
            .expect_err("must refuse > 8 threads");
        assert_eq!(cpu_err.code, "preflight.rule_1_1_threads_exceeded");

        // > 3600 s refused without override.
        let wall_err = preflight
            .check_request(1024, 4, RULE_1_1_MAX_WALL_S + 1)
            .expect_err("must refuse > 3600 s");
        assert_eq!(wall_err.code, "preflight.rule_1_1_wall_exceeded");

        // Blank owner override is rejected.
        let blank_override = OwnerBudgetOverride {
            approved_by: "   ".to_string(),
            approval_reference: "ticket-1".to_string(),
            max_host_bytes: Some(32 * 1024 * 1024 * 1024),
            max_threads: None,
            max_wall_s: None,
        };
        assert!(preflight.clone().with_owner_override(blank_override).is_err());

        // Valid written owner override admits higher budget.
        let valid_override = OwnerBudgetOverride {
            approved_by: "jemanuel".to_string(),
            approval_reference: "written-approval-2026-12-17".to_string(),
            max_host_bytes: Some(32 * 1024 * 1024 * 1024),
            max_threads: Some(16),
            max_wall_s: Some(7_200),
        };
        let overridden = preflight
            .with_owner_override(valid_override)
            .expect("valid override");
        let admission = overridden
            .check_request(24 * 1024 * 1024 * 1024, 12, 5_000)
            .expect("overridden limits admit request");
        assert_eq!(admission.admitted_threads, 12);
        assert!(admission.override_digest.is_some());

        // Cgroup CPU quota still caps even below RULE 1.1 default.
        let cgroup_preflight = HostPreflight::with_probe(constrained_probe(
            8 * 1024 * 1024 * 1024,
            1024 * 1024,
            Some(2),
        ));
        let quota_err = cgroup_preflight
            .check_request(1024 * 1024, 4, 60)
            .expect_err("must enforce cgroup quota");
        assert_eq!(quota_err.code, "preflight.cgroup_cpu_quota_exceeded");
    }

    // ---- G5: Determinism & Guidance Bridge & Schema Single Source of Truth ----

    #[test]
    fn g5_canonical_json_and_guidance_bridge_are_deterministic() {
        let refusal = ActionableRefusal::unknown_key(
            "voxel_grid",
            "params.voxle",
            "voxle",
            &["strength", "voxel", "density"],
        );
        let json_a = refusal.to_json();
        let json_b = refusal.to_json();
        assert_eq!(json_a, json_b);
        assert!(!json_a.contains('\n'));
        assert!(json_a.starts_with("{\"ok\":false,\"code\":\"voxel_grid.unknown_key\""));
        assert!(json_a.contains("Did you mean 'voxel'?"));
        assert!(json_a.contains("\"estimate\":{\"bytes\":null}"));

        // Round-trip through Guidance preserves code, diagnosis, and primary fix action.
        let guidance = refusal.to_guidance();
        assert_eq!(guidance.code, refusal.code);
        assert_eq!(guidance.diagnosis, refusal.message);
        assert_eq!(guidance.fixes[0].action, refusal.fix);
        let back = ActionableRefusal::from(&guidance);
        assert_eq!(back.code, refusal.code);
        assert_eq!(back.message, refusal.message);
        assert_eq!(back.fix, refusal.fix);

        // Estimate bytes also round-trips through Guidance.
        let budget_refusal = ActionableRefusal::new(
            "preflight.rule_1_1_memory_exceeded",
            "preflight",
            "budget.mem_bytes",
            "exceeded 16 GiB",
            "reduce size",
            Some(20_000_000_000),
        );
        let via_guidance = ActionableRefusal::from(&budget_refusal.to_guidance());
        assert_eq!(via_guidance.estimate_bytes, Some(20_000_000_000));

        // Builtin schema JSON is byte-identical across calls and derived from code constants.
        let schema_a = lookup_builtin_schema("preflight").expect("preflight schema");
        let schema_b = lookup_builtin_schema("preflight").expect("preflight schema");
        assert_eq!(schema_a.to_json(), schema_b.to_json());
        assert!(schema_a.to_json().contains(&RULE_1_1_MAX_HOST_BYTES.to_string()));
        assert!(schema_a.to_json().contains(&RULE_1_1_MAX_THREADS.to_string()));
        assert!(schema_a.to_json().contains(&RULE_1_1_MAX_WALL_S.to_string()));

        // Unknown module name produces Did-You-Mean suggestion.
        let typo_err = lookup_builtin_schema("prefight").expect_err("typo refuses");
        assert!(typo_err.message.contains("Did you mean 'preflight'?"));
    }

    #[test]
    fn governor_preflight_open_and_budget_integration() {
        let gov = Governor::new();
        let preflight = HostPreflight::with_probe(unlimited_probe());
        let open_id = gov
            .session_open_id(SessionId(42), "open-preflight-test")
            .expect("open id");

        // Token exceeding RULE 1.1 memory is refused before Governor mutates.
        let oversized = CapabilityToken {
            session: SessionId(42),
            ops: vec!["flux.*".to_string()],
            core_s: 100.0,
            mem_bytes: RULE_1_1_MAX_HOST_BYTES + 1,
            wall_s: 60.0,
            cores: 4,
            ledger_scope: "test/preflight".to_string(),
        };
        let err = gov
            .open_session_preflighted(open_id, oversized, &preflight)
            .expect_err("must refuse oversized token");
        assert!(matches!(err, PreflightSessionError::Preflight(_)));
        assert!(gov.token(SessionId(42)).is_err());

        // Valid token opens cleanly and binds a HostBudgetLedger inside Governor.
        let valid = CapabilityToken {
            session: SessionId(42),
            ops: vec!["flux.*".to_string()],
            core_s: 100.0,
            mem_bytes: 1_000,
            wall_s: 60.0,
            cores: 4,
            ledger_scope: "test/preflight".to_string(),
        };
        let _receipt = gov
            .open_session_preflighted(open_id, valid, &preflight)
            .expect("valid preflight open");
        assert_eq!(gov.host_budget_pressure_level(SessionId(42)).expect("level"), None);

        gov.host_budget_charge(SessionId(42), "vdb", 100, 8)
            .expect("800 bytes charged");
        // 800 / 1000 = 80% -> level 1 (SpillColdArenas).
        assert_eq!(
            gov.host_budget_pressure_level(SessionId(42)).expect("level"),
            Some(1)
        );

        let snap = gov.host_budget_snapshot(SessionId(42)).expect("snapshot");
        assert_eq!(snap.used_bytes, 800);
        assert_eq!(snap.remaining_bytes, 200);
        assert_eq!(snap.retained_by_module.get("vdb"), Some(&800));

        // Reconcile down to 200 bytes clears pressure.
        let delta = gov
            .host_budget_reconcile_retained(SessionId(42), "vdb", 200)
            .expect("reconcile down");
        assert_eq!(delta.freed, 600);
        assert_eq!(gov.host_budget_pressure_level(SessionId(42)).expect("level"), None);
    }
}
