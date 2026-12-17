//! Safe, no-FFI OS resource-limit probes (bead `frankensim-physika-uplift-root-0vyf4.16`).
//!
//! Queries process virtual address-space limits (`RLIMIT_AS`), current virtual
//! address-space footprint, and Linux cgroup CPU quotas **strictly without
//! FFI or raw syscalls** (matching `fs-substrate`'s P1 startup-probe rule):
//!
//! - **Linux:** reads `/proc/self/limits`, `/proc/self/statm`, and cgroup v2
//!   `cpu.max` (with cgroup v1 `cpu.cfs_quota_us` / `cpu.cfs_period_us`
//!   fallback).
//! - **macOS:** shells out once per process startup (cached in a `OnceLock`,
//!   matching `OsFacts::read`) to `sh -c 'ulimit -v'` and `sysctl -n hw.memsize`,
//!   degrading cleanly to conservative fallback when `ulimit -v` is `unlimited`
//!   or subprocess probing is unavailable.
//! - **Other targets / restricted sandboxes:** never panics; reports explicit
//!   `None` fields and [`ProbeSource::Fallback`].
//!
//! Probing is a once-per-startup, latency-lane operation; compute determinism
//! is unaffected. All text parsers are exposed as pure functions so Linux and
//! macOS parsing logic is unit-tested on every platform.

#![deny(unsafe_code)]

use std::fmt::Write as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

/// Provenance of an [`OsLimitProbe`] observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeSource {
    /// Observed from Linux `/proc/self/{limits,statm}` and cgroup v2/v1 files.
    LinuxProcCgroup,
    /// Observed on macOS via once-per-startup `sysctl` / `sh -c 'ulimit -v'`.
    MacOsSysctlUlimit,
    /// Conservative fallback when OS limit probes are unavailable or restricted.
    Fallback,
}

impl ProbeSource {
    /// Stable lowercase identifier for receipts, logs, and JSON output.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            ProbeSource::LinuxProcCgroup => "linux-proc-cgroup",
            ProbeSource::MacOsSysctlUlimit => "macos-sysctl-ulimit",
            ProbeSource::Fallback => "fallback",
        }
    }
}

/// Snapshot of OS-enforced virtual address-space and cgroup CPU ceilings.
///
/// Absent or unlimited OS facts are reported honestly as `None` (never
/// fabricated). On macOS, when `ulimit -v` is `unlimited`,
/// `address_space_limit_bytes` carries `hw.memsize` as a conservative host-RAM
/// ceiling while `current_vsize_bytes` and `cgroup_cpu_quota_threads` stay
/// `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OsLimitProbe {
    /// Effective finite virtual address-space ceiling (`RLIMIT_AS` or macOS
    /// conservative host-RAM fallback), in bytes.
    pub address_space_limit_bytes: Option<u64>,
    /// Observed process virtual address-space size (VSIZE) in bytes, when
    /// comparable to `address_space_limit_bytes` (Linux `/proc/self/statm`).
    pub current_vsize_bytes: Option<u64>,
    /// Effective cgroup CPU quota in logical threads (`floor(quota/period).max(1)`),
    /// when constrained by a finite Linux cgroup quota.
    pub cgroup_cpu_quota_threads: Option<u32>,
    /// Where these facts originated.
    pub source: ProbeSource,
}

impl OsLimitProbe {
    /// Conservative empty probe used when OS probing is unavailable.
    #[must_use]
    pub const fn fallback() -> Self {
        Self {
            address_space_limit_bytes: None,
            current_vsize_bytes: None,
            cgroup_cpu_quota_threads: None,
            source: ProbeSource::Fallback,
        }
    }

    /// Remaining virtual address-space headroom in bytes, subtracting observed
    /// `current_vsize_bytes` with saturation when `address_space_limit_bytes`
    /// is finite. Returns `None` if no finite limit was observed.
    #[must_use]
    pub const fn available_address_space_bytes(&self) -> Option<u64> {
        match self.address_space_limit_bytes {
            Some(limit) => {
                let used = match self.current_vsize_bytes {
                    Some(v) => v,
                    None => 0,
                };
                Some(limit.saturating_sub(used))
            }
            None => None,
        }
    }

    /// Remaining virtual address-space headroom using a caller-supplied live
    /// VSIZE reading when available, falling back to `self.current_vsize_bytes`.
    #[must_use]
    pub const fn available_address_space_with_vsize(
        &self,
        live_vsize_bytes: Option<u64>,
    ) -> Option<u64> {
        match self.address_space_limit_bytes {
            Some(limit) => {
                let used = match live_vsize_bytes {
                    Some(v) => v,
                    None => match self.current_vsize_bytes {
                        Some(v) => v,
                        None => 0,
                    },
                };
                Some(limit.saturating_sub(used))
            }
            None => None,
        }
    }

    /// Canonical single-line deterministic JSON representation.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(192);
        let _ = write!(
            out,
            "{{\"address_space_limit_bytes\":{},\"current_vsize_bytes\":{},\"available_address_space_bytes\":{},\"cgroup_cpu_quota_threads\":{},\"source\":\"{}\"}}",
            opt_u64_json(self.address_space_limit_bytes),
            opt_u64_json(self.current_vsize_bytes),
            opt_u64_json(self.available_address_space_bytes()),
            opt_u32_json(self.cgroup_cpu_quota_threads),
            self.source.as_str(),
        );
        out
    }
}

fn opt_u64_json(v: Option<u64>) -> String {
    v.map_or_else(|| "null".to_string(), |n| n.to_string())
}

fn opt_u32_json(v: Option<u32>) -> String {
    v.map_or_else(|| "null".to_string(), |n| n.to_string())
}

static OS_LIMITS_CACHE: OnceLock<OsLimitProbe> = OnceLock::new();
static OS_LIMITS_PROBES: AtomicU32 = AtomicU32::new(0);

/// Query process OS resource limits once per process startup (cached in a
/// `OnceLock`). Never panics on restricted sandboxes or unknown targets.
#[must_use]
pub fn probe_os_limits() -> OsLimitProbe {
    *OS_LIMITS_CACHE.get_or_init(|| {
        OS_LIMITS_PROBES.fetch_add(1, Ordering::Relaxed);
        read_os_limits()
    })
}

/// Test hook: number of times OS limit probing actually executed (must be `<= 1`).
#[must_use]
pub fn os_limits_probe_count() -> u32 {
    OS_LIMITS_PROBES.load(Ordering::Relaxed)
}

// ---------------------------------------------------------------------------
// Pure, platform-independent parsers (tested on every OS).
// ---------------------------------------------------------------------------

/// Parse the effective virtual address-space ceiling (`Max address space` /
/// `RLIMIT_AS`) from Linux `/proc/self/limits` contents.
///
/// Returns `None` when both soft and hard limits are `"unlimited"` or when the
/// row is absent/malformed. When finite, returns `min(soft, hard)` in bytes
/// using overflow-checked unit scaling.
#[must_use]
pub fn parse_proc_limits_address_space(contents: &str) -> Option<u64> {
    const LABEL: &str = "Max address space";
    for raw_line in contents.lines() {
        let trimmed = raw_line.trim_start();
        let Some(rest) = trimmed.strip_prefix(LABEL) else {
            continue;
        };
        // Ensure label boundary (must be whitespace after "Max address space").
        if !rest.starts_with(char::is_whitespace) {
            continue;
        }
        let mut tokens = rest.split_whitespace();
        let soft_tok = tokens.next()?;
        let hard_tok = tokens.next()?;
        let unit_tok = tokens.next().unwrap_or("bytes");
        let unit_mult = parse_byte_unit_multiplier(unit_tok)?;

        let soft = parse_limit_token(soft_tok, unit_mult)?;
        let hard = parse_limit_token(hard_tok, unit_mult)?;
        return match (soft, hard) {
            (Some(s), Some(h)) => Some(s.min(h)),
            (Some(s), None) => Some(s),
            (None, Some(h)) => Some(h),
            (None, None) => None,
        };
    }
    None
}

fn parse_byte_unit_multiplier(unit: &str) -> Option<u64> {
    match unit.to_ascii_lowercase().as_str() {
        "bytes" | "byte" | "b" => Some(1),
        "kb" | "kib" | "kbytes" => Some(1024),
        "mb" | "mib" | "mbytes" => Some(1024 * 1024),
        "gb" | "gib" | "gbytes" => Some(1024 * 1024 * 1024),
        _ => None,
    }
}

/// Parse one soft/hard limit token into `Some(Some(bytes))`, `Some(None)` for
/// `"unlimited"`, or `None` for malformed / overflowing input.
fn parse_limit_token(token: &str, unit_mult: u64) -> Option<Option<u64>> {
    if token.eq_ignore_ascii_case("unlimited") {
        return Some(None);
    }
    let raw = token.parse::<u64>().ok()?;
    let scaled = raw.checked_mul(unit_mult)?;
    Some(Some(scaled))
}

/// Parse current process virtual address-space size (field 0: `size` in pages)
/// from Linux `/proc/self/statm` contents, multiplied by `page_size` bytes.
///
/// Returns `None` on empty/malformed text, `page_size == 0`, or `u64` overflow.
#[must_use]
pub fn parse_proc_statm_vsize(contents: &str, page_size: u64) -> Option<u64> {
    if page_size == 0 {
        return None;
    }
    let pages = contents.split_whitespace().next()?.parse::<u64>().ok()?;
    pages.checked_mul(page_size)
}

/// Extract the unified cgroup v2 relative path (`0::<path>`) from
/// `/proc/self/cgroup` contents, if present.
#[must_use]
pub fn parse_proc_self_cgroup_v2_path(contents: &str) -> Option<&str> {
    for line in contents.lines() {
        let trimmed = line.trim();
        if let Some(path) = trimmed.strip_prefix("0::") {
            let clean = path.trim();
            if !clean.is_empty() {
                return Some(clean);
            }
        }
    }
    None
}

/// Parse Linux cgroup v2 `cpu.max` (`"<quota> <period>"` or `"max <period>"`)
/// into a conservative whole-thread ceiling (`floor(quota / period).max(1)`).
///
/// Returns `None` for `"max"` (unconstrained) or malformed/zero values.
#[must_use]
pub fn parse_cgroup_v2_cpu_max(contents: &str) -> Option<u32> {
    let mut tokens = contents.split_whitespace();
    let quota_tok = tokens.next()?;
    if quota_tok.eq_ignore_ascii_case("max") {
        return None;
    }
    let period_tok = tokens.next()?;
    let quota = quota_tok.parse::<u64>().ok()?;
    let period = period_tok.parse::<u64>().ok()?;
    if quota == 0 || period == 0 {
        return None;
    }
    let threads = (quota / period).max(1);
    Some(u32::try_from(threads).unwrap_or(u32::MAX))
}

/// Parse Linux cgroup v1 `cpu.cfs_quota_us` and `cpu.cfs_period_us` into a
/// conservative whole-thread ceiling (`floor(quota / period).max(1)`).
///
/// Returns `None` when `quota <= 0` (e.g. `-1` for unlimited), `period == 0`,
/// or either file is malformed.
#[must_use]
pub fn parse_cgroup_v1_cpu_quota(quota_contents: &str, period_contents: &str) -> Option<u32> {
    let quota_signed = quota_contents.trim().parse::<i64>().ok()?;
    if quota_signed <= 0 {
        return None;
    }
    let period = period_contents.trim().parse::<u64>().ok()?;
    if period == 0 {
        return None;
    }
    let quota = u64::try_from(quota_signed).ok()?;
    let threads = (quota / period).max(1);
    Some(u32::try_from(threads).unwrap_or(u32::MAX))
}

/// Parse POSIX `ulimit -v` output (virtual memory ceiling in 1024-byte blocks
/// or `"unlimited"`).
///
/// Returns `None` for `"unlimited"`, empty/malformed text, or `u64` overflow.
#[must_use]
pub fn parse_ulimit_v_output(contents: &str) -> Option<u64> {
    let trimmed = contents.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("unlimited") {
        return None;
    }
    let kib = trimmed.parse::<u64>().ok()?;
    kib.checked_mul(1024)
}

/// Parse a trimmed `sysctl -n` unsigned 64-bit integer response.
#[must_use]
pub fn parse_sysctl_u64(contents: &str) -> Option<u64> {
    contents.trim().parse::<u64>().ok()
}

// ---------------------------------------------------------------------------
// Platform-specific once-per-startup readers.
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
fn read_os_limits() -> OsLimitProbe {
    let mut observed_any = false;

    let limits_text = std::fs::read_to_string("/proc/self/limits").ok();
    if limits_text.is_some() {
        observed_any = true;
    }
    let address_space_limit_bytes = limits_text
        .as_deref()
        .and_then(parse_proc_limits_address_space);

    let statm_text = std::fs::read_to_string("/proc/self/statm").ok();
    if statm_text.is_some() {
        observed_any = true;
    }
    let page_size = u64::from(crate::CapabilityProbe::topology_only().page_size).max(4096);
    let current_vsize_bytes = statm_text
        .as_deref()
        .and_then(|s| parse_proc_statm_vsize(s, page_size));

    let (cgroup_cpu_quota_threads, cgroup_readable) = read_linux_cgroup_cpu_quota();
    if cgroup_readable {
        observed_any = true;
    }

    if !observed_any {
        return OsLimitProbe::fallback();
    }

    OsLimitProbe {
        address_space_limit_bytes,
        current_vsize_bytes,
        cgroup_cpu_quota_threads,
        source: ProbeSource::LinuxProcCgroup,
    }
}

#[cfg(target_os = "linux")]
fn read_linux_cgroup_cpu_quota() -> (Option<u32>, bool) {
    let mut readable = false;

    // 1. Cgroup v2: check process-specific unified hierarchy first, then root.
    if let Ok(proc_cgroup) = std::fs::read_to_string("/proc/self/cgroup")
        && let Some(rel_path) = parse_proc_self_cgroup_v2_path(&proc_cgroup)
    {
        let rel_trimmed = rel_path.trim_start_matches('/');
        let cpu_max_path = if rel_trimmed.is_empty() {
            "/sys/fs/cgroup/cpu.max".to_string()
        } else {
            format!("/sys/fs/cgroup/{rel_trimmed}/cpu.max")
        };
        if let Ok(text) = std::fs::read_to_string(&cpu_max_path) {
            readable = true;
            if let Some(quota) = parse_cgroup_v2_cpu_max(&text) {
                return (Some(quota), true);
            }
        }
    }
    if let Ok(text) = std::fs::read_to_string("/sys/fs/cgroup/cpu.max") {
        readable = true;
        if let Some(quota) = parse_cgroup_v2_cpu_max(&text) {
            return (Some(quota), true);
        }
    }

    // 2. Cgroup v1 fallback.
    for dir in ["/sys/fs/cgroup/cpu", "/sys/fs/cgroup/cpu,cpuacct"] {
        let quota_path = format!("{dir}/cpu.cfs_quota_us");
        let period_path = format!("{dir}/cpu.cfs_period_us");
        if let (Ok(q), Ok(p)) = (
            std::fs::read_to_string(&quota_path),
            std::fs::read_to_string(&period_path),
        ) {
            readable = true;
            if let Some(quota) = parse_cgroup_v1_cpu_quota(&q, &p) {
                return (Some(quota), true);
            }
        }
    }

    (None, readable)
}

#[cfg(target_os = "macos")]
fn read_os_limits() -> OsLimitProbe {
    let ulimit_out = std::process::Command::new("sh")
        .arg("-c")
        .arg("ulimit -v")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned());

    let sysctl_mem_out = std::process::Command::new("sysctl")
        .arg("-n")
        .arg("hw.memsize")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned());

    let ulimit_bytes = ulimit_out.as_deref().and_then(parse_ulimit_v_output);
    let memsize_bytes = sysctl_mem_out.as_deref().and_then(parse_sysctl_u64);

    if ulimit_out.is_none() && memsize_bytes.is_none() {
        return OsLimitProbe::fallback();
    }

    // When `ulimit -v` is finite, honor the tighter of `ulimit -v` and
    // physical RAM (if known). When `ulimit -v` is `unlimited`, fall back
    // conservatively to host physical RAM (`hw.memsize`).
    let address_space_limit_bytes = match (ulimit_bytes, memsize_bytes) {
        (Some(ulim), Some(mem)) => Some(ulim.min(mem)),
        (Some(ulim), None) => Some(ulim),
        (None, Some(mem)) => Some(mem),
        (None, None) => None,
    };

    OsLimitProbe {
        address_space_limit_bytes,
        // macOS virtual address size (`ps vsz`) includes hundreds of GiB of
        // shared dyld cache reservations and is not comparable to `hw.memsize`.
        current_vsize_bytes: None,
        // macOS has no Linux cgroups; absent facts remain `None`.
        cgroup_cpu_quota_threads: None,
        source: ProbeSource::MacOsSysctlUlimit,
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn read_os_limits() -> OsLimitProbe {
    OsLimitProbe::fallback()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_PROC_LIMITS_FINITE: &str = "\
Limit                     Soft Limit           Hard Limit           Units     \n\
Max cpu time              unlimited            unlimited            seconds   \n\
Max file size             unlimited            unlimited            bytes     \n\
Max address space         4294967296           8589934592           bytes     \n\
Max open files            1024                 1048576              files     \n";

    const SAMPLE_PROC_LIMITS_UNLIMITED: &str = "\
Limit                     Soft Limit           Hard Limit           Units     \n\
Max address space         unlimited            unlimited            bytes     \n";

    #[test]
    fn parse_proc_limits_handles_finite_and_unlimited_cases() {
        assert_eq!(
            parse_proc_limits_address_space(SAMPLE_PROC_LIMITS_FINITE),
            Some(4_294_967_296)
        );
        assert_eq!(
            parse_proc_limits_address_space(SAMPLE_PROC_LIMITS_UNLIMITED),
            None
        );
        // Soft unlimited, hard finite -> honors hard limit.
        let hard_only = "Max address space   unlimited   2147483648   bytes\n";
        assert_eq!(
            parse_proc_limits_address_space(hard_only),
            Some(2_147_483_648)
        );
        // Unit scaling and overflow safety.
        let kib_units = "Max address space   1024   2048   KiB\n";
        assert_eq!(
            parse_proc_limits_address_space(kib_units),
            Some(1024 * 1024)
        );
        let overflow_units = format!("Max address space   {}   unlimited   GiB\n", u64::MAX);
        assert_eq!(parse_proc_limits_address_space(&overflow_units), None);
        // Malformed / missing row never panics.
        assert_eq!(parse_proc_limits_address_space(""), None);
        assert_eq!(parse_proc_limits_address_space("Max address space\n"), None);
        assert_eq!(
            parse_proc_limits_address_space("Max address space_extra 100 200 bytes\n"),
            None
        );
    }

    #[test]
    fn parse_proc_statm_vsize_handles_pages_and_overflow() {
        // 102400 pages * 4096 B = 400 MiB.
        assert_eq!(
            parse_proc_statm_vsize("102400 2048 512 128 0 4096 0\n", 4096),
            Some(102_400 * 4096)
        );
        // 16 KiB pages.
        assert_eq!(parse_proc_statm_vsize("10 4 2 1 0 1 0", 16384), Some(163_840));
        // Zero page size or overflow returns None.
        assert_eq!(parse_proc_statm_vsize("100 10", 0), None);
        assert_eq!(
            parse_proc_statm_vsize(&format!("{} 10", u64::MAX), 4096),
            None
        );
        assert_eq!(parse_proc_statm_vsize("", 4096), None);
        assert_eq!(parse_proc_statm_vsize("not-a-number 10", 4096), None);
    }

    #[test]
    fn parse_cgroup_v2_and_v1_quotas_are_conservative_and_total() {
        assert_eq!(parse_cgroup_v2_cpu_max("max 100000\n"), None);
        assert_eq!(parse_cgroup_v2_cpu_max("400000 100000\n"), Some(4));
        // Fractional quotas >= 1 floor conservatively; sub-1 quotas clamp to 1.
        assert_eq!(parse_cgroup_v2_cpu_max("250000 100000\n"), Some(2));
        assert_eq!(parse_cgroup_v2_cpu_max("50000 100000\n"), Some(1));
        assert_eq!(parse_cgroup_v2_cpu_max("0 100000\n"), None);
        assert_eq!(parse_cgroup_v2_cpu_max("400000 0\n"), None);
        assert_eq!(parse_cgroup_v2_cpu_max(""), None);

        assert_eq!(parse_cgroup_v1_cpu_quota("-1\n", "100000\n"), None);
        assert_eq!(parse_cgroup_v1_cpu_quota("0\n", "100000\n"), None);
        assert_eq!(parse_cgroup_v1_cpu_quota("800000\n", "100000\n"), Some(8));
        assert_eq!(parse_cgroup_v1_cpu_quota("25000\n", "100000\n"), Some(1));
        assert_eq!(parse_cgroup_v1_cpu_quota("800000\n", "0\n"), None);
        assert_eq!(parse_cgroup_v1_cpu_quota("bad", "100000"), None);

        assert_eq!(
            parse_proc_self_cgroup_v2_path("0::/user.slice/user-1000.slice\n"),
            Some("/user.slice/user-1000.slice")
        );
        assert_eq!(parse_proc_self_cgroup_v2_path("0::/\n"), Some("/"));
        assert_eq!(parse_proc_self_cgroup_v2_path("1:cpu:/docker/abc\n"), None);
    }

    #[test]
    fn parse_ulimit_v_and_sysctl_handle_boundaries() {
        assert_eq!(parse_ulimit_v_output("unlimited\n"), None);
        assert_eq!(parse_ulimit_v_output("UNLIMITED"), None);
        assert_eq!(parse_ulimit_v_output(""), None);
        assert_eq!(
            parse_ulimit_v_output("4194304\n"),
            Some(4 * 1024 * 1024 * 1024)
        );
        assert_eq!(parse_ulimit_v_output(&format!("{}\n", u64::MAX)), None);
        assert_eq!(parse_sysctl_u64("274877906944\n"), Some(274_877_906_944));
        assert_eq!(parse_sysctl_u64("invalid"), None);
    }

    #[test]
    fn available_address_space_saturates_without_underflow() {
        let probe = OsLimitProbe {
            address_space_limit_bytes: Some(1_000),
            current_vsize_bytes: Some(400),
            cgroup_cpu_quota_threads: Some(4),
            source: ProbeSource::LinuxProcCgroup,
        };
        assert_eq!(probe.available_address_space_bytes(), Some(600));
        assert_eq!(probe.available_address_space_with_vsize(Some(1_500)), Some(0));

        let exceeded = OsLimitProbe {
            address_space_limit_bytes: Some(1_000),
            current_vsize_bytes: Some(2_000),
            cgroup_cpu_quota_threads: None,
            source: ProbeSource::LinuxProcCgroup,
        };
        assert_eq!(exceeded.available_address_space_bytes(), Some(0));
        assert_eq!(OsLimitProbe::fallback().available_address_space_bytes(), None);
    }

    #[test]
    fn probe_os_limits_caches_once_per_startup_and_renders_canonical_json() {
        let first = probe_os_limits();
        let second = probe_os_limits();
        assert_eq!(first, second);
        assert!(os_limits_probe_count() <= 1);
        let json1 = first.to_json();
        let json2 = second.to_json();
        assert_eq!(json1, json2);
        assert!(!json1.contains('\n'));
        assert!(json1.contains("\"source\":"));
        #[cfg(target_os = "macos")]
        {
            assert_eq!(first.source, ProbeSource::MacOsSysctlUlimit);
            assert!(
                first.address_space_limit_bytes.is_some_and(|b| b > 1 << 30),
                "expected > 1 GiB conservative host RAM ceiling on macOS, got {:?}",
                first.address_space_limit_bytes
            );
        }
    }
}
