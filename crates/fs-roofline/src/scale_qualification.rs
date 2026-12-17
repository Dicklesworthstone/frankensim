//! `ScaleQualification` program: matched-QoI performance receipts at scale
//! (`frankensim-ext-scale-qualification-0h2j`, `e6.scale_qualification`).
//!
//! Every accepted row pins exact hardware, ISA, problem scale, partition,
//! matched QoI error bound, memory/checkpoint footprint, cancellation/restart
//! cost, deterministic-mode overhead, and fallback status. Naked throughput
//! without matched QoI accuracy, smuggled production FFI, and HIL claims
//! lacking tail-latency / jitter / WCET measurements all refuse fail-closed.
//! Seeded performance regressions are wired directly through
//! [`crate::regress::gate`] so regressions trip as test failures with
//! phase-level flame-graph attribution.

#![forbid(unsafe_code)]

use crate::regress::{GateSpec, GateVerdict, Night, gate};
use core::fmt;
use fs_blake3::{ContentHash, hash_domain};
use std::collections::BTreeSet;

/// Current canonical binary schema version for [`ScaleQualificationReceipt`].
pub const SCALE_QUALIFICATION_SCHEMA_VERSION: u32 = 1;

/// Explicit constitutional and HIL no-claim boundary attached to every
/// [`ScaleQualificationReceipt`].
pub const SCALE_QUALIFICATION_NO_CLAIM: &str =
    "ScaleQualification/MatchedQoiHardwarePinnedOnly:NoUnpinnedExtrapolationOrUnmeasuredHilClaim";

/// Maximum rows admitted into one [`ScaleQualificationReceipt`].
pub const MAX_SCALE_QUALIFICATION_ROWS: usize = 512;

/// Typed fail-closed error surface for [`crate::scale_qualification`].
#[derive(Debug, Clone, PartialEq)]
pub enum ScaleQualificationError {
    /// Invalid scalar, empty identifier, duplicate key, or cap breach.
    Invalid(String),
    /// Measured QoI error exceeded the workload's declared matched-QoI ceiling
    /// (naked throughput without matched accuracy is refused).
    UnmatchedQoiErrorRefused {
        /// Workload identifier.
        workload_id: String,
        /// Measured relative QoI error.
        measured_qoi_error: f64,
        /// Declared matched-QoI ceiling.
        matched_qoi_ceiling: f64,
    },
    /// Attempted to record a hardware-in-the-loop (HIL) / real-time claim
    /// without required tail latency, jitter, and WCET measurements.
    HilTailMetricsRequired {
        /// Workload identifier claiming HIL/real-time readiness.
        workload_id: String,
    },
    /// Attempted to smuggle foreign production FFI under a benchmark lane
    /// (violates Franken-native dependency policy).
    ForeignFfiPolicyViolation {
        /// Workload identifier.
        workload_id: String,
    },
    /// Canonical transport decode failed (unknown version, truncation, tamper).
    CorruptEncoding(String),
    /// Caller requested cooperative cancellation.
    Cancelled,
}

impl fmt::Display for ScaleQualificationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) => write!(f, "scale_qualification invalid input: {msg}"),
            Self::UnmatchedQoiErrorRefused {
                workload_id,
                measured_qoi_error,
                matched_qoi_ceiling,
            } => write!(
                f,
                "workload '{workload_id}' refused: measured QoI error {measured_qoi_error:.3e} exceeds matched ceiling {matched_qoi_ceiling:.3e}"
            ),
            Self::HilTailMetricsRequired { workload_id } => write!(
                f,
                "workload '{workload_id}' refused: HIL/real-time claim requires p99, max jitter, and WCET receipts"
            ),
            Self::ForeignFfiPolicyViolation { workload_id } => write!(
                f,
                "workload '{workload_id}' refused: foreign production FFI cannot be admitted under ScaleQualification"
            ),
            Self::CorruptEncoding(msg) => write!(f, "corrupt scale qualification encoding: {msg}"),
            Self::Cancelled => f.write_str("scale qualification evaluation cancelled"),
        }
    }
}

impl std::error::Error for ScaleQualificationError {}

/// Mandatory tail-latency, jitter, and WCET metrics whenever a row makes a
/// hardware-in-the-loop (HIL) or real-time claim.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HilTailMetrics {
    /// 99th-percentile step latency [us] (`> 0`).
    pub p99_latency_us: f64,
    /// Worst-case step-to-step timing jitter [us] (`>= 0`).
    pub max_jitter_us: f64,
    /// Measured / certified worst-case execution time [us] (`>= p99_latency_us`).
    pub wcet_us: f64,
}

/// One matched-QoI scale-qualification measurement row.
#[derive(Debug, Clone, PartialEq)]
pub struct ScaleWorkloadRow {
    /// Stable workload identifier (e.g., `"motor_flagship_3d_em_thermal"`, `"gear_flagship_loaded_te"`).
    pub workload_id: String,
    /// Hardware fingerprint (CPU model, core count, RAM, NUMA topology).
    pub hardware_fingerprint: String,
    /// Target ISA label (e.g., `"x86_64-avx2"`, `"aarch64-apple-silicon"`).
    pub isa_label: String,
    /// Partition / domain-decomposition descriptor (e.g., `"single-node-numa-8t"`).
    pub partition_label: String,
    /// Total DOFs, cells, bodies, or moving pairs.
    pub scale_units: u64,
    /// Active contacts, coupling windows, or species count.
    pub active_couplings: u64,
    /// Peak resident memory ceiling [bytes].
    pub peak_memory_bytes: u64,
    /// Serialized checkpoint footprint [bytes].
    pub checkpoint_bytes: u64,
    /// Execution thread count (`>= 1`).
    pub threads: u32,
    /// Measured wall-clock runtime [s] (`> 0`).
    pub wall_seconds: f64,
    /// Throughput in `scale_units / wall_seconds` at matched QoI accuracy.
    pub qoi_name: String,
    /// Physical unit of `qoi_name`.
    pub qoi_unit: String,
    /// Measured relative QoI error vs pinned reference (`<= matched_qoi_ceiling`).
    pub measured_qoi_error: f64,
    /// Declared matched-QoI error ceiling (`>= 0`).
    pub matched_qoi_ceiling: f64,
    /// True when run in bit-stable deterministic mode.
    pub deterministic_mode: bool,
    /// Measured cancellation request-to-drain latency [ms] (`>= 0`).
    pub cancellation_drain_ms: f64,
    /// Measured checkpoint restart cost [s] (`>= 0`).
    pub restart_cost_s: f64,
    /// True iff any solver fallback was invoked during the run.
    pub fallback_invoked: bool,
    /// True iff the execution path stayed strictly Franken-native (zero foreign FFI).
    pub franken_native_ffi_free: bool,
    /// True iff this row makes a HIL / real-time timing claim.
    pub claims_hil_realtime: bool,
    /// Required when `claims_hil_realtime == true`.
    pub hil_metrics: Option<HilTailMetrics>,
}

/// Derived scaling and overhead ratios between two matched-QoI rows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalingRatioSummary {
    /// Strong-scaling efficiency `T_base / ((P_scaled / P_base) * T_scaled)`.
    pub strong_scaling_efficiency: f64,
    /// Speedup `T_base / T_scaled`.
    pub speedup: f64,
}

/// Admitted, content-addressed `ScaleQualificationReceipt`.
#[derive(Debug, Clone, PartialEq)]
pub struct ScaleQualificationReceipt {
    /// Schema version.
    pub schema_version: u32,
    /// Deterministically sorted matched-QoI rows.
    pub rows: Vec<ScaleWorkloadRow>,
    /// Mandatory no-claim boundary.
    pub no_claim: &'static str,
    /// Domain-separated BLAKE3 receipt digest.
    pub receipt_digest: ContentHash,
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_bits().to_le_bytes());
}

fn read_u64(bytes: &[u8], off: &mut usize) -> Result<u64, ScaleQualificationError> {
    if *off + 8 > bytes.len() {
        return Err(ScaleQualificationError::CorruptEncoding("truncated u64".into()));
    }
    let arr: [u8; 8] = bytes[*off..*off + 8]
        .try_into()
        .map_err(|_| ScaleQualificationError::CorruptEncoding("u64 slice".into()))?;
    *off += 8;
    Ok(u64::from_le_bytes(arr))
}

fn read_u32(bytes: &[u8], off: &mut usize) -> Result<u32, ScaleQualificationError> {
    if *off + 4 > bytes.len() {
        return Err(ScaleQualificationError::CorruptEncoding("truncated u32".into()));
    }
    let arr: [u8; 4] = bytes[*off..*off + 4]
        .try_into()
        .map_err(|_| ScaleQualificationError::CorruptEncoding("u32 slice".into()))?;
    *off += 4;
    Ok(u32::from_le_bytes(arr))
}

fn read_u8(bytes: &[u8], off: &mut usize) -> Result<u8, ScaleQualificationError> {
    if *off + 1 > bytes.len() {
        return Err(ScaleQualificationError::CorruptEncoding("truncated u8".into()));
    }
    let v = bytes[*off];
    *off += 1;
    Ok(v)
}

fn read_bool(bytes: &[u8], off: &mut usize) -> Result<bool, ScaleQualificationError> {
    match read_u8(bytes, off)? {
        0 => Ok(false),
        1 => Ok(true),
        other => Err(ScaleQualificationError::CorruptEncoding(format!(
            "non-canonical bool tag {other}"
        ))),
    }
}

fn read_f64(bytes: &[u8], off: &mut usize) -> Result<f64, ScaleQualificationError> {
    Ok(f64::from_bits(read_u64(bytes, off)?))
}

fn read_str(bytes: &[u8], off: &mut usize) -> Result<String, ScaleQualificationError> {
    let raw_len = read_u64(bytes, off)?;
    let len = usize::try_from(raw_len)
        .map_err(|_| ScaleQualificationError::CorruptEncoding("string length overflow".into()))?;
    if len > 4096 || *off + len > bytes.len() {
        return Err(ScaleQualificationError::CorruptEncoding(
            "invalid or truncated string".into(),
        ));
    }
    let s = core::str::from_utf8(&bytes[*off..*off + len])
        .map_err(|_| ScaleQualificationError::CorruptEncoding("non-utf8 string".into()))?
        .to_string();
    *off += len;
    Ok(s)
}

fn validate_row(row: &ScaleWorkloadRow) -> Result<(), ScaleQualificationError> {
    let text_fields = [
        row.workload_id.as_str(),
        row.hardware_fingerprint.as_str(),
        row.isa_label.as_str(),
        row.partition_label.as_str(),
        row.qoi_name.as_str(),
        row.qoi_unit.as_str(),
    ];
    if text_fields
        .iter()
        .any(|s| s.trim().is_empty() || s.len() > 4096)
    {
        return Err(ScaleQualificationError::Invalid(
            "scale qualification row identifiers and units must be non-empty and <= 4096 bytes"
                .into(),
        ));
    }
    if row.scale_units == 0
        || row.peak_memory_bytes == 0
        || row.threads == 0
        || !row.wall_seconds.is_finite()
        || row.wall_seconds <= 0.0
        || !row.measured_qoi_error.is_finite()
        || row.measured_qoi_error < 0.0
        || !row.matched_qoi_ceiling.is_finite()
        || row.matched_qoi_ceiling < 0.0
        || !row.cancellation_drain_ms.is_finite()
        || row.cancellation_drain_ms < 0.0
        || !row.restart_cost_s.is_finite()
        || row.restart_cost_s < 0.0
    {
        return Err(ScaleQualificationError::Invalid(format!(
            "invalid scalar/count fields in workload '{}'",
            row.workload_id
        )));
    }
    if !row.franken_native_ffi_free {
        return Err(ScaleQualificationError::ForeignFfiPolicyViolation {
            workload_id: row.workload_id.clone(),
        });
    }
    if row.measured_qoi_error > row.matched_qoi_ceiling {
        return Err(ScaleQualificationError::UnmatchedQoiErrorRefused {
            workload_id: row.workload_id.clone(),
            measured_qoi_error: row.measured_qoi_error,
            matched_qoi_ceiling: row.matched_qoi_ceiling,
        });
    }
    if row.claims_hil_realtime && row.hil_metrics.is_none() {
        return Err(ScaleQualificationError::HilTailMetricsRequired {
            workload_id: row.workload_id.clone(),
        });
    }
    if let Some(hil) = row.hil_metrics
        && (!hil.p99_latency_us.is_finite()
            || hil.p99_latency_us <= 0.0
            || !hil.max_jitter_us.is_finite()
            || hil.max_jitter_us < 0.0
            || !hil.wcet_us.is_finite()
            || hil.wcet_us < hil.p99_latency_us)
    {
        return Err(ScaleQualificationError::Invalid(format!(
            "invalid HIL tail metrics on workload '{}'",
            row.workload_id
        )));
    }
    Ok(())
}

fn canonicalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn canonicalize_row(row: &mut ScaleWorkloadRow) {
    row.wall_seconds = canonicalize_zero(row.wall_seconds);
    row.measured_qoi_error = canonicalize_zero(row.measured_qoi_error);
    row.matched_qoi_ceiling = canonicalize_zero(row.matched_qoi_ceiling);
    row.cancellation_drain_ms = canonicalize_zero(row.cancellation_drain_ms);
    row.restart_cost_s = canonicalize_zero(row.restart_cost_s);
    if let Some(hil) = &mut row.hil_metrics {
        hil.p99_latency_us = canonicalize_zero(hil.p99_latency_us);
        hil.max_jitter_us = canonicalize_zero(hil.max_jitter_us);
        hil.wcet_us = canonicalize_zero(hil.wcet_us);
    }
}

fn encode_body(schema_version: u32, rows: &[ScaleWorkloadRow]) -> Vec<u8> {
    let mut buf = Vec::<u8>::with_capacity(rows.len() * 256 + 16);
    buf.extend_from_slice(&schema_version.to_le_bytes());
    buf.extend_from_slice(&(rows.len() as u64).to_le_bytes());
    for r in rows {
        push_str(&mut buf, &r.workload_id);
        push_str(&mut buf, &r.hardware_fingerprint);
        push_str(&mut buf, &r.isa_label);
        push_str(&mut buf, &r.partition_label);
        buf.extend_from_slice(&r.scale_units.to_le_bytes());
        buf.extend_from_slice(&r.active_couplings.to_le_bytes());
        buf.extend_from_slice(&r.peak_memory_bytes.to_le_bytes());
        buf.extend_from_slice(&r.checkpoint_bytes.to_le_bytes());
        buf.extend_from_slice(&r.threads.to_le_bytes());
        push_f64(&mut buf, r.wall_seconds);
        push_str(&mut buf, &r.qoi_name);
        push_str(&mut buf, &r.qoi_unit);
        push_f64(&mut buf, r.measured_qoi_error);
        push_f64(&mut buf, r.matched_qoi_ceiling);
        buf.push(u8::from(r.deterministic_mode));
        push_f64(&mut buf, r.cancellation_drain_ms);
        push_f64(&mut buf, r.restart_cost_s);
        buf.push(u8::from(r.fallback_invoked));
        buf.push(u8::from(r.franken_native_ffi_free));
        buf.push(u8::from(r.claims_hil_realtime));
        match r.hil_metrics {
            None => buf.push(0),
            Some(hil) => {
                buf.push(1);
                push_f64(&mut buf, hil.p99_latency_us);
                push_f64(&mut buf, hil.max_jitter_us);
                push_f64(&mut buf, hil.wcet_us);
            }
        }
    }
    buf
}

impl ScaleQualificationReceipt {
    /// Admit a matched-QoI scale qualification matrix, enforcing QoI ceiling,
    /// Franken-native no-FFI policy, HIL tail-latency honesty, deterministic
    /// row ordering, and BLAKE3 content identity.
    pub fn admit(
        mut rows: Vec<ScaleWorkloadRow>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Self, ScaleQualificationError> {
        if cancelled() {
            return Err(ScaleQualificationError::Cancelled);
        }
        if rows.is_empty() || rows.len() > MAX_SCALE_QUALIFICATION_ROWS {
            return Err(ScaleQualificationError::Invalid(
                "scale qualification requires 1..=MAX_SCALE_QUALIFICATION_ROWS rows".into(),
            ));
        }
        for row in &mut rows {
            canonicalize_row(row);
        }
        rows.sort_by(|a, b| {
            a.workload_id
                .cmp(&b.workload_id)
                .then_with(|| a.hardware_fingerprint.cmp(&b.hardware_fingerprint))
                .then_with(|| a.isa_label.cmp(&b.isa_label))
                .then_with(|| a.partition_label.cmp(&b.partition_label))
                .then_with(|| a.threads.cmp(&b.threads))
                .then_with(|| a.deterministic_mode.cmp(&b.deterministic_mode))
        });

        let mut seen = BTreeSet::<(String, String, String, String, u32, bool)>::new();
        for row in &rows {
            if cancelled() {
                return Err(ScaleQualificationError::Cancelled);
            }
            validate_row(row)?;
            let key = (
                row.workload_id.clone(),
                row.hardware_fingerprint.clone(),
                row.isa_label.clone(),
                row.partition_label.clone(),
                row.threads,
                row.deterministic_mode,
            );
            if !seen.insert(key) {
                return Err(ScaleQualificationError::Invalid(format!(
                    "duplicate scale qualification row for workload '{}'",
                    row.workload_id
                )));
            }
        }

        let body = encode_body(SCALE_QUALIFICATION_SCHEMA_VERSION, &rows);
        let receipt_digest = hash_domain("org.frankensim.fs-roofline.scale-qualification.v1", &body);
        Ok(Self {
            schema_version: SCALE_QUALIFICATION_SCHEMA_VERSION,
            rows,
            no_claim: SCALE_QUALIFICATION_NO_CLAIM,
            receipt_digest,
        })
    }

    /// Encode this receipt into canonical length-framed bytes with trailing BLAKE3 digest.
    #[must_use]
    pub fn to_canonical_bytes(&self) -> Vec<u8> {
        let mut out = encode_body(self.schema_version, &self.rows);
        out.extend_from_slice(self.receipt_digest.as_bytes());
        out
    }

    /// Decode and verify canonical transport bytes fail-closed.
    pub fn from_canonical_bytes(bytes: &[u8]) -> Result<Self, ScaleQualificationError> {
        if bytes.len() < 44 {
            return Err(ScaleQualificationError::CorruptEncoding(
                "payload shorter than header + digest".into(),
            ));
        }
        let body_len = bytes.len() - 32;
        let body = &bytes[..body_len];
        let stored_digest = ContentHash(
            bytes[body_len..]
                .try_into()
                .map_err(|_| ScaleQualificationError::CorruptEncoding("digest tail".into()))?,
        );
        let expected_digest =
            hash_domain("org.frankensim.fs-roofline.scale-qualification.v1", body);
        if stored_digest != expected_digest {
            return Err(ScaleQualificationError::CorruptEncoding(
                "scale qualification BLAKE3 digest mismatch (tampered bytes)".into(),
            ));
        }
        let mut off = 0usize;
        let version = read_u32(body, &mut off)?;
        if version != SCALE_QUALIFICATION_SCHEMA_VERSION {
            return Err(ScaleQualificationError::CorruptEncoding(format!(
                "unsupported schema version {version}"
            )));
        }
        let raw_count = read_u64(body, &mut off)?;
        let count = usize::try_from(raw_count)
            .map_err(|_| ScaleQualificationError::CorruptEncoding("row count overflow".into()))?;
        if count == 0 || count > MAX_SCALE_QUALIFICATION_ROWS {
            return Err(ScaleQualificationError::CorruptEncoding(format!(
                "invalid row count {count}"
            )));
        }
        let mut rows = Vec::with_capacity(count);
        for _ in 0..count {
            let workload_id = read_str(body, &mut off)?;
            let hardware_fingerprint = read_str(body, &mut off)?;
            let isa_label = read_str(body, &mut off)?;
            let partition_label = read_str(body, &mut off)?;
            let scale_units = read_u64(body, &mut off)?;
            let active_couplings = read_u64(body, &mut off)?;
            let peak_memory_bytes = read_u64(body, &mut off)?;
            let checkpoint_bytes = read_u64(body, &mut off)?;
            let threads = read_u32(body, &mut off)?;
            let wall_seconds = read_f64(body, &mut off)?;
            let qoi_name = read_str(body, &mut off)?;
            let qoi_unit = read_str(body, &mut off)?;
            let measured_qoi_error = read_f64(body, &mut off)?;
            let matched_qoi_ceiling = read_f64(body, &mut off)?;
            let deterministic_mode = read_bool(body, &mut off)?;
            let cancellation_drain_ms = read_f64(body, &mut off)?;
            let restart_cost_s = read_f64(body, &mut off)?;
            let fallback_invoked = read_bool(body, &mut off)?;
            let franken_native_ffi_free = read_bool(body, &mut off)?;
            let claims_hil_realtime = read_bool(body, &mut off)?;
            let has_hil = read_u8(body, &mut off)?;
            let hil_metrics = match has_hil {
                0 => None,
                1 => Some(HilTailMetrics {
                    p99_latency_us: read_f64(body, &mut off)?,
                    max_jitter_us: read_f64(body, &mut off)?,
                    wcet_us: read_f64(body, &mut off)?,
                }),
                other => {
                    return Err(ScaleQualificationError::CorruptEncoding(format!(
                        "invalid hil_metrics tag {other}"
                    )));
                }
            };
            rows.push(ScaleWorkloadRow {
                workload_id,
                hardware_fingerprint,
                isa_label,
                partition_label,
                scale_units,
                active_couplings,
                peak_memory_bytes,
                checkpoint_bytes,
                threads,
                wall_seconds,
                qoi_name,
                qoi_unit,
                measured_qoi_error,
                matched_qoi_ceiling,
                deterministic_mode,
                cancellation_drain_ms,
                restart_cost_s,
                fallback_invoked,
                franken_native_ffi_free,
                claims_hil_realtime,
                hil_metrics,
            });
        }
        if off != body.len() {
            return Err(ScaleQualificationError::CorruptEncoding(
                "trailing bytes in scale qualification payload".into(),
            ));
        }
        let admitted = Self::admit(rows, &mut || false)?;
        if admitted.receipt_digest != stored_digest {
            return Err(ScaleQualificationError::CorruptEncoding(
                "non-canonical row ordering in encoded receipt".into(),
            ));
        }
        Ok(admitted)
    }
}

/// Compute strong-scaling efficiency between two matched-QoI rows for the same
/// workload, hardware, and problem scale.
pub fn strong_scaling_summary(
    base: &ScaleWorkloadRow,
    scaled: &ScaleWorkloadRow,
) -> Result<ScalingRatioSummary, ScaleQualificationError> {
    validate_row(base)?;
    validate_row(scaled)?;
    if base.workload_id != scaled.workload_id
        || base.hardware_fingerprint != scaled.hardware_fingerprint
        || base.isa_label != scaled.isa_label
        || base.scale_units != scaled.scale_units
        || base.qoi_name != scaled.qoi_name
        || base.qoi_unit != scaled.qoi_unit
        || base.matched_qoi_ceiling.to_bits() != scaled.matched_qoi_ceiling.to_bits()
        || base.deterministic_mode != scaled.deterministic_mode
        || scaled.threads <= base.threads
    {
        return Err(ScaleQualificationError::Invalid(
            "strong_scaling_summary requires identical workload/hardware/ISA/scale/QoI/ceiling/determinism and scaled.threads > base.threads"
                .into(),
        ));
    }
    let speedup = base.wall_seconds / scaled.wall_seconds;
    let thread_ratio = f64::from(scaled.threads) / f64::from(base.threads);
    let strong_scaling_efficiency = speedup / thread_ratio;
    Ok(ScalingRatioSummary {
        strong_scaling_efficiency,
        speedup,
    })
}

/// Compute fractional runtime overhead `(candidate - baseline) / baseline`
/// between two matched-QoI rows (e.g., deterministic-mode overhead or
/// moving-boundary vs static LBM overhead).
pub fn matched_qoi_overhead_fraction(
    baseline: &ScaleWorkloadRow,
    candidate: &ScaleWorkloadRow,
) -> Result<f64, ScaleQualificationError> {
    validate_row(baseline)?;
    validate_row(candidate)?;
    if baseline.hardware_fingerprint != candidate.hardware_fingerprint
        || baseline.isa_label != candidate.isa_label
        || baseline.scale_units != candidate.scale_units
        || baseline.threads != candidate.threads
        || baseline.qoi_name != candidate.qoi_name
        || baseline.qoi_unit != candidate.qoi_unit
        || baseline.matched_qoi_ceiling.to_bits() != candidate.matched_qoi_ceiling.to_bits()
    {
        return Err(ScaleQualificationError::Invalid(
            "overhead comparison requires matching hardware, ISA, scale, thread count, and QoI name/unit/ceiling"
                .into(),
        ));
    }
    Ok((candidate.wall_seconds - baseline.wall_seconds) / baseline.wall_seconds)
}

/// Gate a nightly scale-qualification attainment history directly through
/// [`crate::regress::gate`], ensuring regressions trip as structured test
/// failures with phase-level attribution.
#[must_use]
pub fn evaluate_scale_regression_gate(history: &[Night], spec: GateSpec) -> GateVerdict {
    gate(history, spec)
}
