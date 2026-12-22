use crate::Csr;
use core::fmt::Write as _;

/// Schema for accelerator run receipts.
pub const ACCELERATOR_RUN_SCHEMA: &str = "frankensim.sparse.accelerator-run-receipt.v1";
/// Authority string for accelerator run receipts.
pub const ACCELERATOR_RUN_AUTHORITY: &str =
    "feature-gated-accelerator-kernel-and-cpu-differential-evidence";
/// No-claim boundary for accelerator run receipts.
pub const ACCELERATOR_RUN_NO_CLAIM: &str = "accelerator run evidence binds device measurements \
    and CPU-differential checks on the admitted kernel; it does not authorize production product path use";

/// Device metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcceleratorDeviceIdentity {
    /// Vendor name (e.g. "Apple", "NVIDIA").
    pub vendor: String,
    /// Architecture (e.g. "Apple Silicon Metal", "CUDA sm_90").
    pub architecture: String,
    /// Model name (e.g. "Apple M4 Max").
    pub model: String,
    /// Unique device ID.
    pub device_id: String,
    /// Dedicated device memory in bytes.
    pub memory_bytes: u64,
}

/// Compilation and backend metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcceleratorCompilerIdentity {
    /// Backend compiler (e.g. "metal-fe", "nvcc").
    pub compiler: String,
    /// Target triple.
    pub target: String,
    /// Optimization flags.
    pub flags: String,
    /// Build identifier.
    pub build_id: String,
}

/// Reduction and determinism policy applied during the run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcceleratorReductionPolicy {
    /// Ascending row-wise fixed-order reduction (bit-identical to CPU).
    FixedOrderAscending,
    /// Bounded non-associative accumulation within declared tolerance.
    BoundedTolerance {
        /// Maximum allowable relative deviation in parts-per-billion.
        tolerance_ppb: u32,
    },
}

impl AcceleratorReductionPolicy {
    /// Code string.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::FixedOrderAscending => "fixed-order-ascending",
            Self::BoundedTolerance { .. } => "bounded-tolerance",
        }
    }
}

/// Numerical comparison between accelerator kernel and permanent CPU reference.
#[derive(Debug, Clone, PartialEq)]
pub struct NumericalEnvelopeReport {
    /// Maximum absolute pointwise difference: max |y_device - y_cpu|.
    pub max_abs_diff: f64,
    /// Maximum relative pointwise difference: max (|y_device - y_cpu| / |y_cpu|).
    pub max_rel_diff: f64,
    /// Declared acceptable relative error tolerance.
    pub tolerance: f64,
    /// Whether the numerical comparison passed within tolerance.
    pub passed: bool,
}

/// Observed cancellation/drain telemetry from a real device execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CancellationDrainReport {
    /// Whether cooperative cancellation was requested during execution.
    pub cancel_requested: bool,
    /// Number of batches completed cleanly.
    pub batches_completed: usize,
    /// Total batches scheduled.
    pub batches_total: usize,
    /// Number of batches still in flight or left undrained when execution exited.
    pub batches_in_flight_after_exit: usize,
}

impl CancellationDrainReport {
    /// True iff no work was left undrained (`batches_in_flight_after_exit == 0`),
    /// and when no cancellation occurred all scheduled batches completed.
    #[must_use]
    pub const fn drain_verified(&self) -> bool {
        if self.cancel_requested {
            self.batches_in_flight_after_exit == 0
        } else {
            self.batches_in_flight_after_exit == 0 && self.batches_completed == self.batches_total
        }
    }
}

/// Complete per-run accelerator execution and evidence receipt.
///
/// Only constructible from a real device execution via
/// [`AcceleratorRunReceipt::from_verified_device_run`]; simulated CPU runs must
/// return [`AcceleratorNotExecutedReceipt`] instead.
#[derive(Debug, Clone, PartialEq)]
pub struct AcceleratorRunReceipt {
    /// Unique run identifier.
    pub run_id: String,
    /// Kernel candidate identifier ("AK-02").
    pub candidate_id: String,
    /// Device metadata.
    pub device: AcceleratorDeviceIdentity,
    /// Compiler metadata.
    pub compiler: AcceleratorCompilerIdentity,
    /// Kernel source content hash.
    pub kernel_source_hash: String,
    /// Input matrix shape: (nrows, ncols, nnz).
    pub matrix_shape: (usize, usize, usize),
    /// Reduction policy.
    pub reduction_policy: AcceleratorReductionPolicy,
    /// Measured device kernel execution time in seconds.
    pub device_wall_s: f64,
    /// Measured permanent CPU reference execution time in seconds.
    pub cpu_wall_s: f64,
    /// Measured host-to-device and device-to-host transfer time in seconds.
    pub transfer_wall_s: f64,
    /// Numerical equivalence report.
    pub envelope: NumericalEnvelopeReport,
    /// Whether cancellation check at batch boundary completed cleanly.
    pub cancellation_drain_verified: bool,
}

impl AcceleratorRunReceipt {
    /// Construct a run receipt from an actual device execution compared against
    /// the permanent CPU reference output, computing `envelope.passed` and
    /// `cancellation_drain_verified` directly from measured outputs and drain telemetry.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn from_verified_device_run(
        run_id: impl Into<String>,
        candidate_id: impl Into<String>,
        device: AcceleratorDeviceIdentity,
        compiler: AcceleratorCompilerIdentity,
        kernel_source_hash: impl Into<String>,
        matrix_shape: (usize, usize, usize),
        reduction_policy: AcceleratorReductionPolicy,
        device_wall_s: f64,
        cpu_wall_s: f64,
        transfer_wall_s: f64,
        cpu_y: &[f64],
        device_y: &[f64],
        tolerance: f64,
        drain: CancellationDrainReport,
    ) -> Self {
        let mut max_abs = 0.0_f64;
        let mut max_rel = 0.0_f64;
        let len_match = cpu_y.len() == device_y.len();
        if len_match {
            for (&cy, &dy) in cpu_y.iter().zip(device_y.iter()) {
                let abs_diff = (dy - cy).abs();
                max_abs = f64::max(max_abs, abs_diff);
                if cy.abs() > 1e-15 {
                    max_rel = f64::max(max_rel, abs_diff / cy.abs());
                }
            }
        } else {
            max_abs = f64::INFINITY;
            max_rel = f64::INFINITY;
        }
        let passed = len_match
            && max_abs.is_finite()
            && max_rel.is_finite()
            && tolerance.is_finite()
            && tolerance >= 0.0
            && max_rel <= tolerance
            && max_abs <= tolerance;
        let cancellation_drain_verified = drain.drain_verified();
        Self {
            run_id: run_id.into(),
            candidate_id: candidate_id.into(),
            device,
            compiler,
            kernel_source_hash: kernel_source_hash.into(),
            matrix_shape,
            reduction_policy,
            device_wall_s,
            cpu_wall_s,
            transfer_wall_s,
            envelope: NumericalEnvelopeReport {
                max_abs_diff: max_abs,
                max_rel_diff: max_rel,
                tolerance,
                passed,
            },
            cancellation_drain_verified,
        }
    }

    /// Render receipt as canonical JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(2048);
        let _ = writeln!(out, "{{");
        let _ = writeln!(out, "  \"schema\": \"{ACCELERATOR_RUN_SCHEMA}\",");
        let _ = writeln!(out, "  \"run_id\": \"{}\",", escape_json(&self.run_id));
        let _ = writeln!(
            out,
            "  \"candidate_id\": \"{}\",",
            escape_json(&self.candidate_id)
        );
        let _ = writeln!(out, "  \"device\": {{");
        let _ = writeln!(
            out,
            "    \"vendor\": \"{}\",",
            escape_json(&self.device.vendor)
        );
        let _ = writeln!(
            out,
            "    \"architecture\": \"{}\",",
            escape_json(&self.device.architecture)
        );
        let _ = writeln!(
            out,
            "    \"model\": \"{}\",",
            escape_json(&self.device.model)
        );
        let _ = writeln!(
            out,
            "    \"device_id\": \"{}\",",
            escape_json(&self.device.device_id)
        );
        let _ = writeln!(out, "    \"memory_bytes\": {}", self.device.memory_bytes);
        let _ = writeln!(out, "  }},");
        let _ = writeln!(out, "  \"compiler\": {{");
        let _ = writeln!(
            out,
            "    \"compiler\": \"{}\",",
            escape_json(&self.compiler.compiler)
        );
        let _ = writeln!(
            out,
            "    \"target\": \"{}\",",
            escape_json(&self.compiler.target)
        );
        let _ = writeln!(
            out,
            "    \"flags\": \"{}\",",
            escape_json(&self.compiler.flags)
        );
        let _ = writeln!(
            out,
            "    \"build_id\": \"{}\"",
            escape_json(&self.compiler.build_id)
        );
        let _ = writeln!(out, "  }},");
        let _ = writeln!(
            out,
            "  \"kernel_source_hash\": \"{}\",",
            escape_json(&self.kernel_source_hash)
        );
        let _ = writeln!(
            out,
            "  \"matrix_shape\": [{}, {}, {}],",
            self.matrix_shape.0, self.matrix_shape.1, self.matrix_shape.2
        );
        let _ = writeln!(
            out,
            "  \"reduction_policy\": \"{}\",",
            self.reduction_policy.code()
        );
        let _ = writeln!(out, "  \"timings\": {{");
        let _ = writeln!(out, "    \"device_wall_s\": {:.8},", self.device_wall_s);
        let _ = writeln!(out, "    \"cpu_wall_s\": {:.8},", self.cpu_wall_s);
        let _ = writeln!(out, "    \"transfer_wall_s\": {:.8}", self.transfer_wall_s);
        let _ = writeln!(out, "  }},");
        let _ = writeln!(out, "  \"envelope\": {{");
        let _ = writeln!(
            out,
            "    \"max_abs_diff\": {:.2e},",
            self.envelope.max_abs_diff
        );
        let _ = writeln!(
            out,
            "    \"max_rel_diff\": {:.2e},",
            self.envelope.max_rel_diff
        );
        let _ = writeln!(out, "    \"tolerance\": {:.2e},", self.envelope.tolerance);
        let _ = writeln!(out, "    \"passed\": {}", self.envelope.passed);
        let _ = writeln!(out, "  }},");
        let _ = writeln!(
            out,
            "  \"cancellation_drain_verified\": {},",
            self.cancellation_drain_verified
        );
        let _ = writeln!(out, "  \"authority\": \"{ACCELERATOR_RUN_AUTHORITY}\",");
        let _ = writeln!(out, "  \"no_claim\": \"{ACCELERATOR_RUN_NO_CLAIM}\"");
        let _ = writeln!(out, "}}");
        out
    }
}

/// Canonical Path B refusal / not-executed receipt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcceleratorNotExecutedReceipt {
    /// Decision ID that authorized the refusal.
    pub refusal_decision_id: String,
    /// Reason for non-execution.
    pub reason: String,
}

impl AcceleratorNotExecutedReceipt {
    /// Render refusal receipt as canonical JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push_str("{\n");
        out.push_str("  \"schema\": \"frankensim.sparse.accelerator-not-executed.v1\",\n");
        let _ = writeln!(
            out,
            "  \"refusal_decision_id\": \"{}\",",
            escape_json(&self.refusal_decision_id)
        );
        let _ = writeln!(out, "  \"reason\": \"{}\",", escape_json(&self.reason));
        out.push_str("  \"authority\": \"path-b-canonical-accelerator-refusal\",\n");
        out.push_str("  \"no_claim\": \"no accelerator kernel was compiled or executed; permanent CPU reference is active\"\n");
        out.push_str("}\n");
        out
    }
}

/// Attempt to execute SpMV via the accelerator pilot kernel.
///
/// No GPU/Metal/CUDA accelerator kernel is compiled or executed on this pure-Rust
/// CPU path, so this returns [`AcceleratorNotExecutedReceipt`] instead of
/// fabricating a device identity, transfer time, or drain certificate.
///
/// # Errors
/// Always returns `Err(AcceleratorNotExecutedReceipt)` until a real device
/// kernel is compiled and executed.
pub fn run_accelerator_spmv_pilot(
    _matrix: &Csr,
    _x: &[f64],
    run_id: &str,
) -> Result<(Vec<f64>, AcceleratorRunReceipt), AcceleratorNotExecutedReceipt> {
    Err(AcceleratorNotExecutedReceipt {
        refusal_decision_id: run_id.to_string(),
        reason: "no accelerator kernel was compiled or executed".to_string(),
    })
}

fn escape_json(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_device() -> AcceleratorDeviceIdentity {
        AcceleratorDeviceIdentity {
            vendor: "TestDeviceVendor".to_string(),
            architecture: "TestArch".to_string(),
            model: "TestDevice".to_string(),
            device_id: "dev_test_01".to_string(),
            memory_bytes: 1024 * 1024,
        }
    }

    fn sample_compiler() -> AcceleratorCompilerIdentity {
        AcceleratorCompilerIdentity {
            compiler: "test-fe".to_string(),
            target: "test-target".to_string(),
            flags: "-O2".to_string(),
            build_id: "bld_test_v1".to_string(),
        }
    }

    #[test]
    fn test_accelerator_spmv_pilot_refuses_when_no_device_kernel_exists() {
        let mut coo = crate::Coo::new(4, 4);
        coo.push(0, 0, 10.0);
        coo.push(0, 1, -2.0);
        coo.push(1, 1, 8.0);
        coo.push(2, 2, 6.0);
        coo.push(3, 3, 4.0);
        coo.push(3, 0, -1.0);
        let csr = coo.assemble();

        let x = vec![1.0, 2.0, 3.0, 4.0];
        let err = run_accelerator_spmv_pilot(&csr, &x, "test_pilot_spmv_01")
            .expect_err("simulated CPU path must refuse instead of fabricating a GPU receipt");

        assert_eq!(err.refusal_decision_id, "test_pilot_spmv_01");
        assert!(err.reason.contains("no accelerator kernel was compiled or executed"));
        let json = err.to_json();
        assert!(json.contains("frankensim.sparse.accelerator-not-executed.v1"));
        assert!(!json.contains("Apple M4 Max"));
    }

    #[test]
    fn test_cancellation_drain_flag_turns_off_when_cancelled_job_leaves_work() {
        let cpu_y = vec![6.0, 16.0, 18.0, 15.0];
        // Good input: cancelled job drained all in-flight batches cleanly -> true
        let clean = AcceleratorRunReceipt::from_verified_device_run(
            "run_clean_drain",
            "AK-02",
            sample_device(),
            sample_compiler(),
            "hash_clean",
            (4, 4, 6),
            AcceleratorReductionPolicy::FixedOrderAscending,
            0.001,
            0.002,
            0.0001,
            &cpu_y,
            &cpu_y,
            1e-12,
            CancellationDrainReport {
                cancel_requested: true,
                batches_completed: 2,
                batches_total: 4,
                batches_in_flight_after_exit: 0,
            },
        );
        assert!(clean.cancellation_drain_verified);
        assert!(clean.envelope.passed);
        eprintln!(
            "field=cancellation_drain_verified input=cancelled_drained computed=in_flight:0 bound=0 result={}",
            clean.cancellation_drain_verified
        );

        // Broken input: cancelled job left 2 batches undrained -> false
        let leaked = AcceleratorRunReceipt::from_verified_device_run(
            "run_leaked_drain",
            "AK-02",
            sample_device(),
            sample_compiler(),
            "hash_leaked",
            (4, 4, 6),
            AcceleratorReductionPolicy::FixedOrderAscending,
            0.001,
            0.002,
            0.0001,
            &cpu_y,
            &cpu_y,
            1e-12,
            CancellationDrainReport {
                cancel_requested: true,
                batches_completed: 2,
                batches_total: 4,
                batches_in_flight_after_exit: 2,
            },
        );
        assert!(!leaked.cancellation_drain_verified);
        eprintln!(
            "field=cancellation_drain_verified input=cancelled_leaves_work computed=in_flight:2 bound=0 result={}",
            leaked.cancellation_drain_verified
        );
    }

    #[test]
    fn test_accelerator_not_executed_receipt() {
        let receipt = AcceleratorNotExecutedReceipt {
            refusal_decision_id: "dec_refusal_01".to_string(),
            reason: "falsifier triggered: unaccelerated phases dominate".to_string(),
        };
        let json = receipt.to_json();
        assert!(json.contains("frankensim.sparse.accelerator-not-executed.v1"));
        assert!(json.contains("dec_refusal_01"));
    }
}
