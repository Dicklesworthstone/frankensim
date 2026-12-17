//! Tangent rigidity, dual self-stress, whitened normal-operator spectral health,
//! second-order rigidity / validated finite continuation, `SingularityMarginMonitor`
//! (consuming L1 `fs-spectral`), and exact Bennett 4R / Bricard 6R / collinear-toggle
//! G1 oracles (`frankensim-ext-kinematics-tangent-rigidity-e2iz`, `e1.tangent_rigidity`).
//!
//! **Honesty boundaries (normative):**
//! - Infinitesimal mobility (`ker J`) is NEVER equated to finite mobility without a
//!   second-order rigidity test and validated finite continuation.
//! - Neither `ker J` nor `ker J^T` is labeled `H^1` (`h1_cohomology_claimed = false`).
//! - A bare `sigma_{m+1}(J)` is ambiguous for wide rectangular Jacobians: spectral
//!   health is defined on the declared positive metrics `G > 0`, `W > 0`, forming
//!   `J_tilde = W^{1/2} J G^{-1/2}` and the symmetric PSD normal operators
//!   `N_V = J_tilde^T J_tilde` (domain) and `N_C = J_tilde J_tilde^T` (dual self-stress).
//! - Near-singular eigenvalues inside `[zero_band_lower, zero_band_upper]` return
//!   `RankDisposition::Unknown` with the trigger interval and an `Estimated` fallback.

use core::fmt::Write as _;

use fs_evidence::Color;
use fs_ga::{Se3, So3, So3Tangent, Twist, Vec3};
use fs_ivl::Interval;
use crate::det;
use fs_spectral::service::{DenseSymOp, EigenBackend, EigenQuery, EigenService};
use fs_spectral::{GapHealthMonitor, Health, propagate, symmetric_eigenvalues};

use crate::graph::{BodyNode, ConfigurationConstraintGraph};
use crate::joints::{JointKind, JointSpec, se3_from_planar};
use crate::{KinematicsError, KinematicsFrameSpec, Se2Pose, matrix_rank_and_pivots};

/// Frozen schema version for serialized [`SpectralHealthConvention`] metadata.
pub const SPECTRAL_CONVENTION_SCHEMA_V1: &str = "fs-kinematics.spectral-health-convention.v1";

/// Maximum whitened operator dimension admitted by dense rigidity diagnostics.
pub const MAX_RIGIDITY_DIM: usize = 256;

/// Serialized spectral-health convention recording ordering, weighting, scaling,
/// gauge handling, null-padding, and the explicit near-singular `Unknown` band.
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralHealthConvention {
    /// Frozen schema version string.
    pub schema_version: String,
    /// Eigenvalue ordering (`"ascending"`, i.e., `lambda_0 <= lambda_1 <= ...`).
    pub eigenvalue_ordering: String,
    /// Singular-value relation (`"lambda_eq_sigma_squared"`).
    pub operator_relation: String,
    /// Domain metric description (`"diagonal_positive_G"`).
    pub domain_weighting: String,
    /// Constraint metric description (`"diagonal_positive_W"`).
    pub constraint_weighting: String,
    /// Characteristic length `L_char > 0` in the graph's declared length unit.
    pub characteristic_length: f64,
    /// Gauge-mode policy (`"grounded_removed_free_components_tracked"`).
    pub gauge_policy: String,
    /// Null-padding / margin indexing rule (`"m_kernel_modes_margin_at_lambda_m"`).
    pub null_padding_policy: String,
    /// Upper bound below which an eigenvalue interval `[lo, hi]` (`hi < zero_band_lower`)
    /// is certified zero (kernel mode).
    pub zero_band_lower: f64,
    /// Lower bound above which an eigenvalue interval `[lo, hi]` (`lo > zero_band_upper`)
    /// is certified strictly positive (non-kernel mode). Any eigenvalue interval intersecting
    /// `[zero_band_lower, zero_band_upper]` triggers `RankDisposition::Unknown`!
    pub zero_band_upper: f64,
}

impl SpectralHealthConvention {
    /// Construct a validated default convention for characteristic length `characteristic_length`.
    pub fn new(
        characteristic_length: f64,
        zero_band_lower: f64,
        zero_band_upper: f64,
    ) -> Result<Self, KinematicsError> {
        if !characteristic_length.is_finite()
            || characteristic_length <= 0.0
            || !zero_band_lower.is_finite()
            || zero_band_lower <= 0.0
            || !zero_band_upper.is_finite()
            || zero_band_upper <= zero_band_lower
        {
            return Err(KinematicsError::InvalidInput(
                "invalid SpectralHealthConvention scaling or Unknown band",
            ));
        }
        Ok(Self {
            schema_version: SPECTRAL_CONVENTION_SCHEMA_V1.to_string(),
            eigenvalue_ordering: "ascending".to_string(),
            operator_relation: "lambda_eq_sigma_squared".to_string(),
            domain_weighting: "diagonal_positive_G".to_string(),
            constraint_weighting: "diagonal_positive_W".to_string(),
            characteristic_length,
            gauge_policy: "grounded_removed_free_components_tracked".to_string(),
            null_padding_policy: "m_kernel_modes_margin_at_lambda_m".to_string(),
            zero_band_lower,
            zero_band_upper,
        })
    }

    /// Standard convention with `zero_band = [1e-10, 1e-6]` around the singular boundary.
    pub fn standard(characteristic_length: f64) -> Result<Self, KinematicsError> {
        Self::new(characteristic_length, 1.0e-10, 1.0e-6)
    }

    /// Validate all fields before serialization or evaluation.
    pub fn validate(&self) -> Result<(), KinematicsError> {
        if self.schema_version != SPECTRAL_CONVENTION_SCHEMA_V1
            || self.eigenvalue_ordering != "ascending"
            || self.operator_relation != "lambda_eq_sigma_squared"
            || self.domain_weighting.trim().is_empty()
            || self.constraint_weighting.trim().is_empty()
            || self.gauge_policy.trim().is_empty()
            || self.null_padding_policy.trim().is_empty()
            || !self.characteristic_length.is_finite()
            || self.characteristic_length <= 0.0
            || !self.zero_band_lower.is_finite()
            || self.zero_band_lower <= 0.0
            || !self.zero_band_upper.is_finite()
            || self.zero_band_upper <= self.zero_band_lower
        {
            return Err(KinematicsError::InvalidInput(
                "malformed SpectralHealthConvention",
            ));
        }
        Ok(())
    }

    /// Serialize canonically with bit-exact IEEE-754 hex floats for lossless round-trip.
    pub fn to_canonical_string(&self) -> Result<String, KinematicsError> {
        self.validate()?;
        let mut out = String::with_capacity(384);
        let _ = writeln!(&mut out, "schema_version={}", self.schema_version);
        let _ = writeln!(&mut out, "eigenvalue_ordering={}", self.eigenvalue_ordering);
        let _ = writeln!(&mut out, "operator_relation={}", self.operator_relation);
        let _ = writeln!(&mut out, "domain_weighting={}", self.domain_weighting);
        let _ = writeln!(&mut out, "constraint_weighting={}", self.constraint_weighting);
        let _ = writeln!(
            &mut out,
            "characteristic_length_bits={:016x}",
            self.characteristic_length.to_bits()
        );
        let _ = writeln!(&mut out, "gauge_policy={}", self.gauge_policy);
        let _ = writeln!(&mut out, "null_padding_policy={}", self.null_padding_policy);
        let _ = writeln!(
            &mut out,
            "zero_band_lower_bits={:016x}",
            self.zero_band_lower.to_bits()
        );
        let _ = writeln!(
            &mut out,
            "zero_band_upper_bits={:016x}",
            self.zero_band_upper.to_bits()
        );
        Ok(out)
    }

    /// Parse and validate a canonical convention string, refusing malformed or unknown schemas.
    pub fn from_canonical_string(text: &str) -> Result<Self, KinematicsError> {
        let mut map = std::collections::BTreeMap::<&str, &str>::new();
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Some((k, v)) = trimmed.split_once('=') else {
                return Err(KinematicsError::InvalidInput(
                    "malformed line in SpectralHealthConvention",
                ));
            };
            if map.insert(k.trim(), v.trim()).is_some() {
                return Err(KinematicsError::InvalidInput(
                    "duplicate key in SpectralHealthConvention",
                ));
            }
        }
        let get = |k: &str| -> Result<&str, KinematicsError> {
            map.get(k)
                .copied()
                .ok_or(KinematicsError::InvalidInput("missing key in SpectralHealthConvention"))
        };
        let parse_bits = |k: &str| -> Result<f64, KinematicsError> {
            let s = get(k)?;
            let bits = u64::from_str_radix(s, 16)
                .map_err(|_| KinematicsError::InvalidInput("invalid hex f64 bits in convention"))?;
            Ok(f64::from_bits(bits))
        };
        if map.len() != 10 {
            return Err(KinematicsError::InvalidInput(
                "unexpected extra keys in SpectralHealthConvention",
            ));
        }
        let conv = Self {
            schema_version: get("schema_version")?.to_string(),
            eigenvalue_ordering: get("eigenvalue_ordering")?.to_string(),
            operator_relation: get("operator_relation")?.to_string(),
            domain_weighting: get("domain_weighting")?.to_string(),
            constraint_weighting: get("constraint_weighting")?.to_string(),
            characteristic_length: parse_bits("characteristic_length_bits")?,
            gauge_policy: get("gauge_policy")?.to_string(),
            null_padding_policy: get("null_padding_policy")?.to_string(),
            zero_band_lower: parse_bits("zero_band_lower_bits")?,
            zero_band_upper: parse_bits("zero_band_upper_bits")?,
        };
        conv.validate()?;
        Ok(conv)
    }
}

/// Positive diagonal domain (`G > 0`) and constraint (`W > 0`) whitening metrics defining
/// the dimensionless whitened Jacobian `J_tilde = W^{1/2} J G^{-1/2}`.
#[derive(Debug, Clone, PartialEq)]
pub struct WhiteningMetrics {
    /// Positive diagonal domain weights `G_ii > 0` (`len == ambient_dof`).
    pub g_diag: Vec<f64>,
    /// Positive diagonal constraint weights `W_rr > 0` (`len == total_constraints`).
    pub w_diag: Vec<f64>,
}

impl WhiteningMetrics {
    /// Validate strict positivity, finiteness, and exact dimensions.
    pub fn validate(&self, n_v: usize, n_c: usize) -> Result<(), KinematicsError> {
        if self.g_diag.len() != n_v || self.w_diag.len() != n_c {
            return Err(KinematicsError::InvalidInput(
                "WhiteningMetrics dimension mismatch",
            ));
        }
        if self.g_diag.iter().any(|&v| !v.is_finite() || v <= 0.0)
            || self.w_diag.iter().any(|&v| !v.is_finite() || v <= 0.0)
        {
            return Err(KinematicsError::InvalidInput(
                "WhiteningMetrics requires strictly positive finite diagonal weights",
            ));
        }
        Ok(())
    }

    /// Construct dimensionally invariant diagonal metrics from characteristic length `l_char > 0`
    /// and per-row length exponents (`0 -> 1`, `1 -> 1/L^2`, `2 -> 1/L^4`, and domain twists
    /// `[wx, wy, wz, vx, vy, vz]` weighted `[1, 1, 1, 1/L^2, 1/L^2, 1/L^2]`).
    pub fn from_characteristic_length(
        mobile_bodies: usize,
        row_length_exponents: &[u8],
        l_char: f64,
    ) -> Result<Self, KinematicsError> {
        if !l_char.is_finite() || l_char <= 0.0 {
            return Err(KinematicsError::InvalidInput(
                "characteristic length must be finite positive",
            ));
        }
        let inv_l2 = 1.0 / (l_char * l_char);
        let inv_l4 = inv_l2 * inv_l2;
        let mut g_diag = Vec::with_capacity(6 * mobile_bodies);
        for _ in 0..mobile_bodies {
            g_diag.extend_from_slice(&[1.0, 1.0, 1.0, inv_l2, inv_l2, inv_l2]);
        }
        let mut w_diag = Vec::with_capacity(row_length_exponents.len());
        for &exp in row_length_exponents {
            let w = match exp {
                0 => 1.0,
                1 => inv_l2,
                2 => inv_l4,
                _ => {
                    return Err(KinematicsError::InvalidInput(
                        "unsupported constraint row length exponent",
                    ));
                }
            };
            w_diag.push(w);
        }
        Ok(Self { g_diag, w_diag })
    }
}

/// One ascending eigenvalue of a symmetric PSD normal operator (`N_V` or `N_C`) carrying a
/// verified outward-rounded Weyl residual interval and overlapping cluster multiplicity count.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EigenEnclosure {
    /// 0-based ascending eigenvalue index.
    pub index: usize,
    /// Point Ritz value `lambda_i >= 0`.
    pub value: f64,
    /// Verified outward-rounded Weyl enclosure `[lo, hi]` containing at least one true eigenvalue.
    pub interval: Interval,
    /// Operator eigenpair residual norm `||N v_i - lambda_i v_i||_2`.
    pub residual_norm: f64,
    /// Count of eigenvalue intervals overlapping this enclosure (cluster multiplicity indicator).
    pub cluster_multiplicity: usize,
}

/// Honest disposition for certified mobility or self-stress dimension:
/// separates well-gapped certified counts from near-singular `Unknown` bands!
#[derive(Debug, Clone, PartialEq)]
pub enum RankDisposition {
    /// Clean spectral separation: all kernel eigenvalues satisfy `hi < zero_band_lower`
    /// and all non-kernel eigenvalues satisfy `lo > zero_band_upper`.
    Certified {
        /// Certified kernel multiplicity (`m` or `s`).
        dimension: usize,
    },
    /// Near-singular band: at least one eigenvalue interval intersects
    /// `[zero_band_lower, zero_band_upper]`. That band IS the engineering signal;
    /// `estimated_fallback` provides the uncertified numerical midpoint count.
    Unknown {
        /// Guaranteed lower bound on kernel dimension (modes strictly below `zero_band_lower`).
        lower_bound: usize,
        /// Guaranteed upper bound on kernel dimension (modes not strictly above `zero_band_upper`).
        upper_bound: usize,
        /// Uncertified numerical `Estimated` fallback count (midpoint geometric-mean threshold).
        estimated_fallback: usize,
        /// First eigenvalue interval that intersected the near-singular band.
        trigger_interval: (f64, f64),
        /// Human/machine-readable trigger diagnostic.
        trigger_reason: String,
    },
}

impl RankDisposition {
    /// Returns `Some(dim)` only when `Certified`; returns `None` on `Unknown`.
    #[must_use]
    pub const fn certified_dim(&self) -> Option<usize> {
        match *self {
            Self::Certified { dimension } => Some(dimension),
            Self::Unknown { .. } => None,
        }
    }

    /// Returns the certified dimension if certified, else the `Estimated` fallback count.
    #[must_use]
    pub const fn nominal_dim(&self) -> usize {
        match *self {
            Self::Certified { dimension } => dimension,
            Self::Unknown {
                estimated_fallback, ..
            } => estimated_fallback,
        }
    }
}

/// Complete tangent rigidity, dual self-stress, Maxwell–Calladine index, and whitened
/// spectral-health report at a configuration `q`.
#[derive(Debug, Clone, PartialEq)]
pub struct TangentRigidityReport {
    /// Stable BLAKE3 hex configuration identity.
    pub configuration_id: String,
    /// Serialized convention governing ordering, whitening, gauge, and `Unknown` band.
    pub convention: SpectralHealthConvention,
    /// Mobile body count.
    pub mobile_bodies: usize,
    /// Ambient mobile tangent dimension `n_V = 6 * mobile_bodies`.
    pub ambient_dof: usize,
    /// Total scalar bilateral constraints `n_C`.
    pub total_constraints: usize,
    /// Unconstrained rigid-body gauge dimension (`6 * free_ungrounded_components`, `0` if grounded).
    pub gauge: usize,
    /// Basis vectors of `ker J(q)` in physical body-twist coordinates (length `m_total`).
    pub ker_j: Vec<Vec<f64>>,
    /// Basis vectors of `ker J(q)^T` in dual constraint-multiplier coordinates (length `s`).
    pub ker_jt: Vec<Vec<f64>>,
    /// Cokernel / self-stress multiplicity `s = dim ker J^T`.
    pub cokernel: usize,
    /// Maxwell–Calladine index `m_total - s` (must equal `n_V - n_C` identically!).
    pub index: isize,
    /// Maxwell–Calladine identity residual `(m_total - s) - (n_V - n_C)` (`0` when exact).
    pub maxwell_calladine_residual: isize,
    /// Naive Grübler–Kutzbach count `n_V - n_C` (for falsifier comparison only).
    pub grubler_kutzbach_count: isize,
    /// Certified vs `Unknown` disposition for infinitesimal mobility `m_total`.
    pub mobility_disposition: RankDisposition,
    /// Certified vs `Unknown` disposition for self-stress dimension `s`.
    pub self_stress_disposition: RankDisposition,
    /// Full ascending spectrum of whitened domain normal operator `N_V = J_tilde^T J_tilde`.
    pub domain_normal_spectrum: Vec<EigenEnclosure>,
    /// Full ascending spectrum of whitened dual normal operator `N_C = J_tilde J_tilde^T`.
    pub constraint_normal_spectrum: Vec<EigenEnclosure>,
    /// Health margin `lambda_{m+1}(N_V)` (0-indexed `lambda[m]`) ONLY when mobility is certified
    /// and `m < n_V`; `None` on `Unknown` or full-nullity.
    pub health_margin_lambda: Option<EigenEnclosure>,
    /// Corresponding whitened singular-value lower/upper enclosure `sigma_{m+1} = sqrt(lambda_{m+1})`.
    pub health_margin_sigma: Option<Interval>,
    /// Dual self-stress separation margin `lambda_{s+1}(N_C)` when self-stress is certified and `s < n_C`.
    pub dual_margin_lambda: Option<EigenEnclosure>,
    /// Independent QR/MGS rank of `J_tilde` (falsifier cross-check).
    pub independent_qr_rank: usize,
    /// Independent `fs_spectral::symmetric_eigenvalues` max discrepancy vs Jacobi decomposition.
    pub fs_spectral_crosscheck_max_diff: f64,
    /// Extremal eigenvalue discrepancy vs `fs_spectral::service::EigenService` (Lanczos L1 service).
    pub fs_spectral_service_max_diff: Option<f64>,
    /// Always `false`: neither `ker J` nor `ker J^T` is labeled `H^1` without a duality theorem.
    pub h1_cohomology_claimed: bool,
    /// Always `false`: first-order tangent analysis NEVER certifies finite mobility on its own.
    pub finite_mobility_certified: bool,
}

/// Second-order mobility verdict separating finite mechanisms from second-order rigid toggles!
#[derive(Debug, Clone, PartialEq)]
pub enum SecondOrderStatus {
    /// Second-order obstruction nonzero (`omega^T D^2 C(q)[v, v] != 0`): the infinitesimal flex
    /// is OBSTRUCTED at second order — NO finite flex exists along this direction!
    SecondOrderRigid {
        /// Maximum obstruction magnitude `|omega^T D^2 C(q)[v, v]|`.
        max_obstruction_magnitude: f64,
        /// Self-stress mode index witnessing the obstruction.
        witness_self_stress_index: usize,
    },
    /// Zero second-order obstruction AND validated finite predictor-corrector continuation on
    /// `SE(3)` witnessed a genuine finite curve `q(s)` with small constraint residual!
    FiniteFlexWitnessed {
        /// Verified finite arc length stepped in `SE(3)` [rad/unit].
        verified_arc_length: f64,
        /// Maximum constraint residual `||C(q(s))||_2` along the validated continuation steps.
        max_continuation_residual: f64,
        /// Number of validated finite continuation steps completed.
        continuation_steps: usize,
    },
    /// Inconclusive (zero/tiny obstruction or continuation did not converge cleanly).
    UnknownSecondOrder {
        /// Diagnostic reason.
        reason: &'static str,
    },
}

/// Second-order rigidity & validated finite continuation report for an infinitesimal flex mode.
#[derive(Debug, Clone, PartialEq)]
pub struct SecondOrderMobilityReport {
    /// Configuration identity audited.
    pub configuration_id: String,
    /// Index of the audited `ker J` mode.
    pub flex_mode_index: usize,
    /// Per-self-stress second-order quadratic form values `omega_k^T D^2 C(q)[v, v]`.
    pub self_stress_obstructions: Vec<f64>,
    /// Richardson step-halving discrepancy estimating numerical accuracy of `D^2 C[v, v]`.
    pub richardson_error_estimate: f64,
    /// Terminal honest classification (`SecondOrderRigid`, `FiniteFlexWitnessed`, or `UnknownSecondOrder`).
    pub status: SecondOrderStatus,
}

/// Hysteresis-guarded monitor tracking `lambda_{m+1}(N_V)` along a continuation family
/// using L1 `fs-spectral::GapHealthMonitor` and `fs-spectral::propagate`.
#[derive(Debug, Clone)]
pub struct SingularityMarginMonitor {
    expected_certified_mobility: usize,
    gap_monitor: GapHealthMonitor,
    degrade_below_lambda: f64,
    restore_above_lambda: f64,
}

/// One step verdict emitted by [`SingularityMarginMonitor::observe`].
#[derive(Debug, Clone, PartialEq)]
pub struct SingularityMonitorReading {
    /// Health state (`Healthy` or `Degraded`).
    pub health: Health,
    /// Propagated downstream `fs_evidence::Color` (demoted on degraded/unknown/shift, never promoted!).
    pub propagated_color: Color,
    /// True iff observed mobility changed from `expected_certified_mobility` or became `Unknown`
    /// (explicitly refuses to silently track "smallest nonzero eigenvalue"!).
    pub nullity_shift_or_unknown: bool,
    /// Tracked margin `lambda_{m+1}(N_V)` lower bound when certified and unshifted.
    pub margin_lambda_lower: Option<f64>,
    /// Machine-readable diagnostic note.
    pub note: String,
}

impl SingularityMarginMonitor {
    /// Construct a hysteresis monitor for fixed certified mobility `expected_certified_mobility`
    /// and margin thresholds `0 < degrade_below_lambda <= restore_above_lambda`.
    pub fn new(
        expected_certified_mobility: usize,
        degrade_below_lambda: f64,
        restore_above_lambda: f64,
    ) -> Result<Self, KinematicsError> {
        if !degrade_below_lambda.is_finite()
            || degrade_below_lambda <= 0.0
            || !restore_above_lambda.is_finite()
            || restore_above_lambda < degrade_below_lambda
        {
            return Err(KinematicsError::InvalidInput(
                "invalid SingularityMarginMonitor hysteresis thresholds",
            ));
        }
        // Normalize ratio in [0, 1] via ratio = lambda / (lambda + restore_above_lambda):
        let r_deg = degrade_below_lambda / (degrade_below_lambda + restore_above_lambda);
        let r_res = 0.5;
        Ok(Self {
            expected_certified_mobility,
            gap_monitor: GapHealthMonitor::new(r_deg, r_res),
            degrade_below_lambda,
            restore_above_lambda,
        })
    }

    /// Observe a [`TangentRigidityReport`] and propagate spectral health into `input_color`.
    /// Never promotes `input_color`; always demotes on degraded margin, `Unknown` rank, or
    /// nullity shift!
    pub fn observe(
        &mut self,
        report: &TangentRigidityReport,
        input_color: Color,
    ) -> SingularityMonitorReading {
        match &report.mobility_disposition {
            RankDisposition::Unknown {
                trigger_interval,
                trigger_reason,
                ..
            } => {
                let h = self.gap_monitor.update(0.0);
                SingularityMonitorReading {
                    health: h,
                    propagated_color: propagate(input_color, Health::Degraded),
                    nullity_shift_or_unknown: true,
                    margin_lambda_lower: None,
                    note: format!(
                        "UNKNOWN_RANK_BAND: {trigger_reason} interval=[{:e}, {:e}]",
                        trigger_interval.0, trigger_interval.1
                    ),
                }
            }
            RankDisposition::Certified { dimension } => {
                if *dimension != self.expected_certified_mobility {
                    let h = self.gap_monitor.update(0.0);
                    return SingularityMonitorReading {
                        health: h,
                        propagated_color: propagate(input_color, Health::Degraded),
                        nullity_shift_or_unknown: true,
                        margin_lambda_lower: None,
                        note: format!(
                            "NULLITY_SHIFT_DETECTED: expected m={} observed m={}",
                            self.expected_certified_mobility, dimension
                        ),
                    };
                }
                let Some(margin) = report.health_margin_lambda else {
                    let h = self.gap_monitor.update(0.0);
                    return SingularityMonitorReading {
                        health: h,
                        propagated_color: propagate(input_color, Health::Degraded),
                        nullity_shift_or_unknown: true,
                        margin_lambda_lower: None,
                        note: "NO_NONKERNEL_MARGIN_AVAILABLE".to_string(),
                    };
                };
                let lam_lo = margin.interval.lo().max(0.0);
                let ratio = lam_lo / (lam_lo + self.restore_above_lambda);
                let h = self.gap_monitor.update(ratio);
                let color = propagate(input_color, h);
                let note = if h == Health::Healthy {
                    format!(
                        "HEALTHY: lambda_{}>={:e} (thresholds [{:e}, {:e}])",
                        self.expected_certified_mobility + 1,
                        lam_lo,
                        self.degrade_below_lambda,
                        self.restore_above_lambda
                    )
                } else {
                    format!(
                        "DEGRADED: lambda_{}={:e} below hysteresis threshold",
                        self.expected_certified_mobility + 1,
                        lam_lo
                    )
                };
                SingularityMonitorReading {
                    health: h,
                    propagated_color: color,
                    nullity_shift_or_unknown: false,
                    margin_lambda_lower: Some(lam_lo),
                    note,
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dense Symmetric Jacobi Eigendecomposition with Verified Weyl Residual Bounds
// ---------------------------------------------------------------------------

/// Compute ascending eigenvalues and orthonormal eigenvectors of a small dense symmetric
/// `n x n` matrix `a` (row-major), returning `(eigenvalues, eigenvectors_as_vecs)` and
/// certified outward-rounded Weyl intervals `[max(0, lo), hi]` for PSD normal operators.
fn symmetric_jacobi_eigh_psd(
    a_row_major: &[f64],
    n: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(Vec<EigenEnclosure>, Vec<Vec<f64>>), KinematicsError> {
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if n > MAX_RIGIDITY_DIM {
        return Err(KinematicsError::BoundExceeded {
            what: "rigidity_operator_dim",
            offered: n,
            limit: MAX_RIGIDITY_DIM,
        });
    }
    let mut m = a_row_major.to_vec();
    // Symmetrize exactly to guard floating asymmetry <= 1e-15:
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (m[i * n + j] + m[j * n + i]);
            m[i * n + j] = avg;
            m[j * n + i] = avg;
        }
    }
    let sym_orig = m.clone();

    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let frob_scale = {
        let mut s = 0.0_f64;
        for &val in &sym_orig {
            s = s.max(val.abs());
        }
        s.max(1.0)
    };

    for _sweep in 0..120 {
        if cancelled() {
            return Err(KinematicsError::Cancelled);
        }
        let mut off_max = 0.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                off_max = off_max.max(m[i * n + j].abs());
            }
        }
        if off_max <= 1.0e-15 * frob_scale {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = m[p * n + q];
                if apq.abs() <= 1.0e-16 * frob_scale {
                    continue;
                }
                let app = m[p * n + p];
                let aqq = m[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + det::sqrt(1.0 + tau * tau))
                } else {
                    -1.0 / (-tau + det::sqrt(1.0 + tau * tau))
                };
                let c = 1.0 / det::sqrt(1.0 + t * t);
                let s = t * c;

                m[p * n + p] = app - t * apq;
                m[q * n + q] = aqq + t * apq;
                m[p * n + q] = 0.0;
                m[q * n + p] = 0.0;

                for k in 0..n {
                    if k == p || k == q {
                        continue;
                    }
                    let mkp = m[k * n + p];
                    let mkq = m[k * n + q];
                    let nkp = c * mkp - s * mkq;
                    let nkq = s * mkp + c * mkq;
                    m[k * n + p] = nkp;
                    m[p * n + k] = nkp;
                    m[k * n + q] = nkq;
                    m[q * n + k] = nkq;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }

    // Collect and sort ascending deterministically:
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        m[i * n + i]
            .partial_cmp(&m[j * n + j])
            .unwrap_or(core::cmp::Ordering::Equal)
            .then_with(|| i.cmp(&j))
    });

    let mut vecs = Vec::with_capacity(n);
    let mut raw_enc = Vec::with_capacity(n);
    // Conservative floating roundoff padding for residual evaluation:
    let eps_pad = (n as f64) * 4.0 * f64::EPSILON * frob_scale;

    for (idx, &col) in order.iter().enumerate() {
        let mut ev = vec![0.0_f64; n];
        let mut norm_sq = 0.0_f64;
        for r in 0..n {
            let val = v[r * n + col];
            ev[r] = val;
            norm_sq += val * val;
        }
        let inv_n = if norm_sq > 0.0 { 1.0 / det::sqrt(norm_sq) } else { 1.0 };
        for x in &mut ev {
            *x *= inv_n;
        }
        // Rayleigh quotient + direct operator residual ||N v - lambda v||_2:
        let mut nv = vec![0.0_f64; n];
        let mut rq = 0.0_f64;
        for r in 0..n {
            let mut acc = 0.0_f64;
            for c in 0..n {
                acc += sym_orig[r * n + c] * ev[c];
            }
            nv[r] = acc;
            rq += ev[r] * acc;
        }
        let lambda = rq.max(0.0);
        let mut res_sq = 0.0_f64;
        for r in 0..n {
            let d = nv[r] - lambda * ev[r];
            res_sq += d * d;
        }
        let res_norm = det::sqrt(res_sq);
        let radius = res_norm + eps_pad;
        let lo = det::next_down((lambda - radius).max(0.0)).max(0.0);
        let hi = det::next_up(lambda + radius);
        raw_enc.push(EigenEnclosure {
            index: idx,
            value: lambda,
            interval: Interval::new(lo, hi),
            residual_norm: res_norm,
            cluster_multiplicity: 1,
        });
        vecs.push(ev);
    }

    // Annotate overlapping cluster multiplicity counts:
    let intervals: Vec<Interval> = raw_enc.iter().map(|e| e.interval).collect();
    for enc in &mut raw_enc {
        let mut cnt = 0usize;
        for &other in &intervals {
            if enc.interval.lo() <= other.hi() && other.lo() <= enc.interval.hi() {
                cnt += 1;
            }
        }
        enc.cluster_multiplicity = cnt.max(1);
    }

    Ok((raw_enc, vecs))
}

fn classify_kernel_disposition(
    spectrum: &[EigenEnclosure],
    zero_band_lower: f64,
    zero_band_upper: f64,
    label: &str,
) -> RankDisposition {
    let mut strictly_zero = 0usize;
    let mut strictly_pos = 0usize;
    let mut first_trigger: Option<(usize, Interval)> = None;
    let geom_mid = det::sqrt(zero_band_lower * zero_band_upper);
    let mut estimated_fallback = 0usize;

    for enc in spectrum {
        if enc.value < geom_mid {
            estimated_fallback += 1;
        }
        if enc.interval.hi() < zero_band_lower {
            strictly_zero += 1;
        } else if enc.interval.lo() > zero_band_upper {
            strictly_pos += 1;
        } else if first_trigger.is_none() {
            first_trigger = Some((enc.index, enc.interval));
        }
    }

    if let Some((idx, ivl)) = first_trigger {
        let upper_bound = spectrum.len().saturating_sub(strictly_pos);
        RankDisposition::Unknown {
            lower_bound: strictly_zero,
            upper_bound,
            estimated_fallback,
            trigger_interval: (ivl.lo(), ivl.hi()),
            trigger_reason: format!(
                "{label}[{idx}] interval [{:e}, {:e}] intersects near-singular Unknown band [{:e}, {:e}]",
                ivl.lo(),
                ivl.hi(),
                zero_band_lower,
                zero_band_upper
            ),
        }
    } else {
        RankDisposition::Certified {
            dimension: strictly_zero,
        }
    }
}

/// Evaluate complete tangent rigidity, dual self-stress, Maxwell–Calladine index,
/// and whitened normal-operator spectral health (`N_V`, `N_C`) via L1 `fs-spectral`.
pub fn analyze_tangent_rigidity(
    graph: &ConfigurationConstraintGraph,
    convention: &SpectralHealthConvention,
    custom_metrics: Option<&WhiteningMetrics>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<TangentRigidityReport, KinematicsError> {
    convention.validate()?;
    let (config_id, mobile_ids, _residual, jac, row_exps, free_components) =
        graph.assemble_global_jacobian(cancelled)?;
    let n_v = 6 * mobile_ids.len();
    let n_c = row_exps.len();
    if n_v > MAX_RIGIDITY_DIM || n_c > MAX_RIGIDITY_DIM {
        return Err(KinematicsError::BoundExceeded {
            what: "rigidity_operator_dim",
            offered: n_v.max(n_c),
            limit: MAX_RIGIDITY_DIM,
        });
    }

    let metrics = match custom_metrics {
        Some(m) => {
            m.validate(n_v, n_c)?;
            m.clone()
        }
        None => WhiteningMetrics::from_characteristic_length(
            mobile_ids.len(),
            &row_exps,
            convention.characteristic_length,
        )?,
    };

    // Form whitened Jacobian J_tilde = W^{1/2} J G^{-1/2}:
    let w_sqrt: Vec<f64> = metrics.w_diag.iter().map(|&w| det::sqrt(w)).collect();
    let g_inv_sqrt: Vec<f64> = metrics
        .g_diag
        .iter()
        .map(|&g| 1.0 / det::sqrt(g))
        .collect();
    let mut j_tilde = vec![0.0_f64; n_c * n_v];
    for r in 0..n_c {
        let wr = w_sqrt[r];
        for c in 0..n_v {
            j_tilde[r * n_v + c] = wr * jac[r * n_v + c] * g_inv_sqrt[c];
        }
    }

    // Independent QR/MGS rank falsifier on J_tilde:
    let (qr_rank, _, _) = matrix_rank_and_pivots(&j_tilde, n_c, n_v, 1.0e-8);

    // Form symmetric PSD normal operators N_V = J_tilde^T J_tilde (n_v x n_v) and N_C = J_tilde J_tilde^T (n_c x n_c):
    let mut n_v_mat = vec![0.0_f64; n_v * n_v];
    for i in 0..n_v {
        for j in i..n_v {
            let mut sum = 0.0_f64;
            for r in 0..n_c {
                sum += j_tilde[r * n_v + i] * j_tilde[r * n_v + j];
            }
            n_v_mat[i * n_v + j] = sum;
            n_v_mat[j * n_v + i] = sum;
        }
    }
    let mut n_c_mat = vec![0.0_f64; n_c * n_c];
    for i in 0..n_c {
        for j in i..n_c {
            let mut sum = 0.0_f64;
            for c in 0..n_v {
                sum += j_tilde[i * n_v + c] * j_tilde[j * n_v + c];
            }
            n_c_mat[i * n_c + j] = sum;
            n_c_mat[j * n_c + i] = sum;
        }
    }

    let (spec_v, vecs_v) = symmetric_jacobi_eigh_psd(&n_v_mat, n_v, cancelled)?;
    let (spec_c, vecs_c) = symmetric_jacobi_eigh_psd(&n_c_mat, n_c, cancelled)?;

    // Cross-check full spectra via L1 fs_spectral::symmetric_eigenvalues:
    let mut spectral_diff = 0.0_f64;
    if n_v > 0 {
        let rows_v: Vec<Vec<f64>> = (0..n_v)
            .map(|i| n_v_mat[i * n_v..(i + 1) * n_v].to_vec())
            .collect();
        if let Ok(eigs_v) = symmetric_eigenvalues(&rows_v) {
            for (a, b) in spec_v.iter().zip(&eigs_v) {
                spectral_diff = spectral_diff.max((a.value - b.max(0.0)).abs());
            }
        }
    }
    if n_c > 0 {
        let rows_c: Vec<Vec<f64>> = (0..n_c)
            .map(|i| n_c_mat[i * n_c..(i + 1) * n_c].to_vec())
            .collect();
        if let Ok(eigs_c) = symmetric_eigenvalues(&rows_c) {
            for (a, b) in spec_c.iter().zip(&eigs_c) {
                spectral_diff = spectral_diff.max((a.value - b.max(0.0)).abs());
            }
        }
    }

    // Cross-check extremal largest eigenvalue via L1 fs_spectral::service::EigenService (Lanczos):
    let mut service_diff = None;
    if n_v >= 2 {
        if let Ok(op) = DenseSymOp::new(n_v, n_v_mat.clone()) {
            let query = EigenQuery {
                k: 1,
                largest: true,
                tol: 1.0e-8,
                steps_per_tick: n_v.min(32),
            };
            if let Ok(mut svc) = EigenService::new(EigenBackend::Lanczos, n_v, query) {
                for _ in 0..4 {
                    if cancelled() {
                        return Err(KinematicsError::Cancelled);
                    }
                    match svc.tick_cancellable(&op, &|| false) {
                        Ok(prog) => {
                            if let Some(top) = prog.pairs.last() {
                                let lam_max = spec_v.last().map_or(0.0, |e| e.value);
                                service_diff = Some((top.value() - lam_max).abs());
                            }
                            if prog.converged || prog.subspace_exhausted {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
            }
        }
    }

    let mob_disp = classify_kernel_disposition(
        &spec_v,
        convention.zero_band_lower,
        convention.zero_band_upper,
        "N_V",
    );
    let ss_disp = classify_kernel_disposition(
        &spec_c,
        convention.zero_band_lower,
        convention.zero_band_upper,
        "N_C",
    );

    let m_nom = mob_disp.nominal_dim();
    let s_nom = ss_disp.nominal_dim();

    // Map whitened kernel bases back to physical body twists (v = G^{-1/2} v_tilde)
    // and dual constraint multipliers (omega = W^{1/2} omega_tilde):
    let mut ker_j = Vec::with_capacity(m_nom);
    for v_tilde in vecs_v.iter().take(m_nom) {
        let mut phys: Vec<f64> = v_tilde
            .iter()
            .zip(&g_inv_sqrt)
            .map(|(&vi, &gi)| vi * gi)
            .collect();
        let norm = det::sqrt(phys.iter().map(|x| x * x).sum::<f64>());
        if norm > 0.0 {
            for x in &mut phys {
                *x /= norm;
            }
        }
        ker_j.push(phys);
    }

    let mut ker_jt = Vec::with_capacity(s_nom);
    for w_tilde in vecs_c.iter().take(s_nom) {
        let mut dual: Vec<f64> = w_tilde
            .iter()
            .zip(&w_sqrt)
            .map(|(&wi, &ws)| wi * ws)
            .collect();
        let norm = det::sqrt(dual.iter().map(|x| x * x).sum::<f64>());
        if norm > 0.0 {
            for x in &mut dual {
                *x /= norm;
            }
        }
        ker_jt.push(dual);
    }

    let health_margin_lambda = match mob_disp {
        RankDisposition::Certified { dimension } if dimension < spec_v.len() => {
            Some(spec_v[dimension])
        }
        _ => None,
    };
    let health_margin_sigma = health_margin_lambda.map(|enc| {
        let s_lo = det::next_down(det::sqrt(enc.interval.lo().max(0.0))).max(0.0);
        let s_hi = det::next_up(det::sqrt(enc.interval.hi().max(0.0)));
        Interval::new(s_lo, s_hi)
    });
    let dual_margin_lambda = match ss_disp {
        RankDisposition::Certified { dimension } if dimension < spec_c.len() => {
            Some(spec_c[dimension])
        }
        _ => None,
    };

    let index = (m_nom as isize) - (s_nom as isize);
    let gk = (n_v as isize) - (n_c as isize);

    Ok(TangentRigidityReport {
        configuration_id: config_id,
        convention: convention.clone(),
        mobile_bodies: mobile_ids.len(),
        ambient_dof: n_v,
        total_constraints: n_c,
        gauge: 6 * free_components,
        ker_j,
        ker_jt,
        cokernel: s_nom,
        index,
        maxwell_calladine_residual: index - gk,
        grubler_kutzbach_count: gk,
        mobility_disposition: mob_disp,
        self_stress_disposition: ss_disp,
        domain_normal_spectrum: spec_v,
        constraint_normal_spectrum: spec_c,
        health_margin_lambda,
        health_margin_sigma,
        dual_margin_lambda,
        independent_qr_rank: qr_rank,
        fs_spectral_crosscheck_max_diff: spectral_diff,
        fs_spectral_service_max_diff: service_diff,
        h1_cohomology_claimed: false,
        finite_mobility_certified: false,
    })
}

/// Perturb all mobile bodies of `graph` by body-twist vector `delta_xi` (canonical mobile-body order).
fn perturb_graph_bodies(
    graph: &ConfigurationConstraintGraph,
    mobile_ids: &[String],
    delta_xi: &[f64],
) -> Result<ConfigurationConstraintGraph, KinematicsError> {
    let mut out = graph.clone();
    let idx_by_id: std::collections::BTreeMap<&str, usize> = mobile_ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.as_str(), i))
        .collect();
    for b in &mut out.bodies {
        if let Some(&mi) = idx_by_id.get(b.id.trim()) {
            let base = mi * 6;
            let tw = Twist::new(
                Vec3::new(delta_xi[base], delta_xi[base + 1], delta_xi[base + 2]),
                Vec3::new(delta_xi[base + 3], delta_xi[base + 4], delta_xi[base + 5]),
            );
            b.pose = b.pose.body_plus(tw)?;
        }
    }
    Ok(out)
}

/// Solve minimum-norm least-squares correction `min ||dx||_2` s.t. `J dx = -r` via damped normal
/// equations `(J J^T + reg I) y = -r`, `dx = J^T y` (handles redundant constraints cleanly!).
fn damped_gauss_newton_step(
    jac: &[f64],
    res: &[f64],
    n_c: usize,
    n_v: usize,
    damping: f64,
) -> Result<Vec<f64>, KinematicsError> {
    // Solve (J^T J + damping I) dx = -J^T r:
    let mut a = vec![0.0_f64; n_v * n_v];
    let mut rhs = vec![0.0_f64; n_v];
    for i in 0..n_v {
        a[i * n_v + i] = damping;
        for r in 0..n_c {
            rhs[i] -= jac[r * n_v + i] * res[r];
            let jri = jac[r * n_v + i];
            for j in i..n_v {
                let prod = jri * jac[r * n_v + j];
                a[i * n_v + j] += prod;
                if j != i {
                    a[j * n_v + i] += prod;
                }
            }
        }
    }
    crate::solve_dense_linear(a, rhs, n_v)
}

/// Perform a second-order rigidity test (`omega^T D^2 C(q)[v, v]`) and validated finite
/// predictor-corrector continuation on `SE(3)` for infinitesimal flex mode `flex_mode_index`.
pub fn audit_second_order_mobility(
    graph: &ConfigurationConstraintGraph,
    report: &TangentRigidityReport,
    flex_mode_index: usize,
    continuation_step_size: f64,
    continuation_steps: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<SecondOrderMobilityReport, KinematicsError> {
    if cancelled() {
        return Err(KinematicsError::Cancelled);
    }
    if flex_mode_index >= report.ker_j.len() {
        return Err(KinematicsError::InvalidInput(
            "flex_mode_index out of bounds for ker_j",
        ));
    }
    if !continuation_step_size.is_finite()
        || continuation_step_size <= 0.0
        || continuation_steps == 0
        || continuation_steps > 256
    {
        return Err(KinematicsError::InvalidInput(
            "invalid continuation_step_size or continuation_steps",
        ));
    }

    let (_, mobile_ids, c0, _, _, _) = graph.assemble_global_jacobian(cancelled)?;
    let v = &report.ker_j[flex_mode_index];

    // Evaluate second directional derivative D^2 C(q)[v, v] via central 2nd difference on SE(3)
    // at step `h` and `h/2` (Richardson error check!):
    let eval_d2 = |h: f64, cancel: &mut dyn FnMut() -> bool| -> Result<Vec<f64>, KinematicsError> {
        let vp: Vec<f64> = v.iter().map(|&x| h * x).collect();
        let vm: Vec<f64> = v.iter().map(|&x| -h * x).collect();
        let gp = perturb_graph_bodies(graph, &mobile_ids, &vp)?;
        let gm = perturb_graph_bodies(graph, &mobile_ids, &vm)?;
        let (_, _, cp, _, _, _) = gp.assemble_global_jacobian(&mut || cancel())?;
        let (_, _, cm, _, _, _) = gm.assemble_global_jacobian(&mut || cancel())?;
        let inv_h2 = 1.0 / (h * h);
        Ok((0..c0.len())
            .map(|i| (cp[i] - 2.0 * c0[i] + cm[i]) * inv_h2)
            .collect())
    };

    let h = 1.0e-4;
    let d2_coarse = eval_d2(h, cancelled)?;
    let d2_fine = eval_d2(0.5 * h, cancelled)?;

    let mut obstructions = Vec::with_capacity(report.ker_jt.len());
    let mut max_obs = 0.0_f64;
    let mut witness_idx = 0usize;
    let mut richardson_err = 0.0_f64;

    for (k, omega) in report.ker_jt.iter().enumerate() {
        let q_c: f64 = omega.iter().zip(&d2_coarse).map(|(w, d)| w * d).sum();
        let q_f: f64 = omega.iter().zip(&d2_fine).map(|(w, d)| w * d).sum();
        let q_ext = (4.0 * q_f - q_c) / 3.0;
        richardson_err = richardson_err.max((q_f - q_c).abs());
        obstructions.push(q_ext);
        if q_ext.abs() > max_obs {
            max_obs = q_ext.abs();
            witness_idx = k;
        }
    }

    // Connelly–Whiteley second-order obstruction check:
    let obstruction_tol = (1.0e-4_f64).max(20.0 * richardson_err);
    if max_obs > obstruction_tol {
        return Ok(SecondOrderMobilityReport {
            configuration_id: report.configuration_id.clone(),
            flex_mode_index,
            self_stress_obstructions: obstructions,
            richardson_error_estimate: richardson_err,
            status: SecondOrderStatus::SecondOrderRigid {
                max_obstruction_magnitude: max_obs,
                witness_self_stress_index: witness_idx,
            },
        });
    }

    // Zero second-order obstruction: attempt validated finite predictor-corrector continuation on SE(3)!
    let mut cur_graph = graph.clone();
    let mut cur_tangent = v.clone();
    let mut max_res = 0.0_f64;
    let mut arc = 0.0_f64;

    for _step in 0..continuation_steps {
        if cancelled() {
            return Err(KinematicsError::Cancelled);
        }
        // Predictor step along unit tangent:
        let pred_xi: Vec<f64> = cur_tangent
            .iter()
            .map(|&x| continuation_step_size * x)
            .collect();
        let mut trial = perturb_graph_bodies(&cur_graph, &mobile_ids, &pred_xi)?;

        // Corrector iterations via damped Gauss-Newton projecting onto constraint manifold C(q) = 0:
        let mut converged = false;
        let mut step_res = f64::INFINITY;
        for _iter in 0..24 {
            if cancelled() {
                return Err(KinematicsError::Cancelled);
            }
            let (_, _, res, jac, _, _) = trial.assemble_global_jacobian(cancelled)?;
            step_res = det::sqrt(res.iter().map(|x| x * x).sum::<f64>());
            if step_res < 1.0e-10 {
                converged = true;
                break;
            }
            let n_v = 6 * mobile_ids.len();
            let n_c = res.len();
            let Ok(dx) = damped_gauss_newton_step(&jac, &res, n_c, n_v, 1.0e-12) else {
                break;
            };
            trial = perturb_graph_bodies(&trial, &mobile_ids, &dx)?;
        }
        if !converged {
            return Ok(SecondOrderMobilityReport {
                configuration_id: report.configuration_id.clone(),
                flex_mode_index,
                self_stress_obstructions: obstructions,
                richardson_error_estimate: richardson_err,
                status: SecondOrderStatus::UnknownSecondOrder {
                    reason: "finite_continuation_corrector_did_not_converge",
                },
            });
        }
        max_res = max_res.max(step_res);
        arc += continuation_step_size;
        // Refresh local tangent at new configuration aligned with previous tangent:
        if let Ok(next_rep) = analyze_tangent_rigidity(&trial, &report.convention, None, cancelled)
            && !next_rep.ker_j.is_empty()
        {
            let mut best_dot = -1.0_f64;
            let mut best_vec = cur_tangent.clone();
            for cand in &next_rep.ker_j {
                let dot: f64 = cand.iter().zip(&cur_tangent).map(|(a, b)| a * b).sum();
                if dot.abs() > best_dot {
                    best_dot = dot.abs();
                    best_vec = if dot >= 0.0 {
                        cand.clone()
                    } else {
                        cand.iter().map(|&x| -x).collect()
                    };
                }
            }
            cur_tangent = best_vec;
        }
        cur_graph = trial;
    }

    Ok(SecondOrderMobilityReport {
        configuration_id: report.configuration_id.clone(),
        flex_mode_index,
        self_stress_obstructions: obstructions,
        richardson_error_estimate: richardson_err,
        status: SecondOrderStatus::FiniteFlexWitnessed {
            verified_arc_length: arc,
            max_continuation_residual: max_res,
            continuation_steps,
        },
    })
}

// ---------------------------------------------------------------------------
// Exact G1 Oracles: Bennett 4R, Bricard 6R, and Collinear Dead-Center Toggle
// ---------------------------------------------------------------------------

/// Denavit–Hartenberg link transform `RotZ(theta) * TransX(a) * RotX(alpha)` in `SE(3)`.
fn dh_se3(theta_rad: f64, a_len: f64, alpha_rad: f64) -> Result<Se3, KinematicsError> {
    let rz = So3::exp(So3Tangent::new(Vec3::new(0.0, 0.0, theta_rad)))?;
    let rx = So3::exp(So3Tangent::new(Vec3::new(alpha_rad, 0.0, 0.0)))?;
    let t1 = Se3::from_parts(rz, Vec3::new(0.0, 0.0, 0.0))?;
    let t2 = Se3::from_parts(rx, Vec3::new(a_len, 0.0, 0.0))?;
    Ok(t1.compose(t2)?)
}

/// Build a closed loop of `k` revolute joints with DH links `(theta_i, a_i, alpha_i)` where
/// body 0 is grounded and `body_i` carries joint `i`'s frame at origin and joint `(i+1)`'s
/// frame at `TransX(a_i) * RotX(alpha_i)`.
fn build_dh_revolute_loop(
    frame: KinematicsFrameSpec,
    thetas: &[f64],
    lengths: &[f64],
    alphas: &[f64],
) -> Result<(ConfigurationConstraintGraph, f64), KinematicsError> {
    let k = thetas.len();
    assert_eq!(lengths.len(), k);
    assert_eq!(alphas.len(), k);

    // Compute world poses M_0 = I, M_1 = DH(th_0, a_0, al_0), ..., M_{k-1}, plus closure error ||M_k - I||:
    let mut poses = Vec::with_capacity(k);
    let mut cur = Se3::identity();
    for i in 0..k {
        poses.push(cur);
        cur = cur.compose(dh_se3(thetas[i], lengths[i], alphas[i])?)?;
    }
    let close_t = cur.translation();
    let close_ang = cur.rotation().log().angular;
    let closure_err = det::sqrt(
        close_t.x * close_t.x
            + close_t.y * close_t.y
            + close_t.z * close_t.z
            + close_ang.x * close_ang.x
            + close_ang.y * close_ang.y
            + close_ang.z * close_ang.z,
    );

    let mut bodies = Vec::with_capacity(k);
    for (i, &pose) in poses.iter().enumerate() {
        bodies.push(BodyNode {
            id: if i == 0 {
                "ground".to_string()
            } else {
                format!("link_{i}")
            },
            grounded: i == 0,
            pose,
        });
    }

    // Joint i connects body `i` (attachment frame `TransX(a_i) * RotX(alpha_i)` rotated by 0?
    // Wait: M_{i+1} = M_i * RotZ(th_i) * Link_i! So on body i, the revolute axis is at `Link_{i-1}`
    // OR even cleaner: set body i's frame to M_i * RotZ(th_i) so joint i is at origin of body i
    // and at Link_{i-1} on body i-1! Let's check:
    // Define B_0 = I (ground), B_1 = RotZ(th_0), B_2 = B_1 * Link_0 * RotZ(th_1), ...,
    // so B_{i} * Link_{i-1}^{-1} ... Wait: check exact identity:
    //   M_0 = I
    //   M_1 = RotZ(th_0) * Link_0
    //   B_0 = I (ground, fixed)
    //   B_1 = RotZ(th_0)                   -> joint 0 connects B_0(frame=I) and B_1(frame=I): rel = RotZ(th_0) (Revolute!)
    //   B_2 = B_1 * Link_0 * RotZ(th_1)    -> joint 1 connects B_1(frame=Link_0) and B_2(frame=I): rel = RotZ(th_1) (Revolute!)
    //   ...
    //   B_{k-1} = B_{k-2} * Link_{k-3} * RotZ(th_{k-2})
    //   Closing joint k-1 connects B_{k-1}(frame=Link_{k-2}) and B_0(frame=Link_{k-1}^{-1}):
    //     A = B_{k-1} * Link_{k-2}
    //     B = B_0 * Link_{k-1}^{-1}
    //     A^{-1} B = Link_{k-2}^{-1} B_{k-1}^{-1} Link_{k-1}^{-1}
    //     Since B_{k-1} * Link_{k-2} * RotZ(th_{k-1}) * Link_{k-1} = I,
    //     A^{-1} B = RotZ(th_{k-1})!! EXACT REVOLUTE JOINT AT EVERY SINGLE JOINT 0..k-1!!
    let link_xform = |i: usize| -> Result<Se3, KinematicsError> {
        let rx = So3::exp(So3Tangent::new(Vec3::new(alphas[i], 0.0, 0.0)))?;
        Ok(Se3::from_parts(rx, Vec3::new(lengths[i], 0.0, 0.0))?)
    };
    let mut b_poses = Vec::with_capacity(k);
    b_poses.push(Se3::identity()); // B_0 = ground
    let mut accum = Se3::identity();
    for i in 0..(k - 1) {
        let rz = So3::exp(So3Tangent::new(Vec3::new(0.0, 0.0, thetas[i])))?;
        accum = accum.compose(Se3::from_parts(rz, Vec3::new(0.0, 0.0, 0.0))?)?;
        b_poses.push(accum);
        accum = accum.compose(link_xform(i)?)?;
    }
    for (i, b) in bodies.iter_mut().enumerate() {
        b.pose = b_poses[i];
    }

    let mut joints = Vec::with_capacity(k);
    // Joint 0: ground(I) -> link_1(I)
    joints.push(JointSpec {
        id: "j_0".to_string(),
        body_i: bodies[0].id.clone(),
        body_j: bodies[1].id.clone(),
        frame_i: Se3::identity(),
        frame_j: Se3::identity(),
        kind: JointKind::Revolute,
    });
    // Intermediate joints i = 1..k-2: link_i(Link_{i-1}) -> link_{i+1}(I)
    for i in 1..(k - 1) {
        joints.push(JointSpec {
            id: format!("j_{i}"),
            body_i: bodies[i].id.clone(),
            body_j: bodies[i + 1].id.clone(),
            frame_i: link_xform(i - 1)?,
            frame_j: Se3::identity(),
            kind: JointKind::Revolute,
        });
    }
    // Closing joint k-1: link_{k-1}(Link_{k-2}) -> ground(Link_{k-1}^{-1})
    joints.push(JointSpec {
        id: format!("j_{}", k - 1),
        body_i: bodies[k - 1].id.clone(),
        body_j: bodies[0].id.clone(),
        frame_i: link_xform(k - 2)?,
        frame_j: link_xform(k - 1)?.inverse()?,
        kind: JointKind::Revolute,
    });

    Ok((
        ConfigurationConstraintGraph {
            frame,
            bodies,
            joints,
        },
        closure_err,
    ))
}

/// Exact Bennett spatial 4R overconstrained mechanism (1903):
/// 4 bodies (3 mobile), 4 revolute joints -> `n_V = 18, n_C = 20`, Grübler–Kutzbach = `-2`,
/// TRUE mobility = `+1`, TRUE self-stress = `+3`, Maxwell–Calladine `1 - 3 == -2`!
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BennettFourBar {
    /// Link length `a > 0` (links 1 & 3).
    pub a_len: f64,
    /// Twist angle `alpha in (0, pi)` (links 1 & 3).
    pub alpha_rad: f64,
    /// Twist angle `beta in (0, pi)` (`beta != alpha`, alternating sign `-beta` on links 2 & 4).
    pub beta_rad: f64,
}

impl BennettFourBar {
    /// Exact companion link length `b = a * sin(beta) / sin(alpha)` required by Bennett's theorem.
    pub fn b_len(&self) -> Result<f64, KinematicsError> {
        let pi = core::f64::consts::PI;
        if !self.a_len.is_finite()
            || self.a_len <= 0.0
            || !self.alpha_rad.is_finite()
            || self.alpha_rad <= 1.0e-4
            || self.alpha_rad >= pi - 1.0e-4
            || !self.beta_rad.is_finite()
            || self.beta_rad <= 1.0e-4
            || self.beta_rad >= pi - 1.0e-4
            || (self.alpha_rad - self.beta_rad).abs() < 1.0e-4
        {
            return Err(KinematicsError::InvalidInput("invalid BennettFourBar parameters"));
        }
        Ok(self.a_len * det::sin(self.beta_rad) / det::sin(self.alpha_rad))
    }

    /// Exact closed-form coupled joint angle `theta_2(theta_1)` for all `theta_1`.
    pub fn coupled_theta2(&self, theta1_rad: f64) -> Result<f64, KinematicsError> {
        let _ = self.b_len()?;
        if !theta1_rad.is_finite() {
            return Err(KinematicsError::InvalidInput("theta1_rad must be finite"));
        }
        let num = det::cos(0.5 * (self.beta_rad - self.alpha_rad)) * det::cos(0.5 * theta1_rad);
        let den = det::cos(0.5 * (self.beta_rad + self.alpha_rad)) * det::sin(0.5 * theta1_rad);
        Ok(2.0 * det::atan2(num, den))
    }

    /// Build the exact assembled [`ConfigurationConstraintGraph`] at `theta1_rad` and return
    /// `(graph, dh_closure_error)` (closure error `< 1e-14`).
    pub fn build_graph(
        &self,
        theta1_rad: f64,
        frame: KinematicsFrameSpec,
    ) -> Result<(ConfigurationConstraintGraph, f64), KinematicsError> {
        let b_len = self.b_len()?;
        let th2 = self.coupled_theta2(theta1_rad)?;
        let thetas = [theta1_rad, th2, theta1_rad, th2];
        let lengths = [self.a_len, b_len, self.a_len, b_len];
        let alphas = [self.alpha_rad, -self.beta_rad, self.alpha_rad, -self.beta_rad];
        build_dh_revolute_loop(frame, &thetas, &lengths, &alphas)
    }
}

/// Exact Bricard threefold-symmetric overconstrained 6R spatial mechanism (1927):
/// 6 equal links of length `a`, alternating orthogonal twists `+pi/2, -pi/2`,
/// 6 bodies (5 mobile), 6 revolute joints -> `n_V = 30, n_C = 30`, Grübler–Kutzbach = `0`,
/// TRUE mobility = `+1`, TRUE self-stress = `+1`, Maxwell–Calladine `1 - 1 == 0`!
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BricardThreefoldSixBar {
    /// Common link length `a > 0`.
    pub link_len: f64,
}

impl BricardThreefoldSixBar {
    /// Exact closed-form coupled angle `psi(phi)` solving `cos(phi) + cos(psi) + cos(phi)*cos(psi) = 0`.
    pub fn coupled_psi(&self, phi_rad: f64, positive_branch: bool) -> Result<f64, KinematicsError> {
        if !self.link_len.is_finite() || self.link_len <= 0.0 || !phi_rad.is_finite() {
            return Err(KinematicsError::InvalidInput("invalid BricardThreefoldSixBar input"));
        }
        let cphi = det::cos(phi_rad);
        if 1.0 + cphi <= 1.0e-12 {
            return Err(KinematicsError::InfeasibleAssembly(
                "Bricard 6R singular at cos(phi) = -1",
            ));
        }
        let cpsi = -cphi / (1.0 + cphi);
        if cpsi.abs() > 1.0 + 1.0e-12 {
            return Err(KinematicsError::InfeasibleAssembly(
                "Bricard 6R outside real assembly domain (cos(phi) < -0.5)",
            ));
        }
        let psi = det::acos(cpsi.clamp(-1.0, 1.0));
        Ok(if positive_branch { psi } else { -psi })
    }

    /// Build the exact assembled [`ConfigurationConstraintGraph`] at `phi_rad` and return
    /// `(graph, dh_closure_error)` (closure error `< 1e-14`).
    pub fn build_graph(
        &self,
        phi_rad: f64,
        positive_branch: bool,
        frame: KinematicsFrameSpec,
    ) -> Result<(ConfigurationConstraintGraph, f64), KinematicsError> {
        let psi = self.coupled_psi(phi_rad, positive_branch)?;
        let hp = core::f64::consts::FRAC_PI_2;
        let thetas = [phi_rad, psi, phi_rad, psi, phi_rad, psi];
        let lengths = [self.link_len; 6];
        let alphas = [hp, -hp, hp, -hp, hp, -hp];
        build_dh_revolute_loop(frame, &thetas, &lengths, &alphas)
    }
}

/// Build a planar 2-bar pinned arch (`ground` + `link_1` + `link_2`, 3 revolute joints) with
/// span `span_d <= l1 + l2`:
/// - Strictly bent (`span_d < l1 + l2`, well separated): RIGID (`m = 0, s = 3`).
/// - Near-collinear (`l1 + l2 - span_d` tiny): near-singular `Unknown` band!
/// - Collinear dead-center (`span_d == l1 + l2`): first-order infinitesimal flex (`m = 1, s = 4`)
///   that is **SECOND-ORDER RIGID** (`omega^T D^2 C[v, v] != 0`)!
pub fn build_planar_toggle_two_bar(
    l1: f64,
    l2: f64,
    span_d: f64,
    frame: KinematicsFrameSpec,
) -> Result<ConfigurationConstraintGraph, KinematicsError> {
    if !l1.is_finite()
        || l1 <= 0.0
        || !l2.is_finite()
        || l2 <= 0.0
        || !span_d.is_finite()
        || span_d <= 0.0
        || span_d > l1 + l2 + 1.0e-12
        || span_d < (l1 - l2).abs()
    {
        return Err(KinematicsError::InvalidInput(
            "invalid planar toggle two-bar dimensions",
        ));
    }
    let cos_th1 = ((l1 * l1 + span_d * span_d - l2 * l2) / (2.0 * l1 * span_d)).clamp(-1.0, 1.0);
    let th1 = det::acos(cos_th1);
    let ax = l1 * det::cos(th1);
    let ay = l1 * det::sin(th1);
    let th2 = det::atan2(-ay, span_d - ax);

    let p1 = se3_from_planar(Se2Pose::new(0.0, 0.0, th1)?)?;
    let p2 = se3_from_planar(Se2Pose::new(ax, ay, th2)?)?;
    let tr_x = |d: f64| Se3::from_parts(So3::identity(), Vec3::new(d, 0.0, 0.0));

    Ok(ConfigurationConstraintGraph {
        frame,
        bodies: vec![
            BodyNode {
                id: "ground".into(),
                grounded: true,
                pose: Se3::identity(),
            },
            BodyNode {
                id: "link_1".into(),
                grounded: false,
                pose: p1,
            },
            BodyNode {
                id: "link_2".into(),
                grounded: false,
                pose: p2,
            },
        ],
        joints: vec![
            JointSpec {
                id: "j_left".into(),
                body_i: "ground".into(),
                body_j: "link_1".into(),
                frame_i: Se3::identity(),
                frame_j: Se3::identity(),
                kind: JointKind::Revolute,
            },
            JointSpec {
                id: "j_mid".into(),
                body_i: "link_1".into(),
                body_j: "link_2".into(),
                frame_i: tr_x(l1)?,
                frame_j: Se3::identity(),
                kind: JointKind::Revolute,
            },
            JointSpec {
                id: "j_right".into(),
                body_i: "link_2".into(),
                body_j: "ground".into(),
                frame_i: tr_x(l2)?,
                frame_j: tr_x(span_d)?,
                kind: JointKind::Revolute,
            },
        ],
    })
}
