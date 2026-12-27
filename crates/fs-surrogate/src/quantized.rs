//! Exact-integer Q32.32 surrogate evaluator, convex-hull validity domain,
//! joint `L_inf`-normalized multi-output split-conformal calibration, and
//! QMC-training / i.i.d.-calibration samplers (`KM7.1` / Round-2 BUG 4.3 &
//! Physics #9).
//!
//! # Guarantees & Discipline
//! - **Zero `f64` inside the runtime evaluator, validity-domain check, or
//!   conformal calibration:** all online evaluation uses checked `i128` Q32.32
//!   arithmetic with box inputs normalized to dimensionless `x_tilde ∈ [-1, 1]`
//!   (`[-2^32, +2^32]`) and per-multiply right-shift (`round_half_to_even`)
//!   so large integer inputs (e.g. FLDT `mg`, `ms`, `Btu/h`) cannot overflow
//!   `i128`.
//! - **Joint simultaneous `(1 - alpha)` multi-output coverage:** calibration
//!   scores use exact rational `L_inf`-normalized residuals
//!   `max_k |y_{i,k} - y_hat_{i,k}| / s_k` computed strictly against the
//!   quantized integer evaluator, with exact integer order-statistic rank
//!   `ceil((1 - alpha)(n + 1))`, outward ceiling conversion to target integer
//!   units, and `+1` LSB outward pad. When `rank > n` (e.g. `n < 9` at 90% or
//!   `n < 19` at 95%), the band fails closed (`unbounded = true`,
//!   `half_widths = [i64::MAX; K]`) and `certify_or_escalate_quantized`
//!   always returns [`QuantizedDecision::Escalate`].
//! - **Exchangeability separation (Round-2 Physics #9):** low-discrepancy QMC
//!   ([`generate_training_doe_qmc`]: Owen-scrambled Sobol for `d <= 10`,
//!   exact-rational CBC rank-1 lattice for `d > 10`) is strictly for training
//!   DOE; conformal calibration points MUST come from independent i.i.d. draws
//!   ([`generate_calibration_iid`]).

#![forbid(unsafe_code)]

use core::cmp::Ordering;
use core::fmt::{self, Write as _};

use fs_blake3::{ContentHash, DomainHasher, hash_domain};
use fs_rand::StreamKey;
use fs_rand::qmc::{DEFAULT_CBC_BUDGET, Lattice, MAX_SOBOL_DIM, Sobol};

/// Fractional bits in Q32.32 fixed-point representation.
pub const Q32_SHIFT: u32 = 32;
/// Fixed-point unity (`1.0` in Q32.32 = `2^32`).
pub const Q32_ONE: i128 = 1i128 << Q32_SHIFT;
/// Parts-per-million denominator for exact integer miscoverage `alpha_ppm`.
pub const ALPHA_SCALE_PPM: u32 = 1_000_000;
/// Domain separation tag for canonical surrogate pack BLAKE3 digests.
pub const PACK_DIGEST_DOMAIN: &str = "org.frankensim.surrogate-pack.v1";
/// Canonical FLDT surrogate pack wire schema identifier.
pub const SURROGATE_PACK_SCHEMA_ID: &str = "fldt.physics.surrogate_pack.v1";
/// Canonical FLDT surrogate pack wire schema version.
pub const SURROGATE_PACK_SCHEMA_VERSION: u32 = 1;
/// Mandatory epistemic color stamped on every compiled surrogate pack.
pub const SURROGATE_PACK_COLOR: &str = "Estimated";
/// Non-waivable HACCP boundary disclaimer stamped on every compiled pack.
pub const SURROGATE_PACK_HACCP_DISCLAIMER: &str =
    "PreOperationalDesignScreen/NoRegulatoryCertification";
/// Fixed 8-byte magic header for little-endian binary surrogate packs.
pub const SURROGATE_PACK_BINARY_MAGIC: [u8; 8] = *b"FSSURPK\0";
/// Maximum input dimension admitted by the rectilinear multilinear lookup table.
pub const MAX_RECTILINEAR_DIM: usize = 5;
/// Maximum total grid vertices admitted in one rectilinear lookup table.
pub const MAX_RECTILINEAR_NODES: usize = 131_072;
/// Maximum serialized wire size (JSON or binary) accepted by pack codecs (16 MiB).
pub const MAX_PACK_WIRE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum JSON nesting depth accepted by the hand-rolled bounded parser.
pub const MAX_JSON_DEPTH: usize = 64;
/// RULE 1.1 default per-compile trajectory ceiling (`<= 2,000` trajectories).
pub const MAX_RULE_1_1_TRAJECTORIES: usize = 2_000;

/// Structured refusal for quantized surrogate construction, evaluation, or
/// conformal calibration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantizedError {
    /// Zero input or output dimensions, or zero samples.
    Empty(&'static str),
    /// Dimension mismatch between domain, query, model, or targets.
    DimMismatch {
        /// What disagreed.
        what: &'static str,
        /// Expected length.
        expected: usize,
        /// Found length.
        found: usize,
    },
    /// Invalid box bound (`min > max`).
    InvalidBounds {
        /// Axis index.
        axis: usize,
        /// Lower bound.
        min: i64,
        /// Upper bound.
        max: i64,
    },
    /// Invalid positive scale (`scale <= 0`).
    InvalidScale {
        /// Target index.
        target: usize,
        /// Supplied scale.
        scale: i64,
    },
    /// Miscoverage `alpha_ppm` must satisfy `0 < alpha_ppm < 1_000_000`.
    InvalidAlphaPpm {
        /// Supplied parts-per-million miscoverage.
        alpha_ppm: u32,
    },
    /// Checked `i128` / `i64` arithmetic overflow.
    ArithmeticOverflow,
    /// Compile-time float-to-Q32 conversion received non-finite or out-of-range value.
    NonFiniteOrOutOfRange,
    /// QMC / CBC lattice construction refused by admission or parameter bounds.
    DoeGenerationFailed(String),
    /// Malformed rectilinear lookup grid (wrong dimension, non-ascending knots,
    /// or node-count cap exceeded).
    InvalidGrid(&'static str),
    /// Query coordinate fell outside the rectilinear lookup table axes.
    OutOfGridBounds {
        /// Axis index.
        axis: usize,
        /// Rejected coordinate.
        value: i64,
        /// Minimum grid knot on `axis`.
        min: i64,
        /// Maximum grid knot on `axis`.
        max: i64,
    },
    /// `archetype_id` did not satisfy `^(NSF|ARCH)-[A-Z0-9-]+$`.
    InvalidArchetypeId(String),
    /// Law V-L16 refusal: OEM brand token detected in wire metadata or payload.
    OemBrandLeak {
        /// Matched denylist token.
        token: &'static str,
        /// Field or payload location where the token appeared.
        field: String,
    },
    /// Malformed or contract-violating wire pack header field.
    InvalidHeader(&'static str),
    /// Canonical JSON or `FSSURPK\0` binary wire codec parse/decode refusal.
    CodecError(String),
    /// Trailing BLAKE3 digest did not match recomputed canonical payload digest.
    DigestMismatch,
    /// Compile-time trajectory or size budget exceeded (RULE 1.1).
    BudgetExceeded(&'static str),
}

impl fmt::Display for QuantizedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "quantized surrogate refusal: {self:?}")
    }
}

impl std::error::Error for QuantizedError {}

/// Exact round-half-to-even division of `value` by `2^shift` (zero `f64`).
///
/// Works across the full `i128` range (including `i128::MIN`) without overflow.
#[must_use]
pub fn round_half_to_even_shr(value: i128, shift: u32) -> i128 {
    if shift == 0 {
        return value;
    }
    if shift >= 128 {
        return 0;
    }
    let negative = value < 0;
    let mag = value.unsigned_abs();
    let q = mag >> shift;
    let mask = (1u128 << shift) - 1;
    let rem = mag & mask;
    let half = 1u128 << (shift - 1);
    let round_up = rem > half || (rem == half && (q & 1) == 1);
    let rounded = q + u128::from(round_up);
    if negative {
        if rounded == (1u128 << 127) {
            i128::MIN
        } else {
            -(rounded as i128)
        }
    } else {
        rounded as i128
    }
}

/// Exact round-half-to-even integer division `numer / denom` for `denom > 0`.
///
/// # Errors
/// [`QuantizedError::ArithmeticOverflow`] if `denom <= 0` or the rounded result
/// exceeds `i128`.
pub fn round_half_to_even_div(numer: i128, denom: i128) -> Result<i128, QuantizedError> {
    if denom <= 0 {
        return Err(QuantizedError::ArithmeticOverflow);
    }
    let negative = numer < 0;
    let mag = numer.unsigned_abs();
    let d = denom as u128;
    let q = mag / d;
    let rem = mag % d;
    let half = d >> 1;
    let round_up = if (d & 1) == 0 {
        rem > half || (rem == half && (q & 1) == 1)
    } else {
        rem > half
    };
    let rounded = q
        .checked_add(u128::from(round_up))
        .ok_or(QuantizedError::ArithmeticOverflow)?;
    if negative {
        if rounded == (1u128 << 127) {
            Ok(i128::MIN)
        } else if rounded < (1u128 << 127) {
            Ok(-(rounded as i128))
        } else {
            Err(QuantizedError::ArithmeticOverflow)
        }
    } else {
        i128::try_from(rounded).map_err(|_| QuantizedError::ArithmeticOverflow)
    }
}

/// Checked Q32.32 multiplication with immediate per-multiply right-shift by 32
/// using round-half-to-even (prevents intermediate accumulation overflow).
///
/// # Errors
/// [`QuantizedError::ArithmeticOverflow`] if `a * b` overflows `i128`.
pub fn q32_mul(a: i128, b: i128) -> Result<i128, QuantizedError> {
    let prod = a.checked_mul(b).ok_or(QuantizedError::ArithmeticOverflow)?;
    Ok(round_half_to_even_shr(prod, Q32_SHIFT))
}

/// Checked Q32.32 addition.
///
/// # Errors
/// [`QuantizedError::ArithmeticOverflow`] on `i128` overflow.
pub fn q32_add(a: i128, b: i128) -> Result<i128, QuantizedError> {
    a.checked_add(b).ok_or(QuantizedError::ArithmeticOverflow)
}

/// Normalize an integer box coordinate `x` on `[min, max]` into dimensionless
/// Q32.32 `x_tilde ∈ [-Q32_ONE, +Q32_ONE]` (`[-1, 1]`).
///
/// Because `|2x - (min + max)| <= 2^65` even across the entire `i64` range,
/// scaling by `Q32_ONE = 2^32` stays below `2^97 << 2^127` and never overflows
/// `i128`. Degenerate axes (`min == max`) map `x == min` to `0`.
///
/// # Errors
/// [`QuantizedError::InvalidBounds`] if `min > max`, or
/// [`QuantizedError::ArithmeticOverflow`] if a degenerate axis receives `x != min`.
pub fn normalize_box_coord_q32(x: i64, min: i64, max: i64) -> Result<i128, QuantizedError> {
    if min > max {
        return Err(QuantizedError::InvalidBounds { axis: 0, min, max });
    }
    let span = i128::from(max) - i128::from(min);
    if span == 0 {
        return if x == min {
            Ok(0)
        } else {
            Err(QuantizedError::ArithmeticOverflow)
        };
    }
    // (x - min) + (x - max) = 2x - (min + max), exact in i128 without overflow.
    let two_delta = (i128::from(x) - i128::from(min))
        .checked_add(i128::from(x) - i128::from(max))
        .ok_or(QuantizedError::ArithmeticOverflow)?;
    let scaled = two_delta
        .checked_mul(Q32_ONE)
        .ok_or(QuantizedError::ArithmeticOverflow)?;
    round_half_to_even_div(scaled, span)
}

/// Offline compile-time helper converting a finite `f64` coefficient into Q32.32
/// (`round_half_to_even` via integer scaling). Never invoked inside online
/// evaluation.
///
/// # Errors
/// [`QuantizedError::NonFiniteOrOutOfRange`] if `value` is non-finite or its
/// Q32.32 encoding exceeds `i64`-safe magnitude (`|value| >= 2^60`).
pub fn f64_to_q32(value: f64) -> Result<i128, QuantizedError> {
    if !value.is_finite() || value.abs() >= (1u64 << 60) as f64 {
        return Err(QuantizedError::NonFiniteOrOutOfRange);
    }
    let scaled = value * (Q32_ONE as f64);
    if !scaled.is_finite() {
        return Err(QuantizedError::NonFiniteOrOutOfRange);
    }
    // Rust's `round_ties_even` matches IEEE round-half-to-even deterministically.
    Ok(scaled.round_ties_even() as i128)
}

/// Exact integer linear half-space `sum_j coeffs[j] * x[j] <= rhs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntegerHalfSpace {
    /// Linear coefficients `a_j` (length equals domain dimension `d`).
    pub coeffs: Vec<i64>,
    /// Right-hand side bound `b` in exact `i128`.
    pub rhs: i128,
}

/// Axis-aligned integer bounding box intersected with optional exact linear
/// half-spaces `A x <= b` (convex-hull validity domain).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntegerBoxDomain {
    min: Vec<i64>,
    max: Vec<i64>,
    half_spaces: Vec<IntegerHalfSpace>,
}

impl IntegerBoxDomain {
    /// Construct a validated integer box domain with optional half-spaces.
    ///
    /// # Errors
    /// [`QuantizedError`] on zero dimension, mismatched lengths, or `min > max`.
    pub fn new(
        min: Vec<i64>,
        max: Vec<i64>,
        half_spaces: Vec<IntegerHalfSpace>,
    ) -> Result<Self, QuantizedError> {
        if min.is_empty() {
            return Err(QuantizedError::Empty("domain dimension"));
        }
        if min.len() != max.len() {
            return Err(QuantizedError::DimMismatch {
                what: "domain max bounds",
                expected: min.len(),
                found: max.len(),
            });
        }
        let d = min.len();
        for (axis, (&lo, &hi)) in min.iter().zip(&max).enumerate() {
            if lo > hi {
                return Err(QuantizedError::InvalidBounds {
                    axis,
                    min: lo,
                    max: hi,
                });
            }
        }
        for hs in &half_spaces {
            if hs.coeffs.len() != d {
                return Err(QuantizedError::DimMismatch {
                    what: "half-space coefficients",
                    expected: d,
                    found: hs.coeffs.len(),
                });
            }
        }
        Ok(Self {
            min,
            max,
            half_spaces,
        })
    }

    /// Input dimension `d`.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.min.len()
    }

    /// Per-axis lower bounds.
    #[must_use]
    pub fn min(&self) -> &[i64] {
        &self.min
    }

    /// Per-axis upper bounds.
    #[must_use]
    pub fn max(&self) -> &[i64] {
        &self.max
    }

    /// Convex-hull half-spaces `A x <= b`.
    #[must_use]
    pub fn half_spaces(&self) -> &[IntegerHalfSpace] {
        &self.half_spaces
    }

    /// Pure-integer validity domain check: `min <= x <= max` AND every
    /// half-space `sum_j coeffs[j] * x[j] <= rhs` holds in checked `i128`.
    ///
    /// # Errors
    /// [`QuantizedError::DimMismatch`] if `x.len() != self.dim()`, or
    /// [`QuantizedError::ArithmeticOverflow`] if a half-space dot product
    /// overflows `i128`.
    pub fn in_validity_domain(&self, x: &[i64]) -> Result<bool, QuantizedError> {
        if x.len() != self.dim() {
            return Err(QuantizedError::DimMismatch {
                what: "query point",
                expected: self.dim(),
                found: x.len(),
            });
        }
        for ((&xj, &lo), &hi) in x.iter().zip(&self.min).zip(&self.max) {
            if xj < lo || xj > hi {
                return Ok(false);
            }
        }
        for hs in &self.half_spaces {
            let mut acc: i128 = 0;
            for (&a, &xj) in hs.coeffs.iter().zip(x) {
                let term = i128::from(a)
                    .checked_mul(i128::from(xj))
                    .ok_or(QuantizedError::ArithmeticOverflow)?;
                acc = acc
                    .checked_add(term)
                    .ok_or(QuantizedError::ArithmeticOverflow)?;
            }
            if acc > hs.rhs {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Normalize an input vector `x` to dimensionless Q32.32 coordinates
    /// `x_tilde ∈ [-Q32_ONE, +Q32_ONE]` (when `x` is inside the box).
    ///
    /// # Errors
    /// [`QuantizedError`] on dimension mismatch or arithmetic overflow.
    pub fn normalize_q32(&self, x: &[i64]) -> Result<Vec<i128>, QuantizedError> {
        if x.len() != self.dim() {
            return Err(QuantizedError::DimMismatch {
                what: "query point",
                expected: self.dim(),
                found: x.len(),
            });
        }
        let mut out = Vec::with_capacity(self.dim());
        for ((&xj, &lo), &hi) in x.iter().zip(&self.min).zip(&self.max) {
            out.push(normalize_box_coord_q32(xj, lo, hi)?);
        }
        Ok(out)
    }

    fn update_hasher(&self, hasher: &mut DomainHasher) {
        hasher.update(&(self.min.len() as u64).to_le_bytes());
        for &v in &self.min {
            hasher.update(&v.to_le_bytes());
        }
        for &v in &self.max {
            hasher.update(&v.to_le_bytes());
        }
        hasher.update(&(self.half_spaces.len() as u64).to_le_bytes());
        for hs in &self.half_spaces {
            for &c in &hs.coeffs {
                hasher.update(&c.to_le_bytes());
            }
            hasher.update(&hs.rhs.to_le_bytes());
        }
    }
}

/// Number of upper-triangular quadratic cross-terms `(i <= j)` for dimension `d`.
#[must_use]
pub const fn quadratic_term_count(dim: usize) -> Option<usize> {
    match dim.checked_add(1) {
        Some(dp1) => match dim.checked_mul(dp1) {
            Some(prod) => Some(prod / 2),
            None => None,
        },
        None => None,
    }
}

/// One output target's Q32.32 polynomial coefficients over normalized box
/// coordinates `x_tilde ∈ [-1, 1]`.
///
/// Evaluates:
/// `y_hat_q32 = bias_q32 + sum_i linear_q32[i] * x_tilde[i]
///            + sum_{i <= j} quadratic_q32[idx(i,j)] * (x_tilde[i] * x_tilde[j])`
/// with every multiply immediately shifted right by 32 (round-half-to-even).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Q32TargetModel {
    /// Constant intercept in Q32.32 target units.
    pub bias_q32: i128,
    /// Linear weights in Q32.32 (length `d`).
    pub linear_q32: Vec<i128>,
    /// Optional upper-triangular `(i <= j)` quadratic weights in Q32.32:
    /// either empty (affine model) or length `d * (d + 1) / 2`.
    pub quadratic_q32: Vec<i128>,
}

/// Pure-integer, zero-`f64`, zero-overflow normalized Q32.32 multi-output
/// polynomial evaluator (`d` inputs → `K` integer outputs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Q32PolynomialEvaluator {
    input_dim: usize,
    targets: Vec<Q32TargetModel>,
}

impl Q32PolynomialEvaluator {
    /// Validate and construct a multi-output Q32.32 polynomial evaluator.
    ///
    /// # Errors
    /// [`QuantizedError`] on zero inputs/targets or mismatched coefficient lengths.
    pub fn new(input_dim: usize, targets: Vec<Q32TargetModel>) -> Result<Self, QuantizedError> {
        if input_dim == 0 {
            return Err(QuantizedError::Empty("input dimension"));
        }
        if targets.is_empty() {
            return Err(QuantizedError::Empty("output targets"));
        }
        let quad_expected =
            quadratic_term_count(input_dim).ok_or(QuantizedError::ArithmeticOverflow)?;
        for target in &targets {
            if target.linear_q32.len() != input_dim {
                return Err(QuantizedError::DimMismatch {
                    what: "linear_q32",
                    expected: input_dim,
                    found: target.linear_q32.len(),
                });
            }
            if !target.quadratic_q32.is_empty() && target.quadratic_q32.len() != quad_expected {
                return Err(QuantizedError::DimMismatch {
                    what: "quadratic_q32",
                    expected: quad_expected,
                    found: target.quadratic_q32.len(),
                });
            }
        }
        Ok(Self { input_dim, targets })
    }

    /// Input dimension `d`.
    #[must_use]
    pub fn input_dim(&self) -> usize {
        self.input_dim
    }

    /// Output dimension `K`.
    #[must_use]
    pub fn output_dim(&self) -> usize {
        self.targets.len()
    }

    /// Target models.
    #[must_use]
    pub fn targets(&self) -> &[Q32TargetModel] {
        &self.targets
    }

    /// Evaluate every output target in Q32.32 fixed-point using strictly checked
    /// `i128` arithmetic on normalized box coordinates `x_tilde ∈ [-1, 1]`.
    ///
    /// # Errors
    /// [`QuantizedError::DimMismatch`] or [`QuantizedError::ArithmeticOverflow`].
    pub fn evaluate_q32(
        &self,
        domain: &IntegerBoxDomain,
        x: &[i64],
    ) -> Result<Vec<i128>, QuantizedError> {
        if domain.dim() != self.input_dim {
            return Err(QuantizedError::DimMismatch {
                what: "domain dimension",
                expected: self.input_dim,
                found: domain.dim(),
            });
        }
        let x_tilde = domain.normalize_q32(x)?;
        let mut out = Vec::with_capacity(self.targets.len());
        for target in &self.targets {
            let mut acc = target.bias_q32;
            for (&w, &xt) in target.linear_q32.iter().zip(&x_tilde) {
                let term = q32_mul(w, xt)?;
                acc = q32_add(acc, term)?;
            }
            if !target.quadratic_q32.is_empty() {
                let mut idx = 0usize;
                for i in 0..self.input_dim {
                    let xi = x_tilde[i];
                    for &xj in &x_tilde[i..self.input_dim] {
                        let quad_coeff = target.quadratic_q32[idx];
                        idx += 1;
                        if quad_coeff != 0 {
                            let xij = q32_mul(xi, xj)?;
                            let term = q32_mul(quad_coeff, xij)?;
                            acc = q32_add(acc, term)?;
                        }
                    }
                }
            }
            out.push(acc);
        }
        Ok(out)
    }

    /// Evaluate every output target and round to integer target units (`i64`)
    /// using exact round-half-to-even.
    ///
    /// # Errors
    /// [`QuantizedError::DimMismatch`] or [`QuantizedError::ArithmeticOverflow`].
    pub fn evaluate_i64(
        &self,
        domain: &IntegerBoxDomain,
        x: &[i64],
    ) -> Result<Vec<i64>, QuantizedError> {
        let raw = self.evaluate_q32(domain, x)?;
        let mut out = Vec::with_capacity(raw.len());
        for v in raw {
            let rounded = round_half_to_even_shr(v, Q32_SHIFT);
            out.push(i64::try_from(rounded).map_err(|_| QuantizedError::ArithmeticOverflow)?);
        }
        Ok(out)
    }

    fn update_hasher(&self, hasher: &mut DomainHasher) {
        hasher.update(&(self.input_dim as u64).to_le_bytes());
        hasher.update(&(self.targets.len() as u64).to_le_bytes());
        for target in &self.targets {
            hasher.update(&target.bias_q32.to_le_bytes());
            hasher.update(&(target.linear_q32.len() as u64).to_le_bytes());
            for &w in &target.linear_q32 {
                hasher.update(&w.to_le_bytes());
            }
            hasher.update(&(target.quadratic_q32.len() as u64).to_le_bytes());
            for &q in &target.quadratic_q32 {
                hasher.update(&q.to_le_bytes());
            }
        }
    }
}

/// Simultaneous multi-output split-conformal prediction band calibrated via
/// exact rational `L_inf`-normalized nonconformity scores
/// `score_i = max_k |r_{i,k}| / s_k`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JointConformalBand {
    /// Miscoverage level in parts-per-million (`100_000` = 10%, i.e. 90% joint).
    pub alpha_ppm: u32,
    /// Number of i.i.d. calibration points used.
    pub calibration_count: usize,
    /// Positive per-target normalization scales `s_k` in target integer units.
    pub scales: Vec<i64>,
    /// Per-target outward-rounded integer half-widths `q_k` (includes `+1` LSB
    /// outward pad). When [`Self::unbounded`] is `true`, every entry is `i64::MAX`.
    pub half_widths: Vec<i64>,
    /// `true` when `ceil((1 - alpha)(n + 1)) > n` (insufficient calibration
    /// samples to certify `(1 - alpha)` coverage) or an arithmetic bound
    /// saturated `i64::MAX`. Forces fail-closed escalation.
    pub unbounded: bool,
}

impl JointConformalBand {
    /// Returns `true` if the band is honestly unbounded and must escalate.
    #[must_use]
    pub const fn is_unbounded(&self) -> bool {
        self.unbounded
    }

    /// Checks whether all `K` targets are simultaneously covered:
    /// `|prediction[k] - truth[k]| <= half_widths[k]` for every `k`.
    #[must_use]
    pub fn covers_joint(&self, prediction: &[i64], truth: &[i64]) -> bool {
        if prediction.len() != self.half_widths.len() || truth.len() != self.half_widths.len() {
            return false;
        }
        if self.unbounded {
            return true;
        }
        prediction
            .iter()
            .zip(truth)
            .zip(&self.half_widths)
            .all(|((&p, &t), &q)| {
                if q < 0 {
                    return false;
                }
                let err = (i128::from(p) - i128::from(t)).unsigned_abs();
                err <= q as u128
            })
    }

    fn update_hasher(&self, hasher: &mut DomainHasher) {
        hasher.update(&self.alpha_ppm.to_le_bytes());
        hasher.update(&(self.calibration_count as u64).to_le_bytes());
        hasher.update(&[u8::from(self.unbounded)]);
        hasher.update(&(self.scales.len() as u64).to_le_bytes());
        for &s in &self.scales {
            hasher.update(&s.to_le_bytes());
        }
        hasher.update(&(self.half_widths.len() as u64).to_le_bytes());
        for &q in &self.half_widths {
            hasher.update(&q.to_le_bytes());
        }
    }
}

/// Compare two exact non-negative rationals `a.0 / a.1` vs `b.0 / b.1` where
/// `num <= 2^64 - 1` and `1 <= den <= 2^63 - 1`, so cross-products are strictly
/// `< 2^127 < u128::MAX` (zero overflow, zero floating-point rounding).
#[inline]
fn cmp_rational(a: (u128, u128), b: (u128, u128)) -> Ordering {
    (a.0 * b.1).cmp(&(b.0 * a.1))
}

/// Calibrate a joint multi-output split-conformal band from `(prediction, truth)`
/// integer pairs evaluated through the quantized surrogate.
///
/// Uses exact rational `L_inf`-normalized nonconformity scores
/// `score_i = max_k |pred_{i,k} - truth_{i,k}| / s_k`, exact integer rank
/// `rank = ceil((1 - alpha)(n + 1))`, outward ceiling conversion to integer
/// target units, and `+1` target-unit LSB outward padding.
///
/// When `rank > n` (e.g. `n < 9` for `alpha_ppm = 100_000`, `n < 19` for
/// `alpha_ppm = 50_000`), fails closed with `unbounded = true` and
/// `half_widths = vec![i64::MAX; K]`.
///
/// # Errors
/// [`QuantizedError`] on empty inputs, mismatched dimensions, non-positive
/// scales, or `alpha_ppm` outside `(0, 1_000_000)`.
pub fn calibrate_joint_conformal_from_pairs(
    predictions: &[Vec<i64>],
    truths: &[Vec<i64>],
    scales: &[i64],
    alpha_ppm: u32,
) -> Result<JointConformalBand, QuantizedError> {
    calibrate_pairs(predictions, truths, scales, alpha_ppm, false)
}

pub(crate) fn calibrate_pairs(
    predictions: &[Vec<i64>],
    truths: &[Vec<i64>],
    scales: &[i64],
    alpha_ppm: u32,
    walkin: bool,
) -> Result<JointConformalBand, QuantizedError> {
    if predictions.is_empty() {
        return Err(QuantizedError::Empty("calibration predictions"));
    }
    if predictions.len() != truths.len() {
        return Err(QuantizedError::DimMismatch {
            what: "calibration truths",
            expected: predictions.len(),
            found: truths.len(),
        });
    }
    if scales.is_empty() {
        return Err(QuantizedError::Empty("target scales"));
    }
    if alpha_ppm == 0 || alpha_ppm >= ALPHA_SCALE_PPM {
        return Err(QuantizedError::InvalidAlphaPpm { alpha_ppm });
    }
    let k = scales.len();
    for (target, &scale) in scales.iter().enumerate() {
        if scale <= 0 {
            return Err(QuantizedError::InvalidScale { target, scale });
        }
    }
    let n = predictions.len();
    let mut scores: Vec<(u128, u128)> = Vec::with_capacity(n);
    'draw: for (pred, truth) in predictions.iter().zip(truths) {
        if pred.len() != k {
            return Err(QuantizedError::DimMismatch {
                what: "prediction target vector",
                expected: k,
                found: pred.len(),
            });
        }
        if truth.len() != k {
            return Err(QuantizedError::DimMismatch {
                what: "truth target vector",
                expected: k,
                found: truth.len(),
            });
        }
        let mut best: (u128, u128) = (0, 1);
        for (j, ((&p, &t), &s)) in pred.iter().zip(truth).zip(scales).enumerate() {
            if walkin && (j == 1 || j == 2) {
                // An abstention makes no interval claim for this stage.
                // Still score every other answer in this draw. A finite
                // prediction with censored truth scores +infinity, ordered
                // after the finite scores below. Both count towards n.
                if p < 0 {
                    continue;
                }
                if t < 0 {
                    continue 'draw;
                }
            }
            let err = (i128::from(p) - i128::from(t)).unsigned_abs();
            let cand = (err, s as u128);
            if cmp_rational(cand, best) == Ordering::Greater {
                best = cand;
            }
        }
        scores.push(best);
    }

    let numer = u128::from(ALPHA_SCALE_PPM - alpha_ppm) * (n as u128 + 1);
    let rank = numer.div_ceil(u128::from(ALPHA_SCALE_PPM));
    if rank > scores.len() as u128 {
        return Ok(JointConformalBand {
            alpha_ppm,
            calibration_count: n,
            scales: scales.to_vec(),
            half_widths: vec![i64::MAX; k],
            unbounded: true,
        });
    }

    scores.sort_by(|&a, &b| cmp_rational(a, b));
    let (q_num, q_den) = scores[(rank - 1) as usize];

    let mut half_widths = Vec::with_capacity(k);
    let mut unbounded = false;
    for &s in scales {
        // q_num <= 2^64 - 1 and s <= 2^63 - 1, so q_num * s < 2^127 < u128::MAX.
        let raw_ceil = (q_num * (s as u128)).div_ceil(q_den);
        let padded = raw_ceil.saturating_add(1);
        match i64::try_from(padded) {
            Ok(hw) if hw < i64::MAX => half_widths.push(hw),
            _ => {
                unbounded = true;
                half_widths.push(i64::MAX);
            }
        }
    }
    if unbounded {
        half_widths.fill(i64::MAX);
    }

    Ok(JointConformalBand {
        alpha_ppm,
        calibration_count: n,
        scales: scales.to_vec(),
        half_widths,
        unbounded,
    })
}

/// Calibrate a joint multi-output split-conformal band directly from integer
/// residuals `r_{i,k} = y_{i,k} - y_hat_{i,k}` (same semantics as
/// [`calibrate_joint_conformal_from_pairs`] with `truth = 0`).
///
/// # Errors
/// [`QuantizedError`] on empty inputs, mismatched dimensions, non-positive
/// scales, or invalid `alpha_ppm`.
pub fn calibrate_joint_conformal_from_residuals(
    residuals: &[Vec<i64>],
    scales: &[i64],
    alpha_ppm: u32,
) -> Result<JointConformalBand, QuantizedError> {
    let zeros = vec![vec![0i64; scales.len()]; residuals.len()];
    calibrate_joint_conformal_from_pairs(residuals, &zeros, scales, alpha_ppm)
}

/// Pure-integer certify-or-escalate decision for quantized surrogates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantizedDecision {
    /// Query is inside the validity domain and every target band half-width is
    /// bounded and `<= decision_tolerances[k]`.
    UseSurrogate {
        /// Exact integer surrogate outputs `y_hat`.
        outputs: Vec<i64>,
        /// Certified per-target joint conformal half-widths `q_k`.
        half_widths: Vec<i64>,
    },
    /// Escalate to the certified physics solver.
    Escalate {
        /// Structured refusal/escalation reason.
        reason: String,
    },
}

/// Pure-integer mechanical certify-or-escalate gate for a quantized surrogate.
///
/// Uses the surrogate iff:
/// 1. `domain.in_validity_domain(query)?` is `true`,
/// 2. `!band.is_unbounded()`,
/// 3. every `decision_tolerances[k] >= 0` and `0 <= band.half_widths[k] <= decision_tolerances[k]`,
/// 4. `evaluator.evaluate_i64(domain, query)` succeeds without overflow.
///
/// Otherwise returns [`QuantizedDecision::Escalate`] (or propagates a hard
/// dimension/arithmetic error).
///
/// # Errors
/// [`QuantizedError`] if dimensions disagree or evaluation overflows `i128`/`i64`.
pub fn certify_or_escalate_quantized(
    domain: &IntegerBoxDomain,
    evaluator: &Q32PolynomialEvaluator,
    band: &JointConformalBand,
    query: &[i64],
    decision_tolerances: &[i64],
) -> Result<QuantizedDecision, QuantizedError> {
    if band.half_widths.len() != evaluator.output_dim() {
        return Err(QuantizedError::DimMismatch {
            what: "band half_widths",
            expected: evaluator.output_dim(),
            found: band.half_widths.len(),
        });
    }
    if decision_tolerances.len() != evaluator.output_dim() {
        return Err(QuantizedError::DimMismatch {
            what: "decision_tolerances",
            expected: evaluator.output_dim(),
            found: decision_tolerances.len(),
        });
    }
    if !domain.in_validity_domain(query)? {
        return Ok(QuantizedDecision::Escalate {
            reason: "query outside integer box / convex-hull validity domain".to_string(),
        });
    }
    if band.is_unbounded() {
        return Ok(QuantizedDecision::Escalate {
            reason: "joint conformal band is unbounded (insufficient calibration samples)"
                .to_string(),
        });
    }
    for (k, (&hw, &tol)) in band.half_widths.iter().zip(decision_tolerances).enumerate() {
        if tol < 0 {
            return Ok(QuantizedDecision::Escalate {
                reason: format!("decision tolerance for target {k} must be non-negative"),
            });
        }
        if hw < 0 || hw > tol {
            return Ok(QuantizedDecision::Escalate {
                reason: format!(
                    "target {k} conformal half-width {hw} exceeds decision tolerance {tol}"
                ),
            });
        }
    }
    let outputs = evaluator.evaluate_i64(domain, query)?;
    Ok(QuantizedDecision::UseSurrogate {
        outputs,
        half_widths: band.half_widths.clone(),
    })
}

/// Content-addressed certified quantized surrogate pack combining validity
/// domain, normalized Q32.32 evaluator, joint conformal band, and a
/// domain-separated BLAKE3 digest ([`PACK_DIGEST_DOMAIN`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantizedSurrogatePack {
    /// Integer box + half-space validity domain.
    pub domain: IntegerBoxDomain,
    /// Normalized Q32.32 evaluator.
    pub evaluator: Q32PolynomialEvaluator,
    /// Joint `L_inf` conformal calibration band.
    pub band: JointConformalBand,
    /// Canonical BLAKE3 content hash over domain, evaluator, and band.
    pub digest: ContentHash,
}

impl QuantizedSurrogatePack {
    /// Assemble a content-addressed pack and compute its canonical BLAKE3 digest.
    ///
    /// # Errors
    /// [`QuantizedError::DimMismatch`] if domain/evaluator/band dimensions disagree.
    pub fn seal(
        domain: IntegerBoxDomain,
        evaluator: Q32PolynomialEvaluator,
        band: JointConformalBand,
    ) -> Result<Self, QuantizedError> {
        if domain.dim() != evaluator.input_dim() {
            return Err(QuantizedError::DimMismatch {
                what: "pack input dimension",
                expected: domain.dim(),
                found: evaluator.input_dim(),
            });
        }
        if band.half_widths.len() != evaluator.output_dim() {
            return Err(QuantizedError::DimMismatch {
                what: "pack output dimension",
                expected: evaluator.output_dim(),
                found: band.half_widths.len(),
            });
        }
        let digest = Self::compute_digest(&domain, &evaluator, &band);
        Ok(Self {
            domain,
            evaluator,
            band,
            digest,
        })
    }

    /// Recompute the canonical BLAKE3 digest and confirm no field was tampered.
    #[must_use]
    pub fn verify_integrity(&self) -> bool {
        Self::compute_digest(&self.domain, &self.evaluator, &self.band) == self.digest
    }

    /// Run pure-integer certify-or-escalate on this pack (escalates immediately
    /// if integrity verification fails).
    ///
    /// # Errors
    /// [`QuantizedError`] on query/tolerance dimension mismatch or overflow.
    pub fn query(
        &self,
        x: &[i64],
        decision_tolerances: &[i64],
    ) -> Result<QuantizedDecision, QuantizedError> {
        if !self.verify_integrity() {
            return Ok(QuantizedDecision::Escalate {
                reason: "surrogate pack BLAKE3 digest verification failed".to_string(),
            });
        }
        certify_or_escalate_quantized(
            &self.domain,
            &self.evaluator,
            &self.band,
            x,
            decision_tolerances,
        )
    }

    fn compute_digest(
        domain: &IntegerBoxDomain,
        evaluator: &Q32PolynomialEvaluator,
        band: &JointConformalBand,
    ) -> ContentHash {
        let mut hasher = DomainHasher::new(PACK_DIGEST_DOMAIN);
        domain.update_hasher(&mut hasher);
        evaluator.update_hasher(&mut hasher);
        band.update_hasher(&mut hasher);
        hasher.finalize()
    }
}

/// Map a unit-cube coordinate `u ∈ [0, 1)` deterministically into integer `[min, max]`.
fn map_unit_to_i64(u: f64, min: i64, max: i64) -> i64 {
    if min == max {
        return min;
    }
    let clamped = u.clamp(0.0, 1.0 - f64::EPSILON);
    let span = (i128::from(max) - i128::from(min)) as f64;
    let offset = (clamped * (span + 1.0)).floor() as i128;
    let mapped = (i128::from(min) + offset).clamp(i128::from(min), i128::from(max));
    mapped as i64
}

/// Generate low-discrepancy QMC **training DOE** points inside `domain`'s box.
///
/// Uses Owen-scrambled [`Sobol`] when `d <= MAX_SOBOL_DIM` (`10`) and exact
/// CBC rank-1 [`Lattice::try_cbc`] when `d > MAX_SOBOL_DIM` (avoiding Sobol's
/// dimension panic while keeping low discrepancy in high dimensions).
///
/// **WARNING (Round-2 Physics #9):** QMC points are NOT exchangeable. Use this
/// function ONLY for training DOE; always generate conformal calibration points
/// with [`generate_calibration_iid`].
///
/// # Errors
/// [`QuantizedError`] on zero count, `n > u32::MAX`, or CBC admission failure.
pub fn generate_training_doe_qmc(
    domain: &IntegerBoxDomain,
    n: usize,
    seed: u64,
) -> Result<Vec<Vec<i64>>, QuantizedError> {
    if n == 0 {
        return Err(QuantizedError::Empty("training DOE count"));
    }
    let n_u32 = u32::try_from(n).map_err(|_| QuantizedError::ArithmeticOverflow)?;
    let d = domain.dim();
    let mut unit = vec![0.0f64; d];
    let mut points = Vec::with_capacity(n);

    if d <= MAX_SOBOL_DIM {
        let sobol = Sobol::scrambled(d, seed);
        for i in 0..n_u32 {
            sobol.point(i, &mut unit);
            let pt = unit
                .iter()
                .zip(domain.min())
                .zip(domain.max())
                .map(|((&u, &lo), &hi)| map_unit_to_i64(u, lo, hi))
                .collect();
            points.push(pt);
        }
    } else {
        let lattice = Lattice::try_cbc(n_u32, d, DEFAULT_CBC_BUDGET)
            .map_err(|err| QuantizedError::DoeGenerationFailed(format!("{err:?}")))?;
        // Apply a deterministic Cranley-Patterson random shift from Philox so
        // distinct seeds generate distinct shifted rank-1 lattices.
        let mut shift_stream = StreamKey {
            seed,
            kernel: 0x4342_4353, // "CBCS"
            tile: 0,
        }
        .stream();
        let shift: Vec<f64> = (0..d).map(|_| shift_stream.next_f64()).collect();
        for i in 0..n_u32 {
            lattice.point(i, &mut unit);
            let pt = unit
                .iter()
                .zip(&shift)
                .zip(domain.min())
                .zip(domain.max())
                .map(|(((&u, &s), &lo), &hi)| map_unit_to_i64((u + s).fract(), lo, hi))
                .collect();
            points.push(pt);
        }
    }

    Ok(points)
}

/// Draw an exact uniform `u128` in `0..=span` from a Philox [`fs_rand::Stream`].
fn draw_uniform_offset(stream: &mut fs_rand::Stream, span: u128) -> u128 {
    if span == 0 {
        return 0;
    }
    if let Ok(count) = u64::try_from(span + 1) {
        return u128::from(stream.next_below(count));
    }
    // Full-range u128 rejection sampling when span >= u64::MAX (zero float bias).
    let width = span.wrapping_add(1);
    if width == 0 {
        let hi = u128::from(stream.next_u64());
        let lo = u128::from(stream.next_u64());
        return (hi << 64) | lo;
    }
    let zone = u128::MAX - (u128::MAX % width);
    loop {
        let hi = u128::from(stream.next_u64());
        let lo = u128::from(stream.next_u64());
        let v = (hi << 64) | lo;
        if v < zone {
            return v % width;
        }
    }
}

/// Generate independent, exchangeable i.i.d. uniform integer points inside
/// `domain`'s box using counter-based Philox4x32-10 (`fs_rand::Stream`).
///
/// Use this sampler (NEVER QMC) for split-conformal calibration sets and
/// held-out coverage audits so finite-sample `(1 - alpha)` coverage holds.
///
/// # Errors
/// [`QuantizedError::Empty`] if `n == 0`.
pub fn generate_calibration_iid(
    domain: &IntegerBoxDomain,
    n: usize,
    seed: u64,
    stream_tile: u32,
) -> Result<Vec<Vec<i64>>, QuantizedError> {
    if n == 0 {
        return Err(QuantizedError::Empty("calibration sample count"));
    }
    let mut stream = StreamKey {
        seed,
        kernel: 0x434F_4E46, // "CONF"
        tile: stream_tile,
    }
    .stream();
    let d = domain.dim();
    let mut points = Vec::with_capacity(n);
    for _ in 0..n {
        let mut pt = Vec::with_capacity(d);
        for (&lo, &hi) in domain.min().iter().zip(domain.max()) {
            let span = (i128::from(hi) - i128::from(lo)) as u128;
            let offset = draw_uniform_offset(&mut stream, span);
            let value = (i128::from(lo) + offset as i128) as i64;
            pt.push(value);
        }
        points.push(pt);
    }
    Ok(points)
}

// ============================================================================
// KM7.1 Extensions: Rectilinear Lookup (d <= 5), FLDT Units, Law V-L16 Gate,
// Certified Wire Pack (fldt.physics.surrogate_pack.v1 JSON + FSSURPK\0 Binary)
// ============================================================================

/// Checked Q32.32 linear interpolation `v0 + round_half_to_even((v1 - v0) * t_q32 / 2^32)`
/// without intermediate `i128` overflow (zero `f64`).
fn lerp_q32_checked(v0: i128, v1: i128, t_q32: i128) -> Result<i128, QuantizedError> {
    if t_q32 == 0 {
        return Ok(v0);
    }
    if t_q32 == Q32_ONE {
        return Ok(v1);
    }
    let diff = v1
        .checked_sub(v0)
        .ok_or(QuantizedError::ArithmeticOverflow)?;
    let step = if let Some(prod) = diff.checked_mul(t_q32) {
        round_half_to_even_shr(prod, Q32_SHIFT)
    } else {
        // Exact split fallback when |diff| >= 2^95: diff = (hi << 32) + lo.
        let hi = diff >> Q32_SHIFT;
        let lo = diff - (hi << Q32_SHIFT);
        let hi_part = hi
            .checked_mul(t_q32)
            .ok_or(QuantizedError::ArithmeticOverflow)?;
        let lo_prod = lo
            .checked_mul(t_q32)
            .ok_or(QuantizedError::ArithmeticOverflow)?;
        let lo_part = round_half_to_even_shr(lo_prod, Q32_SHIFT);
        hi_part
            .checked_add(lo_part)
            .ok_or(QuantizedError::ArithmeticOverflow)?
    };
    v0.checked_add(step)
        .ok_or(QuantizedError::ArithmeticOverflow)
}

/// Pure-integer, zero-`f64`, checked-`i128` rectilinear piecewise-multilinear
/// lookup table evaluator for `1 <= d <= 5` inputs -> `K` integer outputs.
///
/// Grid values are stored in row-major order (last axis varies fastest), with
/// `output_dim` contiguous `i64` target values per vertex. Runtime evaluation
/// performs exact Q32.32 multilinear interpolation across the `2^d` enclosing
/// corners using round-half-to-even.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RectilinearLookupEvaluator {
    axes: Vec<Vec<i64>>,
    output_dim: usize,
    strides: Vec<usize>,
    /// Row-major grid vertex table of length `node_count * output_dim`.
    values: Vec<i64>,
    // Derived from the authenticated output names on sealing and readback.
    pub(crate) timing: Option<crate::walkin_spread::Timing>,
}

impl RectilinearLookupEvaluator {
    /// Validate and construct a rectilinear piecewise-multilinear lookup table.
    ///
    /// # Errors
    /// [`QuantizedError`] if `axes.len()` is not in `1..=5`, any axis has fewer
    /// than 2 strictly ascending knots, `output_dim == 0`, total vertex count
    /// exceeds [`MAX_RECTILINEAR_NODES`], or `values.len()` disagrees.
    pub fn new(
        axes: Vec<Vec<i64>>,
        output_dim: usize,
        values: Vec<i64>,
    ) -> Result<Self, QuantizedError> {
        let d = axes.len();
        if d == 0 || d > MAX_RECTILINEAR_DIM {
            return Err(QuantizedError::InvalidGrid(
                "rectilinear lookup table dimension must be in 1..=5",
            ));
        }
        if output_dim == 0 {
            return Err(QuantizedError::Empty("rectilinear output dimension"));
        }
        let mut total_nodes: usize = 1;
        for axis in &axes {
            if axis.len() < 2 {
                return Err(QuantizedError::InvalidGrid(
                    "each rectilinear axis must have at least 2 knots",
                ));
            }
            for win in axis.windows(2) {
                if win[0] >= win[1] {
                    return Err(QuantizedError::InvalidGrid(
                        "rectilinear axis knots must be strictly ascending",
                    ));
                }
            }
            total_nodes =
                total_nodes
                    .checked_mul(axis.len())
                    .ok_or(QuantizedError::InvalidGrid(
                        "rectilinear node count overflow",
                    ))?;
            if total_nodes > MAX_RECTILINEAR_NODES {
                return Err(QuantizedError::InvalidGrid(
                    "rectilinear node count exceeds MAX_RECTILINEAR_NODES",
                ));
            }
        }
        let expected_values =
            total_nodes
                .checked_mul(output_dim)
                .ok_or(QuantizedError::InvalidGrid(
                    "rectilinear value buffer overflow",
                ))?;
        if values.len() != expected_values {
            return Err(QuantizedError::DimMismatch {
                what: "rectilinear table values",
                expected: expected_values,
                found: values.len(),
            });
        }
        let mut strides = vec![1usize; d];
        for j in (0..d - 1).rev() {
            strides[j] = strides[j + 1] * axes[j + 1].len();
        }
        Ok(Self {
            axes,
            output_dim,
            strides,
            values,
            timing: None,
        })
    }

    /// Compile-time helper populating a rectilinear lookup table by evaluating
    /// `oracle` at every Cartesian vertex of `axes` in deterministic row-major
    /// order.
    ///
    /// # Errors
    /// [`QuantizedError`] if grid dimensions are invalid or `oracle` fails.
    pub fn from_oracle<F>(
        axes: Vec<Vec<i64>>,
        output_dim: usize,
        mut oracle: F,
    ) -> Result<Self, QuantizedError>
    where
        F: FnMut(&[i64]) -> Result<Vec<i64>, QuantizedError>,
    {
        let d = axes.len();
        if d == 0 || d > MAX_RECTILINEAR_DIM {
            return Err(QuantizedError::InvalidGrid(
                "rectilinear lookup table dimension must be in 1..=5",
            ));
        }
        if output_dim == 0 {
            return Err(QuantizedError::Empty("rectilinear output dimension"));
        }
        let mut total_nodes: usize = 1;
        for axis in &axes {
            if axis.len() < 2 {
                return Err(QuantizedError::InvalidGrid(
                    "each rectilinear axis must have at least 2 knots",
                ));
            }
            for win in axis.windows(2) {
                if win[0] >= win[1] {
                    return Err(QuantizedError::InvalidGrid(
                        "rectilinear axis knots must be strictly ascending",
                    ));
                }
            }
            total_nodes =
                total_nodes
                    .checked_mul(axis.len())
                    .ok_or(QuantizedError::InvalidGrid(
                        "rectilinear node count overflow",
                    ))?;
            if total_nodes > MAX_RECTILINEAR_NODES {
                return Err(QuantizedError::InvalidGrid(
                    "rectilinear node count exceeds MAX_RECTILINEAR_NODES",
                ));
            }
        }
        let mut values = Vec::with_capacity(total_nodes.checked_mul(output_dim).ok_or(
            QuantizedError::InvalidGrid("rectilinear value buffer overflow"),
        )?);
        let mut indices = vec![0usize; d];
        let mut point = vec![0i64; d];
        for _ in 0..total_nodes {
            for j in 0..d {
                point[j] = axes[j][indices[j]];
            }
            let y = oracle(&point)?;
            if y.len() != output_dim {
                return Err(QuantizedError::DimMismatch {
                    what: "oracle output",
                    expected: output_dim,
                    found: y.len(),
                });
            }
            values.extend_from_slice(&y);
            for j in (0..d).rev() {
                indices[j] += 1;
                if indices[j] < axes[j].len() {
                    break;
                }
                indices[j] = 0;
            }
        }
        Self::new(axes, output_dim, values)
    }

    /// Input dimension `d in 1..=5`.
    #[must_use]
    pub fn input_dim(&self) -> usize {
        self.axes.len()
    }

    /// Output dimension `K`.
    #[must_use]
    pub fn output_dim(&self) -> usize {
        self.output_dim
    }

    /// Per-axis strictly ascending integer knot vectors.
    #[must_use]
    pub fn axes(&self) -> &[Vec<i64>] {
        &self.axes
    }

    /// Row-major grid vertex table (`node_count * output_dim`).
    #[must_use]
    pub fn values(&self) -> &[i64] {
        &self.values
    }

    /// Total number of Cartesian grid vertices.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.values.len() / self.output_dim
    }

    /// Evaluate every output target in Q32.32 fixed-point using strictly checked
    /// `i128` multilinear interpolation (zero `f64`).
    ///
    /// # Errors
    /// [`QuantizedError`] on dimension mismatch, out-of-grid query, or overflow.
    pub fn evaluate_q32(&self, x: &[i64]) -> Result<Vec<i128>, QuantizedError> {
        let d = self.axes.len();
        if x.len() != d {
            return Err(QuantizedError::DimMismatch {
                what: "rectilinear query point",
                expected: d,
                found: x.len(),
            });
        }
        let mut lo_indices = [0usize; MAX_RECTILINEAR_DIM];
        let mut fracs_q32 = [0i128; MAX_RECTILINEAR_DIM];
        for j in 0..d {
            let ax = &self.axes[j];
            let xj = x[j];
            let ax_min = ax[0];
            let ax_max = ax[ax.len() - 1];
            if xj < ax_min || xj > ax_max {
                return Err(QuantizedError::OutOfGridBounds {
                    axis: j,
                    value: xj,
                    min: ax_min,
                    max: ax_max,
                });
            }
            let pos = ax.partition_point(|&knot| knot <= xj);
            let lo_idx = if pos == 0 {
                0
            } else if pos >= ax.len() {
                ax.len() - 2
            } else {
                pos - 1
            };
            lo_indices[j] = lo_idx;
            let lo_val = i128::from(ax[lo_idx]);
            let hi_val = i128::from(ax[lo_idx + 1]);
            let span = hi_val
                .checked_sub(lo_val)
                .ok_or(QuantizedError::ArithmeticOverflow)?;
            let delta = i128::from(xj)
                .checked_sub(lo_val)
                .ok_or(QuantizedError::ArithmeticOverflow)?;
            let scaled = delta
                .checked_mul(Q32_ONE)
                .ok_or(QuantizedError::ArithmeticOverflow)?;
            fracs_q32[j] = round_half_to_even_div(scaled, span)?;
        }

        let n_corners = 1usize << d;
        let mut corner_flat = [0usize; 1 << MAX_RECTILINEAR_DIM];
        let mut stages = None;
        for (mask, slot) in corner_flat.iter_mut().enumerate().take(n_corners) {
            let mut flat = 0usize;
            for j in 0..d {
                let bit = (mask >> j) & 1;
                flat += (lo_indices[j] + bit) * self.strides[j];
            }
            *slot = flat * self.output_dim;
            if let Some(layout) = self.timing {
                // A zero-weight neighbor at a knot cannot censor the knot.
                if (0..d).any(|j| {
                    let other = 1 - ((mask >> j) & 1);
                    self.axes[j][lo_indices[j] + other] == x[j]
                }) {
                    continue;
                }
                let entry = self.axes[2][lo_indices[2] + ((mask >> 2) & 1)];
                let row = &self.values[*slot..*slot + self.output_dim];
                stages = Some(layout.merge(stages, row, entry));
            }
        }

        let mut out = Vec::with_capacity(self.output_dim);
        let mut buf = [0i128; 1 << MAX_RECTILINEAR_DIM];
        for k in 0..self.output_dim {
            if let Some(status) = stages
                && (1..=2).contains(&k)
                && status[k - 1] < 0
            {
                out.push(i128::from(status[k - 1]) << Q32_SHIFT);
                continue;
            }
            for c in 0..n_corners {
                buf[c] = i128::from(self.values[corner_flat[c] + k]) << Q32_SHIFT;
            }
            let mut count = n_corners;
            for &tj in fracs_q32.iter().take(d) {
                let half = count >> 1;
                for p in 0..half {
                    buf[p] = lerp_q32_checked(buf[p * 2], buf[p * 2 + 1], tj)?;
                }
                count = half;
            }
            out.push(buf[0]);
        }
        Ok(out)
    }

    /// Evaluate every output target and round to integer target units (`i64`)
    /// using exact round-half-to-even (zero `f64`).
    ///
    /// # Errors
    /// [`QuantizedError`] on dimension mismatch, out-of-grid query, or overflow.
    pub fn evaluate_i64(&self, x: &[i64]) -> Result<Vec<i64>, QuantizedError> {
        let raw = self.evaluate_q32(x)?;
        let mut out = Vec::with_capacity(raw.len());
        for v in raw {
            let rounded = round_half_to_even_shr(v, Q32_SHIFT);
            out.push(i64::try_from(rounded).map_err(|_| QuantizedError::ArithmeticOverflow)?);
        }
        Ok(out)
    }
}

/// Unified pure-integer surrogate evaluator carried by [`FldtSurrogatePackV1`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantizedEvaluator {
    /// Rectilinear piecewise-multilinear lookup table (recommended for `d <= 5`).
    Rectilinear(RectilinearLookupEvaluator),
    /// Normalized Q32.32 linear/quadratic polynomial evaluator (for `d > 5` or
    /// compact POD-coefficient evaluators).
    Q32Polynomial(Q32PolynomialEvaluator),
}

impl QuantizedEvaluator {
    /// Input dimension `d`.
    #[must_use]
    pub fn input_dim(&self) -> usize {
        match self {
            Self::Rectilinear(r) => r.input_dim(),
            Self::Q32Polynomial(p) => p.input_dim(),
        }
    }

    /// Output dimension `K`.
    #[must_use]
    pub fn output_dim(&self) -> usize {
        match self {
            Self::Rectilinear(r) => r.output_dim(),
            Self::Q32Polynomial(p) => p.output_dim(),
        }
    }

    /// Evaluate every target in Q32.32 fixed-point using strictly checked `i128`.
    ///
    /// # Errors
    /// [`QuantizedError`] on dimension mismatch, out-of-grid query, or overflow.
    pub fn evaluate_q32(
        &self,
        domain: &IntegerBoxDomain,
        x: &[i64],
    ) -> Result<Vec<i128>, QuantizedError> {
        match self {
            Self::Rectilinear(r) => r.evaluate_q32(x),
            Self::Q32Polynomial(p) => p.evaluate_q32(domain, x),
        }
    }

    /// Evaluate every target in integer target units (`i64`) with round-half-to-even.
    ///
    /// # Errors
    /// [`QuantizedError`] on dimension mismatch, out-of-grid query, or overflow.
    pub fn evaluate_i64(
        &self,
        domain: &IntegerBoxDomain,
        x: &[i64],
    ) -> Result<Vec<i64>, QuantizedError> {
        match self {
            Self::Rectilinear(r) => r.evaluate_i64(x),
            Self::Q32Polynomial(p) => p.evaluate_i64(domain, x),
        }
    }
}

/// Canonical FLDT integer physical unit tags carried in `fldt.physics.surrogate_pack.v1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FldtUnit {
    /// Tenths of a degree Fahrenheit (`410` = `41.0 F`).
    DecidegF = 0,
    /// Milligrams (`1_000_000` = `1 kg`).
    Mg = 1,
    /// Parts per million (`1_000_000` = `100%`).
    Ppm = 2,
    /// Basis points (`10_000` = `100%`).
    Bps = 3,
    /// Milliseconds (`1_000` = `1 s`).
    Ms = 4,
    /// Watts (`1 W`).
    W = 5,
    /// British thermal units per hour (`Btu/hr`).
    BtuPerHr = 6,
    /// Integer count / discrete ordinal (e.g. pans, minutes, waves).
    Count = 7,
    /// Dimensionless scaled integer.
    Dimensionless = 8,
}

impl FldtUnit {
    /// Canonical JSON wire spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DecidegF => "DecidegF",
            Self::Mg => "Mg",
            Self::Ppm => "Ppm",
            Self::Bps => "Bps",
            Self::Ms => "ms",
            Self::W => "W",
            Self::BtuPerHr => "BtuPerHr",
            Self::Count => "Count",
            Self::Dimensionless => "Dimensionless",
        }
    }

    /// Parse canonical JSON wire spelling.
    #[must_use]
    pub fn from_wire_str(s: &str) -> Option<Self> {
        match s {
            "DecidegF" => Some(Self::DecidegF),
            "Mg" => Some(Self::Mg),
            "Ppm" => Some(Self::Ppm),
            "Bps" => Some(Self::Bps),
            "ms" => Some(Self::Ms),
            "W" => Some(Self::W),
            "BtuPerHr" => Some(Self::BtuPerHr),
            "Count" => Some(Self::Count),
            "Dimensionless" => Some(Self::Dimensionless),
            _ => None,
        }
    }

    /// Parse fixed binary tag byte.
    #[must_use]
    pub const fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::DecidegF),
            1 => Some(Self::Mg),
            2 => Some(Self::Ppm),
            3 => Some(Self::Bps),
            4 => Some(Self::Ms),
            5 => Some(Self::W),
            6 => Some(Self::BtuPerHr),
            7 => Some(Self::Count),
            8 => Some(Self::Dimensionless),
            _ => None,
        }
    }
}

/// Named input axis or output target descriptor with explicit FLDT integer unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AxisSpec {
    /// Canonical snake_case identifier (ASCII, OEM-clean, non-empty).
    pub name: String,
    /// Integer unit carried by this axis/target.
    pub unit: FldtUnit,
}

/// Former Law V-L16 OEM brand denylist, now empty: the owner lifted V-L16 on
/// 2026-11-28 so equipment can be named by make and model. [`assert_oem_clean`]
/// therefore refuses nothing for naming a brand.
pub const LAW_V_L16_OEM_DENYLIST: &[&str] = &[];

/// Enforce Law V-L16: reject any OEM brand token using case-insensitive ASCII
/// alphabetic word-boundary matching (so `"PreOperationalDesignScreen"` does not
/// false-positive on `"rational"` while `"ARCH-RATIONAL-COMBI"`, `"rational"`,
/// `"blodgett_cavity_temp"`, and `"ARCH-ALTO-SHAAM-HOLD"` are all refused).
///
/// # Errors
/// [`QuantizedError::OemBrandLeak`] naming the matched brand token and field.
pub fn assert_oem_clean(field: &str, text: &str) -> Result<(), QuantizedError> {
    let lower = text.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    for &token in LAW_V_L16_OEM_DENYLIST {
        let mut start = 0usize;
        while let Some(rel) = lower[start..].find(token) {
            let pos = start + rel;
            let end = pos + token.len();
            let left_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphabetic();
            let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphabetic();
            if left_ok && right_ok {
                return Err(QuantizedError::OemBrandLeak {
                    token,
                    field: field.to_string(),
                });
            }
            start = pos + 1;
        }
    }
    Ok(())
}

/// Validate `archetype_id` strictly against `^(NSF|ARCH)-[A-Z0-9-]+$` AND
/// Law V-L16 zero-OEM-brand policy.
///
/// # Errors
/// [`QuantizedError::InvalidArchetypeId`] or [`QuantizedError::OemBrandLeak`].
pub fn validate_archetype_id(id: &str) -> Result<(), QuantizedError> {
    let suffix = id
        .strip_prefix("NSF-")
        .or_else(|| id.strip_prefix("ARCH-"))
        .ok_or_else(|| QuantizedError::InvalidArchetypeId(id.to_string()))?;
    if suffix.is_empty()
        || id.len() > 128
        || !suffix
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'-')
    {
        return Err(QuantizedError::InvalidArchetypeId(id.to_string()));
    }
    assert_oem_clean("archetype_id", id)?;
    Ok(())
}

/// Validate canonical RFC-3339 UTC timestamp `YYYY-MM-DDTHH:MM:SSZ` (20 bytes)
/// so lexicographic expiry checks are exact and deterministic.
///
/// # Errors
/// [`QuantizedError::InvalidHeader`] on malformed timestamp.
pub fn validate_utc_timestamp(ts: &str) -> Result<(), QuantizedError> {
    let b = ts.as_bytes();
    if b.len() != 20
        || b[4] != b'-'
        || b[7] != b'-'
        || b[10] != b'T'
        || b[13] != b':'
        || b[16] != b':'
        || b[19] != b'Z'
    {
        return Err(QuantizedError::InvalidHeader(
            "UTC timestamp must match YYYY-MM-DDTHH:MM:SSZ",
        ));
    }
    let digit_slices = [
        &b[0..4],
        &b[5..7],
        &b[8..10],
        &b[11..13],
        &b[14..16],
        &b[17..19],
    ];
    for s in digit_slices {
        if !s.iter().all(u8::is_ascii_digit) {
            return Err(QuantizedError::InvalidHeader(
                "UTC timestamp contains non-digit field",
            ));
        }
    }
    let parse2 = |slice: &[u8]| -> u8 { (slice[0] - b'0') * 10 + (slice[1] - b'0') };
    let month = parse2(&b[5..7]);
    let day = parse2(&b[8..10]);
    let hour = parse2(&b[11..13]);
    let minute = parse2(&b[14..16]);
    let second = parse2(&b[17..19]);
    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || minute > 59
        || second > 59
    {
        return Err(QuantizedError::InvalidHeader(
            "UTC timestamp calendar field out of range",
        ));
    }
    Ok(())
}

fn validate_axis_name(name: &str) -> Result<(), QuantizedError> {
    if name.is_empty()
        || name.len() > 96
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(QuantizedError::InvalidHeader(
            "axis/target name must be 1..=96 ASCII alphanumeric/_/- characters",
        ));
    }
    assert_oem_clean("axis_name", name)
}

/// Complete FLDT contract header for `fldt.physics.surrogate_pack.v1` and
/// `FSSURPK\0` binary surrogate packs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FldtSurrogatePackHeader {
    /// Always [`SURROGATE_PACK_SCHEMA_ID`] (`"fldt.physics.surrogate_pack.v1"`).
    pub schema_id: String,
    /// Always [`SURROGATE_PACK_SCHEMA_VERSION`] (`1`).
    pub schema_version: u32,
    /// Anonymized equipment/process archetype (`^(NSF|ARCH)-[A-Z0-9-]+$`, Law V-L16 clean).
    pub archetype_id: String,
    /// Format-9 `EvidencePackage` Merkle root that produced this pack.
    pub source_package_merkle_root: [u8; 32],
    /// Always [`SURROGATE_PACK_COLOR`] (`"Estimated"`).
    pub color: String,
    /// Always [`SURROGATE_PACK_HACCP_DISCLAIMER`].
    pub haccp_disclaimer: String,
    /// Canonical UTC timestamp when calibration window opened (`YYYY-MM-DDTHH:MM:SSZ`).
    pub calibration_window_utc: String,
    /// Canonical UTC timestamp after which runtime queries fail closed (`> calibration_window_utc`).
    pub calibration_expiry_utc: String,
    /// Number of independent i.i.d. calibration trajectories used (`== band.calibration_count`).
    pub n_calibration: usize,
    /// Miscoverage in parts-per-million (`100_000` = 90%, `50_000` = 95%).
    pub alpha_ppm: u32,
    /// Whether the modeled food/assembly is deconstructable for transit.
    pub deconstructable_for_transit: bool,
    /// Named integer input axes (`len == domain.dim()`).
    pub inputs: Vec<AxisSpec>,
    /// Named integer output targets (`len == evaluator.output_dim()`).
    pub outputs: Vec<AxisSpec>,
}

impl FldtSurrogatePackHeader {
    /// Construct a contract-compliant header stamping mandatory `schema_id`,
    /// `schema_version = 1`, `color = "Estimated"`, and non-waivable
    /// `PreOperationalDesignScreen/NoRegulatoryCertification`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        archetype_id: impl Into<String>,
        source_package_merkle_root: [u8; 32],
        calibration_window_utc: impl Into<String>,
        calibration_expiry_utc: impl Into<String>,
        n_calibration: usize,
        alpha_ppm: u32,
        deconstructable_for_transit: bool,
        inputs: Vec<AxisSpec>,
        outputs: Vec<AxisSpec>,
    ) -> Result<Self, QuantizedError> {
        let header = Self {
            schema_id: SURROGATE_PACK_SCHEMA_ID.to_string(),
            schema_version: SURROGATE_PACK_SCHEMA_VERSION,
            archetype_id: archetype_id.into(),
            source_package_merkle_root,
            color: SURROGATE_PACK_COLOR.to_string(),
            haccp_disclaimer: SURROGATE_PACK_HACCP_DISCLAIMER.to_string(),
            calibration_window_utc: calibration_window_utc.into(),
            calibration_expiry_utc: calibration_expiry_utc.into(),
            n_calibration,
            alpha_ppm,
            deconstructable_for_transit,
            inputs,
            outputs,
        };
        header.validate()?;
        Ok(header)
    }

    /// Validate all header invariants, archetype regex, UTC window ordering,
    /// axis names, and Law V-L16 OEM denylist.
    ///
    /// # Errors
    /// [`QuantizedError`] on any contract violation.
    pub fn validate(&self) -> Result<(), QuantizedError> {
        if self.schema_id != SURROGATE_PACK_SCHEMA_ID {
            return Err(QuantizedError::InvalidHeader(
                "schema_id must equal fldt.physics.surrogate_pack.v1",
            ));
        }
        if self.schema_version != SURROGATE_PACK_SCHEMA_VERSION {
            return Err(QuantizedError::InvalidHeader("schema_version must equal 1"));
        }
        validate_archetype_id(&self.archetype_id)?;
        if self.color != SURROGATE_PACK_COLOR {
            return Err(QuantizedError::InvalidHeader(
                "surrogate pack color must always be Estimated",
            ));
        }
        if self.haccp_disclaimer != SURROGATE_PACK_HACCP_DISCLAIMER {
            return Err(QuantizedError::InvalidHeader(
                "haccp_disclaimer must equal PreOperationalDesignScreen/NoRegulatoryCertification",
            ));
        }
        validate_utc_timestamp(&self.calibration_window_utc)?;
        validate_utc_timestamp(&self.calibration_expiry_utc)?;
        if self.calibration_expiry_utc <= self.calibration_window_utc {
            return Err(QuantizedError::InvalidHeader(
                "calibration_expiry_utc must be strictly after calibration_window_utc",
            ));
        }
        if self.alpha_ppm == 0 || self.alpha_ppm >= ALPHA_SCALE_PPM {
            return Err(QuantizedError::InvalidAlphaPpm {
                alpha_ppm: self.alpha_ppm,
            });
        }
        if self.inputs.is_empty() {
            return Err(QuantizedError::Empty("header inputs"));
        }
        if self.outputs.is_empty() {
            return Err(QuantizedError::Empty("header outputs"));
        }
        for ax in &self.inputs {
            validate_axis_name(&ax.name)?;
        }
        for out in &self.outputs {
            validate_axis_name(&out.name)?;
        }
        Ok(())
    }
}

/// Complete certified wire surrogate pack (`fldt.physics.surrogate_pack.v1`
/// JSON & `FSSURPK\0` fixed little-endian binary) with bit-identical trailing
/// BLAKE3 digest under [`PACK_DIGEST_DOMAIN`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FldtSurrogatePackV1 {
    /// Contract header with archetype, Merkle root, units, expiry, and HACCP disclaimer.
    pub header: FldtSurrogatePackHeader,
    /// Integer bounding box + exact `i128` convex-hull half-spaces `A x <= b`.
    pub domain: IntegerBoxDomain,
    /// Pure-integer evaluator (`Rectilinear` for `d <= 5` or `Q32Polynomial` for `d > 5`).
    pub evaluator: QuantizedEvaluator,
    /// Joint `L_inf`-normalized exact-integer conformal calibration band.
    pub band: JointConformalBand,
    /// Trailing BLAKE3 content digest over canonical binary payload (`PACK_DIGEST_DOMAIN`).
    pub digest: ContentHash,
}

fn push_u32_le(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_u64_le(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_i64_le(buf: &mut Vec<u8>, v: i64) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_i128_le(buf: &mut Vec<u8>, v: i128) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_len_bytes(buf: &mut Vec<u8>, bytes: &[u8]) -> Result<(), QuantizedError> {
    let len = u32::try_from(bytes.len()).map_err(|_| QuantizedError::ArithmeticOverflow)?;
    push_u32_le(buf, len);
    buf.extend_from_slice(bytes);
    Ok(())
}

struct BinReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], QuantizedError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| QuantizedError::CodecError("binary read overflow".into()))?;
        if end > self.bytes.len() {
            return Err(QuantizedError::CodecError(
                "unexpected EOF in FSSURPK binary payload".into(),
            ));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, QuantizedError> {
        Ok(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, QuantizedError> {
        let mut arr = [0u8; 4];
        arr.copy_from_slice(self.take(4)?);
        Ok(u32::from_le_bytes(arr))
    }

    fn read_u64(&mut self) -> Result<u64, QuantizedError> {
        let mut arr = [0u8; 8];
        arr.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(arr))
    }

    fn read_i64(&mut self) -> Result<i64, QuantizedError> {
        let mut arr = [0u8; 8];
        arr.copy_from_slice(self.take(8)?);
        Ok(i64::from_le_bytes(arr))
    }

    fn read_i128(&mut self) -> Result<i128, QuantizedError> {
        let mut arr = [0u8; 16];
        arr.copy_from_slice(self.take(16)?);
        Ok(i128::from_le_bytes(arr))
    }

    fn read_string(&mut self, max_len: usize) -> Result<String, QuantizedError> {
        let len = self.read_u32()? as usize;
        if len > max_len {
            return Err(QuantizedError::CodecError(
                "binary string field exceeds maximum bound".into(),
            ));
        }
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(ToOwned::to_owned)
            .map_err(|_| QuantizedError::CodecError("invalid UTF-8 in binary string field".into()))
    }
}

fn encode_pack_payload(
    header: &FldtSurrogatePackHeader,
    domain: &IntegerBoxDomain,
    evaluator: &QuantizedEvaluator,
    band: &JointConformalBand,
) -> Result<Vec<u8>, QuantizedError> {
    let mut buf = Vec::with_capacity(512);
    buf.extend_from_slice(&SURROGATE_PACK_BINARY_MAGIC);
    push_u32_le(&mut buf, header.schema_version);
    push_len_bytes(&mut buf, header.schema_id.as_bytes())?;
    push_len_bytes(&mut buf, header.archetype_id.as_bytes())?;
    buf.extend_from_slice(&header.source_package_merkle_root);
    push_len_bytes(&mut buf, header.color.as_bytes())?;
    push_len_bytes(&mut buf, header.haccp_disclaimer.as_bytes())?;
    push_len_bytes(&mut buf, header.calibration_window_utc.as_bytes())?;
    push_len_bytes(&mut buf, header.calibration_expiry_utc.as_bytes())?;
    push_u64_le(&mut buf, header.n_calibration as u64);
    push_u32_le(&mut buf, header.alpha_ppm);
    buf.push(u8::from(header.deconstructable_for_transit));

    push_u32_le(
        &mut buf,
        u32::try_from(header.inputs.len()).map_err(|_| QuantizedError::ArithmeticOverflow)?,
    );
    for ax in &header.inputs {
        push_len_bytes(&mut buf, ax.name.as_bytes())?;
        buf.push(ax.unit as u8);
    }
    push_u32_le(
        &mut buf,
        u32::try_from(header.outputs.len()).map_err(|_| QuantizedError::ArithmeticOverflow)?,
    );
    for out in &header.outputs {
        push_len_bytes(&mut buf, out.name.as_bytes())?;
        buf.push(out.unit as u8);
    }

    // Domain
    push_u32_le(
        &mut buf,
        u32::try_from(domain.dim()).map_err(|_| QuantizedError::ArithmeticOverflow)?,
    );
    for &lo in domain.min() {
        push_i64_le(&mut buf, lo);
    }
    for &hi in domain.max() {
        push_i64_le(&mut buf, hi);
    }
    push_u32_le(
        &mut buf,
        u32::try_from(domain.half_spaces().len())
            .map_err(|_| QuantizedError::ArithmeticOverflow)?,
    );
    for hs in domain.half_spaces() {
        for &c in &hs.coeffs {
            push_i64_le(&mut buf, c);
        }
        push_i128_le(&mut buf, hs.rhs);
    }

    // Evaluator
    match evaluator {
        QuantizedEvaluator::Rectilinear(rect) => {
            buf.push(0u8);
            push_u32_le(&mut buf, rect.input_dim() as u32);
            push_u32_le(&mut buf, rect.output_dim() as u32);
            for ax in rect.axes() {
                push_u32_le(
                    &mut buf,
                    u32::try_from(ax.len()).map_err(|_| QuantizedError::ArithmeticOverflow)?,
                );
                for &k in ax {
                    push_i64_le(&mut buf, k);
                }
            }
            push_u32_le(
                &mut buf,
                u32::try_from(rect.values().len())
                    .map_err(|_| QuantizedError::ArithmeticOverflow)?,
            );
            for &v in rect.values() {
                push_i64_le(&mut buf, v);
            }
        }
        QuantizedEvaluator::Q32Polynomial(poly) => {
            buf.push(1u8);
            push_u32_le(&mut buf, poly.input_dim() as u32);
            push_u32_le(&mut buf, poly.output_dim() as u32);
            for target in poly.targets() {
                push_i128_le(&mut buf, target.bias_q32);
                push_u32_le(
                    &mut buf,
                    u32::try_from(target.linear_q32.len())
                        .map_err(|_| QuantizedError::ArithmeticOverflow)?,
                );
                for &w in &target.linear_q32 {
                    push_i128_le(&mut buf, w);
                }
                push_u32_le(
                    &mut buf,
                    u32::try_from(target.quadratic_q32.len())
                        .map_err(|_| QuantizedError::ArithmeticOverflow)?,
                );
                for &q in &target.quadratic_q32 {
                    push_i128_le(&mut buf, q);
                }
            }
        }
    }

    // Conformal band
    push_u32_le(&mut buf, band.alpha_ppm);
    push_u64_le(&mut buf, band.calibration_count as u64);
    buf.push(u8::from(band.unbounded));
    push_u32_le(
        &mut buf,
        u32::try_from(band.scales.len()).map_err(|_| QuantizedError::ArithmeticOverflow)?,
    );
    for &s in &band.scales {
        push_i64_le(&mut buf, s);
    }
    push_u32_le(
        &mut buf,
        u32::try_from(band.half_widths.len()).map_err(|_| QuantizedError::ArithmeticOverflow)?,
    );
    for &hw in &band.half_widths {
        push_i64_le(&mut buf, hw);
    }

    if buf.len() + 32 > MAX_PACK_WIRE_BYTES {
        return Err(QuantizedError::BudgetExceeded(
            "serialized surrogate pack exceeds 16 MiB wire cap",
        ));
    }
    Ok(buf)
}

fn push_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn hex_encode_32(bytes: &[u8; 32]) -> String {
    ContentHash(*bytes).to_hex()
}

fn parse_hex_32(s: &str, field: &'static str) -> Result<[u8; 32], QuantizedError> {
    ContentHash::from_hex(s).map(|h| h.0).ok_or_else(|| {
        QuantizedError::CodecError(format!("{field} must be 64 lowercase hex chars"))
    })
}

// --- Hand-rolled bounded RFC 8259 JSON parser (zero serde, zero f64!) ---

#[derive(Debug, Clone)]
enum PackJson {
    Bool(bool),
    Int(i128),
    Str(String),
    Array(Vec<PackJson>),
    Object(Vec<(String, PackJson)>),
}

struct PackJsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> PackJsonParser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            pos: 0,
        }
    }

    fn err(&self, msg: &str) -> QuantizedError {
        QuantizedError::CodecError(format!("JSON parse error at byte {}: {msg}", self.pos))
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), QuantizedError> {
        if self.peek() == Some(expected) {
            self.pos += 1;
            Ok(())
        } else {
            Err(self.err(&format!("expected '{}'", expected as char)))
        }
    }

    fn parse_string(&mut self) -> Result<String, QuantizedError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .peek()
                        .ok_or_else(|| self.err("unterminated escape sequence"))?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.pos + 4 > self.bytes.len() {
                                return Err(self.err("truncated \\uXXXX escape"));
                            }
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|_| self.err("invalid UTF-8 in \\u escape"))?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| self.err("invalid hex in \\u escape"))?;
                            let ch = char::from_u32(code)
                                .ok_or_else(|| self.err("invalid unicode scalar in \\u escape"))?;
                            self.pos += 4;
                            out.push(ch);
                        }
                        _ => return Err(self.err("unknown escape character")),
                    }
                }
                c if c < 0x20 => return Err(self.err("unescaped control character in string")),
                c if c < 0x80 => out.push(c as char),
                _ => {
                    // Multi-byte UTF-8 sequence starting at self.pos - 1.
                    let start = self.pos - 1;
                    while self.pos < self.bytes.len() && (self.bytes[self.pos] & 0xC0) == 0x80 {
                        self.pos += 1;
                    }
                    let s = std::str::from_utf8(&self.bytes[start..self.pos])
                        .map_err(|_| self.err("invalid UTF-8 sequence in string"))?;
                    out.push_str(s);
                }
            }
        }
        Err(self.err("unterminated string"))
    }

    fn parse_integer(&mut self) -> Result<i128, QuantizedError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let digit_start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == digit_start {
            return Err(self.err("expected integer literal"));
        }
        // Reject leading zero like 01 or -01 per RFC 8259.
        if self.pos - digit_start > 1 && self.bytes[digit_start] == b'0' {
            return Err(self.err("leading zero in integer literal"));
        }
        // Reject fractional/exponent float syntax strictly inside integer pack schema!
        if matches!(self.peek(), Some(b'.' | b'e' | b'E')) {
            return Err(self.err("floating-point numbers are forbidden in quantized integer pack"));
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| self.err("invalid UTF-8 in integer"))?;
        raw.parse::<i128>()
            .map_err(|_| self.err("integer literal exceeds i128 bounds"))
    }

    fn parse_value(&mut self, depth: usize) -> Result<PackJson, QuantizedError> {
        if depth > MAX_JSON_DEPTH {
            return Err(self.err("JSON nesting depth exceeds MAX_JSON_DEPTH (64)"));
        }
        self.skip_ws();
        let b = self.peek().ok_or_else(|| self.err("unexpected EOF"))?;
        match b {
            b'{' => {
                self.pos += 1;
                self.skip_ws();
                let mut entries: Vec<(String, PackJson)> = Vec::new();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(PackJson::Object(entries));
                }
                loop {
                    self.skip_ws();
                    let key = self.parse_string()?;
                    if entries.iter().any(|(k, _)| k == &key) {
                        return Err(self.err(&format!("duplicate object key `{key}`")));
                    }
                    self.skip_ws();
                    self.expect_byte(b':')?;
                    let val = self.parse_value(depth + 1)?;
                    entries.push((key, val));
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => {
                            self.pos += 1;
                        }
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(PackJson::Object(entries));
                        }
                        _ => return Err(self.err("expected ',' or '}' in object")),
                    }
                }
            }
            b'[' => {
                self.pos += 1;
                self.skip_ws();
                let mut items = Vec::new();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(PackJson::Array(items));
                }
                loop {
                    let val = self.parse_value(depth + 1)?;
                    items.push(val);
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => {
                            self.pos += 1;
                        }
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(PackJson::Array(items));
                        }
                        _ => return Err(self.err("expected ',' or ']' in array")),
                    }
                }
            }
            b'"' => Ok(PackJson::Str(self.parse_string()?)),
            b't' => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(PackJson::Bool(true))
                } else {
                    Err(self.err("invalid literal"))
                }
            }
            b'f' => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(PackJson::Bool(false))
                } else {
                    Err(self.err("invalid literal"))
                }
            }
            b'-' | b'0'..=b'9' => Ok(PackJson::Int(self.parse_integer()?)),
            _ => Err(self.err("unexpected token in quantized pack JSON")),
        }
    }
}

fn json_obj_get<'a>(
    entries: &'a [(String, PackJson)],
    key: &str,
) -> Result<&'a PackJson, QuantizedError> {
    entries
        .iter()
        .find_map(|(k, v)| (k == key).then_some(v))
        .ok_or_else(|| QuantizedError::CodecError(format!("missing required JSON key `{key}`")))
}

fn json_as_obj<'a>(v: &'a PackJson, ctx: &str) -> Result<&'a [(String, PackJson)], QuantizedError> {
    match v {
        PackJson::Object(m) => Ok(m.as_slice()),
        _ => Err(QuantizedError::CodecError(format!(
            "{ctx} must be an object"
        ))),
    }
}

fn json_as_arr<'a>(v: &'a PackJson, ctx: &str) -> Result<&'a [PackJson], QuantizedError> {
    match v {
        PackJson::Array(a) => Ok(a.as_slice()),
        _ => Err(QuantizedError::CodecError(format!(
            "{ctx} must be an array"
        ))),
    }
}

fn json_as_str<'a>(v: &'a PackJson, ctx: &str) -> Result<&'a str, QuantizedError> {
    match v {
        PackJson::Str(s) => Ok(s.as_str()),
        _ => Err(QuantizedError::CodecError(format!(
            "{ctx} must be a string"
        ))),
    }
}

fn json_as_bool(v: &PackJson, ctx: &str) -> Result<bool, QuantizedError> {
    match v {
        PackJson::Bool(b) => Ok(*b),
        _ => Err(QuantizedError::CodecError(format!(
            "{ctx} must be a boolean"
        ))),
    }
}

fn json_as_i128(v: &PackJson, ctx: &str) -> Result<i128, QuantizedError> {
    match v {
        PackJson::Int(n) => Ok(*n),
        _ => Err(QuantizedError::CodecError(format!(
            "{ctx} must be an integer"
        ))),
    }
}

fn json_as_i64(v: &PackJson, ctx: &str) -> Result<i64, QuantizedError> {
    let n = json_as_i128(v, ctx)?;
    i64::try_from(n).map_err(|_| QuantizedError::CodecError(format!("{ctx} out of i64 range")))
}

fn json_as_u32(v: &PackJson, ctx: &str) -> Result<u32, QuantizedError> {
    let n = json_as_i128(v, ctx)?;
    u32::try_from(n).map_err(|_| QuantizedError::CodecError(format!("{ctx} out of u32 range")))
}

fn json_as_usize(v: &PackJson, ctx: &str) -> Result<usize, QuantizedError> {
    let n = json_as_i128(v, ctx)?;
    usize::try_from(n).map_err(|_| QuantizedError::CodecError(format!("{ctx} out of usize range")))
}

fn json_as_i64_vec(v: &PackJson, ctx: &str) -> Result<Vec<i64>, QuantizedError> {
    let arr = json_as_arr(v, ctx)?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(json_as_i64(item, ctx)?);
    }
    Ok(out)
}

fn json_as_i128_vec(v: &PackJson, ctx: &str) -> Result<Vec<i128>, QuantizedError> {
    let arr = json_as_arr(v, ctx)?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(json_as_i128(item, ctx)?);
    }
    Ok(out)
}

fn check_allowed_keys(
    entries: &[(String, PackJson)],
    allowed: &[&str],
    ctx: &str,
) -> Result<(), QuantizedError> {
    for (k, _) in entries {
        if !allowed.contains(&k.as_str()) {
            return Err(QuantizedError::CodecError(format!(
                "unexpected JSON key `{k}` in {ctx}"
            )));
        }
    }
    Ok(())
}

impl FldtSurrogatePackV1 {
    /// Validate dimensions, header, Law V-L16 OEM gate, and seal the pack with
    /// its canonical domain-separated BLAKE3 digest ([`PACK_DIGEST_DOMAIN`]).
    ///
    /// # Errors
    /// [`QuantizedError`] on any contract, dimension, or OEM-brand violation.
    pub fn seal(
        header: FldtSurrogatePackHeader,
        domain: IntegerBoxDomain,
        mut evaluator: QuantizedEvaluator,
        band: JointConformalBand,
    ) -> Result<Self, QuantizedError> {
        header.validate()?;
        if domain.dim() != evaluator.input_dim() {
            return Err(QuantizedError::DimMismatch {
                what: "pack input dimension vs evaluator",
                expected: domain.dim(),
                found: evaluator.input_dim(),
            });
        }
        if header.inputs.len() != domain.dim() {
            return Err(QuantizedError::DimMismatch {
                what: "header inputs vs domain",
                expected: domain.dim(),
                found: header.inputs.len(),
            });
        }
        if header.outputs.len() != evaluator.output_dim() {
            return Err(QuantizedError::DimMismatch {
                what: "header outputs vs evaluator",
                expected: evaluator.output_dim(),
                found: header.outputs.len(),
            });
        }
        if band.half_widths.len() != evaluator.output_dim() {
            return Err(QuantizedError::DimMismatch {
                what: "band half_widths vs evaluator",
                expected: evaluator.output_dim(),
                found: band.half_widths.len(),
            });
        }
        if header.n_calibration != band.calibration_count {
            return Err(QuantizedError::InvalidHeader(
                "header n_calibration must match band.calibration_count",
            ));
        }
        if header.alpha_ppm != band.alpha_ppm {
            return Err(QuantizedError::InvalidHeader(
                "header alpha_ppm must match band.alpha_ppm",
            ));
        }
        if band.half_widths.iter().any(|&hw| hw < 0) {
            return Err(QuantizedError::InvalidHeader(
                "band half_widths must be non-negative",
            ));
        }
        if band.unbounded && band.half_widths.iter().any(|&hw| hw != i64::MAX) {
            return Err(QuantizedError::InvalidHeader(
                "unbounded band must stamp i64::MAX on every target half-width",
            ));
        }
        // For rectilinear evaluators, verify grid axes span at least the declared box domain.
        if let QuantizedEvaluator::Rectilinear(rect) = &evaluator {
            for (axis, (knots, (&lo, &hi))) in rect
                .axes()
                .iter()
                .zip(domain.min().iter().zip(domain.max()))
                .enumerate()
            {
                if knots[0] > lo || knots[knots.len() - 1] < hi {
                    return Err(QuantizedError::InvalidBounds {
                        axis,
                        min: lo,
                        max: hi,
                    });
                }
            }
        }
        let timing = crate::walkin_spread::Timing::layout(&header.inputs, &header.outputs)?;
        if let QuantizedEvaluator::Rectilinear(rect) = &mut evaluator {
            rect.timing = timing;
        } else if timing.is_some() {
            return Err(QuantizedError::InvalidGrid("walk-in timing needs a grid"));
        }
        let payload = encode_pack_payload(&header, &domain, &evaluator, &band)?;
        let digest = hash_domain(PACK_DIGEST_DOMAIN, &payload);
        Ok(Self {
            header,
            domain,
            evaluator,
            band,
            digest,
        })
    }

    /// Whether this grid has the walk-in cooling stage layout, including
    /// legacy packs. Use the typed assessment to preserve missing events
    /// and enforce its decision tolerances.
    #[must_use]
    pub fn has_walkin_timing(&self) -> bool {
        matches!(&self.evaluator, QuantizedEvaluator::Rectilinear(r) if r.timing.is_some())
    }

    // A grid reconstructed from raw values has no event semantics until sealed.
    // The wire bytes cover the axes and values, not this derived runtime field.
    fn timing_matches_header(&self) -> bool {
        let actual = match &self.evaluator {
            QuantizedEvaluator::Rectilinear(rect) => rect.timing,
            _ => None,
        };
        crate::walkin_spread::Timing::layout(&self.header.inputs, &self.header.outputs)
            .is_ok_and(|expected| actual == expected)
    }

    /// Recompute the canonical BLAKE3 digest and check the derived event layout.
    #[must_use]
    pub fn verify_integrity(&self) -> bool {
        if self.header.validate().is_err() || !self.timing_matches_header() {
            return false;
        }
        match encode_pack_payload(&self.header, &self.domain, &self.evaluator, &self.band) {
            Ok(payload) => hash_domain(PACK_DIGEST_DOMAIN, &payload) == self.digest,
            Err(_) => false,
        }
    }

    /// Pure-integer certify-or-escalate query enforcing:
    /// 1. BLAKE3 integrity verification,
    /// 2. Optional UTC expiry check (`now_utc <= calibration_expiry_utc`),
    /// 3. Exact `i128` box + `A x <= b` convex-hull membership,
    /// 4. Bounded joint conformal half-widths `<= decision_tolerances`,
    /// 5. Pure checked `i128` evaluation (zero `f64`).
    ///
    /// # Errors
    /// [`QuantizedError`] on dimension mismatch or arithmetic overflow.
    pub fn query_at_utc(
        &self,
        x: &[i64],
        decision_tolerances: &[i64],
        now_utc: Option<&str>,
    ) -> Result<QuantizedDecision, QuantizedError> {
        if decision_tolerances.len() != self.evaluator.output_dim() {
            return Err(QuantizedError::DimMismatch {
                what: "decision_tolerances",
                expected: self.evaluator.output_dim(),
                found: decision_tolerances.len(),
            });
        }
        if !self.verify_integrity() {
            return Ok(QuantizedDecision::Escalate {
                reason: "surrogate pack BLAKE3 integrity check failed".to_string(),
            });
        }
        self.query_preverified_at_utc(x, decision_tolerances, now_utc)
    }

    /// High-throughput pure-integer certify-or-escalate query for callers holding
    /// an already-sealed or wire-verified [`FldtSurrogatePackV1`] (from
    /// [`Self::seal`], [`Self::from_canonical_json`], [`Self::from_binary`], or
    /// [`Self::verify_integrity`]).
    ///
    /// Enforces header contract invariants, optional UTC expiry, exact `i128`
    /// box + `A x <= b` convex-hull membership, bounded joint conformal
    /// half-widths, and checked `i128` evaluation without re-encoding and
    /// re-hashing the full pack payload on every call.
    ///
    /// # Errors
    /// [`QuantizedError`] on dimension mismatch or arithmetic overflow.
    pub fn query_preverified_at_utc(
        &self,
        x: &[i64],
        decision_tolerances: &[i64],
        now_utc: Option<&str>,
    ) -> Result<QuantizedDecision, QuantizedError> {
        let decision = self.query_fields(x, decision_tolerances, now_utc)?;
        if let QuantizedDecision::UseSurrogate { outputs, .. } = &decision
            && self.has_walkin_timing()
            && (outputs[1] < 0 || outputs[2] < 0)
        {
            return Ok(QuantizedDecision::Escalate {
                reason: crate::walkin_spread::timing_refusal(outputs),
            });
        }
        Ok(decision)
    }

    // The typed walk-in reader can still use peak and load when a stage
    // is unavailable. Generic callers must never receive a code as time.
    pub(crate) fn query_fields(
        &self,
        x: &[i64],
        decision_tolerances: &[i64],
        now_utc: Option<&str>,
    ) -> Result<QuantizedDecision, QuantizedError> {
        if decision_tolerances.len() != self.evaluator.output_dim() {
            return Err(QuantizedError::DimMismatch {
                what: "decision_tolerances",
                expected: self.evaluator.output_dim(),
                found: decision_tolerances.len(),
            });
        }
        if self.header.schema_id != SURROGATE_PACK_SCHEMA_ID
            || self.header.schema_version != SURROGATE_PACK_SCHEMA_VERSION
            || self.header.color != SURROGATE_PACK_COLOR
            || self.header.haccp_disclaimer != SURROGATE_PACK_HACCP_DISCLAIMER
            || !self.timing_matches_header()
        {
            return Ok(QuantizedDecision::Escalate {
                reason: "surrogate pack header contract invariant failed".to_string(),
            });
        }
        if let Some(now) = now_utc {
            if validate_utc_timestamp(now).is_err() {
                return Ok(QuantizedDecision::Escalate {
                    reason: "invalid UTC query timestamp".to_string(),
                });
            }
            if now > self.header.calibration_expiry_utc.as_str() {
                return Ok(QuantizedDecision::Escalate {
                    reason: format!(
                        "surrogate pack calibration expired at {} (query at {now})",
                        self.header.calibration_expiry_utc
                    ),
                });
            }
        }
        if !self.domain.in_validity_domain(x)? {
            return Ok(QuantizedDecision::Escalate {
                reason: "query outside integer box / convex-hull validity domain".to_string(),
            });
        }
        if self.band.is_unbounded() {
            return Ok(QuantizedDecision::Escalate {
                reason: "joint conformal band is unbounded (insufficient calibration samples)"
                    .to_string(),
            });
        }
        for (k, (&hw, &tol)) in self
            .band
            .half_widths
            .iter()
            .zip(decision_tolerances)
            .enumerate()
        {
            if tol < 0 {
                return Ok(QuantizedDecision::Escalate {
                    reason: format!("decision tolerance for target {k} must be non-negative"),
                });
            }
            if hw < 0 || hw > tol {
                return Ok(QuantizedDecision::Escalate {
                    reason: format!(
                        "target {k} conformal half-width {hw} exceeds decision tolerance {tol}"
                    ),
                });
            }
        }
        let outputs = self.evaluator.evaluate_i64(&self.domain, x)?;
        Ok(QuantizedDecision::UseSurrogate {
            outputs,
            half_widths: self.band.half_widths.clone(),
        })
    }

    /// Convenience wrapper over [`Self::query_at_utc`] without an external clock.
    ///
    /// # Errors
    /// [`QuantizedError`] on dimension mismatch or arithmetic overflow.
    pub fn query(
        &self,
        x: &[i64],
        decision_tolerances: &[i64],
    ) -> Result<QuantizedDecision, QuantizedError> {
        self.query_at_utc(x, decision_tolerances, None)
    }

    /// Serialize to fixed little-endian `FSSURPK\0` binary format with trailing
    /// 32-byte BLAKE3 digest.
    ///
    /// # Errors
    /// [`QuantizedError`] on integrity failure, OEM brand leak, or size cap.
    pub fn to_binary(&self) -> Result<Vec<u8>, QuantizedError> {
        if !self.verify_integrity() {
            return Err(QuantizedError::DigestMismatch);
        }
        let mut payload =
            encode_pack_payload(&self.header, &self.domain, &self.evaluator, &self.band)?;
        payload.extend_from_slice(self.digest.as_bytes());
        Ok(payload)
    }

    /// Strictly deserialize and verify a `FSSURPK\0` binary surrogate pack.
    ///
    /// # Errors
    /// [`QuantizedError`] on bad magic, truncation, trailing bytes, invalid
    /// header/OEM leak, or BLAKE3 digest mismatch.
    #[allow(clippy::too_many_lines)]
    pub fn from_binary(bytes: &[u8]) -> Result<Self, QuantizedError> {
        if bytes.len() > MAX_PACK_WIRE_BYTES {
            return Err(QuantizedError::BudgetExceeded(
                "FSSURPK binary payload exceeds 16 MiB cap",
            ));
        }
        if bytes.len() < 8 + 4 + 32 {
            return Err(QuantizedError::CodecError(
                "FSSURPK binary payload too short".into(),
            ));
        }
        let (body, tail) = bytes.split_at(bytes.len() - 32);
        let expected_digest = hash_domain(PACK_DIGEST_DOMAIN, body);
        if expected_digest.as_bytes() != tail {
            return Err(QuantizedError::DigestMismatch);
        }

        let mut rd = BinReader::new(body);
        if rd.take(8)? != SURROGATE_PACK_BINARY_MAGIC {
            return Err(QuantizedError::CodecError(
                "invalid binary magic (expected FSSURPK\\0)".into(),
            ));
        }
        let schema_version = rd.read_u32()?;
        let schema_id = rd.read_string(128)?;
        let archetype_id = rd.read_string(128)?;
        let mut merkle_root = [0u8; 32];
        merkle_root.copy_from_slice(rd.take(32)?);
        let color = rd.read_string(64)?;
        let haccp_disclaimer = rd.read_string(128)?;
        let calibration_window_utc = rd.read_string(64)?;
        let calibration_expiry_utc = rd.read_string(64)?;
        let n_calibration = usize::try_from(rd.read_u64()?)
            .map_err(|_| QuantizedError::CodecError("n_calibration overflow".into()))?;
        let alpha_ppm = rd.read_u32()?;
        let deconstructable_for_transit = match rd.read_u8()? {
            0 => false,
            1 => true,
            _ => {
                return Err(QuantizedError::CodecError(
                    "invalid boolean byte for deconstructable_for_transit".into(),
                ));
            }
        };

        let n_in = rd.read_u32()? as usize;
        if n_in == 0 || n_in > 4096 {
            return Err(QuantizedError::CodecError(
                "invalid input axis count".into(),
            ));
        }
        let mut inputs = Vec::with_capacity(n_in);
        for _ in 0..n_in {
            let name = rd.read_string(128)?;
            let unit = FldtUnit::from_u8(rd.read_u8()?)
                .ok_or_else(|| QuantizedError::CodecError("invalid input unit tag".into()))?;
            inputs.push(AxisSpec { name, unit });
        }
        let n_out = rd.read_u32()? as usize;
        if n_out == 0 || n_out > 4096 {
            return Err(QuantizedError::CodecError(
                "invalid output target count".into(),
            ));
        }
        let mut outputs = Vec::with_capacity(n_out);
        for _ in 0..n_out {
            let name = rd.read_string(128)?;
            let unit = FldtUnit::from_u8(rd.read_u8()?)
                .ok_or_else(|| QuantizedError::CodecError("invalid output unit tag".into()))?;
            outputs.push(AxisSpec { name, unit });
        }

        let header = FldtSurrogatePackHeader {
            schema_id,
            schema_version,
            archetype_id,
            source_package_merkle_root: merkle_root,
            color,
            haccp_disclaimer,
            calibration_window_utc,
            calibration_expiry_utc,
            n_calibration,
            alpha_ppm,
            deconstructable_for_transit,
            inputs,
            outputs,
        };
        header.validate()?;

        // Domain
        let dom_dim = rd.read_u32()? as usize;
        if dom_dim != n_in {
            return Err(QuantizedError::DimMismatch {
                what: "binary domain dim",
                expected: n_in,
                found: dom_dim,
            });
        }
        let mut min = Vec::with_capacity(dom_dim);
        for _ in 0..dom_dim {
            min.push(rd.read_i64()?);
        }
        let mut max = Vec::with_capacity(dom_dim);
        for _ in 0..dom_dim {
            max.push(rd.read_i64()?);
        }
        let n_hs = rd.read_u32()? as usize;
        if n_hs > 8192 {
            return Err(QuantizedError::CodecError("too many half-spaces".into()));
        }
        let mut half_spaces = Vec::with_capacity(n_hs);
        for _ in 0..n_hs {
            let mut coeffs = Vec::with_capacity(dom_dim);
            for _ in 0..dom_dim {
                coeffs.push(rd.read_i64()?);
            }
            let rhs = rd.read_i128()?;
            half_spaces.push(IntegerHalfSpace { coeffs, rhs });
        }
        let domain = IntegerBoxDomain::new(min, max, half_spaces)?;

        // Evaluator
        let eval_tag = rd.read_u8()?;
        let evaluator = match eval_tag {
            0 => {
                let d = rd.read_u32()? as usize;
                let k = rd.read_u32()? as usize;
                if d == 0 || d > MAX_RECTILINEAR_DIM {
                    return Err(QuantizedError::InvalidGrid(
                        "binary rectilinear dim out of 1..=5",
                    ));
                }
                let mut axes = Vec::with_capacity(d);
                for _ in 0..d {
                    let len = rd.read_u32()? as usize;
                    if !(2..=MAX_RECTILINEAR_NODES).contains(&len) {
                        return Err(QuantizedError::InvalidGrid(
                            "invalid binary axis knot count",
                        ));
                    }
                    let mut ax = Vec::with_capacity(len);
                    for _ in 0..len {
                        ax.push(rd.read_i64()?);
                    }
                    axes.push(ax);
                }
                let val_len = rd.read_u32()? as usize;
                let remaining = body.len().saturating_sub(rd.pos);
                if val_len > MAX_RECTILINEAR_NODES.saturating_mul(k.max(1))
                    || val_len.saturating_mul(8) > remaining
                {
                    return Err(QuantizedError::InvalidGrid(
                        "binary rectilinear table too large",
                    ));
                }
                let mut values = Vec::with_capacity(val_len);
                for _ in 0..val_len {
                    values.push(rd.read_i64()?);
                }
                QuantizedEvaluator::Rectilinear(RectilinearLookupEvaluator::new(axes, k, values)?)
            }
            1 => {
                let d = rd.read_u32()? as usize;
                let k = rd.read_u32()? as usize;
                if d == 0 || k == 0 || d > 4096 || k > 4096 {
                    return Err(QuantizedError::CodecError(
                        "invalid Q32 polynomial dimensions".into(),
                    ));
                }
                let mut targets = Vec::with_capacity(k);
                for _ in 0..k {
                    let bias_q32 = rd.read_i128()?;
                    let lin_len = rd.read_u32()? as usize;
                    if lin_len != d {
                        return Err(QuantizedError::DimMismatch {
                            what: "binary linear_q32",
                            expected: d,
                            found: lin_len,
                        });
                    }
                    let mut linear_q32 = Vec::with_capacity(lin_len);
                    for _ in 0..lin_len {
                        linear_q32.push(rd.read_i128()?);
                    }
                    let quad_len = rd.read_u32()? as usize;
                    let quad_max = quadratic_term_count(d).unwrap_or(0);
                    if quad_len != 0 && quad_len != quad_max {
                        return Err(QuantizedError::DimMismatch {
                            what: "binary quadratic_q32",
                            expected: quad_max,
                            found: quad_len,
                        });
                    }
                    let mut quadratic_q32 = Vec::with_capacity(quad_len);
                    for _ in 0..quad_len {
                        quadratic_q32.push(rd.read_i128()?);
                    }
                    targets.push(Q32TargetModel {
                        bias_q32,
                        linear_q32,
                        quadratic_q32,
                    });
                }
                QuantizedEvaluator::Q32Polynomial(Q32PolynomialEvaluator::new(d, targets)?)
            }
            _ => {
                return Err(QuantizedError::CodecError(
                    "unknown binary evaluator tag".into(),
                ));
            }
        };

        // Conformal band
        let band_alpha = rd.read_u32()?;
        let band_n = usize::try_from(rd.read_u64()?)
            .map_err(|_| QuantizedError::CodecError("band calibration_count overflow".into()))?;
        let unbounded = match rd.read_u8()? {
            0 => false,
            1 => true,
            _ => {
                return Err(QuantizedError::CodecError(
                    "invalid boolean byte for band.unbounded".into(),
                ));
            }
        };
        let s_len = rd.read_u32()? as usize;
        if s_len != n_out {
            return Err(QuantizedError::DimMismatch {
                what: "binary band scales",
                expected: n_out,
                found: s_len,
            });
        }
        let mut scales = Vec::with_capacity(s_len);
        for target in 0..s_len {
            let s = rd.read_i64()?;
            if s <= 0 {
                return Err(QuantizedError::InvalidScale { target, scale: s });
            }
            scales.push(s);
        }
        let hw_len = rd.read_u32()? as usize;
        if hw_len != n_out {
            return Err(QuantizedError::DimMismatch {
                what: "binary band half_widths",
                expected: n_out,
                found: hw_len,
            });
        }
        let mut half_widths = Vec::with_capacity(hw_len);
        for _ in 0..hw_len {
            half_widths.push(rd.read_i64()?);
        }
        if rd.pos != body.len() {
            return Err(QuantizedError::CodecError(
                "trailing unparsed bytes inside FSSURPK body".into(),
            ));
        }

        let band = JointConformalBand {
            alpha_ppm: band_alpha,
            calibration_count: band_n,
            scales,
            half_widths,
            unbounded,
        };
        let pack = Self::seal(header, domain, evaluator, band)?;
        if pack.digest != expected_digest {
            return Err(QuantizedError::DigestMismatch);
        }
        Ok(pack)
    }

    /// Serialize to deterministic, sorted-key canonical JSON (`fldt.physics.surrogate_pack.v1`,
    /// zero `serde`, zero floats, Law V-L16 scanned).
    ///
    /// # Errors
    /// [`QuantizedError`] on integrity mismatch, OEM brand leak, or size cap.
    #[allow(clippy::too_many_lines)]
    pub fn to_canonical_json(&self) -> Result<String, QuantizedError> {
        if !self.verify_integrity() {
            return Err(QuantizedError::DigestMismatch);
        }
        let mut out = String::with_capacity(2048);
        // Top-level keys in strict lexicographic order:
        // alpha_ppm, archetype_id, band, calibration_expiry_utc,
        // calibration_window_utc, color, deconstructable_for_transit, digest,
        // domain, evaluator, haccp_disclaimer, inputs, n_calibration, outputs,
        // schema_id, schema_version, source_package_merkle_root
        let _ = write!(
            out,
            "{{\"alpha_ppm\":{},\"archetype_id\":",
            self.header.alpha_ppm
        );
        push_json_escaped(&mut out, &self.header.archetype_id);

        // band (sorted keys: alpha_ppm, calibration_count, half_widths, scales, unbounded)
        let _ = write!(
            out,
            ",\"band\":{{\"alpha_ppm\":{},\"calibration_count\":{},\"half_widths\":[",
            self.band.alpha_ppm, self.band.calibration_count
        );
        for (i, &hw) in self.band.half_widths.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{hw}");
        }
        out.push_str("],\"scales\":[");
        for (i, &s) in self.band.scales.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{s}");
        }
        let _ = write!(out, "],\"unbounded\":{}}}", self.band.unbounded);

        out.push_str(",\"calibration_expiry_utc\":");
        push_json_escaped(&mut out, &self.header.calibration_expiry_utc);
        out.push_str(",\"calibration_window_utc\":");
        push_json_escaped(&mut out, &self.header.calibration_window_utc);
        out.push_str(",\"color\":");
        push_json_escaped(&mut out, &self.header.color);
        let _ = write!(
            out,
            ",\"deconstructable_for_transit\":{},\"digest\":",
            self.header.deconstructable_for_transit
        );
        push_json_escaped(&mut out, &self.digest.to_hex());

        // domain (sorted keys: half_spaces, max, min)
        out.push_str(",\"domain\":{\"half_spaces\":[");
        for (i, hs) in self.domain.half_spaces().iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"coeffs\":[");
            for (j, &c) in hs.coeffs.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{c}");
            }
            let _ = write!(out, "],\"rhs\":{}}}", hs.rhs);
        }
        out.push_str("],\"max\":[");
        for (i, &v) in self.domain.max().iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{v}");
        }
        out.push_str("],\"min\":[");
        for (i, &v) in self.domain.min().iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{v}");
        }
        out.push_str("]}");

        // evaluator (sorted keys per variant)
        out.push_str(",\"evaluator\":");
        match &self.evaluator {
            QuantizedEvaluator::Rectilinear(rect) => {
                // axes, kind, output_dim, values
                out.push_str("{\"axes\":[");
                for (i, ax) in rect.axes().iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('[');
                    for (j, &k) in ax.iter().enumerate() {
                        if j > 0 {
                            out.push(',');
                        }
                        let _ = write!(out, "{k}");
                    }
                    out.push(']');
                }
                let _ = write!(
                    out,
                    "],\"kind\":\"rectilinear\",\"output_dim\":{},\"values\":[",
                    rect.output_dim()
                );
                for (i, &v) in rect.values().iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "{v}");
                }
                out.push_str("]}");
            }
            QuantizedEvaluator::Q32Polynomial(poly) => {
                // input_dim, kind, targets
                let _ = write!(
                    out,
                    "{{\"input_dim\":{},\"kind\":\"q32_polynomial\",\"targets\":[",
                    poly.input_dim()
                );
                for (i, t) in poly.targets().iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    // bias_q32, linear_q32, quadratic_q32
                    let _ = write!(out, "{{\"bias_q32\":{},\"linear_q32\":[", t.bias_q32);
                    for (j, &w) in t.linear_q32.iter().enumerate() {
                        if j > 0 {
                            out.push(',');
                        }
                        let _ = write!(out, "{w}");
                    }
                    out.push_str("],\"quadratic_q32\":[");
                    for (j, &q) in t.quadratic_q32.iter().enumerate() {
                        if j > 0 {
                            out.push(',');
                        }
                        let _ = write!(out, "{q}");
                    }
                    out.push_str("]}");
                }
                out.push_str("]}");
            }
        }

        out.push_str(",\"haccp_disclaimer\":");
        push_json_escaped(&mut out, &self.header.haccp_disclaimer);
        out.push_str(",\"inputs\":[");
        for (i, ax) in self.header.inputs.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":");
            push_json_escaped(&mut out, &ax.name);
            out.push_str(",\"unit\":");
            push_json_escaped(&mut out, ax.unit.as_str());
            out.push('}');
        }
        let _ = write!(
            out,
            "],\"n_calibration\":{},\"outputs\":[",
            self.header.n_calibration
        );
        for (i, ax) in self.header.outputs.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":");
            push_json_escaped(&mut out, &ax.name);
            out.push_str(",\"unit\":");
            push_json_escaped(&mut out, ax.unit.as_str());
            out.push('}');
        }
        out.push_str("],\"schema_id\":");
        push_json_escaped(&mut out, &self.header.schema_id);
        let _ = write!(
            out,
            ",\"schema_version\":{},\"source_package_merkle_root\":",
            self.header.schema_version
        );
        push_json_escaped(
            &mut out,
            &hex_encode_32(&self.header.source_package_merkle_root),
        );
        out.push('}');

        if out.len() > MAX_PACK_WIRE_BYTES {
            return Err(QuantizedError::BudgetExceeded(
                "canonical JSON surrogate pack exceeds 16 MiB wire cap",
            ));
        }
        assert_oem_clean("canonical_json", &out)?;
        Ok(out)
    }

    /// Parse and strictly verify a `fldt.physics.surrogate_pack.v1` JSON document
    /// (zero `serde`, bounded depth <= 64, duplicate-key refusal, integer-only,
    /// Law V-L16 OEM check, and BLAKE3 digest verification).
    ///
    /// # Errors
    /// [`QuantizedError`] on syntax, schema, OEM brand, or BLAKE3 digest failure.
    #[allow(clippy::too_many_lines)]
    pub fn from_canonical_json(text: &str) -> Result<Self, QuantizedError> {
        if text.len() > MAX_PACK_WIRE_BYTES {
            return Err(QuantizedError::BudgetExceeded(
                "JSON surrogate pack exceeds 16 MiB wire cap",
            ));
        }
        assert_oem_clean("canonical_json", text)?;
        let mut parser = PackJsonParser::new(text);
        let root = parser.parse_value(0)?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(parser.err("trailing tokens after JSON document"));
        }
        let entries = json_as_obj(&root, "root")?;
        check_allowed_keys(
            entries,
            &[
                "alpha_ppm",
                "archetype_id",
                "band",
                "calibration_expiry_utc",
                "calibration_window_utc",
                "color",
                "deconstructable_for_transit",
                "digest",
                "domain",
                "evaluator",
                "haccp_disclaimer",
                "inputs",
                "n_calibration",
                "outputs",
                "schema_id",
                "schema_version",
                "source_package_merkle_root",
            ],
            "root",
        )?;

        let schema_id = json_as_str(json_obj_get(entries, "schema_id")?, "schema_id")?.to_string();
        let schema_version =
            json_as_u32(json_obj_get(entries, "schema_version")?, "schema_version")?;
        let archetype_id =
            json_as_str(json_obj_get(entries, "archetype_id")?, "archetype_id")?.to_string();
        let source_package_merkle_root = parse_hex_32(
            json_as_str(
                json_obj_get(entries, "source_package_merkle_root")?,
                "source_package_merkle_root",
            )?,
            "source_package_merkle_root",
        )?;
        let color = json_as_str(json_obj_get(entries, "color")?, "color")?.to_string();
        let haccp_disclaimer = json_as_str(
            json_obj_get(entries, "haccp_disclaimer")?,
            "haccp_disclaimer",
        )?
        .to_string();
        let calibration_window_utc = json_as_str(
            json_obj_get(entries, "calibration_window_utc")?,
            "calibration_window_utc",
        )?
        .to_string();
        let calibration_expiry_utc = json_as_str(
            json_obj_get(entries, "calibration_expiry_utc")?,
            "calibration_expiry_utc",
        )?
        .to_string();
        let n_calibration =
            json_as_usize(json_obj_get(entries, "n_calibration")?, "n_calibration")?;
        let alpha_ppm = json_as_u32(json_obj_get(entries, "alpha_ppm")?, "alpha_ppm")?;
        let deconstructable_for_transit = json_as_bool(
            json_obj_get(entries, "deconstructable_for_transit")?,
            "deconstructable_for_transit",
        )?;
        let declared_digest = ContentHash(parse_hex_32(
            json_as_str(json_obj_get(entries, "digest")?, "digest")?,
            "digest",
        )?);

        let parse_axes = |v: &PackJson, ctx: &str| -> Result<Vec<AxisSpec>, QuantizedError> {
            let arr = json_as_arr(v, ctx)?;
            let mut specs = Vec::with_capacity(arr.len());
            for item in arr {
                let obj = json_as_obj(item, ctx)?;
                check_allowed_keys(obj, &["name", "unit"], ctx)?;
                let name = json_as_str(json_obj_get(obj, "name")?, "axis.name")?.to_string();
                let unit_str = json_as_str(json_obj_get(obj, "unit")?, "axis.unit")?;
                let unit = FldtUnit::from_wire_str(unit_str).ok_or_else(|| {
                    QuantizedError::CodecError(format!("unknown FLDT unit `{unit_str}`"))
                })?;
                specs.push(AxisSpec { name, unit });
            }
            Ok(specs)
        };
        let inputs = parse_axes(json_obj_get(entries, "inputs")?, "inputs")?;
        let outputs = parse_axes(json_obj_get(entries, "outputs")?, "outputs")?;

        let header = FldtSurrogatePackHeader {
            schema_id,
            schema_version,
            archetype_id,
            source_package_merkle_root,
            color,
            haccp_disclaimer,
            calibration_window_utc,
            calibration_expiry_utc,
            n_calibration,
            alpha_ppm,
            deconstructable_for_transit,
            inputs,
            outputs,
        };
        header.validate()?;

        // Domain
        let dom_obj = json_as_obj(json_obj_get(entries, "domain")?, "domain")?;
        check_allowed_keys(dom_obj, &["half_spaces", "max", "min"], "domain")?;
        let min = json_as_i64_vec(json_obj_get(dom_obj, "min")?, "domain.min")?;
        let max = json_as_i64_vec(json_obj_get(dom_obj, "max")?, "domain.max")?;
        let hs_arr = json_as_arr(json_obj_get(dom_obj, "half_spaces")?, "domain.half_spaces")?;
        let mut half_spaces = Vec::with_capacity(hs_arr.len());
        for item in hs_arr {
            let obj = json_as_obj(item, "half_space")?;
            check_allowed_keys(obj, &["coeffs", "rhs"], "half_space")?;
            let coeffs = json_as_i64_vec(json_obj_get(obj, "coeffs")?, "half_space.coeffs")?;
            let rhs = json_as_i128(json_obj_get(obj, "rhs")?, "half_space.rhs")?;
            half_spaces.push(IntegerHalfSpace { coeffs, rhs });
        }
        let domain = IntegerBoxDomain::new(min, max, half_spaces)?;

        // Evaluator
        let eval_obj = json_as_obj(json_obj_get(entries, "evaluator")?, "evaluator")?;
        let kind = json_as_str(json_obj_get(eval_obj, "kind")?, "evaluator.kind")?;
        let evaluator = match kind {
            "rectilinear" => {
                check_allowed_keys(
                    eval_obj,
                    &["axes", "kind", "output_dim", "values"],
                    "evaluator",
                )?;
                let axes_arr = json_as_arr(json_obj_get(eval_obj, "axes")?, "evaluator.axes")?;
                let mut axes = Vec::with_capacity(axes_arr.len());
                for item in axes_arr {
                    axes.push(json_as_i64_vec(item, "evaluator.axes[]")?);
                }
                let output_dim = json_as_usize(
                    json_obj_get(eval_obj, "output_dim")?,
                    "evaluator.output_dim",
                )?;
                let values =
                    json_as_i64_vec(json_obj_get(eval_obj, "values")?, "evaluator.values")?;
                QuantizedEvaluator::Rectilinear(RectilinearLookupEvaluator::new(
                    axes, output_dim, values,
                )?)
            }
            "q32_polynomial" => {
                check_allowed_keys(eval_obj, &["input_dim", "kind", "targets"], "evaluator")?;
                let input_dim =
                    json_as_usize(json_obj_get(eval_obj, "input_dim")?, "evaluator.input_dim")?;
                let targets_arr =
                    json_as_arr(json_obj_get(eval_obj, "targets")?, "evaluator.targets")?;
                let mut targets = Vec::with_capacity(targets_arr.len());
                for item in targets_arr {
                    let t_obj = json_as_obj(item, "evaluator.targets[]")?;
                    check_allowed_keys(
                        t_obj,
                        &["bias_q32", "linear_q32", "quadratic_q32"],
                        "evaluator.targets[]",
                    )?;
                    let bias_q32 = json_as_i128(json_obj_get(t_obj, "bias_q32")?, "bias_q32")?;
                    let linear_q32 =
                        json_as_i128_vec(json_obj_get(t_obj, "linear_q32")?, "linear_q32")?;
                    let quadratic_q32 =
                        json_as_i128_vec(json_obj_get(t_obj, "quadratic_q32")?, "quadratic_q32")?;
                    targets.push(Q32TargetModel {
                        bias_q32,
                        linear_q32,
                        quadratic_q32,
                    });
                }
                QuantizedEvaluator::Q32Polynomial(Q32PolynomialEvaluator::new(input_dim, targets)?)
            }
            other => {
                return Err(QuantizedError::CodecError(format!(
                    "unknown evaluator.kind `{other}`"
                )));
            }
        };

        // Band
        let band_obj = json_as_obj(json_obj_get(entries, "band")?, "band")?;
        check_allowed_keys(
            band_obj,
            &[
                "alpha_ppm",
                "calibration_count",
                "half_widths",
                "scales",
                "unbounded",
            ],
            "band",
        )?;
        let band_alpha = json_as_u32(json_obj_get(band_obj, "alpha_ppm")?, "band.alpha_ppm")?;
        let band_n = json_as_usize(
            json_obj_get(band_obj, "calibration_count")?,
            "band.calibration_count",
        )?;
        let unbounded = json_as_bool(json_obj_get(band_obj, "unbounded")?, "band.unbounded")?;
        let scales = json_as_i64_vec(json_obj_get(band_obj, "scales")?, "band.scales")?;
        for (target, &scale) in scales.iter().enumerate() {
            if scale <= 0 {
                return Err(QuantizedError::InvalidScale { target, scale });
            }
        }
        let half_widths =
            json_as_i64_vec(json_obj_get(band_obj, "half_widths")?, "band.half_widths")?;
        let band = JointConformalBand {
            alpha_ppm: band_alpha,
            calibration_count: band_n,
            scales,
            half_widths,
            unbounded,
        };

        let pack = Self::seal(header, domain, evaluator, band)?;
        if pack.digest != declared_digest {
            return Err(QuantizedError::DigestMismatch);
        }
        Ok(pack)
    }

    /// Offline compile helper: build a `d <= 5` rectilinear lookup surrogate
    /// from an exact-integer physics oracle, then calibrate its joint conformal
    /// band strictly through the **already-quantized `i128` evaluator** on an
    /// independent i.i.d. calibration split (`MOR-AUDIT-01`).
    ///
    /// # Errors
    /// [`QuantizedError`] on invalid configuration, oracle refusal, or RULE 1.1
    /// trajectory budget overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_rectilinear<F>(
        archetype_id: impl Into<String>,
        source_package_merkle_root: [u8; 32],
        calibration_window_utc: impl Into<String>,
        calibration_expiry_utc: impl Into<String>,
        deconstructable_for_transit: bool,
        inputs: Vec<AxisSpec>,
        outputs: Vec<AxisSpec>,
        domain: IntegerBoxDomain,
        axes: Vec<Vec<i64>>,
        scales: &[i64],
        alpha_ppm: u32,
        calibration_x: &[Vec<i64>],
        mut oracle: F,
    ) -> Result<Self, QuantizedError>
    where
        F: FnMut(&[i64]) -> Result<Vec<i64>, QuantizedError>,
    {
        let grid_nodes: usize = axes
            .iter()
            .try_fold(1usize, |acc, ax| acc.checked_mul(ax.len()))
            .ok_or(QuantizedError::InvalidGrid("grid node count overflow"))?;
        if grid_nodes.saturating_add(calibration_x.len()) > MAX_RULE_1_1_TRAJECTORIES {
            return Err(QuantizedError::BudgetExceeded(
                "rectilinear grid + calibration trajectories exceed RULE 1.1 cap (2000)",
            ));
        }
        let mut rect = RectilinearLookupEvaluator::from_oracle(axes, outputs.len(), &mut oracle)?;
        rect.timing = crate::walkin_spread::Timing::layout(&inputs, &outputs)?;
        if rect.timing.is_some() && rect.axes.len() != 5 {
            return Err(QuantizedError::InvalidGrid("walk-in grid needs five axes"));
        }
        let timing = rect.timing;
        let evaluator = QuantizedEvaluator::Rectilinear(rect);

        let mut cal_preds = Vec::with_capacity(calibration_x.len());
        let mut cal_truths = Vec::with_capacity(calibration_x.len());
        for x in calibration_x {
            cal_preds.push(evaluator.evaluate_i64(&domain, x)?);
            cal_truths.push(oracle(x)?);
        }
        let band = calibrate_pairs(&cal_preds, &cal_truths, scales, alpha_ppm, timing.is_some())?;
        let header = FldtSurrogatePackHeader::new(
            archetype_id,
            source_package_merkle_root,
            calibration_window_utc,
            calibration_expiry_utc,
            band.calibration_count,
            alpha_ppm,
            deconstructable_for_transit,
            inputs,
            outputs,
        )?;
        Self::seal(header, domain, evaluator, band)
    }

    /// Offline compile helper: fit a ridge-regularized linear or quadratic
    /// polynomial on QMC training points (`training_x`), quantize all weights
    /// into Q32.32 fixed point, then calibrate its joint conformal band
    /// strictly through the **already-quantized `i128` evaluator** on an
    /// independent i.i.d. calibration split (`MOR-AUDIT-01`).
    ///
    /// # Errors
    /// [`QuantizedError`] on invalid configuration, singular solve, oracle
    /// refusal, or RULE 1.1 trajectory budget overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_q32_polynomial<F>(
        archetype_id: impl Into<String>,
        source_package_merkle_root: [u8; 32],
        calibration_window_utc: impl Into<String>,
        calibration_expiry_utc: impl Into<String>,
        deconstructable_for_transit: bool,
        inputs: Vec<AxisSpec>,
        outputs: Vec<AxisSpec>,
        domain: IntegerBoxDomain,
        include_quadratic: bool,
        ridge_lambda: f64,
        scales: &[i64],
        alpha_ppm: u32,
        training_x: &[Vec<i64>],
        calibration_x: &[Vec<i64>],
        mut oracle: F,
    ) -> Result<Self, QuantizedError>
    where
        F: FnMut(&[i64]) -> Result<Vec<i64>, QuantizedError>,
    {
        if training_x.is_empty() {
            return Err(QuantizedError::Empty("training_x"));
        }
        if training_x.len().saturating_add(calibration_x.len()) > MAX_RULE_1_1_TRAJECTORIES {
            return Err(QuantizedError::BudgetExceeded(
                "training + calibration trajectories exceed RULE 1.1 cap (2000)",
            ));
        }
        if !(ridge_lambda.is_finite() && ridge_lambda > 0.0) {
            return Err(QuantizedError::NonFiniteOrOutOfRange);
        }
        let mut train_y = Vec::with_capacity(training_x.len());
        for x in training_x {
            let y = oracle(x)?;
            if y.len() != outputs.len() {
                return Err(QuantizedError::DimMismatch {
                    what: "training oracle output",
                    expected: outputs.len(),
                    found: y.len(),
                });
            }
            train_y.push(y);
        }
        let poly = fit_q32_polynomial_ridge(
            &domain,
            training_x,
            &train_y,
            outputs.len(),
            include_quadratic,
            ridge_lambda,
        )?;
        let evaluator = QuantizedEvaluator::Q32Polynomial(poly);

        let mut cal_preds = Vec::with_capacity(calibration_x.len());
        let mut cal_truths = Vec::with_capacity(calibration_x.len());
        for x in calibration_x {
            cal_preds.push(evaluator.evaluate_i64(&domain, x)?);
            cal_truths.push(oracle(x)?);
        }
        let band =
            calibrate_joint_conformal_from_pairs(&cal_preds, &cal_truths, scales, alpha_ppm)?;
        let header = FldtSurrogatePackHeader::new(
            archetype_id,
            source_package_merkle_root,
            calibration_window_utc,
            calibration_expiry_utc,
            band.calibration_count,
            alpha_ppm,
            deconstructable_for_transit,
            inputs,
            outputs,
        )?;
        Self::seal(header, domain, evaluator, band)
    }
}

/// Offline compile-time ridge-regularized least-squares fitter producing a
/// normalized [`Q32PolynomialEvaluator`] (never invoked during online queries).
fn fit_q32_polynomial_ridge(
    domain: &IntegerBoxDomain,
    train_x: &[Vec<i64>],
    train_y: &[Vec<i64>],
    output_dim: usize,
    include_quadratic: bool,
    ridge_lambda: f64,
) -> Result<Q32PolynomialEvaluator, QuantizedError> {
    let d = domain.dim();
    let n_quad = if include_quadratic {
        quadratic_term_count(d).ok_or(QuantizedError::ArithmeticOverflow)?
    } else {
        0
    };
    let p = 1 + d + n_quad;
    if p > 256 {
        return Err(QuantizedError::BudgetExceeded(
            "polynomial feature count exceeds 256 cap",
        ));
    }

    let mut ata = vec![0.0_f64; p * p];
    let mut aty = vec![0.0_f64; p * output_dim];
    let mut phi = vec![0.0_f64; p];

    for (x, y) in train_x.iter().zip(train_y) {
        let xt_q32 = domain.normalize_q32(x)?;
        phi[0] = 1.0;
        for j in 0..d {
            phi[1 + j] = (xt_q32[j] as f64) / (Q32_ONE as f64);
        }
        if include_quadratic {
            let mut idx = 1 + d;
            for i in 0..d {
                let xi = phi[1 + i];
                for j in i..d {
                    phi[idx] = xi * phi[1 + j];
                    idx += 1;
                }
            }
        }
        for r in 0..p {
            let pr = phi[r];
            for c in r..p {
                ata[r * p + c] += pr * phi[c];
            }
            for k in 0..output_dim {
                aty[r * output_dim + k] += pr * (y[k] as f64);
            }
        }
    }
    for r in 0..p {
        for c in 0..r {
            ata[r * p + c] = ata[c * p + r];
        }
        // Regularize non-intercept features gently so rank-deficient DOEs stay well-posed.
        if r > 0 {
            ata[r * p + r] += ridge_lambda;
        } else {
            ata[0] += 1.0e-12;
        }
    }

    // Solve (A^T A + lambda I) W = A^T Y via Gaussian elimination with partial pivoting.
    let mut aug = vec![0.0_f64; p * (p + output_dim)];
    let stride = p + output_dim;
    for r in 0..p {
        for c in 0..p {
            aug[r * stride + c] = ata[r * p + c];
        }
        for k in 0..output_dim {
            aug[r * stride + p + k] = aty[r * output_dim + k];
        }
    }
    for col in 0..p {
        let mut pivot_row = col;
        let mut pivot_abs = aug[col * stride + col].abs();
        for r in (col + 1)..p {
            let v = aug[r * stride + col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = r;
            }
        }
        if !(pivot_abs.is_finite() && pivot_abs > 1.0e-18) {
            return Err(QuantizedError::NonFiniteOrOutOfRange);
        }
        if pivot_row != col {
            for c in col..stride {
                aug.swap(col * stride + c, pivot_row * stride + c);
            }
        }
        let diag = aug[col * stride + col];
        for r in (col + 1)..p {
            let factor = aug[r * stride + col] / diag;
            aug[r * stride + col] = 0.0;
            for c in (col + 1)..stride {
                aug[r * stride + c] -= factor * aug[col * stride + c];
            }
        }
    }

    let mut weights = vec![0.0_f64; p * output_dim];
    for r in (0..p).rev() {
        let diag = aug[r * stride + r];
        for k in 0..output_dim {
            let mut sum = aug[r * stride + p + k];
            for c in (r + 1)..p {
                sum -= aug[r * stride + c] * weights[c * output_dim + k];
            }
            let w = sum / diag;
            if !w.is_finite() {
                return Err(QuantizedError::NonFiniteOrOutOfRange);
            }
            weights[r * output_dim + k] = w;
        }
    }

    let mut targets = Vec::with_capacity(output_dim);
    for k in 0..output_dim {
        let bias_q32 = f64_to_q32(weights[k])?;
        let mut linear_q32 = Vec::with_capacity(d);
        for j in 0..d {
            linear_q32.push(f64_to_q32(weights[(1 + j) * output_dim + k])?);
        }
        let mut quadratic_q32 = Vec::with_capacity(n_quad);
        for q in 0..n_quad {
            quadratic_q32.push(f64_to_q32(weights[(1 + d + q) * output_dim + k])?);
        }
        targets.push(Q32TargetModel {
            bias_q32,
            linear_q32,
            quadratic_q32,
        });
    }
    Q32PolynomialEvaluator::new(d, targets)
}
