//! `fs-machine` — machine-element continuum (`e3.machine_elements`) and gear
//! engineering (`e3.machine_gears`).
//!
//! **Ownership discipline (`proposed-manifest-fixture.json`):**
//! - Pure kinematics reuses [`fs_kinematics`]; cyclic symmetry reuses
//!   [`fs_symmetry`].
//! - `fs-machine` owns element schemas, analytical/reduced residuals, typed
//!   order-domain excitation artifacts, fidelity ladder receipts, failure-mode
//!   model cards, gear profile/envelope certificates, 3-part transmission error
//!   decomposition, mesh stiffness ladders, standards conformance receipts, and
//!   planetary Willis composition.
//! - Multi-physics coupling with omitted peer solvers (`fs-solid`, `fs-thermal`,
//!   `fs-em`, `fs-acoustics`, etc.) is composed at L6 or via one-way adapters,
//!   never by cyclic imports inside `fs-machine`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod elements;
pub mod gears;

use core::fmt;
use core::fmt::Write as _;

use fs_kinematics::KinematicsError;
use fs_symmetry::SymmetryError;

/// Hard maximum machine elements admitted in one bounded assembly evaluation.
pub const MAX_ELEMENTS: usize = 256;
/// Hard maximum rolling elements (balls/rollers) in one bearing evaluation.
pub const MAX_ROLLING_ELEMENTS: usize = 128;
/// Hard maximum gear teeth admitted in one bounded gear evaluation.
pub const MAX_TEETH: usize = 1_000;
/// Hard maximum mesh-cycle phase samples admitted in one bounded query.
pub const MAX_MESH_SAMPLES: usize = 4_096;
/// Hard maximum excitation harmonics/orders emitted in one spectrum artifact.
pub const MAX_HARMONICS: usize = 64;
/// Hard maximum planets admitted in one planetary gearset.
pub const MAX_PLANETS: usize = 32;

/// Internal IEEE-754 elementary math helpers (zero `f64::powi` calls, zero
/// undeclared external crate dependencies).
pub(crate) mod det {
    #[inline]
    pub(crate) fn sin(x: f64) -> f64 {
        x.sin()
    }
    #[inline]
    pub(crate) fn cos(x: f64) -> f64 {
        x.cos()
    }
    #[inline]
    pub(crate) fn tan(x: f64) -> f64 {
        x.tan()
    }
    #[inline]
    pub(crate) fn asin(x: f64) -> f64 {
        x.asin()
    }
    #[inline]
    pub(crate) fn acos(x: f64) -> f64 {
        x.acos()
    }
    #[inline]
    pub(crate) fn atan(x: f64) -> f64 {
        x.atan()
    }
    #[inline]
    pub(crate) fn atan2(y: f64, x: f64) -> f64 {
        y.atan2(x)
    }
    #[inline]
    pub(crate) fn sqrt(x: f64) -> f64 {
        x.sqrt()
    }
    #[inline]
    pub(crate) fn exp(x: f64) -> f64 {
        x.exp()
    }
    #[inline]
    pub(crate) fn ln(x: f64) -> f64 {
        x.ln()
    }
    #[inline]
    pub(crate) fn powf(base: f64, exp: f64) -> f64 {
        if base == 0.0 {
            if exp > 0.0 {
                return 0.0;
            }
            if exp == 0.0 {
                return 1.0;
            }
        }
        base.powf(exp)
    }
}

/// Pure-Rust FIPS 180-4 / RFC 6234 SHA-256 digest for deterministic
/// content-addressed machine receipts and excitation identities.
pub(crate) fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
        0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
        0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
        0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
        0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
        0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
        0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
        0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
        0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a, 0x510e_527f, 0x9b05_688c, 0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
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
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Format a 32-byte digest as lowercase hex.
pub(crate) fn hex_digest(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Canonicalize `-0.0` to `+0.0` before hashing or serialization.
#[inline]
pub(crate) fn canon_f64(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Length unit for explicit unit-conversion and mismatch refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LengthUnit {
    /// SI meters [m].
    Meters,
    /// Millimeters [mm] (`1e-3 m`).
    Millimeters,
}

impl LengthUnit {
    /// Exact conversion factor to SI meters.
    #[must_use]
    pub const fn meters_per_unit(self) -> f64 {
        match self {
            Self::Meters => 1.0,
            Self::Millimeters => 1.0e-3,
        }
    }

    /// Stable wire tag.
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Meters => "m",
            Self::Millimeters => "mm",
        }
    }
}

/// Coordinate frame & unit declaration attached to machine elements and gearsets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineFrameSpec {
    /// Stable coordinate frame identifier (must be non-empty, e.g. `"machine_world"`).
    pub frame_id: String,
    /// Declared length unit (default SI meters).
    pub length_unit: LengthUnit,
    /// Right-handed Cartesian frame flag (left-handed frames refused unless explicitly transformed).
    pub right_handed: bool,
}

impl Default for MachineFrameSpec {
    fn default() -> Self {
        Self {
            frame_id: "machine_world".to_string(),
            length_unit: LengthUnit::Meters,
            right_handed: true,
        }
    }
}

impl MachineFrameSpec {
    /// Validate this frame declaration.
    pub fn validate(&self) -> Result<(), MachineError> {
        if self.frame_id.trim().is_empty() {
            return Err(MachineError::InvalidInput("frame_id must be non-empty"));
        }
        if !self.right_handed {
            return Err(MachineError::FrameOrUnitMismatch {
                expected: "right-handed coordinate frame".to_string(),
                observed: format!("left-handed frame '{}'", self.frame_id),
            });
        }
        Ok(())
    }

    /// Require two frames to match identically (same frame ID, unit, and handedness).
    pub fn require_compatible(&self, other: &Self) -> Result<(), MachineError> {
        self.validate()?;
        other.validate()?;
        if self != other {
            return Err(MachineError::FrameOrUnitMismatch {
                expected: format!("{}:{}", self.frame_id, self.length_unit.tag()),
                observed: format!("{}:{}", other.frame_id, other.length_unit.tag()),
            });
        }
        Ok(())
    }
}

/// Fidelity ladder rung logged in every machine-element and gear receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FidelityRung {
    /// Ideal rigid / kinematic closure only (no elastic deflection or film compliance).
    RigidKinematic,
    /// Analytical / reduced compliant model (Hertzian contact, Weber-Banaschek tooth
    /// compliance, Ocvirk journal film, Wahl spring, VDI bolt partition).
    ReducedCompliant,
    /// High-fidelity cyclic-sector or L6-coupled rung (`fs-symmetry` circulant sector
    /// solve or L6 composition with `fs-solid`/`fs-tribo`/`fs-mbd`).
    HighFidelityCoupled,
}

impl FidelityRung {
    /// Stable wire tag.
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::RigidKinematic => "rigid_kinematic",
            Self::ReducedCompliant => "reduced_compliant",
            Self::HighFidelityCoupled => "high_fidelity_coupled",
        }
    }
}

/// Validity envelope for a failure-mode or friction-system model card (`matdb` discipline).
#[derive(Debug, Clone, PartialEq)]
pub struct FailureModeValidityEnvelope {
    /// Admissible operating temperature range `[T_min, T_max]` [K].
    pub temp_k_range: (f64, f64),
    /// Admissible operating speed range `[rpm_min, rpm_max]` [rpm].
    pub speed_rpm_range: (f64, f64),
    /// Admissible normal/transmitted load range `[F_min, F_max]` [N].
    pub load_n_range: (f64, f64),
}

/// Failure-mode or friction-system model card with explicit provenance and validity domain.
#[derive(Debug, Clone, PartialEq)]
pub struct FailureModeCard {
    /// Unique card identifier (e.g. `"iso281-52100-bearing-steel-v1"`).
    pub card_id: String,
    /// Failure mode name (e.g. `"rolling_contact_fatigue"`, `"dry_sintered_clutch_wear"`).
    pub mode_name: String,
    /// Source citation / edition (must be non-empty; never unattributed magic numbers).
    pub citation: String,
    /// Admissible operating validity domain.
    pub validity: FailureModeValidityEnvelope,
    /// Primary threshold or rating parameter (e.g., `C` dynamic rating [N], `PV_max` [Pa*m/s], `S_y` [Pa]).
    pub primary_limit: f64,
    /// Explicit epistemic flag: empirical standard cards are NEVER physically validated by standard name alone.
    pub empirical_only: bool,
}

/// Lint a failure-mode model card against `matdb` validity discipline and check an
/// operating point `(temp_k, speed_rpm, load_n)` against its declared envelope.
pub fn lint_failure_mode_card(
    card: &FailureModeCard,
    temp_k: f64,
    speed_rpm: f64,
    load_n: f64,
) -> Result<String, MachineError> {
    if card.card_id.trim().is_empty()
        || card.mode_name.trim().is_empty()
        || card.citation.trim().is_empty()
    {
        return Err(MachineError::CardValidityViolation {
            card_id: card.card_id.clone(),
            reason: "card_id, mode_name, and citation must all be non-empty",
        });
    }
    if !card.primary_limit.is_finite() || card.primary_limit <= 0.0 {
        return Err(MachineError::CardValidityViolation {
            card_id: card.card_id.clone(),
            reason: "primary_limit must be finite positive",
        });
    }
    let check_range = |r: (f64, f64), label: &'static str| -> Result<(), MachineError> {
        if !r.0.is_finite() || !r.1.is_finite() || r.0 >= r.1 {
            return Err(MachineError::CardValidityViolation {
                card_id: card.card_id.clone(),
                reason: label,
            });
        }
        Ok(())
    };
    check_range(card.validity.temp_k_range, "invalid temp_k_range")?;
    check_range(card.validity.speed_rpm_range, "invalid speed_rpm_range")?;
    check_range(card.validity.load_n_range, "invalid load_n_range")?;

    if !temp_k.is_finite()
        || temp_k < card.validity.temp_k_range.0
        || temp_k > card.validity.temp_k_range.1
    {
        return Err(MachineError::CardValidityViolation {
            card_id: card.card_id.clone(),
            reason: "operating temperature outside card validity domain",
        });
    }
    if !speed_rpm.is_finite()
        || speed_rpm < card.validity.speed_rpm_range.0
        || speed_rpm > card.validity.speed_rpm_range.1
    {
        return Err(MachineError::CardValidityViolation {
            card_id: card.card_id.clone(),
            reason: "operating speed outside card validity domain",
        });
    }
    if !load_n.is_finite()
        || load_n < card.validity.load_n_range.0
        || load_n > card.validity.load_n_range.1
    {
        return Err(MachineError::CardValidityViolation {
            card_id: card.card_id.clone(),
            reason: "operating load outside card validity domain",
        });
    }

    let payload = format!(
        "card={}|mode={}|cit={}|lim={:016x}|emp={}",
        card.card_id,
        card.mode_name,
        card.citation,
        canon_f64(card.primary_limit).to_bits(),
        card.empirical_only
    );
    Ok(hex_digest(&sha256_bytes(payload.as_bytes())))
}

/// Clock and phase convention required by order-tracking and NVH consumers.
#[derive(Debug, Clone, PartialEq)]
pub struct OrderPhaseConvention {
    /// Reference shaft identifier (`"input_shaft"`, `"carrier"`, etc.).
    pub reference_shaft_id: String,
    /// Angle of the clock zero mark [rad] (`0.0` at top-dead-center / +X index key).
    pub shaft_zero_angle_rad: f64,
    /// Positive rotation direction (`+1` CCW about +Z, `-1` CW about +Z).
    pub positive_rotation_sign: i8,
    /// Harmonic basis (`"cosine_phase_lag"`: `A * cos(order * theta - phase_rad)`).
    pub basis_tag: String,
}

impl OrderPhaseConvention {
    /// Standard right-handed CCW `+Z` cosine-phase convention on `reference_shaft_id`.
    #[must_use]
    pub fn standard_ccw(reference_shaft_id: impl Into<String>) -> Self {
        Self {
            reference_shaft_id: reference_shaft_id.into(),
            shaft_zero_angle_rad: 0.0,
            positive_rotation_sign: 1,
            basis_tag: "cosine_phase_lag".to_string(),
        }
    }

    /// Validate phase convention invariants.
    pub fn validate(&self) -> Result<(), MachineError> {
        if self.reference_shaft_id.trim().is_empty() || self.basis_tag.trim().is_empty() {
            return Err(MachineError::InvalidInput(
                "order phase convention identifiers must be non-empty",
            ));
        }
        if !self.shaft_zero_angle_rad.is_finite() {
            return Err(MachineError::InvalidInput(
                "shaft_zero_angle_rad must be finite",
            ));
        }
        if self.positive_rotation_sign != 1 && self.positive_rotation_sign != -1 {
            return Err(MachineError::InvalidInput(
                "positive_rotation_sign must be +1 or -1",
            ));
        }
        Ok(())
    }
}

/// Single harmonic/order component in an excitation spectrum artifact.
#[derive(Debug, Clone, PartialEq)]
pub struct OrderExcitationComponent {
    /// Descriptive source label (e.g. `"BPFO"`, `"GMF_1X"`, `"misalignment_2X"`).
    pub label: String,
    /// Engine/shaft order (cycles per revolution of the reference shaft, `> 0`).
    pub shaft_order: f64,
    /// Excitation amplitude in declared physical units (e.g., [N], [Nm], [rad], or [m/s]).
    pub amplitude: f64,
    /// Phase angle [rad] under the owning [`OrderPhaseConvention`].
    pub phase_rad: f64,
}

/// Typed order-domain excitation artifact carrying explicit clock/phase conventions
/// and a deterministic SHA-256 content hash for L6 / NVH handoff.
#[derive(Debug, Clone, PartialEq)]
pub struct OrderExcitationSpectrum {
    /// Source machine-element or gearset ID.
    pub source_id: String,
    /// Physical unit of component amplitudes (e.g. `"N"`, `"Nm"`, `"rad"`, `"m/s"`).
    pub amplitude_unit: String,
    /// Explicit clock/phase convention for order tracking.
    pub phase_convention: OrderPhaseConvention,
    /// Sorted deterministic excitation lines (bounded by [`MAX_HARMONICS`]).
    pub components: Vec<OrderExcitationComponent>,
    /// Deterministic SHA-256 digest of the canonical spectrum payload.
    pub content_hash_hex: String,
}

impl OrderExcitationSpectrum {
    /// Construct and canonically hash a bounded excitation spectrum.
    pub fn build(
        source_id: impl Into<String>,
        amplitude_unit: impl Into<String>,
        phase_convention: OrderPhaseConvention,
        mut components: Vec<OrderExcitationComponent>,
    ) -> Result<Self, MachineError> {
        let source_id = source_id.into();
        let amplitude_unit = amplitude_unit.into();
        if source_id.trim().is_empty() || amplitude_unit.trim().is_empty() {
            return Err(MachineError::InvalidInput(
                "spectrum source_id and amplitude_unit must be non-empty",
            ));
        }
        phase_convention.validate()?;
        if components.len() > MAX_HARMONICS {
            return Err(MachineError::BoundExceeded {
                what: "excitation_harmonics",
                requested: components.len(),
                limit: MAX_HARMONICS,
            });
        }
        for c in &components {
            if c.label.trim().is_empty()
                || !c.shaft_order.is_finite()
                || c.shaft_order <= 0.0
                || !c.amplitude.is_finite()
                || c.amplitude < 0.0
                || !c.phase_rad.is_finite()
            {
                return Err(MachineError::InvalidInput(
                    "invalid OrderExcitationComponent",
                ));
            }
        }
        components.sort_by(|a, b| {
            a.shaft_order
                .total_cmp(&b.shaft_order)
                .then_with(|| a.label.cmp(&b.label))
        });
        let mut payload = format!(
            "src={}|unit={}|shaft={}|zero={:016x}|sgn={}|basis={}",
            source_id,
            amplitude_unit,
            phase_convention.reference_shaft_id,
            canon_f64(phase_convention.shaft_zero_angle_rad).to_bits(),
            phase_convention.positive_rotation_sign,
            phase_convention.basis_tag,
        );
        for c in &components {
            let _ = write!(
                &mut payload,
                "|{}:{:016x}:{:016x}:{:016x}",
                c.label,
                canon_f64(c.shaft_order).to_bits(),
                canon_f64(c.amplitude).to_bits(),
                canon_f64(c.phase_rad).to_bits()
            );
        }
        let content_hash_hex = hex_digest(&sha256_bytes(payload.as_bytes()));
        Ok(Self {
            source_id,
            amplitude_unit,
            phase_convention,
            components,
            content_hash_hex,
        })
    }
}

/// Provenance and ladder receipt attached to every `fs-machine` evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineReceipt {
    /// Owning element or gearset ID.
    pub entity_id: String,
    /// Fidelity ladder rung executed.
    pub rung: FidelityRung,
    /// Coordinate frame & unit tag.
    pub frame_tag: String,
    /// Optional card provenance digest (from [`lint_failure_mode_card`]).
    pub card_provenance_hex: Option<String>,
    /// Deterministic SHA-256 digest of the evaluation outputs.
    pub output_digest_hex: String,
}

/// Stable typed refusal surface for all `fs-machine` operations.
#[derive(Debug, Clone, PartialEq)]
pub enum MachineError {
    /// Invalid, empty, or non-finite input parameter.
    InvalidInput(&'static str),
    /// Declared hard resource bound exceeded (`requested > limit`).
    BoundExceeded {
        /// Bounded resource name.
        what: &'static str,
        /// Requested count.
        requested: usize,
        /// Declared maximum.
        limit: usize,
    },
    /// Duplicate identifier in an assembly or gear train.
    DuplicateId(String),
    /// Coordinate frame or unit mismatch.
    FrameOrUnitMismatch {
        /// Expected frame/unit tag.
        expected: String,
        /// Observed frame/unit tag.
        observed: String,
    },
    /// Failure-mode or friction card failed `matdb` validity linting.
    CardValidityViolation {
        /// Card identifier.
        card_id: String,
        /// Reason for refusal.
        reason: &'static str,
    },
    /// Gear tooth undercut, root/tip interference, or degenerate geometry.
    UndercutOrInterference {
        /// Specific failure cause (`"rack_undercut"`, `"internal_tip_interference"`, `"base_pitch_mismatch"`).
        kind: &'static str,
        /// Diagnostic margin (negative indicates violation).
        margin: f64,
    },
    /// Law of gearing conjugacy violated beyond tolerance.
    ConjugacyViolated {
        /// Maximum ratio defect observed.
        max_ratio_error: f64,
        /// Admitted tolerance.
        tolerance: f64,
    },
    /// Incomplete gear TE deck refused from G2 promotion.
    IncompleteG2Deck {
        /// Missing deck component name.
        missing_component: &'static str,
    },
    /// Physical limit or failure-mode constraint breached (coil bind, PV limit, joint separation, yield, flux saturation, belt slip).
    LimitOrFailureExceeded {
        /// Element identifier.
        element_id: String,
        /// Specific constraint breached.
        constraint: &'static str,
        /// Observed magnitude.
        observed: f64,
        /// Declared limit.
        limit: f64,
    },
    /// Analytic vs AD vs FD residual/stiffness cross-check failed.
    ResidualVerificationFailed {
        /// Element identifier.
        element_id: String,
        /// Maximum discrepancy observed.
        max_defect: f64,
    },
    /// Canonical schema parse error.
    ParseError(String),
    /// Underlying `fs-kinematics` error.
    Kinematics(KinematicsError),
    /// Underlying `fs-symmetry` error.
    Symmetry(SymmetryError),
    /// Cooperative cancellation observed before completion.
    Cancelled,
}

impl MachineError {
    /// Stable machine-readable reason code for structured logs and gates.
    #[must_use]
    pub const fn reason_code(&self) -> &'static str {
        match self {
            Self::InvalidInput(_) => "MACHINE_INVALID_INPUT",
            Self::BoundExceeded { .. } => "MACHINE_BOUND_EXCEEDED",
            Self::DuplicateId(_) => "MACHINE_DUPLICATE_ID",
            Self::FrameOrUnitMismatch { .. } => "MACHINE_FRAME_UNIT_MISMATCH",
            Self::CardValidityViolation { .. } => "MACHINE_CARD_VALIDITY_VIOLATION",
            Self::UndercutOrInterference { .. } => "MACHINE_UNDERCUT_OR_INTERFERENCE",
            Self::ConjugacyViolated { .. } => "MACHINE_CONJUGACY_VIOLATED",
            Self::IncompleteG2Deck { .. } => "MACHINE_INCOMPLETE_G2_DECK",
            Self::LimitOrFailureExceeded { .. } => "MACHINE_LIMIT_EXCEEDED",
            Self::ResidualVerificationFailed { .. } => "MACHINE_RESIDUAL_CHECK_FAILED",
            Self::ParseError(_) => "MACHINE_PARSE_ERROR",
            Self::Kinematics(_) => "MACHINE_KINEMATICS_ERROR",
            Self::Symmetry(_) => "MACHINE_SYMMETRY_ERROR",
            Self::Cancelled => "MACHINE_CANCELLED",
        }
    }
}

impl fmt::Display for MachineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({self:?})", self.reason_code())
    }
}

impl std::error::Error for MachineError {}

impl From<KinematicsError> for MachineError {
    fn from(value: KinematicsError) -> Self {
        Self::Kinematics(value)
    }
}

impl From<SymmetryError> for MachineError {
    fn from(value: SymmetryError) -> Self {
        Self::Symmetry(value)
    }
}
