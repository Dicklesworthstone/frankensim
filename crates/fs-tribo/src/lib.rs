#![forbid(unsafe_code)]
//! Typed dry-contact baseline with explicit provenance and refusal boundaries.
//!
//! This crate never upgrades caller input into an admitted claim; real `fs-matdb`
//! cards retain their full query receipts, validity domains, and uncertainty models.

mod contact_response;

/// Frictionless unilateral contact and escape at a finite cantilever edge.
pub mod flexural_detent;

/// Ordered `fs-matdb` interface/material card bridge and checkpointed dry-tribology sessions.
pub mod matdb;
/// Lubrication ladder: Reynolds slider/journal films, Elrod–Adams mass-conserving cavitation,
/// thermal-viscous `fs-matdb` bridge, mixed/Stribeck load sharing, Hamrock–Dowson EHL, and damage cards.
pub mod lubrication;

/// Solver-independent finite-patch tangential partial-slip rung.
pub mod partial_slip;
/// Real-contact-area shear strength for adhesive contacts, including zero net load.
pub mod adhesive;
/// Solver-independent reciprocal Reynolds resistance of deforming thin films.
pub mod resistive_film;
/// Whether a driven stick-slip contact starts cleanly, read from the force at the support.
pub mod release_history;
/// Exact finite-gap shear from a monotone source viscosity line.
pub mod journal;
/// Solver-independent rolling and contour-deformation loss candidates.
pub mod rolling_loss;
/// Deterministic finite-patch filtering of measured surface-height traces.
pub mod surface_excitation;
/// Source-neutral elastic-viscoplastic shear of a retained third-body layer.
pub mod layer_contact;
/// Material-derived fixed-load Hertz--Cattaneo--Mindlin tangential hysteresis.
pub mod mindlin;
/// Exact coupled sliding force and spin moment over a circular Hertz pressure field.
pub mod sliding_patch;
/// Stateful, work-conjugate tangential constitutive interface.
pub mod tangential;
/// Shared scalar load lines and checkpoint-bearing stable-branch friction.
pub mod stribeck_friction;
pub use tangential::{
    DryTangentialState, TangentialLaw, TangentialSolveConfig, TangentialStep, TangentialStepInput,
};
/// Benchmark tangential laws (rate-and-state, LuGre; Smith & Woodhouse is
/// re-exported from [`rosin_thermal`]) for named comparisons; test-only or the
/// non-default `benchmark-laws` feature, never render laws.
#[cfg(any(test, feature = "benchmark-laws"))]
pub mod benchmark;
/// Smith & Woodhouse (2000) plastic thermal friction of rosin: a render law,
/// for the fs-couple bowed-string rosin row.
pub mod rosin_thermal;

use core::fmt;
use std::collections::BTreeSet;

use fs_math::det;

const EPSILON: f64 = 64.0 * f64::EPSILON;

/// Bounded exactly-once key ownership for arbitrary or strictly sequential work.
///
/// `RetainedSet` preserves the general replay contract by retaining every key.
/// `StrictSequence` is the fixed-memory production form: it admits only the
/// exact next key and advances to a caller-supplied successor. The latter is
/// sound only when the surrounding transaction also binds a monotone version;
/// it must never be used as a lossy cache for arbitrary keys.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExactlyOnceKeyLedger<K> {
    /// Arbitrary keys with complete duplicate detection.
    RetainedSet {
        /// Every accepted key, retained so duplicate submissions are always detectable.
        committed: BTreeSet<K>,
        /// Admission ceiling on how many keys may be retained.
        maximum_committed: usize,
    },
    /// One exact next key plus a monotone accepted count.
    StrictSequence {
        /// The only key this sequence currently admits.
        next: K,
        /// Monotone count of strict-sequence keys accepted so far.
        committed_count: usize,
        /// Caller-authored ceiling; reaching it refuses further admissions.
        maximum_committed: usize,
    },
}

/// Refusal from a bounded exactly-once key transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExactlyOnceKeyError {
    /// The caller supplied a zero capacity.
    ZeroCapacity,
    /// An arbitrary key was already retained.
    Duplicate,
    /// A strict sequence did not supply its exact next key.
    OutOfSequence,
    /// No successor was supplied for an accepted strict-sequence key.
    MissingSuccessor,
    /// The caller-authored accepted-key ceiling was reached.
    CapacityExceeded {
        /// The ceiling that was reached; no further keys are admitted.
        maximum: usize,
    },
}

impl<K: Ord + Clone> ExactlyOnceKeyLedger<K> {
    /// Starts a complete arbitrary-key ledger.
    pub fn retained_set(maximum_committed: usize) -> Result<Self, ExactlyOnceKeyError> {
        if maximum_committed == 0 {
            return Err(ExactlyOnceKeyError::ZeroCapacity);
        }
        Ok(Self::RetainedSet {
            committed: BTreeSet::new(),
            maximum_committed,
        })
    }

    /// Starts a fixed-memory strict sequence at `first`.
    pub fn strict_sequence(
        first: K,
        maximum_committed: usize,
    ) -> Result<Self, ExactlyOnceKeyError> {
        if maximum_committed == 0 {
            return Err(ExactlyOnceKeyError::ZeroCapacity);
        }
        Ok(Self::StrictSequence {
            next: first,
            committed_count: 0,
            maximum_committed,
        })
    }

    /// Number of accepted keys.
    #[must_use]
    pub fn committed_count(&self) -> usize {
        match self {
            Self::RetainedSet { committed, .. } => committed.len(),
            Self::StrictSequence {
                committed_count, ..
            } => *committed_count,
        }
    }

    /// Caller-authored accepted-key ceiling.
    #[must_use]
    pub const fn maximum_committed(&self) -> usize {
        match self {
            Self::RetainedSet {
                maximum_committed, ..
            }
            | Self::StrictSequence {
                maximum_committed, ..
            } => *maximum_committed,
        }
    }

    /// Exact retained keys for the arbitrary mode.
    #[must_use]
    pub const fn retained_keys(&self) -> Option<&BTreeSet<K>> {
        match self {
            Self::RetainedSet { committed, .. } => Some(committed),
            Self::StrictSequence { .. } => None,
        }
    }

    /// Exact next key for the fixed-memory mode.
    #[must_use]
    pub const fn strict_next_key(&self) -> Option<&K> {
        match self {
            Self::StrictSequence { next, .. } => Some(next),
            Self::RetainedSet { .. } => None,
        }
    }

    /// Returns the immutable successor after accepting `key` exactly once.
    ///
    /// `strict_successor` is ignored by `RetainedSet` and mandatory for
    /// `StrictSequence`.
    pub fn advance(
        &self,
        key: &K,
        strict_successor: Option<K>,
    ) -> Result<Self, ExactlyOnceKeyError> {
        if let Self::RetainedSet { committed, .. } = self
            && committed.contains(key)
        {
            return Err(ExactlyOnceKeyError::Duplicate);
        }
        if self.committed_count() >= self.maximum_committed() {
            return Err(ExactlyOnceKeyError::CapacityExceeded {
                maximum: self.maximum_committed(),
            });
        }
        match self {
            Self::RetainedSet {
                committed,
                maximum_committed,
            } => {
                let mut next = committed.clone();
                next.insert(key.clone());
                Ok(Self::RetainedSet {
                    committed: next,
                    maximum_committed: *maximum_committed,
                })
            }
            Self::StrictSequence {
                next,
                committed_count,
                maximum_committed,
            } => {
                if key != next {
                    return Err(ExactlyOnceKeyError::OutOfSequence);
                }
                let successor = strict_successor.ok_or(ExactlyOnceKeyError::MissingSuccessor)?;
                Ok(Self::StrictSequence {
                    next: successor,
                    committed_count: committed_count + 1,
                    maximum_committed: *maximum_committed,
                })
            }
        }
    }
}

/// The declared ceiling of the caller's numerical input. This is not a receipt or admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputAuthority {
    /// The caller supplied a named source, but this crate has not independently admitted it.
    CallerDeclared,
    /// An explicitly synthetic fixture, suitable for tests and analytic exercises only.
    SyntheticFixture,
    /// An explicitly estimated value with no validation claim.
    Estimated,
}

/// The medium at the dry-law boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterfaceMedium {
    /// Explicitly dry contact.
    Dry,
    /// A fluid or lubrication film is present.
    Lubricated,
    /// The medium was not declared.
    Undeclared,
}

/// Provenance retained on every constitutive response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputProvenance {
    source_id: String,
    authority: InputAuthority,
}

impl InputProvenance {
    /// Named caller source; this crate does not verify or upgrade it.
    #[must_use]
    pub fn source_id(&self) -> &str {
        &self.source_id
    }
    /// Caller-declared authority ceiling.
    #[must_use]
    pub const fn authority(&self) -> InputAuthority {
        self.authority
    }
}

/// A checked ordered interface and history identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterfaceSystemRef {
    ordered_system_id: String,
    history_id: String,
    provenance: InputProvenance,
    medium: InterfaceMedium,
}

impl InterfaceSystemRef {
    /// Creates an ordered dry-interface identity. Reversing A/B requires a new `ordered_system_id`.
    pub fn new(
        ordered_system_id: impl Into<String>,
        history_id: impl Into<String>,
        source_id: impl Into<String>,
        authority: InputAuthority,
        medium: InterfaceMedium,
    ) -> Result<Self, TriboError> {
        let value = Self {
            ordered_system_id: ordered_system_id.into(),
            history_id: history_id.into(),
            provenance: InputProvenance {
                source_id: source_id.into(),
                authority,
            },
            medium,
        };
        value.validate()?;
        Ok(value)
    }

    /// Ordered interface-system identity.
    #[must_use]
    pub fn ordered_system_id(&self) -> &str {
        &self.ordered_system_id
    }
    /// Named runtime history identity.
    #[must_use]
    pub fn history_id(&self) -> &str {
        &self.history_id
    }
    /// Caller source and authority ceiling.
    #[must_use]
    pub const fn provenance(&self) -> &InputProvenance {
        &self.provenance
    }
    /// Declared medium.
    #[must_use]
    pub const fn medium(&self) -> InterfaceMedium {
        self.medium
    }

    fn validate(&self) -> Result<(), TriboError> {
        nonblank(&self.ordered_system_id, "ordered_system_id")?;
        nonblank(&self.history_id, "history_id")?;
        nonblank(&self.provenance.source_id, "source_id")?;
        if self.medium != InterfaceMedium::Dry {
            return Err(TriboError::NotDryInterface {
                medium: self.medium,
            });
        }
        Ok(())
    }
}

/// A checked contact frame that identifies the normal excluded from tangential friction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactFrame {
    normal: [f64; 3],
}

impl ContactFrame {
    /// Builds a frame from a finite non-zero normal and stores its unit normal.
    pub fn new(normal: [f64; 3]) -> Result<Self, TriboError> {
        finite_vec(normal, "contact_normal")?;
        let length = stable_norm(normal, "contact_normal")?;
        positive_finite(length, "contact_normal_length")?;
        let unit = scale_checked(normal, 1.0 / length, "contact_normal")?;
        Ok(Self { normal: unit })
    }

    /// Unit normal pointing out of the support surface.
    #[must_use]
    pub const fn normal(&self) -> [f64; 3] {
        self.normal
    }
}

/// A checked relative velocity constrained to the tangent plane of a `ContactFrame`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TangentialSlip {
    velocity_mps: [f64; 3],
}

impl TangentialSlip {
    /// Refuses a velocity with a material normal component instead of silently discarding it.
    pub fn new(frame: &ContactFrame, velocity_mps: [f64; 3]) -> Result<Self, TriboError> {
        finite_vec(velocity_mps, "slip_velocity")?;
        let speed = stable_norm(velocity_mps, "slip_velocity")?;
        let normal_component = stable_dot(frame.normal, velocity_mps, "slip_normal_component")?;
        if normal_component.abs() > EPSILON * speed {
            return Err(TriboError::NormalSlipComponent { normal_component });
        }
        Ok(Self { velocity_mps })
    }

    /// Tangential relative velocity in m/s.
    #[must_use]
    pub const fn velocity_mps(&self) -> [f64; 3] {
        self.velocity_mps
    }
    fn speed(self) -> Result<f64, TriboError> {
        stable_norm(self.velocity_mps, "slip_velocity")
    }
}

/// Total refusal surface for this leaf.
#[derive(Debug, Clone, PartialEq)]
pub enum TriboError {
    /// A required identity is empty.
    MissingIdentity {
        /// The identity field that was empty.
        field: &'static str,
    },
    /// Dry law received a lubrication or unknown-medium interface.
    NotDryInterface {
        /// The offending interface medium carried by the request.
        medium: InterfaceMedium,
    },
    /// A finite scalar or a derived candidate was physically invalid or unrepresentable.
    InvalidInput {
        /// The scalar or derived candidate that was refused.
        field: &'static str,
    },
    /// A vector contains a non-finite component.
    NonFiniteVector {
        /// The vector field carrying a non-finite component.
        field: &'static str,
    },
    /// Submitted velocity leaks out of the declared tangent plane.
    NormalSlipComponent {
        /// The out-of-plane velocity component that leaked into the tangent admission.
        normal_component: f64,
    },
    /// A heat fraction does not sum to unity.
    InvalidHeatPartition {
        /// The refused partition sum, which must equal one.
        sum: f64,
    },
    /// A forged or derived dissipation increment breaks an invariant.
    InvalidDissipationStep {
        /// The broken-invariant field of the dissipation increment.
        field: &'static str,
    },
    /// A closed applicability interval is malformed.
    InvalidApplicabilityRange {
        /// The malformed interval endpoint or field name.
        field: &'static str,
    },
    /// A query value lies outside the named card interval.
    OutsideApplicability {
        /// The card field whose closed applicability interval was exceeded.
        field: &'static str,
        /// The refused query value.
        value: f64,
        /// Inclusive lower bound of the admitted interval.
        minimum: f64,
        /// Inclusive upper bound of the admitted interval.
        maximum: f64,
    },
    /// The declared tangential root budget did not resolve the constitutive equation.
    TangentialSolve {
        /// Remaining traction residual [N].
        residual_n: f64,
        /// Declared absolute plus relative traction tolerance [N].
        tolerance_n: f64,
        /// Bisections attempted before refusal.
        iterations: usize,
    },
}

impl fmt::Display for TriboError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingIdentity { field } => write!(f, "nonblank identity required: {field}"),
            Self::NotDryInterface { medium } => write!(f, "dry law refuses {medium:?} interface"),
            Self::InvalidInput { field } => {
                write!(f, "invalid or non-finite physical input: {field}")
            }
            Self::NonFiniteVector { field } => write!(f, "non-finite vector: {field}"),
            Self::NormalSlipComponent { normal_component } => {
                write!(f, "slip has normal component {normal_component}")
            }
            Self::InvalidHeatPartition { sum } => {
                write!(f, "heat partition must sum to one, got {sum}")
            }
            Self::InvalidDissipationStep { field } => {
                write!(f, "invalid dissipation step: {field}")
            }
            Self::InvalidApplicabilityRange { field } => {
                write!(f, "invalid applicability range: {field}")
            }
            Self::OutsideApplicability {
                field,
                value,
                minimum,
                maximum,
            } => write!(
                f,
                "{field}={value} lies outside declared applicability [{minimum}, {maximum}]"
            ),
            Self::TangentialSolve { residual_n, tolerance_n, iterations } => write!(
                f, "tangential root residual {residual_n} N exceeds {tolerance_n} N after {iterations} iterations"
            ),
        }
    }
}
impl std::error::Error for TriboError {}

/// Dry-friction ladder. Parameters are caller-supplied and retain only caller authority.
#[derive(Debug, Clone, PartialEq)]
pub enum FrictionLaw {
    /// Coulomb static and kinetic coefficients.
    Coulomb {
        /// Static friction coefficient at the stick limit.
        static_mu: f64,
        /// Kinetic sliding friction coefficient.
        kinetic_mu: f64,
    },
    /// `mu_zero + slope_per_speed * |v|`, lower-clamped at zero.
    VelocityDependent {
        /// Friction coefficient extrapolated to zero sliding speed.
        static_mu: f64,
        /// Speed-independent base coefficient.
        mu_zero: f64,
        /// Linear growth of the coefficient per unit sliding speed.
        slope_per_speed: f64,
    },
    /// Exponential Stribeck decay plus a non-negative viscous coefficient.
    Stribeck {
        /// Static friction coefficient at the stick limit.
        static_mu: f64,
        /// Kinetic sliding friction coefficient.
        kinetic_mu: f64,
        /// Decay speed scale of the Stribeck exponential [m/s].
        characteristic_speed: f64,
        /// Additional viscous traction growth per unit sliding speed.
        viscous_per_speed: f64,
    },
    /// Memoryless hyperbolic velocity weakening:
    /// `mu(v) = kinetic_mu + (static_mu-kinetic_mu)/(1+|v|/v0)`.
    /// Equivalently `mu_d + K/(|v|+v0)`, with `K=(mu_s-mu_d)*v0`.
    /// This steady sliding law does not supply thermal/third-body hysteresis.
    Hyperbolic {
        /// Static capacity and one-sided zero-speed sliding coefficient.
        static_mu: f64,
        /// Asymptotic sliding coefficient at high speed.
        kinetic_mu: f64,
        /// Physical weakening speed v0 [m/s], NOT an ODE regularization scale.
        characteristic_speed: f64,
    },
    /// Memoryless shifted power-law weakening:
    /// `mu(v) = kinetic_mu + (static_mu-kinetic_mu)*(1+|v|/v0)^(-exponent)`.
    /// `exponent = 1` is the [`Self::Hyperbolic`] curve. With `kinetic_mu = 0`
    /// it is `C*(|v|+v0)^(-exponent)`, `C = static_mu*v0^exponent`, the form of
    /// a measured rosin fit ([`Self::rosin_woodhouse_galluzzo_2025_eq13`]).
    /// This steady sliding law does not supply thermal/third-body hysteresis.
    ShiftedPower {
        /// Static capacity and one-sided zero-speed sliding coefficient.
        static_mu: f64,
        /// Asymptotic sliding coefficient at high speed.
        kinetic_mu: f64,
        /// Physical weakening speed v0 [m/s], NOT an ODE regularization scale.
        characteristic_speed: f64,
        /// Positive decay exponent of the weakening term.
        exponent: f64,
    },
}

impl FrictionLaw {
    /// Woodhouse & Galluzzo (2025), "Enhanced tribological modelling of
    /// violin rosin", Tribology Letters, doi:10.1007/s11249-025-02062-4,
    /// eq. (13), p. 11 of the accepted manuscript: the revised fit to MEASURED
    /// steady sliding of a rosin-coated contact, `mu = 0.2 (|v| + 0.011)^-0.4`
    /// with `v` in m/s. Section 4 uses it "throughout" in place of the
    /// eq. (1) fit, because rosin above its glass transition should give
    /// `mu -> 0` at high sliding speed and eq. (1) nearly contravenes their
    /// inequality (12). The measured points span about 0.3 m/s; beyond that
    /// this is the fit's own trend. The static capacity is the curve's
    /// zero-speed limit `0.2 * 0.011^-0.4` (about 1.215) and the asymptote is 0.
    #[must_use]
    pub fn rosin_woodhouse_galluzzo_2025_eq13() -> Self {
        use rosin_thermal::finite_memory::{COEFFICIENT, EXPONENT, OFFSET_M_S};
        Self::ShiftedPower {
            static_mu: COEFFICIENT * det::pow(OFFSET_M_S, -EXPONENT),
            kinetic_mu: 0.0,
            characteristic_speed: OFFSET_M_S,
            exponent: EXPONENT,
        }
    }

    /// Reports static capacity at rest; during sliding traction opposes the checked tangent slip.
    pub fn evaluate(
        &self,
        interface: &InterfaceSystemRef,
        normal_force: f64,
        slip: TangentialSlip,
    ) -> Result<FrictionResponse, TriboError> {
        interface.validate()?;
        nonnegative_finite(normal_force, "normal_force")?;
        self.validate()?;
        let static_limit = checked_mul(self.static_mu(), normal_force, "static_limit")?;
        let speed = slip.speed()?;
        if speed == 0.0 {
            return Ok(FrictionResponse {
                regime: FrictionRegime::Sticking,
                static_limit,
                kinetic_coefficient: None,
                traction_n: [0.0; 3],
                dissipated_power_w: 0.0,
                provenance: interface.provenance.clone(),
            });
        }
        let coefficient = self.kinetic_mu(speed)?;
        let magnitude = checked_mul(coefficient, normal_force, "friction_magnitude")?;
        let traction_n = scale_checked(slip.velocity_mps, -magnitude / speed, "traction")?;
        let dissipated_power_w = -stable_dot(traction_n, slip.velocity_mps, "friction_power")?;
        nonnegative_finite(dissipated_power_w, "friction_power")?;
        Ok(FrictionResponse {
            regime: FrictionRegime::Sliding,
            static_limit,
            kinetic_coefficient: Some(coefficient),
            traction_n,
            dissipated_power_w,
            provenance: interface.provenance.clone(),
        })
    }

    /// Admit the declared coefficients without a velocity, load or numerical ramp.
    /// This preserves constitutive ownership for callers that validate inactive
    /// contacts before evaluating any force.
    pub fn validate(&self) -> Result<(), TriboError> {
        let (static_mu, kinetic_mu) = match *self {
            Self::Coulomb {
                static_mu,
                kinetic_mu,
            }
            | Self::Stribeck {
                static_mu,
                kinetic_mu,
                ..
            }
            | Self::Hyperbolic {
                static_mu,
                kinetic_mu,
                ..
            }
            | Self::ShiftedPower {
                static_mu,
                kinetic_mu,
                ..
            } => (static_mu, kinetic_mu),
            Self::VelocityDependent {
                static_mu,
                mu_zero,
                slope_per_speed,
            } => {
                nonnegative_finite(slope_per_speed.abs(), "slope_per_speed")?;
                if !slope_per_speed.is_finite() {
                    return Err(TriboError::InvalidInput {
                        field: "slope_per_speed",
                    });
                }
                (static_mu, mu_zero)
            }
        };
        nonnegative_finite(static_mu, "static_mu")?;
        nonnegative_finite(kinetic_mu, "kinetic_mu")?;
        if kinetic_mu > static_mu {
            return Err(TriboError::InvalidInput {
                field: "kinetic_mu > static_mu",
            });
        }
        if let Self::Stribeck {
            characteristic_speed,
            viscous_per_speed,
            ..
        } = *self
        {
            positive_finite(characteristic_speed, "characteristic_speed")?;
            nonnegative_finite(viscous_per_speed, "viscous_per_speed")?;
        }
        if let Self::Hyperbolic { characteristic_speed, .. } = *self {
            positive_finite(characteristic_speed, "characteristic_speed")?;
        }
        if let Self::ShiftedPower { characteristic_speed, exponent, .. } = *self {
            positive_finite(characteristic_speed, "characteristic_speed")?;
            positive_finite(exponent, "exponent")?;
        }
        Ok(())
    }

    fn static_mu(&self) -> f64 {
        match *self {
            Self::Coulomb { static_mu, .. }
            | Self::VelocityDependent { static_mu, .. }
            | Self::Stribeck { static_mu, .. }
            | Self::Hyperbolic { static_mu, .. }
            | Self::ShiftedPower { static_mu, .. } => static_mu,
        }
    }

    /// Dimensionless static capacity; the mechanics owns the actual reaction.
    pub fn static_coefficient(&self) -> Result<f64, TriboError> {
        self.validate()?;
        Ok(self.static_mu())
    }

    /// Right-hand sliding limit as speed tends to zero. This is NOT a stick
    /// reaction. Implicit solvers use it at their kinetic bracket endpoint;
    /// selecting a new law must not require a second constitutive match there.
    pub fn zero_speed_kinetic_coefficient(&self) -> Result<f64, TriboError> {
        self.validate()?;
        Ok(match *self {
            Self::Coulomb { kinetic_mu, .. } => kinetic_mu,
            Self::VelocityDependent { mu_zero, .. } => mu_zero,
            Self::Stribeck { static_mu, .. }
            | Self::Hyperbolic { static_mu, .. }
            | Self::ShiftedPower { static_mu, .. } => static_mu,
        })
    }

    fn kinetic_mu(&self, speed: f64) -> Result<f64, TriboError> {
        Ok(self.kinetic_sample::<false>(speed)?.0)
    }

    // The value-only instantiation does not evaluate a derivative. Keep the
    // coefficient operation trees unchanged, including their checked sums;
    // both consumers share the same single exponential/power evaluation.
    fn kinetic_sample<const WITH_SLOPE: bool>(&self, speed: f64) -> Result<(f64, f64), TriboError> {
        let mut slope = 0.0;
        let candidate = match *self {
            Self::Coulomb { kinetic_mu, .. } => kinetic_mu,
            Self::Hyperbolic {
                static_mu,
                kinetic_mu,
                characteristic_speed,
            } => {
                // Keep both quotients <= 1 instead of overflowing v/v0 or
                // v+v0. No clipping, fitted tail, or numerical speed is used.
                let fraction = if speed <= characteristic_speed {
                    1.0 / (1.0 + speed / characteristic_speed)
                } else {
                    let inverse = characteristic_speed / speed;
                    inverse / (1.0 + inverse)
                };
                if WITH_SLOPE {
                    // -Delta_mu*v0/(v+v0)^2, without forming a dimensional
                    // square or losing the derivative when mu rounds to mu_d.
                    let delta = static_mu - kinetic_mu;
                    slope = -if speed <= characteristic_speed {
                        let sum = 1.0 + speed / characteristic_speed;
                        slope_product_ratio([delta], [characteristic_speed, sum, sum])
                    } else {
                        let sum = 1.0 + characteristic_speed / speed;
                        slope_product_ratio([delta, characteristic_speed], [speed, speed, sum, sum])
                    };
                }
                kinetic_mu + (static_mu - kinetic_mu) * fraction
            }
            Self::ShiftedPower {
                static_mu,
                kinetic_mu,
                characteristic_speed,
                exponent,
            } => {
                let ratio = speed / characteristic_speed;
                finite(ratio, "shifted_power_speed_ratio")?;
                let decay = det::pow(1.0 + ratio, -exponent);
                finite(decay, "shifted_power_decay")?;
                if WITH_SLOPE {
                    let delta = static_mu - kinetic_mu;
                    let scale = characteristic_speed.max(speed);
                    let sum = 1.0 + characteristic_speed.min(speed) / scale;
                    // -n*Delta_mu*(1+v/v0)^-n/(v+v0).
                    slope = -if decay == 0.0 && delta > 0.0 {
                        vanished_decay_slope(
                            det::ln(delta) + det::ln(exponent)
                                - exponent * det::ln(1.0 + ratio)
                                - det::ln(scale)
                                - det::ln(sum),
                        )?
                    } else {
                        slope_product_ratio([delta, decay, exponent], [scale, sum])
                    };
                }
                checked_add(
                    kinetic_mu,
                    checked_mul(static_mu - kinetic_mu, decay, "shifted_power_mu")?,
                    "shifted_power_mu",
                )?
            }
            Self::VelocityDependent {
                mu_zero,
                slope_per_speed,
                ..
            } => {
                let unclamped = checked_add(
                    mu_zero,
                    checked_mul(slope_per_speed, speed, "velocity_mu")?,
                    "velocity_mu",
                )?;
                if WITH_SLOPE {
                    slope = if unclamped > 0.0 {
                        slope_per_speed
                    } else if unclamped == 0.0 {
                        slope_per_speed.max(0.0)
                    } else {
                        0.0
                    };
                }
                unclamped.max(0.0)
            }
            Self::Stribeck {
                static_mu,
                kinetic_mu,
                characteristic_speed,
                viscous_per_speed,
            } => {
                let ratio = speed / characteristic_speed;
                finite(ratio, "stribeck_speed_ratio")?;
                let decay = det::exp(-(ratio * ratio));
                finite(decay, "stribeck_decay")?;
                if WITH_SLOPE {
                    let delta = static_mu - kinetic_mu;
                    // mu' = eta - 2*Delta_mu*v*exp(-(v/v0)^2)/v0^2.
                    // Retain the decay itself, not the rounded mu-mu_d.
                    let weakening = if decay == 0.0 && delta > 0.0 && speed > 0.0 {
                        vanished_decay_slope(
                            det::ln(delta) + core::f64::consts::LN_2 + det::ln(speed)
                                - 2.0 * det::ln(characteristic_speed)
                                - ratio * ratio,
                        )?
                    } else {
                        slope_product_ratio(
                            [delta, decay, 2.0, speed],
                            [characteristic_speed, characteristic_speed],
                        )
                    };
                    slope = viscous_per_speed - weakening;
                }
                checked_add(
                    checked_add(
                        kinetic_mu,
                        checked_mul(static_mu - kinetic_mu, decay, "stribeck_mu")?,
                        "stribeck_mu",
                    )?,
                    checked_mul(viscous_per_speed, speed, "stribeck_mu")?,
                    "stribeck_mu",
                )?
            }
        };
        nonnegative_finite(candidate, "kinetic_coefficient")?;
        finite(slope, "kinetic_coefficient_slope")?;
        Ok((candidate, slope))
    }

    /// Kinetic coefficient `μ(|v|)` at a strictly positive slip speed.
    ///
    /// # Errors
    /// Non-physical law parameters or a non-positive speed.
    pub fn kinetic_coefficient(&self, speed: f64) -> Result<f64, TriboError> {
        self.validate()?;
        positive_finite(speed, "slip_speed")?;
        self.kinetic_mu(speed)
    }

    /// Kinetic coefficient and analytic derivative `d mu / d speed` [s/m].
    ///
    /// Speed is a nonnegative magnitude. At zero this returns the right-hand
    /// sliding limit, not a static reaction or a derivative of a numerical
    /// regularization. The lower-clamped linear law also uses its right-hand
    /// derivative at the clamp. Coefficient bits at positive speeds match
    /// [`Self::kinetic_coefficient`]; an exponential/power decay is shared with
    /// its derivative, including when adding it to the kinetic floor loses it.
    ///
    /// # Errors
    /// Invalid parameters/speed, unrepresentable results, or a decay that
    /// rounds to zero before its amplified derivative can be resolved.
    pub fn kinetic_coefficient_and_slope(&self, speed: f64) -> Result<(f64, f64), TriboError> {
        self.validate()?;
        nonnegative_finite(speed, "slip_speed")?;
        let (coefficient, slope) = self.kinetic_sample::<true>(speed)?;
        let coefficient = if speed == 0.0 {
            self.zero_speed_kinetic_coefficient()?
        } else {
            coefficient
        };
        Ok((coefficient, slope))
    }

    /// Regularized 1-D traction for an explicit ODE embedding.
    ///
    /// [`Self::evaluate`] still returns zero traction at rest: it never
    /// invents a stick reaction. This map is the 1-D analogue of the
    /// fs-contact smooth adapter. A declared scale `regularization_m_s`
    /// joins the origin linearly to the kinetic traction at that scale,
    /// then follows [`Self::kinetic_coefficient`]. Matching the kinetic
    /// endpoint removes DEF-06's static/kinetic jump; it changes the
    /// low-speed ODE slope, not the set-valued static capacity. The force on the
    /// body whose relative velocity is `v_rel` opposes that velocity,
    /// so `-F v_rel ≥ 0`.
    ///
    /// A bow, a brake pad, and a fault are the same law. Music is not
    /// a special case.
    ///
    /// # Errors
    /// Non-physical coefficients, a non-positive regularization, or a
    /// non-finite input.
    pub fn regularized_traction_1d(
        &self,
        v_rel: f64,
        normal_n: f64,
        regularization_m_s: f64,
    ) -> Result<f64, TriboError> {
        self.validate()?;
        nonnegative_finite(normal_n, "normal_force")?;
        positive_finite(regularization_m_s, "regularization_m_s")?;
        finite(v_rel, "relative_velocity")?;
        let speed = v_rel.abs();
        if speed == 0.0 {
            return Ok(0.0);
        }
        let mu = if speed < regularization_m_s {
            self.kinetic_mu(regularization_m_s)? * (speed / regularization_m_s)
        } else {
            self.kinetic_mu(speed)?
        };
        let force = -mu * normal_n * v_rel.signum();
        finite(force, "regularized_traction")?;
        Ok(force)
    }
}

/// Contact solver branch represented by a friction response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrictionRegime {
    /// Contact patches stick; tangential traction stays below the static limit.
    Sticking,
    /// Contact slides; kinetic traction applies with dissipation.
    Sliding,
}

/// One friction query result; all force values are newtons and power is watts.
#[derive(Debug, Clone, PartialEq)]
pub struct FrictionResponse {
    /// Resolved contact solver branch.
    pub regime: FrictionRegime,
    /// Static traction ceiling in newtons for this query.
    pub static_limit: f64,
    /// Kinetic coefficient when the branch is `Sliding`.
    pub kinetic_coefficient: Option<f64>,
    traction_n: [f64; 3],
    dissipated_power_w: f64,
    provenance: InputProvenance,
}
impl FrictionResponse {
    /// Tangential traction vector in newtons, expressed in the interface frame.
    #[must_use]
    pub const fn traction_n(&self) -> [f64; 3] {
        self.traction_n
    }
    /// Dissipated friction power in watts.
    #[must_use]
    pub const fn dissipated_power_w(&self) -> f64 {
        self.dissipated_power_w
    }
    /// Provenance of the inputs that produced this response.
    #[must_use]
    pub fn provenance(&self) -> &InputProvenance {
        &self.provenance
    }
}

/// Closed non-negative applicability interval in the SI unit of its owning field.
///
/// The range itself carries no material admission or uncertainty authority.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ApplicabilityRange {
    minimum: f64,
    maximum: f64,
}

impl ApplicabilityRange {
    /// Builds a finite closed interval with `0 <= minimum <= maximum`.
    pub fn new(minimum: f64, maximum: f64) -> Result<Self, TriboError> {
        nonnegative_finite(minimum, "applicability.minimum")?;
        nonnegative_finite(maximum, "applicability.maximum")?;
        if minimum > maximum {
            return Err(TriboError::InvalidApplicabilityRange {
                field: "minimum > maximum",
            });
        }
        Ok(Self { minimum, maximum })
    }

    /// Inclusive lower bound.
    #[must_use]
    pub const fn minimum(&self) -> f64 {
        self.minimum
    }

    /// Inclusive upper bound.
    #[must_use]
    pub const fn maximum(&self) -> f64 {
        self.maximum
    }

    fn require_contains(self, value: f64, field: &'static str) -> Result<(), TriboError> {
        nonnegative_finite(value, field)?;
        if value < self.minimum || value > self.maximum {
            return Err(TriboError::OutsideApplicability {
                field,
                value,
                minimum: self.minimum,
                maximum: self.maximum,
            });
        }
        Ok(())
    }
}

/// Validity domain declared by a dry-friction system card.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DryFrictionApplicability {
    temperature_kelvin: ApplicabilityRange,
    contact_pressure_pa: ApplicabilityRange,
    slip_speed_mps: ApplicabilityRange,
}

impl DryFrictionApplicability {
    /// Builds an ordered dry-law validity domain. Temperature is absolute and
    /// therefore has a strictly positive lower bound.
    pub fn new(
        temperature_kelvin: ApplicabilityRange,
        contact_pressure_pa: ApplicabilityRange,
        slip_speed_mps: ApplicabilityRange,
    ) -> Result<Self, TriboError> {
        if temperature_kelvin.minimum == 0.0 {
            return Err(TriboError::InvalidApplicabilityRange {
                field: "temperature_kelvin.minimum",
            });
        }
        Ok(Self {
            temperature_kelvin,
            contact_pressure_pa,
            slip_speed_mps,
        })
    }

    /// Declared absolute-temperature domain [K].
    #[must_use]
    pub const fn temperature_kelvin(&self) -> ApplicabilityRange {
        self.temperature_kelvin
    }

    /// Declared nominal-contact-pressure domain [Pa].
    #[must_use]
    pub const fn contact_pressure_pa(&self) -> ApplicabilityRange {
        self.contact_pressure_pa
    }

    /// Declared tangential slip-speed domain [m/s].
    #[must_use]
    pub const fn slip_speed_mps(&self) -> ApplicabilityRange {
        self.slip_speed_mps
    }

    fn require_contains(self, state: DryFrictionState) -> Result<(), TriboError> {
        positive_finite(state.temperature_kelvin, "temperature_kelvin")?;
        self.temperature_kelvin
            .require_contains(state.temperature_kelvin, "temperature_kelvin")?;
        self.contact_pressure_pa
            .require_contains(state.contact_pressure_pa, "contact_pressure_pa")?;
        self.slip_speed_mps
            .require_contains(state.slip_speed_mps, "slip_speed_mps")
    }
}

/// Runtime state checked against a `DryFrictionApplicability` domain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DryFrictionState {
    temperature_kelvin: f64,
    contact_pressure_pa: f64,
    slip_speed_mps: f64,
}

impl DryFrictionState {
    /// Creates a finite SI state. Domain admission happens through the card.
    pub fn new(
        temperature_kelvin: f64,
        contact_pressure_pa: f64,
        slip_speed_mps: f64,
    ) -> Result<Self, TriboError> {
        positive_finite(temperature_kelvin, "temperature_kelvin")?;
        nonnegative_finite(contact_pressure_pa, "contact_pressure_pa")?;
        nonnegative_finite(slip_speed_mps, "slip_speed_mps")?;
        Ok(Self {
            temperature_kelvin,
            contact_pressure_pa,
            slip_speed_mps,
        })
    }

    /// Absolute temperature [K].
    #[must_use]
    pub const fn temperature_kelvin(&self) -> f64 {
        self.temperature_kelvin
    }

    /// Nominal contact pressure [Pa].
    #[must_use]
    pub const fn contact_pressure_pa(&self) -> f64 {
        self.contact_pressure_pa
    }

    /// Tangential slip-speed magnitude [m/s].
    #[must_use]
    pub const fn slip_speed_mps(&self) -> f64 {
        self.slip_speed_mps
    }
}

/// Dependency-independent, ordered dry-interface card.
///
/// This is deliberately card-*style*, rather than an alias of the pending
/// `fs-matdb` card: no seed-data admission is available in this leaf. It binds
/// the existing ordered surface/history identity, caller authority, law, and
/// validity domain so consumers cannot silently use a scalar coefficient beyond
/// the declared state regime.
#[derive(Debug, Clone, PartialEq)]
pub struct DryInterfaceSystemCard {
    interface: InterfaceSystemRef,
    friction_law: FrictionLaw,
    applicability: DryFrictionApplicability,
}

impl DryInterfaceSystemCard {
    /// Creates an immutable ordered interface card without upgrading caller authority.
    pub fn new(
        interface: InterfaceSystemRef,
        friction_law: FrictionLaw,
        applicability: DryFrictionApplicability,
    ) -> Result<Self, TriboError> {
        interface.validate()?;
        friction_law.validate()?;
        Ok(Self {
            interface,
            friction_law,
            applicability,
        })
    }

    /// The ordered surface/history identity retained by the card.
    #[must_use]
    pub const fn interface(&self) -> &InterfaceSystemRef {
        &self.interface
    }

    /// The caller-declared friction rung.
    #[must_use]
    pub const fn friction_law(&self) -> &FrictionLaw {
        &self.friction_law
    }

    /// The closed state domain required for queries.
    #[must_use]
    pub const fn applicability(&self) -> DryFrictionApplicability {
        self.applicability
    }

    /// Admit a physical state without evaluating traction or allocating a receipt.
    /// Implicit contact solvers use this same domain check on their actual
    /// initial, work-conjugate and endpoint rates. This is not a force-law or
    /// trajectory certificate; the solver still owns its force/work equations.
    pub fn validate_state(&self, state: DryFrictionState) -> Result<(), TriboError> {
        self.applicability.require_contains(state)
    }

    /// Evaluates only after state-domain and tangential-speed consistency checks.
    pub fn query(
        &self,
        state: DryFrictionState,
        normal_force_n: f64,
        slip: TangentialSlip,
    ) -> Result<FrictionQueryReceipt, TriboError> {
        self.validate_state(state)?;
        let slip_speed_mps = slip.speed()?;
        if (slip_speed_mps == 0.0) != (state.slip_speed_mps == 0.0) {
            return Err(TriboError::InvalidInput {
                field: "state.slip_speed_mps",
            });
        }
        let mismatch = (slip_speed_mps - state.slip_speed_mps).abs();
        if mismatch > EPSILON * slip_speed_mps.max(state.slip_speed_mps) {
            return Err(TriboError::InvalidInput {
                field: "state.slip_speed_mps",
            });
        }
        self.applicability
            .slip_speed_mps
            .require_contains(slip_speed_mps, "slip_speed_mps")?;
        let response = self
            .friction_law
            .evaluate(&self.interface, normal_force_n, slip)?;
        Ok(FrictionQueryReceipt { state, response })
    }
}

/// A card-checked friction response with the exact admitted runtime state.
#[derive(Debug, Clone, PartialEq)]
pub struct FrictionQueryReceipt {
    state: DryFrictionState,
    response: FrictionResponse,
}

impl FrictionQueryReceipt {
    /// State checked against the immutable card domain.
    #[must_use]
    pub const fn state(&self) -> DryFrictionState {
        self.state
    }

    /// Friction response retaining the card interface provenance.
    #[must_use]
    pub const fn response(&self) -> &FrictionResponse {
        &self.response
    }
}

/// Hertz sphere/plane geometry and modulus, in metres and pascals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HertzSpherePlane {
    /// Equivalent sphere radius in metres; strictly positive.
    pub effective_radius: f64,
    /// Reduced (effective) elastic modulus in pascals; strictly positive.
    pub reduced_modulus: f64,
}
/// Hertz sphere/plane response: newtons, metres, pascals respectively.
#[derive(Debug, Clone, PartialEq)]
pub struct HertzSphereResponse {
    /// Normal contact force in newtons.
    pub normal_force_n: f64,
    /// Circular contact-patch radius in metres.
    pub contact_radius_m: f64,
    /// Peak Hertzian pressure in pascals.
    pub peak_pressure_pa: f64,
    provenance: InputProvenance,
}
impl HertzSphereResponse {
    /// Provenance of the interface and geometry inputs behind this response.
    #[must_use]
    pub fn provenance(&self) -> &InputProvenance {
        &self.provenance
    }
}

impl HertzSpherePlane {
    /// Elastic closed-form response for non-negative indentation in metres.
    pub fn response(
        self,
        interface: &InterfaceSystemRef,
        indentation_m: f64,
    ) -> Result<HertzSphereResponse, TriboError> {
        interface.validate()?;
        positive_finite(self.effective_radius, "effective_radius")?;
        positive_finite(self.reduced_modulus, "reduced_modulus")?;
        nonnegative_finite(indentation_m, "indentation_m")?;
        let contact_radius_m = checked_sqrt(
            checked_mul(self.effective_radius, indentation_m, "contact_radius")?,
            "contact_radius",
        )?;
        let normal_force_n = checked_mul(
            4.0 / 3.0,
            checked_mul(
                self.reduced_modulus,
                checked_mul(
                    self.effective_radius.sqrt(),
                    // x^{3/2} as x*sqrt(x): mul and the correctly-rounded
                    // sqrt are IEEE-exact, so this is bit-stable on every
                    // conforming target (det routing, bead 3ez8g.7.3).
                    indentation_m * indentation_m.sqrt(),
                    "normal_force",
                )?,
                "normal_force",
            )?,
            "normal_force",
        )?;
        let peak_pressure_pa = if contact_radius_m == 0.0 {
            0.0
        } else {
            let area = checked_mul(
                core::f64::consts::PI,
                checked_mul(contact_radius_m, contact_radius_m, "contact_area")?,
                "contact_area",
            )?;
            checked_mul(1.5, normal_force_n / area, "peak_pressure")?
        };
        nonnegative_finite(peak_pressure_pa, "peak_pressure")?;
        Ok(HertzSphereResponse {
            normal_force_n,
            contact_radius_m,
            peak_pressure_pa,
            provenance: interface.provenance.clone(),
        })
    }
}

/// Hertz cylinder/plane geometry and reduced modulus, in metres and pascals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HertzCylinderPlane {
    /// Equivalent cylinder radius in metres; strictly positive.
    pub effective_radius: f64,
    /// Reduced (effective) elastic modulus in pascals; strictly positive.
    pub reduced_modulus: f64,
}
/// Hertz cylinder/plane response: half-width in metres and pressure in pascals.
#[derive(Debug, Clone, PartialEq)]
pub struct HertzCylinderResponse {
    /// Half-contact width of the line patch in metres.
    pub half_width_m: f64,
    /// Peak line-contact pressure in pascals.
    pub peak_pressure_pa: f64,
    provenance: InputProvenance,
}
impl HertzCylinderResponse {
    /// Provenance of the interface and geometry inputs behind this response.
    #[must_use]
    pub fn provenance(&self) -> &InputProvenance {
        &self.provenance
    }
}

impl HertzCylinderPlane {
    /// Elastic line-contact response for normal line load in N/m.
    pub fn response(
        self,
        interface: &InterfaceSystemRef,
        normal_line_load_n_per_m: f64,
    ) -> Result<HertzCylinderResponse, TriboError> {
        interface.validate()?;
        positive_finite(self.effective_radius, "effective_radius")?;
        positive_finite(self.reduced_modulus, "reduced_modulus")?;
        nonnegative_finite(normal_line_load_n_per_m, "normal_line_load_n_per_m")?;
        let numerator = checked_mul(
            4.0,
            checked_mul(
                normal_line_load_n_per_m,
                self.effective_radius,
                "half_width",
            )?,
            "half_width",
        )?;
        let denominator = checked_mul(core::f64::consts::PI, self.reduced_modulus, "half_width")?;
        let half_width_m = checked_sqrt(numerator / denominator, "half_width")?;
        let peak_pressure_pa = if half_width_m == 0.0 {
            0.0
        } else {
            checked_mul(
                2.0,
                normal_line_load_n_per_m
                    / checked_mul(core::f64::consts::PI, half_width_m, "peak_pressure")?,
                "peak_pressure",
            )?
        };
        nonnegative_finite(peak_pressure_pa, "peak_pressure")?;
        Ok(HertzCylinderResponse {
            half_width_m,
            peak_pressure_pa,
            provenance: interface.provenance.clone(),
        })
    }
}

/// Generic rolling/contour loss protocol.
pub trait ResistanceLaw {
    /// Produces efforts opposing their matching signed rates and non-negative dissipation.
    fn evaluate(
        &self,
        interface: &InterfaceSystemRef,
        input: ResistanceInput,
    ) -> Result<ResistanceResponse, TriboError>;
}

/// Inputs shared by the supplied scalar resistance laws.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResistanceInput {
    /// Normal contact force in newtons; non-negative.
    pub normal_force_n: f64,
    /// Signed angular rate of the rolling contact in rad/s.
    pub angular_speed_rad_s: f64,
    /// Signed contour (translational) speed in m/s.
    pub contour_speed_mps: f64,
}
impl ResistanceInput {
    fn validate(self) -> Result<(), TriboError> {
        nonnegative_finite(self.normal_force_n, "normal_force_n")?;
        finite(self.angular_speed_rad_s, "angular_speed_rad_s")?;
        finite(self.contour_speed_mps, "contour_speed_mps")
    }
}
/// Response from one resistance mechanism.
#[derive(Debug, Clone, PartialEq)]
pub struct ResistanceResponse {
    /// Opposing rolling moment in newton-metres.
    pub rolling_moment_n_m: f64,
    /// Opposing contour force in newtons.
    pub contour_force_n: f64,
    dissipated_power_w: f64,
    provenance: InputProvenance,
}
impl ResistanceResponse {
    /// Non-negative dissipated power in watts.
    #[must_use]
    pub const fn dissipated_power_w(&self) -> f64 {
        self.dissipated_power_w
    }
    /// Provenance of the interface inputs behind this resistance response.
    #[must_use]
    pub fn provenance(&self) -> &InputProvenance {
        &self.provenance
    }
}

/// A caller-supplied rolling moment arm in metres; it carries no calibration claim.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantRollingMoment {
    /// Rolling moment arm in metres; non-negative.
    pub moment_arm_m: f64,
}
impl ResistanceLaw for ConstantRollingMoment {
    fn evaluate(
        &self,
        interface: &InterfaceSystemRef,
        input: ResistanceInput,
    ) -> Result<ResistanceResponse, TriboError> {
        interface.validate()?;
        input.validate()?;
        nonnegative_finite(self.moment_arm_m, "moment_arm_m")?;
        let rolling_moment_n_m = if input.angular_speed_rad_s == 0.0 {
            0.0
        } else {
            -input.angular_speed_rad_s.signum()
                * checked_mul(input.normal_force_n, self.moment_arm_m, "rolling_moment")?
        };
        let dissipated_power_w = -checked_mul(
            rolling_moment_n_m,
            input.angular_speed_rad_s,
            "rolling_power",
        )?;
        nonnegative_finite(dissipated_power_w, "rolling_power")?;
        Ok(ResistanceResponse {
            rolling_moment_n_m,
            contour_force_n: 0.0,
            dissipated_power_w,
            provenance: interface.provenance.clone(),
        })
    }
}

/// A caller-supplied contour force in newtons; it carries no geometry/calibration claim.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantContourForce {
    /// Constant contour opposing force in newtons; non-negative.
    pub force_n: f64,
}
impl ResistanceLaw for ConstantContourForce {
    fn evaluate(
        &self,
        interface: &InterfaceSystemRef,
        input: ResistanceInput,
    ) -> Result<ResistanceResponse, TriboError> {
        interface.validate()?;
        input.validate()?;
        nonnegative_finite(self.force_n, "force_n")?;
        let contour_force_n = if input.contour_speed_mps == 0.0 {
            0.0
        } else {
            -input.contour_speed_mps.signum() * self.force_n
        };
        let dissipated_power_w =
            -checked_mul(contour_force_n, input.contour_speed_mps, "contour_power")?;
        nonnegative_finite(dissipated_power_w, "contour_power")?;
        Ok(ResistanceResponse {
            rolling_moment_n_m: 0.0,
            contour_force_n,
            dissipated_power_w,
            provenance: interface.provenance.clone(),
        })
    }
}

/// Validated fractional allocation of frictional work.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeatPartition {
    surface_a: f64,
    surface_b: f64,
    other: f64,
}
impl HeatPartition {
    /// Builds a partition whose fractions are non-negative and sum to one.
    pub fn new(surface_a: f64, surface_b: f64, other: f64) -> Result<Self, TriboError> {
        let value = Self {
            surface_a,
            surface_b,
            other,
        };
        value.validate()?;
        Ok(value)
    }
    /// Incremental heat split for two homogeneous semi-infinite solids in
    /// perfect thermal contact: equal surface-temperature rise requires
    /// `q_a/e_a = q_b/e_b`, where thermal effusivity `e = k/sqrt(alpha)`.
    ///
    /// This is an explicitly selected short-time, one-dimensional conduction
    /// approximation, not a universal friction partition. The caller owns its
    /// geometry/time envelope, local material states and any separate heat
    /// exchange from unequal initial temperatures. No heat goes to a third body.
    pub fn semi_infinite_surfaces(
        surface_a: SurfaceThermalProperties,
        surface_b: SurfaceThermalProperties,
    ) -> Result<Self, TriboError> {
        let a = surface_a.conductivity_w_per_m_k / surface_a.diffusivity_m2_per_s.sqrt();
        let b = surface_b.conductivity_w_per_m_k / surface_b.diffusivity_m2_per_s.sqrt();
        positive_finite(a, "surface_a_thermal_effusivity")?;
        positive_finite(b, "surface_b_thermal_effusivity")?;
        // Normalize by the larger effusivity: a+b need not be representable
        // even when both input effusivities and their physical split are.
        let ratio = a.min(b) / a.max(b);
        positive_finite(ratio, "thermal_effusivity_ratio")?;
        let small = ratio / (1.0 + ratio);
        if a >= b {
            Self::new(1.0 - small, small, 0.0)
        } else {
            Self::new(small, 1.0 - small, 0.0)
        }
    }
    /// Fraction of frictional heat routed to surface A.
    #[must_use]
    pub const fn surface_a(&self) -> f64 {
        self.surface_a
    }
    /// Fraction of frictional heat routed to surface B.
    #[must_use]
    pub const fn surface_b(&self) -> f64 {
        self.surface_b
    }
    /// Fraction routed elsewhere (environment or non-contact bodies).
    #[must_use]
    pub const fn other(&self) -> f64 {
        self.other
    }
    fn validate(&self) -> Result<(), TriboError> {
        nonnegative_finite(self.surface_a, "surface_a")?;
        nonnegative_finite(self.surface_b, "surface_b")?;
        nonnegative_finite(self.other, "other")?;
        let sum = checked_add(
            checked_add(self.surface_a, self.surface_b, "heat_partition")?,
            self.other,
            "heat_partition",
        )?;
        if (sum - 1.0).abs() > EPSILON {
            return Err(TriboError::InvalidHeatPartition { sum });
        }
        Ok(())
    }
}

/// Thermal properties required by the bounded semi-infinite flash-temperature
/// candidate. They are caller data and carry no material-card admission.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceThermalProperties {
    conductivity_w_per_m_k: f64,
    diffusivity_m2_per_s: f64,
}

impl SurfaceThermalProperties {
    /// Creates a finite, positive thermal-property pair in SI units.
    pub fn new(conductivity_w_per_m_k: f64, diffusivity_m2_per_s: f64) -> Result<Self, TriboError> {
        positive_finite(conductivity_w_per_m_k, "conductivity_w_per_m_k")?;
        positive_finite(diffusivity_m2_per_s, "diffusivity_m2_per_s")?;
        Ok(Self {
            conductivity_w_per_m_k,
            diffusivity_m2_per_s,
        })
    }

    /// Thermal conductivity [W/(m K)].
    #[must_use]
    pub const fn conductivity_w_per_m_k(&self) -> f64 {
        self.conductivity_w_per_m_k
    }

    /// Thermal diffusivity [m²/s].
    #[must_use]
    pub const fn diffusivity_m2_per_s(&self) -> f64 {
        self.diffusivity_m2_per_s
    }
}

/// Inputs for a bounded, uniform-flux, semi-infinite-body flash-temperature
/// candidate. `surface_*` may be absent, which yields a typed `Unknown` rather
/// than inventing a thermal material property.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlashTemperatureInput {
    dissipated_power_w: f64,
    partition: HeatPartition,
    contact_area_m2: f64,
    exposure: FlashExposure,
    surface_a: Option<SurfaceThermalProperties>,
    surface_b: Option<SurfaceThermalProperties>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum FlashExposure {
    Traverse { length_m: f64, speed_mps: f64 },
    Duration(f64),
}

impl FlashTemperatureInput {
    /// Builds a flash candidate request. The dwell time is
    /// `traverse_length_m / slip_speed_mps`.
    pub fn new(
        dissipated_power_w: f64,
        partition: HeatPartition,
        contact_area_m2: f64,
        traverse_length_m: f64,
        slip_speed_mps: f64,
        surface_a: Option<SurfaceThermalProperties>,
        surface_b: Option<SurfaceThermalProperties>,
    ) -> Result<Self, TriboError> {
        nonnegative_finite(dissipated_power_w, "dissipated_power_w")?;
        partition.validate()?;
        positive_finite(contact_area_m2, "contact_area_m2")?;
        positive_finite(traverse_length_m, "traverse_length_m")?;
        positive_finite(slip_speed_mps, "slip_speed_mps")?;
        Ok(Self {
            dissipated_power_w,
            partition,
            contact_area_m2,
            exposure: FlashExposure::Traverse {
                length_m: traverse_length_m,
                speed_mps: slip_speed_mps,
            },
            surface_a,
            surface_b,
        })
    }

    /// A measured or resolved positive exposure duration, without inventing a
    /// traverse length or slip speed. This uses the SAME uniform-flux,
    /// semi-infinite response as `new`; duration alone supplies no moving-source
    /// geometry, heat partition or additional model validity.
    pub fn for_duration(
        dissipated_power_w: f64,
        partition: HeatPartition,
        contact_area_m2: f64,
        duration_s: f64,
        surface_a: Option<SurfaceThermalProperties>,
        surface_b: Option<SurfaceThermalProperties>,
    ) -> Result<Self, TriboError> {
        nonnegative_finite(dissipated_power_w, "dissipated_power_w")?;
        partition.validate()?;
        positive_finite(contact_area_m2, "contact_area_m2")?;
        positive_finite(duration_s, "flash_dwell_time_s")?;
        Ok(Self {
            dissipated_power_w,
            partition,
            contact_area_m2,
            exposure: FlashExposure::Duration(duration_s),
            surface_a,
            surface_b,
        })
    }
}

/// Reason a flash-temperature request has no physical-property closure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlashTemperatureUnknown {
    /// Nonzero allocated heat reaches surface A without its thermal properties.
    MissingSurfaceAThermalProperties,
    /// Nonzero allocated heat reaches surface B without its thermal properties.
    MissingSurfaceBThermalProperties,
}

/// Explicit model-form result of a flash-temperature request.
#[derive(Debug, Clone, PartialEq)]
pub enum FlashTemperatureEstimate {
    /// A bounded-model candidate, not an error enclosure or temperature-port solution.
    Candidate(FlashTemperatureCandidate),
    /// Insufficient thermal data; no candidate was fabricated.
    Unknown(FlashTemperatureUnknown),
}

/// Uniform-flux, semi-infinite-body temperature-rise candidate.
///
/// For each receiving surface the reported rise is
/// `2 q'' sqrt(alpha * t / pi) / k`, where `q''` is that surface's explicit
/// partition of frictional power divided by contact area and
/// `t = traverse_length / slip_speed`. This is a model-form estimate under the
/// stated assumptions, never a flash-temperature bound or a thermal solve.
#[derive(Debug, Clone, PartialEq)]
pub struct FlashTemperatureCandidate {
    surface_a_rise_k: f64,
    surface_b_rise_k: f64,
    dwell_time_s: f64,
    surface_a_heat_flux_w_per_m2: f64,
    surface_b_heat_flux_w_per_m2: f64,
    provenance: InputProvenance,
}

impl FlashTemperatureCandidate {
    /// Surface-A temperature-rise candidate [K].
    #[must_use]
    pub const fn surface_a_rise_k(&self) -> f64 {
        self.surface_a_rise_k
    }

    /// Surface-B temperature-rise candidate [K].
    #[must_use]
    pub const fn surface_b_rise_k(&self) -> f64 {
        self.surface_b_rise_k
    }

    /// Uniform heat-flux dwell time [s].
    #[must_use]
    pub const fn dwell_time_s(&self) -> f64 {
        self.dwell_time_s
    }

    /// Explicit surface-A flux share [W/m²].
    #[must_use]
    pub const fn surface_a_heat_flux_w_per_m2(&self) -> f64 {
        self.surface_a_heat_flux_w_per_m2
    }

    /// Explicit surface-B flux share [W/m²].
    #[must_use]
    pub const fn surface_b_heat_flux_w_per_m2(&self) -> f64 {
        self.surface_b_heat_flux_w_per_m2
    }

    /// Caller provenance from the ordered dry interface.
    #[must_use]
    pub fn provenance(&self) -> &InputProvenance {
        &self.provenance
    }
}

/// Computes a flash-temperature candidate or reports exactly which receiving
/// surface lacks data. The ordered dry interface is validated first.
pub fn flash_temperature_candidate(
    interface: &InterfaceSystemRef,
    input: FlashTemperatureInput,
) -> Result<FlashTemperatureEstimate, TriboError> {
    interface.validate()?;
    flash_temperature_with_provenance(interface.provenance.clone(), input)
}

pub(crate) fn flash_temperature_with_provenance(
    provenance: InputProvenance,
    input: FlashTemperatureInput,
) -> Result<FlashTemperatureEstimate, TriboError> {
    let dwell_time_s = match input.exposure {
        FlashExposure::Traverse { length_m, speed_mps } => {
            checked_div(length_m, speed_mps, "flash_dwell_time_s")?
        }
        FlashExposure::Duration(duration) => duration,
    };
    let surface_a_heat_flux_w_per_m2 = checked_div(
        checked_mul(
            input.dissipated_power_w,
            input.partition.surface_a,
            "surface_a_heat_power",
        )?,
        input.contact_area_m2,
        "surface_a_heat_flux",
    )?;
    let surface_b_heat_flux_w_per_m2 = checked_div(
        checked_mul(
            input.dissipated_power_w,
            input.partition.surface_b,
            "surface_b_heat_power",
        )?,
        input.contact_area_m2,
        "surface_b_heat_flux",
    )?;
    let surface_a = match (surface_a_heat_flux_w_per_m2 == 0.0, input.surface_a) {
        (true, _) => 0.0,
        (false, Some(properties)) => flash_rise_k(
            surface_a_heat_flux_w_per_m2,
            dwell_time_s,
            properties,
            "surface_a_flash_temperature",
        )?,
        (false, None) => {
            return Ok(FlashTemperatureEstimate::Unknown(
                FlashTemperatureUnknown::MissingSurfaceAThermalProperties,
            ));
        }
    };
    let surface_b = match (surface_b_heat_flux_w_per_m2 == 0.0, input.surface_b) {
        (true, _) => 0.0,
        (false, Some(properties)) => flash_rise_k(
            surface_b_heat_flux_w_per_m2,
            dwell_time_s,
            properties,
            "surface_b_flash_temperature",
        )?,
        (false, None) => {
            return Ok(FlashTemperatureEstimate::Unknown(
                FlashTemperatureUnknown::MissingSurfaceBThermalProperties,
            ));
        }
    };
    Ok(FlashTemperatureEstimate::Candidate(
        FlashTemperatureCandidate {
            surface_a_rise_k: surface_a,
            surface_b_rise_k: surface_b,
            dwell_time_s,
            surface_a_heat_flux_w_per_m2,
            surface_b_heat_flux_w_per_m2,
            provenance,
        },
    ))
}

fn flash_rise_k(
    heat_flux_w_per_m2: f64,
    dwell_time_s: f64,
    properties: SurfaceThermalProperties,
    field: &'static str,
) -> Result<f64, TriboError> {
    let diffusion_length_m = checked_sqrt(
        checked_div(
            checked_mul(properties.diffusivity_m2_per_s, dwell_time_s, field)?,
            core::f64::consts::PI,
            field,
        )?,
        field,
    )?;
    let rise_k = checked_div(
        checked_mul(
            2.0,
            checked_mul(heat_flux_w_per_m2, diffusion_length_m, field)?,
            field,
        )?,
        properties.conductivity_w_per_m_k,
        field,
    )?;
    nonnegative_finite(rise_k, field)?;
    Ok(rise_k)
}

/// A closed, validated dissipative-work increment in joules.
#[derive(Debug, Clone, Copy, PartialEq)]
// Bead frankensim-30cz7: the `_j` (joule) suffix is deliberate unit vocabulary;
// renaming would break caller-facing field semantics for a lint preference.
#[allow(clippy::struct_field_names)]
pub struct DissipationStep {
    total_work_j: f64,
    surface_a_heat_j: f64,
    surface_b_heat_j: f64,
    other_work_j: f64,
}
impl DissipationStep {
    /// Multiplies a non-negative power (W) and duration (s), then applies a checked partition.
    pub fn from_power(
        dissipated_power_w: f64,
        duration_s: f64,
        partition: HeatPartition,
    ) -> Result<Self, TriboError> {
        nonnegative_finite(dissipated_power_w, "dissipated_power_w")?;
        nonnegative_finite(duration_s, "duration_s")?;
        let total_work_j = checked_mul(dissipated_power_w, duration_s, "total_work_j")?;
        Self::from_work(total_work_j, partition)
    }
    /// Partition non-negative work already integrated by its physical owner.
    ///
    /// This also admits instantaneous releases, such as an adhesive snap, with
    /// no invented power or duration. The caller supplies the physical thermal
    /// and nonthermal destinations; this constructor does not infer them.
    pub fn from_work(total_work_j: f64, partition: HeatPartition) -> Result<Self, TriboError> {
        nonnegative_finite(total_work_j, "total_work_j")?;
        partition.validate()?;
        let value = Self {
            total_work_j,
            surface_a_heat_j: checked_mul(total_work_j, partition.surface_a, "surface_a_heat_j")?,
            surface_b_heat_j: checked_mul(total_work_j, partition.surface_b, "surface_b_heat_j")?,
            other_work_j: checked_mul(total_work_j, partition.other, "other_work_j")?,
        };
        value.validate()?;
        Ok(value)
    }
    /// Total dissipative work of this increment [J].
    #[must_use]
    pub const fn total_work_j(&self) -> f64 {
        self.total_work_j
    }
    /// Frictional heat assigned to surface A [J].
    #[must_use]
    pub const fn surface_a_heat_j(&self) -> f64 {
        self.surface_a_heat_j
    }
    /// Frictional heat assigned to surface B [J].
    #[must_use]
    pub const fn surface_b_heat_j(&self) -> f64 {
        self.surface_b_heat_j
    }
    /// Work routed to neither contact surface [J].
    #[must_use]
    pub const fn other_work_j(&self) -> f64 {
        self.other_work_j
    }
    fn validate(&self) -> Result<(), TriboError> {
        nonnegative_finite(self.total_work_j, "total_work_j").map_err(|_| {
            TriboError::InvalidDissipationStep {
                field: "total_work_j",
            }
        })?;
        nonnegative_finite(self.surface_a_heat_j, "surface_a_heat_j").map_err(|_| {
            TriboError::InvalidDissipationStep {
                field: "surface_a_heat_j",
            }
        })?;
        nonnegative_finite(self.surface_b_heat_j, "surface_b_heat_j").map_err(|_| {
            TriboError::InvalidDissipationStep {
                field: "surface_b_heat_j",
            }
        })?;
        nonnegative_finite(self.other_work_j, "other_work_j").map_err(|_| {
            TriboError::InvalidDissipationStep {
                field: "other_work_j",
            }
        })?;
        let channels = checked_add(
            checked_add(
                self.surface_a_heat_j,
                self.surface_b_heat_j,
                "dissipation_channels",
            )
            .map_err(|_| TriboError::InvalidDissipationStep { field: "channels" })?,
            self.other_work_j,
            "dissipation_channels",
        )
        .map_err(|_| TriboError::InvalidDissipationStep { field: "channels" })?;
        let closure_tol = if self.total_work_j == 0.0 {
            0.0
        } else {
            EPSILON * self.total_work_j
        };
        if (channels - self.total_work_j).abs() > closure_tol {
            return Err(TriboError::InvalidDissipationStep { field: "closure" });
        }
        Ok(())
    }
}

/// Caller-owned, checked cumulative work ledger.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
// Bead frankensim-30cz7: the `_j` (joule) suffix is deliberate unit vocabulary;
// renaming would break caller-facing field semantics for a lint preference.
#[allow(clippy::struct_field_names)]
pub struct WorkLedger {
    dissipated_work_j: f64,
    surface_a_heat_j: f64,
    surface_b_heat_j: f64,
    other_work_j: f64,
}
impl WorkLedger {
    /// Cumulative dissipated work [J].
    #[must_use]
    pub const fn dissipated_work_j(&self) -> f64 {
        self.dissipated_work_j
    }
    /// Cumulative heat assigned to surface A [J].
    #[must_use]
    pub const fn surface_a_heat_j(&self) -> f64 {
        self.surface_a_heat_j
    }
    /// Cumulative heat assigned to surface B [J].
    #[must_use]
    pub const fn surface_b_heat_j(&self) -> f64 {
        self.surface_b_heat_j
    }
    /// Cumulative declared non-surface work share [J].
    #[must_use]
    pub const fn other_work_j(&self) -> f64 {
        self.other_work_j
    }
    /// Validates the complete increment and candidate total before changing state.
    pub fn record(&mut self, step: DissipationStep) -> Result<(), TriboError> {
        step.validate()?;
        let dissipated_work_j = checked_add(
            self.dissipated_work_j,
            step.total_work_j,
            "dissipated_work_j",
        )?;
        let surface_a_heat_j = checked_add(
            self.surface_a_heat_j,
            step.surface_a_heat_j,
            "surface_a_heat_j",
        )?;
        let surface_b_heat_j = checked_add(
            self.surface_b_heat_j,
            step.surface_b_heat_j,
            "surface_b_heat_j",
        )?;
        let other_work_j = checked_add(self.other_work_j, step.other_work_j, "other_work_j")?;
        nonnegative_finite(dissipated_work_j, "dissipated_work_j")?;
        nonnegative_finite(surface_a_heat_j, "surface_a_heat_j")?;
        nonnegative_finite(surface_b_heat_j, "surface_b_heat_j")?;
        nonnegative_finite(other_work_j, "other_work_j")?;
        let channels = checked_add(
            checked_add(surface_a_heat_j, surface_b_heat_j, "work_ledger_channels")?,
            other_work_j,
            "work_ledger_channels",
        )?;
        let closure_tol = if dissipated_work_j == 0.0 {
            0.0
        } else {
            EPSILON * dissipated_work_j
        };
        if (channels - dissipated_work_j).abs() > closure_tol {
            return Err(TriboError::InvalidDissipationStep {
                field: "ledger_closure",
            });
        }
        self.dissipated_work_j = dissipated_work_j;
        self.surface_a_heat_j = surface_a_heat_j;
        self.surface_b_heat_j = surface_b_heat_j;
        self.other_work_j = other_work_j;
        Ok(())
    }

    pub(crate) fn from_checked_totals(
        dissipated_work_j: f64,
        surface_a_heat_j: f64,
        surface_b_heat_j: f64,
        other_work_j: f64,
    ) -> Result<Self, TriboError> {
        nonnegative_finite(dissipated_work_j, "dissipated_work_j")?;
        nonnegative_finite(surface_a_heat_j, "surface_a_heat_j")?;
        nonnegative_finite(surface_b_heat_j, "surface_b_heat_j")?;
        nonnegative_finite(other_work_j, "other_work_j")?;
        let channels = checked_add(
            checked_add(surface_a_heat_j, surface_b_heat_j, "work_ledger_channels")?,
            other_work_j,
            "work_ledger_channels",
        )?;
        let closure_tol = if dissipated_work_j == 0.0 {
            0.0
        } else {
            EPSILON * dissipated_work_j
        };
        if (channels - dissipated_work_j).abs() > closure_tol {
            return Err(TriboError::InvalidDissipationStep {
                field: "ledger_closure",
            });
        }
        Ok(Self {
            dissipated_work_j,
            surface_a_heat_j,
            surface_b_heat_j,
            other_work_j,
        })
    }
}

/// Caller-supplied dimensionless Archard coefficient with no calibration claim.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArchardLaw {
    /// Dimensionless Archard coefficient; strictly non-negative.
    pub wear_coefficient: f64,
}
/// One spatial or temporal quadrature contribution to a heterogeneous Archard law.
/// The physical caller resolves the local coefficient at the actual conditions;
/// this sample carries neither a calibration claim nor a heat interpretation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalArchardSample {
    /// Dimensionless local Archard coefficient, nonnegative.
    pub wear_coefficient: f64,
    /// Local `p * |ds| * dA` contribution [N m], nonnegative.
    pub pressure_weighted_sliding_j: f64,
}
/// One spatial or temporal Archard contribution with its own material hardness.
///
/// Keep `k`, the actual pressure-weighted sliding, and `H` at the same physical
/// point. In general `sum(k * I / H)` cannot be recovered from separate averages
/// of these fields. Hardness is a positive indentation pressure in pascals,
/// independently measured or explicitly modeled at the sample's material state;
/// it is not an empirical scale reading or a yield-stress conversion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalHardnessArchardSample {
    /// Dimensionless local Archard coefficient, nonnegative.
    pub wear_coefficient: f64,
    /// Local `p * |ds| * dA` contribution [N m], nonnegative.
    pub pressure_weighted_sliding_j: f64,
    /// The wearing body's indentation hardness at this sample [Pa], positive.
    pub hardness_pa: f64,
}
/// Caller-owned wear volume in cubic metres.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WearState {
    volume_m3: f64,
}
impl WearState {
    /// Creates a non-negative starting wear volume in cubic metres.
    pub fn new(volume_m3: f64) -> Result<Self, TriboError> {
        nonnegative_finite(volume_m3, "wear_volume_m3")?;
        Ok(Self { volume_m3 })
    }
    /// Current wear volume in cubic metres.
    #[must_use]
    pub const fn volume_m3(&self) -> f64 {
        self.volume_m3
    }
}
/// Result of one Archard update, retaining caller provenance.
#[derive(Debug, Clone, PartialEq)]
pub struct WearAdvance {
    /// New wear volume added by this update, in cubic metres.
    pub increment_m3: f64,
    /// Cumulative caller-owned wear volume in cubic metres after the update.
    pub total_volume_m3: f64,
    provenance: InputProvenance,
}
impl WearAdvance {
    /// Provenance of the interface inputs behind this wear update.
    #[must_use]
    pub fn provenance(&self) -> &InputProvenance {
        &self.provenance
    }
}
impl ArchardLaw {
    /// Integrate local `k(x) * p(x) * |ds(x)| / H` contributions atomically.
    ///
    /// The original body's positive indentation hardness is held over the
    /// quadrature. Coefficients may differ between samples; no average k is
    /// inferred. Compensated summation retains small contributions, and the
    /// caller-owned volume changes only after every sample has been admitted.
    /// An empty quadrature removes nothing. Actual conditions and support of
    /// the local coefficients remain the physical/source caller's responsibility.
    pub fn advance_local_pressure_weighted_sliding(
        interface: &InterfaceSystemRef,
        state: &mut WearState,
        samples: impl IntoIterator<Item = LocalArchardSample>,
        hardness_pa: f64,
    ) -> Result<WearAdvance, TriboError> {
        interface.validate()?;
        positive_finite(hardness_pa, "hardness_pa")?;
        Self::advance_local_hardness_pressure_weighted_sliding(
            interface,
            state,
            samples
                .into_iter()
                .map(|sample| LocalHardnessArchardSample {
                    wear_coefficient: sample.wear_coefficient,
                    pressure_weighted_sliding_j: sample.pressure_weighted_sliding_j,
                    hardness_pa,
                }),
        )
    }

    /// Integrate `sum(k_i * I_i / H_i)` without homogenizing material hardness.
    ///
    /// `I_i = integral p |ds| dA` belongs to the same quadrature point or
    /// interval as `k_i` and `H_i`. The caller owns that mapping, the original
    /// sources, physical support and quadrature accuracy. In particular, bulk
    /// work hardening can supply each point's independently sourced hardness;
    /// neither indentation depth nor wear recession is equivalent plastic strain.
    ///
    /// The iterator is consumed once with constant auxiliary storage and
    /// compensated summation. Invalid samples or a nonfinite total refuse the
    /// complete update before changing `state`. Empty samples remove nothing.
    /// This advances volume only: geometry, debris, heat and constitutive history
    /// remain with their physical owners. See Archard (1953),
    /// <https://doi.org/10.1063/1.1721448>.
    pub fn advance_local_hardness_pressure_weighted_sliding(
        interface: &InterfaceSystemRef,
        state: &mut WearState,
        samples: impl IntoIterator<Item = LocalHardnessArchardSample>,
    ) -> Result<WearAdvance, TriboError> {
        interface.validate()?;
        nonnegative_finite(state.volume_m3, "wear_volume_m3")?;
        let mut increment_m3 = 0.0;
        let mut compensation = 0.0;
        for sample in samples {
            nonnegative_finite(sample.wear_coefficient, "wear_coefficient")?;
            positive_finite(sample.hardness_pa, "hardness_pa")?;
            nonnegative_finite(
                sample.pressure_weighted_sliding_j,
                "pressure_weighted_sliding_j",
            )?;
            let contribution = checked_mul(
                sample.wear_coefficient,
                sample.pressure_weighted_sliding_j,
                "wear_increment",
            )? / sample.hardness_pa;
            nonnegative_finite(contribution, "wear_increment")?;
            let corrected = contribution - compensation;
            let next = checked_add(increment_m3, corrected, "wear_increment")?;
            compensation = (next - increment_m3) - corrected;
            increment_m3 = next;
        }
        nonnegative_finite(increment_m3, "wear_increment")?;
        let total_volume_m3 = checked_add(state.volume_m3, increment_m3, "wear_volume_m3")?;
        nonnegative_finite(total_volume_m3, "wear_volume_m3")?;
        state.volume_m3 = total_volume_m3;
        Ok(WearAdvance {
            increment_m3,
            total_volume_m3,
            provenance: interface.provenance.clone(),
        })
    }

    /// Computes and validates `k * F * ds / H` before atomically committing the state candidate.
    pub fn advance(
        self,
        interface: &InterfaceSystemRef,
        state: &mut WearState,
        normal_force_n: f64,
        sliding_distance_m: f64,
        hardness_pa: f64,
    ) -> Result<WearAdvance, TriboError> {
        interface.validate()?;
        nonnegative_finite(self.wear_coefficient, "wear_coefficient")?;
        nonnegative_finite(normal_force_n, "normal_force_n")?;
        nonnegative_finite(sliding_distance_m, "sliding_distance_m")?;
        self.advance_pressure_weighted_sliding(
            interface,
            state,
            checked_mul(normal_force_n, sliding_distance_m, "wear_increment")?,
            hardness_pa,
        )
    }

    /// Advance with the actual pressure-weighted unsigned sliding integral
    /// `I = integral p(x,t) |ds(x,t)| dA` [N m], giving `delta V = k I / H`.
    /// This admits nonuniform partial slip without treating elastic motion or
    /// the contact's macroscopic displacement as uniform local sliding.
    /// The caller owns the physical path and spatial integration; k and H are
    /// held over it. This measure is not itself heat or an energy-partition law.
    pub fn advance_pressure_weighted_sliding(
        self,
        interface: &InterfaceSystemRef,
        state: &mut WearState,
        pressure_weighted_sliding_j: f64,
        hardness_pa: f64,
    ) -> Result<WearAdvance, TriboError> {
        interface.validate()?;
        nonnegative_finite(self.wear_coefficient, "wear_coefficient")?;
        nonnegative_finite(pressure_weighted_sliding_j, "pressure_weighted_sliding_j")?;
        positive_finite(hardness_pa, "hardness_pa")?;
        nonnegative_finite(state.volume_m3, "wear_volume_m3")?;
        let increment_m3 = checked_mul(
            self.wear_coefficient,
            pressure_weighted_sliding_j,
            "wear_increment",
        )? / hardness_pa;
        nonnegative_finite(increment_m3, "wear_increment")?;
        let total_volume_m3 = checked_add(state.volume_m3, increment_m3, "wear_volume_m3")?;
        nonnegative_finite(total_volume_m3, "wear_volume_m3")?;
        state.volume_m3 = total_volume_m3;
        Ok(WearAdvance {
            increment_m3,
            total_volume_m3,
            provenance: interface.provenance.clone(),
        })
    }
}

fn nonblank(value: &str, field: &'static str) -> Result<(), TriboError> {
    if value.trim().is_empty() {
        Err(TriboError::MissingIdentity { field })
    } else {
        Ok(())
    }
}

// Positive factors are already admitted by the constitutive law. Separating
// binary exponents prevents a speed squared, tiny decay, or large coefficient
// from overflowing/underflowing before the final representable slope is formed.
fn slope_product_ratio<const N: usize, const D: usize>(
    numerators: [f64; N],
    denominators: [f64; D],
) -> f64 {
    if numerators.contains(&0.0) {
        return 0.0;
    }
    let decompose = |value: f64| {
        let (value, offset) = if value < f64::MIN_POSITIVE {
            (value * 4_503_599_627_370_496.0, -52)
        } else {
            (value, 0)
        };
        let bits = value.to_bits();
        (
            f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000),
            ((bits >> 52) & 0x7ff) as i32 - 1023 + offset,
        )
    };
    let (mut mantissa, mut exponent) = (1.0, 0);
    for value in numerators {
        let (fraction, power) = decompose(value);
        mantissa *= fraction;
        exponent += power;
    }
    for value in denominators {
        let (fraction, power) = decompose(value);
        mantissa /= fraction;
        exponent -= power;
    }
    let (mantissa, power) = decompose(mantissa);
    exponent += power;
    if exponent > 1023 {
        f64::INFINITY
    } else if exponent < -1075 {
        0.0
    } else if exponent >= -1022 {
        mantissa * f64::from_bits(((exponent + 1023) as u64) << 52)
    } else {
        // Round into the subnormal range only once, after normal scaling.
        (mantissa * f64::from_bits(((exponent + 1023 + 54) as u64) << 52))
            * f64::from_bits((1023 - 54) << 52)
    }
}

// A vanished decay is safe only when the complete analytic derivative also
// rounds away. Do not manufacture a zero tangent from a lost intermediate.
fn vanished_decay_slope(log_magnitude: f64) -> Result<f64, TriboError> {
    let half_smallest_log = det::ln(f64::from_bits(1)) - core::f64::consts::LN_2;
    if log_magnitude < half_smallest_log {
        Ok(0.0)
    } else {
        Err(TriboError::InvalidInput {
            field: "kinetic_slope_decay_underflow",
        })
    }
}

fn finite(value: f64, field: &'static str) -> Result<(), TriboError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(TriboError::InvalidInput { field })
    }
}
fn nonnegative_finite(value: f64, field: &'static str) -> Result<(), TriboError> {
    finite(value, field)?;
    if value >= 0.0 {
        Ok(())
    } else {
        Err(TriboError::InvalidInput { field })
    }
}
fn positive_finite(value: f64, field: &'static str) -> Result<(), TriboError> {
    finite(value, field)?;
    if value > 0.0 {
        Ok(())
    } else {
        Err(TriboError::InvalidInput { field })
    }
}
fn finite_vec(values: [f64; 3], field: &'static str) -> Result<(), TriboError> {
    if values.into_iter().all(f64::is_finite) {
        Ok(())
    } else {
        Err(TriboError::NonFiniteVector { field })
    }
}
fn checked_mul(a: f64, b: f64, field: &'static str) -> Result<f64, TriboError> {
    let value = a * b;
    finite(value, field)?;
    Ok(value)
}
fn checked_add(a: f64, b: f64, field: &'static str) -> Result<f64, TriboError> {
    let value = a + b;
    finite(value, field)?;
    Ok(value)
}
fn checked_div(a: f64, b: f64, field: &'static str) -> Result<f64, TriboError> {
    positive_finite(b, field)?;
    let value = a / b;
    finite(value, field)?;
    Ok(value)
}
fn checked_sqrt(value: f64, field: &'static str) -> Result<f64, TriboError> {
    nonnegative_finite(value, field)?;
    let root = value.sqrt();
    finite(root, field)?;
    Ok(root)
}
fn stable_norm(values: [f64; 3], field: &'static str) -> Result<f64, TriboError> {
    let value = det::hypot(det::hypot(values[0], values[1]), values[2]);
    finite(value, field)?;
    Ok(value)
}
fn stable_dot(a: [f64; 3], b: [f64; 3], field: &'static str) -> Result<f64, TriboError> {
    let value = a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]));
    finite(value, field)?;
    Ok(value)
}
fn scale_checked(
    values: [f64; 3],
    scalar: f64,
    field: &'static str,
) -> Result<[f64; 3], TriboError> {
    let output = [
        checked_mul(values[0], scalar, field)?,
        checked_mul(values[1], scalar, field)?,
        checked_mul(values[2], scalar, field)?,
    ];
    finite_vec(output, field)?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn declared_dry() -> InterfaceSystemRef {
        InterfaceSystemRef::new(
            "fixture/a->b",
            "fixture/history",
            "fixture/source",
            InputAuthority::CallerDeclared,
            InterfaceMedium::Dry,
        )
        .unwrap()
    }
    fn synthetic_dry() -> InterfaceSystemRef {
        InterfaceSystemRef::new(
            "fixture/a->b",
            "fixture/history",
            "fixture/synthetic",
            InputAuthority::SyntheticFixture,
            InterfaceMedium::Dry,
        )
        .unwrap()
    }
    fn tangent(v: [f64; 3]) -> TangentialSlip {
        TangentialSlip::new(&ContactFrame::new([0.0, 0.0, 1.0]).unwrap(), v).unwrap()
    }
    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-10 * expected.abs().max(1.0),
            "{actual} != {expected}"
        );
    }

    #[test]
    fn cross_isa_golden_hash_over_the_routed_friction_paths() {
        // Bead 3ez8g.7.3 (bowed-path determinism): with every
        // solver-state transcendental routed through fs_math::det
        // (hypot / exp / sin / cos; x^{3/2} rewritten as the
        // IEEE-exact x*sqrt(x)), the friction physics is bit-stable
        // on EVERY conforming target — so the cross-ISA golden is ONE
        // committed number, not a per-ISA pair. Minted on aarch64,
        // verified on x86-64; any regression to a platform libm call
        // in these paths flips the hash.
        let law = FrictionLaw::Stribeck {
            static_mu: 0.45,
            kinetic_mu: 0.28,
            characteristic_speed: 0.07,
            viscous_per_speed: 0.012,
        };
        let interface = synthetic_dry();
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        let mut absorb = |value: f64| {
            // FNV-1a over the exact result bits.
            for byte in value.to_bits().to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        let mut speed = 1.0e-3;
        for i in 0..40 {
            speed *= 1.35; // iterated IEEE multiply: exact-op determinism, no powi
            let vx = speed * 0.6;
            let vy = speed * 0.8;
            let response = law
                .evaluate(&interface, 3.0 + f64::from(i), tangent([vx, vy, 0.0]))
                .expect("bowed-class evaluation");
            absorb(response.static_limit);
            absorb(response.kinetic_coefficient.unwrap_or(0.0));
            for t in response.traction_n {
                absorb(t);
            }
            absorb(response.dissipated_power_w);
        }
        // The partial-slip tangent frame: det::sin/cos rotation and
        // the det::hypot normalize chain.
        let frame = crate::partial_slip::TangentFrame::new([0.1, -0.2, 3.0], [1.0, 0.4, 0.0])
            .expect("frame");
        for k in 0..16 {
            let rotated = frame.rotated(0.37 * f64::from(k)).expect("rotated");
            for axis in [rotated.longitudinal(), rotated.lateral()] {
                for component in axis {
                    absorb(component);
                }
            }
        }
        assert_eq!(
            hash, GOLDEN_HASH,
            "routed friction bits moved: hash {hash:#018x} vs golden {GOLDEN_HASH:#018x} \
             (a platform-libm regression, a det-kernel change, or a fixture edit — \
             re-mint ONLY with a recorded cause per the golden-bump protocol)"
        );
        println!(
            "{{\"suite\":\"fs-tribo\",\"case\":\"cross-isa-golden\",\"hash\":\"{hash:#018x}\",\"verdict\":\"pass\"}}"
        );
    }
    /// The one cross-ISA golden (minted 2026-08-16 on aarch64-apple-darwin,
    /// verified on x86-64 Linux via a remote worker; bead 3ez8g.7.3).
    /// Re-mint cause log: 0x1c18d3c28b56ab73 became this value when the
    /// fixture's `powi` speed ladder became an iterated multiply
    /// (check-powi doctrine; fixture edit, not a physics change).
    const GOLDEN_HASH: u64 = 0x56d2_c712_59d8_755b;

    #[test]
    fn g0_refuses_bad_interface_and_normal_slip() {
        assert!(matches!(
            InterfaceSystemRef::new(
                "",
                "h",
                "s",
                InputAuthority::Estimated,
                InterfaceMedium::Dry
            ),
            Err(TriboError::MissingIdentity { .. })
        ));
        assert!(matches!(
            InterfaceSystemRef::new(
                "a",
                "h",
                "s",
                InputAuthority::Estimated,
                InterfaceMedium::Lubricated
            ),
            Err(TriboError::NotDryInterface { .. })
        ));
        let frame = ContactFrame::new([0.0, 0.0, 2.0]).unwrap();
        assert!(matches!(
            TangentialSlip::new(&frame, [1.0, 0.0, 1e-3]),
            Err(TriboError::NormalSlipComponent { .. })
        ));
    }

    #[test]
    fn g1_rigid_block_static_capacity_matches_incline_equilibrium() {
        let law = FrictionLaw::Coulomb {
            static_mu: 0.5,
            kinetic_mu: 0.4,
        };
        let response = law
            .evaluate(&synthetic_dry(), 20.0, tangent([0.0; 3]))
            .unwrap();
        assert_eq!(response.regime, FrictionRegime::Sticking);
        close(response.static_limit, 10.0);
        // det-ok: test-only round-trip oracle on the platform sequence.
        close((response.static_limit / 20.0).atan().tan(), 0.5);
    }

    #[test]
    fn g3_friction_reversal_scaling_and_provenance_hold() {
        let law = FrictionLaw::Stribeck {
            static_mu: 0.6,
            kinetic_mu: 0.3,
            characteristic_speed: 2.0,
            viscous_per_speed: 0.01,
        };
        let a = law
            .evaluate(&synthetic_dry(), 10.0, tangent([2.0, 0.0, 0.0]))
            .unwrap();
        let b = law
            .evaluate(&synthetic_dry(), 20.0, tangent([2.0, 0.0, 0.0]))
            .unwrap();
        let reversed = law
            .evaluate(&synthetic_dry(), 10.0, tangent([-2.0, 0.0, 0.0]))
            .unwrap();
        close(b.traction_n()[0], 2.0 * a.traction_n()[0]);
        close(reversed.traction_n()[0], -a.traction_n()[0]);
        close(reversed.dissipated_power_w(), a.dissipated_power_w());
        assert_eq!(a.provenance().authority(), InputAuthority::SyntheticFixture);
        assert_eq!(a.provenance().source_id(), "fixture/synthetic");
    }

    #[test]
    fn regularized_1d_traction_is_odd_dissipative_and_falls_to_kinetic() {
        let law = FrictionLaw::Stribeck {
            static_mu: 0.8,
            kinetic_mu: 0.3,
            characteristic_speed: 0.05,
            viscous_per_speed: 0.0,
        };
        let f = law.regularized_traction_1d(0.01, 2.0, 0.05).expect("ramp");
        let back = law.regularized_traction_1d(-0.01, 2.0, 0.05).expect("ramp");
        assert!((f + back).abs() < 1.0e-15);
        assert!(-f * 0.01 >= 0.0);
        let slope = law.regularized_traction_1d(0.01, 1.0, 0.05).expect("slope") / 0.01;
        // DEF-06: the ramp joins the kinetic endpoint, not the static cap.
        let endpoint_mu = 0.3 + 0.5 * det::exp(-1.0);
        assert!((slope + endpoint_mu / 0.05).abs() < 1.0e-12);
        let kinetic = law
            .regularized_traction_1d(10.0, 1.0, 0.05)
            .expect("kinetic");
        assert!((kinetic + 0.3).abs() < 0.02);
        assert_eq!(
            law.regularized_traction_1d(0.0, 1.0, 0.05)
                .expect("rest")
                .to_bits(),
            0.0f64.to_bits()
        );
    }

    #[test]
    fn g1_hertz_independent_numeric_values_and_cross_relations() {
        let sphere = HertzSpherePlane {
            effective_radius: 0.02,
            reduced_modulus: 200e9,
        }
        .response(&declared_dry(), 2e-6)
        .unwrap();
        close(sphere.contact_radius_m, 2e-4);
        close(sphere.normal_force_n, 106.666_666_666_666_67);
        close(sphere.peak_pressure_pa, 1.273_239_544_735_162_8e9);
        close(
            sphere.normal_force_n,
            (2.0 / 3.0)
                * core::f64::consts::PI
                * sphere.contact_radius_m.powi(2)
                * sphere.peak_pressure_pa,
        );
        let cylinder = HertzCylinderPlane {
            effective_radius: 0.02,
            reduced_modulus: 200e9,
        }
        .response(&declared_dry(), 1_000.0)
        .unwrap();
        close(cylinder.half_width_m, 1.128_379_167_095_512_6e-5);
        close(cylinder.peak_pressure_pa, 56_418_958.354_775_63);
        close(
            1_000.0,
            0.5 * core::f64::consts::PI * cylinder.half_width_m * cylinder.peak_pressure_pa,
        );
    }

    #[test]
    fn g0_derived_overflow_refuses_without_state_mutation() {
        let partition = HeatPartition::new(0.5, 0.5, 0.0).unwrap();
        assert!(matches!(
            DissipationStep::from_power(f64::MAX, 2.0, partition),
            Err(TriboError::InvalidInput { .. })
        ));
        let mut ledger = WorkLedger {
            dissipated_work_j: f64::MAX,
            ..WorkLedger::default()
        };
        let step = DissipationStep::from_power(f64::MAX, 1.0, partition).unwrap();
        assert!(ledger.record(step).is_err());
        assert_eq!(ledger.dissipated_work_j().to_bits(), f64::MAX.to_bits());
        let mut wear = WearState::new(1.0).unwrap();
        let result = ArchardLaw {
            wear_coefficient: 2.0,
        }
        .advance(&declared_dry(), &mut wear, f64::MAX, 1.0, 1.0);
        assert!(result.is_err());
        assert_eq!(wear.volume_m3().to_bits(), 1.0f64.to_bits());
    }

    #[test]
    fn g0_forged_negative_or_nonfinite_work_is_rejected_without_ledger_mutation() {
        let mut ledger = WorkLedger::default();
        let negative = DissipationStep {
            total_work_j: 1.0,
            surface_a_heat_j: -1.0,
            surface_b_heat_j: 2.0,
            other_work_j: 0.0,
        };
        assert!(matches!(
            ledger.record(negative),
            Err(TriboError::InvalidDissipationStep { .. })
        ));
        assert_eq!(ledger.dissipated_work_j().to_bits(), 0.0f64.to_bits());
        let nonfinite = DissipationStep {
            total_work_j: 1.0,
            surface_a_heat_j: f64::INFINITY,
            surface_b_heat_j: 0.0,
            other_work_j: 0.0,
        };
        assert!(matches!(
            ledger.record(nonfinite),
            Err(TriboError::InvalidDissipationStep { .. })
        ));
        assert_eq!(ledger.dissipated_work_j().to_bits(), 0.0f64.to_bits());
    }

    #[test]
    fn g3_stable_norm_and_all_derived_extremes_refuse_or_remain_finite() {
        let law = FrictionLaw::Coulomb {
            static_mu: 0.5,
            kinetic_mu: 0.5,
        };
        let response = law
            .evaluate(&declared_dry(), 1.0, tangent([f64::MAX, 0.0, 0.0]))
            .unwrap();
        assert!(response.dissipated_power_w().is_finite());
        close(response.traction_n()[0], -0.5);
        let overflowing_law = FrictionLaw::Coulomb {
            static_mu: 2.0,
            kinetic_mu: 2.0,
        };
        assert!(matches!(
            overflowing_law.evaluate(&declared_dry(), f64::MAX, tangent([1.0, 0.0, 0.0])),
            Err(TriboError::InvalidInput { .. })
        ));
        assert!(
            HertzSpherePlane {
                effective_radius: f64::MAX,
                reduced_modulus: f64::MAX
            }
            .response(&declared_dry(), 1.0)
            .is_err()
        );
    }

    #[test]
    fn g0_resistance_signs_and_checked_partition_closure() {
        let input = ResistanceInput {
            normal_force_n: 100.0,
            angular_speed_rad_s: -3.0,
            contour_speed_mps: 4.0,
        };
        let rolling = ConstantRollingMoment {
            moment_arm_m: 0.002,
        }
        .evaluate(&synthetic_dry(), input)
        .unwrap();
        let contour = ConstantContourForce { force_n: 7.0 }
            .evaluate(&synthetic_dry(), input)
            .unwrap();
        assert!(rolling.rolling_moment_n_m > 0.0 && rolling.dissipated_power_w() > 0.0);
        assert!(contour.contour_force_n < 0.0 && contour.dissipated_power_w() > 0.0);
        let step =
            DissipationStep::from_power(80.0, 0.5, HeatPartition::new(0.25, 0.5, 0.25).unwrap())
                .unwrap();
        close(step.total_work_j(), 40.0);
        close(
            step.surface_a_heat_j() + step.surface_b_heat_j() + step.other_work_j(),
            40.0,
        );
    }

    #[test]
    fn g3_archard_scales_and_retains_caller_ceiling() {
        let law = ArchardLaw {
            wear_coefficient: 2e-6,
        };
        let mut state = WearState::default();
        let a = law
            .advance(&synthetic_dry(), &mut state, 1_000.0, 5.0, 2e9)
            .unwrap();
        let b = law
            .advance(&synthetic_dry(), &mut state, 2_000.0, 5.0, 2e9)
            .unwrap();
        close(b.increment_m3, 2.0 * a.increment_m3);
        close(state.volume_m3(), 3.0 * a.increment_m3);
        assert_eq!(b.provenance().authority(), InputAuthority::SyntheticFixture);
    }
}
