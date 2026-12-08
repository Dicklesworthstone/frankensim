//! Resolve dry pair parameters from an ordered card, an explicit pair, or two
//! single-surface declarations. All geometric thresholds and compliance inputs
//! use coherent SI units. The resolver supplies parameters, including active
//! and detection thresholds, to the caller's collision and constraint owners.

use fs_evidence::{ColorRank, color_of};
use fs_matdb::{InterfaceSystemCard, PropertyUsageReceipt, QueryPoint, SurfaceSpec};
use fs_material::state_point::{
    MaterialPropertySelection, MaterialStatePointError, ResolvedInterfaceStatePoint,
    ScalarAdmissibility, ScalarPropertyRequirement, resolve_interface_state_point,
};
use fs_math::det::sqrt;
use fs_qty::{Dimensionless, Dims, Force, Length, Mass, Qty, Time};
use std::fmt;

/// Normal spring stiffness [N/m].
pub type ContactStiffness = Qty<0, 1, -2, 0, 0, 0>;
/// Normal viscous damping [N·s/m].
pub type ContactDamping = Qty<0, 1, -1, 0, 0, 0>;

/// Positive floor for estimated friction, in each component's coherent SI units.
pub const MIN_MU: f64 = 1.0e-5;

/// Policy for the normal reference and impedance of equal-priority surfaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComplianceMixRule {
    /// Add physical spring compliances. Impedance endpoints use harmonic means.
    Series,
    /// Average like reference parameters and impedance components arithmetically.
    Average,
}

/// Policy applied independently to the five friction components.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrictionMixRule {
    /// Component-wise minimum.
    Min,
    /// Component-wise geometric mean.
    Geometric,
    /// Component-wise maximum.
    Max,
}

/// Positive time reference or explicit nonnegative physical spring/damper.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ComplianceParam {
    /// Time-constant convention `omega = 1 / (tau_s * zeta)`.
    TimeConstDampRatio {
        /// Time constant [s].
        tau_s: Time,
        /// Damping ratio [1].
        zeta: Dimensionless,
    },
    /// Direct normal spring and viscous damper.
    DirectStiffnessDamping {
        /// Physical stiffness [N/m]. Zero admits a pure damper.
        k: ContactStiffness,
        /// Physical damping [N·s/m].
        c: ContactDamping,
    },
}

/// Friction in `[slide1, slide2, spin, roll1, roll2]` order in the contact frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactFriction {
    /// Tangential force divided by normal force [1].
    pub slide: [Dimensionless; 2],
    /// Spin torque divided by normal force [m].
    pub spin: Length,
    /// Rolling torques divided by normal force [m].
    pub roll: [Length; 2],
}

impl ContactFriction {
    /// Wrap a five-component input in `[1, 1, m, m, m]` units.
    #[must_use]
    pub const fn from_si([s1, s2, spin, r1, r2]: [f64; 5]) -> Self {
        Self {
            slide: [Dimensionless::new(s1), Dimensionless::new(s2)],
            spin: Length::new(spin),
            roll: [Length::new(r1), Length::new(r2)],
        }
    }

    /// Five components in `[1, 1, m, m, m]` units.
    #[must_use]
    pub const fn to_si(self) -> [f64; 5] {
        [
            self.slide[0].value(),
            self.slide[1].value(),
            self.spin.value(),
            self.roll[0].value(),
            self.roll[1].value(),
        ]
    }
}

/// Contact-impedance endpoints and transition shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactImpedance {
    /// Impedance at first contact, in [0, 1].
    pub d0: Dimensionless,
    /// Impedance at the end of the transition, in [0, 1].
    pub dwidth: Dimensionless,
    /// Transition width [m]. Zero permits flat impedance.
    pub width_m: Length,
    /// Fraction of the width at the inflection point, strictly between 0 and 1.
    pub midpoint: Dimensionless,
    /// Transition power, at least 1.
    pub power: Dimensionless,
}

/// Executable parameters for one surface declaration or explicit pair override.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairContactParameters {
    /// Constraint dimension (1, 3, 4 or 6).
    pub condim: u8,
    /// Five friction coefficients in local contact axes.
    pub friction_5: ContactFriction,
    /// Normal compliance with explicit units and reference convention.
    pub compliance_ref: ComplianceParam,
    /// Constraint impedance.
    pub impedance: ContactImpedance,
    /// Active contact threshold [m] for an explicit pair, or surface contribution.
    pub margin_m: Length,
    /// Detection-only buffer [m] for an explicit pair, or surface contribution.
    pub gap_m: Length,
    /// Adhesion force [N].
    pub adhesion_n: Force,
}

/// Single-surface contact declaration used by the estimated fallback.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceContactSpec {
    /// Material state and texture frame, used to match an ordered pair card.
    pub surface: SurfaceSpec,
    /// The larger priority supplies the contact law when priorities differ.
    pub priority: i32,
    /// Surface-law parameters and contributions to pair geometry.
    pub parameters: PairContactParameters,
}

/// Chosen rules and, when necessary, a shared normal reference mass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairMixingPolicy {
    /// Equal-priority compliance and impedance rule.
    pub compliance: ComplianceMixRule,
    /// Equal-priority friction rule.
    pub friction: FrictionMixRule,
    /// Required to mix a time reference with physical stiffness/damping.
    /// The caller supplies the effective normal mass [kg] for the pair.
    pub reference_mass_kg: Option<Mass>,
}

/// How the pair's parameters were selected.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PairMixSource<'a> {
    /// The applicable ordered pair card and its original material answers.
    Card(&'a BoundPairContact),
    /// Explicit pair declaration from the caller.
    ExplicitPair,
    /// Parameters from the higher-priority surface.
    HigherPriority(i32),
    /// Two single-surface declarations combined by the named rules.
    EqualPriority(ComplianceMixRule, FrictionMixRule),
}

/// Resolved pair parameters with immutable selection and authority.
#[derive(Clone, Debug, PartialEq)]
pub struct MixedContactReceipt<'a> {
    parameters: PairContactParameters,
    detection_reach_m: Length,
    source: PairMixSource<'a>,
}

impl<'a> MixedContactReceipt<'a> {
    /// Pair-level settings in coherent SI units.
    #[must_use]
    pub const fn parameters(&self) -> &PairContactParameters {
        &self.parameters
    }

    /// Distance threshold for detecting a pair, including its gap buffer.
    #[must_use]
    pub const fn detection_reach_m(&self) -> Length {
        self.detection_reach_m
    }

    /// Distance threshold for activating a constraint, excluding the gap.
    #[must_use]
    pub const fn includemargin_m(&self) -> Length {
        self.parameters.margin_m
    }

    /// Selection path, including original evidence when an ordered card won.
    #[must_use]
    pub const fn source(&self) -> PairMixSource<'a> {
        self.source
    }

    /// Evidence ceiling. Surface rules and caller overrides are always Estimated.
    #[must_use]
    pub const fn color(&self) -> ColorRank {
        match self.source {
            PairMixSource::Card(card) => card.color,
            _ => ColorRank::Estimated,
        }
    }
}

/// Typed pair-parameter admission failure.
#[derive(Debug, Clone, PartialEq)]
pub enum PairMixingError {
    /// A scalar was non-finite or outside its admissible physical domain.
    InvalidParameter {
        /// Parameter name in the contact input schema.
        field: &'static str,
        /// Observed value in coherent SI units.
        value: f64,
    },
    /// The supplied surface identities do not match the ordered card roles.
    CardSurfaceMismatch,
    /// The card declares a medium other than dry contact.
    UnsupportedMedium,
    /// The card supplies both or neither compliance reference families.
    AmbiguousCardCompliance,
    /// A required parameter did not survive card-property resolution.
    MissingCardParameter(&'static str),
    /// Mixed reference conventions require an explicit effective mass.
    MissingReferenceMass,
    /// Original atomic property query or receipt admission refused.
    CardProperty(MaterialStatePointError),
}

impl From<MaterialStatePointError> for PairMixingError {
    fn from(value: MaterialStatePointError) -> Self {
        Self::CardProperty(value)
    }
}

impl fmt::Display for PairMixingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter { field, value } => {
                write!(f, "invalid pair contact {field} ({value})")
            }
            Self::CardSurfaceMismatch => {
                f.write_str("pair surfaces do not match the ordered card roles")
            }
            Self::UnsupportedMedium => f.write_str("pair mixing requires a dry interface card"),
            Self::AmbiguousCardCompliance => {
                f.write_str("pair card requires exactly one compliance reference family")
            }
            Self::MissingCardParameter(field) => write!(f, "pair card is missing {field}"),
            Self::MissingReferenceMass => {
                f.write_str("mixed compliance references require an effective normal mass")
            }
            Self::CardProperty(error) => fmt::Display::fmt(error, f),
        }
    }
}

/// Complete, immutable result of resolving pair-specific card properties.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundPairContact {
    card: InterfaceSystemCard,
    state: ResolvedInterfaceStatePoint,
    parameters: PairContactParameters,
    color: ColorRank,
}

impl BoundPairContact {
    /// The exact ordered card, including the medium, environment and history.
    #[must_use]
    pub const fn card(&self) -> &InterfaceSystemCard {
        &self.card
    }

    /// The original source values, evidence, and query point.
    #[must_use]
    pub const fn state(&self) -> &ResolvedInterfaceStatePoint {
        &self.state
    }

    /// Original per-property usage receipts, in canonical state-point order.
    pub fn usage_receipts(&self) -> impl Iterator<Item = &PropertyUsageReceipt> {
        self.state
            .properties()
            .iter()
            .map(|property| &property.answer().receipt)
    }
}

const PAIR_FIELDS: [(&str, Dims); 14] = [
    ("pair-condim", Dimensionless::DIMS),
    ("pair-slide-1", Dimensionless::DIMS),
    ("pair-slide-2", Dimensionless::DIMS),
    ("pair-spin", Length::DIMS),
    ("pair-roll-1", Length::DIMS),
    ("pair-roll-2", Length::DIMS),
    ("pair-impedance-onset", Dimensionless::DIMS),
    ("pair-impedance-end", Dimensionless::DIMS),
    ("pair-impedance-width", Length::DIMS),
    ("pair-impedance-midpoint", Dimensionless::DIMS),
    ("pair-impedance-power", Dimensionless::DIMS),
    ("pair-margin", Length::DIMS),
    ("pair-gap", Length::DIMS),
    ("pair-adhesion", Force::DIMS),
];
const TIME_FIELDS: [(&str, Dims); 2] = [
    ("pair-time-constant", Time::DIMS),
    ("pair-damping-ratio", Dimensionless::DIMS),
];
const DIRECT_FIELDS: [(&str, Dims); 2] = [
    ("pair-normal-stiffness", ContactStiffness::DIMS),
    ("pair-normal-damping", ContactDamping::DIMS),
];

/// Resolve a dry, ordered pair override directly from dimensioned card claims.
///
/// Required keys are `pair-condim`, `pair-slide-1/2`, `pair-spin`,
/// `pair-roll-1/2`, `pair-impedance-onset/end/width/midpoint/power`,
/// `pair-margin`, `pair-gap`, and `pair-adhesion`. Supply either
/// `pair-time-constant` and `pair-damping-ratio` or
/// `pair-normal-stiffness` and `pair-normal-damping`. Dimensions match
/// [`PairContactParameters`]. The card's original evidence and usage receipts
/// are retained, including exact zeros and coefficients below the mixing floor.
pub fn bind_pair_contact_card(
    card: &InterfaceSystemCard,
    point: &QueryPoint,
    selection: MaterialPropertySelection,
) -> Result<BoundPairContact, PairMixingError> {
    if card.medium() != "dry" {
        return Err(PairMixingError::UnsupportedMedium);
    }
    let declares = |fields: &[(&str, Dims)]| {
        fields
            .iter()
            .any(|(name, _)| !card.claims_for(name).is_empty())
    };
    let time_reference = match (declares(&TIME_FIELDS), declares(&DIRECT_FIELDS)) {
        (true, false) => true,
        (false, true) => false,
        _ => return Err(PairMixingError::AmbiguousCardCompliance),
    };
    let compliance_fields = if time_reference {
        TIME_FIELDS
    } else {
        DIRECT_FIELDS
    };
    let requirements = PAIR_FIELDS
        .into_iter()
        .chain(compliance_fields)
        .map(|(name, dims)| {
            ScalarPropertyRequirement::try_new(name, dims, ScalarAdmissibility::NonNegative)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let state = resolve_interface_state_point(card, point, &requirements, selection)?;
    let value = |field: &'static str| {
        state
            .property(field)
            .map(|scalar| scalar.value_si())
            .ok_or(PairMixingError::MissingCardParameter(field))
    };
    let compliance_ref = if time_reference {
        ComplianceParam::TimeConstDampRatio {
            tau_s: Time::new(value("pair-time-constant")?),
            zeta: Dimensionless::new(value("pair-damping-ratio")?),
        }
    } else {
        ComplianceParam::DirectStiffnessDamping {
            k: ContactStiffness::new(value("pair-normal-stiffness")?),
            c: ContactDamping::new(value("pair-normal-damping")?),
        }
    };
    let condim = value("pair-condim")?;
    if condim.fract() != 0.0 || !(1.0..=6.0).contains(&condim) {
        return Err(invalid("condim", condim));
    }
    let parameters = PairContactParameters {
        condim: condim as u8,
        friction_5: ContactFriction::from_si([
            value("pair-slide-1")?,
            value("pair-slide-2")?,
            value("pair-spin")?,
            value("pair-roll-1")?,
            value("pair-roll-2")?,
        ]),
        compliance_ref,
        impedance: ContactImpedance {
            d0: Dimensionless::new(value("pair-impedance-onset")?),
            dwidth: Dimensionless::new(value("pair-impedance-end")?),
            width_m: Length::new(value("pair-impedance-width")?),
            midpoint: Dimensionless::new(value("pair-impedance-midpoint")?),
            power: Dimensionless::new(value("pair-impedance-power")?),
        },
        margin_m: Length::new(value("pair-margin")?),
        gap_m: Length::new(value("pair-gap")?),
        adhesion_n: Force::new(value("pair-adhesion")?),
    };
    parameters.validate()?;
    parameters.detection_reach()?;
    let color = state
        .properties()
        .iter()
        .map(|property| {
            let evidence = &property.answer().evidence;
            color_of(&evidence.numerical, &evidence.model).rank()
        })
        .min()
        .unwrap_or(ColorRank::Estimated);
    Ok(BoundPairContact {
        card: card.clone(),
        state,
        parameters,
        color,
    })
}

impl std::error::Error for PairMixingError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::CardProperty(error) => Some(error),
            _ => None,
        }
    }
}

impl PairMixingPolicy {
    /// Apply ordered card, explicit pair, priority, then equal-priority precedence.
    ///
    /// Explicit pair inputs supply their own margin and gap. Otherwise both
    /// surfaces contribute to reach, regardless of priority. A card with
    /// mismatched ordered roles refuses rather than falling back.
    pub fn resolve<'a>(
        self,
        a: &SurfaceContactSpec,
        b: &SurfaceContactSpec,
        explicit_pair: Option<PairContactParameters>,
        card: Option<&'a BoundPairContact>,
    ) -> Result<MixedContactReceipt<'a>, PairMixingError> {
        let (parameters, source) = if let Some(card) = card {
            if card.card.surface_a() != &a.surface || card.card.surface_b() != &b.surface {
                return Err(PairMixingError::CardSurfaceMismatch);
            }
            (card.parameters, PairMixSource::Card(card))
        } else if let Some(pair) = explicit_pair {
            (pair, PairMixSource::ExplicitPair)
        } else {
            let first = a.parameters;
            let second = b.parameters;
            first.validate()?;
            second.validate()?;
            let (mut parameters, source) = match a.priority.cmp(&b.priority) {
                std::cmp::Ordering::Greater => (first, PairMixSource::HigherPriority(a.priority)),
                std::cmp::Ordering::Less => (second, PairMixSource::HigherPriority(b.priority)),
                std::cmp::Ordering::Equal => (
                    PairContactParameters {
                        condim: first.condim.max(second.condim),
                        friction_5: mix_friction(
                            self.friction,
                            first.friction_5,
                            second.friction_5,
                        ),
                        compliance_ref: self
                            .mix_compliance(first.compliance_ref, second.compliance_ref)?,
                        impedance: mix_impedance(
                            self.compliance,
                            first.impedance,
                            second.impedance,
                        ),
                        adhesion_n: first.adhesion_n + second.adhesion_n,
                        ..first
                    },
                    PairMixSource::EqualPriority(self.compliance, self.friction),
                ),
            };
            parameters.margin_m = first.margin_m + second.margin_m;
            parameters.gap_m = first.gap_m + second.gap_m;
            (parameters, source)
        };
        parameters.validate()?;
        Ok(MixedContactReceipt {
            detection_reach_m: parameters.detection_reach()?,
            parameters,
            source,
        })
    }

    fn mix_compliance(
        self,
        a: ComplianceParam,
        b: ComplianceParam,
    ) -> Result<ComplianceParam, PairMixingError> {
        use ComplianceParam::{DirectStiffnessDamping, TimeConstDampRatio};
        if let (
            TimeConstDampRatio {
                tau_s: ta,
                zeta: za,
            },
            TimeConstDampRatio {
                tau_s: tb,
                zeta: zb,
            },
        ) = (a, b)
        {
            let (tau, zeta) = match self.compliance {
                ComplianceMixRule::Series => {
                    series_time_reference(ta.value(), za.value(), tb.value(), zb.value())?
                }
                ComplianceMixRule::Average => (
                    average(ta.value(), tb.value()),
                    average(za.value(), zb.value()),
                ),
            };
            return Ok(TimeConstDampRatio {
                tau_s: Time::new(tau),
                zeta: Dimensionless::new(zeta),
            });
        }
        let (ka, ca) = direct_reference(a, self.reference_mass_kg)?;
        let (kb, cb) = direct_reference(b, self.reference_mass_kg)?;
        let (k, c) = match self.compliance {
            ComplianceMixRule::Series => series_direct_reference(ka, ca, kb, cb),
            ComplianceMixRule::Average => (average(ka, kb), average(ca, cb)),
        };
        if ka > 0.0 && kb > 0.0 {
            positive("derived-stiffness", k)?;
        }
        Ok(DirectStiffnessDamping {
            k: ContactStiffness::new(k),
            c: ContactDamping::new(c),
        })
    }
}

impl PairContactParameters {
    fn validate(self) -> Result<(), PairMixingError> {
        if !matches!(self.condim, 1 | 3 | 4 | 6) {
            return Err(invalid("condim", f64::from(self.condim)));
        }
        for (field, value) in ["slide1", "slide2", "spin", "roll1", "roll2"]
            .into_iter()
            .zip(self.friction_5.to_si())
        {
            nonnegative(field, value)?;
        }
        match self.compliance_ref {
            ComplianceParam::TimeConstDampRatio { tau_s, zeta } => {
                positive("time-constant", tau_s.value())?;
                positive("damping-ratio", zeta.value())?;
            }
            ComplianceParam::DirectStiffnessDamping { k, c } => {
                nonnegative("stiffness", k.value())?;
                nonnegative("damping", c.value())?;
            }
        }
        for (field, value) in [
            ("impedance-d0", self.impedance.d0),
            ("impedance-dwidth", self.impedance.dwidth),
        ] {
            if !(0.0..=1.0).contains(&value.value()) {
                return Err(invalid(field, value.value()));
            }
        }
        let midpoint = self.impedance.midpoint.value();
        if !(midpoint > 0.0 && midpoint < 1.0) {
            return Err(invalid("impedance-midpoint", midpoint));
        }
        let power = self.impedance.power.value();
        if !power.is_finite() || power < 1.0 {
            return Err(invalid("impedance-power", power));
        }
        nonnegative("impedance-width", self.impedance.width_m.value())?;
        nonnegative("margin", self.margin_m.value())?;
        nonnegative("gap", self.gap_m.value())?;
        nonnegative("adhesion", self.adhesion_n.value())
    }

    fn detection_reach(self) -> Result<Length, PairMixingError> {
        let reach = self.margin_m + self.gap_m;
        nonnegative("detection-reach", reach.value())?;
        Ok(reach)
    }
}

fn invalid(field: &'static str, value: f64) -> PairMixingError {
    PairMixingError::InvalidParameter { field, value }
}

fn nonnegative(field: &'static str, value: f64) -> Result<(), PairMixingError> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(invalid(field, value))
    }
}

fn positive(field: &'static str, value: f64) -> Result<(), PairMixingError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(invalid(field, value))
    }
}

fn mix_friction(rule: FrictionMixRule, a: ContactFriction, b: ContactFriction) -> ContactFriction {
    let a = a.to_si();
    let b = b.to_si();
    ContactFriction::from_si(std::array::from_fn(|i| {
        let lo = a[i].min(b[i]);
        let hi = a[i].max(b[i]);
        let value = match rule {
            FrictionMixRule::Min => lo,
            FrictionMixRule::Geometric => sqrt(lo) * sqrt(hi),
            FrictionMixRule::Max => hi,
        };
        if value == 0.0 { 0.0 } else { value.max(MIN_MU) }
    }))
}

fn harmonic_mean(a: f64, b: f64) -> f64 {
    let lo = a.min(b);
    let hi = a.max(b);
    if lo == 0.0 {
        0.0
    } else {
        lo / (0.5 * (1.0 + lo / hi))
    }
}

fn average(a: f64, b: f64) -> f64 {
    if a.total_cmp(&b).is_gt() {
        b.midpoint(a)
    } else {
        a.midpoint(b)
    }
}

fn mix_impedance(
    rule: ComplianceMixRule,
    a: ContactImpedance,
    b: ContactImpedance,
) -> ContactImpedance {
    let endpoint: fn(f64, f64) -> f64 = match rule {
        ComplianceMixRule::Series => harmonic_mean,
        ComplianceMixRule::Average => average,
    };
    ContactImpedance {
        d0: Dimensionless::new(endpoint(a.d0.value(), b.d0.value())),
        dwidth: Dimensionless::new(endpoint(a.dwidth.value(), b.dwidth.value())),
        width_m: Length::new(average(a.width_m.value(), b.width_m.value())),
        midpoint: Dimensionless::new(average(a.midpoint.value(), b.midpoint.value())),
        power: Dimensionless::new(average(a.power.value(), b.power.value())),
    }
}

fn direct_reference(
    compliance: ComplianceParam,
    mass: Option<Mass>,
) -> Result<(f64, f64), PairMixingError> {
    match compliance {
        ComplianceParam::DirectStiffnessDamping { k, c } => Ok((k.value(), c.value())),
        ComplianceParam::TimeConstDampRatio { tau_s, zeta } => {
            let mass = mass.ok_or(PairMixingError::MissingReferenceMass)?.value();
            positive("reference-mass", mass)?;
            let s = tau_s.value() * zeta.value();
            positive("reference-period", s)?;
            let root_k = sqrt(mass) / s;
            let k = root_k * root_k;
            let c = (mass / tau_s.value()) * 2.0;
            positive("derived-stiffness", k)?;
            positive("derived-damping", c)?;
            Ok((k, c))
        }
    }
}

fn series_direct_reference(ka: f64, ca: f64, kb: f64, cb: f64) -> (f64, f64) {
    let ((lo, c_lo), (hi, c_hi)) = if (ka, ca) <= (kb, cb) {
        ((ka, ca), (kb, cb))
    } else {
        ((kb, cb), (ka, ca))
    };
    if hi == 0.0 {
        return (0.0, harmonic_mean(c_lo, c_hi));
    }
    if lo == 0.0 {
        return (0.0, c_lo);
    }
    // Compliance-weighted damping ratio, converted back to physical damping.
    // The common equivalent mass cancels. Scaling before adding avoids
    // forming either the stiffness product or the sum of two raw damping terms.
    let ratio = lo / hi;
    let root_ratio = sqrt(lo) / sqrt(hi);
    let norm = 1.0 + ratio;
    let divisor = norm * sqrt(norm);
    let other = ((c_hi * root_ratio) * root_ratio) * root_ratio;
    (lo / norm, (c_lo / divisor) + (other / divisor))
}

fn series_time_reference(
    ta: f64,
    za: f64,
    tb: f64,
    zb: f64,
) -> Result<(f64, f64), PairMixingError> {
    let sa = ta * za;
    let sb = tb * zb;
    positive("reference-period", sa)?;
    positive("reference-period", sb)?;
    let ((lo, z_lo), (hi, z_hi)) = if (sa, za) <= (sb, zb) {
        ((sa, za), (sb, zb))
    } else {
        ((sb, zb), (sa, za))
    };
    let ratio = lo / hi;
    let norm = 1.0 + ratio * ratio;
    let zeta = (z_hi / norm) + (((z_lo * ratio) * ratio) / norm);
    // Physical series uses the sum of compliances, so two identical springs
    // have half the individual stiffness.
    let tau = (hi / zeta) * sqrt(norm);
    Ok((tau, zeta))
}
